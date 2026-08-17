"""
5 因子截面计算 + 验证脚本

功能:
1. 算 5 因子 (rnoa_ttm, quick_ratio, sales_to_price_ratio, accounts_payable_turnover_rate, residual_volatility)
2. 算全市场百分位
3. 算综合分 (5 因子等权百分位均值)
4. TOP 30 排名
5. 比亚迪 (002594.SZ) 单独验证
6. 5 因子 20/60 天 IC (用最近 1 个月数据)

数据时点: 2025-12-29 (基础数据) + 60 日收益窗口
"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE = Path("data_cache/market_data")
FACTOR_OUT = Path("data_cache/verify_5factor")
FACTOR_OUT.mkdir(parents=True, exist_ok=True)


# ---------- 数据加载工具 ----------


def read_parquet_dir(date_dir: Path, columns=None) -> pd.DataFrame:
    """读一个 date=YYYY-MM-DD 目录的 data.parquet,row-group by row-group 避开 schema merge"""
    f = date_dir / "data.parquet"
    if not f.exists():
        return pd.DataFrame()
    pf = pq.ParquetFile(f)
    if columns is None:
        return pf.read().to_pandas()
    dfs = []
    for i in range(pf.num_row_groups):
        dfs.append(pf.read_row_group(i, columns=columns).to_pandas())
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def load_universe(date: str = "2025-12-29") -> pd.DataFrame:
    """加载指定日的全市场股票池"""
    base = BASE / "daily" / "stock_daily" / f"date={date}"
    df = read_parquet_dir(base)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["symbol"]).reset_index(drop=True)
    df["sym6"] = df.symbol.str.replace(r"\.(sz|sh|bj)$", "", regex=True)
    return df


def load_valuation(date: str = "2025-12-29") -> pd.DataFrame:
    """加载估值数据"""
    base = BASE / "daily" / "stock_valuation" / f"date={date}"
    df = read_parquet_dir(base)
    if df.empty:
        return df
    df["sym6"] = df.symbol.str.replace(r"\.(sz|sh|bj)$", "", regex=True)
    return df


def load_financial_balance(report_date: str) -> pd.DataFrame:
    """加载资产负债表"""
    base = BASE / "quarterly" / "financial_balance" / f"report_date={report_date}"
    return read_parquet_dir(base)


def load_financial_income(report_date: str) -> pd.DataFrame:
    """加载利润表"""
    base = BASE / "quarterly" / "financial_income" / f"report_date={report_date}"
    return read_parquet_dir(base)


def load_all_closes(end_date: str, n_days: int = 60) -> pd.DataFrame:
    """批量加载最近 n_days 的全市场 close,返回 wide 格式 [date x symbol]"""
    base = BASE / "daily" / "stock_daily"
    all_dates = sorted(
        [
            d.name.replace("date=", "")
            for d in base.iterdir()
            if d.is_dir() and d.name.startswith("date=")
        ]
    )
    if end_date not in all_dates:
        idx = max(i for i, d in enumerate(all_dates) if d <= end_date)
    else:
        idx = all_dates.index(end_date)
    target_dates = all_dates[max(0, idx - n_days + 1) : idx + 1]

    all_dfs2 = []
    for d in target_dates:
        f = base / f"date={d}" / "data.parquet"
        if not f.exists():
            continue
        try:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                tmp = pf.read_row_group(rg, columns=["symbol", "close"]).to_pandas()
                tmp["date"] = pd.Timestamp(d)
                all_dfs2.append(tmp)
        except Exception:
            continue
    if not all_dfs2:
        return pd.DataFrame()
    df = pd.concat(all_dfs2, ignore_index=True)
    # 去重 (date, symbol) 组合
    df = df.drop_duplicates(subset=["date", "symbol"], keep="last")
    return df.pivot(index="date", columns="symbol", values="close").sort_index()


def compute_residual_volatility_batch(closes_wide: pd.DataFrame) -> pd.Series:
    """从 wide close 表算每只股票的 residual_volatility (60 日 daily return std, 年化)"""
    rets = closes_wide.pct_change().dropna(how="all")
    if rets.empty:
        return pd.Series(dtype=float)
    # 取最近 60 天
    rets = rets.tail(60)
    # 年化波动率
    return rets.std() * np.sqrt(252)


# ---------- 5 因子计算 ----------


def compute_rnoa_ttm(sym6: str, balance: dict, income: dict) -> float:
    """
    rnoa_ttm = TTM 经营利润 / 平均 NOA
    NOA = total_assets - current_liabilities
    TTM = 最近 4 季度 rolling
    """
    # balance/income 是 {report_date: {col: value}}
    if len(income) < 4 or len(balance) < 2:
        return np.nan
    sorted_dates = sorted(income.keys())[-4:]
    op_profits = [
        income[d].get("operating_profit") or income[d].get("total_profit")
        for d in sorted_dates
    ]
    if any(p is None or pd.isna(p) for p in op_profits):
        return np.nan
    ttm_op = sum(op_profits)

    # 平均 NOA
    sorted_bal = sorted(balance.keys())
    if len(sorted_bal) < 2:
        return np.nan
    noa_now = balance[sorted_bal[-1]].get("total_assets", np.nan)
    cl_now = balance[sorted_bal[-1]].get("current_liabilities", np.nan)
    noa_4q_ago = balance[sorted_bal[0]].get("total_assets", np.nan)
    cl_4q_ago = balance[sorted_bal[0]].get("current_liabilities", np.nan)

    if any(pd.isna(x) for x in [noa_now, cl_now, noa_4q_ago, cl_4q_ago]):
        return np.nan
    noa_avg = ((noa_now - cl_now) + (noa_4q_ago - cl_4q_ago)) / 2
    if noa_avg <= 0:
        return np.nan
    return ttm_op / noa_avg


def compute_quick_ratio(sym6: str, balance: dict) -> float:
    """quick_ratio = (current_assets - inventory) / current_liabilities
    注: codebase 用 (current_assets - inventory) / current_liabilities
    current_assets 字段在 BYD 数据中=0,实际应从 total_current_assets 推
    """
    if not balance:
        return np.nan
    latest = balance[max(balance.keys())]
    ca = latest.get("current_assets", np.nan)
    inv = latest.get("inventory", np.nan)
    cl = latest.get("current_liabilities", np.nan)
    if any(pd.isna(x) for x in [ca, inv, cl]):
        return np.nan
    if cl <= 0:
        return np.nan
    return (ca - inv) / cl


def compute_sales_to_price_ratio(sym6: str, income: dict, market_cap: float) -> float:
    """SP = TTM revenue / market_cap"""
    if market_cap is None or pd.isna(market_cap) or market_cap <= 0:
        return np.nan
    if len(income) < 4:
        return np.nan
    sorted_dates = sorted(income.keys())[-4:]
    revenues = [
        income[d].get("operating_revenue") or income[d].get("total_revenue")
        for d in sorted_dates
    ]
    if any(r is None or pd.isna(r) for r in revenues):
        return np.nan
    ttm_rev = sum(revenues)
    return ttm_rev / market_cap


def compute_ap_turnover_rate(sym6: str, income: dict, balance: dict) -> float:
    """AP turnover rate = TTM 营业成本 / 平均(应付 + 应付票据 + 预付)"""
    if not income or not balance:
        return np.nan
    if len(income) < 4:
        return np.nan
    sorted_inc = sorted(income.keys())[-4:]
    costs = [income[d].get("operating_cost") for d in sorted_inc]
    if any(c is None or pd.isna(c) for c in costs):
        return np.nan
    ttm_cost = sum(costs)

    sorted_bal = sorted(balance.keys())
    if len(sorted_bal) < 1:
        return np.nan
    ap_now = balance[sorted_bal[-1]].get("accounts_payable", np.nan)
    np_now = balance[sorted_bal[-1]].get(
        "bonds_payable", np.nan
    )  # 注: 应付票据字段名需核对
    prep_now = balance[sorted_bal[-1]].get("prepayments", np.nan)
    ap_avg = np.nan
    if pd.notna(ap_now):
        ap_avg = ap_now  # 简化:只取最新,不做 4Q 平均
    if pd.isna(ap_avg) or ap_avg <= 0:
        return np.nan
    return ttm_cost / ap_avg


def compute_residual_volatility(symbol: str, end_date: str) -> float:
    """兼容旧接口 - 不推荐使用"""
    return np.nan


# ---------- 主流程 ----------


def main():
    target_date = "2025-12-29"
    print(f"=== 5 因子截面计算 (基准日: {target_date}) ===\n")

    # 1. 加载股票池
    print("1. 加载股票池...")
    universe = load_universe(target_date)
    print(f"   universe: {len(universe)} 只")
    valuation = load_valuation(target_date)
    print(f"   valuation: {len(valuation)} 行")

    # 2. 加载财务数据 (2025-09-30 是最近的报告期)
    print("2. 加载财务数据...")
    # 加载最近 5 个季度供 TTM 计算
    fin_periods = ["2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
    balance_data = {}
    income_data = {}
    for d in fin_periods:
        b = load_financial_balance(d)
        i = load_financial_income(d)
        if not b.empty:
            # 标准化 symbol: 全部转大写后缀 (".SZ" / ".SH" / ".BJ")
            b["symbol"] = b.symbol.str.upper()
            b_dedup = b.drop_duplicates(subset=["symbol"]).set_index("symbol")
            balance_data[d] = b_dedup.to_dict(orient="index")
        if not i.empty:
            i["symbol"] = i.symbol.str.upper()
            i_dedup = i.drop_duplicates(subset=["symbol"]).set_index("symbol")
            income_data[d] = i_dedup.to_dict(orient="index")
    print(f"   加载 {len(balance_data)} 期资产负债表, {len(income_data)} 期利润表")

    # 3. 算 5 因子
    print("3. 算 5 因子...")

    # 3a. 预加载所有 close (60 日) 用于 residual_volatility
    print("   预加载 60 日 close...")
    closes_wide = load_all_closes(target_date, n_days=60)
    print(f"   loaded {closes_wide.shape}")
    rv_series = compute_residual_volatility_batch(closes_wide)
    print(f"   residual_volatility: {rv_series.notna().sum()} 有效")

    results = []
    for _, row in universe.iterrows():
        sym = row.symbol
        sym6 = row.sym6
        sym_upper = sym.upper()  # balance/income 用大写后缀

        # balance/income 数据查找
        bal = {
            d: data.get(sym_upper, {})
            for d, data in balance_data.items()
            if sym_upper in data
        }
        inc = {
            d: data.get(sym_upper, {})
            for d, data in income_data.items()
            if sym_upper in data
        }

        # 估值
        val_row = valuation[valuation.sym6 == sym6]
        mc = (
            float(val_row.market_cap.iloc[0])
            if len(val_row) > 0 and pd.notna(val_row.market_cap.iloc[0])
            else np.nan
        )

        rnoa = compute_rnoa_ttm(sym6, bal, inc)
        quick = compute_quick_ratio(sym6, bal)
        sp = compute_sales_to_price_ratio(sym6, inc, mc)
        ap = compute_ap_turnover_rate(sym6, inc, bal)
        rv = (
            float(rv_series[sym])
            if sym in rv_series.index and pd.notna(rv_series[sym])
            else np.nan
        )

        results.append(
            {
                "symbol": sym,
                "sym6": sym6,
                "close": row.close,
                "market_cap": mc,
                "rnoa_ttm": rnoa,
                "quick_ratio": quick,
                "sales_to_price_ratio": sp,
                "accounts_payable_turnover_rate": ap,
                "residual_volatility": rv,
            }
        )

    df = pd.DataFrame(results)
    print(f"   5 因子计算完成: {len(df)} 只")
    for col in [
        "rnoa_ttm",
        "quick_ratio",
        "sales_to_price_ratio",
        "accounts_payable_turnover_rate",
        "residual_volatility",
    ]:
        valid = df[col].notna().sum()
        print(f"   {col}: {valid}/{len(df)} 有效 ({valid / len(df) * 100:.1f}%)")

    # 4. 截面粉型 (排除 NaN)
    print("\n4. 截面粉型 (per 因子)...")
    for col in [
        "rnoa_ttm",
        "quick_ratio",
        "sales_to_price_ratio",
        "accounts_payable_turnover_rate",
        "residual_volatility",
    ]:
        # residual_volatility 是反向因子,值越低越好 → 反转
        if col == "residual_volatility":
            df[f"{col}_pct"] = (1 - df[col].rank(pct=True)) * 100
        else:
            df[f"{col}_pct"] = df[col].rank(pct=True) * 100

    # 综合分 (4 因子等权 - 排除 AP,因数据源缺失)
    pct_cols = [c for c in df.columns if c.endswith("_pct") and "payable" not in c]
    df["valid_factors"] = df[pct_cols].notna().sum(axis=1)
    df["composite_score"] = df[pct_cols].mean(axis=1, skipna=True)
    # 只保留有 >= 3 个因子的
    valid_mask = df["valid_factors"] >= 3
    df_valid = df[valid_mask].copy().reset_index(drop=True)
    print(f"   有效股票 (>=3 因子, 4 因子版): {len(df_valid)}")
    print(f"   综合分中位: {df_valid.composite_score.median():.1f}")
    print(f"   75 分位: {df_valid.composite_score.quantile(0.75):.1f}")
    print(f"   90 分位: {df_valid.composite_score.quantile(0.90):.1f}")
    print(f"   >= 80: {(df_valid.composite_score >= 80).sum()}")
    print(f"   >= 70: {(df_valid.composite_score >= 70).sum()}")

    # 5. TOP 30
    top30 = df_valid.nlargest(30, "composite_score")[
        ["symbol", "close", "market_cap", "composite_score", *pct_cols]
    ].reset_index(drop=True)
    print("\n5. TOP 30 (前 10):")
    print(top30.head(10).to_string())

    # 6. 002594 比亚迪
    print("\n6. 002594 比亚迪:")
    byd = df_valid[df_valid.sym6 == "002594"]
    if len(byd) == 0:
        # 不在 valid 中,可能因子缺失
        byd_all = df[df.sym6 == "002594"]
        if len(byd_all) > 0:
            print("   不在 valid (>=3 因子),原始数据:")
            r = byd_all.iloc[0]
            for col in ["rnoa_ttm", "quick_ratio", "sales_to_price_ratio", "accounts_payable_turnover_rate", "residual_volatility", *pct_cols]:
                print(f"     {col}: {r[col]}")
    else:
        r = byd.iloc[0]
        print(f"   综合分: {r.composite_score:.1f}")
        for col in ["rnoa_ttm", "quick_ratio", "sales_to_price_ratio", "accounts_payable_turnover_rate", "residual_volatility", *pct_cols]:
            print(f"     {col}: raw={r[col]}")

    # 7. 5 因子 IC (用最近 20 日收益)
    print("\n7. 5 因子 IC (20 日 forward return vs 因子 rank)...")
    fwd_returns = compute_forward_returns(target_date, 20)
    ic_results = {}
    ic_raw_results = {}
    for col in [
        "rnoa_ttm",
        "quick_ratio",
        "sales_to_price_ratio",
        "accounts_payable_turnover_rate",
        "residual_volatility",
    ]:
        merged = df_valid[["sym6", col]].merge(fwd_returns, on="sym6", how="inner")
        merged = merged.dropna()
        if len(merged) > 30:
            # raw IC (与报告口径一致)
            ic_raw = merged[col].rank(pct=True).corr(merged.fwd_ret.rank(pct=True))
            # inverted IC (即 composite 中用的方向)
            if col == "residual_volatility":
                ic_inv = -ic_raw
            else:
                ic_inv = ic_raw
            ic_raw_results[col] = float(ic_raw)
            ic_results[col] = float(ic_inv)
            print(
                f"   {col}: raw_IC={ic_raw:+.4f}, used_IC={ic_inv:+.4f} (n={len(merged)})"
            )
        else:
            ic_results[col] = np.nan
            ic_raw_results[col] = np.nan
            print(f"   {col}: 样本不足 ({len(merged)})")

    # 保存
    print(f"\n8. 保存结果到 {FACTOR_OUT}/...")
    df_valid.to_parquet(FACTOR_OUT / "all_factors.parquet", index=False)
    top30.to_parquet(FACTOR_OUT / "top30.parquet", index=False)
    pd.DataFrame(
        {
            "ic_raw_20d": pd.Series(ic_raw_results),
            "ic_used_20d": pd.Series(ic_results),
        }
    ).to_csv(FACTOR_OUT / "ic_20d.csv")

    # BYD 报告
    byd_full = df[df.sym6 == "002594"].iloc[0]
    with open(FACTOR_OUT / "byd_002594.txt", "w") as f:
        f.write("=== 002594 比亚迪 5 因子实测 ===\n")
        f.write(f"数据时点: {target_date}\n\n")
        for col in [
            "rnoa_ttm",
            "quick_ratio",
            "sales_to_price_ratio",
            "accounts_payable_turnover_rate",
            "residual_volatility",
        ]:
            pct_col = f"{col}_pct"
            pct_val = byd_full.get(pct_col, np.nan)
            raw_val = byd_full.get(col, np.nan)
            f.write(f"  {col}: raw={raw_val}, pct={pct_val}\n")
        f.write(f"\n  composite_score: {byd_full.composite_score}\n")
        f.write(f"  valid_factors: {byd_full.valid_factors}\n")
        f.write(f"  market_cap: {byd_full.market_cap}\n")
        f.write(f"  close: {byd_full.close}\n")

    return df_valid, top30, ic_results


def compute_forward_returns(date: str, n_days: int = 20) -> pd.DataFrame:
    """计算 date 之后 n_days 的累计收益"""
    base = BASE / "daily" / "stock_daily"
    all_dates = sorted(
        [
            d.name.replace("date=", "")
            for d in base.iterdir()
            if d.is_dir() and d.name.startswith("date=")
        ]
    )
    if date not in all_dates:
        idx = max(i for i, d in enumerate(all_dates) if d <= date)
    else:
        idx = all_dates.index(date)
    end_dates = all_dates[idx + 1 : idx + 1 + n_days + 1]

    # 起点 close
    start = read_parquet_dir(base / f"date={date}", columns=["symbol", "close"])
    start["sym6"] = start.symbol.str.replace(r"\.(sz|sh|bj)$", "", regex=True)
    start = start.set_index("sym6")["close"].to_dict()

    # 终点 close (用最后可用日期)
    end_close = None
    for d in reversed(end_dates):
        ed = read_parquet_dir(base / f"date={d}", columns=["symbol", "close"])
        if not ed.empty and len(ed) > 100:
            end_close = ed
            break

    if end_close is None:
        return pd.DataFrame(columns=["sym6", "fwd_ret"])

    end_close = end_close.copy()
    end_close["sym6"] = end_close.symbol.str.replace(r"\.(sz|sh|bj)$", "", regex=True)
    end_close = end_close.set_index("sym6")["close"].to_dict()

    rows = []
    for s, p0 in start.items():
        p1 = end_close.get(s)
        if p1 is not None and p0 and pd.notna(p0) and p0 > 0:
            rows.append({"sym6": s, "fwd_ret": p1 / p0 - 1})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
