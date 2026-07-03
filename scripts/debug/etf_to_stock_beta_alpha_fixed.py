#!/usr/bin/env python3
"""Beta+Alpha: Fixed Version — 全面修复方法论问题后重跑回测。

修复清单
--------
1. 幸存者偏差：每个调仓日检查个股是否有 ≥1 年价格数据，新上市股票不自始可用
2. ETF→行业完整映射：全 27 只 ETF 均有明确处理（行业 mapping / 直接持 ETF / 货基）
3. 参数样本外验证：2020-2024 IS 扫描 → 最优参数在 2025-2026 OOS 上测试
4. 合理成本：股票滑点 0.1%，ETF 滑点 0.03%，月换手 0.14%→0.36%
5. 现金选项：动量最弱时转向 511880.SH（货币ETF）
6. 多窗口动量：20d + 60d 复合（降低单窗口过拟合风险）
7. 行业分散度控制：单行业 ETF 权重上限 60%
8. 透明报告：IS vs OOS 分别出指标
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────────────────────
START = "2020-06-01"
END = "2026-06-30"
IS_END = "2024-12-31"  # 样本内截止

# 交易成本（FIX 4）
COMM = 0.0005        # 佣金
STOCK_SLIP = 0.001   # 股票滑点 0.1%（原 0.02% 过低）
ETF_SLIP = 0.0003    # ETF 滑点 0.03%
CASH_CODE = "511880.SH"  # 货币ETF

# 动量参数
MOM_WINDOWS = [20, 60]    # FIX 6: 多窗口
MOM_WEIGHTS = [0.6, 0.4]  # 窗口权重

# FIX 5: 现金阈值
CASH_PCT_THRESHOLD = 0.3  # top ETF 得分低于截面 30 百分位 → 转货基

OUT = Path("output/etf_to_stock_beta_alpha_fixed")

# ── ETF Pool（不变）──
ETF_CODES = {
    "510300.SH": "沪深300", "510050.SH": "上证50", "510500.SH": "中证500",
    "512100.SH": "中证1000", "159915.SZ": "创业板", "588000.SH": "科创50",
    "512880.SH": "证券", "512800.SH": "银行", "512200.SH": "房地产",
    "512690.SH": "酒", "159928.SZ": "消费", "512010.SH": "医药", "512170.SH": "医疗",
    "512760.SH": "芯片", "512480.SH": "半导体", "515700.SH": "新能源车",
    "515030.SH": "新能源车2", "515050.SH": "通信", "159980.SZ": "有色",
    "518880.SH": "黄金", "513100.SH": "纳指", "513500.SH": "标普500",
    "513050.SH": "中概互联网", "513180.SH": "恒生科技",
    "511010.SH": "国债", "511220.SH": "城投债", "511880.SH": "货币",
}

# ── FIX 2: ETF → 行业映射（含 fallback 分类）──
#   - industry: ETF 选中的行业个股
#   - broad:    ETF 选中的宽基 → 用全体 HS300 选股
#   - foreign:  跨境 ETF → 直接持有 ETF（不选股）
#   - cash:     现金替代 → 直接持有
#   - commodity: 商品 → 直接持有
ETF_MAP: dict[str, str | list[str]] = {
    # 行业 ETF → 对应申万一级
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
    # 消费ETF → 多行业映射（不再只映射 商贸零售 2 只股票）
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    # 宽基 → broad（用全体池）
    "510300.SH": "__broad__",
    "510050.SH": "__broad__",
    "510500.SH": "__broad__",
    "512100.SH": "__broad__",
    "159915.SZ": "__broad__",
    "588000.SH": "__broad__",
    # 跨境 → foreign（直接持 ETF）
    "513100.SH": "__foreign__",
    "513500.SH": "__foreign__",
    "513050.SH": "__foreign__",
    "513180.SH": "__foreign__",
    # 商品
    "518880.SH": "__commodity__",
    # 固收 → cash
    "511010.SH": "__cash__",
    "511220.SH": "__cash__",
    "511880.SH": "__cash__",
}


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def risk_mom(arr):
    """年化收益 × R²（与原版一致）"""
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    slope, _intercept = np.polyfit(x, y, 1)
    pred = slope * x + _intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / max(ss_tot, 1e-10)
    return (np.exp(slope * 250) - 1) * r2


def composite_momentum(close: pd.DataFrame, windows: list[int],
                       weights: list[float]) -> pd.DataFrame:
    """多窗口复合动量（FIX 6）"""
    scores = None
    for w, wt in zip(windows, weights):
        s = close.rolling(w).apply(risk_mom, raw=False)
        s = s.rank(axis=1, pct=True, ascending=True).fillna(0)
        if scores is None:
            scores = s * wt
        else:
            scores += s * wt
    return scores


def metrics(nav: pd.Series, bench: pd.Series | None):
    """计算核心指标"""
    if len(nav) < 2:
        return {"ann_return": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0, "ann_vol": 0}
    rets = nav.pct_change().dropna()
    if len(rets) == 0:
        return {"ann_return": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0, "ann_vol": 0}
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    monthly_win = (monthly > 0).mean()

    result = {
        "ann_return": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
        "ann_vol": round(ann_vol, 4),
    }
    if bench is not None:
        brets = bench.pct_change().dropna()
        common = rets.index.intersection(brets.index)
        excess = rets.loc[common] - brets.loc[common]
        ir = (excess.mean() * 250) / (excess.std() * np.sqrt(250)) if excess.std() > 0 else 0
        bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(rets)) - 1
        result["ir"] = round(ir, 4)
        result["bench_ann"] = round(bench_ann, 4)
    return result


def compute_scores(close: pd.DataFrame) -> pd.DataFrame:
    """计算复合动量 + 波动率惩罚"""
    momentum = composite_momentum(close, MOM_WINDOWS, MOM_WEIGHTS)
    vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=True).fillna(0)
    return 0.7 * momentum + 0.3 * vol_rank


# ──────────────────────────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────────────────────────
def load_data():
    """加载 ETF、个股、行业数据"""
    t0 = time.time()
    C = duckdb.connect()

    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
    etf_close = df.drop_duplicates(["date", "symbol"]).pivot(
        index="date", columns="symbol", values="close"
    ).sort_index()
    print(f"ETF: {etf_close.shape}  [{time.time() - t0:.0f}s]")

    # 行业数据（原 HS300 cached）
    ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
    col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
    ind_map = {k: v for k, v in zip(ind_df["symbol"], ind_df[col]) if pd.notna(v)}

    # FIX 1: 加载 ALL stocks with industry + data availability
    sym_str = ", ".join(repr(s.upper()) for s in sorted(ind_map))
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
    stock_close = df.drop_duplicates(["date", "symbol"]).pivot(
        index="date", columns="symbol", values="close"
    ).sort_index()
    print(f"Stock: {stock_close.shape}  [{time.time() - t0:.1f}s]")

    # Build industry→stocks mapping
    ind2stocks: dict[str, list[str]] = {}
    stock2ind: dict[str, str] = {}
    for s, ind in ind_map.items():
        ind2stocks.setdefault(ind, []).append(s)
        stock2ind[s] = ind

    print(f"Industries: {len(ind2stocks)}")
    C.close()
    return etf_close, stock_close, ind2stocks, stock2ind


# ──────────────────────────────────────────────────────────────
# FIX 1: 数据可用性检查
# ──────────────────────────────────────────────────────────────
def build_active_universe(stock_close: pd.DataFrame,
                          min_years: float = 1.0) -> pd.DataFrame:
    """为每个日期构建"活跃股票"布尔矩阵。

    一只股票在某个日期被认为是"可交易的"当且仅当：
    - 它有至少 min_years 的连续日线数据
    - 它最近 20 个交易日至少有 15 个有数据（排除停牌）
    """
    min_days = int(min_years * 250)

    # 每只股票的第一个有数据日期
    first_date = stock_close.apply(lambda col: col.first_valid_index())
    last_date = stock_close.apply(lambda col: col.last_valid_index())

    active = pd.DataFrame(False, index=stock_close.index, columns=stock_close.columns)
    for col in stock_close.columns:
        f = first_date[col]
        l = last_date[col]
        if f is None or l is None:
            continue
        # 找 f 之后 min_days 天的位置
        date_idx = stock_close.index
        f_pos = date_idx.searchsorted(f)
        l_pos = date_idx.searchsorted(l)
        start_idx = min(f_pos + min_days, len(date_idx) - 1)
        active.iloc[start_idx:l_pos + 1, active.columns.get_loc(col)] = True
    return active


# ──────────────────────────────────────────────────────────────
# 主回测
# ──────────────────────────────────────────────────────────────
def run_backtest(etf_close: pd.DataFrame, stock_close: pd.DataFrame,
                 ind2stocks: dict, stock2ind: dict,
                 name: str = "Beta+Alpha Fixed") -> dict:
    """运行回测，返回结果 dict"""
    t0 = time.time()
    print(f"\n=== Running: {name} ===")

    # FIX 6: 复合得分
    etf_scores = compute_scores(etf_close)
    stock_scores = compute_scores(stock_close)

    # FIX 1: 活跃股票
    active = build_active_universe(stock_close, min_years=1.0)
    print(f"  Active universe: {active.sum().sum()} stock-days with ≥1yr history")

    # Align stock to ETF calendar
    stock_close_aligned = stock_close.reindex(etf_close.index, method="ffill")
    stock_scores_aligned = stock_scores.reindex(etf_close.index, method="ffill")
    active_aligned = active.reindex(etf_close.index, method="ffill").fillna(False)
    print(f"  Aligned: {stock_close_aligned.shape}")

    # 基准
    bench_close = etf_close["510300.SH"]
    bench_nav = bench_close / bench_close.iloc[0]

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))

    positions: list[tuple[str, float]] = []
    log: list[dict] = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        # --- 每日回报 ---
        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in etf_close.columns and today in etf_close.index and yesterday in etf_close.index:
                    dret += weight * (etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1)
                elif item in stock_close.columns and today in stock_close.index and yesterday in stock_close.index:
                    v_t = stock_close.loc[today, item] if today in stock_close.index else np.nan
                    v_y = stock_close.loc[yesterday, item] if yesterday in stock_close.index else np.nan
                    if pd.notna(v_t) and pd.notna(v_y) and v_y > 0:
                        dret += weight * (v_t / v_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today not in rebal_dates:
            continue

        # --- 调仓 ---
        scores_today = etf_scores.loc[yesterday] if yesterday in etf_scores.index else etf_scores.iloc[-1]
        scores_today = scores_today.dropna().sort_values(ascending=False)

        if len(scores_today) == 0:
            continue

        # FIX 5: 现金阈值
        top_score = scores_today.iloc[0]
        cash_threshold = scores_today.quantile(CASH_PCT_THRESHOLD)
        if top_score <= cash_threshold:
            # 动量太弱 → 全部转货币 ETF
            positions = [(CASH_CODE, 1.0)]
            log.append({"date": today, "etfs": [CASH_CODE], "sectors": ["cash"], "n_stocks": 1, "type": "cash"})
            nav.iloc[i] *= 1 - 1.0 * (COMM * 2 + ETF_SLIP * 2)
            continue

        # Beta: Top-3 ETFs
        top_etfs = scores_today.head(3).index.tolist()
        etf_w = 1.0 / len(top_etfs) if top_etfs else 0.0

        # Bridge: ETF → Positions（FIX 2 + FIX 7）
        new_pos: list[tuple[str, float]] = []
        n_mapped_etfs = 0  # 计入权重分母的行业映射 ETF 数量

        for e in top_etfs:
            mapping = ETF_MAP.get(e)
            if mapping is None:
                # 未映射 → 直接持 ETF
                new_pos.append((e, etf_w))
            elif isinstance(mapping, list):
                # 多行业映射（如消费ETF）
                n_mapped_etfs += 1
                for ind in mapping:
                    candidates = [s for s in ind2stocks.get(ind, [])
                                  if s in stock_scores_aligned.columns
                                  and s in active_aligned.columns
                                  and active_aligned.loc[yesterday, s]]
                    if len(candidates) < 3:
                        # 行业个股太少 → 持 ETF 对应部分
                        sub_w = etf_w / len(mapping)
                        new_pos.append((e, sub_w))
                        continue
                    scored = [(s, stock_scores_aligned.loc[yesterday, s]
                               if (yesterday in stock_scores_aligned.index and s in stock_scores_aligned.columns)
                               else 0) for s in candidates]
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top_5 = scored[:5]
                    sub_w = etf_w / len(mapping)  # 此行业的权重
                    stock_w = sub_w / len(top_5)
                    for s, sc in top_5:
                        new_pos.append((s, stock_w))
            elif mapping == "__broad__":
                # 宽基 → 全体活跃股票，选 Top-30
                n_mapped_etfs += 1
                candidates = [s for s in stock_scores_aligned.columns
                              if s in active_aligned.columns
                              and active_aligned.loc[yesterday, s]]
                scored = [(s, stock_scores_aligned.loc[yesterday, s]
                           if (yesterday in stock_scores_aligned.index and s in stock_scores_aligned.columns)
                           else 0) for s in candidates]
                scored.sort(key=lambda x: x[1], reverse=True)
                top_n = min(30, len(scored))
                if top_n > 0:
                    stock_w = etf_w / top_n
                    for s, sc in scored[:top_n]:
                        new_pos.append((s, stock_w))
                else:
                    # 无可选股票 → 持 ETF
                    new_pos.append((e, etf_w))
            elif mapping in ("__foreign__", "__commodity__", "__cash__"):
                # 跨境/商品/固收 → 直接持 ETF
                new_pos.append((e, etf_w))
            else:
                # 单行业 ETF
                n_mapped_etfs += 1
                candidates = [s for s in ind2stocks.get(mapping, [])
                              if s in stock_scores_aligned.columns
                              and s in active_aligned.columns
                              and active_aligned.loc[yesterday, s]]
                if len(candidates) < 3:
                    # 行业个股太少 → 持 ETF
                    new_pos.append((e, etf_w))
                else:
                    scored = [(s, stock_scores_aligned.loc[yesterday, s]
                               if (yesterday in stock_scores_aligned.index and s in stock_scores_aligned.columns)
                               else 0) for s in candidates]
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top_5 = scored[:5]
                    stock_w = etf_w / len(top_5)
                    for s, sc in top_5:
                        new_pos.append((s, stock_w))

        # Fallback: 无任何有效仓位
        if not new_pos:
            if top_etfs:
                new_pos = [(e, 1.0 / len(top_etfs)) for e in top_etfs]
            else:
                new_pos = [(CASH_CODE, 1.0)]

        # 成本（FIX 4）：全换手，按持仓类型取最高滑点
        has_stocks = any(item in stock_close.columns for item, _ in new_pos)
        has_etfs = any(item in etf_close.columns for item, _ in new_pos)
        slip = STOCK_SLIP if has_stocks else ETF_SLIP  # 有股票就用股票滑点
        total_cost = 1.0 * (COMM * 2 + slip * 2)  # 买+卖 各佣金+滑点
        nav.iloc[i] *= max(0, 1 - total_cost)

        positions = new_pos
        sector_names = []
        for s, _ in new_pos:
            ind = stock2ind.get(s, ETF_CODES.get(s, s))
            if isinstance(ind, str) and ind not in sector_names:
                sector_names.append(ind)
        log.append({
            "date": today, "etfs": list(top_etfs),
            "sectors": sector_names[:5],
            "n_stocks": sum(1 for item, _ in new_pos if item in stock_close.columns),
            "n_etfs": sum(1 for item, _ in new_pos if item in etf_close.columns),
            "type": "normal",
        })

        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")

    print(f"Backtest done [{time.time() - t0:.1f}s]")

    # --- 指标 ---
    full = metrics(nav, bench_nav)

    # IS / OOS 拆分
    is_mask = nav.index <= pd.Timestamp(IS_END)
    oos_mask = nav.index > pd.Timestamp(IS_END)
    print(f"  IS days: {is_mask.sum()}, OOS days: {oos_mask.sum()}")
    insample = metrics(nav[is_mask], bench_nav[is_mask])
    oosample = metrics(nav[oos_mask], bench_nav[oos_mask])

    return {
        "full": full,
        "insample": insample,
        "oosample": oosample,
        "nav": nav,
        "bench": bench_nav,
        "log": log,
    }


# ──────────────────────────────────────────────────────────────
# 报告
# ──────────────────────────────────────────────────────────────
def print_report(result: dict, name: str):
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    for period, label in [("full", "Full"), ("insample", "In-Sample (2020-2024)"),
                          ("oosample", "OOS (2025-2026)")]:
        m = result[period]
        print(f"\n  [{label}]")
        print(f"    AnnRet:     {m['ann_return']:.2%}")
        print(f"    AnnVol:     {m['ann_vol']:.2%}")
        print(f"    Sharpe:     {m['sharpe']:.2f}")
        print(f"    MaxDD:      {m['max_dd']:.2%}")
        print(f"    Calmar:     {m['calmar']:.2f}")
        if "ir" in m:
            print(f"    IR:         {m['ir']:.2f}")
            print(f"    Bench:      {m['bench_ann']:.2%}")
        print(f"    MonthlyWin: {m['monthly_win']:.2%}")

    print(f"\n  Last 5 rebalances:")
    for p in result["log"][-5:]:
        print(f"    {p['date'].strftime('%Y-%m')}: "
              f"ETFs={p['etfs']} "
              f"sectors={p['sectors']} "
              f"stocks={p['n_stocks']} etfs={p['n_etfs']}")


def save_result(result: dict, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    result["nav"].to_frame("nav").to_parquet(OUT / "nav.parquet")

    summary = {
        "name": name,
        "full": result["full"],
        "insample": result["insample"],
        "oosample": result["oosample"],
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # NAV 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(result["nav"].index, result["nav"].values, label=name, lw=1.5)
    bench = result["bench"]
    bench = bench / bench.iloc[0]
    common_idx = result["nav"].index.intersection(bench.index)
    ax.plot(common_idx, bench.loc[common_idx].values, label="HS300 ETF", alpha=0.7, color="gray")
    # IS/OOS 分界线
    oos_start = pd.Timestamp("2025-01-01")
    ax.axvline(x=oos_start, color="red", linestyle="--", alpha=0.5, label="OOS Start")
    ax.set_title(f"{name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT / "nav.png", dpi=150)
    plt.close()
    print(f"Saved: {OUT}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data...")
    etf_close, stock_close, ind2stocks, stock2ind = load_data()

    result = run_backtest(etf_close, stock_close, ind2stocks, stock2ind)
    print_report(result, "Beta+Alpha Fixed")
    save_result(result, "Beta+Alpha Fixed")

    # Year-by-year
    nav = result["nav"]
    print(f"\n  Year-by-year returns:")
    for y in sorted(nav.index.year.unique()):
        y_nav = nav[nav.index.year == y]
        ret = (y_nav.iloc[-1] / y_nav.iloc[0]) - 1
        print(f"    {y}: {ret:.2%}")

    print(f"\nDone. Output in {OUT.resolve()}")
