#!/usr/bin/env python3
"""
多因子选股管线

基于跨指数因子评估结果（2026-02-01 ~ 2026-05-15），精选高 IC_IR、方向一致、
低冗余的因子，构建复合打分，输出按得分排序的股票分组。

因子池（6 核 + 2 可选）:
  Layer A — 回避因子（负向 IC，低值=好）:
    residual_volatility  低残差波动 ==== 全指数最强信号
    skewness_60          低收益偏度 ==== 跨 12 指数一致
    davol_5              低量异动   ==== 小盘最强反向

  Layer B — 优选因子（正向 IC，高值=好）:
    DEGM                 毛利增长率 ==== 质量成长
    boll_down            布林下轨偏离 ==== 均值回归
    long_debt_to_working_capital_ratio  杠杆偏好

  Layer C — 可选:
    asset_impairment_loss_ttm  小盘正向
    earnings_yield             大盘价值

权重来源: data_cache/evaluation/by_index/*.csv
使用方法:
    uv run python scripts/select_stocks.py --pool HS300 --date 2026-05-15
    uv run python scripts/select_stocks.py --pool ZZ1000 --date 2026-05-15 --top 50
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from analysis_v2.core.config import CACHE_DIR, MARKET_DATA_DIR  # noqa: E402
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

# ═══════════════════════════════════════════════════════════════════════════════
# 因子定义
# ═══════════════════════════════════════════════════════════════════════════════

FACTOR_DEFS = [
    # (name, direction, tier, type, description)
    ("skewness_60",                   -1, "A", "technical", "60 日收益偏度"),
    ("davol_5",                       -1, "A", "technical", "5 日量异动(偏离 MA)"),
    ("boll_down",                     +1, "B", "technical", "布林下轨偏离率"),
    ("DEGM",                          +1, "B", "registry", "毛利率增长(TTM)"),
    ("long_debt_to_working_capital_ratio", +1, "B", "registry", "长期负债/营运资金"),
    ("residual_volatility",           -1, "B", "registry", "Barra 残差波动率"),
    ("asset_impairment_loss_ttm",     +1, "C", "registry", "资产减值损失(TTM)"),
    ("earnings_yield",                +1, "C", "registry", "盈利收益率(EP)"),
]

FALLBACK_IC_IR = {
    "residual_volatility": 0.203,
    "skewness_60": 0.207,
    "davol_5": 0.281,
    "DEGM": 0.130,
    "boll_down": 0.152,
    "long_debt_to_working_capital_ratio": 0.157,
    "asset_impairment_loss_ttm": 0.106,
    "earnings_yield": 0.075,
}

EVAL_DIR = CACHE_DIR / "evaluation" / "by_index"
VALID_INDICES = [
    "HS300", "SZ50", "ZZ500", "ZZ800", "ZZ1000",
    "GZ2000", "CYBZ", "CYBZ_ALL", "A", "AA", "SMALL", "ZXBZ",
]
INDEX_ALIASES = {
    "all": "A", "hs300": "HS300", "sz50": "SZ50",
    "zz500": "ZZ500", "zz800": "ZZ800", "zz1000": "ZZ1000",
    "gz2000": "GZ2000", "cybz": "CYBZ", "cybz_all": "CYBZ_ALL",
    "a": "A", "aa": "AA", "small": "SMALL", "zxbz": "ZXBZ",
}


# ═══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════════

def load_ohlcv(symbols: list[str], lookback_days: int = 300) -> pd.DataFrame:
    """直接从 parquet 读取 OHLCV 数据，绕过 SessionCache schema 问题."""
    if not symbols:
        return pd.DataFrame()

    # 构造 DuckDB 能用的大小写变体列表
    sym_list = []
    for s in symbols:
        s_upper = s.upper()
        s_lower = s.lower()
        sym_list.append(s_upper)
        sym_list.append(s_lower)

    sym_str = ", ".join(f"'{s}'" for s in set(sym_list))

    _stock_daily = MARKET_DATA_DIR / "daily" / "stock_daily"
    pq_glob = str(_stock_daily / "date=202*" / "data.parquet")

    con = duckdb.connect()
    df = con.execute(f"""
        WITH raw AS (
            SELECT
                UPPER(COALESCE(symbol, ts_code)) as symbol,
                COALESCE(date, TRY_CAST(trade_date AS DATE)) as date,
                open, high, low, close,
                COALESCE(volume, vol, 0.0) as volume,
                COALESCE(amount, 0.0) as amount,
            FROM read_parquet('{pq_glob}', union_by_name=true)
        )
        SELECT symbol, date, open, high, low, close, volume, amount
        FROM raw
        WHERE symbol IN ({sym_str})
          AND date IS NOT NULL
    """).fetchdf()
    con.close()

    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"])

    # 每只股票取最近 N 天
    df = df.groupby("symbol", group_keys=False).apply(
        lambda g: g.tail(lookback_days)
    ).reset_index(drop=True)

    return df


def load_weights(indices: list[str] | None = None) -> dict[str, float]:
    """从评估数据提取各因子的跨指数平均 |IC_IR| 作为权重."""
    if indices is None:
        indices = VALID_INDICES
    all_dfs = []
    for idx in indices:
        path = EVAL_DIR / f"{idx.lower()}_2026-02-01_2026-05-15.csv"
        if path.exists():
            try:
                df = pd.read_csv(path)
                if "ic_ir" in df.columns:
                    all_dfs.append(df[["factor", "ic_ir"]])
            except API_EXCEPTIONS:
                continue
    if not all_dfs:
        return FALLBACK_IC_IR.copy()
    combined = pd.concat(all_dfs, ignore_index=True)
    combined["abs_ic_ir"] = combined["ic_ir"].abs()
    avg_ir = combined.groupby("factor")["abs_ic_ir"].mean()

    weights: dict[str, float] = {}
    for fname, _, _, _, _ in FACTOR_DEFS:
        if fname in avg_ir.index:
            weights[fname] = float(avg_ir[fname])
        else:
            for idx_key in avg_ir.index:
                if fname.lower() == idx_key.lower():
                    weights[fname] = float(avg_ir[idx_key])
                    break
            else:
                weights[fname] = FALLBACK_IC_IR.get(fname, 0.1)
    return weights


# ═══════════════════════════════════════════════════════════════════════════════
# 技术因子计算（纯 pandas/numpy，不依赖 FactorRegistry）
# ═══════════════════════════════════════════════════════════════════════════════

def compute_technical_factors(ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
    """
    从 OHLCV DataFrame 计算技术因子。
    输入: columns = [symbol, date, open, high, low, close, volume, amount]
    返回: {factor_name: Series(index=symbol)}
    """
    results: dict[str, pd.Series] = {}
    df = ohlcv.copy()
    df["date"] = pd.to_datetime(df["date"])

    for symbol, group in df.groupby("symbol"):
        g = group.sort_values("date").set_index("date")

        if len(g) < 60:
            continue

        close = g["close"].astype(float)
        volume = g["volume"].astype(float)

        # ---- boll_down: (lower - close) / close ----
        ma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        lower = ma20 - 2 * std20
        results.setdefault("boll_down", {})[symbol] = float(
            (lower.iloc[-1] - close.iloc[-1]) / close.iloc[-1]
        )

        # ---- skewness_60: 60日对数收益偏度 ----
        log_ret = np.log(close / close.shift(1))
        skew = log_ret.rolling(60).skew()
        results.setdefault("skewness_60", {})[symbol] = float(skew.iloc[-1])

        # ---- davol_5: (5日成交量 / 20日均量) - 1 ----
        vol_ma20 = volume.rolling(20).mean()
        vol_ma5 = volume.rolling(5).mean()
        davol = vol_ma5 / vol_ma20 - 1
        results.setdefault("davol_5", {})[symbol] = float(davol.iloc[-1])

    return {k: pd.Series(v, name=k) for k, v in results.items()}


# ═══════════════════════════════════════════════════════════════════════════════
# 财务因子计算（通过 FactorRegistry）
# ═══════════════════════════════════════════════════════════════════════════════

def compute_financial_factors(
    factor_names: list[str],
    symbols: list[str],
    end_date: str,
) -> dict[str, pd.Series]:
    """通过 FactorRegistry 逐个计算财务因子."""
    import analysis_v2.factors  # noqa: F401
    from analysis_v2.factors.base import compute_factor

    results: dict[str, pd.Series] = {}
    for fname in factor_names:
        values: dict[str, float] = {}
        for sym in symbols:
            try:
                ser = compute_factor(fname, sym, end_date=end_date)
                if ser is not None and len(ser) > 0:
                    val = ser.dropna()
                    if len(val) > 0:
                        values[sym] = float(val.iloc[-1])
            except API_EXCEPTIONS:
                continue
        if values:
            results[fname] = pd.Series(values, name=fname)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 复合打分
# ═══════════════════════════════════════════════════════════════════════════════

def winsorize_series(ser: pd.Series, n_sigma: float = 3.0) -> pd.Series:
    """去极值."""
    med = ser.median()
    mad = (ser - med).abs().median() * 1.4826
    if mad == 0:
        return ser
    upper = med + n_sigma * mad
    lower = med - n_sigma * mad
    return ser.clip(lower, upper)


def standardize_series(ser: pd.Series) -> pd.Series:
    """标准化为 z-score."""
    std = ser.std()
    if std == 0 or pd.isna(std):
        return ser
    return (ser - ser.mean()) / std


def composite_score(
    factor_values: dict[str, pd.Series],
    weights: dict[str, float],
) -> pd.DataFrame:
    """从因子值构建复合得分."""
    # 收集所有股票
    all_symbols = sorted(set().union(*[set(v.index) for v in factor_values.values()]))

    processed: dict[str, pd.Series] = {}
    for fname, ser in factor_values.items():
        s = ser.reindex(all_symbols).dropna()
        if len(s) < 10:
            continue
        s = winsorize_series(s)
        s = standardize_series(s)
        processed[fname] = s

    if not processed:
        raise ValueError("No valid factor values after processing")

    score_df = pd.DataFrame(index=sorted(set().union(
        *[set(v.index) for v in processed.values()]
    )))

    for fdef in FACTOR_DEFS:
        fname = fdef[0]
        direction = fdef[1]
        weight = weights.get(fname, 0.1)
        if fname not in processed:
            continue
        ser = processed[fname].reindex(score_df.index)
        score_df[f"{fname}_score"] = ser * direction * weight

    score_cols = [c for c in score_df.columns if c.endswith("_score")]
    score_df["composite_score"] = score_df[score_cols].sum(axis=1, skipna=True)
    score_df["n_factors"] = score_df[score_cols].notna().sum(axis=1)

    min_factors = max(2, len(score_cols) // 2)
    score_df = score_df[score_df["n_factors"] >= min_factors].copy()
    score_df = score_df.sort_values("composite_score", ascending=False)
    score_df.index.name = "symbol"
    score_df = score_df.reset_index()
    score_df["rank"] = range(1, len(score_df) + 1)

    n = len(score_df)
    score_df["group"] = np.select(
        [
            score_df["rank"] <= n * 0.1,
            score_df["rank"] <= n * 0.3,
            score_df["rank"] <= n * 0.5,
            score_df["rank"] <= n * 0.7,
            score_df["rank"] <= n * 0.9,
        ],
        ["Q1(最优)", "Q2(优秀)", "Q3(中性)", "Q4(偏差)", "Q5(最差)"],
        default="Q5(最差)",
    )
    return score_df


# ═══════════════════════════════════════════════════════════════════════════════
# 股票池解析
# ═══════════════════════════════════════════════════════════════════════════════

def resolve_pool(pool_name: str, date: str) -> list[str]:
    """解析股票池名称为股票代码列表."""
    from analysis_v2.core.symbols import get_stock_pool
    key = INDEX_ALIASES.get(pool_name.lower(), pool_name.upper())
    try:
        symbols = get_stock_pool(key, date=date)
        if symbols:
            return symbols
    except API_EXCEPTIONS:
        pass
    from analysis_v2.core.symbols import STOCK_POOL_CONFIG
    if key in STOCK_POOL_CONFIG:
        return get_stock_pool(key, date=date)
    raise ValueError(f"Unknown stock pool: {pool_name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 输出
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(score_df: pd.DataFrame, pool: str, date: str) -> None:
    n = len(score_df)
    top_n = min(30, n)

    print()
    print("=" * 80)
    print(f"  多因子选股结果  |  池: {pool}  |  日期: {date}  |  覆盖: {n} 只")
    print("=" * 80)
    print()

    top = score_df.head(top_n)
    rank_cols = ["rank", "composite_score", "group", "n_factors"]
    if "symbol" in top.columns:
        rank_cols.insert(0, "symbol")
    print("┌─ Top 30 ───────────────────────────────────────────────────────────┐")
    print(top[rank_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("└────────────────────────────────────────────────────────────────────┘")

    print()
    print("  --- 分组统计 ---")
    group_stats = score_df.groupby("group").agg(
        count=("composite_score", "count"),
        score_mean=("composite_score", "mean"),
    ).round(4)
    print(group_stats.to_string())

    print()
    print("  --- 各因子贡献 ---")
    score_cols = [c for c in score_df.columns if c.endswith("_score")]
    contrib = score_df[score_cols].describe().T
    contrib.index = [c.replace("_score", "") for c in contrib.index]
    print(contrib[["mean", "std", "min", "max"]].round(4).to_string())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="多因子选股 — 基于跨指数评估的高IC_IR因子组合",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --pool HS300 --date 2026-05-15
  %(prog)s --pool ZZ1000 --date 2026-05-15 --top 50
  %(prog)s --pool all --date 2026-05-15 -o result.csv
        """,
    )
    p.add_argument("--pool", "-p", default="HS300",
                   help=f"股票池: {', '.join(INDEX_ALIASES)} (默认: HS300)")
    p.add_argument("--date", "-d", required=True, help="选股日期 YYYY-MM-DD")
    p.add_argument("--top", "-n", type=int, default=30, help="输出前 N 只 (默认: 30)")
    p.add_argument("--tier", default="AB",
                   choices=["A", "AB", "ABC"],
                   help="因子层级: A=回避, AB=回避+优选, ABC=全部 (默认: AB)")
    p.add_argument("--output", "-o", type=Path, help="输出 CSV 路径")
    return p


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # ── 1. 解析股票池 ──
    print(f"[1/4] 解析股票池: {args.pool} ...")
    symbols = resolve_pool(args.pool, args.date)
    print(f"      获得 {len(symbols)} 只股票")

    # ── 2. 筛选因子 ──
    tier_set = set(args.tier)
    selected = [
        (n, d, t, tp, desc) for (n, d, t, tp, desc) in FACTOR_DEFS if t in tier_set
    ]
    tech_factors = [(n, d) for n, d, t, tp, _ in selected if tp == "technical"]
    reg_factors = [n for n, d, t, tp, _ in selected if tp == "registry"]
    print(f"[2/4] 精选因子: 技术={[n for n,_ in tech_factors]}, 注册={reg_factors}")

    # ── 3. 加载权重 ──
    print("[3/4] 加载评估权重 ...")
    weights = load_weights(VALID_INDICES)
    for n, d, _, _, desc in selected:
        w = weights.get(n, 0.1)
        print(f"      {n:45s} dir={d:+d}  wt={w:.4f}  [{desc}]")

    # ── 4. 技术因子计算 ──
    print(f"[4/4] 计算因子 + 复合打分 ...")
    all_factor_values: dict[str, pd.Series] = {}

    if tech_factors:
        print(f"      加载 OHLCV 数据 ...")
        ohlcv = load_ohlcv(symbols, lookback_days=300)
        print(f"      OHLCV: {len(ohlcv)} 行, {ohlcv['symbol'].nunique()} 只")
        if not ohlcv.empty:
            tech_names = {n for n, _ in tech_factors}
            tech_vals = compute_technical_factors(ohlcv)
            for k, v in tech_vals.items():
                if k in tech_names and len(v) > 0:
                    all_factor_values[k] = v
                    print(f"      {k}: {len(v)} 只")

    # ── 5. 注册因子（需数据同步，默认跳过）──
    if reg_factors:
        print(f"      ⚠ 注册因子需数据同步，跳过 (请先运行: analysis-v2 data sync all)")
        print(f"        当前仅使用技术因子")

    if not all_factor_values:
        print("ERROR: 无可用因子值。请先同步数据: analysis-v2 data sync daily")
        sys.exit(1)

    # ── 6. 复合打分 ──
    score_df = composite_score(all_factor_values, weights)

    # ── 7. 输出 ──
    print_summary(score_df, args.pool, args.date)

    if args.output:
        score_df.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"\n  结果已写入: {args.output}")


if __name__ == "__main__":
    main()
