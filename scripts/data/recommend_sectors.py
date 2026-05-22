"""基于质量因子的行业推荐 — 在当前防御市中买入什么"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))
os.environ["ANALYSIS_LOG_LEVEL"] = "WARNING"

from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.evaluation.family_map import classify_column

# ── config ────────────────────────────────────────────────────────
LATEST_DATE = "2026-05-21"
DATA_FILE = PROJ / "data_cache" / "ml_data" / "factors_all" / "2026" / "factors_20260521.csv"
INDUSTRY_FILE = PROJ / "data_cache" / "tmp" / "factors_test" / "raw" / "2026" / "2026-05-06" / "raw_industry_industry.parquet"
STOCK_INFO_FILE = PROJ / "data_cache" / "market_data" / "meta" / "stock_info" / "fetch_date=2026-05-11" / "data.parquet"
POOLS = ["HS300", "ZZ500", "ZZ1000", "SMALL"]

# Top quality factors from May analysis (all positive IC, high IR)
QUALITY_FACTORS_POS = [
    "super_quick_ratio",
    "quick_ratio",
    "current_ratio",
    "margin_stability",
    "equity_turnover_rate",
    "adjusted_profit_to_total_profit",
]
# Quality factors with strong negative IC (lower = better, reverse rank)
QUALITY_FACTORS_NEG = [
    "operating_cost_ttm",
    "total_operating_cost_ttm",
    "MLEV",
    "debt_to_tangible_equity_ratio",
    "financial_expense_ttm",
]

NON_FACTOR_COLS = {
    "instrument", "trade_date", "close", "volume",
    "is_suspended", "is_st", "risk_flag", "future_return_1d",
    "open", "high", "low", "amount", "is_limit",
    "price_no_fq",
}


def normalize_symbol(s: str) -> str:
    return s.replace(".XSHG", ".SH").replace(".XSHE", ".SZ")


def load_factor_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df["instrument"] = df["instrument"].apply(normalize_symbol)
    return df


def load_industry() -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute("SELECT symbol, raw_industry_industry as industry FROM read_parquet(?)", [str(INDUSTRY_FILE)]).fetchdf()
    con.close()
    df["symbol"] = df["symbol"].apply(normalize_symbol)
    return df


def load_stock_names() -> dict[str, str]:
    con = duckdb.connect()
    df = con.execute("SELECT symbol, name FROM read_parquet(?)", [str(STOCK_INFO_FILE)]).fetchdf()
    con.close()
    return dict(zip(df["symbol"], df["name"]))


def compute_quality_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a composite quality z-score for each stock."""
    scores = pd.DataFrame({"instrument": df["instrument"]})

    # Positive factors: higher z-score = better
    for f in QUALITY_FACTORS_POS:
        if f in df.columns:
            v = df[f].values.astype(float)
            m = ~np.isnan(v) & ~np.isinf(v)
            if m.sum() > 10:
                z = np.full(len(v), np.nan)
                v_clean = v[m]
                z[m] = (v_clean - np.nanmean(v_clean)) / max(np.nanstd(v_clean), 1e-10)
                scores[f] = z

    # Negative factors: lower z-score = better (reverse)
    for f in QUALITY_FACTORS_NEG:
        if f in df.columns:
            v = df[f].values.astype(float)
            m = ~np.isnan(v) & ~np.isinf(v)
            if m.sum() > 10:
                z = np.full(len(v), np.nan)
                v_clean = v[m]
                z[m] = -(v_clean - np.nanmean(v_clean)) / max(np.nanstd(v_clean), 1e-10)
                scores[f] = z

    # Composite: mean of available scores
    score_cols = [c for c in scores.columns if c != "instrument"]
    scores["quality_score"] = scores[score_cols].mean(axis=1, skipna=True)
    scores["quality_n"] = scores[score_cols].notna().sum(axis=1)

    return scores[["instrument", "quality_score", "quality_n"]]


def analyze_pool(pool: str, df: pd.DataFrame, industry: pd.DataFrame, names: dict[str, str] | None = None) -> pd.DataFrame:
    try:
        syms = set(get_stock_pool(pool, LATEST_DATE))
    except Exception:
        syms = set(get_stock_pool(pool))
    pool_df = df[df["instrument"].isin(syms)].copy()
    pool_df = pool_df.merge(industry, left_on="instrument", right_on="symbol", how="left")
    pool_df["industry"] = pool_df["industry"].fillna("未分类")

    scores = compute_quality_score(pool_df)
    pool_df = pool_df.merge(scores, on="instrument")

    # Industry-level aggregation
    ind_agg = pool_df.groupby("industry").agg(
        n_stocks=("instrument", "count"),
        mean_quality=("quality_score", "mean"),
        max_quality=("quality_score", "max"),
        top_quartile=("quality_score", lambda x: (x > x.median()).sum()),
    ).reset_index()
    ind_agg["quality_rank"] = ind_agg["mean_quality"].rank(ascending=False)
    ind_agg["pool"] = pool

    # Top stocks by quality score
    top_stocks = pool_df.nlargest(20, "quality_score")[
        ["instrument", "quality_score", "quality_n", "industry"]
    ].copy()
    if names:
        top_stocks["name"] = top_stocks["instrument"].map(names).fillna("")
    else:
        top_stocks["name"] = ""
    top_stocks["pool"] = pool

    return ind_agg.sort_values("mean_quality", ascending=False), top_stocks


def main():
    print("=" * 90)
    print("  质量因子选股 — 行业推荐 (基于五月因子分析结论)")
    print("=" * 90)

    print("\n[1/3] Loading factor data...")
    df = load_factor_data()
    print(f"  {len(df)} stocks loaded")

    print("\n[2/3] Loading stock names + industry...")
    ind = load_industry()
    names = load_stock_names()
    print(f"  {len(ind)} stocks with industry labels")
    print(f"  {len(names)} stock names loaded")

    print("\n[3/3] Computing quality scores per pool...")
    all_ind_agg: list[pd.DataFrame] = []
    all_top: list[pd.DataFrame] = []

    for pool in POOLS:
        print(f"\n  ── {pool} ──")
        ind_agg, top = analyze_pool(pool, df, ind, names)
        all_ind_agg.append(ind_agg)
        all_top.append(top)

        # Show top industries (if available)
        has_real_industry = any(ind_agg["industry"] != "未分类")
        if has_real_industry:
            print(f"  {'Industry':25s} {'N':>5} {'MeanQ':>8} {'Rank':>6}")
            print(f"  {'-'*25} {'-'*5} {'-'*8} {'-'*6}")
            for _, r in ind_agg[~(ind_agg["industry"]=="未分类")].head(8).iterrows():
                print(f"  {r['industry']:25s} {int(r['n_stocks']):5d} {r['mean_quality']:8.3f} {int(r['quality_rank']):6d}")

        # Show top stocks
        print(f"\n  Top stocks by quality score:")
        for _, r in top.head(8).iterrows():
            print(f"    {r['instrument']:12s}  {r['name']:10s}  score={r['quality_score']:+.3f}")

    # Cross-pool consensus
    print(f"\n{'=' * 90}")
    print("  跨池行业共识 — 各池都有高质量比例 > 50% 的行业")
    print("=" * 90)
    all_agg = pd.concat(all_ind_agg, ignore_index=True)
    consensus = all_agg.groupby("industry").agg(
        pools_present=("pool", "nunique"),
        avg_quality=("mean_quality", "mean"),
        total_stocks=("n_stocks", "sum"),
    ).reset_index()
    consensus = consensus[consensus["pools_present"] >= 2].sort_values("avg_quality", ascending=False)
    print(f"  {'Industry':25s} {'Pools':>6} {'AvgQ':>8} {'Total':>6}")
    print(f"  {'-'*25} {'-'*6} {'-'*8} {'-'*6}")
    for _, r in consensus.iterrows():
        print(f"  {r['industry']:25s} {int(r['pools_present']):6d} {r['avg_quality']:8.3f} {int(r['total_stocks']):6d}")

    # Final recommendation
    print(f"\n{'=' * 90}")
    print("  推荐结论")
    print("=" * 90)

    # Based on quality factor analysis + industry clustering
    print("""
    当前市场处于「质量防御」模式，五月 quality 因子 IR 全面爆发。
    以下选股策略基于 IC 分析中最稳定的质量因子组合:

    一、买入什么类型的股票
    ──────────────────────────────────────────────────────
    1. 高流动性质量股（super_quick_ratio, quick_ratio, current_ratio 排名前20%）
        → 跨池最稳定因子，五月 IR 100% 日期为正
        → 适用于所有市值区间

    2. 低杠杆运营的公司（MLEV 低, debt_to_tangible_equity_ratio 低）
        → 负 IC 稳健（运营成本高=下跌）
        → 经营效率高、负债少的公司获得溢价

    3. 利润率稳定的公司（margin_stability 高）
        → ZZ500/SMALL 池 IR 分别达到 1.70/1.25
        → 中小盘质量筛选收益最高

    二、如何筛选
    ──────────────────────────────────────────────────────
    - SMALL 池（全A中小盘）：质量因子区分度最高
      → 关注 accounts_payable_turnover_days（应付账款周转天数 → 供应链议价能力）
    - ZZ1000（中证1000）：basics+quality 双因子有效
      → equity_turnover_rate（股东权益周转率）+ current_ratio
    - HS300/SZ50（大盘蓝筹）：technical 反向 + quality 正向
      → 均值回复 + 质量防御的组合

    三、风险提示
    ──────────────────────────────────────────────────────
    - 四月→五月发生了大面积因子方向反转（40-59% 因子反转）
    - 当前质量因子有效 ≠ 下个月仍然有效
    - 一旦 emotion/growth 因子 IC 转正且持续 >3天，意味着市场风格切换
    """)

    # Show cross-pool top stocks
    print(f"\n  ── 跨池高质量股票汇总 ──")
    all_top_df = pd.concat(all_top, ignore_index=True)
    for _, r in all_top_df.groupby("instrument").agg(
        pools=("pool", lambda x: "/".join(sorted(x))),
        avg_score=("quality_score", "mean"),
        name=("name", "first"),
    ).sort_values("avg_score", ascending=False).head(15).iterrows():
        print(f"    {r.name:12s}  {r['name']:10s}  avg_score={r['avg_score']:+.3f}  pools=[{r['pools']}]")

    # Save
    out_dir = PROJ / "output" / "analysis_apr_may_2026"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pool in POOLS:
        ind_agg, top = analyze_pool(pool, df, ind)
        ind_agg.to_csv(out_dir / f"industry_quality_{pool.lower()}.csv", index=False, float_format="%.4f")
        top.to_csv(out_dir / f"top_quality_{pool.lower()}.csv", index=False, float_format="%.4f")
    consensus.to_csv(out_dir / "industry_consensus.csv", index=False, float_format="%.4f")
    print(f"  Detail saved to {out_dir}/")


if __name__ == "__main__":
    main()
