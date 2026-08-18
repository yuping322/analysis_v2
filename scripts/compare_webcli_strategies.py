#!/usr/bin/env python3
"""
Compare 3 webcli strategies vs 98 platform strategies using real market data.

Strategy implementations:
  WC1_SmallCap   (43小市值再优化): SME board, smallest 6 by market cap
  WC2_HighWinRate (68胜率策略):    SME board, smallest 7 by circ_mv, HS300 timing
  WC3_EtfRotation (窄基ETF轮动):   14-ETF momentum rotation (if data available)

Periods: 2024全年, 2025H1, 2025H2, 2026H1
Rebalances: 5d, 10d, 20d

Usage:
    uv run python3 scripts/compare_webcli_strategies.py
"""

from __future__ import annotations

import json
import logging
import time
import warnings

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR, MARKET_DATA_DIR
from analysis_v2.ml.platform.components.backtest.long_only import run_bt
from analysis_v2.ml.platform.data.data_adapter import _load_daily, load_raw_market_data

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("compare_webcli")

OUTPUT_DIR = CACHE_DIR / "temp" / "research"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────
PERIODS = [
    ("2024全年", "2024-01-02", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]
REBALANCES = ["5d", "10d", "20d"]
COST_BP = 0.8

SME_PREFIXES = {"002", "003"}
CIRC_MV_MIN = 50_000  # 5亿 in 万元
CIRC_MV_MAX = 3_000_000  # 300亿 in 万元


# ── Data Loading ────────────────────────────────────────────────────────


def load_sme_market_data(
    start_ymd: str = "2024-01-02",
    end_ymd: str = "2026-06-30",
) -> dict:
    """Load market data and restrict to SME board stocks."""
    logger.info("Loading market data %s -> %s...", start_ymd, end_ymd)
    panels = load_raw_market_data(start_ymd=start_ymd, end_ymd=end_ymd)

    # Identify SME board stocks (close panel uses lowercase symbols)
    stock_info_path = MARKET_DATA_DIR / "meta" / "stock_info" / "stock_info.parquet"
    ts_col = panels["close"].columns
    if stock_info_path.exists():
        info = pd.read_parquet(stock_info_path)
        info["prefix"] = info.iloc[:, 0].str[:3]
        sme_codes_upper = info[info["prefix"].isin(SME_PREFIXES)].iloc[:, 0].tolist()
        # Convert to lowercase to match close panel
        sme_codes = [c.lower() for c in sme_codes_upper]
    else:
        sme_codes = [c for c in ts_col if c[:3] in SME_PREFIXES]

    sme_cols = sorted(set(sme_codes) & set(ts_col))
    logger.info("SME board stocks: %d out of %d", len(sme_cols), len(ts_col))

    for key in [
        "close",
        "circ_mv",
        "high",
        "low",
        "volume",
        "amount",
        "pb",
        "turnover_rate_f",
        "large_net_inflow",
        "dv_ttm",
        "pe_ratio",
    ]:
        if key in panels and isinstance(panels[key], pd.DataFrame):
            avail = [c for c in sme_cols if c in panels[key].columns]
            panels[key] = panels[key][avail]

    # Load HS300 index for market timing
    logger.info("Loading HS300 index data...")
    try:
        idf = _load_daily("index_daily", start_ymd, end_ymd)
        hs300 = idf[
            idf["index_code"].str.upper().isin(["000300.SH", "000300.XSHG"])
        ].copy()
        hs300 = hs300.set_index("date")["close"].sort_index()
        hs300 = hs300.reindex(panels["close"].index).ffill()
        panels["hs300"] = hs300
        logger.info("HS300 data: %d rows", len(hs300))
    except Exception as e:
        logger.warning("Could not load HS300: %s", e)
        panels["hs300"] = None

    return panels


# ── Strategy Factor Builders ────────────────────────────────────────────


def build_wc1_smallcap_factor(panels: dict) -> pd.DataFrame:
    """43小市值再优化: -circ_mv with market-cap filter."""
    circ_mv = panels["circ_mv"].copy()
    mask = (circ_mv >= CIRC_MV_MIN) & (circ_mv <= CIRC_MV_MAX)
    return -circ_mv.where(mask, np.nan)


def build_wc2_highwinrate_factor(panels: dict) -> pd.DataFrame:
    """68胜率策略: -circ_mv * HS300 timing signal."""
    factor = -panels["circ_mv"].copy()

    if panels.get("hs300") is not None:
        hs300 = panels["hs300"]
        ma20 = hs300.rolling(20, min_periods=5).mean()
        timing = pd.Series(1.0, index=hs300.index)
        timing[hs300 < ma20] = 0.625  # 50/80 = cash buffer adjustment
        factor = factor.mul(timing, axis=0)
        logger.info(
            "HS300 timing: above MA20=%.1f%% of days", (hs300 >= ma20).mean() * 100
        )
    return factor


# ── ETF Strategy ────────────────────────────────────────────────────────


def try_load_etf_data() -> pd.DataFrame | None:
    """Try to load ETF price data for the 14 strategy ETFs."""
    etf_codes = [
        "161725.XSHE",
        "159992.XSHE",
        "560080.XSHG",
        "515700.XSHG",
        "515250.XSHG",
        "515790.XSHG",
        "515880.XSHG",
        "159819.XSHE",
        "512720.XSHG",
        "159740.XSHE",
        "159985.XSHE",
        "162411.XSHE",
        "518880.XSHG",
        "513100.XSHG",
    ]
    try:
        base = MARKET_DATA_DIR / "daily" / "etf_hist"
        files = sorted(base.glob("date=2024-*/data.parquet"))
        files += sorted(base.glob("date=2025-*/data.parquet"))
        files += sorted(base.glob("date=2026-*/data.parquet"))
        if not files:
            return None
        parts = []
        for f in files:
            df_part = pd.read_parquet(f)
            df_part["date"] = f.parent.name.replace("date=", "")
            parts.append(df_part)
        etf_df = pd.concat(parts, ignore_index=True)
        etf_df["date"] = pd.to_datetime(etf_df["date"])
        etf_df = etf_df[etf_df["etf_code"].isin(etf_codes)]
        if etf_df.empty:
            return None
        found = etf_df["etf_code"].unique()
        logger.info("Found ETF codes: %s", sorted(found))
        return etf_df
    except Exception as e:
        logger.warning("ETF data error: %s", e)
        return None


def _etf_momentum(prices: np.ndarray) -> float:
    """Momentum score = annualized_return * R² from log(price) regression."""
    valid = ~np.isnan(prices)
    if valid.sum() < 5:
        return -np.inf
    y = np.log(prices[valid])
    x = np.arange(len(y))
    try:
        slope = np.polyfit(x, y, 1)[0]
    except np.linalg.LinAlgError:
        return -np.inf
    annualized = np.exp(slope) ** 250 - 1
    y_pred = slope * x + (np.mean(y) - slope * np.mean(x))
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return annualized * r_sq


# ── Backtest Runner ─────────────────────────────────────────────────────


def run_webcli_backtests(panels: dict, etf_df: pd.DataFrame | None) -> dict:
    """Run backtests for all webcli strategies."""
    results: dict = {}

    strategies = {
        "WC1_SmallCap": {"factor_fn": build_wc1_smallcap_factor, "top_k": 6},
        "WC2_HighWinRate": {"factor_fn": build_wc2_highwinrate_factor, "top_k": 7},
    }

    for sname, sconfig in strategies.items():
        logger.info("Building factor for %s...", sname)
        factor = sconfig["factor_fn"](panels)

        results[sname] = {}
        for plabel, ps, pe in PERIODS:
            c_slice = panels["close"].loc[ps:pe]
            f_slice = factor.loc[ps:pe]
            results[sname][plabel] = {}
            for rebalance in REBALANCES:
                bt = run_bt(
                    close=c_slice,
                    factor=f_slice,
                    top_k=sconfig["top_k"],
                    rebalance=rebalance,
                    cost_bp=COST_BP,
                )
                results[sname][plabel][rebalance] = bt.to_dict()

        ann = results[sname]["2024全年"].get("20d", {}).get("annual_return", 0)
        logger.info("  %s: 2024全年 ann_ret=%.1f%%", sname, ann * 100)

    return results


# ── Load Platform Results ───────────────────────────────────────────────


def load_platform_results() -> pd.DataFrame | None:
    """Load existing 98-strategy comparison results."""
    base = CACHE_DIR / "temp" / "research" / "strategy_comparison_real_20260704_165824"
    for fmt in ["results.parquet", "results.csv"]:
        p = base / fmt
        if p.exists():
            df = pd.read_parquet(p) if fmt.endswith("parquet") else pd.read_csv(p)
            logger.info("Loaded platform results: %d rows", len(df))
            return df
    return None


# ── Report ──────────────────────────────────────────────────────────────


def print_report(webcli_results: dict, platform_df: pd.DataFrame | None):
    """Print comparison report."""
    # Collect webcli rows
    web_rows = []
    for sname, periods in webcli_results.items():
        for plabel, rebalances in periods.items():
            for rebalance, metrics in rebalances.items():
                if metrics:
                    web_rows.append(
                        {
                            "strategy": sname,
                            "period": plabel,
                            "rebalance": rebalance,
                            **metrics,
                        }
                    )
    web_df = pd.DataFrame(web_rows) if web_rows else pd.DataFrame()

    # Print webcli details
    print("\n" + "=" * 80)
    print("  WEBCLI STRATEGIES - DETAILED RESULTS")
    print("=" * 80)
    if not web_df.empty:
        for sname in sorted(web_df["strategy"].unique()):
            sd = web_df[web_df["strategy"] == sname]
            print(f"\n{'─' * 70}")
            print(f"  {sname}")
            print(f"{'─' * 70}")
            print(
                f"{'Period':<12} {'Reb':<6} {'AnnRet':>9} {'Sharpe':>8} {'MDD':>9} {'WinRate':>9}"
            )
            print("-" * 60)
            for _, row in sd.sort_values(["period", "rebalance"]).iterrows():
                print(
                    f"{row['period']:<12} {row['rebalance']:<6} "
                    f"{row['annual_return']:>8.1%} {row['sharpe_ratio']:>7.2f} "
                    f"{row['max_drawdown']:>8.1%} {row['win_rate']:>8.1%}"
                )

    # Compare with platform top 5
    print("\n" + "=" * 80)
    print("  COMPARISON: Webcli vs Platform Top 5 (20d rebalance)")
    print("=" * 80)

    if platform_df is not None:
        for period in ["2024全年", "2025H1", "2025H2", "2026H1"]:
            pm = (platform_df["period"] == period) & (platform_df["rebalance"] == "20d")
            plat_top = platform_df[pm].nlargest(5, "annual_return")
            wm = (web_df["period"] == period) & (web_df["rebalance"] == "20d")
            web_top = web_df[wm].sort_values("annual_return", ascending=False)

            print(f"\n  --- {period} (20d rebalance) ---")
            print(
                f"  {'Source':<8} {'Strategy':<28} {'AnnRet':>9} {'Sharpe':>8} {'MDD':>9}"
            )
            print(f"  {'-' * 62}")

            for _, row in web_top.iterrows():
                print(
                    f"  {'WEB':<8} {row['strategy']:<28} {row['annual_return']:>8.1%} "
                    f"{row['sharpe_ratio']:>7.2f} {row['max_drawdown']:>8.1%}"
                )

            for _, row in plat_top.iterrows():
                print(
                    f"  {'PLAT':<8} {row['strategy']:<28} {row['annual_return']:>8.1%} "
                    f"{row['sharpe_ratio']:>7.2f} {row['max_drawdown']:>8.1%}"
                )

    # JQ reference comparison
    print("\n" + "=" * 80)
    print("  REFERENCE: JQ Results vs Platform Webcli Run (20d)")
    print("=" * 80)
    print(
        f"  {'Strategy':<30} {'JQ AnnRet':>10} {'Plat AnnRet':>12} {'JQ Sharpe':>10} {'Plat Sharpe':>12}"
    )
    print(f"  {'-' * 74}")

    jq_ref = {
        "WC1_SmallCap": ("43小市值再优化", 0.9229, 3.02),
        "WC2_HighWinRate": ("68胜率策略", 0.3637, 1.36),
        "WC3_EtfRotation": ("窄基ETF轮动", 0.4617, 1.48),
    }

    for sname, (dname, jq_ann, jq_shp) in jq_ref.items():
        wm = (
            (web_df["strategy"] == sname)
            & (web_df["period"] == "2024全年")
            & (web_df["rebalance"] == "20d")
        )
        plat_ann = web_df.loc[wm, "annual_return"].iloc[0] if wm.any() else 0
        plat_shp = web_df.loc[wm, "sharpe_ratio"].iloc[0] if wm.any() else 0
        note = "" if wm.any() else " (no data)"
        print(
            f"  {dname:<30} {jq_ann:>9.1%} {plat_ann:>11.1%} {jq_shp:>9.2f} {plat_shp:>11.2f}{note}"
        )

    print(
        "\n  Note: JQ results are from 2014-2024, platform results are from 2024-2026."
    )
    print(
        "  Different time periods, universes, and methodologies affect comparability."
    )
    print(
        "  The platform run uses the same backtest engine (long-only, top-K, no stop-loss,"
    )
    print("  T+1 execution) for all strategies for fair comparison.")


# ── Main ────────────────────────────────────────────────────────────────


def main():
    t0 = time.time()

    # 1. Load data
    panels = load_sme_market_data()
    logger.info(
        "Data: %d dates, %d SME stocks", len(panels["close"]), panels["close"].shape[1]
    )

    # 2. Try ETF data
    etf_df = try_load_etf_data()
    if etf_df is not None and not etf_df.empty:
        logger.info("ETF data loaded: %d rows", len(etf_df))

    # 3. Run webcli backtests
    webcli_results = run_webcli_backtests(panels, etf_df)

    # 4. Load platform results
    platform_df = load_platform_results()

    # 5. Print report
    print_report(webcli_results, platform_df)

    # 6. Save results
    out_path = OUTPUT_DIR / "webcli_comparison"
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "results.json", "w") as f:
        json.dump(webcli_results, f, indent=2, default=str, ensure_ascii=False)
    logger.info("Results saved to %s", out_path)
    logger.info("Total time: %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
