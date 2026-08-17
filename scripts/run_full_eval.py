"""Full evaluation pipeline:
1. Load market panel
2. Iterate all factors from FactorCache.list_available (parallel)
3. Run fast_ic_eval in chunks
4. Concat all results → results_all.csv
5. Pickle panels for Top-N (so Gate can re-load without re-reading)
6. Generate report.md
"""

from __future__ import annotations

import logging
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("full_eval")
t0 = time.time()

START = "2026-01-05"
END = "2026-06-30"
OUT_DIR = Path("data_cache/temp/evaluation/full_scan_20260708")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHUNK = 100  # factors per chunk


# ------------------------------------------------------------
# Worker (subprocess): load one factor, return IC + coverage
# ------------------------------------------------------------
def _eval_one(name: str) -> dict | None:
    """In-subprocess: load factor + compute IC against next-day returns.

    next-day returns are computed from close panel saved to disk by parent.
    """
    try:
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        # Load close panel
        close_path = OUT_DIR / "close_panel.pkl"
        with close_path.open("rb") as f:
            close = pickle.load(f)
        rets = close.pct_change().shift(-1)

        f = cache.get(name, START, END)
        if f is None or f.empty or f.notna().sum().sum() == 0:
            return None

        # Align columns
        common_s = f.columns.intersection(rets.columns)
        common_d = f.index.intersection(rets.index)
        if len(common_d) < 10 or len(common_s) < 30:
            return None
        fa = f.loc[common_d, common_s]
        ra = rets.loc[common_d, common_s]

        # Cross-sectional rank IC per date
        from scipy.stats import spearmanr

        ic_list = []
        for d in fa.index:
            f_row = fa.loc[d].dropna()
            r_row = ra.loc[d].dropna()
            common = f_row.index.intersection(r_row.index)
            if len(common) >= 30:
                ic, _ = spearmanr(f_row.loc[common].rank(), r_row.loc[common].rank())
                if not np.isnan(ic):
                    ic_list.append(ic)
        if len(ic_list) < 10:
            return None

        ic_arr = np.array(ic_list)
        ic_mean = ic_arr.mean()
        ic_std = ic_arr.std(ddof=1)
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0
        t_stat = ic_mean / (ic_std / np.sqrt(len(ic_arr))) if ic_std > 0 else 0
        score = max(0, min(100, abs(ic_ir) * 100 + abs(ic_mean) * 200))
        return {
            "factor": name,
            "n_dates": len(ic_list),
            "n_stocks": int(fa.notna().sum().mean()),
            "ic_mean": float(ic_mean),
            "ic_std": float(ic_std),
            "ic_ir": float(ic_ir),
            "t_stat": float(t_stat),
            "score": float(score),
        }
    except Exception as e:
        return {"factor": name, "error": str(e)[:80]}


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    from analysis_v2.core import FactorCache

    # 1. Save close panel to disk for subprocesses
    cache = FactorCache()
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    rets = close.pct_change().shift(-1)
    logger.info(f"Close: {close.shape}")

    # Make sure all symbols are lowercase
    close.columns = close.columns.str.lower()
    rets.columns = rets.columns.str.lower()

    with (OUT_DIR / "close_panel.pkl").open("wb") as f:
        pickle.dump(close, f)
    logger.info("Saved close panel for subprocesses")

    # 2. Get all factor names (from FactorCache listing)
    import glob

    import pyarrow.parquet as pq

    files = sorted(
        glob.glob("data_cache/factors/consolidated_v3/2026/factors_*.parquet")
    )
    s = pq.read_schema(files[0])
    meta = {
        "date",
        "symbol",
        "__fragment_index",
        "__batch_index",
        "__last_in_fragment",
        "__filename",
    }
    all_names = [c for c in s.names if c not in meta]
    # Also supplement with FactorCache listing
    avail = cache.list_available(START, END)
    extra = [n for n in avail if n not in all_names]
    all_names.extend(extra)
    # Dedup
    seen = set()
    deduped = []
    for n in all_names:
        if n not in seen:
            seen.add(n)
            deduped.append(n)
    all_names = deduped
    logger.info(f"Total factor candidates: {len(all_names)}")

    # 3. Parallel evaluation
    all_results = []
    completed = 0
    chunk_start_idx = 0

    # Use ProcessPoolExecutor with 6 workers
    N_WORKERS = 6
    logger.info(f"Starting parallel eval with {N_WORKERS} workers...")

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(_eval_one, name): name for name in all_names}
        for fut in as_completed(futures):
            completed += 1
            try:
                r = fut.result()
                if r is not None and "error" not in r:
                    all_results.append(r)
            except Exception as e:
                pass
            if completed % 100 == 0:
                logger.info(
                    f"  [{completed}/{len(all_names)}] {len(all_results)} valid, "
                    f"{time.time() - t0:.0f}s"
                )

    logger.info(f"Eval done: {len(all_results)} valid results")

    # 4. Save
    results_df = pd.DataFrame(all_results)
    if not results_df.empty:
        results_df = results_df.sort_values("score", ascending=False).reset_index(
            drop=True
        )
        results_df.to_csv(OUT_DIR / "results_all.csv", index=False)
        logger.info(f"Saved {len(results_df)} results to {OUT_DIR / 'results_all.csv'}")

        # Print top 30
        print("\n=== Top 30 by score ===")
        print(
            results_df.head(30)[
                ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
            ].to_string()
        )

        # Print top 30 by |IC_IR|
        print("\n=== Top 30 by |IC_IR| ===")
        top_ir = results_df.reindex(
            results_df["ic_ir"].abs().sort_values(ascending=False).index
        ).head(30)
        print(
            top_ir[
                ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
            ].to_string()
        )

        # Category stats
        def cat(name: str) -> str:
            if name.startswith("talib_"):
                return "talib"
            if name.startswith("gs_"):
                return "gs_quant"
            if name.startswith("raw_valuation_"):
                return "valuation"
            if name.startswith("raw_money_flow_"):
                return "money_flow"
            if name.startswith("raw_financial_"):
                return "financial"
            if name.startswith("raw_daily_"):
                return "raw_daily_lag"
            if name.startswith(
                (
                    "ma_",
                    "ema",
                    "mac",
                    "bias_",
                    "boll_",
                    "trix",
                    "cci",
                    "rsi",
                    "willr",
                    "aroon",
                    "atr",
                    "force_index",
                    "mfi",
                    "cmf",
                    "obv",
                )
            ):
                return "technical"
            if name.startswith(
                (
                    "mom",
                    "roc",
                    "momentum_",
                    "reversal_",
                    "price_",
                    "log_return_",
                    "price_change_",
                    "reverse_",
                    "close_",
                    "high_low",
                    "distance_",
                    "breakout_",
                )
            ):
                return "momentum"
            if name.startswith(("volatility_", "vol_", "variance")):
                return "volatility"
            if name.startswith(
                (
                    "volume_",
                    "turnover",
                    "davol_",
                    "tvma",
                    "tvstd",
                    "vroc",
                    "vpin",
                    "vwap",
                    "vwma",
                    "vema",
                    "vmacd",
                    "vdea",
                    "vdiff",
                    "vosc",
                    "wvad",
                )
            ):
                return "volume"
            if name.startswith(
                ("defense_", "dim_", "liquidity_amihud", "bab", "bps", "cfp", "pbratio")
            ):
                return "defense"
            if name.startswith(
                ("yoy_", "roe_", "roa_", "ocfp", "altman", "m_score", "f_score")
            ):
                return "financial"
            if name in (
                "gdp_yoy",
                "m1_yoy",
                "m1_m2_gap",
                "shibor_1w",
                "shibor_3m",
                "shibor_overnight",
            ):
                return "macro"
            if name in (
                "agriculture_forestry_fishery",
                "mining",
                "chemical",
                "steel",
                "banking",
                "automobile",
            ):
                return "industry"
            if name in (
                "size",
                "non_linear_size",
                "non_linear_size_cs",
                "natural_log_of_market_cap",
            ):
                return "size"
            if name.startswith("a_"):
                return "alpha_short"
            return "other"

        results_df["category"] = results_df["factor"].apply(cat)
        cat_stats = (
            results_df.groupby("category")
            .agg(
                n=("factor", "count"),
                best_score=("score", "max"),
                best_ir=("ic_ir", lambda x: x.abs().max()),
                mean_abs_ic=("ic_mean", lambda x: x.abs().mean()),
            )
            .sort_values("best_score", ascending=False)
        )
        print("\n=== Category breakdown ===")
        print(cat_stats.to_string())

        # Save report
        with (OUT_DIR / "report.md").open("w") as f:
            f.write("# 全量因子 IC 扫描报告 (2026-01-05 ~ 2026-06-30)\n\n")
            f.write(f"- 扫描因子数: {len(all_names)}\n")
            f.write(f"- 有效 IC 结果: {len(results_df)}\n")
            f.write(f"- 耗时: {time.time() - t0:.0f}s\n\n")
            f.write("## Top 30 by score\n\n")
            f.write(
                results_df.head(30)[
                    ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
                ].to_markdown(index=False)
            )
            f.write("\n\n## Top 30 by |IC_IR|\n\n")
            f.write(
                top_ir[
                    ["factor", "n_dates", "n_stocks", "ic_mean", "ic_ir", "score"]
                ].to_markdown(index=False)
            )
            f.write("\n\n## Category breakdown\n\n")
            f.write(cat_stats.to_markdown())
        logger.info(f"Report written to {OUT_DIR / 'report.md'}")

    logger.info(f"=== Total: {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
