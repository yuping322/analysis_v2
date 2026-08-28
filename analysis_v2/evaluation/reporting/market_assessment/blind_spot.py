"""
盲点验证 (blind_spot.py)

复用: scripts/validate_blind_spots.py 中的验证逻辑。
从 INPUT_DIR (= data_cache/temp/evaluation/market_analysis/) 读取已有的盲点验证结果。

使用方法:
    from analysis_v2.evaluation.reporting.market_assessment.blind_spot import validate
    result = validate()
"""

from __future__ import annotations

import logging

import pandas as pd
from statsmodels.stats.multitest import multipletests

from . import INPUT_DIR

logger = logging.getLogger(__name__)

BLIND_DIR = INPUT_DIR / "blind_spot_validation"


def validate() -> dict:
    """Load existing blind spot validation results and summarize."""
    logger.info("%s", "=" * 70)
    logger.info("Blind Spot Validation Summary")
    logger.info("%s", "=" * 70)

    result = {}

    corr_file = BLIND_DIR / "blind_spot_correlation.csv"
    if corr_file.exists():
        df = pd.read_csv(corr_file)
        logger.info("\n盲点验证汇总 (8 盲点 x 13 维):")
        for bs in df["blind_spot"].unique():
            s = df[df["blind_spot"] == bs].dropna(subset=["t"])
            nf = int((s["p"] < 0.05).sum())
            nt = len(s)
            nfdr = 0
            if nt > 0 and s["p"].notna().any():
                pvals = s["p"].dropna().values
                if len(pvals) > 0:
                    _, q, _, _ = multipletests(pvals, method="fdr_bh")
                    nfdr = int((q < 0.05).sum())
            v = "✅ 有效(FDR)" if nfdr >= 1 else ("⚠️ 弱(Nom)" if nf >= 1 else "❌ 无效")
            best = ""
            if len(s) and s["t"].notna().any():
                best_row = s.loc[s["t"].abs().idxmax()]
                best = f"best={best_row['dim']} r={best_row['r']:+.3f}"
            logger.info("  %-20s  %s  (%d/%d FDR)  %s", bs, v, nfdr, nt, best)
        result["n_blind_spots"] = int(df["blind_spot"].nunique())
        result["has_industry_sig"] = bool(
            (df[df["blind_spot"] == "industry_topbot"]["p"] < 0.05 / 13).any()
            if "industry_topbot" in df["blind_spot"].values
            else False
        )
    else:
        logger.warning(
            "blind_spot_correlation.csv not found. Run scripts/validate_blind_spots.py first."
        )

    # Market regime distribution check
    logger.info("\n市场状态分布 (regime):")
    alpha_file = INPUT_DIR / "merged_daily_alpha.csv"
    if alpha_file.exists():
        alpha = pd.read_csv(alpha_file, parse_dates=["date"], nrows=0)
        logger.info(
            "  merged_daily_alpha.csv: %d dims available", len(alpha.columns) - 1
        )
    else:
        logger.warning(
            "merged_daily_alpha.csv not found. Run scripts/validate_blind_spots.py first."
        )

    if not result:
        logger.warning("  blind_spot: empty result (input data may not exist)")
    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    validate()
