"""
盲点验证 (blind_spot.py)

复用: scripts/validate_blind_spots.py 中的验证逻辑。

使用方法:
    from analysis_v2.evaluation.market_assessment.blind_spot import validate
    result = validate()

迁移来源:
    scripts/validate_blind_spots.py (353 行)
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import DIMENSION_8, DIMENSION_13

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
BLIND_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "market_analysis" / "blind_spot_validation"
ALPHA_FILE = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "market_analysis" / "merged_daily_alpha.csv"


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
                _, q, _, _ = multipletests(s["p"].fillna(1.0), method="fdr_bh")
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
            if "industry_topbot" in df["blind_spot"].values else False
        )
    else:
        logger.warning("blind_spot_correlation.csv not found. Run scripts/validate_blind_spots.py first.")

    # Market regime distribution check
    logger.info("\n市场状态分布 (regime):")
    alpha = pd.read_csv(ALPHA_FILE, parse_dates=["date"], nrows=0)
    logger.info("  merged_daily_alpha.csv: %d dims available", len(alpha.columns) - 1)

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    validate()
