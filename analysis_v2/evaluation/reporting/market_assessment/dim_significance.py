"""
维度显著性检验 (dim_significance.py)

复用: scripts/merged_dim_alpha_analysis.py 中的显著性检验逻辑。
从 merged_daily_alpha.csv 中读取 13 维日 alpha，运行全期 t-test + FDR + 滚动显著性。

输出: data_cache/evaluation/market_analysis/<run_id>/significance_summary.csv

使用方法:
    from analysis_v2.evaluation.reporting.market_assessment.dim_significance import run_all
    result = run_all()
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.evaluation.statistics.significance.fdr import FDRController

from . import (
    DIMENSION_8,
    DIMENSION_13,
    DIMENSION_DEPRECATED,
    INPUT_DIR,
    create_output_dir,
)

logger = logging.getLogger(__name__)

ALPHA_FILE = INPUT_DIR / "merged_daily_alpha.csv"
# Active tech columns (subset that exists in data)
_TECH_ALL = ["Defense", "Alpha", "Theme", "Activity", "Oscillator"]


def load_alpha() -> pd.DataFrame:
    """Load and clean merged daily alpha."""
    if not ALPHA_FILE.exists():
        logger.warning("%s not found; returning empty DataFrame.", ALPHA_FILE)
        return pd.DataFrame()
    df = pd.read_csv(ALPHA_FILE, parse_dates=["date"]).set_index("date")
    # Remove bad days (5+ dims identical due to NaN placeholder bug)
    _tech_cols = [c for c in _TECH_ALL if c in df.columns]
    bad = (
        df[_tech_cols].apply(lambda r: r.nunique() == 1, axis=1)
        if _tech_cols
        else pd.Series(False, index=df.index)
    )
    clean = df[~bad]
    logger.info(
        "alpha: %d days cleaned from %d (removed %d bad days)",
        len(clean),
        len(df),
        bad.sum(),
    )
    return clean


def t_test_1samp(series: pd.Series) -> dict:
    s = series.dropna()
    if len(s) < 10:
        return {}
    if s.std() == 0:
        return {}
    t, p = stats.ttest_1samp(s, 0)
    return {
        "n": len(s),
        "mean": s.mean(),
        "std": s.std(),
        "cumulative": s.sum(),
        "t": t,
        "p": p,
        "pct_positive": (s > 0).mean(),
    }


def rolling_significance(series: pd.Series, window: int = 24) -> dict:
    s = series.dropna()
    if len(s) < window + 5 or s.std() == 0:
        return {"nom_windows": 0, "fdr_windows": 0, "total_windows": 0}
    p_vals = []
    for i in range(window, len(s) + 1):
        _, p = stats.ttest_1samp(s.iloc[i - window : i], 0)
        p_vals.append(p)
    total = len(p_vals)
    nom = sum(1 for p in p_vals if p < 0.05)
    controller = FDRController()
    fdr_result = controller.correct_multiple_testing(
        p_vals, method="benjamini_hochberg"
    )
    fdr = int(fdr_result.num_rejected)
    return {"nom_windows": nom, "fdr_windows": fdr, "total_windows": total}


def run_significance(
    dims: list[str] | None = None, alpha: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Run full-period t-test + FDR for specified dims."""
    if alpha is None:
        alpha = load_alpha()
    if dims is None:
        dims = [d for d in DIMENSION_13 if d in alpha.columns]

    rows = []
    for d in dims:
        if d not in alpha.columns:
            continue
        t_res = t_test_1samp(alpha[d])
        r_res = rolling_significance(alpha[d])
        if not t_res:
            continue
        rows.append({"dim": d, **t_res, **r_res})

    df = pd.DataFrame(rows)
    if df.empty or "p" not in df.columns:
        return df
    df = df.dropna(subset=["p"])
    if df.empty:
        return df

    controller = FDRController()
    fdr_result = controller.correct_multiple_testing(
        df["p"].tolist(), method="benjamini_hochberg"
    )
    df["fdr_q"] = fdr_result.corrected_pvalues
    df["fdr_sig"] = fdr_result.rejected
    df["nom_sig"] = df["p"] < 0.05
    return df


def run_all(out_dir: Path | None = None) -> dict:
    """Run full market assessment: significance + framework + PCA + clusters.

    Args:
        out_dir: 输出目录，None 则自动创建新目录。
    """
    if out_dir is None:
        out_dir = create_output_dir("market_analysis")

    logger.info("=" * 60)
    logger.info("Market Assessment — Dimension Significance")
    logger.info("  Output: %s", out_dir)
    logger.info("=" * 60)

    alpha = load_alpha()

    # Significance for all 13 + 8 dimension subsets
    sig_all = run_significance(DIMENSION_13, alpha)
    sig_8 = (
        sig_all[sig_all["dim"].isin(DIMENSION_8)].reset_index(drop=True)
        if len(sig_all)
        else pd.DataFrame()
    )
    sig_dep = (
        sig_all[sig_all["dim"].isin(DIMENSION_DEPRECATED)].reset_index(drop=True)
        if len(sig_all)
        else pd.DataFrame()
    )

    logger.info("\n8 维度显著性:")
    for _, r in sig_8.iterrows() if len(sig_8) else []:
        logger.info(
            "  %-12s  mean=%+.2fbp  t=%+.3f  p=%.2e  FDR=%s  rolling_nom=%d/%d",
            r["dim"],
            r["mean"] * 10000,
            r["t"],
            r["p"],
            "YES" if r["fdr_sig"] else "no",
            r["nom_windows"],
            r["total_windows"],
        )

    logger.info("\n废弃维度显著性:")
    for _, r in sig_dep.iterrows() if len(sig_dep) else []:
        logger.info(
            "  %-12s  mean=%+.2fbp  t=%+.3f  FDR=%s",
            r["dim"],
            r["mean"] * 10000,
            r["t"],
            "YES" if r["fdr_sig"] else "no",
        )

    # PCA on daily returns
    logger.info("\n8 维 PCA (日收益率):")
    use = [d for d in DIMENSION_8 if d in alpha.columns]
    X = alpha[use].dropna().values
    if len(X) > 10:
        from sklearn.decomposition import PCA

        pca = PCA().fit(X)
        evr = pca.explained_variance_ratio_
        logger.info(
            "  PC1=%.1f%%  PC2=%.1f%%  PC3=%.1f%%  cum_3pc=%.1f%%",
            evr[0] * 100,
            evr[1] * 100,
            evr[2] * 100,
            evr[:3].sum() * 100,
        )
        logger.info("  有效维度(90%%): %d", int((np.cumsum(evr) >= 0.9).argmax() + 1))

    sig_all.to_csv(out_dir / "significance_summary.csv", index=False)
    logger.info("Saved %s/significance_summary.csv (%d rows)", out_dir, len(sig_all))
    return {"sig_all": sig_all, "sig_8": sig_8, "sig_dep": sig_dep}


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    run_all()
