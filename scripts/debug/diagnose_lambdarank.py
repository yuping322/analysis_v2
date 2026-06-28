"""Diagnose why LambdaRank overlay produces negative IC."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from analysis_v2.ml.v2.synthesis.residual_overlay import ResidualGBDTOverlay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

CACHE_DIR = PROJECT_ROOT / "output" / "debug" / "v2_temporal_lambdarank" / "cache"


def main() -> None:
    S_temp = pd.read_parquet(CACHE_DIR / "S_temp.parquet")
    y_temp = pd.read_parquet(CACHE_DIR / "y_temp.parquet").squeeze()
    X_temp = pd.read_parquet(CACHE_DIR / "X_temp.parquet")

    dates = sorted(S_temp.index.get_level_values("date").unique())
    n_dates = len(dates)
    train_end = int(n_dates * 0.6)
    train_dates = dates[:train_end]
    test_dates = dates[train_end + 1 : train_end + 21]

    S_train = S_temp[S_temp.index.get_level_values("date").isin(train_dates)]
    S_test = S_temp[S_temp.index.get_level_values("date").isin(test_dates)]
    y_train = y_temp[y_temp.index.isin(S_train.index)]
    y_test = y_temp[y_temp.index.isin(S_test.index)]
    X_train = X_temp[X_temp.index.get_level_values("date").isin(train_dates)]
    X_test = X_temp[X_temp.index.get_level_values("date").isin(test_dates)]

    # L4
    l4 = CrossFamilyModel()
    l4.fit(S_train, y_train, best_alpha=1.0, best_l1_ratio=0.0)
    alpha_linear_train = l4.predict(S_train)
    alpha_linear_test = l4.predict(S_test)

    # Residual target
    common = alpha_linear_train.index.intersection(y_train.index)
    residual = y_train.loc[common] - alpha_linear_train.loc[common]

    logger.info("Train dates: %s to %s", train_dates[0], train_dates[-1])
    logger.info("Test dates: %s to %s", test_dates[0], test_dates[-1])
    logger.info("Train samples: %d, test samples: %d", len(S_train), len(S_test))
    logger.info(
        "L4 train IC: %.4f",
        _rank_ic(alpha_linear_train, y_train),
    )
    logger.info(
        "L4 test IC: %.4f",
        _rank_ic(alpha_linear_test, y_test),
    )

    # Regression overlay
    reg = ResidualGBDTOverlay(eta=0.10, enabled=True, objective="regression")
    reg.fit(X_train, alpha_linear_train, y_train)
    alpha_reg_test = reg.predict(X_test, alpha_linear_test)
    logger.info(
        "Regression overlay test IC: %.4f",
        _rank_ic(alpha_reg_test, y_test),
    )

    # LambdaRank overlay
    rank = ResidualGBDTOverlay(eta=0.10, enabled=True, objective="lambdarank")
    rank.fit(X_train, alpha_linear_train, y_train)
    alpha_rank_test = rank.predict(X_test, alpha_linear_test)
    logger.info(
        "LambdaRank overlay test IC: %.4f",
        _rank_ic(alpha_rank_test, y_test),
    )

    # Diagnostic: correlation of alpha_nl with residual and with return
    X_test_aligned = X_test.reindex(alpha_linear_test.index).fillna(0)
    nl_reg = pd.Series(reg._model.predict(X_test_aligned.values), index=alpha_linear_test.index)
    nl_rank = pd.Series(rank._model.predict(X_test_aligned.values), index=alpha_linear_test.index)

    residual_test = y_test.loc[common.intersection(y_test.index)] - alpha_linear_test.loc[
        common.intersection(alpha_linear_test.index)
    ]

    logger.info("--- Diagnostics ---")
    logger.info("nl_reg vs residual (test): %.4f", _safe_corr(nl_reg, residual_test))
    logger.info("nl_reg vs y_test (test): %.4f", _safe_corr(nl_reg, y_test))
    logger.info("nl_rank vs residual (test): %.4f", _safe_corr(nl_rank, residual_test))
    logger.info("nl_rank vs y_test (test): %.4f", _safe_corr(nl_rank, y_test))

    # Train diagnostics
    X_train_aligned = X_train.reindex(alpha_linear_train.index).fillna(0)
    nl_rank_train = pd.Series(
        rank._model.predict(X_train_aligned.values), index=alpha_linear_train.index
    )
    logger.info("nl_rank vs residual (train): %.4f", _safe_corr(nl_rank_train, residual))
    logger.info("nl_rank vs y_train (train): %.4f", _safe_corr(nl_rank_train, y_train))

    # Distribution of binned residual labels
    r_valid = residual.dropna()
    r_binned = r_valid.groupby(level="date").transform(
        lambda s: pd.qcut(s, q=5, labels=False, duplicates="drop")
    )
    logger.info("Binned residual label distribution:\n%s", r_binned.value_counts().sort_index())

    # Per-date test IC
    test_ics = []
    for d in test_dates:
        a_d = alpha_rank_test.xs(d, level="date")
        y_d = y_test.xs(d, level="date")
        both = a_d.index.intersection(y_d.index)
        if len(both) >= 5:
            ic, _ = stats.spearmanr(a_d.loc[both], y_d.loc[both])
            test_ics.append((d, ic))
    logger.info("Per-date LambdaRank test IC (first 10):")
    for d, ic in test_ics[:10]:
        logger.info("  %s: %.4f", d, ic)


def _rank_ic(a: pd.Series, y: pd.Series) -> float:
    common = a.index.intersection(y.index)
    a = a.loc[common].dropna()
    y = y.loc[common].dropna()
    common2 = a.index.intersection(y.index)
    if len(common2) < 5:
        return float("nan")
    corr, _ = stats.spearmanr(a.loc[common2], y.loc[common2])
    return float(corr)


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    a = a.loc[common].dropna()
    b = b.loc[common].dropna()
    common2 = a.index.intersection(b.index)
    if len(common2) < 5:
        return float("nan")
    corr, _ = stats.spearmanr(a.loc[common2], b.loc[common2])
    return float(corr)


if __name__ == "__main__":
    main()
