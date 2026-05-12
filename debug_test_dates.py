"""Debug the test date range issue."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from analysis_v2.ml.v2.family.family_map import FAMILY_MAP
from analysis_v2.ml.v2.data.pit_panel import build_pit_panel, load_self_factor
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    impute_factors,
    standardize_factors,
    winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.intra_family import equal_rank_score
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from analysis_v2.ml.v2.validation.walk_forward import FinalHoldoutPartition
from analysis_v2.ml.v2.pipeline import PipelineConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)

logger = logging.getLogger(__name__)

# Load data
df = load_self_factor("data_cache/factors", date_dir_format=True)
logger.info("Loaded: %s", df.shape)

# Filter to FAMILY_MAP factors only
all_family_factors = set()
for factors in FAMILY_MAP.values():
    all_family_factors.update(factors)
essential = {"date", "stock_id", "pchg"} & set(df.columns) | all_family_factors & set(df.columns)
df = df[list(essential)]

# Build panel
panel = build_pit_panel(df, new_stock_cooldown_days=12)
logger.info("Panel: %s", panel)

# Research partition
holdout = FinalHoldoutPartition(holdout_periods=104)
df_research = holdout.get_research_data(panel.df)
tradable = panel.tradable_mask.reindex(df_research.index, fill_value=False)
df = df_research.loc[tradable].copy()
logger.info("Research + tradable: %d rows, %d dates", len(df), df["date"].nunique())

# L1: Preprocessing
factor_cols = [c for c in df.columns if c not in ("stock_id", "date", "pchg")]
logger.info("Factor cols: %d", len(factor_cols))

df_winsor = winsorize_cross_section(df, factor_cols, mad_multiplier=5.0)
df_imputed, factor_weights = impute_factors(df_winsor, factor_cols, missing_rate_threshold=0.3)
df_rank, df_zscore = standardize_factors(df_imputed, factor_cols)
df_clean = df_rank
logger.info("After L1: %d rows, %d dates", len(df_clean), df_clean["date"].nunique())

# L2-L3: Family scores
label_series = df_clean.set_index(["date", "stock_id"])["pchg"]
family_scores = {}
for family_name, family_factors in FAMILY_MAP.items():
    available = [f for f in family_factors if f in df_clean.columns]
    if not available:
        continue
    family_scores[family_name] = equal_rank_score(df_clean, available)

y = label_series
S = pd.DataFrame(family_scores)
common_idx = S.index.intersection(y.index)
S = S.loc[common_idx]
y = y.loc[common_idx]

logger.info("S matrix: %d rows from %d dates", len(S), S.index.get_level_values("date").nunique())

# L4: Train/test split
dates = sorted(S.index.get_level_values("date").unique())
logger.info("All dates in S: %s ~ %s (%d dates)", dates[0], dates[-1], len(dates))

split_idx = int(len(dates) * 0.7)
train_dates = dates[:split_idx]
test_dates = dates[split_idx:]
logger.info("Train dates: %s ~ %s (%d)", train_dates[0], train_dates[-1], len(train_dates))
logger.info("Test dates: %s ~ %s (%d)", test_dates[0], test_dates[-1], len(test_dates))

# Check S_test
S_train = S[S.index.get_level_values("date").isin(train_dates)]
S_test = S[S.index.get_level_values("date").isin(test_dates)]
logger.info("S_train: %d rows from %d dates", len(S_train), S_train.index.get_level_values("date").nunique())
logger.info("S_test: %d rows from %d dates", len(S_test), S_test.index.get_level_values("date").nunique())
logger.info("S_test dates: %s ~ %s",
    S_test.index.get_level_values("date").min(),
    S_test.index.get_level_values("date").max())

# Fit and predict
y_train = y[y.index.isin(S_train.index)]
cross = CrossFamilyModel()
best_alpha, best_l1 = cross.select_hyperparams(S_train, y_train)
logger.info("Best params: alpha=%s, l1=%s", best_alpha, best_l1)
cross.fit(S_train, y_train, best_alpha, best_l1)

alpha = cross.predict(S_test)
logger.info("Alpha predictions: %d from %d dates", len(alpha), alpha.index.get_level_values("date").nunique())
logger.info("Alpha dates: %s ~ %s",
    alpha.index.get_level_values("date").min(),
    alpha.index.get_level_values("date").max())

# Show date counts
alpha_dates = alpha.index.get_level_values("date")
date_counts = alpha_dates.value_counts().sort_index()
logger.info("Predictions per date (first 5):")
for d, cnt in list(date_counts.items())[:5]:
    logger.info(f"  {d}: {cnt}")
logger.info("Predictions per date (last 5):")
for d, cnt in list(date_counts.items())[-5:]:
    logger.info(f"  {d}: {cnt}")
