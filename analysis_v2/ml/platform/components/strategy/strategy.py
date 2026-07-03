"""Combined Strategy — vendored from v4/strategy.py.

Combines v2 weekly factor scoring with v3 daily ML scoring
for dual-threshold consensus stock selection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.ml.platform.components.strategy.config import (
    DEFAULT_V4_CONFIG,
    V4Config,
)

import warnings
warnings.filterwarnings("ignore", message=r".*analysis_v2\.ml\.v[23].*", category=DeprecationWarning)

# ── Import from v2/v3 live predictors (legacy deps, still functional) ──

from analysis_v2.ml.v2.live.predictor import (
    apply_tradable_filters as _v2_apply_tradable_filters,
    find_file_by_date as _v2_find_file_by_date,
    find_latest_file as _v2_find_latest_file,
    load_factors as _v2_load_factors,
    load_family_config as _v2_load_family_config,
    score_dataframe as _v2_score_dataframe,
)
from analysis_v2.ml.v3.live.predictor import (
    apply_hard_rules as _v3_apply_hard_rules,
    load_latest_model as _v3_load_latest_model,
    load_today_factors as _v3_load_today_factors,
    score_today as _v3_score_today,
)

from analysis_v2.ml.platform.protocols.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)


def _normalize_instrument(df: pd.DataFrame) -> pd.DataFrame:
    """Unify column name to instrument (v2 uses stock_id, v3 uses instrument)."""
    if "instrument" not in df.columns and "stock_id" in df.columns:
        df = df.rename(columns={"stock_id": "instrument"})
    return df


# ═════════════════════════════════════════════════════════════════════════
#  Vendored: CombinedStrategy (from v4/strategy.py)
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategy:
    """v2(weekly) + v3(daily) combined timing strategy.

    Usage::

        strategy = CombinedStrategy()
        result = strategy.run()
        print(result)
    """

    def __init__(self, config: V4Config | None = None):
        self.config = config or DEFAULT_V4_CONFIG
        self._family_map: dict | None = None
        self._family_beta: dict | None = None

    # ── v2 weekly scoring ─────────────────────────────────────────────────

    def _get_weekly_file(self, weekly_date: str | None = None) -> Path:
        if weekly_date:
            return _v2_find_file_by_date(weekly_date)
        return _v2_find_latest_file()

    def score_weekly(self, weekly_file: Path) -> pd.DataFrame:
        """Compute v2 weekly scores, returns instrument + v2_prediction + v2_pct_rank."""
        if self._family_map is None or self._family_beta is None:
            self._family_map, self._family_beta = _v2_load_family_config()
        df = _v2_load_factors(weekly_file)
        df = df.dropna(subset=["eps_ttm", "circulating_market_cap"])
        df["prediction"] = _v2_score_dataframe(df, self._family_map, self._family_beta)
        tradable_df = _v2_apply_tradable_filters(df)
        result = pd.DataFrame(
            {"instrument": tradable_df["stock_id"], "v2_prediction": tradable_df["prediction"]}
        )
        result["v2_pct_rank"] = result["v2_prediction"].rank(pct=True)
        return result

    # ── v3 daily scoring ──────────────────────────────────────────────────

    def _get_v3_model(self) -> tuple:
        return _v3_load_latest_model(model_dir=Path(self.config.v3_models_dir))

    def _get_v3_daily_file(self, daily_date: str | None = None) -> tuple[pd.DataFrame, str]:
        return _v3_load_today_factors(daily_date)

    def score_daily(
        self,
        df: pd.DataFrame,
        model: Any,
        factor_cols: list[str],
        neg_factors: list[str],
    ) -> pd.DataFrame:
        """Compute v3 daily ML scores, returns instrument + ml_score + score_pct."""
        tradable_df = _v3_apply_hard_rules(df)
        return _v3_score_today(tradable_df, model, factor_cols, neg_factors)

    # ── Combine ───────────────────────────────────────────────────────────

    def combine(self, v2_df: pd.DataFrame, v3_df: pd.DataFrame) -> pd.DataFrame:
        """Dual-threshold filter + combined scoring + stock selection.

        Steps:
          1. Inner join on instrument
          2. Filter: v2_pct_rank >= v2_percentile AND score_pct >= v3_percentile
          3. combined_score = min(v2_pct_rank, score_pct)
          4. Take top_k as final holdings
          5. Assign weights
        """
        v2_df = _normalize_instrument(v2_df)
        v3_df = _normalize_instrument(v3_df)
        merged = v2_df.merge(v3_df, on="instrument", how="inner")
        if len(merged) == 0:
            logger.warning("No overlapping stocks between v2 and v3, returning empty")
            return pd.DataFrame()

        mask = (merged["v2_pct_rank"] >= self.config.v2_percentile) & (
            merged["score_pct"] >= self.config.v3_percentile
        )
        candidates = merged[mask].copy()
        logger.info(
            "Dual-filter: %d → %d stocks (v2≥%.2f + v3≥%.2f)",
            len(merged), len(candidates),
            self.config.v2_percentile, self.config.v3_percentile,
        )
        if len(candidates) == 0:
            logger.warning("No candidates after dual filter!")
            return pd.DataFrame()

        candidates["combined_score"] = candidates[["v2_pct_rank", "score_pct"]].min(axis=1)
        top_n = min(self.config.top_k, len(candidates))
        if top_n <= 0:
            return pd.DataFrame()
        selected = candidates.nlargest(top_n, "combined_score").copy()
        selected["rank"] = range(1, len(selected) + 1)

        if self.config.weighting == "score_weighted":
            total = selected["combined_score"].sum()
            selected["weight"] = selected["combined_score"] / total if total > 0 else 1.0 / len(selected)
        else:
            selected["weight"] = 1.0 / len(selected)

        logger.info("Final selection: %d stocks (weighting=%s)", len(selected), self.config.weighting)
        return selected

    # ── Full pipeline ─────────────────────────────────────────────────────

    def run(
        self,
        weekly_date: str | None = None,
        daily_date: str | None = None,
    ) -> tuple[pd.DataFrame, str]:
        """Load v2 + v3 → combine → return selected stocks."""
        # 1. v2 weekly scoring
        weekly_file = self._get_weekly_file(weekly_date)
        logger.info("v2 weekly factors: %s", weekly_file.name)
        v2_df = self.score_weekly(weekly_file)
        logger.info("v2 tradable filter passed: %d stocks", len(v2_df))

        # 2. v3 daily scoring
        model, meta = self._get_v3_model()
        daily_df, daily_date_str = self._get_v3_daily_file(daily_date)
        logger.info("v3 daily factors loaded (date=%s, stocks=%d)", daily_date_str, len(daily_df))
        v3_df = self.score_daily(daily_df, model, meta["factor_cols"], meta["neg_factors"])
        logger.info("v3 hard rules passed: %d stocks", len(v3_df))

        # 3. Combine
        result = self.combine(v2_df, v3_df)
        return result, daily_date_str


# ═════════════════════════════════════════════════════════════════════════
#  Component Wrapper: CombinedStrategyComponent
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategyComponent(ComponentBase):
    """Combined v2+v3 timing strategy wrapped as a platform Component.

    DEPENDENCIES: still imports from v2/v3 live predictors (legacy).
    Once platform equivalents are built, switch imports to platform APIs.
    """

    meta = ComponentMeta(
        name="combined_strategy",
        category="strategy",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description=(
            "Combined v2(weekly) + v3(daily) timing strategy. "
            "Dual-threshold consensus stock selection."
        ),
    )

    def __init__(self, config: V4Config | None = None):
        self._strategy = CombinedStrategy(config=config)

    def __call__(self, ctx: "Context") -> pd.DataFrame:
        from analysis_v2.ml.platform.protocols.context import Context

        weekly_date: str | None = ctx.metadata.get("weekly_date", None)
        daily_date: str | None = ctx.metadata.get("daily_date", None)

        result, _ = self._strategy.run(weekly_date=weekly_date, daily_date=daily_date)
        return result


__all__ = ["CombinedStrategy", "CombinedStrategyComponent", "_normalize_instrument"]
