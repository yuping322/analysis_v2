"""Preprocessing — factor pre-processing Components for the ML platform.

Vendored from v2/preprocessing/ and wrapped as platform Components.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

# Re-export all functions from vendored module
from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import (
    # Internal helpers (for testing)
    _classify_factor,
    _wls_ridge_residual,
    # 4. Temporal features
    add_temporal_features,
    # 2. Imputation
    impute_factors,
    # 3b. Kalman filter denoising
    kalman_filter_factors,
    # 5. Neutralization
    neutralize_factors,
    # 3. Standardization
    standardize_factors,
    # 1. Winsorization
    winsorize_cross_section,
)

logger = logging.getLogger(__name__)


def _normalize_panel(fp: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex panel so it has date and stock_id as columns."""
    if isinstance(fp.index, pd.MultiIndex):
        flat = fp.reset_index()
        if "symbol" in flat.columns and "stock_id" not in flat.columns:
            flat = flat.rename(columns={"symbol": "stock_id"})
        return flat
    return fp


__all__ = [
    # Functions
    "winsorize_cross_section",
    "impute_factors",
    "standardize_factors",
    "kalman_filter_factors",
    "add_temporal_features",
    "neutralize_factors",
    # Components
    "PreprocessorComponent",
    "WinsorizeComponent",
    "ImputeComponent",
    "StandardizeComponent",
    "KalmanFilterComponent",
    "NeutralizeComponent",
]


# ---------------------------------------------------------------------------
# Component: Full L1 pre-processing pipeline
# ---------------------------------------------------------------------------


class PreprocessorComponent(ComponentBase):
    """Complete L1 pre-processing pipeline for factor panels.

    Executes the full chain:
        Winsorization → Imputation → Standardization → Neutralization

    All steps are applied per date-cross-section (no lookahead).

    Depends on panels: ``factor_panel`` (with date and symbol columns)
    Produces panel: ``processed_factors`` (pre-processed factor panel)

    Lifecycle: EXPERIMENTAL — fully tested, skips on error.
    """

    meta = ComponentMeta(
        name="preprocessor",
        category="ml.preprocessing",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel",),
        description=(
            "L1 pre-processing pipeline: winsorize → impute → standardize → neutralize"
        ),
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        mad_multiplier: float = 5.0,
        missing_rate_threshold: float = 0.30,
        eps: float = 1e-8,
        enable_neutralization: bool = False,
        industry_col: str = "industry",
        ln_mcap_col: str = "ln_float_mcap",
        weight_col: str = "float_mcap",
        ridge_alpha: float = 1e-4,
        batch_size: int = 100,
        output_panel_name: str = "processed_factors",
    ):
        self.factor_cols = factor_cols
        self.mad_multiplier = mad_multiplier
        self.missing_rate_threshold = missing_rate_threshold
        self.eps = eps
        self.enable_neutralization = enable_neutralization
        self.industry_col = industry_col
        self.ln_mcap_col = ln_mcap_col
        self.weight_col = weight_col
        self.ridge_alpha = ridge_alpha
        self.batch_size = batch_size
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _normalize_panel(ctx.panel("factor_panel"))

        # Detect factor columns if not specified
        factor_cols = self.factor_cols
        if factor_cols is None:
            factor_cols = [
                c
                for c in fp.columns
                if c
                not in {
                    "future_return_1d",
                    "returns",
                    "market_cap",
                    "close",
                    "date",
                    "symbol",
                    "stock_id",
                    "pool",
                }
            ]

        logger.info(
            "Preprocessor: %d factor cols, mad=%.1f, threshold=%.2f",
            len(factor_cols),
            self.mad_multiplier,
            self.missing_rate_threshold,
        )

        # Step 1: Winsorization
        df = winsorize_cross_section(
            fp,
            factor_cols,
            mad_multiplier=self.mad_multiplier,
            batch_size=self.batch_size,
        )
        logger.info("  [1/4] Winsorization done")

        # Step 2: Imputation
        df, factor_weights = impute_factors(
            df,
            factor_cols,
            missing_rate_threshold=self.missing_rate_threshold,
            batch_size=self.batch_size,
        )
        dropped = [c for c, w in factor_weights.items() if w < 1.0]
        if dropped:
            logger.info(
                "  [2/4] Imputation done, %d factors down-weighted", len(dropped)
            )
        else:
            logger.info("  [2/4] Imputation done")

        # Step 3: Standardization
        df_rank, _ = standardize_factors(
            df,
            factor_cols,
            eps=self.eps,
            batch_size=self.batch_size,
        )
        logger.info("  [3/4] Standardization done (rank representation)")

        # Step 4: Neutralization (optional)
        if self.enable_neutralization:
            df_neu = neutralize_factors(
                df_rank,
                factor_cols,
                industry_col=self.industry_col,
                ln_mcap_col=self.ln_mcap_col,
                weight_col=self.weight_col,
                ridge_alpha=self.ridge_alpha,
            )
            logger.info("  [4/4] Neutralization done")
            result = df_neu
        else:
            result = df_rank

        result = result.copy()
        result.attrs["preprocessing_config"] = {
            "factor_cols": factor_cols,
            "mad_multiplier": self.mad_multiplier,
            "missing_rate_threshold": self.missing_rate_threshold,
            "enable_neutralization": self.enable_neutralization,
            "n_dropped": len(dropped),
        }
        return result


# ---------------------------------------------------------------------------
# Individual step Components (for fine-grained pipeline control)
# ---------------------------------------------------------------------------


class WinsorizeComponent(ComponentBase):
    """Winsorize factor values per date cross-section."""

    meta = ComponentMeta(
        name="winsorize",
        category="ml.preprocessing",
        lifecycle=Lifecycle.CORE,
        depends_on=("factor_panel",),
        description="Robust winsorization per date cross-section (median ± 5*MAD)",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        mad_multiplier: float = 5.0,
        batch_size: int = 100,
        output_panel_name: str = "winsorized_factors",
    ):
        self.factor_cols = factor_cols
        self.mad_multiplier = mad_multiplier
        self.batch_size = batch_size
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _normalize_panel(ctx.panel("factor_panel"))
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c
            not in {
                "future_return_1d",
                "returns",
                "market_cap",
                "close",
                "date",
                "symbol",
                "stock_id",
                "pool",
            }
        ]
        return winsorize_cross_section(
            fp,
            factor_cols,
            mad_multiplier=self.mad_multiplier,
            batch_size=self.batch_size,
        )


class ImputeComponent(ComponentBase):
    """Impute missing factor values."""

    meta = ComponentMeta(
        name="impute",
        category="ml.preprocessing",
        lifecycle=Lifecycle.CORE,
        depends_on=("winsorized_factors",),
        description="Impute missing factor values (financial: industry median, microstructure: forward fill)",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        missing_rate_threshold: float = 0.30,
        batch_size: int = 100,
        output_panel_name: str = "imputed_factors",
    ):
        self.factor_cols = factor_cols
        self.missing_rate_threshold = missing_rate_threshold
        self.batch_size = batch_size
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _normalize_panel(ctx.panel("winsorized_factors"))
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c
            not in {
                "future_return_1d",
                "returns",
                "market_cap",
                "close",
                "date",
                "symbol",
                "stock_id",
                "pool",
            }
        ]
        result, _ = impute_factors(
            fp,
            factor_cols,
            missing_rate_threshold=self.missing_rate_threshold,
            batch_size=self.batch_size,
        )
        return result


class StandardizeComponent(ComponentBase):
    """Dual track standardization: rank representation + robust z-score."""

    meta = ComponentMeta(
        name="standardize",
        category="ml.preprocessing",
        lifecycle=Lifecycle.CORE,
        depends_on=("imputed_factors",),
        description="Dual standardization (rank representation + robust z-score)",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        eps: float = 1e-8,
        batch_size: int = 100,
        use_rank: bool = True,
        output_panel_name: str = "standardized_factors",
    ):
        self.factor_cols = factor_cols
        self.eps = eps
        self.batch_size = batch_size
        self.use_rank = use_rank
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _normalize_panel(ctx.panel("imputed_factors"))
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c
            not in {
                "future_return_1d",
                "returns",
                "market_cap",
                "close",
                "date",
                "symbol",
                "stock_id",
                "pool",
            }
        ]
        df_rank, df_zscore = standardize_factors(
            fp,
            factor_cols,
            eps=self.eps,
            batch_size=self.batch_size,
        )
        return df_rank if self.use_rank else df_zscore


class KalmanFilterComponent(ComponentBase):
    """Kalman filter denoising for factor time series (per-stock).

    经验证（见 verify_kalman_hht.py）：
      - 波动率类因子平均 ΔIC +0.0443
      - 3/5 因子从负 IC 翻转为正
    """

    meta = ComponentMeta(
        name="kalman_filter",
        category="ml.preprocessing",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("standardized_factors",),
        description="Kalman filter denoising per stock (1D random-walk + observation noise)",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        observation_variance: float = 1.0,
        transition_variance: float = 0.01,
        ema_span: int = 20,
        output_panel_name: str = "kalman_filtered_factors",
    ):
        self.factor_cols = factor_cols
        self.observation_variance = observation_variance
        self.transition_variance = transition_variance
        self.ema_span = ema_span
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _normalize_panel(ctx.panel("standardized_factors"))
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c
            not in {
                "future_return_1d",
                "returns",
                "market_cap",
                "close",
                "date",
                "symbol",
                "stock_id",
                "pool",
            }
        ]
        return kalman_filter_factors(
            fp,
            factor_cols,
            observation_variance=self.observation_variance,
            transition_variance=self.transition_variance,
            ema_span=self.ema_span,
        )


class NeutralizeComponent(ComponentBase):
    """Style neutralization via WLS + ridge regression."""

    meta = ComponentMeta(
        name="neutralize",
        category="ml.preprocessing",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("standardized_factors",),
        description="Style neutralization (industry + size + beta + residual_vol + liquidity)",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        industry_col: str = "industry",
        ln_mcap_col: str = "ln_float_mcap",
        weight_col: str = "float_mcap",
        ridge_alpha: float = 1e-4,
        batch_size: int = 100,
        output_panel_name: str = "neutralized_factors",
    ):
        self.factor_cols = factor_cols
        self.industry_col = industry_col
        self.ln_mcap_col = ln_mcap_col
        self.weight_col = weight_col
        self.ridge_alpha = ridge_alpha
        self.batch_size = batch_size
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _normalize_panel(ctx.panel("standardized_factors"))
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c
            not in {
                "future_return_1d",
                "returns",
                "market_cap",
                "close",
                "date",
                "symbol",
                "stock_id",
                "pool",
            }
        ]
        return neutralize_factors(
            fp,
            factor_cols,
            industry_col=self.industry_col,
            ln_mcap_col=self.ln_mcap_col,
            weight_col=self.weight_col,
            ridge_alpha=self.ridge_alpha,
        )
