"""Synthesis Components — vendored from v2/synthesis/.

Intra-family → Cross-family → Horizon Calibration → Regime Overlay → Residual GBDT.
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

# ── Vendored module functions ──────────────────────────────────────────

from analysis_v2.ml.platform.components.synthesis.cross_family import (
    CrossFamilyModel,
    predict_alpha_linear,
)
from analysis_v2.ml.platform.components.synthesis.horizon_calibration import (
    HorizonCalibrationModule,
)
from analysis_v2.ml.platform.components.synthesis.intra_family import (
    equal_rank_score,
    pc1_score_with_sign_anchor,
    ridge_family_score,
    stack_family_scores_oof,
)
from analysis_v2.ml.platform.components.synthesis.regime_overlay import (
    DiscreteRegimeOverlay,
)
from analysis_v2.ml.platform.components.synthesis.residual_overlay import (
    ResidualGBDTOverlay,
)

logger = logging.getLogger(__name__)

__all__ = [
    # Functions
    "equal_rank_score",
    "pc1_score_with_sign_anchor",
    "predict_alpha_linear",
    "ridge_family_score",
    "stack_family_scores_oof",
    # Classes
    "CrossFamilyComponent",
    "CrossFamilyModel",
    "DiscreteRegimeOverlay",
    "HorizonCalibrationComponent",
    "HorizonCalibrationModule",
    "IntraFamilyComponent",
    "RegimeOverlayComponent",
    "ResidualGBDTComponent",
    "ResidualGBDTOverlay",
]

# ── Data format helper ─────────────────────────────────────────────────


def _to_flat_v2(df: pd.DataFrame) -> pd.DataFrame:
    """MultiIndex(date, symbol) → flat(date, stock_id) with RangeIndex.

    Vendored intra_family functions need date and stock_id as columns
    so they can groupby('date') and create a fresh MultiIndex output.
    """
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index().rename(columns={"symbol": "stock_id"})
    elif "stock_id" not in df.columns and "symbol" in df.columns:
        df = df.rename(columns={"symbol": "stock_id"})
    return df


def _ensure_stock_id_col(df: pd.DataFrame) -> pd.DataFrame:
    """Rename 'symbol' to 'stock_id' in columns only; preserve index structure."""
    if "stock_id" not in df.columns:
        if "symbol" in df.columns:
            df = df.rename(columns={"symbol": "stock_id"})
        elif isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
            pass  # MultiIndex has symbol level — vendored model code uses stock_id
    return df


# ---------------------------------------------------------------------------
# L3: Intra‐family synthesis Component
# ---------------------------------------------------------------------------


class IntraFamilyComponent(ComponentBase):
    """Intra‐family synthesis: generate one composite score per factor family.

    Depends on a panel with factor columns.
    Produces a panel of family scores.
    """

    meta = ComponentMeta(
        name="intra_family_synthesis",
        category="synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel",),
        description="Intra-family synthesis — equal_rank / ridge / pc1 / stack",
    )

    def __init__(
        self,
        family_map: dict[str, list[str]],
        method: str = "stack",
        label_col: str = "future_return_1d",
        min_train_periods: int = 260,
        test_block: int = 52,
        step: int = 4,
        embargo: int = 1,
        max_pca_features: int = 100,
        output_panel_name: str = "family_scores",
    ):
        self.family_map = family_map
        self.method = method
        self.label_col = label_col
        self.min_train_periods = min_train_periods
        self.test_block = test_block
        self.step = step
        self.embargo = embargo
        self.max_pca_features = max_pca_features
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = _to_flat_v2(ctx.panel("factor_panel"))

        family_scores: dict[str, pd.Series] = {}
        # Preserve original MultiIndex from each score for alignment
        label_series = fp[self.label_col] if self.label_col in fp.columns else None

        for family_name, family_factors in self.family_map.items():
            available = [f for f in family_factors if f in fp.columns]
            if not available:
                logger.warning("Family '%s': no available factors, skip", family_name)
                continue

            if self.method == "equal_rank":
                score = equal_rank_score(fp, available)
            elif self.method == "ridge":
                score = ridge_family_score(
                    fp,
                    available,
                    label_col=self.label_col,
                    min_train_periods=self.min_train_periods,
                    test_block=self.test_block,
                    step=self.step,
                    embargo=self.embargo,
                    max_pca_features=self.max_pca_features,
                )
            elif self.method == "pc1":
                score = pc1_score_with_sign_anchor(
                    fp,
                    available,
                    max_pca_features=self.max_pca_features,
                )
            elif self.method == "stack":
                eq = equal_rank_score(fp, available)
                ridge = ridge_family_score(
                    fp,
                    available,
                    label_col=self.label_col,
                    min_train_periods=self.min_train_periods,
                    test_block=self.test_block,
                    step=self.step,
                    embargo=self.embargo,
                    max_pca_features=self.max_pca_features,
                )
                pc1 = pc1_score_with_sign_anchor(
                    fp,
                    available,
                    anchor_score=eq,
                    max_pca_features=self.max_pca_features,
                )
                score = stack_family_scores_oof(eq, ridge, pc1, label_series)
            else:
                raise ValueError(f"Unknown intra_family method: {self.method}")

            family_scores[family_name] = score

        if not family_scores:
            return pd.DataFrame()

        result = pd.concat(family_scores, axis=1)
        # result inherits the MultiIndex(date, stock_id) from each score Series
        logger.info(
            "IntraFamily: %d families, shape=%s", len(family_scores), result.shape
        )
        return result


# ---------------------------------------------------------------------------
# L4: Cross‐family synthesis Component
# ---------------------------------------------------------------------------


class CrossFamilyComponent(ComponentBase):
    """Cross‐family synthesis: combine family scores via ridge/elastic net.

    Depends on: ``intra_family_synthesis`` output + ``factor_panel`` (for labels).
    Produces: ``alpha_linear`` prediction series.
    """

    meta = ComponentMeta(
        name="cross_family_synthesis",
        category="synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("intra_family_synthesis", "factor_panel"),
        description="Cross-family synthesis — ridge/elastic net combination",
    )

    def __init__(
        self,
        label_col: str = "future_return_1d",
        alpha_reg_grid: list[float] | None = None,
        l1_ratio_grid: list[float] | None = None,
        max_single_family_weight: float = 0.4,
        weight_smoothing_halflife: int = 4,
        validation_fraction: float = 0.2,
        output_panel_name: str = "alpha_linear",
    ):
        self.label_col = label_col
        self.alpha_reg_grid = alpha_reg_grid
        self.l1_ratio_grid = l1_ratio_grid
        self.max_single_family_weight = max_single_family_weight
        self.weight_smoothing_halflife = weight_smoothing_halflife
        self.validation_fraction = validation_fraction
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        S = ctx.panel("intra_family_synthesis")  # family scores
        # fp stays as MultiIndex(date, symbol) — don't flatten.
        # CrossFamilyModel needs MultiIndex for level-based alignment.
        fp = ctx.panel("factor_panel")

        # Guard: empty intra scores → return empty
        if S.empty:
            logger.warning(
                "CrossFamily: intra_family_synthesis panel is empty — returning empty result"
            )
            result = pd.DataFrame()
            result.attrs["cross_family_beta"] = {}
            return result

        # Guard: S must have MultiIndex with 'date' level for select_hyperparams
        if not isinstance(S.index, pd.MultiIndex) or "date" not in S.index.names:
            logger.warning(
                "CrossFamily: intra_family_synthesis lacks MultiIndex(date,symbol) — returning empty"
            )
            return pd.DataFrame()

        y = fp[self.label_col] if self.label_col in fp.columns else None
        if y is None:
            logger.warning(
                "CrossFamily: label column '%s' not found in factor_panel",
                self.label_col,
            )
            return pd.DataFrame()

        y = y.loc[S.index.intersection(y.index)]
        S_aligned = S.loc[y.index]

        # Guard: after alignment, nothing left → return empty
        if S_aligned.empty or y.empty:
            logger.warning(
                "CrossFamily: no overlapping index between intra_scores and labels — returning empty"
            )
            result = pd.DataFrame()
            result.attrs["cross_family_beta"] = {}
            return result
        assert isinstance(S_aligned.index, pd.MultiIndex), "S_aligned lost MultiIndex"

        model = CrossFamilyModel(
            alpha_reg_grid=self.alpha_reg_grid,
            l1_ratio_grid=self.l1_ratio_grid,
            max_single_family_weight=self.max_single_family_weight,
            weight_smoothing_halflife=self.weight_smoothing_halflife,
        )

        best_alpha, best_l1 = model.select_hyperparams(
            S_aligned,
            y,
            validation_fraction=self.validation_fraction,
        )
        model.fit(S_aligned, y, best_alpha=best_alpha, best_l1_ratio=best_l1)
        alpha = model.predict(S_aligned)

        logger.info(
            "CrossFamily: hyperparams (alpha=%.4f, l1=%.2f), pred shape=%s",
            best_alpha,
            best_l1,
            alpha.shape,
        )
        result = alpha.to_frame("alpha_linear")
        result.attrs["cross_family_beta"] = (
            model.current_beta.to_dict() if model.current_beta is not None else {}
        )
        return result


# ---------------------------------------------------------------------------
# Horizon Calibration Component (Phase 2 — disabled by default)
# ---------------------------------------------------------------------------


class HorizonCalibrationComponent(ComponentBase):
    """Horizon calibration — disabled in Phase 1 (passthrough).

    Enabled only when multi-horizon support is introduced (Phase 2).
    """

    meta = ComponentMeta(
        name="horizon_calibration",
        category="synthesis",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description="Horizon calibration — disabled in Phase 1",
    )

    def __init__(self, enabled: bool = False, method: str = "linear"):
        self.module = HorizonCalibrationModule(method=method, enabled=enabled)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        if not self.module.enabled:
            return pd.DataFrame({"info": ["horizon_calibration: disabled (Phase 1)"]})
        return pd.DataFrame(
            {"info": ["horizon_calibration: enabled but requires multi-horizon data"]}
        )


# ---------------------------------------------------------------------------
# Regime Overlay Component
# ---------------------------------------------------------------------------


class RegimeOverlayComponent(ComponentBase):
    """Discrete 2D regime overlay (volatility × trend).

    Loads ``regime_overlay_cfg.yaml`` from disk.
    """

    meta = ComponentMeta(
        name="regime_overlay",
        category="synthesis",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description="Discrete 2D regime overlay — volatility × trend",
    )

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg

    def __call__(self, ctx: Context) -> pd.DataFrame:
        overlay = DiscreteRegimeOverlay(cfg=self.cfg)
        return pd.DataFrame({"regime_overlay": [str(type(overlay).__name__)]})


# ---------------------------------------------------------------------------
# Residual GBDT Enhancement Component (Phase 2 — disabled by default)
# ---------------------------------------------------------------------------


class ResidualGBDTComponent(ComponentBase):
    """GBDT residual enhancement — disabled in Phase 1 (eta=0).

    Enabled when nonlinear marginal gain is needed (Phase 2).
    """

    meta = ComponentMeta(
        name="residual_gbdt",
        category="synthesis",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description="GBDT residual enhancement — disabled in Phase 1",
    )

    def __init__(self, eta: float = 0.0, enabled: bool = False):
        self.module = ResidualGBDTOverlay(eta=eta, enabled=enabled)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        if not self.module.enabled:
            return pd.DataFrame({"info": ["residual_gbdt: disabled (Phase 1, eta=0)"]})
        return pd.DataFrame(
            {"info": ["residual_gbdt: enabled but needs multi-horizon data"]}
        )
