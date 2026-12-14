"""QuantGPT — production strategy definitions (table-driven).

All weight definitions live in weights.py (single source of truth).
This module registers them as StrategyMeta entries for discovery and backtesting.
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.production.weights import (
    ALL_PRODUCTION,
    STRATEGY_BY_NAME,
    ProductionEntry,
    get_production_factor_expressions,
)

# ── Production Strategy Registry ──────────────────────────────────────────

PRODUCTION_STRATEGIES: dict[str, StrategyMeta] = {}


def _infer_rebalance_days(holding_periods: list[str] | tuple[str, ...] | None, description: str = "") -> int:
    """Infer default rebalance period from holding_periods/description instead of hardcoding 1d."""
    desc_l = (description or "").lower()
    if "40d" in desc_l or "低频" in desc_l:
        return 40
    if "monthly" in desc_l or "月" in desc_l:
        return 20
    if holding_periods:
        for hp in holding_periods:
            h = str(hp).lower().strip()
            if h.endswith("d") and h[:-1].isdigit():
                return max(5, int(h[:-1]))
            if h == "monthly":
                return 20
            if h == "weekly":
                return 5
    return 20


def _make_meta(entry: ProductionEntry) -> StrategyMeta:
    return StrategyMeta(
        name=entry.name,
        display=entry.display,
        group=entry.group,
        weights={},
        rebalance_days=_infer_rebalance_days(entry.holding_periods, entry.description),
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights=dict(entry.weights) if entry.weights else {},
        description=entry.description,
        factors_needed=list(entry.weights.keys()) if entry.weights else [],
        holding_periods=entry.holding_periods,
        stop_loss_config=entry.stop_loss,
    )


for entry in ALL_PRODUCTION:
    PRODUCTION_STRATEGIES[entry.name] = _make_meta(entry)

# ── Fusion Strategies (IC/IR/RiskParity/RollingIC) ────────────────────────

_FUSION_STRATEGIES: dict[str, StrategyMeta] = {
    "F1_ICWeighted": StrategyMeta(
        name="F1_ICWeighted",
        display="IC加权融合 (8因子, 因果IC权重)",
        group="fusion",
        weights={},
        rebalance_days=10,
        min_factors_required=1,
        standardize="rank_pct",
        weight_compose=WeightComposeSpec.parse("ic_weighted"),
        directional_weights=dict.fromkeys(
            [
                "corr_c10_amt20",
                "val_pb_amt_corr",
                "xa_qvix500_mom10_amt_corr",
                "llr_low_corr_amt",
                "prod_vwap_vol_combo",
                "prod_pv_anomaly_std",
                "prod_close_rank_std",
                "prod_amp_vol_std",
            ],
            1.0 / 8,
        ),
        description="IC加权融合 — 用信号日前截面IC均值做权重。",
        factors_needed=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
            "prod_vwap_vol_combo",
            "prod_pv_anomaly_std",
            "prod_close_rank_std",
            "prod_amp_vol_std",
        ],
        holding_periods=["5d", "10d", "20d"],
    ),
    "F2_IRWeighted": StrategyMeta(
        name="F2_IRWeighted",
        display="IR加权融合 (8因子, 稳定性优先)",
        group="fusion",
        weights={},
        rebalance_days=10,
        min_factors_required=1,
        standardize="rank_pct",
        weight_compose=WeightComposeSpec.parse("ir_weighted"),
        directional_weights=dict.fromkeys(
            [
                "corr_c10_amt20",
                "val_pb_amt_corr",
                "xa_qvix500_mom10_amt_corr",
                "llr_low_corr_amt",
                "prod_vwap_vol_combo",
                "prod_pv_anomaly_std",
                "prod_close_rank_std",
                "prod_amp_vol_std",
            ],
            1.0 / 8,
        ),
        description="IR加权融合 — 用IC均值/IC标准差的比值做权重。",
        factors_needed=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
            "prod_vwap_vol_combo",
            "prod_pv_anomaly_std",
            "prod_close_rank_std",
            "prod_amp_vol_std",
        ],
        holding_periods=["5d", "10d", "20d"],
    ),
    "F3_RiskParity": StrategyMeta(
        name="F3_RiskParity",
        display="风险平价融合 (低相关因子等风险贡献)",
        group="fusion",
        weights={},
        rebalance_days=10,
        min_factors_required=1,
        standardize="rank_pct",
        weight_compose=WeightComposeSpec.parse("risk_parity"),
        directional_weights=dict.fromkeys(
            [
                "corr_c10_amt20",
                "val_pb_amt_corr",
                "xa_qvix500_mom10_amt_corr",
                "llr_low_corr_amt",
                "prod_vwap_vol_combo",
            ],
            1.0 / 5,
        ),
        description="风险平价融合 — 每因子贡献相同风险。",
        factors_needed=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
            "prod_vwap_vol_combo",
        ],
        holding_periods=["10d", "20d"],
    ),
    "F4_RollingIC": StrategyMeta(
        name="F4_RollingIC",
        display="滚动IC加权 (60d动态适应)",
        group="fusion",
        weights={},
        rebalance_days=10,
        min_factors_required=1,
        standardize="rank_pct",
        weight_compose=WeightComposeSpec.parse("rolling_ic:60d"),
        directional_weights=dict.fromkeys(
            [
                "corr_c10_amt20",
                "val_pb_amt_corr",
                "xa_qvix500_mom10_amt_corr",
                "llr_low_corr_amt",
                "prod_vwap_vol_combo",
                "prod_pv_anomaly_std",
                "prod_close_rank_std",
                "prod_amp_vol_std",
            ],
            1.0 / 8,
        ),
        description="滚动60d IC加权 — 每期用最近60d的IC均值做权重。",
        factors_needed=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
            "prod_vwap_vol_combo",
            "prod_pv_anomaly_std",
            "prod_close_rank_std",
            "prod_amp_vol_std",
        ],
        holding_periods=["5d", "10d", "20d"],
    ),
}


def get_fusion_strategies() -> dict[str, StrategyMeta]:
    return dict(_FUSION_STRATEGIES)


def get_production_strategies() -> dict[str, StrategyMeta]:
    return dict(PRODUCTION_STRATEGIES)


__all__ = [
    "PRODUCTION_STRATEGIES",
    "get_fusion_strategies",
    "get_production_factor_expressions",
    "get_production_strategies",
]
