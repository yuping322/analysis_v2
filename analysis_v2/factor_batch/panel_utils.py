"""向后兼容存根 — 实际实现在 ``analysis_v2.factors.batch_compute.panel_compute``。

保留此模块以便 ``from analysis_v2.factor_batch.panel_utils import ...`` 仍可用。
下游脚本与测试可平滑过渡到新路径。
"""

from __future__ import annotations

from analysis_v2.factors.batch_compute.panel_compute import (  # noqa: F401
    _GROUP_SPEC,
    compute_aroon_rsrs_factors,
    compute_arb_psy_vr_factors,
    compute_atr_factors,
    compute_batch_factors,
    compute_bollinger_factors,
    compute_candlestick_factors,
    compute_gs_quant_factors,
    compute_ma_ema_factors,
    compute_money_flow_factors,
    compute_momentum_quality_factors,
    compute_oscillator_factors,
    compute_price_position_factors,
    compute_risk_metrics,
    compute_stat_factors,
    compute_talib_factors,
    compute_trend_factors,
    compute_trix_mass_factors,
    compute_volume_price_factors,
    compute_wvad_vdiff_cr_factors,
)

__all__ = [
    "_GROUP_SPEC",
    "compute_aroon_rsrs_factors",
    "compute_arb_psy_vr_factors",
    "compute_atr_factors",
    "compute_batch_factors",
    "compute_bollinger_factors",
    "compute_candlestick_factors",
    "compute_gs_quant_factors",
    "compute_ma_ema_factors",
    "compute_money_flow_factors",
    "compute_momentum_quality_factors",
    "compute_oscillator_factors",
    "compute_price_position_factors",
    "compute_risk_metrics",
    "compute_stat_factors",
    "compute_talib_factors",
    "compute_trend_factors",
    "compute_trix_mass_factors",
    "compute_volume_price_factors",
    "compute_wvad_vdiff_cr_factors",
]
