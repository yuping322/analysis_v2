"""批量面板因子计算 (panel-level batch compute utilities)。

迁移自 ``analysis_v2.factor_batch.{panel_utils, raw_formatter}``。

- ``panel_compute``  — 18 个 ``compute_*`` 函数组(MA/EMA、振荡器、ATR、
  Bollinger、趋势、量价、AR/PSY/VR、WVAD/VDIFF/CR、TRIX/MASS、统计、
  蜡烛图、价格位置、资金流、Aroon/RSRS、GS-quant、风险指标、动量质量、
  TA-Lib)。供 ``analysis_v2.factor_batch.pipeline`` 调用。
- ``raw_formatter`` — ``raw_*`` 因子列(原始行情/估值/财务/股东等)展开器。

历史背景: 这两个模块原本住在 ``factor_batch/``,但 ``factors/external_meta.py``
为生成 talib_/raw_ 因子元数据需要 ``_GROUP_SPEC``,造成 Layer-1 → Layer-2
反向依赖。ADR/架构意图文档(``docs/design/factor-batch-design.md`` §12)
明确本意就是放到 ``factors/batch_compute/``,本次迁移兑现原设计。
"""

from __future__ import annotations

from .panel_compute import (
    _GROUP_SPEC,  # noqa: F401 — external_meta 仍需
    compute_aroon_rsrs_factors,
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
    compute_arb_psy_vr_factors,
)
from .raw_formatter import batch_format_raw_data, format_raw_data

__all__ = [
    "_GROUP_SPEC",
    "batch_format_raw_data",
    "compute_aroon_rsrs_factors",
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
    "compute_arb_psy_vr_factors",
    "format_raw_data",
]
