"""QuantGPT Peak V19 composite strategy — migrated from QuantGPT project.

Source: ``/Users/fengzhi/Downloads/git/webcli/jqtest/strategies/quantgpt_v19_peak_csi1000/strategy.py``

Original design:
    - Universe: CSI1000 (000852.XSHG), top-25 by composite score
    - Rebalance: monthly (last trading day), mid-month check
    - Sector cap: ≤4 stocks per Shenwan level-1 industry
    - Stop-loss: -12% individual, trailing -10%
    - 6-factor composite with fixed directional weights:

      =========================  ======
      Factor (original name)     Weight
      =========================  ======
      money_flow_20              28%
      atr_6_inv                  20%
      pb_pure (1/pb rank)        15%
      vroc12_rev                 15%
      davol_10                   13%
      residual_vol                9%
      =========================  ======

Known definition differences vs QuantGPT v19 original:
    1. ``money_flow_20`` — platform uses ``MA(money, 20)``; v19 original
       uses ``SUM(money[-20:]) × trend_factor`` (cumulative + directional).
    2. ``atr_6`` — platform uses ta-lib ATR(6)/close; v19 original
       uses atr(6) inverse (lower = better).
    3. ``vroc`` — platform uses ``rank(negate(volume.pct_change(12)))``
       (volume ROC reversal); v19 original uses ``price ROC(12) + 5d
       momentum filter``.

These differences mean platform results cannot be directly equated to the
QuantGPT v19 unmeasured estimate of SR 0.65-0.85 / annual return +16-22%.
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta

_DESCRIPTION = (
    "QuantGPT v19 Peak — CSI1000 monthly composite (28/20/15/15/13/9): "
    "money_flow_20 + atr_6 + meta_value + vroc + computed_davol + residual_volatility. "
    "Sector≤4, stop-loss -12%, trailing -10%. "
    "**IMPORTANT**: platform factor definitions differ from v19 original in "
    "money_flow_20 (MA vs cumulative+trend), atr (window 6 vs inverse), "
    "vroc (volume ROC vs price ROC). Results NOT equivalent to QuantGPT "
    "estimated SR 0.65-0.85."
)

QUANTGPT_PEAK_V19 = StrategyMeta(
    name="QuantGPT_Peak_V19",
    display="QuantGPT V19 Peak (CSI1000)",
    group="quantgpt_migrated",
    weights={},
    rebalance_days=20,
    min_factors_required=1,
    standardize="rank_pct",
    directional_weights={
        "money_flow_20": 0.28,
        "atr_6": -0.20,  # low-volatility preference (atr_6_inv)
        "meta_value": 0.15,
        "vroc": 0.15,
        "computed_davol": 0.13,
        "residual_volatility": 0.09,
    },
    description=_DESCRIPTION,
    top_k=25,
    cross_section_weighting="equal",
)

__all__ = ["QUANTGPT_PEAK_V19"]
