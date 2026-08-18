"""
CrowdingConfig — 拥挤度分析阈值与权重配置
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CrowdingConfig:
    hhi_green: float = 0.10
    hhi_yellow: float = 0.18
    cr3_green: float = 0.35
    cr3_yellow: float = 0.50
    cr5_green: float = 0.55
    cr5_yellow: float = 0.70

    style_exposure_green: float = 0.3
    style_exposure_yellow: float = 0.6

    r_avg_green: float = 0.3
    r_avg_yellow: float = 0.5
    r_inflate_green: float = 1.5
    r_inflate_yellow: float = 2.5

    ve_green: float = 1.1
    ve_yellow: float = 1.4

    liquidity_green: float = 0.3
    liquidity_yellow: float = 0.5

    smallcap_liquidity_green: float = 0.2
    smallcap_liquidity_yellow: float = 0.4

    component_weights: tuple[float, float, float, float, float] = (
        0.15,  # weight_concentration
        0.25,  # style_exposure
        0.25,  # correlation_inflation
        0.20,  # volatility_expansion
        0.15,  # liquidity_crowding
    )

    lookback_window: int = 60
    style_regression_window: int = 60
    baseline_window: int = 252

    region_smallcap_lowvol_factors: list[str] = field(
        default_factory=lambda: [
            "v7_close_amount_neut",
            "csi500_v7_close_neut_vol",
            "csi500_v7_ret_vwap_neut",
            "csi500_mcap",
            "csi1000_mcap",
            "csi1000_anti_beta_market_corr",
        ]
    )
