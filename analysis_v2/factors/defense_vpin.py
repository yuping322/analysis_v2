"""
VPIN / 知情交易概率因子

从 evaluate_defense_alpha_theme.add_vpin_factors 移植。
命名与 evaluate_defense_alpha_theme 保持一致 (defense_* 前缀)。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorRegistry
from .defense_panel_base import DefenseBatchFactor, load_ohlcv_panels, safe_div

logger = logging.getLogger(__name__)


def compute_vpin_panels(
    c: pd.DataFrame = None, o: pd.DataFrame = None,
    h: pd.DataFrame = None, l: pd.DataFrame = None,
    v: pd.DataFrame = None, a: pd.DataFrame = None,
    rets: pd.DataFrame = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """全量计算 VPIN 因子面板，返回 {name: panel}

    命名规则: defense_<type>_<window> (与 evaluate_defense_alpha_theme 一致)
    """
    if c is None:
        c, o, h, l, v, a, rets, _, _, _ = load_ohlcv_panels(
            start_date=kwargs.get("warmup_start", "2025-07-01"),
            end_date=kwargs.get("end_date", "2026-06-30"),
        )
    panels: dict[str, pd.DataFrame] = {}
    log_ret = np.log(c / c.shift(1))
    signed_vol = v * np.sign(log_ret.fillna(0))
    ret_pct = c.pct_change(fill_method=None)

    for bucket_days in [5, 10, 20]:
        cum_signed = signed_vol.rolling(bucket_days, min_periods=5).sum()
        cum_vol = v.rolling(bucket_days, min_periods=5).sum()
        panels[f"vpin_vpin_{bucket_days}"] = safe_div(cum_signed.abs(), cum_vol)
        panels[f"defense_vpin_{bucket_days}"] = panels[f"vpin_vpin_{bucket_days}"]
    for w in [5, 10, 20]:
        imbalance = signed_vol.rolling(w, min_periods=3).sum() / v.rolling(w).sum().replace(0, np.nan)
        panels[f"vpin_order_imbalance_{w}"] = imbalance
        panels[f"defense_order_imbalance_{w}"] = imbalance
    for w in [20, 60]:
        amihud = ret_pct.abs() / a.replace(0, np.nan)
        illiq = -amihud.rolling(w, min_periods=10).mean()
        dvol = a.rolling(w, min_periods=10).mean()
        impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
        pi = -impact.rolling(w, min_periods=10).mean()
        panels[f"vpin_amihud_illiq_{w}"] = illiq
        panels[f"vpin_dvol_{w}"] = dvol
        panels[f"vpin_price_impact_{w}"] = pi
        panels[f"defense_amihud_illiq_{w}"] = illiq
        panels[f"defense_dvol_{w}"] = dvol
        panels[f"defense_price_impact_{w}"] = pi

    return panels


class VpinBatch(DefenseBatchFactor):
    _compute_panels = staticmethod(compute_vpin_panels)


# ── 注册因子类（与 evaluate_defense_alpha_theme 命名一致）─────

@FactorRegistry.register("defense_vpin_5", aliases=["VPIN_5", "vpin_vpin_5"])
class DefenseVpin5Factor(VpinBatch):
    name = "defense_vpin_5"; aliases = ["VPIN_5", "vpin_vpin_5"]
    description = "VPIN 5日桶"

@FactorRegistry.register("defense_vpin_10", aliases=["VPIN_10", "vpin_vpin_10"])
class DefenseVpin10Factor(VpinBatch):
    name = "defense_vpin_10"; aliases = ["VPIN_10", "vpin_vpin_10"]
    description = "VPIN 10日桶"

@FactorRegistry.register("defense_vpin_20", aliases=["VPIN_20", "vpin_vpin_20"])
class DefenseVpin20Factor(VpinBatch):
    name = "defense_vpin_20"; aliases = ["VPIN_20", "vpin_vpin_20"]
    description = "VPIN 20日桶"

@FactorRegistry.register("defense_order_imbalance_5", aliases=["ORDER_IMBALANCE_5", "vpin_order_imbalance_5"])
class DefenseOrderImbalance5Factor(VpinBatch):
    name = "defense_order_imbalance_5"; aliases = ["ORDER_IMBALANCE_5", "vpin_order_imbalance_5"]
    description = "订单不平衡 5日"

@FactorRegistry.register("defense_order_imbalance_10", aliases=["ORDER_IMBALANCE_10", "vpin_order_imbalance_10"])
class DefenseOrderImbalance10Factor(VpinBatch):
    name = "defense_order_imbalance_10"; aliases = ["ORDER_IMBALANCE_10", "vpin_order_imbalance_10"]
    description = "订单不平衡 10日"

@FactorRegistry.register("defense_order_imbalance_20", aliases=["ORDER_IMBALANCE_20", "vpin_order_imbalance_20"])
class DefenseOrderImbalance20Factor(VpinBatch):
    name = "defense_order_imbalance_20"; aliases = ["ORDER_IMBALANCE_20", "vpin_order_imbalance_20"]
    description = "订单不平衡 20日"

@FactorRegistry.register("defense_amihud_illiq_20", aliases=["AMIHUD_ILLIQ_20", "vpin_amihud_illiq_20"])
class DefenseAmihudIlliq20Factor(VpinBatch):
    name = "defense_amihud_illiq_20"; aliases = ["AMIHUD_ILLIQ_20", "vpin_amihud_illiq_20"]
    description = "Amihud非流动性 20日"

@FactorRegistry.register("defense_amihud_illiq_60", aliases=["AMIHUD_ILLIQ_60", "vpin_amihud_illiq_60"])
class DefenseAmihudIlliq60Factor(VpinBatch):
    name = "defense_amihud_illiq_60"; aliases = ["AMIHUD_ILLIQ_60", "vpin_amihud_illiq_60"]
    description = "Amihud非流动性 60日"

@FactorRegistry.register("defense_dvol_20", aliases=["DVOL_20", "vpin_dvol_20"])
class DefenseDvol20Factor(VpinBatch):
    name = "defense_dvol_20"; aliases = ["DVOL_20", "vpin_dvol_20"]
    description = "成交额均值 20日"

@FactorRegistry.register("defense_dvol_60", aliases=["DVOL_60", "vpin_dvol_60"])
class DefenseDvol60Factor(VpinBatch):
    name = "defense_dvol_60"; aliases = ["DVOL_60", "vpin_dvol_60"]
    description = "成交额均值 60日"

@FactorRegistry.register("defense_price_impact_20", aliases=["PRICE_IMPACT_20", "vpin_price_impact_20"])
class DefensePriceImpact20Factor(VpinBatch):
    name = "defense_price_impact_20"; aliases = ["PRICE_IMPACT_20", "vpin_price_impact_20"]
    description = "价格冲击 20日"

@FactorRegistry.register("defense_price_impact_60", aliases=["PRICE_IMPACT_60", "vpin_price_impact_60"])
class DefensePriceImpact60Factor(VpinBatch):
    name = "defense_price_impact_60"; aliases = ["PRICE_IMPACT_60", "vpin_price_impact_60"]
    description = "价格冲击 60日"
