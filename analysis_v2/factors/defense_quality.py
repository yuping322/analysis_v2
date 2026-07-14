"""
质量因子 — 来自 evaluate_defense_alpha_theme.py add_defense_quality (quality part)

因子:
    - defense_profitability: 过去20天正收益比例 (centered -0.5)
    - defense_quality_raw: 60日风险调整收益 (mean(log_ret)/vol_60)
    - defense_price_stability: -cv_60 (负60日变异系数)
    - defense_accrual_proxy: 价格动量 vs 成交量趋势背离

依赖: OHLCV only (c, v, rets/concurrent returns)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorRegistry
from .defense_panel_base import DefenseBatchFactor, load_ohlcv_panels_v2, safe_div

logger = logging.getLogger(__name__)


def compute_quality_panels(
    c: pd.DataFrame | None = None,
    o: pd.DataFrame | None = None,
    h: pd.DataFrame | None = None,
    l: pd.DataFrame | None = None,
    v: pd.DataFrame | None = None,
    a: pd.DataFrame | None = None,
    rets: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """全量计算质量因子面板，返回 {name: panel}

    匹配 evaluate_defense_alpha_theme.add_defense_quality 的质量部分。
    使用 concurrent returns (c.pct_change()) 构造因子，无前视偏差。
    """
    if c is None:
        c, o, h, l, v, a, rets, _, _, _ = load_ohlcv_panels_v2(
            start_date=kwargs.get("warmup_start", "2025-07-01"),
            end_date=kwargs.get("end_date", "2026-06-30"),
        )

    panels: dict[str, pd.DataFrame] = {}
    _rets_clean = c.pct_change()  # concurrent returns for factor construction
    log_ret = np.log(c / c.shift(1))

    # ── 1. defense_quality_raw: 60日风险调整收益 ──
    vol_60 = _rets_clean.rolling(60, min_periods=20).std()
    panels["defense_quality_raw"] = (
        log_ret.rolling(60, min_periods=20).mean() /
        vol_60.replace(0, np.nan)
    )

    # ── 2. defense_accrual_proxy: 应计利润 proxy ──
    mom_20 = c.pct_change(20, fill_method=None)
    vol_ma20 = v.rolling(20).mean()
    panels["defense_accrual_proxy"] = (
        mom_20.rank(axis=1, pct=True) -
        safe_div(v, vol_ma20).rank(axis=1, pct=True)
    )

    # ── 3. defense_profitability: 过去20天正收益占比 ──
    pos_ratio = _rets_clean.rolling(20).apply(
        lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True)
    panels["defense_profitability"] = (pos_ratio - 0.5)

    # ── 4. defense_price_stability: 价格稳定性 ──
    cv_60 = vol_60 / c.rolling(60).mean().replace(0, np.nan)
    panels["defense_price_stability"] = (-cv_60)

    # ── 5. volatility panels (used by composite) ──
    vol_20 = _rets_clean.rolling(20, min_periods=10).std()
    panels["volatility_60"] = vol_60
    panels["volatility_20"] = vol_20

    return panels


class QualityBatch(DefenseBatchFactor):
    _compute_panels = staticmethod(compute_quality_panels)


# ── Register individual factor classes ──
# (These are already in strategy_a.py, so we skip registration here
#  to avoid duplicate registration errors. The panel function above
#  is what's new.)
