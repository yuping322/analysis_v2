"""
RegimeClassifier — 市场状态分类器

将市场日收益序列分类为四种状态:
- 牛市 (BULL): 年化涨幅 > 阈值
- 熊市 (BEAR): 年化跌幅 < 负阈值
- 震荡 (SIDEWAYS): 在正负阈值之间波动
- 高波动 (HIGH_VOL): 波动率 > 历史分位阈值

2026-08-15 从 `evaluation/statistics/regime/classifier.py` 下沉到 Layer 1。
这段代码零内部依赖（只用 numpy/pandas/dataclasses/enum），却横跨三层被消费：
`factors/composite/regime_alpha.py`（L1）、`strategies/regime/common.py`（L2.5）、
`evaluation.statistics.regime`（L1）。放在 evaluation 里，factors 要用就得
反向 import 同层的 evaluation——tach 判违规。放 indicators 三边都能直接依赖。

`evaluation.statistics.regime` 的公开 API 保持不变（那个包的 __init__
改成从这里 re-export），外部调用方无需改动。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class Regime(Enum):
    BULL = "bull"
    BEAR = "bear"
    SIDEWAYS = "sideways"
    HIGH_VOL = "high_vol"


_REGIME_LABELS = {
    Regime.BULL: "牛市 📈",
    Regime.BEAR: "熊市 📉",
    Regime.SIDEWAYS: "震荡 ↔️",
    Regime.HIGH_VOL: "高波动 🌊",
}


def regime_label(r: Regime) -> str:
    return _REGIME_LABELS.get(r, r.value)


@dataclass
class RegimeConfig:
    bull_annual_return: float = 0.20
    bear_annual_return: float = -0.15
    high_vol_percentile: float = 0.80
    lookback_days: int = 60


def classify_regime(
    market_returns: pd.Series,
    config: RegimeConfig | None = None,
) -> pd.Series:
    cfg = config or RegimeConfig()
    returns = market_returns.dropna().sort_index()
    if len(returns) < cfg.lookback_days:
        return pd.Series(index=returns.index, data=Regime.SIDEWAYS, dtype=object)

    ann_factor = 252
    annualized = returns.rolling(cfg.lookback_days).mean() * ann_factor
    volatility = returns.rolling(cfg.lookback_days).std() * np.sqrt(ann_factor)
    # Causal expanding quantile to eliminate full-sample lookahead bias
    vol_threshold = volatility.expanding(min_periods=cfg.lookback_days).quantile(cfg.high_vol_percentile)

    regimes = pd.Series(index=returns.index, dtype=object)
    bull_mask = annualized > cfg.bull_annual_return
    bear_mask = annualized < cfg.bear_annual_return
    high_vol_mask = volatility > vol_threshold

    regimes.loc[high_vol_mask & (bull_mask | bear_mask)] = Regime.HIGH_VOL
    regimes.loc[bull_mask & ~high_vol_mask] = Regime.BULL
    regimes.loc[bear_mask & ~high_vol_mask] = Regime.BEAR
    regimes.loc[~bull_mask & ~bear_mask & ~high_vol_mask] = Regime.SIDEWAYS
    regimes.loc[high_vol_mask & ~bull_mask & ~bear_mask] = Regime.HIGH_VOL

    return regimes


def regime_series_to_labels(regime_series: pd.Series) -> pd.Series:
    return regime_series.map(_REGIME_LABELS)
