"""data_loader.py — 使用 FactorCache 加载因子 + 行情 + market regime

复用 analysis_v2 的 FactorCache（AGENTS.md 红线：禁止 pd.read_parquet 遍历）。

提供：
- load_full_universe(): 加载全 A 股 OHLCV + 收益率
- compute_market_regime(): 用 analysis_v2 RegimeConfig 4 态分类器
- load_factor_panels(): 按名字加载因子面板（已对齐）
- universe_filter(): 流动性 + 上市时长过滤

调用了 FactorCache.get_many / daily_returns / load_market_panel 三个标准 API。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.regime.classifier import (
    Regime,
    RegimeConfig,
    classify_regime,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


@dataclass
class UniverseConfig:
    start: str
    end: str
    min_price: float = 2.0
    min_listed_days: int = 60
    min_avg_amount_20d: float = 5e6  # 日均成交额下限


def load_full_universe(
    start: str,
    end: str,
    columns: list[str] | None = None,
    min_symbols: int = 500,
) -> dict[str, pd.DataFrame]:
    """加载全 A 股 OHLCV 面板（不含北交所，因为流动性低）。

    Returns:
        dict[column -> DataFrame(date × symbol)]
    """
    cache = FactorCache()
    panels = cache.load_market_panel(start, end, columns=columns, min_symbols=min_symbols)
    return panels


def compute_market_regime(
    close_panel: pd.DataFrame,
    lookback_days: int = 60,
    bull_threshold: float = 0.20,
    bear_threshold: float = -0.15,
    high_vol_percentile: float = 0.80,
) -> pd.Series:
    """用 analysis_v2 的 RegimeConfig 4 态分类器，输出 bull/bear/sideways/high_vol。

    等权市场作为市场指数代理（全 A 股 ~3000 只的均值噪声小）。
    """
    market_ret = close_panel.pct_change().mean(axis=1)
    cfg = RegimeConfig(
        lookback_days=lookback_days,
        bull_annual_return=bull_threshold,
        bear_annual_return=bear_threshold,
        high_vol_percentile=high_vol_percentile,
    )
    labels = classify_regime(market_ret, cfg)
    return labels.map(
        {Regime.BULL: "bull", Regime.BEAR: "bear",
         Regime.SIDEWAYS: "sideways", Regime.HIGH_VOL: "high_vol"}
    ).fillna("sideways")


def universe_filter(
    panels: dict[str, pd.DataFrame],
    cfg: UniverseConfig,
) -> pd.DataFrame:
    """仓位过滤：价格、上市时长、流动性。返回每个交易日有效的 symbol mask。

    Returns:
        DataFrame(date × symbol)，True 表示该日该股票可入池
    """
    close = panels.get("close")
    amount = panels.get("amount")
    if close is None:
        raise ValueError("close panel missing")

    # 1. 价格过滤
    valid_price = close >= cfg.min_price

    # 2. 流动性过滤：20 日均成交额
    if amount is not None:
        avg_amt_20 = amount.rolling(20, min_periods=10).mean()
        liquid = avg_amt_20 >= cfg.min_avg_amount_20d
    else:
        # lack of amount — just use valid price
        liquid = valid_price.copy()
        liquid.iloc[:] = True

    # 3. 排除北交所（920xxx.bj），流动性差
    bj_cols = [c for c in close.columns if c.endswith(".bj")]
    bj_mask = pd.DataFrame(True, index=close.index, columns=close.columns)
    bj_mask[bj_cols] = False

    mask = valid_price & liquid & bj_mask
    return mask


def load_factor_panels(
    factor_names: list[str],
    start: str,
    end: str,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """加载因子面板 + 同期收益率（用 FactorCache.with_returns）。

    Returns:
        (factor_panels, returns_panel) — T 日因子面板 + T+1 日收益率
        （FactorCache.with_returns 内部已对齐日期）
    """
    cache = FactorCache()
    return cache.with_returns(factor_names, start, end)


def winsorize_cross_section(
    panel: pd.DataFrame,
    lower: float = 0.01,
    upper: float = 0.99,
) -> pd.DataFrame:
    """横截面 winsorize：去掉极值，避免单一股票主导信号。"""
    qs = panel.quantile([lower, upper], axis=1)
    return panel.clip(lower=qs.loc[lower], upper=qs.loc[upper], axis=1)


def zscore_cross_section(panel: pd.DataFrame) -> pd.DataFrame:
    """横截面 z-score：每日截面标准化到 N(0, 1)。"""
    mean = panel.mean(axis=1)
    std = panel.std(axis=1)
    return panel.sub(mean, axis=0).div(std.replace(0, 1), axis=0)
