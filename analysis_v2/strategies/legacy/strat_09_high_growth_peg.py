"""Strategy #9 — 高增长业绩 + PEG ≤ 1 + 小市值 (High-Growth + PEG-small-cap).

Migrated from JoinQuant strategy `29 高增长业绩股池小市值成长型策略.txt`
(https://www.joinquant.com/post/45110, 作者: 倚A听风雨).

Pure-fundamentals screen strategy (NOT a factor-weighting composite):

    1. 营业收入同比 (YoY) ≥ 15%       — 真同比, 当季 vs 去年同季
    2. 扣非净利润同比 > 0            — 即期增长为正
    3. PEG = PE / (profit_growth×100) ≤ 1
    4. PE > 0 且 PE ≤ 30
    5. 扣非净利润 > 0
    6. 按总市值升序选最小市值

Key rules from the original:
    - 2% slippage (FixedSlippage(0.02))
    - 4月空仓 (财报季)
    - 买入限价 price×1.1, 卖出限价 price×0.9
    - 涨停开板卖出 + 20天内不再买入
    - 持仓 10 只
    - 次新过滤: 上市 > 375 天
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy


# ── Pure-function financial screens ─────────────────────────────────────────


def calc_peg(pe: pd.Series, profit_growth_pct: pd.Series) -> pd.Series:
    """Compute PEG = PE / (profit_growth × 100).

    Mirrors JoinQuant line 148:
        merged_df['peg'] = merged_df['pe_ratio'] / (merged_df['growth_adjusted_profit']*100)

    Args:
        pe: PE-TTM series (positive)
        profit_growth_pct: 扣非净利润同比增速 (as a fraction, e.g. 0.25 for 25%)

    Returns:
        PEG series. inf/nan where profit_growth ≤ 0 ( filtered out upstream).
    """
    growth_pct = profit_growth_pct.astype(float)
    pe = pe.astype(float)
    # Avoid divide-by-zero: where growth ≤ 0, PEG is undefined → infinity
    # (these names get filtered out by the > 0 condition upstream).
    safe_growth = growth_pct.where(growth_pct.abs() > 1e-12, np.nan)
    peg = pe / (safe_growth * 100.0)
    return peg


def high_growth_screen(
    revenue_current: pd.Series,
    revenue_lastyear: pd.Series,
    profit_current: pd.Series,
    profit_lastyear: pd.Series,
    pe: pd.Series,
    mcap: pd.Series,
    revenue_min_growth: float = 0.15,
    peg_max: float = 1.0,
    pe_max: float = 30.0,
) -> pd.Index:
    """High-growth + PEG ≤ 1 + small-cap screen.

    Implements steps 1-6 of JoinQuant `get_high_growth_stocks` (L106-L153):

        revenue_growth = (rev_cur - rev_ly) / |rev_ly|
        profit_growth   = (prof_cur - prof_ly) / |prof_ly|
        peg             = pe / (profit_growth × 100)
        keep where:
            revenue_growth ≥ 0.15
            profit_growth   > 0
            peg ≤ 1
            pe > 0 and pe ≤ 30
            profit_current > 0
        sort by market cap (smallest first)

    All inputs must share an index (or be alignable); the intersection is used.
    Returns the sorted index of passing symbols (smallest market cap first).
    """
    # Align all inputs on a common index
    df = pd.concat(
        [
            revenue_current.rename("rev_cur"),
            revenue_lastyear.rename("rev_ly"),
            profit_current.rename("prof_cur"),
            profit_lastyear.rename("prof_ly"),
            pe.rename("pe"),
            mcap.rename("mcap"),
        ],
        axis=1,
        join="inner",
    )

    # YoY growths (use abs() on denominator — matches the original line 143/145)
    rev_ly_abs = df["rev_ly"].abs()
    prof_ly_abs = df["prof_ly"].abs()

    rev_growth = (df["rev_cur"] - df["rev_ly"]) / rev_ly_abs.where(
        rev_ly_abs > 0, np.nan
    )
    prof_growth = (df["prof_cur"] - df["prof_ly"]) / prof_ly_abs.where(
        prof_ly_abs > 0, np.nan
    )

    peg = calc_peg(df["pe"], prof_growth)

    # Screen
    mask = (
        (rev_growth >= revenue_min_growth)
        & (prof_growth > 0)
        & (peg <= peg_max)
        & (df["pe"] > 0)
        & (df["pe"] <= pe_max)
        & (df["prof_cur"] > 0)
    )

    screened = df.loc[mask]
    # Smallest market cap first (ascending sort)
    screened = screened.sort_values("mcap", ascending=True)
    return screened.index


# ── Strategy class ─────────────────────────────────────────────────────────


class Strat09_HighGrowth_PEG(BaseStrategy):
    """Strategy #9 — High-growth fundamentals + PEG ≤ 1 + small cap.

    This is a *fundamental screen* strategy: it does not weight by factor
    magnitude. Instead it filters names by hard thresholds on revenue growth,
    profit growth, PE and PEG, then equal-weights the smallest-cap survivors.

    Required fundamental inputs (passed via kwargs to :meth:`generate_signals`):

        - ``revenue_current``     当季营业收入  (pd.Series, indexed by symbol)
        - ``revenue_lastyear``    去年同季营收
        - ``profit_current``      当季扣非净利润
        - ``profit_lastyear``     去年同季扣非净利润
        - ``pe``                  PE-TTM
        - ``market_cap``          总市值

    Optional config (set on the instance or via kwargs):

        - ``revenue_min_growth``  营收同比下限    (default 0.15)
        - ``peg_max``             PEG 上限        (default 1.0)
        - ``pe_max``              PE 上限         (default 30.0)
        - ``max_positions``       最大持仓数      (default 10)
        - ``april_empty``         4月空仓        (default True)
    """

    name = "Strat09_HighGrowth_PEG"
    version = "1.0.0"
    author = "migrated-from-joinquant-45110"
    description = (
        "高增长业绩 + PEG ≤ 1 + 小市值: 营收同比≥15% ∧ 扣非同比>0 ∧ PEG≤1 ∧ "
        "PE∈(0,30] ∧ 按市值升序选最小"
    )
    tags = ["growth", "peg", "fundamental", "small-cap"]

    # Slippage / cost settings — JoinQuant 本策略用了 2% 滑点 (FixedSlippage(0.02))
    slippage = 0.02
    # 买入限价 = 价格 × 1.1, 卖出限价 = 价格 × 0.9
    buy_limit_mult = 1.10
    sell_limit_mult = 0.90
    # 财报季空仓 (4月)
    april_empty = True
    # 不再买入锁定期 (天)
    no_rebuy_days = 20
    # 上市天数下限 (次新过滤)
    min_listing_days = 375

    # 默认筛选参数
    revenue_min_growth: float = 0.15
    peg_max: float = 1.0
    pe_max: float = 30.0
    max_positions: int = 10

    def __init__(
        self,
        revenue_min_growth: float = 0.15,
        peg_max: float = 1.0,
        pe_max: float = 30.0,
        max_positions: int = 10,
    ):
        self.revenue_min_growth = revenue_min_growth
        self.peg_max = peg_max
        self.pe_max = pe_max
        self.max_positions = max_positions

    # -- BaseStrategy overrides ------------------------------------------------

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Screen stocks by high-growth + PEG fundamentals.

        The ``factor`` positional argument is unused (kept for BaseStrategy
        signature compatibility); all fundamentals come from ``kwargs``:

            revenue_current, revenue_lastyear, profit_current,
            profit_lastyear, pe, market_cap

        Returns a 0/1 Series indexed by symbol — 1 for selected
        (smallest-cap survivors, capped at ``max_positions``).
        """
        rev_cur = kwargs.get("revenue_current")
        rev_ly = kwargs.get("revenue_lastyear")
        prof_cur = kwargs.get("profit_current")
        prof_ly = kwargs.get("profit_lastyear")
        pe = kwargs.get("pe")
        mcap = kwargs.get("market_cap")

        if any(s is None for s in (rev_cur, rev_ly, prof_cur, prof_ly, pe, mcap)):
            # Without fundamentals, no signal
            idx = factor.index if hasattr(factor, "index") else pd.Index([])
            return pd.Series(0, index=idx, dtype=int)

        screened = high_growth_screen(
            revenue_current=rev_cur,
            revenue_lastyear=rev_ly,
            profit_current=prof_cur,
            profit_lastyear=prof_ly,
            pe=pe,
            mcap=mcap,
            revenue_min_growth=self.revenue_min_growth,
            peg_max=self.peg_max,
            pe_max=self.pe_max,
        )

        # Take top max_positions by market cap (already sorted ascending by mcap)
        selected = screened[: self.max_positions]

        signals = pd.Series(0, index=factor.index, dtype=int)
        signals.loc[selected] = 1
        return signals

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight the selected names (consistent with original g.total_stock_num)."""
        selected = signals[signals > 0]
        weights = pd.Series(0.0, index=signals.index)
        if selected.empty:
            return weights
        weights.loc[selected.index] = 1.0 / len(selected)
        return weights

    # -- Convenience: build a config dict for backtest engines -----------------

    def to_config(self) -> dict:
        cfg = super().to_config()
        cfg.update(
            {
                "revenue_min_growth": self.revenue_min_growth,
                "peg_max": self.peg_max,
                "pe_max": self.pe_max,
                "max_positions": self.max_positions,
                "slippage": self.slippage,
                "buy_limit_mult": self.buy_limit_mult,
                "sell_limit_mult": self.sell_limit_mult,
                "april_empty": self.april_empty,
                "no_rebuy_days": self.no_rebuy_days,
                "min_listing_days": self.min_listing_days,
            }
        )
        return cfg


__all__ = [
    "Strat09_HighGrowth_PEG",
    "high_growth_screen",
    "calc_peg",
]
