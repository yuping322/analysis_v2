"""Strategy #13 - Small-cap + dividend-stability + dividend yield.

Migrated from testlixingren/strategies/smallcap_defense/smallcap_dividend_defense.py.
"""

from __future__ import annotations
import logging
from typing import Any
import pandas as pd
from analysis_v2.backtesting.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

DEFAULT_HOLD_NUM = 15
DEFAULT_MIN_CAP = 15.0
DEFAULT_MAX_CAP = 60.0
DEFAULT_MAX_PE = 100.0
DEFAULT_MIN_YIELD = 2.0
DEFAULT_YEARS = 3
DEFAULT_CAP_LOW_PCT = 0.30
DEFAULT_IPO_DAYS = 180

__all__ = ["Strat13_DividendStability", "dividend_stability_mask"]


def dividend_stability_mask(symbols, dividend_panel, watch_date, years=DEFAULT_YEARS):
    """Check if symbols have continuous dividends for ``years`` fiscal years.

    When ``dividend_panel`` is None or not a DataFrame (e.g. a sentinel), returns
    all-True — useful when caller only provides ``dividend_yield_panel`` and
    wants yield-only screening.
    """
    mask = pd.Series(True, index=symbols)  # default: all-pass (yield-only)
    if (
        dividend_panel is None
        or not isinstance(dividend_panel, pd.DataFrame)
        or dividend_panel.empty
    ):
        return mask
    if not {"symbol", "pub_date"}.issubset(dividend_panel.columns):
        return mask
    end = pd.to_datetime(watch_date)
    start = end - pd.DateOffset(years=years)
    df = dividend_panel.copy()
    df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
    df = df.dropna(subset=["pub_date"])
    df = df[(df["pub_date"] >= start) & (df["pub_date"] <= end)]
    if "dividend_ratio" in df.columns:
        df = df[df["dividend_ratio"] > 0]
    df["fiscal_year"] = df["pub_date"].dt.year
    n_years = df.groupby("symbol")["fiscal_year"].nunique()
    qualifying_set = set(n_years[n_years >= years].index)
    for sym in symbols:
        mask.loc[sym] = sym in qualifying_set
    return mask


class Strat13_DividendStability(BaseStrategy):
    """Dividend-stability small-cap screen (3y continuous div)."""

    name = "Strat13_DividendStability"
    version = "1.0.0"
    description = (
        "Small-cap (15-60yi) PE<100 + 3y continuous dividends "
        "+ dividend_yield>=2%%. Migrated from testlixingren "
        "smallcap_dividend_defense.py."
    )
    tags = ["small-cap", "value", "dividend", "defensive"]
    author = "testlixingren -> analysis_v2.ml"

    def __init__(
        self,
        hold_num=DEFAULT_HOLD_NUM,
        min_cap=DEFAULT_MIN_CAP,
        max_cap=DEFAULT_MAX_CAP,
        max_pe=DEFAULT_MAX_PE,
        min_yield=DEFAULT_MIN_YIELD,
        years=DEFAULT_YEARS,
        cap_low_pct=DEFAULT_CAP_LOW_PCT,
        ipo_days=DEFAULT_IPO_DAYS,
    ):
        self.hold_num = hold_num
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pe = max_pe
        self.min_yield = min_yield
        self.years = years
        self.cap_low_pct = cap_low_pct
        self.ipo_days = ipo_days

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat13 init: caps=[%.1f,%.1f] PE<%.1f yield>=%.1f%% years=%d hold=%d",
            self.min_cap,
            self.max_cap,
            self.max_pe,
            self.min_yield,
            self.years,
            self.hold_num,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pe_panel = kwargs.get("pe_panel")
        yield_panel = kwargs.get("dividend_yield_panel")
        dividend_panel = kwargs.get("dividend_panel")
        watch_date = kwargs.get("watch_date")
        ipo_age = kwargs.get("ipo_age_days")
        exclude = kwargs.get("exclude")
        signals = pd.Series(0.0, index=factor.index)
        if (
            mcap_panel is None
            or pe_panel is None
            or yield_panel is None
            or watch_date is None
        ):
            return signals
        in_cap = (mcap_panel >= self.min_cap) & (mcap_panel <= self.max_cap)
        if exclude is not None:
            in_cap = in_cap & ~mcap_panel.index.isin(exclude)
        if ipo_age is not None:
            in_cap = in_cap & (ipo_age >= self.ipo_days)
        mcap_pool = mcap_panel[in_cap]
        if len(mcap_pool) < 5:
            return signals
        ranks = mcap_pool.rank(pct=True)
        small_cap = mcap_pool[ranks <= self.cap_low_pct]
        pe_pass = (pe_panel > 0) & (pe_panel < self.max_pe)
        candidate = small_cap.index.intersection(pe_panel[pe_pass].index)
        if len(candidate) < 5:
            return signals
        yield_pass = yield_panel >= self.min_yield
        candidate = candidate.intersection(yield_panel[yield_pass].index)
        div_pass = dividend_stability_mask(
            candidate, dividend_panel, watch_date, years=self.years
        )
        candidate = candidate.intersection(div_pass[div_pass].index)
        if len(candidate) == 0:
            return signals
        sorted_cap = mcap_panel[candidate].sort_values()
        n_take = min(self.hold_num, len(sorted_cap))
        selected = sorted_cap.iloc[:n_take].index
        signals.loc[signals.index.intersection(selected)] = 1.0
        return signals

    def get_weights(self, signals, **kwargs):
        selected = signals[signals > 0]
        weights = signals.copy() * 0.0
        if selected.empty:
            return weights
        w = 1.0 / len(selected)
        weights.loc[selected.index] = w
        return weights

    def to_config(self):
        cfg = super().to_config()
        cfg.update(
            {
                "hold_num": self.hold_num,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pe": self.max_pe,
                "min_yield": self.min_yield,
                "years": self.years,
                "cap_low_pct": self.cap_low_pct,
                "ipo_days": self.ipo_days,
            }
        )
        return cfg
