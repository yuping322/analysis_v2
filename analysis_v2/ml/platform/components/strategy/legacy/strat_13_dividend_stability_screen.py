"""Strategy #13 — Small-cap + dividend-stability + dividend yield screen.

Faithful migration of JoinQuant ``smallcap_dividend_defense.py`` from the
testlixingren collection.

Source: /Users/fengzhi/Downloads/git/testlixingren/strategies/smallcap_defense/
    smallcap_dividend_defense.py

Core logic (zero offset from source):
    1. Universe: identical to v0 base — float market_cap in [15, 60] 亿,
       exclude ST/688/IPO<180, bottom 30% by market_cap.
    2. PE filter (no PB filter): ``PE > 0 ∧ PE < 100``.
    3. Dividend stability: ``count(dividend pub_date > 0 in last 3 years) >= 3``
       (= continuous dividend for ≥3 years).
    4. Dividend yield ``>= 2%`` (``g.min_dividend_yield = 2.0``).
    5. Top-15 by ranking (source sorts by market_cap ascending); equal-weight.
    6. Monthly rebalance.

Adaptations to analysis_v2:
    - jqdata ``finance.STK_DIVIDEND_INFO`` → ``FactorCache.load_meta_panel(
      "stock_dividend", ...)`` (caller supplies ``dividend_panel``).
    - ``finance.run_query(q)`` → pandas ops on the local dividend panel.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# Defaults match the testlixingren source — see v0 source line 19-26.
DEFAULT_HOLD_NUM = 15
DEFAULT_MIN_CAP = 15.0
DEFAULT_MAX_CAP = 60.0
DEFAULT_MAX_PE = 100.0
DEFAULT_MIN_DIVIDEND_YIELD = 2.0
DEFAULT_DIVIDEND_YEARS = 3
DEFAULT_CAP_LOW_PCT = 0.30
DEFAULT_IPO_DAYS = 180

__all__ = [
    "Strat13_DividendStability",
    "dividend_stability_mask",
]


# -------------------------------------------------------------------
# Pure helpers
# -------------------------------------------------------------------


def dividend_stability_mask(
    symbols: pd.Index,
    dividend_panel: pd.DataFrame | None,
    watch_date: pd.Timestamp | str,
    years: int = DEFAULT_DIVIDEND_YEARS,
) -> pd.Series:
    """Return boolean Series — True where the symbol has paid dividends in
    *each* of the last ``years`` calendar years.

    Args:
        symbols: index of symbols to test.
        dividend_panel: dividend table with columns
            ``["symbol","pub_date","dividend_ratio"]`` (or already aggregated
            by year). When None, returns all False.
        watch_date: reference date.
        years: number of consecutive years (default 3, matches source).

    The source computes ``count(dividend events with ratio>0) >= years`` over a
    3-year window; we treat *each distinct fiscal_year* receiving ≥1 dividend
    as one qualifying year. If the panel only has dividend events (one row per
    payout), we group by year and require ``years`` distinct payout years.
    """
    mask = pd.Series(False, index=symbols)
    if dividend_panel is None or dividend_panel.empty:
        return mask
    need_cols = {"symbol", "pub_date"}
    if not need_cols.issubset(dividend_panel.columns):
        logger.warning(
            "dividend_panel missing columns %s", set(need_cols) - set(dividend_panel.columns)
        )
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
    n_years = (
        df.groupby("symbol")["fiscal_year"].nunique()
    )
    qualifying = n_years[n_years >= years].index
    qualifying_set = set(qualifying)
    for sym in symbols:
        mask.loc[sym] = sym in qualifying_set
    return mask


# -------------------------------------------------------------------
# Strategy class
# -------------------------------------------------------------------


class Strat13_DividendStability(BaseStrategy):
    """Strategy #13 — Dividend-stability small-cap screen.

    Required kwargs in ``generate_signals``:
        - ``"mcap_panel"``: Series (symbol → 流通市值 亿)
        - ``"pe_panel"``: Series (symbol → PE ratio)
        - ``"dividend_yield_panel"``: Series (symbol → 当前股息率 %)
        - ``"dividend_panel"``: DataFrame with columns
          ``["symbol", "pub_date", "dividend_ratio"]``
        - ``"watch_date"``: str (YYYY-MM-DD)
        - ``"ipo_age_days"``: Series (symbol → 上市天数, 可选)
        - ``"exclude"``: Index of symbols to skip (688* / ST / paused)

    Returns ``generate_signals`` Series of {0.0, 1.0} indexed like ``factor``.
    """

    name = "Strat13_DividendStability"
    version = "1.0.0"
    description = (
        "Small-cap (15-60亿) with PE<100, 3-year continuous dividend "
        "history, and dividend_yield ≥ 2%. Migrated from "
        "testlixingren/.../smallcap_dividend_defense.py."
    )
    tags = ["small-cap", "value", "dividend", "defensive"]
    author = "testlixingren (JoinQuant) -> analysis_v2.ml migration"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        min_cap: float = DEFAULT_MIN_CAP,
        max_cap: float = DEFAULT_MAX_CAP,
        max_pe: float = DEFAULT_MAX_PE,
        min_dividend_yield: float = DEFAULT_MIN_DIVIDEND_YIELD,
        dividend_years: int = DEFAULT_DIVIDEND_YEARS,
        cap_low_pct: float = DEFAULT_CAP_LOW_PCT,
        ipo_days: int = DEFAULT_IPO_DAYS,
    ) -> None:
        self.hold_num = hold_num
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pe = max_pe
        self.min_dividend_yield = min_dividend_yield
        self.dividend_years = dividend_years
        self.cap_low_pct = cap_low_pct
        self.ipo_days = ipo_days
        # Mutable diagnostics
        self._last_dividend_pass: pd.Series | None = None
        self._last_yield_pass: pd.Series | None = None
        self._history: list[dict[str, Any]] = []

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        logger.info(
            "Strat13 init: caps=[%.1f,%.1f]亿 PE<%.1f div_yield>=%.1f%% "
            "years=%d hold=%d",
            self.min_cap, self.max_cap, self.max_pe,
            self.min_dividend_yield, self.dividend_years, self.hold_num,
        )

    # BaseStrategy abstract methods ───────────────────────────────

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate buy/sell signals from dividend-stability small-cap screen."""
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
            logger.warning(
                "Strat13: missing mcap/pe/yield/date panels, returning 0"
            )
            return signals

        # 1. Market-cap filter (15-60 亿)
        in_cap = (mcap_panel >= self.min_cap) & (mcap_panel <= self.max_cap)
        if exclude is not None:
            in_cap = in_cap & ~mcap_panel.index.isin(exclude)
        if ipo_age is not None:
            in_cap = in_cap & (ipo_age >= self.ipo_days)
        # 2. Bottom cap_low_pct by market_cap rank (v0 line 113-115)
        mcap_pool = mcap_panel[in_cap]
        if len(mcap_pool) < 5:
            logger.info(
                "Strat13[%s]: pool too small (%d), empty signal",
                watch_date, len(mcap_pool),
            )
            return signals
        ranks = mcap_pool.rank(pct=True)
        small_cap = mcap_pool[ranks <= self.cap_low_pct]

        # 3. PE filter (0 < PE < max_pe)
        pe_pass = (pe_panel > 0) & (pe_panel < self.max_pe)
        candidate = small_cap.index.intersection(pe_panel[pe_pass].index)
        if len(candidate) < 5:
            logger.info(
                "Strat13[%s]: after PE filter too small (%d), empty signal",
                watch_date, len(candidate),
            )
            return signals

        # 4. Dividend-yield filter (≥2%)
        yield_pass = yield_panel >= self.min_dividend_yield
        candidate = candidate.intersection(yield_panel[yield_pass].index)
        self._last_yield_pass = yield_pass

        # 5. Dividend-stability filter (3 years continuous)
        div_pass = dividend_stability_mask(
            candidate,
            dividend_panel,
            watch_date,
            years=self.dividend_years,
        )
        self._last_dividend_pass = div_pass
        candidate = candidate.intersection(div_pass[div_pass].index)
        if len(candidate) == 0:
            logger.info(
                "Strat13[%s]: no symbol passed all filters", watch_date
            )
            return signals

        # 6. Sort by market_cap ascending (= "higher score on smaller cap") and
        #    pick top-N. v0 source sorts by market_cap directly.
        sorted_cap = mcap_panel[candidate].sort_values()
        n_take = min(self.hold_num, len(sorted_cap))
        selected = sorted_cap.iloc[:n_take].index
        signals.loc[signals.index.intersection(selected)] = 1.0

        self._history.append({
            "watch_date": watch_date,
            "n_after_cap": int(len(mcap_pool)),
            "n_after_pe": int(len(small_cap.index.intersection(
                pe_panel[pe_pass].index))),
            "n_after_yield": int(len(candidate)),
            "n_selected": int(n_take),
        })
        return signals

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight across selected symbols."""
        selected = signals[signals > 0]
        weights = signals.copy() * 0.0
        if selected.empty:
            return weights
        w = 1.0 / len(selected)
        weights.loc[selected.index] = w
        return weights

    # ── helpers ─────────────────────────────────────────────────

    def to_config(self) -> dict:
        cfg = super().to_config()
        cfg.update({
            "hold_num": self.hold_num,
            "min_cap": self.min_cap,
            "max_cap": self.max_cap,
            "max_pe": self.max_pe,
            "min_dividend_yield": self.min_dividend_yield,
            "dividend_years": self.dividend_years,
            "cap_low_pct": self.cap_low_pct,
            "ipo_days": self.ipo_days,
        })
        return cfg
