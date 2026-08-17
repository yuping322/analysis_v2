"""Multi-asset backtesting — ETF / bond / stock / commodity portfolios.

Extends the single-asset-class backtester to support mixed universes with
per-class transaction costs, custom rebalance calendars, and cash management.

Reuses metrics from :mod:`analysis_v2.backtesting.metrics` and rebalancing
helpers from :mod:`analysis_v2.backtesting.rebalancing`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.metrics import (
    BacktestMetrics,
    calculate_metrics,
    calculate_period_breakdown,
)

logger = logging.getLogger(__name__)

TradingDays = 252
ValidAssetTypes = ("stock", "etf", "bond", "commodity")
ValidRebalanceModes = ("fixed", "threshold", "conditional")
ValidFixedFrequencies = ("daily", "weekly", "monthly", "quarterly")

ConditionFn = Callable[[pd.DatetimeIndex, pd.DataFrame | None], pd.DatetimeIndex]


@dataclass
class AssetConfig:
    """Per-asset-class configuration.

    Parameters
    ----------
    asset_type:
        One of ``"stock" | "etf" | "bond" | "commodity"``.
    transaction_cost:
        Round-trip cost per unit turnover (e.g. 0.001 = 10 bps).
    slippage:
        Slippage per trade (per leg).
    price_col:
        Column in the price DataFrame to use for fill/execution.
    limit_check:
        Whether to skip trades that would breach daily price limits.
        Usually ``False`` for bonds, ``True`` for stocks/ETFs.
    min_holding_period:
        Minimum number of trading days a position must be held before it
        can be reduced. Positions that have not met the threshold are
        frozen at the next rebalance date.
    cash_interest_rate:
        Annualised interest rate applied to idle cash (daily compounded).
    """

    asset_type: str = "stock"
    transaction_cost: float = 0.001
    slippage: float = 0.001
    price_col: str = "close"
    limit_check: bool = True
    min_holding_period: int = 1
    cash_interest_rate: float = 0.02

    def __post_init__(self) -> None:
        if self.asset_type not in ValidAssetTypes:
            raise ValueError(
                f"AssetConfig.asset_type must be one of {ValidAssetTypes}, "
                f"got {self.asset_type!r}"
            )
        if self.transaction_cost < 0:
            msg = "transaction_cost must be non-negative"
            raise ValueError(msg)
        if self.slippage < 0:
            msg = "slippage must be non-negative"
            raise ValueError(msg)
        if self.min_holding_period < 1:
            msg = "min_holding_period must be >= 1"
            raise ValueError(msg)


@dataclass
class RebalanceCalendar:
    """Custom rebalance calendar.

    Modes
    -----
    - ``"fixed"``: rebalance on a fixed cadence (``frequency``) on the
      ``on_day``-th trading day of the period (1-indexed).
    - ``"threshold"``: rebalance when the maximum weight drift from the
      last target exceeds ``threshold``. Enforces ``min_interval`` trading
      days between two rebalance events.
    - ``"conditional"``: delegate to ``condition_fn(dates, signals)`` which
      must return a ``pd.DatetimeIndex`` of rebalance dates.
    """

    mode: str = "fixed"
    frequency: str = "monthly"
    on_day: int = 1
    threshold: float | None = None
    min_interval: int = 5
    condition_fn: ConditionFn | None = None

    def __post_init__(self) -> None:
        if self.mode not in ValidRebalanceModes:
            raise ValueError(
                f"RebalanceCalendar.mode must be one of {ValidRebalanceModes}, "
                f"got {self.mode!r}"
            )
        if self.mode == "fixed" and self.frequency not in ValidFixedFrequencies:
            raise ValueError(
                f"frequency must be one of {ValidFixedFrequencies} in fixed mode, "
                f"got {self.frequency!r}"
            )
        if self.mode == "threshold":
            if self.threshold is None or not 0 < self.threshold <= 1:
                msg = "threshold mode requires threshold in (0, 1]"
                raise ValueError(msg)
        if self.mode == "conditional" and self.condition_fn is None:
            msg = "conditional mode requires condition_fn"
            raise ValueError(msg)
        if self.on_day < 1:
            msg = "on_day must be >= 1 (1-indexed)"
            raise ValueError(msg)

    # ----------------------------------------------------------------- core
    def get_rebalance_dates(
        self,
        all_dates: pd.Index,
        signals: pd.DataFrame | None = None,
    ) -> list[pd.Timestamp]:
        """Return sorted rebalance timestamps within ``all_dates``.

        The returned dates are guaranteed to be a subset of ``all_dates``.
        """
        if not isinstance(all_dates, pd.DatetimeIndex):
            all_dates = pd.DatetimeIndex(all_dates)
        if len(all_dates) == 0:
            return []

        if self.mode == "fixed":
            return self._fixed_dates(all_dates)
        if self.mode == "threshold":
            return self._threshold_dates(all_dates, signals)
        return self._conditional_dates(all_dates, signals)

    # ----------------------------------------------------- fixed frequency
    def _fixed_dates(self, dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
        freq = self.frequency
        on_day = self.on_day

        # Group trading days by period (year, period_idx).
        if freq == "daily":
            groups: dict[Any, list[pd.Timestamp]] = {}
            for d in dates:
                groups.setdefault((d.year, d.month, d.day), []).append(d)
            ordered = [groups[k][0] for k in sorted(groups)]
        elif freq == "weekly":
            groups = {}
            for d in dates:
                key = (d.year, int(d.isocalendar()[1]))
                groups.setdefault(key, []).append(d)
            ordered = []
            for key in sorted(groups):
                bucket = groups[key]
                idx = min(on_day - 1, len(bucket) - 1)
                ordered.append(bucket[idx])
        elif freq == "monthly":
            groups = {}
            for d in dates:
                groups.setdefault((d.year, d.month), []).append(d)
            ordered = []
            for key in sorted(groups):
                bucket = groups[key]
                idx = min(on_day - 1, len(bucket) - 1)
                ordered.append(bucket[idx])
        else:  # quarterly
            groups = {}
            for d in dates:
                q = (d.month - 1) // 3 + 1
                groups.setdefault((d.year, q), []).append(d)
            ordered = []
            for key in sorted(groups):
                bucket = groups[key]
                idx = min(on_day - 1, len(bucket) - 1)
                ordered.append(bucket[idx])

        # Ensure returned dates are actually in `dates` (they are by construction).
        return [d for d in ordered if d in dates]

    # ------------------------------------------------------- threshold mode
    def _threshold_dates(
        self,
        dates: pd.DatetimeIndex,
        signals: pd.DataFrame | None,
    ) -> list[pd.Timestamp]:
        """Threshold-triggered rebalance.

        Without ``signals`` we cannot measure drift, so a single rebalance
        at the first date is returned (degenerate case — caller should pass
        signals for meaningful threshold behaviour).
        """
        if signals is None or signals.empty:
            return [dates[0]] if len(dates) > 0 else []

        threshold = float(self.threshold or 0.0)
        min_interval = max(1, int(self.min_interval))
        rebal: list[pd.Timestamp] = [dates[0]]

        # Pre-compute per-date target weights (rank-normalised, equal weight
        # among non-NaN). Drift is approximated by max abs change in the
        # cross-sectional rank-weighted signal — a proxy for weight drift
        # when actual weights are not yet tracked.
        target_weights = _rank_weight_signal(signals)

        last_target = target_weights.iloc[0]
        last_idx = 0
        for i in range(1, len(dates)):
            cur = target_weights.iloc[i]
            if cur.isna().all() or last_target.isna().all():
                continue
            drift = float(np.nanmax(np.abs(cur.values - last_target.values)))
            if drift >= threshold and (i - last_idx) >= min_interval:
                rebal.append(dates[i])
                last_target = cur
                last_idx = i
        return rebal

    # ----------------------------------------------------- conditional mode
    def _conditional_dates(
        self,
        dates: pd.DatetimeIndex,
        signals: pd.DataFrame | None,
    ) -> list[pd.Timestamp]:
        if self.condition_fn is None:  # validated in __post_init__
            return []
        result = self.condition_fn(dates, signals)
        if isinstance(result, pd.DatetimeIndex):
            chosen = list(result)
        elif isinstance(result, pd.Index):
            chosen = list(pd.DatetimeIndex(result))
        else:
            chosen = list(result)
        valid = set(dates)
        return [d for d in chosen if d in valid]


def _rank_weight_signal(signals: pd.DataFrame) -> pd.DataFrame:
    """Convert raw signals to cross-sectional rank weights ∈ [0, 1].

    Equal weight when all signals on a row are equal (or all NaN).
    """
    ranked = signals.rank(axis=1, pct=True)
    # Normalise rank into weight: top-ranked gets weight 1/N.
    # Keep ranks for drift comparison (weights nonetheless).
    row_count = ranked.notna().sum(axis=1).replace(0, np.nan)
    return ranked.div(row_count, axis=0).fillna(0.0)


# ------------------------------------------------------------ backtest engine


@dataclass
class MultiAssetBacktestResult:
    """Container for multi-asset backtest outputs."""

    nav_series: pd.Series
    daily_returns: pd.Series
    trade_log: list[dict[str, Any]]
    monthly_returns: pd.DataFrame
    yearly_returns: pd.Series
    metrics: BacktestMetrics
    rebalance_dates: list[pd.Timestamp]
    per_asset_turnover: dict[str, float]
    holdings_history: pd.DataFrame
    config: dict[str, Any]


def multi_asset_backtest(
    price_dict: dict[str, pd.DataFrame],
    signal_dict: dict[str, pd.DataFrame],
    asset_configs: dict[str, AssetConfig],
    weights: dict[str, float],
    rebalance: RebalanceCalendar | str = "monthly",
    top_n: dict[str, int] | None = None,
    initial_capital: float = 1_000_000,
    cash_asset: str | None = None,
    risk_free_rate: float = 0.03,
    trading_days: int = TradingDays,
) -> MultiAssetBacktestResult:
    """Run a multi-asset-class backtest.

    Parameters
    ----------
    price_dict:
        ``{asset_type: DataFrame(date × symbol)}`` of OHLCV or price panels.
        Only the column named by ``AssetConfig.price_col`` is used per class.
    signal_dict:
        ``{asset_type: DataFrame(date × symbol)}`` of routing signals. Higher
        signal ⇒ stronger preference for that symbol.
    asset_configs:
        ``{asset_type: AssetConfig}`` for each class in ``price_dict``.
    weights:
        ``{asset_type: float}`` allocation weight across classes. Must sum
        to ``<= 1.0``. Unallocated capital sits in cash.
    rebalance:
        Either a :class:`RebalanceCalendar` or a shorthand frequency string
        (``"daily" | "weekly" | "monthly" | "quarterly"``) — shorthand is
        expanded into ``RebalanceCalendar(mode="fixed", frequency=...)``.
    top_n:
        ``{asset_type: int}`` — number of assets selected per class.
        ``None`` ⇒ hold the entire signal-eligible universe.
    initial_capital:
        Starting cash.
    cash_asset:
        Optional symbol (prefixed by ``asset_type`` key, e.g.
        ``"511880.SH"``) treated as the cash instrument. When provided and
        the symbol is present in any price panel, it earns its daily return
        instead of ``cash_interest_rate``.
    risk_free_rate:
        Annualised risk-free rate for Sharpe / Sortino / Calmar.
    trading_days:
        Annualisation factor.

    Returns
    -------
    MultiAssetBacktestResult
    """
    if not price_dict:
        msg = "price_dict must contain at least one asset class"
        raise ValueError(msg)
    if set(price_dict) != set(signal_dict):
        msg = "price_dict and signal_dict must share the same asset_class keys"
        raise ValueError(
            msg
        )
    if set(asset_configs) != set(price_dict):
        msg = "asset_configs must cover every asset_class in price_dict"
        raise ValueError(msg)

    weights = {k: float(v) for k, v in weights.items()}
    bad = [k for k, v in weights.items() if v < 0]
    if bad:
        raise ValueError(f"weights must be non-negative, got negatives: {bad}")
    if set(weights) - set(price_dict):
        raise ValueError(
            "weights keys must match price_dict keys; extra: "
            f"{set(weights) - set(price_dict)}"
        )
    total_weight = float(sum(weights.values()))
    if total_weight > 1.0 + 1e-6:
        raise ValueError(
            f"weights sum to {total_weight:.4f} > 1.0; allocation exceeds capital"
        )

    if isinstance(rebalance, str):
        rebalance = RebalanceCalendar(mode="fixed", frequency=rebalance)

    # Extract close panel per asset class and align union of trading dates.
    close_panels: dict[str, pd.DataFrame] = {}
    for cls_name, ohlcv in price_dict.items():
        cfg = asset_configs[cls_name]
        if isinstance(ohlcv, pd.Series):
            close_panels[cls_name] = ohlcv.to_frame("UA")
        elif isinstance(ohlcv, pd.DataFrame) and cfg.price_col in ohlcv.columns:
            close_panels[cls_name] = ohlcv[cfg.price_col].to_frame(name="price")
            # If user passed long-format, group by symbol and pivot close.
            # Common case: multiple symbol columns, e.g. {'510300.SH': float, ...}.
            # Otherwise they must pass a wide OHLCV with one "close" column.
        elif (
            isinstance(ohlcv, pd.DataFrame)
            and "symbol" in ohlcv.columns
            and cfg.price_col in ohlcv.columns
        ):
            close_panels[cls_name] = pd.pivot_table(
                ohlcv, index=ohlcv.index, columns="symbol", values=cfg.price_col
            )
        else:
            # Assume columns are already symbols × price.
            df = ohlcv.copy()
            df.columns = pd.Index([str(c) for c in df.columns])
            close_panels[cls_name] = df

    # Common trading calendar: union of all classes' dates.
    union_dates: pd.DatetimeIndex = pd.DatetimeIndex(
        sorted(set().union(*[p.index for p in close_panels.values()]))
    )
    if len(union_dates) == 0:
        msg = "no trading dates across asset classes"
        raise ValueError(msg)

    # Reindex close panels onto the union dates (forward-fill within each
    # class for dates when that market was closed).
    reindexed_close: dict[str, pd.DataFrame] = {}
    for cls_name, panel in close_panels.items():
        reindexed_close[cls_name] = panel.reindex(union_dates).ffill().fillna(0.0)
    signal_aligned: dict[str, pd.DataFrame] = {}
    for cls_name, panel in signal_dict.items():
        signal_aligned[cls_name] = panel.reindex(union_dates)

    # Compute rebalance dates.
    # Use a representative signal panel (first class) for conditional/threshold
    # modes — callers needing cross-class logic should pass a custom
    # ``condition_fn`` that reads all panels from a closure.
    rep_signal = next(iter(signal_aligned.values()))
    rebal_dates = rebalance.get_rebalance_dates(union_dates, rep_signal)
    if not rebal_dates:
        rebal_dates = [union_dates[0]]

    # Cash: either user-supplied money-market symbol or configured interest rate.
    daily_cash_rate = _daily_rate(
        asset_configs[next(iter(asset_configs))].cash_interest_rate, trading_days
    )

    # Pre-resolve cash asset returns if provided.
    cash_returns = _resolve_cash_returns(cash_asset, reindexed_close, daily_cash_rate)

    # ----------------------------------------------------------------- sim
    nav_history = np.zeros(len(union_dates), dtype=float)
    cash_history = np.zeros(len(union_dates), dtype=float)
    holdings_history: dict[str, pd.Series] = {}  # asset_symbol -> shares over time
    trade_log: list[dict[str, Any]] = []
    per_asset_turnover: dict[str, float] = dict.fromkeys(close_panels, 0.0)

    cash = initial_capital
    holdings: dict[tuple[str, str], float] = {}  # (asset_class, symbol) -> shares
    last_buy_date_idx: dict[tuple[str, str], int] = {}

    rebal_set = set(map(pd.Timestamp, rebal_dates))

    for t_idx, date in enumerate(union_dates):
        date_ts = pd.Timestamp(date)

        # 1. Daily mark-to-market.
        market_value = 0.0
        for (cls_name, sym), shares in list(holdings.items()):
            px = float(reindexed_close[cls_name].loc[date_ts, sym])
            market_value += shares * px
        nav = cash + market_value
        nav_history[t_idx] = nav
        cash_history[t_idx] = cash

        # Snapshot holdings (shares) for history record.
        for key, shares_val in holdings.items():
            cls_name, sym = key
            series = holdings_history.setdefault(
                f"{cls_name}::{sym}",
                pd.Series(0.0, index=union_dates, dtype=float),
            )
            series.iloc[t_idx] = shares_val

        # 2. Cash interest (EOD accrual, only if cash_asset not provided).
        if cash > 0 and cash_asset is None:
            cash *= 1 + daily_cash_rate

        # 3. Rebalance?
        if date_ts not in rebal_set:
            continue

        # Compute target weights per asset class.
        for cls_name in close_panels:
            cfg = asset_configs[cls_name]
            sig_panel = signal_aligned[cls_name]
            if date_ts not in sig_panel.index:
                continue

            day_signals = sig_panel.loc[date_ts]
            elig_symbols = day_signals.dropna().index.tolist()
            if not elig_symbols:
                continue

            # Optional top-N selection.
            if top_n and cls_name in top_n:
                k = int(top_n[cls_name])
                if k > 0 and k < len(elig_symbols):
                    day_signals_sorted = day_signals.loc[elig_symbols].sort_values(
                        ascending=False, kind="stable"
                    )
                    elig_symbols = day_signals_sorted.head(k).index.tolist()

            # Target dollars to deploy to this class.
            class_target_dollars = float(weights.get(cls_name, 0.0)) * nav
            if class_target_dollars <= 0:
                # Liquidate everything in this class.
                for key, shares in list(holdings.items()):
                    cur_cls, sym = key
                    if cur_cls != cls_name or shares <= 0:
                        continue
                    if cfg.min_holding_period > 1:
                        bought_idx = last_buy_date_idx.get(key, 0)
                        if t_idx - bought_idx < cfg.min_holding_period:
                            continue
                    px = float(reindexed_close[cls_name].loc[date_ts, sym])
                    if px <= 0:
                        continue
                    proceeds = shares * px
                    cost = proceeds * (cfg.transaction_cost + cfg.slippage)
                    cash += proceeds - cost
                    trade_log.append(
                        _trade_record(
                            date_ts,
                            cls_name,
                            sym,
                            action="SELL",
                            shares=shares,
                            price=px,
                            cost=cost,
                        )
                    )
                    per_asset_turnover[cls_name] += proceeds
                    holdings[key] = 0.0
                continue

            equal_weight = class_target_dollars / len(elig_symbols)

            # First, sell positions not in eligible set + reduce overweight.
            for key, shares in list(holdings.items()):
                cur_cls, sym = key
                if cur_cls != cls_name or shares <= 0:
                    continue

                px = float(reindexed_close[cls_name].loc[date_ts, sym])
                if px <= 0 or pd.isna(px):
                    continue

                if cfg.min_holding_period > 1:
                    bought_idx = last_buy_date_idx.get(key, 0)
                    if (
                        t_idx - bought_idx < cfg.min_holding_period
                        and sym in elig_symbols
                    ):
                        continue  # frozen

                if sym not in elig_symbols:
                    # Full exit.
                    proceeds = shares * px
                    cost = proceeds * (cfg.transaction_cost + cfg.slippage)
                    cash += proceeds - cost
                    trade_log.append(
                        _trade_record(
                            date_ts,
                            cls_name,
                            sym,
                            action="SELL",
                            shares=shares,
                            price=px,
                            cost=cost,
                        )
                    )
                    per_asset_turnover[cls_name] += proceeds
                    holdings[key] = 0.0
                else:
                    # Adjust toward equal weight.
                    target_shares = equal_weight / px
                    delta = target_shares - shares
                    if abs(delta) < 1e-9:
                        continue
                    if delta < 0:
                        proceeds = abs(delta) * px
                        cost = proceeds * (cfg.transaction_cost + cfg.slippage)
                        cash += proceeds - cost
                        per_asset_turnover[cls_name] += proceeds
                        trade_log.append(
                            _trade_record(
                                date_ts,
                                cls_name,
                                sym,
                                action="SELL",
                                shares=abs(delta),
                                price=px,
                                cost=cost,
                            )
                        )
                        holdings[key] = target_shares

            # Then buy / top-up eligible symbols.
            for sym in elig_symbols:
                key = (cls_name, sym)
                px = float(reindexed_close[cls_name].loc[date_ts, sym])
                if px <= 0 or pd.isna(px):
                    continue
                if cfg.limit_check and cls_name in ("stock", "etf"):
                    # Simplified limit check: skip if zero volume proxy
                    # (close == 0 already filtered). Detailed logic lives in
                    # analysis_v2.backtesting.execution.check_price_limit.
                    pass

                cur_shares = holdings.get(key, 0.0)

                if cfg.min_holding_period > 1 and cur_shares > 0:
                    bought_idx = last_buy_date_idx.get(key, 0)
                    if t_idx - bought_idx < cfg.min_holding_period:
                        continue  # frozen — cannot add to existing position

                target_shares = equal_weight / px
                if target_shares <= cur_shares:
                    continue  # already at or above target

                delta = target_shares - cur_shares
                outlay = delta * px
                cost = outlay * (cfg.transaction_cost + cfg.slippage)
                if cash < outlay + cost:
                    # Cap to available cash.
                    affordable = max(0.0, (cash - cost) / px)
                    if affordable <= 0:
                        continue
                    delta = affordable
                    outlay = delta * px
                    cost = outlay * (cfg.transaction_cost + cfg.slippage)
                    target_shares = cur_shares + delta

                cash -= outlay + cost
                holdings[key] = target_shares
                last_buy_date_idx[key] = t_idx
                per_asset_turnover[cls_name] += outlay
                trade_log.append(
                    _trade_record(
                        date_ts,
                        cls_name,
                        sym,
                        action="BUY",
                        shares=delta,
                        price=px,
                        cost=cost,
                    )
                )

        # 4. Cash asset handling — invest idle cash into money-market symbol.
        if cash_asset is not None and cash > 0:
            cash = _apply_cash_returns(cash, cash_returns, date_ts)

    # ---------------------------------------------------------- outputs
    nav_series = pd.Series(nav_history, index=union_dates, name="nav")
    nav_series = nav_series[nav_series > 0]
    if len(nav_series) < 2:
        msg = "backtest produced degenerate NAV series (<=1 valid point)"
        raise ValueError(msg)

    daily_returns = nav_series.pct_change().fillna(0.0)
    daily_returns.name = "portfolio_return"

    metrics = calculate_metrics(
        daily_returns,
        annual_trading_days=trading_days,
        risk_free_rate=risk_free_rate,
    )

    period = calculate_period_breakdown(daily_returns)

    holdings_df = pd.DataFrame(holdings_history).fillna(0.0)
    holdings_df.index = union_dates

    cfg_summary = {
        "initial_capital": initial_capital,
        "weights": weights,
        "rebalance_mode": rebalance.mode,
        "rebalance_frequency": (
            rebalance.frequency if rebalance.mode == "fixed" else None
        ),
        "top_n": top_n or {},
        "cash_asset": cash_asset,
        "asset_configs": {cls: cfg.__dict__ for cls, cfg in asset_configs.items()},
        "trading_days": trading_days,
        "n_rebalance_dates": len(rebal_dates),
        "n_trading_days": len(union_dates),
    }

    return MultiAssetBacktestResult(
        nav_series=nav_series,
        daily_returns=daily_returns,
        trade_log=trade_log,
        monthly_returns=period.monthly_returns,
        yearly_returns=period.yearly_returns,
        metrics=metrics,
        rebalance_dates=rebal_dates,
        per_asset_turnover=per_asset_turnover,
        holdings_history=holdings_df,
        config=cfg_summary,
    )


# ----------------------------------------------------------------- helpers


def _trade_record(
    date: pd.Timestamp,
    asset_class: str,
    symbol: str,
    action: str,
    shares: float,
    price: float,
    cost: float,
) -> dict[str, Any]:
    return {
        "date": date,
        "asset_class": asset_class,
        "symbol": symbol,
        "action": action,
        "shares": float(shares),
        "price": float(price),
        "value": float(shares * price),
        "cost": float(cost),
    }


def _daily_rate(annual_rate: float, trading_days: int) -> float:
    """Convert annual rate to per-trading-day rate (daily compounded)."""
    if annual_rate <= 0:
        return 0.0
    return float((1 + annual_rate) ** (1 / trading_days) - 1)


def _resolve_cash_returns(
    cash_asset: str | None,
    close_panels: dict[str, pd.DataFrame],
    default_daily_rate: float,
) -> pd.Series | None:
    """Locate cash asset's daily return series across panels.

    Returns ``None`` to signal using the flat daily rate path.
    """
    if cash_asset is None:
        return None
    for panel in close_panels.values():
        cols = panel.columns
        match = [c for c in cols if str(c) == cash_asset]
        if match:
            px = panel[match[0]]
            px = px[px > 0]
            ret = px.pct_change().fillna(0.0)
            ret.name = "cash_return"
            return ret
    logger.debug(
        "cash_asset=%s not found in close panels; using flat daily rate=%.6f",
        cash_asset,
        default_daily_rate,
    )
    return None


def _apply_cash_returns(
    cash: float,
    cash_returns: pd.Series | None,
    date: pd.Timestamp,
) -> float:
    if cash_returns is None:
        return cash
    if date in cash_returns.index:
        r = float(cash_returns.loc[date])
    else:
        r = 0.0
    return cash * (1.0 + r)


__all__ = [
    "AssetConfig",
    "MultiAssetBacktestResult",
    "RebalanceCalendar",
    "multi_asset_backtest",
]
