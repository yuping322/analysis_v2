"""
Intraday T+0 Optimizer & Asymmetric A-Share Buy Execution Policy.

Provides two production-ready modules:
1. T0IntradayBacktester:
   - Supports both 5-minute and 15-minute bars (auto-detected or explicit).
   - Evaluates ``minute_orb_breakout`` (first 30-min opening range) and
     ``minute_vwap_reversion`` (intraday VWAP Z-score mean reversion).
   - Enforces configurable intraday trailing stop-loss (None, 0.5%, 0.8%, 1.2%),
     daily max-loss circuit breaker, same-day 14:55 forced flat close,
     and 0.04% round-trip ETF transaction cost.
2. AShareBuyExecutionPolicy:
   - Production-ready asymmetric execution wrapper for T+1 A-share equities.
   - Uses ``IntradayVWAPExecutor`` ONLY for ``buy`` orders to avoid opening
     emotional spikes and capture VWAP pullback stabilization.
   - Uses immediate open / early execution for ``sell`` orders to avoid
     adverse intraday drift when exiting positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time as dt_time
from typing import Literal

import numpy as np
import pandas as pd

from .intraday_execution import ExecutionComparison, IntradayVWAPExecutor


@dataclass
class T0Trade:
    """Single intraday T+0 round-trip trade record."""

    symbol: str
    trade_date: str
    strategy: str
    bar_minutes: int
    direction: Literal["buy", "sell"]
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    gross_return: float
    net_return: float
    exit_reason: Literal[
        "trailing_stop",
        "daily_loss_circuit_breaker",
        "forced_flat_1455",
    ]
    peak_favorable_return: float


@dataclass
class T0BacktestSummary:
    """Aggregated performance summary for a T+0 intraday strategy configuration."""

    strategy: str
    bar_minutes: int
    trailing_stop_pct: float | None
    daily_max_loss_pct: float | None
    round_trip_cost: float
    n_trades: int
    n_trading_days: int
    win_rate: float
    payoff_ratio: float
    avg_net_return: float
    cumulative_net_return: float
    sharpe: float
    max_drawdown: float
    trailing_stop_exits: int = 0
    circuit_breaker_exits: int = 0
    forced_flat_exits: int = 0
    trades: list[T0Trade] = field(default_factory=list)
    per_symbol: dict[str, dict[str, float | int]] = field(default_factory=dict)


def _extract_timestamps(df: pd.DataFrame) -> pd.Series:
    """Extract a normalized datetime Series from ``day``, ``date``, or index."""
    if "day" in df.columns:
        return pd.to_datetime(df["day"])
    if "date" in df.columns:
        return pd.to_datetime(df["date"])
    return pd.to_datetime(pd.Series(df.index, index=df.index))


def _infer_bar_minutes(ts: pd.Series) -> int:
    """Infer bar interval in minutes from consecutive intra-day timestamp deltas."""
    if len(ts) < 2:
        return 5
    ordered = ts.sort_values()
    diffs = ordered.diff().dt.total_seconds().dropna() / 60.0
    intraday_diffs = diffs[(diffs > 0) & (diffs <= 60)]
    if intraday_diffs.empty:
        return 5
    return max(1, int(round(float(intraday_diffs.median()))))


def _parse_hhmm(hhmm: str) -> dt_time:
    parts = hhmm.strip().split(":")
    return dt_time(int(parts[0]), int(parts[1]))


def _compute_metrics(
    trades: list[T0Trade],
    all_trading_dates: list[str],
) -> dict[str, float | int]:
    """Compute trade-level and daily-equity performance metrics."""
    n = len(trades)
    n_days = len(all_trading_dates)
    if n == 0:
        return {
            "n_trades": 0,
            "n_trading_days": n_days,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "avg_net_return": 0.0,
            "cumulative_net_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "trailing_stop_exits": 0,
            "circuit_breaker_exits": 0,
            "forced_flat_exits": 0,
        }

    net_rets = np.array([t.net_return for t in trades], dtype=float)
    wins = net_rets[net_rets > 0]
    losses = net_rets[net_rets < 0]

    win_rate = float(len(wins) / n)
    if len(wins) > 0 and len(losses) > 0:
        payoff_ratio = float(wins.mean() / abs(losses.mean()))
    elif len(wins) > 0 and len(losses) == 0:
        payoff_ratio = float("inf")
    else:
        payoff_ratio = 0.0

    avg_net_return = float(net_rets.mean())

    # Aggregate equal-weight daily portfolio returns across all trading dates
    daily_bucket: dict[str, list[float]] = {d: [] for d in all_trading_dates}
    for t in trades:
        daily_bucket.setdefault(t.trade_date, []).append(t.net_return)

    ordered_dates = sorted(daily_bucket.keys())
    daily_rets = np.array(
        [float(np.mean(daily_bucket[d])) if daily_bucket[d] else 0.0 for d in ordered_dates],
        dtype=float,
    )

    equity = np.cumprod(1.0 + daily_rets)
    cumulative_net_return = float(equity[-1] - 1.0) if len(equity) > 0 else 0.0

    if len(daily_rets) > 1:
        std_daily = float(np.std(daily_rets, ddof=1))
        sharpe = (
            float(np.mean(daily_rets) / std_daily * np.sqrt(252.0))
            if std_daily > 1e-12
            else 0.0
        )
    else:
        sharpe = 0.0

    if len(equity) > 0:
        running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
        drawdowns = equity / running_peak - 1.0
        max_drawdown = float(drawdowns.min())
    else:
        max_drawdown = 0.0

    return {
        "n_trades": n,
        "n_trading_days": n_days,
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
        "avg_net_return": avg_net_return,
        "cumulative_net_return": cumulative_net_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "trailing_stop_exits": sum(1 for t in trades if t.exit_reason == "trailing_stop"),
        "circuit_breaker_exits": sum(
            1 for t in trades if t.exit_reason == "daily_loss_circuit_breaker"
        ),
        "forced_flat_exits": sum(1 for t in trades if t.exit_reason == "forced_flat_1455"),
    }


class T0IntradayBacktester:
    """Intraday T+0 ETF backtester for 5-min and 15-min bars.

    Supports ``minute_orb_breakout`` (first 30-min opening range) and
    ``minute_vwap_reversion`` (intraday VWAP Z-score deviation) with:
    - Configurable intraday trailing stop-loss (e.g. None, 0.5%, 0.8%, 1.2%)
    - Configurable daily max-loss circuit breaker
    - Same-day forced flat close at ``force_flat_time`` (default ``14:55``)
    - Round-trip ETF transaction cost (default ``0.04%`` = 4 bps)
    """

    SUPPORTED_STRATEGIES = ("minute_orb_breakout", "minute_vwap_reversion")

    def __init__(
        self,
        bar_minutes: int | None = None,
        trailing_stop_pct: float | None = None,
        daily_max_loss_pct: float | None = 0.015,
        force_flat_time: str = "14:55",
        round_trip_cost: float = 0.0004,
        orb_range_minutes: int = 30,
        orb_min_vol_ratio: float = 1.2,
        orb_min_range_pct: float = 0.002,
        vwap_z_threshold: float = 2.0,
        vwap_min_minutes: int = 60,
        entry_cutoff_minutes: int = 30,
        allow_short: bool = True,
    ):
        if trailing_stop_pct is not None and trailing_stop_pct <= 0:
            raise ValueError("trailing_stop_pct must be positive or None")
        if daily_max_loss_pct is not None and daily_max_loss_pct <= 0:
            raise ValueError("daily_max_loss_pct must be positive or None")
        if round_trip_cost < 0:
            raise ValueError("round_trip_cost must be non-negative")

        self.bar_minutes = bar_minutes
        self.trailing_stop_pct = trailing_stop_pct
        self.daily_max_loss_pct = daily_max_loss_pct
        self.force_flat_time = force_flat_time
        self._force_flat_dt = _parse_hhmm(force_flat_time)
        self.round_trip_cost = round_trip_cost
        self.orb_range_minutes = orb_range_minutes
        self.orb_min_vol_ratio = orb_min_vol_ratio
        self.orb_min_range_pct = orb_min_range_pct
        self.vwap_z_threshold = vwap_z_threshold
        self.vwap_min_minutes = vwap_min_minutes
        self.entry_cutoff_minutes = entry_cutoff_minutes
        self.allow_short = allow_short

    def _find_flat_index(self, ts_list: list[pd.Timestamp]) -> int:
        """Return the index of the first bar at or after ``force_flat_time``."""
        for idx, ts in enumerate(ts_list):
            if ts.time() >= self._force_flat_dt:
                return idx
        return len(ts_list) - 1

    def _detect_day_entry(
        self,
        grp: pd.DataFrame,
        strategy: str,
        bar_minutes: int,
        flat_idx: int,
    ) -> tuple[int, Literal["buy", "sell"]] | None:
        """Detect at most one intraday entry on a single trading day."""
        n_bars = len(grp)
        cutoff_bars = max(1, int(round(self.entry_cutoff_minutes / bar_minutes)))
        last_entry_idx = min(flat_idx - 1, n_bars - cutoff_bars - 1)

        if strategy == "minute_orb_breakout":
            range_bars = max(1, int(round(self.orb_range_minutes / bar_minutes)))
            if last_entry_idx < range_bars:
                return None

            highs = grp["high"].astype(float).to_numpy()
            lows = grp["low"].astype(float).to_numpy()
            closes = grp["close"].astype(float).to_numpy()
            vols = grp["volume"].astype(float).fillna(0.0).to_numpy()

            or_high = float(np.max(highs[:range_bars]))
            or_low = float(np.min(lows[:range_bars]))
            if or_low <= 0 or (or_high - or_low) / or_low < self.orb_min_range_pct:
                return None

            for i in range(range_bars, last_entry_idx + 1):
                avg_v = float(np.mean(vols[:i]))
                if avg_v <= 0:
                    continue
                vr = float(vols[i]) / avg_v
                if vr < self.orb_min_vol_ratio:
                    continue
                if closes[i] > or_high:
                    return i, "buy"
                if self.allow_short and closes[i] < or_low:
                    return i, "sell"
            return None

        if strategy == "minute_vwap_reversion":
            min_bars = max(3, int(round(self.vwap_min_minutes / bar_minutes)))
            if last_entry_idx < min_bars:
                return None

            highs = grp["high"].astype(float).to_numpy()
            lows = grp["low"].astype(float).to_numpy()
            closes = grp["close"].astype(float).to_numpy()
            vols = grp["volume"].astype(float).fillna(0.0).to_numpy()

            typical = (highs + lows + closes) / 3.0
            cum_v = np.cumsum(vols)
            vwap = np.where(cum_v > 0, np.cumsum(typical * vols) / cum_v, closes)
            dev = (closes - vwap) / np.where(vwap > 0, vwap, 1.0)

            for i in range(min_bars, last_entry_idx + 1):
                std = float(np.std(dev[: i + 1]))
                if std <= 1e-6:
                    continue
                z = float(dev[i] / std)
                if z <= -self.vwap_z_threshold:
                    return i, "buy"
                if self.allow_short and z >= self.vwap_z_threshold:
                    return i, "sell"
            return None

        raise ValueError(
            f"Unsupported strategy '{strategy}'. Choose from {self.SUPPORTED_STRATEGIES}."
        )

    def _simulate_exit(
        self,
        grp: pd.DataFrame,
        entry_idx: int,
        flat_idx: int,
        direction: Literal["buy", "sell"],
    ) -> tuple[int, float, Literal["trailing_stop", "daily_loss_circuit_breaker", "forced_flat_1455"], float]:
        """Simulate causal bar-by-bar exit with trailing stop, daily circuit breaker, and 14:55 flat."""
        opens = grp["open"].astype(float).to_numpy()
        highs = grp["high"].astype(float).to_numpy()
        lows = grp["low"].astype(float).to_numpy()
        closes = grp["close"].astype(float).to_numpy()

        entry_px = float(closes[entry_idx])
        peak_px = entry_px
        peak_fav_ret = 0.0

        cb_px = None
        if self.daily_max_loss_pct is not None:
            cb_px = (
                entry_px * (1.0 - self.daily_max_loss_pct)
                if direction == "buy"
                else entry_px * (1.0 + self.daily_max_loss_pct)
            )

        for j in range(entry_idx + 1, flat_idx + 1):
            if direction == "buy":
                # 1. Check daily max-loss circuit breaker against bar open/low
                if cb_px is not None and lows[j] <= cb_px:
                    exit_px = float(min(opens[j], cb_px))
                    return j, exit_px, "daily_loss_circuit_breaker", peak_fav_ret

                # 2. Check trailing stop against prior peak before updating peak (strictly causal)
                if self.trailing_stop_pct is not None:
                    ts_px = peak_px * (1.0 - self.trailing_stop_pct)
                    if lows[j] <= ts_px:
                        exit_px = float(min(opens[j], ts_px))
                        return j, exit_px, "trailing_stop", peak_fav_ret

                # 3. Update favorable peak with bar high
                if highs[j] > peak_px:
                    peak_px = float(highs[j])
                    peak_fav_ret = max(peak_fav_ret, (peak_px - entry_px) / entry_px)

                # 4. Check if close reversed below updated trailing stop
                if self.trailing_stop_pct is not None:
                    ts_px_post = peak_px * (1.0 - self.trailing_stop_pct)
                    if closes[j] <= ts_px_post:
                        return j, float(closes[j]), "trailing_stop", peak_fav_ret
            else:
                # Short / base-position sell-high-buy-low
                if cb_px is not None and highs[j] >= cb_px:
                    exit_px = float(max(opens[j], cb_px))
                    return j, exit_px, "daily_loss_circuit_breaker", peak_fav_ret

                if self.trailing_stop_pct is not None:
                    ts_px = peak_px * (1.0 + self.trailing_stop_pct)
                    if highs[j] >= ts_px:
                        exit_px = float(max(opens[j], ts_px))
                        return j, exit_px, "trailing_stop", peak_fav_ret

                if lows[j] < peak_px:
                    peak_px = float(lows[j])
                    peak_fav_ret = max(peak_fav_ret, (entry_px - peak_px) / entry_px)

                if self.trailing_stop_pct is not None:
                    ts_px_post = peak_px * (1.0 + self.trailing_stop_pct)
                    if closes[j] >= ts_px_post:
                        return j, float(closes[j]), "trailing_stop", peak_fav_ret

        return flat_idx, float(closes[flat_idx]), "forced_flat_1455", peak_fav_ret

    def backtest_symbol(
        self,
        df: pd.DataFrame,
        symbol: str,
        strategy: str = "minute_orb_breakout",
    ) -> list[T0Trade]:
        """Run T+0 intraday backtest on a single symbol's minute DataFrame."""
        if df.empty:
            return []

        work = df.copy()
        work["_ts"] = _extract_timestamps(work)
        work = work.sort_values("_ts").reset_index(drop=True)
        bar_minutes = (
            self.bar_minutes if self.bar_minutes is not None else _infer_bar_minutes(work["_ts"])
        )
        work["_d"] = work["_ts"].dt.date

        trades: list[T0Trade] = []
        for trade_date, grp in work.groupby("_d", sort=True):
            grp = grp.sort_values("_ts").reset_index(drop=True)
            ts_list = list(grp["_ts"])
            flat_idx = self._find_flat_index(ts_list)
            if flat_idx <= 1:
                continue

            entry = self._detect_day_entry(grp, strategy, bar_minutes, flat_idx)
            if entry is None:
                continue
            entry_idx, direction = entry
            entry_px = float(grp["close"].iloc[entry_idx])
            if entry_px <= 0:
                continue

            exit_idx, exit_px, exit_reason, peak_fav_ret = self._simulate_exit(
                grp, entry_idx, flat_idx, direction
            )
            gross_ret = (
                (exit_px - entry_px) / entry_px
                if direction == "buy"
                else (entry_px - exit_px) / entry_px
            )
            net_ret = gross_ret - self.round_trip_cost

            trades.append(
                T0Trade(
                    symbol=symbol,
                    trade_date=str(trade_date),
                    strategy=strategy,
                    bar_minutes=bar_minutes,
                    direction=direction,
                    entry_time=str(ts_list[entry_idx]),
                    exit_time=str(ts_list[exit_idx]),
                    entry_price=entry_px,
                    exit_price=exit_px,
                    gross_return=float(gross_ret),
                    net_return=float(net_ret),
                    exit_reason=exit_reason,
                    peak_favorable_return=float(peak_fav_ret),
                )
            )
        return trades

    def backtest_universe(
        self,
        data_by_symbol: dict[str, pd.DataFrame],
        strategy: str = "minute_orb_breakout",
    ) -> T0BacktestSummary:
        """Run T+0 backtest across a dict of ``{symbol: minute_df}``."""
        all_trades: list[T0Trade] = []
        all_dates: set[str] = set()
        per_symbol: dict[str, dict[str, float | int]] = {}
        inferred_bar_minutes = self.bar_minutes

        for sym, df in sorted(data_by_symbol.items()):
            if df.empty:
                per_symbol[sym] = _compute_metrics([], [])
                continue
            ts = _extract_timestamps(df)
            if inferred_bar_minutes is None:
                inferred_bar_minutes = _infer_bar_minutes(ts)
            sym_dates = sorted({str(d) for d in ts.dt.date.unique()})
            all_dates.update(sym_dates)
            sym_trades = self.backtest_symbol(df, sym, strategy=strategy)
            all_trades.extend(sym_trades)
            per_symbol[sym] = _compute_metrics(sym_trades, sym_dates)

        agg = _compute_metrics(all_trades, sorted(all_dates))
        return T0BacktestSummary(
            strategy=strategy,
            bar_minutes=int(inferred_bar_minutes or 5),
            trailing_stop_pct=self.trailing_stop_pct,
            daily_max_loss_pct=self.daily_max_loss_pct,
            round_trip_cost=self.round_trip_cost,
            n_trades=int(agg["n_trades"]),
            n_trading_days=int(agg["n_trading_days"]),
            win_rate=float(agg["win_rate"]),
            payoff_ratio=float(agg["payoff_ratio"]),
            avg_net_return=float(agg["avg_net_return"]),
            cumulative_net_return=float(agg["cumulative_net_return"]),
            sharpe=float(agg["sharpe"]),
            max_drawdown=float(agg["max_drawdown"]),
            trailing_stop_exits=int(agg["trailing_stop_exits"]),
            circuit_breaker_exits=int(agg["circuit_breaker_exits"]),
            forced_flat_exits=int(agg["forced_flat_exits"]),
            trades=all_trades,
            per_symbol=per_symbol,
        )

    def grid_search(
        self,
        data_by_symbol: dict[str, pd.DataFrame],
        strategies: list[str] | None = None,
        trailing_stops: list[float | None] | None = None,
    ) -> pd.DataFrame:
        """Sweep strategies and trailing stop-loss levels and return a metrics table."""
        strat_list = strategies or list(self.SUPPORTED_STRATEGIES)
        ts_list = (
            trailing_stops if trailing_stops is not None else [None, 0.005, 0.008, 0.012]
        )

        rows: list[dict[str, object]] = []
        for strat in strat_list:
            for ts_pct in ts_list:
                bt = T0IntradayBacktester(
                    bar_minutes=self.bar_minutes,
                    trailing_stop_pct=ts_pct,
                    daily_max_loss_pct=self.daily_max_loss_pct,
                    force_flat_time=self.force_flat_time,
                    round_trip_cost=self.round_trip_cost,
                    orb_range_minutes=self.orb_range_minutes,
                    orb_min_vol_ratio=self.orb_min_vol_ratio,
                    orb_min_range_pct=self.orb_min_range_pct,
                    vwap_z_threshold=self.vwap_z_threshold,
                    vwap_min_minutes=self.vwap_min_minutes,
                    entry_cutoff_minutes=self.entry_cutoff_minutes,
                    allow_short=self.allow_short,
                )
                res = bt.backtest_universe(data_by_symbol, strategy=strat)
                rows.append(
                    {
                        "strategy": res.strategy,
                        "bar_minutes": res.bar_minutes,
                        "trailing_stop_pct": ts_pct,
                        "n_trades": res.n_trades,
                        "n_trading_days": res.n_trading_days,
                        "win_rate": res.win_rate,
                        "payoff_ratio": res.payoff_ratio,
                        "avg_net_return": res.avg_net_return,
                        "cumulative_net_return": res.cumulative_net_return,
                        "sharpe": res.sharpe,
                        "max_drawdown": res.max_drawdown,
                        "trailing_stop_exits": res.trailing_stop_exits,
                        "circuit_breaker_exits": res.circuit_breaker_exits,
                        "forced_flat_exits": res.forced_flat_exits,
                    }
                )
        return pd.DataFrame(rows)


class AShareBuyExecutionPolicy:
    """Asymmetric A-share T+1 execution policy.

    - ``side == "buy"``: Uses ``IntradayVWAPExecutor`` to skip opening emotional
      spikes and fill on intraday VWAP pullback stabilization.
    - ``side == "sell"``: Uses immediate open (``sell_mode="open"``) or early
      first-bar close (``sell_mode="first_bar_close"``) execution rather than
      waiting for an intraday VWAP rebound, avoiding adverse drift on exits.
    """

    def __init__(
        self,
        vwap_executor: IntradayVWAPExecutor | None = None,
        sell_mode: Literal["open", "first_bar_close"] = "open",
        regular_open_cutoff: str = "09:45",
    ):
        if sell_mode not in ("open", "first_bar_close"):
            raise ValueError("sell_mode must be 'open' or 'first_bar_close'")
        self.vwap_executor = vwap_executor or IntradayVWAPExecutor()
        self.sell_mode = sell_mode
        self._regular_open_dt = _parse_hhmm(regular_open_cutoff)

    @staticmethod
    def _normalize_day_df(day_df: pd.DataFrame) -> pd.DataFrame:
        df = day_df.reset_index(drop=True).copy()
        if "day" not in df.columns and "date" in df.columns:
            df["day"] = df["date"].astype(str)
        return df

    def execute_day(
        self,
        day_df: pd.DataFrame,
        side: Literal["buy", "sell"] = "buy",
        trade_date: str = "",
    ) -> ExecutionComparison | None:
        """Execute a single day's order using the asymmetric policy."""
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if day_df.empty:
            return None

        df = self._normalize_day_df(day_df)

        if side == "buy":
            return self.vwap_executor.execute_day(df, side="buy", trade_date=trade_date)

        # Immediate open or early first-bar close for sell orders
        open_px = float(df["open"].iloc[0])
        close_px = float(df["close"].iloc[-1])
        if open_px <= 0:
            return None

        if self.sell_mode == "open":
            exec_px = open_px
            reason = "immediate_open_sell"
        else:
            exec_px = float(df["close"].iloc[0])
            reason = "early_first_bar_sell"

        exec_time = str(df["day"].iloc[0]) if "day" in df.columns else "0"
        saved_bps = (exec_px - open_px) / open_px * 10000.0

        return ExecutionComparison(
            trade_date=trade_date,
            side="sell",
            open_price=open_px,
            exec_price=exec_px,
            exec_time=exec_time,
            close_price=close_px,
            saved_bps=float(saved_bps),
            triggered_by=reason,
        )

    def evaluate_dataframe(
        self,
        df: pd.DataFrame,
        side: Literal["buy", "sell"] = "buy",
        symbol: str = "",
        require_regular_open: bool = True,
    ) -> pd.DataFrame:
        """Evaluate execution across all trading days in a minute DataFrame."""
        cols = [
            "symbol",
            "trade_date",
            "side",
            "open_price",
            "exec_price",
            "exec_time",
            "close_price",
            "saved_bps",
            "triggered_by",
        ]
        if df.empty:
            return pd.DataFrame(columns=cols)

        work = df.copy()
        work["_ts"] = _extract_timestamps(work)
        work = work.sort_values("_ts").reset_index(drop=True)
        work["_d"] = work["_ts"].dt.date

        records: list[dict[str, object]] = []
        for trade_date, grp in work.groupby("_d", sort=True):
            grp = grp.sort_values("_ts").reset_index(drop=True)
            if require_regular_open and grp["_ts"].iloc[0].time() > self._regular_open_dt:
                continue
            res = self.execute_day(grp, side=side, trade_date=str(trade_date))
            if res is None:
                continue
            records.append(
                {
                    "symbol": symbol,
                    "trade_date": res.trade_date,
                    "side": res.side,
                    "open_price": res.open_price,
                    "exec_price": res.exec_price,
                    "exec_time": res.exec_time,
                    "close_price": res.close_price,
                    "saved_bps": res.saved_bps,
                    "triggered_by": res.triggered_by,
                }
            )
        return pd.DataFrame(records, columns=cols) if records else pd.DataFrame(columns=cols)

    def benchmark_universe(
        self,
        data_by_symbol: dict[str, pd.DataFrame],
        require_regular_open: bool = True,
    ) -> dict[str, object]:
        """Benchmark asymmetric buy-only VWAP policy vs symmetric VWAP & naive open."""
        policy_buy_frames: list[pd.DataFrame] = []
        policy_sell_frames: list[pd.DataFrame] = []
        sym_sell_records: list[dict[str, object]] = []
        per_symbol_rows: list[dict[str, object]] = []

        for sym, df in sorted(data_by_symbol.items()):
            b_df = self.evaluate_dataframe(
                df, side="buy", symbol=sym, require_regular_open=require_regular_open
            )
            s_df = self.evaluate_dataframe(
                df, side="sell", symbol=sym, require_regular_open=require_regular_open
            )
            policy_buy_frames.append(b_df)
            policy_sell_frames.append(s_df)

            # Symmetric IntradayVWAPExecutor on sell side for direct comparison
            work = df.copy()
            work["_ts"] = _extract_timestamps(work)
            work = work.sort_values("_ts").reset_index(drop=True)
            work["_d"] = work["_ts"].dt.date
            sym_sell_bps_list: list[float] = []
            for trade_date, grp in work.groupby("_d", sort=True):
                grp = grp.sort_values("_ts").reset_index(drop=True)
                if require_regular_open and grp["_ts"].iloc[0].time() > self._regular_open_dt:
                    continue
                norm = self._normalize_day_df(grp)
                res = self.vwap_executor.execute_day(norm, side="sell", trade_date=str(trade_date))
                if res is not None:
                    sym_sell_bps_list.append(res.saved_bps)
                    sym_sell_records.append(
                        {
                            "symbol": sym,
                            "trade_date": res.trade_date,
                            "saved_bps": res.saved_bps,
                            "triggered_by": res.triggered_by,
                        }
                    )

            buy_mean = float(b_df["saved_bps"].mean()) if not b_df.empty else 0.0
            buy_med = float(b_df["saved_bps"].median()) if not b_df.empty else 0.0
            buy_win = float((b_df["saved_bps"] > 0).mean()) if not b_df.empty else 0.0
            buy_vwap_rate = (
                float((b_df["triggered_by"] == "vwap_pullback_stabilize").mean())
                if not b_df.empty
                else 0.0
            )
            policy_sell_mean = float(s_df["saved_bps"].mean()) if not s_df.empty else 0.0
            sym_sell_mean = float(np.mean(sym_sell_bps_list)) if sym_sell_bps_list else 0.0

            per_symbol_rows.append(
                {
                    "symbol": sym,
                    "n_days": int(len(b_df)),
                    "policy_buy_saved_bps": buy_mean,
                    "policy_buy_median_bps": buy_med,
                    "policy_buy_win_rate": buy_win,
                    "vwap_trigger_rate": buy_vwap_rate,
                    "policy_sell_saved_bps": policy_sell_mean,
                    "symmetric_vwap_sell_saved_bps": sym_sell_mean,
                    "policy_round_trip_bps": buy_mean + policy_sell_mean,
                    "symmetric_round_trip_bps": buy_mean + sym_sell_mean,
                    "asymmetric_advantage_bps": (buy_mean + policy_sell_mean)
                    - (buy_mean + sym_sell_mean),
                }
            )

        all_buy = pd.concat(policy_buy_frames, ignore_index=True) if policy_buy_frames else pd.DataFrame()
        all_sell = pd.concat(policy_sell_frames, ignore_index=True) if policy_sell_frames else pd.DataFrame()
        all_sym_sell = pd.DataFrame(sym_sell_records)
        per_symbol_df = pd.DataFrame(per_symbol_rows)

        buy_mean_bps = float(all_buy["saved_bps"].mean()) if not all_buy.empty else 0.0
        buy_median_bps = float(all_buy["saved_bps"].median()) if not all_buy.empty else 0.0
        buy_win_rate = float((all_buy["saved_bps"] > 0).mean()) if not all_buy.empty else 0.0
        vwap_trigger_rate = (
            float((all_buy["triggered_by"] == "vwap_pullback_stabilize").mean())
            if not all_buy.empty
            else 0.0
        )
        policy_sell_mean_bps = float(all_sell["saved_bps"].mean()) if not all_sell.empty else 0.0
        sym_sell_mean_bps = (
            float(all_sym_sell["saved_bps"].mean()) if not all_sym_sell.empty else 0.0
        )

        return {
            "n_symbols": len(data_by_symbol),
            "n_buy_orders": int(len(all_buy)),
            "n_sell_orders": int(len(all_sell)),
            "policy_buy_mean_saved_bps": buy_mean_bps,
            "policy_buy_median_saved_bps": buy_median_bps,
            "policy_buy_win_rate": buy_win_rate,
            "policy_buy_vwap_trigger_rate": vwap_trigger_rate,
            "policy_sell_mean_saved_bps": policy_sell_mean_bps,
            "symmetric_vwap_sell_mean_saved_bps": sym_sell_mean_bps,
            "policy_round_trip_saved_bps": buy_mean_bps + policy_sell_mean_bps,
            "symmetric_round_trip_saved_bps": buy_mean_bps + sym_sell_mean_bps,
            "asymmetric_vs_symmetric_gain_bps": policy_sell_mean_bps - sym_sell_mean_bps,
            "asymmetric_vs_naive_open_gain_bps": buy_mean_bps + policy_sell_mean_bps,
            "per_symbol": per_symbol_df,
        }


__all__ = [
    "AShareBuyExecutionPolicy",
    "T0BacktestSummary",
    "T0IntradayBacktester",
    "T0Trade",
]
