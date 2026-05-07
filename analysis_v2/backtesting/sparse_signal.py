from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.backtesting.data_prep import align_data, prepare_close, prepare_factor_wide
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.types import SignalGenerator
from analysis_v2.core.types import BacktestResult

try:
    import vectorbt as vbt
    VECTORBT_AVAILABLE = True
except ImportError:
    VECTORBT_AVAILABLE = False


def convert_stock_code(code: str) -> str:
    if code.endswith(".XSHE"):
        return code.replace(".XSHE", ".SZ")
    if code.endswith(".XSHG"):
        return code.replace(".XSHG", ".SH")
    return code


def read_strategy_csvs(
    csv_dir: str | Path,
    pattern: str = "strategy_A_smallcap5_*.csv",
    code_converter=convert_stock_code,
) -> tuple[dict, pd.DataFrame]:
    csv_dir = Path(csv_dir)
    files = sorted(csv_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files matching '{pattern}' in {csv_dir}")

    signals = {}
    all_factors = []
    for f in files:
        date_str = re.search(r"_(\d{8})\.csv$", f.name)
        if not date_str:
            continue
        date_label = date_str.group(1)
        df = pd.read_csv(f)
        stocks = [code_converter(s) for s in df["stock_id"].tolist()]
        signals[date_label] = stocks
        if "prediction" in df.columns:
            preds = df[["stock_id", "prediction"]].copy()
            preds["stock_id"] = preds["stock_id"].apply(code_converter)
            preds["date"] = date_label
            all_factors.append(preds)

    if all_factors:
        factor_df = pd.concat(all_factors, ignore_index=True)
        factor_df["date"] = pd.to_datetime(factor_df["date"])
        factor_wide = factor_df.pivot(index="date", columns="stock_id", values="prediction")
    else:
        factor_wide = pd.DataFrame()

    return signals, factor_wide


class DirectSignalGenerator:
    def __init__(self, entries: pd.DataFrame, exits: pd.DataFrame | None = None):
        self._entries = entries
        self._exits = exits

    def generate(
        self, factor_wide: pd.DataFrame, n_quantiles: int, direction: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        ents = self._entries.reindex_like(factor_wide).fillna(False)
        if self._exits is not None:
            exts = self._exits.reindex_like(factor_wide).fillna(False)
        else:
            exts = None
        return ents, exts


class SparseSignalGenerator:  # implements SignalGenerator protocol
    def __init__(
        self,
        signal_mask: pd.DataFrame,
        holding_days: int = 10,
        exit_on_new_signal: bool = True,
    ):
        self.signal_mask = signal_mask
        self.holding_days = holding_days
        self.exit_on_new_signal = exit_on_new_signal

    def generate(
        self,
        factor_wide: pd.DataFrame,
        n_quantiles: int,
        direction: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        entries = pd.DataFrame(False, index=factor_wide.index, columns=factor_wide.columns)
        exits = pd.DataFrame(False, index=factor_wide.index, columns=factor_wide.columns)

        if direction != "long":
            return entries, None

        if self.signal_mask.shape[1] == 1:
            signal_series = self.signal_mask.iloc[:, 0]
            signal_dates = signal_series.index[signal_series].intersection(factor_wide.index)
        else:
            common_cols = self.signal_mask.columns.intersection(factor_wide.columns)
            if not len(common_cols):
                return entries, None
            signal_any = self.signal_mask[common_cols].any(axis=1)
            signal_dates = signal_any.index[signal_any].intersection(factor_wide.index)

        if not len(signal_dates):
            return entries, exits

        date_index = factor_wide.index
        idx_map = {d: i for i, d in enumerate(date_index)}

        for entry_date in signal_dates:
            row = factor_wide.loc[entry_date]
            valid = row.notna()
            if not valid.any():
                continue

            ranks = row.rank(pct=True)

            if direction == "long":
                selected = ranks >= (n_quantiles - 1) / n_quantiles
            else:
                selected = ranks <= 1.0 / n_quantiles

            selected = selected.fillna(False)
            selected_stocks = selected.index[selected].tolist()

            if not selected_stocks:
                continue

            entries.loc[entry_date, selected_stocks] = True

            entry_idx = idx_map[entry_date]
            timed_exit_idx = min(entry_idx + self.holding_days, len(date_index) - 1)
            timed_exit_date = date_index[timed_exit_idx]

            if self.exit_on_new_signal:
                future_signals = signal_dates[signal_dates > entry_date]
                next_signal = future_signals[0] if len(future_signals) > 0 else None
                if next_signal is not None and next_signal < timed_exit_date:
                    exit_date = next_signal
                else:
                    exit_date = timed_exit_date
            else:
                exit_date = timed_exit_date

            exits.loc[exit_date, selected_stocks] = True

        return entries, exits


def run_sparse_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    factor_name: str = "sparse_factor",
    signal_mask: pd.DataFrame | None = None,
    holding_days: int = 10,
    exit_on_new_signal: bool = True,
    n_quantiles: int = 5,
    direction: str = "long",
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    size: float = 0.1,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.03,
    **kwargs,
) -> BacktestResult:
    close = prepare_close(ohlcv)
    factor_wide = prepare_factor_wide(factor)

    if close.empty or factor_wide.empty:
        return BacktestResult(total_return=0.0, annual_return=0.0, sharpe_ratio=0.0, max_drawdown=0.0, win_rate=0.0, equity_curve=[])

    close, factor_wide = align_data(close, factor_wide)

    if signal_mask is None:
        signal_dates = factor_wide.index[::holding_days]
        signal_mask = pd.DataFrame(False, index=factor_wide.index, columns=["signal"])
        signal_mask.loc[signal_dates] = True

    signal_any = signal_mask.any(axis=None) if isinstance(signal_mask, pd.DataFrame) else signal_mask.any()
    if not signal_any:
        return BacktestResult(total_return=0.0, annual_return=0.0, sharpe_ratio=0.0, max_drawdown=0.0, win_rate=0.0, equity_curve=[])

    signal_generator = SparseSignalGenerator(
        signal_mask=signal_mask,
        holding_days=holding_days,
        exit_on_new_signal=exit_on_new_signal,
    )

    result = single_factor_backtest(
        ohlcv=ohlcv,
        factor=factor,
        factor_name=factor_name,
        initial_capital=initial_capital,
        commission=commission,
        slippage=slippage,
        n_quantiles=n_quantiles,
        direction=direction,
        size=size,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate,
        signal_generator=signal_generator,
        **kwargs,
    )

    return result


def csv_signal_backtest(
    ohlcv: pd.DataFrame,
    csv_dir: str | Path,
    pattern: str = "strategy_A_smallcap5_*.csv",
    code_converter=convert_stock_code,
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.001,
    **kwargs,
) -> BacktestResult:
    if not VECTORBT_AVAILABLE:
        raise ImportError("vectorbt not installed")

    signals, _ = read_strategy_csvs(csv_dir, pattern, code_converter)
    if not signals:
        raise ValueError("No signal CSV files found")

    close = ohlcv["close"].unstack()
    dates = close.index
    all_stocks = close.columns

    items = sorted(signals.items())
    actual_counts = [len(s) for _, s in items if s]
    n_per_signal = max(actual_counts) if actual_counts else 1

    # --- New logic: Friday-to-Friday holding period (matches Research) ---
    # For each signal date (Monday), find this week's Friday and next week's Friday,
    # then calculate mean return of selected stocks between those two Fridays.

    def _find_friday(close_idx, anchor: pd.Timestamp) -> pd.Timestamp | None:
        """Find this week's Friday (last trading day) from close.index"""
        for d in close_idx:
            if d >= anchor and d.weekday() >= 4:  # Thu/Fri
                return d
        return None

    weekly_returns = []
    weekly_equity = [initial_capital]
    weekly_dates = []
    total_trades = 0

    for i, (date_str, stocks) in enumerate(items):
        signal_dt = pd.Timestamp(date_str)

        # Find this week's Friday
        this_friday = _find_friday(dates, signal_dt)
        if this_friday is None:
            continue

        # Find next week's Friday
        if i + 1 < len(items):
            next_signal = pd.Timestamp(items[i + 1][0])
            next_friday = _find_friday(dates, next_signal)
        else:
            # For last week, find the next Friday from this one
            next_friday = _find_friday(dates, this_friday + pd.Timedelta(days=3))

        if next_friday is None or next_friday <= this_friday:
            continue

        # Get valid stocks
        avail_stocks = [s for s in stocks if s in close.columns]

        # Check they have price data on both Fridays
        valid_returns = []
        trade_count_this_week = 0
        for s in avail_stocks:
            p_this = close.loc[this_friday, s] if this_friday in close.index else None
            p_next = close.loc[next_friday, s] if next_friday in close.index else None
            if p_this is not None and p_next is not None and p_this > 0 and p_next > 0:
                valid_returns.append((p_next / p_this) - 1)
                trade_count_this_week += 1

        if not valid_returns:
            weekly_returns.append(0.0)
            weekly_equity.append(weekly_equity[-1])
            weekly_dates.append(str(this_friday.date()))
            continue

        # Equal-weight mean return
        gross_ret = sum(valid_returns) / len(valid_returns)

        # Transaction cost: sell old + buy new at each rebalance
        cost_rate = commission + slippage  # cost per side
        if i == 0:
            # First week: only buy
            turnover = 1.0
        else:
            # Each week: sell old portfolio + buy new portfolio
            turnover = 2.0
        cost = turnover * cost_rate

        net_ret = gross_ret - cost
        weekly_returns.append(net_ret)
        weekly_equity.append(weekly_equity[-1] * (1 + net_ret))
        weekly_dates.append(str(this_friday.date()))
        total_trades += trade_count_this_week

    weekly_returns = weekly_returns[1:]  # Remove first empty week
    weekly_equity = weekly_equity[1:]
    weekly_dates = weekly_dates[1:]

    if not weekly_returns:
        return BacktestResult(total_return=0.0, annual_return=0.0, sharpe_ratio=0.0, max_drawdown=0.0, win_rate=0.0, equity_curve=[])

    total_return = (weekly_equity[-1] / initial_capital) - 1 if weekly_equity else 0.0
    n_weeks = len(weekly_returns)
    annual_return = (1 + total_return) ** (52 / n_weeks) - 1 if total_return > -1 else -1.0

    ret_series = pd.Series(weekly_returns)
    sharpe = float(np.sqrt(52) * ret_series.mean() / ret_series.std()) if ret_series.std() > 0 else 0.0

    eq_series = pd.Series(weekly_equity)
    dd = eq_series / eq_series.cummax() - 1
    max_dd = float(dd.min())

    return BacktestResult(
        total_return=float(total_return),
        annual_return=float(annual_return),
        sharpe_ratio=float(sharpe),
        max_drawdown=float(max_dd),
        win_rate=0.0,
        equity_curve=list(eq_series),
        trades=total_trades,
        equity_dates=weekly_dates,
    )
