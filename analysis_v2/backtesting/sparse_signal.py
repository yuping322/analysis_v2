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

    entries = pd.DataFrame(False, index=dates, columns=all_stocks)
    exits = pd.DataFrame(False, index=dates, columns=all_stocks)

    all_dates = sorted(entries.index)
    items = sorted(signals.items())
    for i, (date_str, stocks) in enumerate(items):
        dt = pd.Timestamp(date_str)
        if dt not in entries.index:
            next_dates = [d for d in all_dates if d >= dt]
            if not next_dates:
                continue
            dt = next_dates[0]
        avail = [s for s in stocks if s in entries.columns]
        if not avail:
            continue
        entries.loc[dt, avail] = True
        if i > 0:
            prev_items = items[i - 1][1]
            prev_avail = [s for s in prev_items if s in exits.columns]
            if prev_avail:
                exits.loc[dt, prev_avail] = True

    if not entries.values.any():
        return BacktestResult(total_return=0.0, annual_return=0.0, sharpe_ratio=0.0, max_drawdown=0.0, win_rate=0.0, equity_curve=[])

    actual_counts = [len(s) for _, s in items if s]
    n_per_signal = max(actual_counts) if actual_counts else 1

    all_stocks_set = set(all_stocks)
    if items:
        last_codes = items[-1][1]
        last_avail = [s for s in last_codes if s in all_stocks_set]
        if last_avail:
            exits.loc[dates[-1], last_avail] = True

    # Build holdings directly from signals using items list
    # This avoids the issue with signal dates not in close.index
    holdings = pd.DataFrame(np.nan, index=dates, columns=all_stocks)
    signal_dates_in_index = []
    for i, (date_str, stocks) in enumerate(items):
        dt = pd.Timestamp(date_str)
        if dt not in holdings.index:
            continue
        # Clear previous week's holdings first
        if i > 0:
            prev_stocks = items[i - 1][1]
            for s in prev_stocks:
                if s in holdings.columns:
                    holdings.loc[dt, s] = np.nan
        # Set current week's holdings
        for s in stocks:
            if s in holdings.columns:
                holdings.loc[dt, s] = 1.0 / n_per_signal
        signal_dates_in_index.append((i, dt, stocks))

    holdings = holdings.ffill().fillna(0)

    # Calculate daily returns for each stock
    stock_rets = close.pct_change().fillna(0)

    # Portfolio daily return = sum(weight_i * ret_i)
    port_rets = (holdings.shift(1).fillna(0) * stock_rets).sum(axis=1)

    # Apply transaction costs on rebalance days (days where holdings change)
    holdings_change = holdings.diff().abs().sum(axis=1)
    rebalance_days = holdings_change > 0
    # Cost = commission * turnover + slippage * turnover
    # Turnover = sum of absolute weight changes
    turnover = holdings_change[rebalance_days]
    costs = turnover * (commission + slippage)
    port_rets.loc[costs.index] -= costs

    # Calculate equity curve
    equity = initial_capital * (1 + port_rets).cumprod()

    total_return = (equity.iloc[-1] / equity.iloc[0]) - 1 if len(equity) > 1 else 0.0
    n_days = max(len(port_rets), 1)
    annual_return = (1 + total_return) ** (252 / n_days) - 1 if total_return > -1 else -1.0
    sharpe = float(np.sqrt(252) * port_rets.mean() / port_rets.std()) if port_rets.std() > 0 else 0.0

    dd = equity / equity.cummax() - 1
    max_dd = float(dd.min())

    # Count trades: each entry-exit pair is one trade
    trades_count = int(entries.values.sum())

    return BacktestResult(
        total_return=float(total_return),
        annual_return=float(annual_return),
        sharpe_ratio=float(sharpe),
        max_drawdown=float(max_dd),
        win_rate=0.0,
        equity_curve=list(equity),
        trades=trades_count,
        equity_dates=[str(d.date()) for d in equity.index],
    )
