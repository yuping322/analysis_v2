from __future__ import annotations

import pandas as pd

from analysis_v2.backtesting.data_prep import align_data, prepare_close, prepare_factor_wide
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.types import SignalGenerator
from analysis_v2.core.types import BacktestResult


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
