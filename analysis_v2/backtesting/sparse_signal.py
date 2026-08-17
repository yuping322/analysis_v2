from __future__ import annotations

# deprecated: use BacktestRunner from runner.py for new backtest code
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.backtesting.data_prep import (
    align_data,
    prepare_close,
    prepare_factor_wide,
)
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.execution import (
    ExecutionConfig,
    check_volume_feasibility,
)
from analysis_v2.backtesting.market_impact import estimate_market_impact
from analysis_v2.backtesting.risk_benchmark import calculate_benchmark_comparison
from analysis_v2.backtesting.signal_loader import (
    SignalLoader,
    convert_stock_code,
)
from analysis_v2.core.types import BacktestResult
from analysis_v2.indicators.price_limit import (
    check_price_limit,
    identify_stock_type,
)

try:
    import vectorbt as vbt

    VECTORBT_AVAILABLE = True
except ImportError:
    VECTORBT_AVAILABLE = False


def read_strategy_csvs(
    csv_dir: str | Path,
    pattern: str = "strategy_A_smallcap5_*.csv",
    code_converter=convert_stock_code,
) -> tuple[dict, pd.DataFrame]:
    loader = SignalLoader(
        signal_dir=str(csv_dir),
        symbol_col="stock_id",
        date_format="%Y%m%d",
        file_pattern=pattern,
        code_converter=code_converter,
    )
    signals = loader.load()

    all_factors = []
    for f in sorted(Path(csv_dir).glob(pattern)):
        date_match = re.search(r"_(\d{8})\.csv$", f.name)
        if not date_match:
            continue
        date_label = date_match.group(1)
        df = pd.read_csv(f)
        if "prediction" in df.columns:
            preds = df[["stock_id", "prediction"]].copy()
            preds["stock_id"] = preds["stock_id"].apply(code_converter)
            preds["date"] = date_label
            all_factors.append(preds)

    if all_factors:
        factor_df = pd.concat(all_factors, ignore_index=True)
        factor_df["date"] = pd.to_datetime(factor_df["date"])
        factor_wide = factor_df.pivot(
            index="date", columns="stock_id", values="prediction"
        )
    else:
        factor_wide = pd.DataFrame()

    return signals, factor_wide


class DirectSignalGenerator:
    def __init__(self, entries: pd.DataFrame, exits: pd.DataFrame | None = None):
        self._entries = entries
        self._exits = exits

    def generate(
        self,
        factor_wide: pd.DataFrame,
        n_quantiles: int,
        direction: str,
    ) -> tuple[
        pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None
    ]:
        """按 `types.SignalGenerator` 协议返回 4 元组（本类只做多头）。

        2026-08-17：原先返回 2 元组。`engine.single_factor_backtest` 有
        `len(sig)==4 / ==2` 的兼容分支，所以运行时不炸，但 mypy 一直在报
        `Argument "signal_generator" ... incompatible type`——协议声明 4 元组、
        实现给 2 元组，等于这条协议没在约束任何东西。空头两位补 None。
        """
        ents = self._entries.reindex_like(factor_wide).fillna(False)
        if self._exits is not None:
            exts = self._exits.reindex_like(factor_wide).fillna(False)
        else:
            exts = None
        return ents, exts, None, None


class SparseSignalGenerator:  # implements SignalGenerator protocol
    def __init__(
        self,
        signal_mask: pd.DataFrame,
        holding_days: int = 5,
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
    ) -> tuple[
        pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None
    ]:
        """按 `types.SignalGenerator` 协议返回 4 元组（本类只做多头）。

        2026-08-17：原先返回 2 元组，与协议声明的 4 元组不符，mypy 一直在报
        `Argument "signal_generator" ... incompatible type`。运行时靠
        `engine.single_factor_backtest` 里 `len(sig)==4 / ==2` 的兼容分支撑着，
        等于这条协议没在约束任何东西。空头两位补 None——非多头方向本类直接
        返回全 False 的 entries（见下面 direction 分支）。
        """
        entries = pd.DataFrame(
            False, index=factor_wide.index, columns=factor_wide.columns
        )
        exits = pd.DataFrame(
            False, index=factor_wide.index, columns=factor_wide.columns
        )

        if direction != "long":
            return entries, None, None, None

        if self.signal_mask.shape[1] == 1:
            signal_series = self.signal_mask.iloc[:, 0]
            signal_dates = signal_series.index[signal_series].intersection(
                factor_wide.index
            )
        else:
            common_cols = self.signal_mask.columns.intersection(factor_wide.columns)
            if not len(common_cols):
                return entries, None, None, None
            signal_any = self.signal_mask[common_cols].any(axis=1)
            signal_dates = signal_any.index[signal_any].intersection(factor_wide.index)

        if not len(signal_dates):
            return entries, exits, None, None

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

            # Find next Friday from entry_date (calendar-aligned, not row count)
            friday_candidates = [d for d in date_index if d > entry_date and d.weekday() == 4]
            next_friday = friday_candidates[0] if friday_candidates else None

            if self.exit_on_new_signal:
                future_signals = signal_dates[signal_dates > entry_date]
                next_signal = future_signals[0] if len(future_signals) > 0 else None
                if next_signal is not None and next_friday is not None:
                    exit_date = min(next_signal, next_friday)
                elif next_signal is not None:
                    exit_date = next_signal
                elif next_friday is not None:
                    exit_date = next_friday
                else:
                    exit_date = timed_exit_date
            else:
                exit_date = next_friday if next_friday is not None else timed_exit_date

            exits.loc[exit_date, selected_stocks] = True

        return entries, exits, None, None


def run_sparse_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    factor_name: str = "sparse_factor",
    signal_mask: pd.DataFrame | None = None,
    holding_days: int = 5,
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
        return BacktestResult(
            total_return=0.0,
            annual_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            equity_curve=[],
        )

    close, factor_wide = align_data(close, factor_wide)

    if signal_mask is None:
        signal_dates = factor_wide.index[::holding_days]
        signal_mask = pd.DataFrame(False, index=factor_wide.index, columns=["signal"])
        signal_mask.loc[signal_dates] = True

    signal_any = (
        signal_mask.any(axis=None)
        if isinstance(signal_mask, pd.DataFrame)
        else signal_mask.any()
    )
    if not signal_any:
        return BacktestResult(
            total_return=0.0,
            annual_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            equity_curve=[],
        )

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
        return BacktestResult(
            total_return=0.0,
            annual_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            equity_curve=[],
        )

    total_return = (weekly_equity[-1] / initial_capital) - 1 if weekly_equity else 0.0
    n_weeks = len(weekly_returns)
    annual_return = (
        (1 + total_return) ** (52 / n_weeks) - 1 if total_return > -1 else -1.0
    )

    ret_series = pd.Series(weekly_returns)
    sharpe = (
        float(np.sqrt(52) * ret_series.mean() / ret_series.std())
        if ret_series.std() > 0
        else 0.0
    )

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


# ======================================================================
# Daily holding-period backtest (vectorbt‑free simple engine)
# ======================================================================


@dataclass
class HoldingRecord:
    """A single stock holding within a daily backtest."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    stock: str
    shares: float
    entry_price: float


@dataclass
class PortfolioState:
    """Portfolio state within a daily backtest."""

    cash: float
    holdings: list[HoldingRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)


class EqualWeightAllocator:
    """Equal-weight cash allocation with transaction cost support.

    Parameters
    ----------
    initial_capital : float
        Starting cash.
    commission_rate : float
        Buy-side commission rate (e.g. 0.0003).
    stamp_tax_rate : float
        Sell-side stamp duty (e.g. 0.001).
    slippage_rate : float
        Per-side slippage (e.g. 0.0005). 2026-08-17 新增：这条路以前完全不算
        滑点，而 `DEFAULT_COSTS.slippage` 是 5bp 且分档/稀疏两条路都在算——
        同一个 `BacktestConfig` 走 daily-hold 就少一层成本，收益被系统性高估。
    min_cash_per_trade : float
        Minimum cash required to participate in a trade.
    """

    def __init__(
        self,
        initial_capital: float = 1_000_000,
        commission_rate: float = 0.0003,
        stamp_tax_rate: float = 0.0005,
        min_cash_per_trade: float = 1000,
        slippage_rate: float = 0.0,
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.stamp_tax_rate = stamp_tax_rate
        self.slippage_rate = slippage_rate
        self.min_cash_per_trade = min_cash_per_trade

    def calculate_shares(self, cash_per_stock: float, price: float) -> float:
        effective_cash = cash_per_stock / (
            1 + self.commission_rate + self.slippage_rate
        )
        return effective_cash / price

    def calculate_sell_proceeds(
        self, shares: float, price: float, market_impact_rate: float = 0.0
    ) -> float:
        gross = shares * price
        return gross * (
            1
            - self.commission_rate
            - self.stamp_tax_rate
            - self.slippage_rate
            - market_impact_rate
        )

    def allocate(
        self,
        portfolio: PortfolioState,
        stocks: list[str],
        prices: pd.Series,
        entry_date: pd.Timestamp,
        exit_date: pd.Timestamp,
        market_impact_vol: pd.Series | None = None,
        adv: pd.Series | None = None,
    ) -> list[HoldingRecord]:
        with portfolio._lock:
            if not stocks or portfolio.cash < self.min_cash_per_trade:
                return []

            valid_stocks = []
            valid_prices = {}
            for s in stocks:
                if s in prices.index:
                    p = prices[s]
                    if pd.notna(p) and p > 0:
                        valid_stocks.append(s)
                        valid_prices[s] = float(p)

            if not valid_stocks:
                return []

            n = len(valid_stocks)
            cash_per_stock = portfolio.cash / n

            new_holdings = []
            for s in valid_stocks:
                price = valid_prices[s]
                shares = self.calculate_shares(cash_per_stock, price)
                if market_impact_vol is not None and adv is not None:
                    if s in market_impact_vol.index and s in adv.index:
                        vol = market_impact_vol[s]
                        adv_val = adv[s]
                        if (
                            pd.notna(vol)
                            and pd.notna(adv_val)
                            and adv_val > 0
                            and vol > 0
                        ):
                            impact = estimate_market_impact(
                                cash_per_stock, float(adv_val), float(vol)
                            )
                            shares *= 1 - impact
                h = HoldingRecord(
                    entry_date=entry_date,
                    exit_date=exit_date,
                    stock=s,
                    shares=shares,
                    entry_price=price,
                )
                new_holdings.append(h)
                portfolio.cash -= cash_per_stock

            return new_holdings


def daily_hold_backtest(
    close: pd.DataFrame,
    signals: dict[str, list[str]],
    holding_days: int = 5,
    entry_offset: int = 0,
    initial_capital: float = 1_000_000,
    commission_rate: float = 0.0003,
    stamp_tax_rate: float = 0.0005,
    slippage: float = 0.0,
    min_cash_per_trade: float = 1000,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.03,
    enforce_t_plus_1: bool = True,
    execution_config: ExecutionConfig | None = None,
    adv_data: pd.DataFrame | None = None,
    market_impact_vol: pd.Series | None = None,
) -> BacktestResult:
    """Daily holding-period backtest with equal-weight allocation.

    This is a pure-Python daily loop that does **not** require vectorbt.
    It tracks the portfolio day-by-day, sells matured holdings, and buys
    new signals with equal-weight allocation.

    Parameters
    ----------
    close : pd.DataFrame
        Close-price matrix. ``index=dates``, ``columns=stock_codes``.
    signals : Dict[str, List[str]]
        ``{date_str: [stock_code, ...]}``.  The backtest will attempt to
        enter on the signal date (or after ``entry_offset`` days).
    holding_days : int
        Number of trading days to hold each position.
    entry_offset : int
        Shift the entry date by this many days after the signal date.
    initial_capital : float
        Starting cash.
    commission_rate : float
        Buy commission rate.
    stamp_tax_rate : float
        Sell stamp duty rate.
    min_cash_per_trade : float
        Minimum cash required to participate.
    benchmark : pd.Series, optional
        Benchmark return series (same index as ``close``).
    risk_free_rate : float
        Annualised risk-free rate.

    Returns
    -------
    BacktestResult
    """
    dates = close.index
    stocks_set = close.columns
    allocator = EqualWeightAllocator(
        initial_capital=initial_capital,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        min_cash_per_trade=min_cash_per_trade,
        slippage_rate=slippage,
    )
    portfolio = PortfolioState(cash=initial_capital)
    signal_items = sorted(signals.items())

    equity: list[float] = []
    daily_holdings: list[int] = []
    all_batch_returns: list[float] = []

    for dt in dates:
        # --- sell matured holdings ---
        matured = [
            h for h in portfolio.holdings if h.exit_date <= dt and h.entry_date < dt
        ]

        # Price limit check: skip selling limit-down stocks
        limit_down_matured = []
        if execution_config and execution_config.price_limit_check:
            prev_close_shifted = close.shift(1)
            if dt in prev_close_shifted.index:
                prev_close_today = prev_close_shifted.loc[dt]
                limit_pcts = identify_stock_type(list(close.columns))
                _, limit_down_today = check_price_limit(
                    close.loc[dt], prev_close_today, limit_pcts
                )
                limit_down_stocks = set(limit_down_today[limit_down_today].index)
                limit_down_matured = [
                    h for h in matured if h.stock in limit_down_stocks
                ]
                matured = [h for h in matured if h.stock not in limit_down_stocks]

        for h in matured:
            try:
                exit_price = close.loc[dt, h.stock]
                if isinstance(exit_price, pd.Series):
                    exit_price = float(exit_price.iloc[0])
                if pd.notna(exit_price) and exit_price > 0:
                    impact_rate = 0.0
                    if (
                        execution_config
                        and execution_config.volume_check
                        and adv_data is not None
                        and market_impact_vol is not None
                    ):
                        if (
                            dt in adv_data.index
                            and h.stock in adv_data.columns
                            and h.stock in market_impact_vol.index
                        ):
                            trade_val = h.shares * float(exit_price)
                            adv_val = adv_data.loc[dt, h.stock]
                            if pd.notna(adv_val) and adv_val > 0:
                                vol = float(market_impact_vol[h.stock])
                                if pd.notna(vol) and vol > 0:
                                    impact_rate = estimate_market_impact(
                                        trade_val, float(adv_val), vol
                                    )
                    portfolio.cash += allocator.calculate_sell_proceeds(
                        h.shares, float(exit_price), market_impact_rate=impact_rate
                    )
            except (KeyError, IndexError):
                pass
        portfolio.holdings = [
            h for h in portfolio.holdings if h.exit_date > dt
        ] + limit_down_matured

        # --- check for new entries ---
        entries_today: list[list[str]] = []
        for date_str, stock_codes in signal_items:
            entry_dt = pd.Timestamp(date_str)
            if entry_dt not in dates:
                future = dates[dates >= entry_dt]
                if len(future) == 0:
                    continue
                entry_dt = future[0]
            if entry_offset > 0:
                entry_idx = dates.get_loc(entry_dt) + entry_offset
                entry_idx = min(entry_idx, len(dates) - 1)
                entry_dt = dates[entry_idx]
            if entry_dt == dt:
                avail = [s for s in stock_codes if s in stocks_set]
                if avail:
                    entries_today.append(avail)

        if entries_today:
            all_avail: list[str] = []
            for avail in entries_today:
                all_avail.extend(avail)
            all_avail = list(dict.fromkeys(all_avail))

            try:
                prices = close.loc[dt, all_avail]
            except KeyError:
                prices = pd.Series(dtype=float)

            valid = prices.notna() & (prices > 0)
            valid_stocks = [s for s, v in zip(all_avail, valid) if v]

            # Price limit check: filter out limit-up stocks from entries
            if execution_config and execution_config.price_limit_check and valid_stocks:
                prev_close_shifted = close.shift(1)
                if dt in prev_close_shifted.index:
                    prev_close_today = prev_close_shifted.loc[dt]
                    limit_pcts = identify_stock_type(valid_stocks)
                    limit_up_today, _ = check_price_limit(
                        close.loc[dt], prev_close_today, limit_pcts
                    )
                    limit_up_stocks = set(limit_up_today[limit_up_today].index)
                    valid_stocks = [s for s in valid_stocks if s not in limit_up_stocks]

            # Volume check for entries
            if (
                execution_config
                and execution_config.volume_check
                and adv_data is not None
                and valid_stocks
            ):
                n = len(valid_stocks)
                if portfolio.cash >= allocator.min_cash_per_trade:
                    cash_per_stock = portfolio.cash / n
                    trade_values = pd.Series(cash_per_stock, index=valid_stocks)
                    adv_vals = (
                        adv_data.loc[dt, valid_stocks]
                        if dt in adv_data.index
                        and all(s in adv_data.columns for s in valid_stocks)
                        else pd.Series(dtype=float)
                    )
                    if not adv_vals.empty:
                        feasible = check_volume_feasibility(
                            trade_values,
                            adv_vals,
                            execution_config.max_adv_participation,
                        )
                        valid_stocks = [
                            s
                            for s in valid_stocks
                            if s in feasible.index and feasible[s]
                        ]

            if valid_stocks and portfolio.cash >= allocator.min_cash_per_trade:
                idx = dates.get_loc(dt)
                exit_idx = min(max(idx + 1, idx + holding_days), len(dates) - 1)
                exit_dt = dates[exit_idx]

                adv_today = (
                    adv_data.loc[dt]
                    if adv_data is not None and dt in adv_data.index
                    else None
                )

                new_positions = allocator.allocate(
                    portfolio=portfolio,
                    stocks=valid_stocks,
                    prices=prices,
                    entry_date=dt,
                    exit_date=exit_dt,
                    market_impact_vol=market_impact_vol,
                    adv=adv_today,
                )
                portfolio.holdings.extend(new_positions)

                if valid_stocks:
                    entry_prices = prices[valid_stocks]
                    exit_prices = close.loc[exit_dt, valid_stocks]
                    rets = (exit_prices / entry_prices - 1).dropna()
                    if len(rets) > 0:
                        all_batch_returns.append(float(rets.mean()))

        # --- compute daily portfolio value ---
        position_val = 0.0
        for h in portfolio.holdings:
            try:
                price = close.loc[dt, h.stock]
                if isinstance(price, pd.Series):
                    price = float(price.iloc[0]) if len(price) > 0 else np.nan
                if pd.notna(price) and price > 0:
                    position_val += float(h.shares * price)
            except (KeyError, IndexError):
                pass

        total_value = portfolio.cash + position_val
        equity.append(total_value)
        daily_holdings.append(len(portfolio.holdings))

    # --- build result ---
    equity_arr = np.array(equity, dtype=float)
    equity_arr = np.maximum(equity_arr, 1e-6)

    daily_rets = pd.Series(
        np.diff(equity_arr) / equity_arr[:-1],
        index=dates[1:],
    )

    n_days = max(len(daily_rets), 1)
    total_return = float((equity_arr[-1] / equity_arr[0]) - 1)
    annual_return = (
        (1 + total_return) ** (252 / n_days) - 1 if total_return > -1 else -1.0
    )
    sharpe = (
        float(np.sqrt(252) * daily_rets.mean() / daily_rets.std())
        if daily_rets.std() > 0
        else 0.0
    )

    cummax = np.maximum.accumulate(equity_arr)
    dd = equity_arr / cummax - 1
    max_dd = float(dd.min())
    calmar = (
        annual_return / abs(max_dd)
        if abs(max_dd) > 1e-10
        else (1000.0 if annual_return > 0 else 0.0)
    )
    volatility = float(daily_rets.std() * np.sqrt(252))

    batch_arr = np.array(all_batch_returns) if all_batch_returns else np.zeros(1)
    win_rate = float((batch_arr > 0).mean()) if len(batch_arr) > 0 else 0.0

    result = BacktestResult(
        total_return=total_return,
        annual_return=float(annual_return),
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        equity_curve=list(equity_arr),
        trades=len(all_batch_returns),
        calmar_ratio=calmar,
        volatility=volatility,
        equity_dates=[str(d.date()) for d in dates],
    )

    if benchmark is not None:
        common = daily_rets.index.intersection(benchmark.index)
        bm = calculate_benchmark_comparison(
            daily_rets[common],
            benchmark[common],
            risk_free_rate=risk_free_rate,
        )
        result.alpha = bm.alpha
        result.beta = bm.beta
        result.information_ratio = bm.information_ratio
        result.tracking_error = bm.tracking_error
        result.up_capture = bm.up_capture
        result.down_capture = bm.down_capture
        result.treynor_ratio = bm.treynor_ratio

    return result
