from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def analyze_signal_frequency(
    signal_mask: pd.DataFrame,
) -> dict:
    has_signal = signal_mask.any(axis=1)
    total_days = len(has_signal)
    total_signals = int(has_signal.sum())

    if total_days == 0:
        return {
            "total_signals": 0,
            "signal_days_ratio": 0.0,
            "avg_gap_days": 0.0,
            "std_gap_days": 0.0,
            "signals_per_year": 0.0,
            "signals_per_month": pd.Series(dtype=float),
            "gap_distribution": [],
            "monthly_counts": {},
            "yearly_counts": {},
        }

    signal_days_ratio = total_signals / total_days

    signal_dates = has_signal[has_signal].index
    if len(signal_dates) >= 2:
        date_diffs = pd.Series(signal_dates).diff().dt.days.dropna().tolist()
        gaps = date_diffs
        avg_gap_days = float(np.mean(gaps)) if gaps else 0.0
        std_gap_days = float(np.std(gaps, ddof=1)) if gaps else 0.0
    else:
        gaps = []
        avg_gap_days = 0.0
        std_gap_days = 0.0

    if len(signal_dates) >= 2:
        years_span = (signal_dates[-1] - signal_dates[0]).days / 365.25
    else:
        years_span = 1.0
    signals_per_year = total_signals / max(years_span, 1e-10)

    if isinstance(has_signal.index, pd.DatetimeIndex) and not has_signal.empty:
        signals_per_month = has_signal.resample("ME").sum()
        signals_per_year_series = has_signal.resample("YE").sum()
    else:
        signals_per_month = pd.Series(dtype=float)
        signals_per_year_series = pd.Series(dtype=float)

    monthly_counts = (
        {str(k): int(v) for k, v in signals_per_month.items()}
        if not signals_per_month.empty
        else {}
    )

    yearly_counts = (
        {str(k): int(v) for k, v in signals_per_year_series.items()}
        if not signals_per_year_series.empty
        else {}
    )

    return {
        "total_signals": total_signals,
        "signal_days_ratio": signal_days_ratio,
        "avg_gap_days": avg_gap_days,
        "std_gap_days": std_gap_days,
        "signals_per_year": signals_per_year,
        "signals_per_month": signals_per_month,
        "gap_distribution": gaps,
        "monthly_counts": monthly_counts,
        "yearly_counts": yearly_counts,
    }


def compare_signal_days_ic(
    signal_mask: pd.DataFrame,
    factor_wide: pd.DataFrame,
    forward_returns: pd.DataFrame,
) -> dict:
    common_idx = signal_mask.index.intersection(factor_wide.index).intersection(
        forward_returns.index
    )
    cols = factor_wide.columns.intersection(forward_returns.columns)

    fw = factor_wide.loc[common_idx, cols]
    fr = forward_returns.loc[common_idx, cols]

    if signal_mask.shape[1] == 1:
        sig_col = signal_mask.columns[0]
        sig_bool = signal_mask.loc[common_idx, sig_col]
        sm = pd.DataFrame(dict.fromkeys(cols, sig_bool), index=common_idx)
    else:
        common_cols = signal_mask.columns.intersection(cols)
        sm = signal_mask.loc[common_idx, common_cols]

    ic_signal = []
    ic_non_signal = []

    for dt in common_idx:
        f = fw.loc[dt]
        r = fr.loc[dt]
        s = sm.loc[dt]

        valid = f.notna() & r.notna()
        f_v = f[valid]
        r_v = r[valid]
        s_v = s[valid]

        sig_mask = s_v.values.astype(bool)
        if sig_mask.sum() >= 3:
            rho = stats.spearmanr(f_v.values[sig_mask], r_v.values[sig_mask])[0]
            if not np.isnan(rho):
                ic_signal.append((dt, rho))

        non_sig_mask = ~sig_mask
        if non_sig_mask.sum() >= 3:
            rho = stats.spearmanr(f_v.values[non_sig_mask], r_v.values[non_sig_mask])[0]
            if not np.isnan(rho):
                ic_non_signal.append((dt, rho))

    ic_on_signal_days = pd.Series(dict(ic_signal), dtype=float)
    ic_on_non_signal_days = pd.Series(dict(ic_non_signal), dtype=float)

    if ic_on_signal_days.empty or ic_on_non_signal_days.empty:
        return {
            "ic_on_signal_days": ic_on_signal_days,
            "ic_on_non_signal_days": ic_on_non_signal_days,
            "ic_mean_signal": 0.0,
            "ic_mean_non_signal": 0.0,
            "ic_std_signal": 0.0,
            "ic_std_non_signal": 0.0,
            "ic_ir_signal": 0.0,
            "ic_ir_non_signal": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
        }

    ic_mean_signal = float(ic_on_signal_days.mean())
    ic_mean_non_signal = float(ic_on_non_signal_days.mean())
    ic_std_signal = float(ic_on_signal_days.std(ddof=1))
    ic_std_non_signal = float(ic_on_non_signal_days.std(ddof=1))
    ic_ir_signal = ic_mean_signal / ic_std_signal if ic_std_signal > 0 else 0.0
    ic_ir_non_signal = (
        ic_mean_non_signal / ic_std_non_signal if ic_std_non_signal > 0 else 0.0
    )

    t_stat, p_value = stats.ttest_ind(
        ic_on_signal_days.dropna().values,
        ic_on_non_signal_days.dropna().values,
        equal_var=False,
    )

    return {
        "ic_on_signal_days": ic_on_signal_days,
        "ic_on_non_signal_days": ic_on_non_signal_days,
        "ic_mean_signal": ic_mean_signal,
        "ic_mean_non_signal": ic_mean_non_signal,
        "ic_std_signal": ic_std_signal,
        "ic_std_non_signal": ic_std_non_signal,
        "ic_ir_signal": ic_ir_signal,
        "ic_ir_non_signal": ic_ir_non_signal,
        "t_stat": float(t_stat),
        "p_value": float(p_value),
    }


def decompose_signal_timing(
    signal_mask: pd.DataFrame,
    market_returns: pd.Series,
    strategy_returns: pd.Series,
) -> dict:
    signal_active = signal_mask.any(axis=1)

    common_idx = signal_active.index.intersection(market_returns.index).intersection(
        strategy_returns.index
    )
    signal_active = signal_active[common_idx]
    mr = market_returns[common_idx]
    sr = strategy_returns[common_idx]

    mr_signal = mr[signal_active]
    mr_non_signal = mr[~signal_active]

    market_return_in_signal = (
        float(mr_signal.mean()) * 252 if len(mr_signal) > 0 else 0.0
    )
    market_return_in_non_signal = (
        float(mr_non_signal.mean()) * 252 if len(mr_non_signal) > 0 else 0.0
    )

    strategy_return = float(sr.mean()) * 252
    market_return = float(mr.mean()) * 252

    passive_daily = signal_active.astype(float) * mr.values
    passive_return = float(passive_daily.mean()) * 252

    timing_return = passive_return - market_return
    selection_return = strategy_return - passive_return
    total_excess_return = strategy_return - market_return

    timing_ratio = (
        timing_return / total_excess_return if abs(total_excess_return) > 1e-10 else 0.0
    )

    return {
        "timing_return": timing_return,
        "selection_return": selection_return,
        "total_excess_return": total_excess_return,
        "market_return_in_signal_periods": market_return_in_signal,
        "market_return_in_non_signal_periods": market_return_in_non_signal,
        "strategy_return": strategy_return,
        "timing_ratio": timing_ratio,
    }


@dataclass
class SparseBacktestAnalysis:
    frequency: dict
    ic_analysis: dict | None
    timing_decomposition: dict | None


def analyze_sparse_backtest(
    signal_mask: pd.DataFrame,
    factor_wide: pd.DataFrame | None,
    factor: pd.Series | pd.DataFrame | None,
    forward_returns: pd.DataFrame | None,
    market_returns: pd.Series | None,
    strategy_returns: pd.Series | None,
) -> SparseBacktestAnalysis:
    frequency = analyze_signal_frequency(signal_mask)

    ic_analysis = None
    if factor_wide is not None and forward_returns is not None:
        ic_analysis = compare_signal_days_ic(signal_mask, factor_wide, forward_returns)
    elif factor is not None and forward_returns is not None:
        fw = _to_wide(factor)
        ic_analysis = compare_signal_days_ic(signal_mask, fw, forward_returns)

    timing_decomposition = None
    if market_returns is not None and strategy_returns is not None:
        timing_decomposition = decompose_signal_timing(
            signal_mask, market_returns, strategy_returns
        )

    return SparseBacktestAnalysis(
        frequency=frequency,
        ic_analysis=ic_analysis,
        timing_decomposition=timing_decomposition,
    )


def _to_wide(factor: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(factor, pd.Series):
        if isinstance(factor.index, pd.MultiIndex):
            return factor.unstack(level="symbol")
        return factor.to_frame("factor")
    return factor
