"""Causal forward-return labels.

This module is the only implementation of the ML label convention.  It uses
observed trading dates rather than calendar-day arithmetic and retains the
entry/exit dates needed by Purged Walk-Forward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.ml.contracts import LabelSpec


def build_forward_labels(
    close: pd.DataFrame,
    spec: LabelSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(labels, entry_dates, label_end_dates)`` as date×symbol panels.

    For signal date ``t`` the label is ``P[t+d+h] / P[t+d] - 1``.  The
    implementation never uses ``pct_change(-h)`` because that computes the
    reciprocal backward return.
    """

    if close.empty:
        empty = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        return empty, empty.copy(), empty.copy()

    close = close.copy()
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()
    dates = list(close.index)
    delay = spec.execution_delay
    exit_offset = delay + spec.horizon

    labels = pd.DataFrame(np.nan, index=close.index, columns=close.columns, dtype=float)
    entry_dates = pd.DataFrame(pd.NaT, index=close.index, columns=close.columns)
    end_dates = pd.DataFrame(pd.NaT, index=close.index, columns=close.columns)

    for pos, signal_date in enumerate(dates):
        entry_pos = pos + delay
        exit_pos = pos + exit_offset
        if exit_pos >= len(dates):
            continue
        entry_date = dates[entry_pos]
        label_end = dates[exit_pos]
        entry = close.iloc[entry_pos]
        exit_price = close.iloc[exit_pos]
        valid = entry.notna() & exit_price.notna() & (entry != 0)
        labels.loc[signal_date, valid.index[valid]] = (
            exit_price[valid] / entry[valid] - 1.0
        )
        entry_dates.loc[signal_date, valid.index[valid]] = entry_date
        end_dates.loc[signal_date, valid.index[valid]] = label_end

    if spec.clip_quantiles is not None:
        low, high = spec.clip_quantiles
        lows = labels.quantile(low, axis=1)
        highs = labels.quantile(high, axis=1)
        labels = labels.clip(lower=lows, upper=highs, axis=0)

    if spec.transform == "cross_section_rank":
        labels = labels.rank(axis=1, pct=True)
    elif spec.transform == "zscore":
        means = labels.mean(axis=1)
        stds = labels.std(axis=1).replace(0, np.nan)
        labels = labels.sub(means, axis=0).div(stds, axis=0)

    return labels, entry_dates, end_dates
