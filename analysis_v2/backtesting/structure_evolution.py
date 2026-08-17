"""Portfolio structure evolution analysis — HHI trend, turnover decomposition, concentration evolution."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class StructureEvolution:
    hhi_trend: float = 0.0
    hhi_series: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    max_weight_trend: float = 0.0
    effective_n_trend: float = 0.0
    turnover_decomposition: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    holding_duration_distribution: dict[str, int] = field(
        default_factory=lambda: {"short": 0, "medium": 0, "long": 0}
    )
    hhi_slope_pvalue: float = 1.0


def _linear_trend(series: pd.Series) -> tuple[float, float]:
    """Fit linear trend: returns (slope, p-value)."""
    series = series.dropna()
    if len(series) < 5:
        return 0.0, 1.0
    from scipy import stats as scipy_stats

    x = np.arange(len(series))
    y = series.values
    slope, _intercept, _r_value, p_value, _std_err = scipy_stats.linregress(x, y)
    return float(slope), float(p_value)


def calculate_hhi_time_series(
    daily_holdings: list[dict],
) -> pd.Series:
    """Daily HHI time series from holdings snapshots.

    Each entry: {date, holdings: [{code, weight}]}.
    HHI = sum(weight^2) per day.
    """
    if not daily_holdings:
        return pd.Series(dtype=float)

    dates = []
    hhi_values = []

    for entry in daily_holdings:
        date = entry.get("date")
        holdings = entry.get("holdings", [])
        weights = [h.get("weight", 0.0) for h in holdings]
        total = sum(weights)
        if total > 0:
            hhi = sum((w / total) ** 2 for w in weights)
        else:
            hhi = 1.0
        dates.append(date)
        hhi_values.append(hhi)

    return pd.Series(hhi_values, index=pd.to_datetime(dates), name="hhi")


def calculate_structure_evolution(
    daily_holdings: list[dict],
    trade_log: list[dict] | None = None,
) -> StructureEvolution:
    """One-stop structure evolution analysis.

    Args:
        daily_holdings: List of {date, holdings: [{code, weight}]}
        trade_log: Optional list of {date, code, action, size, price}

    Returns:
        StructureEvolution with HHI trends, max weight trends, turnover decomposition.
    """
    if not daily_holdings:
        return StructureEvolution()

    hhi_series = calculate_hhi_time_series(daily_holdings)
    hhi_slope, hhi_pval = _linear_trend(hhi_series)

    # Max weight and effective N trends
    max_w = []
    eff_n = []
    for entry in daily_holdings:
        holdings = entry.get("holdings", [])
        weights = [h.get("weight", 0.0) for h in holdings]
        total = sum(weights)
        if total > 0:
            normed = [w / total for w in weights]
            max_w.append(max(normed))
            hhi = sum(w**2 for w in normed)
            eff_n.append(1.0 / hhi if hhi > 0 else 1.0)
        else:
            max_w.append(0.0)
            eff_n.append(0.0)

    max_w_series = pd.Series(max_w, index=hhi_series.index)
    eff_n_series = pd.Series(eff_n, index=hhi_series.index)
    max_w_slope, _ = _linear_trend(max_w_series)
    eff_n_slope, _ = _linear_trend(eff_n_series)

    # Holding duration distribution from trade_log
    duration_dist = {"short": 0, "medium": 0, "long": 0}
    if trade_log:
        for t in sorted(trade_log, key=lambda x: x.get("date", "")):
            code = t.get("code", "")
            if code:
                pass  # placeholder for full round-trip analysis
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips

        trips = rebuild_round_trips(trade_log)
        for trip in trips:
            if trip.holding_days <= 5:
                duration_dist["short"] += 1
            elif trip.holding_days <= 20:
                duration_dist["medium"] += 1
            else:
                duration_dist["long"] += 1

    # Turnover decomposition (top contributing stocks)
    turnover_df = _decompose_turnover(daily_holdings, top_n=5)

    return StructureEvolution(
        hhi_trend=hhi_slope,
        hhi_series=hhi_series,
        max_weight_trend=max_w_slope,
        effective_n_trend=eff_n_slope,
        turnover_decomposition=turnover_df,
        holding_duration_distribution=duration_dist,
        hhi_slope_pvalue=hhi_pval,
    )


def _decompose_turnover(
    daily_holdings: list[dict],
    top_n: int = 5,
) -> pd.DataFrame:
    """Decompose turnover by individual stock contribution."""
    if not daily_holdings or len(daily_holdings) < 2:
        return pd.DataFrame()

    stock_turnover: dict[str, float] = {}
    prev_weights: dict[str, float] = {}

    for entry in daily_holdings:
        holdings = entry.get("holdings", [])
        current = {h["code"]: h.get("weight", 0.0) for h in holdings}
        if prev_weights:
            all_codes = set(prev_weights) | set(current)
            for c in all_codes:
                delta = abs(current.get(c, 0.0) - prev_weights.get(c, 0.0))
                stock_turnover[c] = stock_turnover.get(c, 0.0) + delta
        prev_weights = current

    total = sum(stock_turnover.values())
    if total == 0:
        return pd.DataFrame()

    sorted_stocks = sorted(stock_turnover.items(), key=lambda x: -x[1])
    records = []
    cum_pct = 0.0
    for code, to in sorted_stocks[:top_n]:
        pct = to / total
        cum_pct += pct
        records.append(
            {"code": code, "turnover": to, "pct": pct, "cumulative_pct": cum_pct}
        )

    return pd.DataFrame(records)
