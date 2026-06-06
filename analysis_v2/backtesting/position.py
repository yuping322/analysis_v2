from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.trade_analyzer import RoundTrip
from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot, TradeRecord


@dataclass
class PositionAnalysisResult:
    position_count_series: pd.Series = field(default_factory=pd.Series)
    concentration_series: pd.Series = field(default_factory=pd.Series)
    effective_n_series: pd.Series = field(default_factory=pd.Series)
    turnover_series: pd.Series = field(default_factory=pd.Series)
    top_n_concentration: pd.Series = field(default_factory=pd.Series)
    gross_exposure_series: pd.Series = field(default_factory=pd.Series)
    net_exposure_series: pd.Series = field(default_factory=pd.Series)
    avg_position_count: float = 0.0
    avg_concentration: float = 0.0
    avg_turnover: float = 0.0
    max_concentration: float = 0.0
    max_top5_concentration: float = 0.0
    sector_concentration: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k in (
            "avg_position_count",
            "avg_concentration",
            "avg_turnover",
            "max_concentration",
            "max_top5_concentration",
            "sector_concentration",
        ):
            result[k] = getattr(self, k)
        return result


def compute_holdings_snapshot(
    trade_log: list[dict] | list[TradeRecord],
) -> list[HoldingSnapshot]:
    records = [
        TradeRecord.from_dict(t) if isinstance(t, dict) else t for t in trade_log
    ]
    records.sort(key=lambda r: r.date if hasattr(r.date, "strftime") else str(r.date))

    dates: dict[str, dict[str, float]] = {}
    for t in records:
        date = str(t.date)[:10] if hasattr(t.date, "strftime") else str(t.date)[:10]
        if not date:
            continue
        if date not in dates:
            dates[date] = {}
        code = t.code
        size = t.size
        if t.action == "BUY":
            dates[date][code] = dates[date].get(code, 0.0) + size
        elif t.action == "SELL":
            dates[date][code] = dates[date].get(code, 0.0) - size
            if dates[date][code] <= 0:
                dates[date].pop(code, None)

    snapshots: list[HoldingSnapshot] = []
    for date, holdings in sorted(dates.items()):
        total = sum(abs(v) for v in holdings.values())
        if total == 0:
            continue
        snapshots.append(
            HoldingSnapshot(
                date=date,
                holdings=[
                    HoldingEntry(code=k, weight=abs(v) / total, shares=abs(v))
                    for k, v in holdings.items()
                ],
            )
        )
    return snapshots


def compute_position_count(
    holdings_snapshots: list[HoldingSnapshot],
) -> pd.Series:
    dates = []
    counts = []
    for s in holdings_snapshots:
        dates.append(s.date)
        counts.append(len(s.holdings))
    return pd.Series(counts, index=pd.to_datetime(dates), name="position_count")


def compute_concentration_series(
    holdings_snapshots: list[HoldingSnapshot],
) -> tuple[pd.Series, pd.Series]:
    dates = []
    hhi_vals = []
    eff_n_vals = []
    for s in holdings_snapshots:
        weights = np.array([h.weight for h in s.holdings])
        if len(weights) == 0:
            continue
        dates.append(s.date)
        hhi = float((weights**2).sum())
        hhi_vals.append(hhi)
        eff_n = 1.0 / hhi if hhi > 0 else 0.0
        eff_n_vals.append(eff_n)
    idx = pd.to_datetime(dates)
    return (
        pd.Series(hhi_vals, index=idx, name="concentration_hhi"),
        pd.Series(eff_n_vals, index=idx, name="effective_n"),
    )


def compute_turnover_series(
    holdings_snapshots: list[HoldingSnapshot],
) -> pd.Series:
    if len(holdings_snapshots) < 2:
        return pd.Series(dtype=float, name="turnover")
    dates = []
    turnovers = []
    prev_weights: dict[str, float] = {}
    for s in holdings_snapshots:
        current = {h.code: h.weight for h in s.holdings}
        if prev_weights:
            all_codes = set(prev_weights) | set(current)
            turnover = (
                sum(
                    abs(current.get(c, 0.0) - prev_weights.get(c, 0.0))
                    for c in all_codes
                )
                / 2.0
            )
            dates.append(s.date)
            turnovers.append(turnover)
        prev_weights = current
    return pd.Series(turnovers, index=pd.to_datetime(dates), name="turnover")


def compute_top_n_concentration(
    holdings_snapshots: list[HoldingSnapshot],
    n: int = 5,
) -> pd.Series:
    dates = []
    conc = []
    for s in holdings_snapshots:
        if not s.holdings:
            continue
        total_weight = sum(abs(h.weight) for h in s.holdings)
        if total_weight < 1e-10:
            continue
        sorted_holdings = sorted(s.holdings, key=lambda h: abs(h.weight), reverse=True)
        top_n_weight = sum(abs(h.weight) / total_weight for h in sorted_holdings[:n])
        dates.append(s.date)
        conc.append(top_n_weight)
    if not dates:
        return pd.Series(dtype=float, name=f"top{n}_concentration")
    return pd.Series(conc, index=pd.to_datetime(dates), name=f"top{n}_concentration")


def compute_exposure_series(
    holdings_snapshots: list[HoldingSnapshot],
) -> tuple[pd.Series, pd.Series]:
    dates = []
    gross = []
    net = []
    for s in holdings_snapshots:
        total_weight = sum(h.weight for h in s.holdings)
        dates.append(s.date)
        gross.append(total_weight)
        net.append(total_weight)
    idx = pd.to_datetime(dates)
    return (
        pd.Series(gross, index=idx, name="gross_exposure"),
        pd.Series(net, index=idx, name="net_exposure"),
    )


def analyze_positions_from_snapshots(
    holdings_snapshots: list[HoldingSnapshot],
    sector_map: dict[str, str] | None = None,
) -> PositionAnalysisResult:
    if not holdings_snapshots:
        return PositionAnalysisResult()

    pos_count = compute_position_count(holdings_snapshots)
    conc_series, eff_n_series = compute_concentration_series(holdings_snapshots)
    turnover_series = compute_turnover_series(holdings_snapshots)
    top5_series = compute_top_n_concentration(holdings_snapshots, n=5)
    gross_series, net_series = compute_exposure_series(holdings_snapshots)

    sector_conc = 0.0
    if sector_map and holdings_snapshots:
        last = holdings_snapshots[-1].holdings
        sector_weights: dict[str, float] = {}
        for h in last:
            sector = sector_map.get(h.code, "unknown")
            sector_weights[sector] = sector_weights.get(sector, 0.0) + h.weight
        weights_arr = np.array(list(sector_weights.values()))
        if len(weights_arr) > 0:
            sector_conc = float((weights_arr**2).sum())

    return PositionAnalysisResult(
        position_count_series=pos_count,
        concentration_series=conc_series,
        effective_n_series=eff_n_series,
        turnover_series=turnover_series,
        top_n_concentration=top5_series,
        gross_exposure_series=gross_series,
        net_exposure_series=net_series,
        avg_position_count=float(pos_count.mean()) if not pos_count.empty else 0.0,
        avg_concentration=float(conc_series.mean()) if not conc_series.empty else 0.0,
        avg_turnover=float(turnover_series.mean())
        if not turnover_series.empty
        else 0.0,
        max_concentration=float(conc_series.max()) if not conc_series.empty else 0.0,
        max_top5_concentration=float(top5_series.max())
        if not top5_series.empty
        else 0.0,
        sector_concentration=sector_conc,
    )


def analyze_positions_from_trades(
    round_trips: list[RoundTrip] | None = None,
    trade_log: list[dict] | list[TradeRecord] | None = None,
    portfolio_values: pd.Series | None = None,
    sector_map: dict[str, str] | None = None,
) -> PositionAnalysisResult:
    round_trips = round_trips or []
    trade_log = trade_log or []
    snapshots = compute_holdings_snapshot(trade_log)
    result = analyze_positions_from_snapshots(snapshots, sector_map=sector_map)

    if round_trips:
        sizes = []
        for t in round_trips:
            trade_value = t.buy_price * t.shares
            if portfolio_values is not None and t.buy_date in portfolio_values.index:
                pv = float(portfolio_values.loc[t.buy_date])
                sizes.append(trade_value / pv if pv > 0 else 0.0)
            else:
                sizes.append(float(trade_value))
        if sizes:
            sizes_arr = np.array(sizes)
            total_val = sizes_arr.sum()
            if total_val > 0:
                weights = sizes_arr / total_val
                trade_level_hhi = float((weights**2).sum())
                if result.avg_concentration == 0.0:
                    result.avg_concentration = trade_level_hhi

    return result
