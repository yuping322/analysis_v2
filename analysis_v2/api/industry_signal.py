"""Industry rotation signal export for human review.

Exports the current industry rotation signal as a CSV file, designed for
manual review by a fundamental analyst before execution.

Usage:
    from analysis_v2.api.industry_signal import export_industry_signals, SignalExporter
    export_industry_signals("2026-06-01", "2026-07-13", "signals/industry_signal.csv")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class IndustrySignal:
    """Single-date industry rotation signal."""

    date: str
    top_industries: list[str]  # Bottom-N by composite_3f (reversal targets)
    bottom_industries: list[str]  # Top-N by composite_3f (momentum leaders)
    composite_scores: dict[str, float]  # All industry scores
    regime_safe: bool = True
    regime_breadth: float = 1.0
    regime_vol_ratio: float = 0.0
    notes: str = ""


@dataclass
class SignalExport:
    """Full signal export result."""

    signals: list[IndustrySignal] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    exported_at: str = ""
    period: str = ""


def _load_data_and_compute(start: str, end: str):
    """Load market data and compute factors needed for signals."""
    import importlib.util
    import sys

    import duckdb

    from analysis_v2.core import FactorCache
    from docs.research.industry_rotation_research.industry_multi_factor_ic import (
        compute_davol,
        compute_momentum_sharpe,
        load_industry_daily_l1,
        load_prosperity_l1,
        zscore_cross_section,
    )

    RESEARCH_DIR = (
        Path(__file__).resolve().parent.parent.parent
        / "docs"
        / "research"
        / "industry_rotation_research"
    )
    _v2_path = RESEARCH_DIR / "01_industry_rotation_v2.py"
    _spec = importlib.util.spec_from_file_location("ir_v2_signal", str(_v2_path))
    _v2_mod = importlib.util.module_from_spec(_spec)
    sys.modules["ir_v2_signal"] = _v2_mod
    _spec.loader.exec_module(_v2_mod)

    con = duckdb.connect()
    panels = load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    prosperity = load_prosperity_l1(con)

    cache = FactorCache()
    stock_to_l1 = _v2_mod.load_stock_l1_mapping()
    mkt = _v2_mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]

    close_l1_self = _v2_mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, 5
    )
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = _v2_mod.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )

    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    composite_3f = (
        zscore_cross_section(momentum_60d)
        - zscore_cross_section(crowding_davol)
        + 0.5 * zscore_cross_section(prosperity)
    )

    con.close()
    return composite_3f, close_stock, stock_to_l1


class SignalExporter:
    """Export industry rotation signals for human review.

    Parameters:
        n_industries: Number of industries to select (default 4)
        rebal_days: Rebalance frequency (default 10)
    """

    def __init__(self, n_industries: int = 4, rebal_days: int = 10):
        self.n_industries = n_industries
        self.rebal_days = rebal_days

    def generate(
        self,
        start: str = "2026-01-01",
        end: str | None = None,
        include_regime_gate: bool = True,
    ) -> SignalExport:
        """Generate industry rotation signals for the given period.

        Args:
            start: Start date (YYYY-MM-DD).
            end: End date. Defaults to today.
            include_regime_gate: Whether to compute regime gate status.

        Returns:
            SignalExport with list of IndustrySignal per rebalance date.
        """
        if end is None:
            end = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        composite_3f, close_panel, _stock_to_l1 = _load_data_and_compute(start, end)

        export = SignalExport(
            params={
                "n_industries": self.n_industries,
                "rebal_days": self.rebal_days,
            },
            exported_at=datetime.now(timezone.utc).isoformat(),
            period=f"{start}~{end}",
        )

        dates = sorted(composite_3f.index)
        if not dates:
            return export

        # Filter to rebalance dates
        rebal_dates = dates[:: self.rebal_days]

        for _i, dt in enumerate(rebal_dates):
            if dt not in composite_3f.index:
                continue
            row = composite_3f.loc[dt].dropna()
            if row.empty:
                continue

            bottom_n = row.nsmallest(self.n_industries).index.tolist()
            top_n = row.nlargest(self.n_industries).index.tolist()
            scores = row.to_dict()

            signal = IndustrySignal(
                date=str(dt),
                top_industries=bottom_n,  # reversal = buy the bottom
                bottom_industries=top_n,  # momentum = sell the top
                composite_scores=scores,
                regime_safe=True,
                notes="",
            )

            # Regime gate
            if include_regime_gate:
                date_pos = (
                    close_panel.index.get_loc(dt) if dt in close_panel.index else -1
                )
                if date_pos >= 0:
                    from analysis_v2.strategies.industry_rotation import (
                        IndustryRotationV1,
                    )

                    is_safe, gate_info = IndustryRotationV1._check_market_gate(
                        close_panel,
                        int(date_pos),
                    )
                    signal.regime_safe = is_safe
                    signal.regime_breadth = gate_info.get("breadth", 1.0)
                    signal.regime_vol_ratio = gate_info.get("vol_ratio", 0.0)
                    if not is_safe:
                        signal.notes = "MARKET GATE CLOSED - do not rebalance"

            export.signals.append(signal)

        return export

    def to_dataframe(self, export: SignalExport) -> pd.DataFrame:
        """Convert SignalExport to a review-friendly DataFrame."""
        rows = []
        for sig in export.signals:
            rows.append(
                {
                    "date": sig.date,
                    "top_industries": " | ".join(sig.top_industries),
                    "bottom_industries": " | ".join(sig.bottom_industries),
                    "regime_safe": sig.regime_safe,
                    "breadth": f"{sig.regime_breadth:.2%}",
                    "vol_ratio": f"{sig.regime_vol_ratio:.2f}",
                    "notes": sig.notes,
                }
            )
        df = pd.DataFrame(rows)
        # Add composite scores as separate columns
        if export.signals:
            all_inds = sorted(
                set().union(*(s.composite_scores.keys() for s in export.signals))
            )
            for ind in all_inds:
                df[ind] = [sig.composite_scores.get(ind) for sig in export.signals]
        return df

    def to_csv(self, export: SignalExport, output_path: str | Path) -> Path:
        """Export signals to CSV file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe(export)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info("Exported %d signals to %s", len(export.signals), output_path)
        return output_path


def export_industry_signals(
    start: str = "2026-01-01",
    end: str | None = None,
    output_path: str | Path = "data_cache/temp/research/industry_signals.csv",
    n_industries: int = 4,
) -> Path:
    """Convenience function: export industry signals to CSV.

    Args:
        start: Start date.
        end: End date (default: today).
        output_path: CSV output path.
        n_industries: Number of industries.

    Returns:
        Path to the CSV file.
    """
    exporter = SignalExporter(n_industries=n_industries)
    export = exporter.generate(start=start, end=end)
    return exporter.to_csv(export, output_path)


__all__ = [
    "IndustrySignal",
    "SignalExport",
    "SignalExporter",
    "export_industry_signals",
]


# Aliases for __init__.py compatibility
export_signals_csv = export_industry_signals


def generate_industry_signals(
    start: str = "2026-01-01",
    end: str | None = None,
    n_industries: int = 4,
) -> SignalExport:
    """Generate industry signals (returns SignalExport, not CSV)."""
    exporter = SignalExporter(n_industries=n_industries)
    return exporter.generate(start=start, end=end)
