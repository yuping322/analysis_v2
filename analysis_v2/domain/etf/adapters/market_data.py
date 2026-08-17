"""ETF market-data adapters.

``InMemoryMarketDataProvider`` is used for contract tests and small research
fixtures.  ``ParquetETFMarketDataProvider`` is the hand-off adapter for a
remote machine with the ETF history cache.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ..base import BaseMarketDataProvider
from ..types import DecisionContext, MarketDataBundle, MarketDataRequest


class InMemoryMarketDataProvider(BaseMarketDataProvider):
    """Serve date×symbol panels without exposing data after ``request.end``."""

    def __init__(
        self,
        panels: Mapping[str, pd.DataFrame],
        *,
        source: str = "memory",
    ) -> None:
        self._panels = {key: _normalize_panel(value) for key, value in panels.items()}
        self.source = source

    def load(
        self,
        context: DecisionContext,
        request: MarketDataRequest,
    ) -> MarketDataBundle:
        if request.end > context.as_of:
            msg = "market-data request end is after decision cutoff"
            raise ValueError(msg)
        symbols = list(request.symbols)
        panels: dict[str, pd.DataFrame] = {}
        for field in request.fields:
            source = self._panels.get(field)
            if source is None:
                continue
            panels[field] = source.loc[
                (source.index >= pd.Timestamp(request.start))
                & (source.index <= pd.Timestamp(request.end)),
                source.columns.intersection(symbols),
            ].copy()
        close = panels.get("close", pd.DataFrame())
        availability = close.notna() if not close.empty else pd.DataFrame()
        last_bar = close.index[-1] if not close.empty else None
        quality = pd.DataFrame(
            {
                "field": list(panels),
                "rows": [len(panel) for panel in panels.values()],
                "columns": [len(panel.columns) for panel in panels.values()],
            }
        )
        return MarketDataBundle(
            panels=panels,
            availability=availability,
            source_map=dict.fromkeys(panels, self.source),
            quality_report=quality,
            last_complete_bar=last_bar,
        )


class ParquetETFMarketDataProvider(BaseMarketDataProvider):
    """Read ETF OHLCV partitions on a remote worker through DuckDB.

    The adapter is intentionally ETF-specific.  It does not change the
    repository's generic data router and can be moved to a downstream project
    unchanged.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        glob_pattern: str = "**/*.parquet",
        table_code_column: str = "etf_code",
    ) -> None:
        self.root = Path(root)
        self.glob_pattern = glob_pattern
        self.table_code_column = table_code_column

    def load(
        self,
        context: DecisionContext,
        request: MarketDataRequest,
    ) -> MarketDataBundle:
        if request.end > context.as_of:
            msg = "market-data request end is after decision cutoff"
            raise ValueError(msg)
        if not self.root.exists():
            raise FileNotFoundError(f"ETF parquet root does not exist: {self.root}")
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover - environment dependent
            msg = "ParquetETFMarketDataProvider requires duckdb"
            raise RuntimeError(msg) from exc

        fields = [field for field in request.fields if field != "date"]
        symbol_sql = ", ".join(_sql_string(symbol) for symbol in request.symbols)
        path = str(self.root / self.glob_pattern)
        query = f"""
            SELECT *
            FROM read_parquet(?, union_by_name=true, hive_partitioning=true)
            WHERE {self.table_code_column} IN ({symbol_sql})
              AND date >= ? AND date <= ?
        """
        con = duckdb.connect()
        try:
            raw = con.execute(
                query,
                [path, pd.Timestamp(request.start), pd.Timestamp(request.end)],
            ).fetchdf()
        finally:
            con.close()
        if raw.empty:
            return MarketDataBundle(
                panels={},
                availability=pd.DataFrame(),
                source_map={},
                quality_report=pd.DataFrame(),
                last_complete_bar=None,
            )
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw.drop_duplicates(["date", self.table_code_column])
        panels = {
            field: raw.pivot(index="date", columns=self.table_code_column, values=field)
            .sort_index()
            .reindex(columns=list(request.symbols))
            for field in fields
            if field in raw.columns
        }
        close = panels.get("close", pd.DataFrame())
        return MarketDataBundle(
            panels=panels,
            availability=close.notna() if not close.empty else pd.DataFrame(),
            source_map={field: str(self.root) for field in panels},
            quality_report=pd.DataFrame(
                {
                    "field": list(panels),
                    "rows": [len(panel) for panel in panels.values()],
                    "columns": [len(panel.columns) for panel in panels.values()],
                }
            ),
            last_complete_bar=close.index[-1] if not close.empty else None,
        )


def _normalize_panel(panel: pd.DataFrame) -> pd.DataFrame:
    result = panel.copy()
    result.index = pd.to_datetime(result.index)
    result = result.sort_index()
    result.columns = result.columns.astype(str)
    return result


def _sql_string(value: str) -> str:
    # Symbols are quoted as SQL literals; embedded apostrophes are escaped.
    return "'" + str(value).replace("'", "''") + "'"


__all__ = ["InMemoryMarketDataProvider", "ParquetETFMarketDataProvider"]
