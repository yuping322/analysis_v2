"""Parquet adapter — read market data from data_cache into a Context panel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.component import component
from analysis_v2.ml.platform.protocols.context import Context, PanelMeta


@component(
    name="parquet_reader",
    category="adapter",
    lifecycle="CORE",
    description="Read a Parquet file into a Context panel",
)
def parquet_reader(path: str) -> pd.DataFrame:
    """Read a Parquet file and return the DataFrame as-is."""
    return pd.read_parquet(path)


class ParquetAdapter:
    """Adapter that wraps Parquet data into a platform Context."""

    from analysis_v2.core.config import MARKET_DATA_DIR as _CFG_MARKET_DATA_DIR

    MARKET_DATA_DIR: Path = _CFG_MARKET_DATA_DIR

    @classmethod
    def to_context(
        cls,
        path: str | Path,
        *,
        panel_name: str = "market_data",
        instrument_col: str = "instrument",
        time_col: str = "datetime",
        frequency: str = "1d",
        reader_kw: dict[str, Any] | None = None,
    ) -> Context:
        """Load a Parquet file into a fresh Context."""
        df = pd.read_parquet(path, **(reader_kw or {}))
        pm = PanelMeta(
            name=panel_name,
            instrument_col=instrument_col,
            time_col=time_col,
            frequency=frequency,
        )
        return Context(panels={panel_name: (df, pm)})

    @classmethod
    def to_context_from_market_data(
        cls,
        filename: str = "market_data.parquet",
        **kwargs: Any,
    ) -> Context:
        path = cls.MARKET_DATA_DIR / filename
        return cls.to_context(path, **kwargs)
