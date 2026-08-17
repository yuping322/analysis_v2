"""ETF instrument repositories used by the domain and remote projects."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

from ..base import BaseInstrumentRepository
from ..types import ETFInstrument


class InMemoryInstrumentRepository(BaseInstrumentRepository):
    """Small deterministic repository for tests and remote worker bootstrap."""

    def __init__(self, instruments: Iterable[ETFInstrument]) -> None:
        records = tuple(instruments)
        symbols = [record.symbol for record in records]
        if len(symbols) != len(set(symbols)):
            msg = "duplicate ETF symbols in instrument repository"
            raise ValueError(msg)
        self._records = {record.symbol: record for record in records}

    def get(self, symbol: str, as_of: pd.Timestamp) -> ETFInstrument | None:
        record = self._records.get(symbol)
        if record is None or not _exists_at(record, pd.Timestamp(as_of)):
            return None
        return record

    def list(
        self,
        as_of: pd.Timestamp,
        *,
        asset_classes: Sequence[str] | None = None,
        sleeves: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
    ) -> Sequence[ETFInstrument]:
        as_of_ts = pd.Timestamp(as_of)
        asset_set = set(asset_classes or ())
        sleeve_set = set(sleeves or ())
        category_set = set(categories or ())
        return tuple(
            record
            for record in self._records.values()
            if _exists_at(record, as_of_ts)
            and (not asset_set or record.asset_class in asset_set)
            and (not sleeve_set or record.sleeve in sleeve_set)
            and (not category_set or record.category in category_set)
        )


def _exists_at(record: ETFInstrument, as_of: pd.Timestamp) -> bool:
    listed = pd.Timestamp(record.listing_date)
    delisted = (
        pd.Timestamp(record.delisting_date)
        if record.delisting_date is not None
        else None
    )
    return listed <= as_of and (delisted is None or as_of < delisted)
