"""Signal loading from CSV files for backtesting."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import logging

logger = logging.getLogger(__name__)


def convert_stock_code(code: str) -> str:
    if code.endswith(".XSHE"):
        return code.replace(".XSHE", ".SZ")
    if code.endswith(".XSHG"):
        return code.replace(".XSHG", ".SH")
    return code


class SignalLoader:
    """Load stock selection signals from date-organized CSV files.

    Files are named with embedded dates, e.g. ``signal_2025-11-22.csv``,
    ``factor_20251122.csv``.  Each CSV must contain a stock-identifier column.

    Parameters
    ----------
    signal_dir : str
        Directory containing the CSV files.
    symbol_col : str
        Column name in each CSV that holds the stock code.
    date_format : str
        Expected date format in the filename (for ``pd.to_datetime``).
    file_pattern : str
        Glob pattern for matching files (default ``*.csv``).
    encoding : str
        CSV file encoding.
    code_converter : callable, optional
        Optional function to transform each stock code after reading
        (e.g. ``convert_stock_code`` to normalise exchange suffixes).
    """

    def __init__(
        self,
        signal_dir: str,
        symbol_col: str = "股票代码",
        date_format: str = "%Y-%m-%d",
        file_pattern: str = "*.csv",
        encoding: str = "utf-8",
        code_converter=None,
    ):
        self.signal_dir = Path(signal_dir)
        self.symbol_col = symbol_col
        self.date_format = date_format
        self.file_pattern = file_pattern
        self.encoding = encoding
        self.code_converter = code_converter

    def load(self) -> Dict[str, List[str]]:
        """Load all signal files.

        Returns
        -------
        Dict[str, List[str]]
            ``{date_str: [symbol1, symbol2, ...]}``
        """
        signals: Dict[str, List[str]] = {}
        files = sorted(self.signal_dir.glob(self.file_pattern))

        if not files:
            logger.warning("No signal files found: %s / %s",
                           self.signal_dir, self.file_pattern)
            return signals

        for f in files:
            try:
                date_str = self._extract_date(f.stem)
                df = pd.read_csv(f, encoding=self.encoding)

                if self.symbol_col not in df.columns:
                    logger.warning("File %s missing column '%s', skipping",
                                   f.name, self.symbol_col)
                    continue

                symbols = self._clean_symbols(df[self.symbol_col].dropna())
                if symbols:
                    signals[date_str] = symbols
                    logger.debug("Loaded %s: %d stocks", f.name, len(symbols))
            except Exception as e:
                logger.error("Failed to read %s: %s", f.name, e)
                continue

        logger.info("Signal loading complete: %d trading days", len(signals))
        return signals

    def load_as_mask(self) -> pd.DataFrame:
        """Load signals and return a boolean mask DataFrame.

        Returns
        -------
        pd.DataFrame
            Boolean DataFrame with ``index=dates``, ``columns=all_stocks``.
            ``True`` means the stock has a signal on that date.
        """
        raw = self.load()
        if not raw:
            return pd.DataFrame()

        all_stocks: List[str] = []
        for stocks in raw.values():
            all_stocks.extend(stocks)
        all_stocks = sorted(set(all_stocks))

        records = {}
        for date_str, stocks in raw.items():
            records[date_str] = {s: s in stocks for s in all_stocks}

        mask = pd.DataFrame.from_dict(records, orient="index", dtype=bool)
        mask.index = pd.to_datetime(mask.index)
        mask.index.name = "date"
        return mask

    def _clean_symbols(self, series: pd.Series) -> List[str]:
        symbols = [str(c).strip() for c in series]
        symbols = [
            s.zfill(6) if s.isdigit() else s for s in symbols
        ]
        if self.code_converter:
            symbols = [self.code_converter(s) for s in symbols]
        return [s for s in symbols if len(s) >= 5]

    def _extract_date(self, stem: str) -> str:
        parts = stem.split("_")
        for part in parts:
            try:
                pd.to_datetime(part, format=self.date_format)
                return part
            except (ValueError, TypeError):
                continue
        logger.warning("Could not extract date from '%s'", stem)
        return stem


class SignalLoaderWithFilter(SignalLoader):
    """Signal loader with value-based filtering.

    Extends :class:`SignalLoader` by supporting numeric filters on an
    additional column (e.g. market-cap, factor value).

    Parameters
    ----------
    filter_col : str, optional
        Column name to filter on.
    filter_min : float, optional
        Minimum threshold (inclusive).
    filter_top_pct : float, optional
        Keep top N fraction (e.g. ``0.3`` = top 30%).
    """

    def __init__(
        self,
        signal_dir: str,
        symbol_col: str = "股票代码",
        filter_col: Optional[str] = None,
        filter_min: Optional[float] = None,
        filter_top_pct: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(signal_dir, symbol_col, **kwargs)
        self.filter_col = filter_col
        self.filter_min = filter_min
        self.filter_top_pct = filter_top_pct

    def load(self) -> Dict[str, List[str]]:
        raw_signals: Dict[str, List[str]] = {}
        files = sorted(self.signal_dir.glob(self.file_pattern))

        for f in files:
            try:
                date_str = self._extract_date(f.stem)
                df = pd.read_csv(f, encoding=self.encoding)
                if self.symbol_col not in df.columns:
                    continue

                df = df[df[self.symbol_col].notna()]

                if self.filter_col and self.filter_col in df.columns:
                    df[self.filter_col] = pd.to_numeric(
                        df[self.filter_col], errors="coerce"
                    )
                    df = df[df[self.filter_col].notna()]

                    if self.filter_min is not None:
                        df = df[df[self.filter_col] >= self.filter_min]

                    if self.filter_top_pct is not None:
                        thresh = df[self.filter_col].quantile(
                            1 - self.filter_top_pct
                        )
                        df = df[df[self.filter_col] >= thresh]

                symbols = self._clean_symbols(df[self.symbol_col])
                if symbols:
                    raw_signals[date_str] = symbols
            except Exception as e:
                logger.error("Failed to read %s: %s", f.name, e)
                continue

        logger.info("Signal loading complete: %d trading days", len(raw_signals))
        return raw_signals
