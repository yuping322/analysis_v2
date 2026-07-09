"""
共享工具函数（从 financials.py 提取）
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

import numpy as np
import pandas as pd

from ...core.fin_cache import (
    _col_cache,
    _df_key,
    _ttm_cache,
)
from ...core.utils import calc_ttm, safe_divide
from ...data._error import API_EXCEPTIONS
from ..base import FactorComputeError

logger = logging.getLogger(__name__)

from ...core.fin_normalize import (
    _NS,
)


def _ttm(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    key = (_NS, _df_key(series), len(series))
    cached = _ttm_cache.get(key)
    if cached is not None:
        return cached
    result = calc_ttm(series)
    _ttm_cache[key] = result
    return result


def _get_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    key = (_NS, _df_key(df), len(df), tuple(candidates))
    cached = _col_cache.get(key)
    if cached is not None:
        return cached
    for col in candidates:
        if col in df.columns:
            result = df[col].astype(float)
            _col_cache[key] = result
            return result
    return None


def _get_revenue(income: pd.DataFrame) -> pd.Series | None:
    return _get_col(
        income, ["total_revenue", "operating_revenue", "营业总收入", "营业收入"]
    )


def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> pd.Series | None:
    col = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    col = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    return None


def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return safe_divide(series - series.shift(4), series.shift(4).abs())


class _SerialComputeBatchMixin:
    _symbol_timeout = 120

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        total = len(symbols)
        logger.debug("  [%s] serial compute %d symbols [debug mode]", self.name, total)

        results = {}
        errors = []

        for i, sym in enumerate(symbols, 1):
            logger.debug("    [%s] computing '%s' (%d/%d)", self.name, sym, i, total)
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(self.compute, sym, end_date=end_date, **kwargs)
                try:
                    results[sym] = fut.result(timeout=self._symbol_timeout)
                except API_EXCEPTIONS as e:
                    logger.warning("    [%s] '%s' FAILED: %s", self.name, sym, e)
                    results[sym] = pd.Series(dtype=float)
                    errors.append({"symbol": sym, "error": str(e)})
                except FutureTimeoutError:
                    logger.error(
                        "    [%s] '%s' TIMEOUT after %ds",
                        self.name,
                        sym,
                        self._symbol_timeout,
                    )
                    fut.cancel()
                    results[sym] = pd.Series(dtype=float)
                    errors.append({"symbol": sym, "error": "TIMEOUT"})
                except Exception as e:
                    logger.error("    [%s] '%s' ERROR: %s", self.name, sym, e)
                    results[sym] = pd.Series(dtype=float)
                    errors.append({"symbol": sym, "error": str(e)})

        if self.error_policy == "strict" and errors:
            raise FactorComputeError(
                f"Factor '{self.name}' compute failed: {errors[0]['error']}"
            )
        if errors and self.error_policy == "tolerant":
            logger.warning(
                "  [%s] %d/%d errors (tolerant). First: %s",
                self.name,
                len(errors),
                total,
                errors[:3],
            )

        series_list = []
        for symbol, series in results.items():
            if isinstance(series, pd.Series):
                s = series.rename(symbol)
            else:
                s = pd.Series(series, name=symbol)
            dups = s.index.duplicated(keep="last")
            if dups.any():
                s = s[~dups]
            series_list.append(s)

        if not series_list:
            return pd.DataFrame()

        concatenated = pd.concat(series_list, axis=1, sort=False)
        dups = concatenated.index.duplicated(keep="last")
        if dups.any():
            concatenated = concatenated.loc[~dups]
        try:
            concatenated = concatenated.sort_index()
        except TypeError:
            pass

        if start_date:
            try:
                start_ts = pd.Timestamp(start_date)
                concatenated = concatenated.loc[concatenated.index >= start_ts]
            except Exception:
                pass

        return concatenated
