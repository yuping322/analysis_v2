"""§12 迁移等价性 — 分层 mock 数据源（脚本与测试共用）。"""

from __future__ import annotations

import zlib
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from .migration_scope import InputTier


def build_mock_ohlcv_frame(
    symbol: str, end_date: str | None, count: int
) -> pd.DataFrame:
    n = max(int(count), 32)
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp("2024-03-15")
    idx = pd.date_range(end=end, periods=n, freq="B")
    seed = zlib.adler32(symbol.encode("utf-8", errors="ignore")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    close = 10.0 + np.cumsum(rng.standard_normal(n))
    return pd.DataFrame(
        {
            "open": close + 0.01,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": np.full(n, 1e6),
            "turnover_rate": np.linspace(0.5, 2.5, n),
        },
        index=idx,
    )


def build_mock_valuation_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {
            "market_cap": np.linspace(500.0, 600.0, n),
            "circulating_market_cap": np.linspace(400.0, 500.0, n),
            "pe_ratio": np.full(n, 18.5),
            "pb_ratio": np.full(n, 2.2),
            "ps_ratio": np.full(n, 5.5),
            "pcf_ratio": np.full(n, 12.0),
        },
        index=dates,
    )


def build_mock_financial_income_batch(sym: str) -> pd.DataFrame:  # noqa: ARG001
    return pd.DataFrame(
        {
            "pub_date": pd.to_datetime(["2024-02-29"]),
            "net_profit": [100.0],
            "income_tax_expense": [11.0],
            "interest_expense": [5.0],
            "interest_income": [1.0],
            "non_operating_net_profit": [7.0],
            "non_operating_income": [10.0],
            "non_operating_expense": [4.0],
            "total_revenue": [1e6],
            "operating_revenue": [1e6],
            "operate_net_income": [80.0],
        },
    )


def build_mock_trading_calendar(end_date: str | None, count: int) -> pd.DatetimeIndex:
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp("2024-03-15")
    n = max(int(count), 32)
    return pd.date_range(end=end, periods=n, freq="B")


def build_mock_macro_cpi_series(calendar: pd.DatetimeIndex) -> pd.Series:
    monthly = pd.date_range(calendar.min(), calendar.max(), freq="ME")
    vals = 2.0 + np.linspace(0, 0.5, len(monthly))
    s = pd.Series(vals, index=monthly)
    return s.reindex(calendar, method="ffill")


def build_mock_industry_classification(symbols: list[str]) -> pd.DataFrame:
    industries = ["银行", "电子", "食品饮料"]
    rows = []
    for i, sym in enumerate(symbols):
        rows.append({"symbol": sym, "industry": industries[i % len(industries)]})
    return pd.DataFrame(rows)


def make_migration_mock_data_source(
    tier: InputTier,
    *,
    symbols: list[str] | None = None,
) -> MagicMock:
    syms = symbols or ["000001.SZ"]
    mock = MagicMock()

    def get_stock_daily(
        symbol: str | list[str],
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",  # noqa: ARG001
        **_kwargs: object,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            return {
                str(s): build_mock_ohlcv_frame(str(s), end_date, int(count or 300))
                for s in symbol
            }
        return build_mock_ohlcv_frame(str(symbol), end_date, int(count or 300))

    mock.get_stock_daily.side_effect = get_stock_daily

    cal = build_mock_trading_calendar("2024-03-15", 280)
    mock.get_trading_calendar.return_value = cal

    if tier in ("valuation", "mixed"):

        def get_valuation(symbol: str, **_kw: object) -> pd.DataFrame:
            df = get_stock_daily(symbol, **_kw)
            assert isinstance(df, pd.DataFrame)
            return build_mock_valuation_frame(df.index)

        mock.get_valuation.side_effect = get_valuation

    if tier in ("financial", "mixed"):

        def get_financial_batch(
            sym_list: list[str], table: str, period: str = "quarterly"  # noqa: ARG001
        ) -> dict[str, pd.DataFrame]:
            if table == "income":
                return {s: build_mock_financial_income_batch(s) for s in sym_list}
            return {s: pd.DataFrame() for s in sym_list}

        mock.get_financial_batch.side_effect = get_financial_batch

    if tier == "macro":

        def get_shibor_rate(**_kw: object) -> pd.DataFrame:
            daily = pd.DataFrame(
                {"date": cal, "shibor_overnight": np.full(len(cal), 1.85)}
            )
            return daily.set_index("date")

        def get_cpi_data(**_kw: object) -> pd.DataFrame:
            s = build_mock_macro_cpi_series(cal)
            return pd.DataFrame({"cpi_yoy": s.values}, index=s.index)

        mock.get_shibor_rate.side_effect = get_shibor_rate
        mock.get_cpi_data.side_effect = get_cpi_data
        mock.get_pmi_index.return_value = pd.DataFrame()
        mock.get_ppi_index.return_value = pd.DataFrame()
        mock.get_m2_index.return_value = pd.DataFrame()
        mock.get_yield_curve.return_value = pd.DataFrame()

    if tier == "industry":
        mock.get_industry_classification.side_effect = (
            lambda sym_list: build_mock_industry_classification(list(sym_list))
        )

    return mock


def _as_series(obj: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(obj, pd.DataFrame):
        if obj.shape[1] == 1:
            return obj.iloc[:, 0]
        return obj.iloc[:, 0]
    return obj


def batch_series_for_symbol(
    batch: pd.DataFrame, symbol: str, factor: object | None = None
) -> pd.Series:
    """从 ``compute_batch`` 结果中取与 ``compute`` 可对齐的单列序列。"""
    if symbol in batch.columns:
        return batch[symbol]
    outputs = getattr(factor, "_output_names", None) if factor is not None else None
    if outputs:
        keyed = f"{outputs[0]}_{symbol}"
        if keyed in batch.columns:
            return batch[keyed]
    suffix = f"_{symbol}"
    for col in batch.columns:
        if str(col).endswith(suffix):
            return batch[col]
    msg = f"batch_missing_symbol_column: {symbol} cols={list(batch.columns)[:8]}"
    raise KeyError(msg)


def series_diff_stats(
    a: pd.Series | pd.DataFrame, b: pd.Series | pd.DataFrame
) -> tuple[int, float, float]:
    a = _as_series(a)
    b = _as_series(b)
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return 0, float("nan"), float("nan")
    x = a.loc[common].to_numpy(dtype=np.float64, copy=False)
    y = b.loc[common].to_numpy(dtype=np.float64, copy=False)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        return 0, float("nan"), float("nan")
    d = np.abs(x[mask] - y[mask])
    return int(mask.sum()), float(np.max(d)), float(np.mean(d))
