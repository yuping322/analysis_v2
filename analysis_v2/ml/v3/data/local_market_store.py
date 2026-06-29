"""本地行情数据存储，替代 DuckDB。

从 data_cache/market_data/daily/stock_daily/ Hive 分区 parquet 读取行情，
提供与 DuckDB 兼容的接口（MarketCache / get_price_for_date / load_market_from_duckdb）。

数据路径: data_cache/market_data/daily/stock_daily/date=YYYY-MM-DD/data.parquet
符号格式: 000529.SZ → 000529.XSHE (JoinQuant 格式)
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
STOCK_DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
TRADING_CALENDAR_PATH = (
    PROJECT_ROOT
    / "data_cache"
    / "market_data"
    / "meta"
    / "trading_calendar"
    / "data.parquet"
)


# ── 符号格式转换 ──────────────────────────────────────────────────────────────


def local_to_jq(code: str) -> str:
    """000529.SZ or 000529.sz → 000529.XSHE"""
    if code is None or "." not in code:
        return code
    sym, ex = code.split(".", 1)
    ex_map = {"SZ": "XSHE", "SH": "XSHG", "BJ": "XBSE"}
    return f"{sym}.{ex_map.get(ex.upper(), ex)}"


def local_to_db(code: str) -> str:
    """000529.SZ or 000529.sz → sz000529"""
    if "." not in code:
        return code
    sym, ex = code.split(".", 1)
    prefix_map = {"SZ": "sz", "SH": "sh", "BJ": "bj"}
    return f"{prefix_map.get(ex.upper(), '')}{sym}"


# ── 交易日历 ──────────────────────────────────────────────────────────────────


def load_trading_calendar() -> pd.DataFrame | None:
    if not TRADING_CALENDAR_PATH.exists():
        logger.warning("交易日历文件不存在: %s", TRADING_CALENDAR_PATH)
        return None
    df = pd.read_parquet(TRADING_CALENDAR_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


# ── 本地行情存储 ──────────────────────────────────────────────────────────────


class LocalMarketStore:
    """本地行情数据存储。

    接口兼容 v3/data/download_daily_panel.py 的 MarketCache，
    同时提供 get_price_dict() 兼容 v2/download_factors_with_price.py 的 DuckDB 查询。
    """

    def __init__(self, start: str, end: str):
        self._cache: dict[str, pd.DataFrame] = {}
        self._trading_dates: list[str] = []
        self._load_range(start, end)

    def _load_range(self, start: str, end: str) -> None:
        start_dt = datetime.strptime(start, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end, "%Y-%m-%d").date()

        base = Path(STOCK_DAILY_DIR)
        if not base.exists():
            raise FileNotFoundError(f"本地行情目录不存在: {base}")

        loaded = 0
        current = start_dt
        while current <= end_dt:
            partition_dir = base / f"date={current.isoformat()}"
            parquet_path = partition_dir / "data.parquet"
            if parquet_path.exists():
                try:
                    df = pd.read_parquet(parquet_path)
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"]).dt.date
                    self._cache[current.isoformat()] = df
                    self._trading_dates.append(current.isoformat())
                    loaded += 1
                except Exception as e:
                    logger.debug("读取失败 %s: %s", partition_dir, e)
            current += timedelta(days=1)

        self._trading_dates.sort()
        logger.info(
            "LocalMarketStore 加载完成: %s ~ %s, %d 个交易日, %d 行",
            start,
            end,
            loaded,
            sum(len(v) for v in self._cache.values()),
        )

    def get(self, date_str: str) -> pd.DataFrame | None:
        """返回单日行情 DataFrame，symbol 已转 JQ 格式。

        Args:
            date_str: 日期 YYYY-MM-DD 或 YYYYMMDD

        Returns:
            DataFrame 包含 instrument(JQ格式), open, high, low, close,
            volume, amount, turnover_rate, adjust
        """
        if len(date_str) == 8:
            date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
        df = self._cache.get(date_str)
        if df is None:
            return None
        result = df.copy()
        # 统一列名：vol -> volume, ts_code -> symbol
        if "vol" in result.columns:
            result = result.rename(columns={"vol": "volume"})
        if "ts_code" in result.columns and "symbol" not in result.columns:
            result = result.rename(columns={"ts_code": "symbol"})
        if "symbol" in result.columns and "instrument" not in result.columns:
            result = result.rename(columns={"symbol": "instrument"})
        result["instrument"] = result["instrument"].apply(local_to_jq)
        # 优先使用前复权(qfq)，避免 adjust 多类型导致的重复
        if "adjust" in result.columns:
            preferred = result[result["adjust"] == "qfq"]
            if not preferred.empty:
                result = preferred
            result = result.drop(columns=["adjust"])
        return result

    @property
    def trading_dates(self) -> list[str]:
        return list(self._trading_dates)

    def get_price_dict(
        self, date_str: str, symbol_format: str = "jq"
    ) -> dict[str, dict[str, Any]]:
        """获取单日行情字典，兼容 download_factors_with_price.py 接口。

        Args:
            date_str: 日期 YYYY-MM-DD
            symbol_format: "jq" → 000529.XSHE, "db" → sz000529

        Returns:
            {symbol: {name, open, high, low, close, volume, amount,
                      outstanding_share, turnover, adjust}}
        """
        df = self._cache.get(date_str)
        if df is None or df.empty:
            return {}

        if symbol_format == "jq":
            symbols = df["symbol"].apply(local_to_jq)
        else:
            symbols = df["symbol"].apply(local_to_db)

        result: dict[str, dict[str, Any]] = {}
        for idx, row in df.iterrows():
            sym = symbols.loc[idx]
            result[sym] = {
                "name": None,
                "open": float(row["open"]) if pd.notna(row.get("open")) else None,
                "high": float(row["high"]) if pd.notna(row.get("high")) else None,
                "low": float(row["low"]) if pd.notna(row.get("low")) else None,
                "close": float(row["close"]) if pd.notna(row.get("close")) else None,
                "volume": float(row["volume"]) if pd.notna(row.get("volume")) else None,
                "amount": float(row["amount"]) if pd.notna(row.get("amount")) else None,
                "outstanding_share": None,
                "turnover": float(row.get("turnover_rate", 0))
                if pd.notna(row.get("turnover_rate"))
                else None,
                "adjust": str(row.get("adjust"))
                if pd.notna(row.get("adjust"))
                else None,
            }
        return result

    def get_last_trading_day(self, base_date: str) -> str | None:
        """找到 base_date (YYYY-MM-DD) 所在周（周一到周日）的最后一个交易日。"""
        dt = datetime.strptime(base_date, "%Y-%m-%d")
        # 从周日往回找
        sunday = dt + timedelta(days=6)
        for i in range(7):
            check = (sunday - timedelta(days=i)).strftime("%Y-%m-%d")
            if check in self._cache:
                return check
        return None


def load_market_data(
    start: str,
    end: str,
    include_derived: bool = True,
    stock_daily_dir: str | Path | None = None,
) -> pd.DataFrame:
    """加载并合并日期范围内的行情数据，兼容 ingest_daily_duckdb.py 接口。

    Args:
        start: 开始日期 YYYY-MM-DD
        end: 结束日期 YYYY-MM-DD
        include_derived: 是否包含 is_st, is_suspended, risk_flag, future_return_1d

    Returns:
        DataFrame with columns:
            trade_date, instrument(JQ格式), open, high, low, close,
            volume, amount, turnover_rate,
            is_suspended, risk_flag, future_return_1d (include_derived=True时)
    """
    base = Path(stock_daily_dir) if stock_daily_dir else STOCK_DAILY_DIR
    if not base.exists():
        raise FileNotFoundError(f"本地行情目录不存在: {base}")

    start_dt = datetime.strptime(start, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end, "%Y-%m-%d").date()

    all_dfs = []
    current = start_dt
    while current <= end_dt:
        partition_dir = base / f"date={current.isoformat()}"
        parquet_path = partition_dir / "data.parquet"
        if parquet_path.exists():
            try:
                df = pd.read_parquet(parquet_path)
                df["trade_date"] = pd.Timestamp(current)
                all_dfs.append(df)
            except Exception as e:
                logger.debug("读取失败 %s: %s", partition_dir, e)
        current += timedelta(days=1)

    if not all_dfs:
        return pd.DataFrame()

    panel = pd.concat(all_dfs, ignore_index=True)
    panel = panel.rename(columns={"symbol": "instrument"})
    panel["instrument"] = panel["instrument"].apply(local_to_jq)

    # 列选择
    cols = [
        "trade_date",
        "instrument",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    ]
    if "turnover_rate" in panel.columns:
        cols.append("turnover_rate")
    if "adjust" in panel.columns:
        cols.append("adjust")

    result = panel[cols].copy()

    if include_derived:
        # is_st: 本地无 name 字段，默认 0
        result["is_st"] = 0
        # is_suspended: 成交量为 0 视为停牌
        result["is_suspended"] = (result["volume"].fillna(0) == 0).astype("int8")
        # is_limit: 简单检测（high==low 且未停牌）
        result["is_limit"] = (
            (result["high"] == result["low"]) & (result["is_suspended"] == 0)
        ).astype("int8")
        # risk_flag: ST 或 停牌 或 涨跌停
        result["risk_flag"] = (
            (result["is_st"] == 1)
            | (result["is_suspended"] == 1)
            | (result["is_limit"] == 1)
        ).astype("int8")
        # future_return_1d: T+1 收盘收益率
        result = result.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
        result["future_return_1d"] = result.groupby("instrument")["close"].transform(
            lambda s: s.shift(-1) / s - 1
        )
        result.loc[result["is_suspended"] == 1, "future_return_1d"] = np.nan
        result.loc[result["future_return_1d"].abs() > 0.5, "future_return_1d"] = np.nan

    logger.info(
        "本地行情加载: %s ~ %s, %d 行, %d 交易日, %d 股票",
        start,
        end,
        len(result),
        result["trade_date"].nunique() if "trade_date" in result.columns else 0,
        result["instrument"].nunique() if "instrument" in result.columns else 0,
    )
    return result.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
