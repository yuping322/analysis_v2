"""输入/输出数据归一化

提供三个核心函数：

- normalize_ohlcv() — 加载 OHLCV 后强制归一化
- normalize_output() — 写入 parquet 前统一格式
- resolve_trading_dates() — DuckDB 查实际交易日
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ..core.field_mapping import normalize_symbol as _norm_symbol

logger = logging.getLogger(__name__)


def normalize_ohlcv(
    daily: pd.DataFrame,
    volume_scale: float | None = None,
) -> pd.DataFrame:
    """强制归一化输入数据。

    Parameters
    ----------
    daily : pd.DataFrame
        原始 OHLCV 数据，应包含 date, symbol, open, high, low, close, volume 等列。
    volume_scale : float, optional
        volume 缩放因子，默认来自 config.VOLUME_SCALE_FACTOR (100)。

    Returns
    -------
    pd.DataFrame
        归一化后的数据。

    Notes
    -----
    处理步骤：
    1. 列名统一: vol → volume, 缺失列补 NaN
    2. 单位统一: volume 手 → 股
    3. symbol 格式统一: normalize_symbol().lower()
    4. adjust 值统一: 小写 + ""/"none" → "qfq"
    5. 去重: drop_duplicates(subset=[symbol, date, adjust])
    6. 排序: sort_values(["symbol", "date"])
    7. turnover_rate 链归一化
    """
    if volume_scale is None:
        from .config import VOLUME_SCALE_FACTOR

        volume_scale = VOLUME_SCALE_FACTOR

    df = daily.copy()

    # 1. 列名统一
    col_map: dict[str, str] = {}
    for col in df.columns:
        lower = col.lower().strip()
        if lower == "vol":
            col_map[col] = "volume"
        elif lower == "pct_chg":
            col_map[col] = "change_pct"
        elif lower == "ts_code":
            col_map[col] = "symbol"
        elif lower == "trade_date":
            col_map[col] = "date"
    df = df.rename(columns=col_map)

    required = {"date", "symbol", "open", "high", "low", "close", "volume", "amount"}
    for col in required:
        if col not in df.columns:
            df[col] = np.nan

    # 2. volume 单位统一 (手 → 股)
    if "volume" in df.columns and volume_scale != 1:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce") * volume_scale

    # 3. symbol 格式统一 + 小写
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].apply(
            lambda s: _norm_symbol(str(s)).lower() if pd.notna(s) else s
        )

    # 4. adjust 值统一
    if "adjust" in df.columns:
        df["adjust"] = df["adjust"].apply(_normalize_adjust)

    # 5. 去重
    subset_cols = [c for c in ["symbol", "date", "adjust"] if c in df.columns]
    df = df.drop_duplicates(subset=subset_cols, keep="last")

    # 6. 排序
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # 7. turnover_rate 链
    if "turnover_rate" in df.columns:
        _fix_turnover_rate(df)

    return df


def _normalize_adjust(val: Any) -> str:
    """统一 adjust 值为标准格式"""
    if val is None or (isinstance(val, str) and val.lower() in ("", "none")):
        return "qfq"
    if isinstance(val, str):
        return val.lower()
    return str(val).lower()


def _fix_turnover_rate(df: pd.DataFrame) -> None:
    """turnover_rate 链: turnover_rate > turnover > volume/outstanding_share"""
    # 如果 turnover_rate 不存在但有 turnover 列，先复制
    if "turnover_rate" not in df.columns:
        if "turnover" in df.columns:
            df["turnover_rate"] = pd.to_numeric(df["turnover"], errors="coerce")
        else:
            return

    # 从 turnover 填补 NaN/0
    mask = df["turnover_rate"].isna() | (df["turnover_rate"] == 0)
    if mask.any() and "turnover" in df.columns:
        df.loc[mask, "turnover_rate"] = pd.to_numeric(
            df.loc[mask, "turnover"], errors="coerce"
        )
    # 从 volume/outstanding_share 填补
    mask2 = df["turnover_rate"].isna() | (df["turnover_rate"] == 0)
    if mask2.any() and "volume" in df.columns and "outstanding_share" in df.columns:
        ratio = pd.to_numeric(df["volume"], errors="coerce") / pd.to_numeric(
            df["outstanding_share"], errors="coerce"
        )
        df.loc[mask2, "turnover_rate"] = ratio * 100

    # 清除冗余的 turnover 列
    if "turnover" in df.columns:
        df.drop(columns=["turnover"], inplace=True)


def normalize_output(df: pd.DataFrame) -> pd.DataFrame:
    """写入 parquet 前统一格式。

    Parameters
    ----------
    df : pd.DataFrame
        要写入的因子 DataFrame。

    Returns
    -------
    pd.DataFrame
        归一化后的 DataFrame。

    Notes
    -----
    1. 列顺序: [date, symbol] + sorted(factor_cols)
    2. dtype 强制: date → str, symbol → str, factor → float64
    3. 去重列
    4. 全空列过滤
    """
    if df.empty:
        return df

    result = df.copy()

    # 3. 去重列
    result = result.loc[:, ~result.columns.duplicated(keep="last")]

    # 1+2. 列顺序 & dtype 强制
    id_cols = ["date", "symbol"]
    factor_cols = sorted([c for c in result.columns if c not in id_cols], key=str.lower)
    ordered = id_cols + factor_cols
    ordered = [c for c in ordered if c in result.columns]
    result = result[ordered]

    # dtype 强制
    for col in id_cols:
        if col in result.columns:
            result[col] = result[col].astype(str)
    for col in factor_cols:
        if col in result.columns:
            try:
                result[col] = pd.to_numeric(result[col])
            except (ValueError, TypeError):
                logger.warning(
                    f"Column '{col}' could not be converted to numeric, skipping"
                )

    # 4. 全空列过滤
    before = result.shape[1]
    result = result.dropna(axis=1, how="all")
    after = result.shape[1]
    if before - after > 0:
        logger.debug("Dropped %d all-NaN columns", before - after)

    return result


def resolve_trading_dates(
    data_dir: str,
    start: str,
    end: str,
) -> list[str]:
    """用 DuckDB 查询实际交易日列表。

    Parameters
    ----------
    data_dir : str
        Parquet 数据目录路径。
    start : str
        起始日期 "YYYY-MM-DD"。
    end : str
        结束日期 "YYYY-MM-DD"。

    Returns
    -------
    list[str]
        排序后的交易日列表。
    """
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        result = con.execute(
            """
            SELECT DISTINCT date
            FROM read_parquet(? || '/*/data.parquet', union_by_name=true, hive_partitioning=true)
            WHERE date BETWEEN ? AND ?
            ORDER BY date
            """,
            [str(data_dir), start, end],
        ).fetchall()
        return [str(row[0]) for row in result]
    finally:
        con.close()
