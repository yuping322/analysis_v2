"""从 OSS 或本地路径抓取原始日频数据，输出标准化 DataFrame。

数据源优先级：
  1. OSS（通过 common/io_oss.py）
   2. 本地 CSV（v2 兼容格式：weekly factors）
  3. 本地 Parquet

列名映射（v2 → v3 标准）：
  stock_id → instrument
  date     → trade_date
  pchg     → pchg_proxy（当日涨跌幅代理，非 T+1 未来收益）

**重要：pchg_proxy 语义和使用限制**
  - pchg_proxy 列来自 v2 数据的 pchg 字段，表示当日涨跌幅（T 日收益）
  - 该列不是严格的 T+1 未来收益，不可直接用作训练标签
  - 训练模型时，请使用天级 CSV 数据源中的 future_return_1d 列
  - future_return_1d 列应来自下一交易日的实际收益，确保时序隔离
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.ml.v3.common.schema import validate_required_columns

logger = logging.getLogger(__name__)

# v2 CSV 列名 → v3 标准列名
_V2_COLUMN_MAP: dict[str, str] = {
    "stock_id": "instrument",
    "date": "trade_date",
    "pchg": "pchg_proxy",
    "paused": "is_suspended",
    "st_status": "is_st",
}

# v3 标准底表必需字段（宽松版，允许缺失非核心字段）
_REQUIRED_BASE_COLS = {"trade_date", "instrument"}


def load_from_csv(
    csv_path: str | Path,
    date_col: str = "date",
    instrument_col: str | None = None,
) -> pd.DataFrame:
    """从 CSV 文件加载日频数据，自动做列名映射。

    参数
    ----
    csv_path : str | Path
        CSV 文件路径或周频因子目录。
    date_col : str
        原始日期列名，默认 "date"。
    instrument_col : str | None
        原始股票代码列名。若为 None，自动检测 "stock_id" 或 "Unnamed: 0"。

    返回
    ----
    pd.DataFrame
        标准化后的日频数据，含 trade_date / instrument 列。
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"数据文件不存在：{csv_path}")

    logger.info("加载 CSV：%s", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    logger.info("原始 shape=%s，列数=%d", df.shape, len(df.columns))

    # 处理 Unnamed: 0 → instrument
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "stock_id"})

    # 自动检测 instrument 列
    if instrument_col is None:
        for candidate in ("stock_id", "instrument", "code", "symbol"):
            if candidate in df.columns:
                instrument_col = candidate
                break

    # 列名映射
    rename_map: dict[str, str] = {}
    if instrument_col and instrument_col != "instrument":
        rename_map[instrument_col] = "instrument"
    if date_col != "trade_date" and date_col in df.columns:
        rename_map[date_col] = "trade_date"
    # 应用 v2 → v3 映射（跳过已处理的）
    for old, new in _V2_COLUMN_MAP.items():
        if old in df.columns and old not in rename_map and new not in df.columns:
            rename_map[old] = new

    if rename_map:
        df = df.rename(columns=rename_map)
        logger.info("列名映射：%s", rename_map)

    # 解析日期
    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    # 排序
    sort_cols = [c for c in ["trade_date", "instrument"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    # 检测 pchg_proxy 列并输出警告
    if "pchg_proxy" in df.columns:
        logger.warning(
            "检测到 pchg_proxy 列（v2 当日涨跌幅代理）。"
            "该列不是严格的 T+1 未来收益，不可直接用作训练标签。"
            "请使用天级 CSV 中的 future_return_1d 列。"
        )

    logger.info("加载完成，shape=%s", df.shape)
    return df


def load_from_parquet(parquet_path: str | Path) -> pd.DataFrame:
    """从 Parquet 文件加载日频数据。"""
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet 文件不存在：{parquet_path}")

    logger.info("加载 Parquet：%s", parquet_path)
    df = pd.read_parquet(parquet_path)

    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    sort_cols = [c for c in ["trade_date", "instrument"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    logger.info("加载完成，shape=%s", df.shape)
    return df


def ingest_daily(
    source: str | Path,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """统一入口：根据文件扩展名自动选择加载方式，并做日期过滤。

    参数
    ----
    source : str | Path
        数据文件路径（.csv 或 .parquet）。
    start_date : str | None
        起始日期（含），格式 "YYYY-MM-DD"。
    end_date : str | None
        结束日期（含），格式 "YYYY-MM-DD"。

    返回
    ----
    pd.DataFrame
        过滤后的标准化日频数据。
    """
    source = Path(source)
    suffix = source.suffix.lower()

    if suffix in (".parquet", ".pq"):
        df = load_from_parquet(source)
    else:
        df = load_from_csv(source)

    # 日期过滤
    if "trade_date" in df.columns:
        if start_date:
            df = df[df["trade_date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["trade_date"] <= pd.Timestamp(end_date)]
        df = df.reset_index(drop=True)

    logger.info(
        "ingest_daily 完成：source=%s，日期范围=%s ~ %s，shape=%s",
        source.name,
        df["trade_date"].min() if "trade_date" in df.columns else "N/A",
        df["trade_date"].max() if "trade_date" in df.columns else "N/A",
        df.shape,
    )
    return df
