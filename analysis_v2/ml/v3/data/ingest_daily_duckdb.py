"""
v3 天级数据摄取：从 DuckDB 行情 + OSS 因子文件构建天级面板。

数据源：
  - DuckDB: daily_data 表（open/high/low/close/volume/amount/name/turnover）
  - OSS 因子文件: data/factors/{year}/factors_YYYYMMDD.parquet（或 .csv）

股票代码转换：
  - OSS/聚宽格式: 600000.XSHG, 000001.XSHE
  - DuckDB 格式:  sh600000, sz000001

可交易性判断（全部来自 DuckDB，无需外部字段）：
  - is_st:        name 包含 'ST' 或 '*ST'
  - is_suspended: 当日 volume == 0 或 close == 0
  - is_limit_up:  close == high（且 high > open，排除停牌）
  - is_limit_down:close == low（且 low < open）
  - future_return_1d: 下一交易日 close / 当日 close - 1
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# DuckDB 默认路径（与 v2 共用）
DEFAULT_DUCKDB_PATH = os.environ.get("ANALYSIS_DUCKDB_PATH", "data/market.duckdb")
# 因子文件默认目录（与 v2 共用）
DEFAULT_FACTORS_DIR = "data_cache/ml_data/factors"


# ── 股票代码转换 ──────────────────────────────────────────────────────────────


def jq_to_duckdb(jq_code: str) -> str:
    """聚宽格式 → DuckDB 格式。600000.XSHG → sh600000"""
    if not jq_code or "." not in jq_code:
        return jq_code
    code, exchange = jq_code.split(".", 1)
    mapping = {"XSHG": "sh", "XSHE": "sz", "XBSE": "bj"}
    prefix = mapping.get(exchange.upper(), "")
    return f"{prefix}{code}" if prefix else jq_code


def duckdb_to_jq(db_code: str) -> str:
    """DuckDB 格式 → 聚宽格式。sh600000 → 600000.XSHG"""
    if db_code.startswith("sh"):
        return f"{db_code[2:]}.XSHG"
    if db_code.startswith("sz"):
        return f"{db_code[2:]}.XSHE"
    if db_code.startswith("bj"):
        return f"{db_code[2:]}.XBSE"
    return db_code


# ── DuckDB 行情读取 ───────────────────────────────────────────────────────────


def load_market_from_duckdb(
    start_date: str,
    end_date: str,
    duckdb_path: str = DEFAULT_DUCKDB_PATH,
) -> pd.DataFrame:
    """从 DuckDB 读取指定日期范围的行情数据。

    返回列：trade_date, instrument(聚宽格式), name,
            open, high, low, close, volume, amount, turnover,
            is_st, is_suspended, is_limit_up, is_limit_down
    """
    import duckdb

    logger.info("从 DuckDB 读取行情：%s ~ %s", start_date, end_date)
    conn = duckdb.connect(duckdb_path, read_only=True)
    try:
        query = """
            SELECT date, symbol, name,
                   open, high, low, close,
                   volume, amount, turnover
            FROM daily_data
            WHERE date >= ? AND date <= ?
            ORDER BY date, symbol
        """
        df = conn.execute(query, [start_date, end_date]).df()
    finally:
        conn.close()

    if df.empty:
        logger.warning("DuckDB 查询结果为空：%s ~ %s", start_date, end_date)
        return pd.DataFrame()

    logger.info(
        "DuckDB 行情加载完成：%d 行，%d 个交易日，%d 支股票",
        len(df),
        df["date"].nunique(),
        df["symbol"].nunique(),
    )

    # 列名标准化
    df = df.rename(columns={"date": "trade_date"})
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # instrument 转为聚宽格式（与因子文件对齐）
    df["instrument"] = df["symbol"].apply(duckdb_to_jq)

    # ── 可交易性字段 ──────────────────────────────────────────────────────────

    # is_st：名称包含 ST（含 *ST、ST、退市整理等）
    df["is_st"] = df["name"].str.contains(r"ST|退市", na=False, regex=True).astype(int)

    # is_suspended：成交量为 0 或收盘价为 0
    df["is_suspended"] = (
        (df["volume"].fillna(0) == 0) | (df["close"].fillna(0) == 0)
    ).astype(int)

    # is_limit_up：收盘 == 最高（且未停牌）
    df["is_limit_up"] = (
        (df["close"] == df["high"])
        & (df["high"] > df["open"])
        & (df["is_suspended"] == 0)
    ).astype(int)

    # is_limit_down：收盘 == 最低（且未停牌）
    df["is_limit_down"] = (
        (df["close"] == df["low"])
        & (df["low"] < df["open"])
        & (df["is_suspended"] == 0)
    ).astype(int)

    # risk_flag：ST 或 停牌 或 涨跌停
    df["risk_flag"] = (
        (df["is_st"] == 1)
        | (df["is_suspended"] == 1)
        | (df["is_limit_up"] == 1)
        | (df["is_limit_down"] == 1)
    ).astype(int)

    # ── 未来收益（T+1 收盘收益率）────────────────────────────────────────────
    df = df.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
    df["future_return_1d"] = df.groupby("instrument")["close"].transform(
        lambda s: s.shift(-1) / s - 1
    )

    # 过滤异常收益（停牌日 pchg 可能为 0 或极端值）
    df.loc[df["is_suspended"] == 1, "future_return_1d"] = np.nan
    df.loc[df["future_return_1d"].abs() > 0.5, "future_return_1d"] = np.nan

    return df.sort_values(["trade_date", "instrument"]).reset_index(drop=True)


# ── 因子文件读取 ──────────────────────────────────────────────────────────────


def load_factors_for_date(
    trade_date: str,
    factors_dir: str = DEFAULT_FACTORS_DIR,
) -> pd.DataFrame | None:
    """读取单日因子文件（parquet 或 csv）。

    返回 DataFrame，index 或第一列为聚宽格式股票代码。
    """
    date_str = pd.Timestamp(trade_date).strftime("%Y%m%d")
    year = date_str[:4]
    base = Path(factors_dir)

    # 尝试多种路径格式
    candidates = [
        base / year / f"factors_{date_str}.parquet",
        base / f"factors_{date_str}.parquet",
        base / year / f"factors_{date_str}_all.csv",
        base / f"factors_{date_str}_all.csv",
    ]

    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            try:
                if path.suffix == ".parquet":
                    df = pd.read_parquet(path)
                else:
                    df = pd.read_csv(path, low_memory=False)
                    if "Unnamed: 0" in df.columns:
                        df = df.rename(columns={"Unnamed: 0": "instrument"})
                    if df.columns[0] != "instrument":
                        df = df.rename(columns={df.columns[0]: "instrument"})

                # 确保 instrument 列存在
                if df.index.name and df.index.name != "instrument":
                    df = df.reset_index()
                if "instrument" not in df.columns and df.index.name == "instrument":
                    df = df.reset_index()

                logger.debug("因子文件加载：%s，shape=%s", path.name, df.shape)
                return df
            except Exception as e:
                logger.warning("因子文件读取失败 %s：%s", path, e)

    logger.debug("未找到 %s 的因子文件", trade_date)
    return None


def load_factors_range(
    start_date: str,
    end_date: str,
    factors_dir: str = DEFAULT_FACTORS_DIR,
    trading_dates: list | None = None,
) -> pd.DataFrame:
    """批量读取日期范围内的因子文件并合并。"""
    if trading_dates is None:
        # 生成日期序列（只取工作日）
        dates = pd.bdate_range(start_date, end_date)
    else:
        dates = pd.to_datetime(trading_dates)

    dfs = []
    loaded, skipped = 0, 0
    for date in dates:
        date_str = date.strftime("%Y-%m-%d")
        df = load_factors_for_date(date_str, factors_dir)
        if df is not None:
            df["trade_date"] = pd.Timestamp(date_str)
            dfs.append(df)
            loaded += 1
        else:
            skipped += 1

    if not dfs:
        logger.warning("未找到任何因子文件：%s ~ %s", start_date, end_date)
        return pd.DataFrame()

    result = pd.concat(dfs, ignore_index=True)
    logger.info(
        "因子文件加载完成：%d 天有数据，%d 天无文件，合并 shape=%s",
        loaded,
        skipped,
        result.shape,
    )
    return result


# ── 合并行情 + 因子 ───────────────────────────────────────────────────────────


def build_daily_panel(
    start_date: str,
    end_date: str,
    duckdb_path: str = DEFAULT_DUCKDB_PATH,
    factors_dir: str = DEFAULT_FACTORS_DIR,
    min_factor_coverage: float = 0.3,
) -> pd.DataFrame:
    """构建天级研究面板：DuckDB 行情 + OSS 因子。

    参数
    ----
    start_date, end_date : str
        日期范围，格式 "YYYY-MM-DD"。
    duckdb_path : str
        DuckDB 数据库路径。
    factors_dir : str
        因子文件目录（与 v2 共用 data/factors/）。
    min_factor_coverage : float
        因子列最低非空率，低于此值的因子列被丢弃，默认 0.3。

    返回
    ----
    pd.DataFrame
        标准化天级面板，含：
        trade_date, instrument, name,
        open, high, low, close, volume, amount, turnover,
        is_st, is_suspended, is_limit_up, is_limit_down, risk_flag,
        future_return_1d,
        [因子列...]
    """
    # 1. 读取行情
    market_df = load_market_from_duckdb(start_date, end_date, duckdb_path)
    if market_df.empty:
        raise ValueError(f"DuckDB 无数据：{start_date} ~ {end_date}")

    trading_dates = sorted(market_df["trade_date"].unique())
    logger.info("行情交易日数：%d", len(trading_dates))

    # 2. 读取因子
    factor_df = load_factors_range(
        start_date,
        end_date,
        factors_dir,
        trading_dates=[d.strftime("%Y-%m-%d") for d in trading_dates],
    )

    if factor_df.empty:
        logger.warning("无因子数据，仅返回行情面板")
        return market_df

    # 3. 确保 instrument 列格式一致（聚宽格式）
    if "instrument" not in factor_df.columns:
        # 尝试找第一个非 trade_date 的列作为 instrument
        non_date_cols = [c for c in factor_df.columns if c != "trade_date"]
        if non_date_cols:
            factor_df = factor_df.rename(columns={non_date_cols[0]: "instrument"})

    # 4. 合并
    factor_cols = [
        c for c in factor_df.columns if c not in ("instrument", "trade_date", "date")
    ]
    merge_cols = ["trade_date", "instrument"]

    panel = market_df.merge(
        factor_df[merge_cols + factor_cols],
        on=merge_cols,
        how="left",
    )

    # 5. 过滤低覆盖率因子列
    if factor_cols:
        coverage = panel[factor_cols].notna().mean()
        good_cols = coverage[coverage >= min_factor_coverage].index.tolist()
        dropped = len(factor_cols) - len(good_cols)
        if dropped > 0:
            logger.info(
                "丢弃低覆盖率因子列：%d 列（覆盖率 < %.0f%%）",
                dropped,
                min_factor_coverage * 100,
            )
        factor_cols = good_cols

    logger.info(
        "天级面板构建完成：shape=%s，交易日=%d，股票=%d，因子列=%d",
        panel.shape,
        panel["trade_date"].nunique(),
        panel["instrument"].nunique(),
        len(factor_cols),
    )

    return panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)


# ── 仅从 DuckDB 构建面板（无因子，用于纯行情回测）────────────────────────────


def build_market_only_panel(
    start_date: str,
    end_date: str,
    duckdb_path: str = DEFAULT_DUCKDB_PATH,
) -> pd.DataFrame:
    """仅从 DuckDB 构建行情面板（不需要因子文件）。"""
    return load_market_from_duckdb(start_date, end_date, duckdb_path)
