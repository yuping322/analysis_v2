from __future__ import annotations

from pathlib import Path

import warnings

"""输入/输出数据归一化

提供三个核心函数：

- normalize_ohlcv() — 加载 OHLCV 后强制归一化
- normalize_output() — 写入 parquet 前统一格式
- resolve_trading_dates() — DuckDB 查实际交易日

横截面归一化（long format）：
- normalize_factors_cross_sectional() — 长表 (date, symbol, factor*) 按日期分组归一化
- normalize_panel_cross_sectional()     — wide panel (date x symbol) 按日期归一化

注意：宽面板（date × symbol）的纯函数算子在
``analysis_v2.factors.expression.cross_sectional_ops`` (cs_rank / cs_zscore / cs_mean / ...)
此处 long-format 实现不复用 wide-format 算子，因为数据布局不同；
如需在 expression 引擎中做横截面操作，请直接使用 cross_sectional_ops 的纯函数。
"""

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
    warnings.warn(
        "normalize_output is deprecated. Use normalize_for_storage() from core.store.normalize instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    """写入 parquet 前统一格式。精简版：跳过不必要的 copy 和类型转换。

    Parameters
    ----------
    df : pd.DataFrame
        要写入的因子 DataFrame。

    Returns
    -------
    pd.DataFrame
        归一化后的 DataFrame。
    """
    if df.empty:
        return df

    result = df

    # 列去重（惰性检查，多数场景无重复列）
    if result.columns.duplicated().any():
        dupes = result.columns[result.columns.duplicated()].tolist()
        logger.warning("Duplicate columns dropped (keeping last): %s", dupes)
        result = result.loc[:, ~result.columns.duplicated(keep="last")]

    # 列顺序 [date, symbol] + sorted(factor_cols)
    id_cols = ["date", "symbol"]
    factor_cols = sorted([c for c in result.columns if c not in id_cols], key=str.lower)
    ordered = [c for c in (id_cols + factor_cols) if c in result.columns]
    if list(result.columns) != ordered:
        result = result[ordered]

    # 条件类型转换：只在类型不匹配时转换
    # 需要修改时确保 result 拥有数据所有权，避免 SettingWithCopyWarning
    _needs_mod = False
    for col in id_cols:
        if col in result.columns and not pd.api.types.is_string_dtype(result[col]):
            _needs_mod = True
            break
    if not _needs_mod:
        for col in factor_cols:
            if col not in result.columns or col.startswith("raw_"):
                continue
            if not pd.api.types.is_numeric_dtype(result[col]):
                _needs_mod = True
                break
    if _needs_mod:
        result = result.copy()

    for col in id_cols:
        if col in result.columns and not pd.api.types.is_string_dtype(result[col]):
            result[col] = result[col].astype(str)
    for col in factor_cols:
        if col not in result.columns or col.startswith("raw_"):
            continue
        if not pd.api.types.is_numeric_dtype(result[col]):
            try:
                result[col] = pd.to_numeric(result[col], errors="coerce")
            except (ValueError, TypeError):
                logger.warning(
                    f"Column '{col}' could not be converted to numeric, skipping"
                )

    # 全空列过滤：isnull().all() 比 dropna(axis=1) 快（不创建中间 DF）
    null_cols = result.columns[result.isnull().all(axis=0)]
    if len(null_cols) > 0:
        result = result.drop(columns=null_cols)

    return result


def normalize_factors_cross_sectional(
    df: pd.DataFrame,
    method: str = "zscore",
) -> pd.DataFrame:
    """横截面因子归一化 — 按日期逐因子做截面变换。

    对非 raw_* 因子列，每个交易日内跨股票做：
      - zscore: (x - mean) / std，若 std<1e-8 则整列置 0
      - rank:   百分位排名，映射到 (0, 1]，所有值相同时置 0.5

    Parameters
    ----------
    df : pd.DataFrame
        因子数据，必须包含 date, symbol 列。
    method : str
        "zscore" | "rank" | "none"

    Returns
    -------
    pd.DataFrame
        归一化后的因子数据。
    """
    if method == "none" or df.empty:
        return df

    result = df.copy()
    id_cols = {"date", "symbol"}
    factor_cols = [c for c in result.columns if c not in id_cols]

    for col in factor_cols:
        if col.startswith("raw_"):
            continue

        s = result[col]
        if not np.issubdtype(s.dtype, np.number):
            continue

        if s.isna().all():
            continue

        # detect constant/dummy columns (requires ≥2 distinct non-null values)
        non_null = s.dropna()
        unique_vals = non_null.unique()
        if len(non_null) <= 1 or len(unique_vals) <= 1:
            continue

        if method == "zscore":
            grouped = result.groupby("date", group_keys=False)[col]
            mean = grouped.transform("mean")
            std = grouped.transform("std", ddof=0)

            with np.errstate(divide="ignore", invalid="ignore"):
                normalized = np.where(std.abs() > 1e-8, (s - mean) / std, 0.0)

            result[col] = normalized

        elif method == "rank":
            grouped = result.groupby("date", group_keys=False)[col]

            def _rank_group(g: pd.Series) -> pd.Series:
                n = g.dropna().shape[0]
                if n <= 1:
                    return pd.Series(0.5, index=g.index)
                ranks = g.rank(method="average", na_option="keep")
                return (ranks - 1) / (n - 1)

            result[col] = grouped.transform(_rank_group)

    logger.info(
        "Cross-sectional %s applied to %d factor columns", method, len(factor_cols)
    )
    return result


def resolve_trading_dates(
    data_dir: str,
    start: str,
    end: str,
) -> list[str]:
    """获取实际交易日列表（仅工作日，去重）。

    优先使用 DataSourceContext 中数据源的交易日历（内存缓存），
    不可用时回退到 DuckDB 扫描 parquet 文件。

    交易日历可能包含周末（SessionDataSource 缓存聚合导致），
    这里始终过滤周六/周日 + 去重，保证返回纯工作日。

    Parameters
    ----------
    data_dir : str
        Parquet 数据目录路径（DuckDB 回退时使用）。
    start : str
        起始日期 "YYYY-MM-DD"。
    end : str
        结束日期 "YYYY-MM-DD"。

    Returns
    -------
    list[str]
        排序后的工作日列表。
    """
    from ..data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is not None:
        try:
            cal = ds.get_trading_calendar(start_date=start, end_date=end)
            if cal is not None and len(cal) > 0:
                filtered = _filter_weekdays_unique(cal)
                if filtered:
                    return filtered
        except Exception:
            pass

    import duckdb

    sd_root = Path(data_dir) / "daily" / "stock_daily"
    parq_files = sorted(
        str(p) for p in sd_root.rglob("*.parquet") if not p.name.endswith(".tmp")
    )
    if not parq_files:
        return []

    con = duckdb.connect(":memory:")
    try:
        result = con.execute(
            """
            SELECT DISTINCT CAST(date AS VARCHAR)[:10] AS d
            FROM read_parquet(?, union_by_name=true, hive_partitioning=true)
            WHERE CAST(date AS VARCHAR)[:10] BETWEEN ? AND ?
            ORDER BY d
            """,
            [parq_files, start, end],
        ).fetchall()
        return _filter_weekdays_unique([row[0] for row in result])
    finally:
        con.close()


def _filter_weekdays_unique(dates) -> list[str]:
    """Filter out weekends (Sat/Sun) and deduplicate, preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for d in dates:
        try:
            ts = pd.Timestamp(d.date() if hasattr(d, "date") else d)
        except Exception:
            continue
        if ts.weekday() < 5:
            date_str = str(ts.date())
            if date_str not in seen:
                seen.add(date_str)
                result.append(date_str)
    return result


def normalize_panel_cross_sectional(
    panel: pd.DataFrame,
    method: str = "zscore",
) -> pd.DataFrame:
    """对面板格式的因子做每日截面归一化。

    Parameters
    ----------
    panel : pd.DataFrame
        面板数据，index=Date, columns=Symbols。
    method : str
        "zscore" | "rank"

    Returns
    -------
    pd.DataFrame
        同规格面板，每行(row)跨列(columns)归一化。
    """
    if method == "none" or panel.empty:
        return panel

    result = panel.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "zscore":
            mean = result.mean(axis=1)
            std = result.std(axis=1, ddof=0)
            safe_std = std.replace(0, np.nan)
            result = result.sub(mean, axis=0).div(safe_std, axis=0)
        elif method == "rank":
            ranks = result.rank(axis=1, method="average", na_option="keep")
            n = ranks.notna().sum(axis=1)
            result = pd.DataFrame(
                np.where(
                    n.values[:, None] > 1,
                    (ranks - 1).div(n - 1, axis=0),
                    0.5,
                ),
                index=result.index,
                columns=result.columns,
            )

    logger.debug("Panel cross-sectional %s applied", method)
    return result
