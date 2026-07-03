"""存储层数据归一化与兼容处理。

提供两个核心函数：
- normalize_for_storage(): 写入前归一化，保证写入 parquet 的数据格式一致
- compat_after_read(): 读取后兼容处理，处理不同源/历史数据的格式差异
"""

from __future__ import annotations

import contextlib
import logging

import numpy as np
import pandas as pd

from ..field_mapping import normalize_symbol as _norm_symbol

logger = logging.getLogger(__name__)

_DATE_COLUMN_NAMES: set[str] = {
    "date",
    "trade_date",
    "report_date",
    "announce_date",
    "release_date",
    "survey_date",
    "fetch_date",
    "effective_date",
    "ex_date",
    "include_date",
    "list_date",
    "delist_date",
    "ipo_date",
    "end_date",
    "start_date",
    "listing_date",
    "change_date",
    "pub_date",
    "q_date",
    "record_date",
    "disclosure_date",
    "actual_date",
    "resume_date",
}

# 字段别名映射：不同 adapter 对同一概念的不同命名 → 统一为 canonical 名称。
# 本映射在列名小写化后、schema 对齐前执行，对 ALL 写入路径生效。
# 注意：不要在此添加表特定的映射（如 first_limit_time → first_time），
# 表特定映射应在各自的 adapter 或 normalizers.py 中处理。
_FIELD_ALIASES: dict[str, str] = {
    # Tushare 通用列名
    "ts_code": "symbol",
    "trade_date": "date",
    "sec_code": "symbol",
    # 量价别名
    "vol": "volume",
    "pct_chg": "change_pct",
    "prev_close": "pre_close",
    "turnover": "turnover_rate",
    # 机构持仓
    "hold_shares": "holding_shares",
    "hold_ratio": "holding_ratio",
    # 资金流
    "net_inflow_super": "super_large_net_inflow",
    "net_inflow_large": "large_net_inflow",
    "net_inflow_medium": "medium_net_inflow",
    "net_inflow_small": "small_net_inflow",
}

_SYMBOL_COLUMN_NAMES: set[str] = {
    "symbol",
    "code",
    "ts_code",
    "stock_code",
    "sec_code",
}

_DATE_VALID_RATIO = 0.3
_NUMERIC_COERCE_RATIO = 0.8

_TYPE_TO_PD: dict[str, str] = {
    "string": "string",
    "str": "string",
    "float64": "float64",
    "float32": "float32",
    "int64": "Int64",
    "int32": "Int32",
    "bool": "boolean",
    "date": "datetime64[ns]",
    "datetime": "datetime64[ns]",
    "timestamp": "datetime64[ns]",
}


def normalize_for_storage(
    df: pd.DataFrame,
    schema: dict[str, str] | None = None,
    primary_key: list[str] | str | None = None,
    preserve_extra: bool = False,
) -> pd.DataFrame:
    """写入前归一化：保证写入 parquet 的数据格式一致。

    处理步骤：
    1. 清理索引残留 (__index_level_0__)
    2. 列名小写化、去首尾空格
    2b. 字段别名统一（不同 adapter 命名差异 → canonical 名称）
    3. symbol 列标准化
    4. 日期列检测并转为 datetime
    5. 按 schema 补全缺失列 + 类型转换
    6. inf/-inf -> NaN
    7. 列排布：主键列优先，其余按 schema 顺序
    7b. 当 preserve_extra=True 时保留 schema 外列，追加在末尾
    8. 按主键去重

    Args:
        df: 待写入的 DataFrame
        schema: {column_name: type_string}
        primary_key: 主键列名
        preserve_extra: 当 schema 提供时是否保留不在 schema 中的额外列（因子数据用）

    Returns:
        归一化后的 DataFrame
    """
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    # 1. 清理索引残留
    result = _drop_index_artifacts(result)
    result = result.reset_index(drop=True)

    # 2. 列名小写化 + 去首尾空格
    result.columns = result.columns.str.lower().str.strip()

    # 2a. 去重小写化后重复的列名（如 talib_AD / talib_ad、VOL5 / vol5），保留首个
    if result.columns.duplicated().any():
        _dupes = result.columns[result.columns.duplicated()].unique().tolist()
        logger.warning(
            "Dropping %d duplicate column(s) after lowercasing: %s",
            len(_dupes), _dupes[:5],
        )
        result = result.loc[:, ~result.columns.duplicated(keep="first")]

    # 2b. 字段别名统一：不同 adapter 的命名差异 → canonical 名称
    for src, tgt in _FIELD_ALIASES.items():
        if src in result.columns and tgt not in result.columns:
            result = result.rename(columns={src: tgt})

    # 2c. 如果 preserve_extra，在 schema 对齐前备份额外列
    _extra_cols_map: dict[str, pd.Series] = {}
    if schema is not None and preserve_extra:
        for col in result.columns:
            if col not in schema:
                _extra_cols_map[col] = result[col].copy()

    # 3. symbol 列标准化
    result = _normalize_symbol_column(result)

    # 4. 日期列检测并转换
    result = _normalize_date_columns(result)

    # 5. schema 对齐
    if schema is not None:
        result = _align_to_schema(result, schema, preserve_extra=preserve_extra)
    else:
        result = _basic_numeric_coerce(result)

    # 5b. 恢复 extra 列 + 类型强制（preserve_extra 时）
    if _extra_cols_map:
        for col_name, col_data in _extra_cols_map.items():
            if col_name not in result.columns:
                result[col_name] = col_data.copy()
        # 类型强制：int/bool→float64, object→numeric coerce
        for col_name in list(_extra_cols_map.keys()):
            if col_name not in result.columns:
                continue
            if pd.api.types.is_object_dtype(result[col_name]):
                with contextlib.suppress(Exception):
                    numeric = pd.to_numeric(result[col_name], errors='coerce')
                    nnr = numeric.notna().sum() / max(len(result), 1)
                    if nnr > _NUMERIC_COERCE_RATIO:
                        result[col_name] = numeric.astype('float64')
            elif pd.api.types.is_integer_dtype(result[col_name]):
                result[col_name] = result[col_name].astype('float64')
            elif pd.api.types.is_bool_dtype(result[col_name]):
                result[col_name] = result[col_name].astype('float64')

    # 6. 数据质量校验
    result = _validate_data_quality(result, schema)

    # 7. inf/-inf -> NaN
    result = _replace_inf_with_nan(result)

    # 8. 列排序
    pk_list = _resolve_pk(primary_key)
    if _extra_cols_map:
        pk_present = [c for c in pk_list if c in result.columns]
        schema_cols_present = [c for c in (schema or {}) if c in result.columns]
        extra_sorted = sorted(c for c in result.columns if c not in pk_present and c not in schema_cols_present)
        result = result[pk_present + schema_cols_present + extra_sorted]
    else:
        result = _order_columns(result, schema, pk_list)

    # 9. 主键去重
    if pk_list:
        pk_present = [c for c in pk_list if c in result.columns]
        if pk_present:
            result = result.drop_duplicates(subset=pk_present, keep="last")

    return result


def compat_after_read(
    df: pd.DataFrame,
    schema: dict[str, str] | None = None,
    primary_key: list[str] | str | None = None,
) -> pd.DataFrame:
    """读取后兼容处理：处理不同源/历史数据的格式差异。

    处理步骤：
    1. 清理索引残留
    2. 列名小写化
    2b. 字段别名统一（不同数据源别名 → canonical，含 union 共存合并）
    3. symbol 列标准化
    4. 日期列归一化
    5. int->float 兼容（按 schema 还原类型）
    6. 补全缺失列
    7. inf -> NaN
    8. 列排序 + 主键去重

    Args:
        df: 读取到的 DataFrame（来自 DuckDB 或 pandas）
        schema: 表 schema
        primary_key: 主键列名

    Returns:
        兼容处理后的 DataFrame
    """
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    # 1. 清理索引残留
    result = _drop_index_artifacts(result)

    # 2. 列名小写化
    result.columns = result.columns.str.lower().str.strip()

    # 2a. 去重小写化后重复的列名，保留首个
    if result.columns.duplicated().any():
        result = result.loc[:, ~result.columns.duplicated(keep="first")]

    # 2b. 不同数据源列别名 → canonical（额外处理 union_by_name 的列共存）
    for src, tgt in _FIELD_ALIASES.items():
        if src not in result.columns:
            continue
        if tgt in result.columns:
            # 两个列都存在：合并（src 填补 tgt 的空缺）
            result[tgt] = result[tgt].fillna(result[src])
        else:
            result = result.rename(columns={src: tgt})
        result = result.drop(columns=[src], errors="ignore")

    # 3. symbol 列标准化
    result = _normalize_symbol_column(result)

    # 4. 日期列归一化
    result = _normalize_date_columns(result)

    # 5. 类型兼容：int->float 还原
    if schema is not None:
        result = _restore_schema_types(result, schema)

    # 6. 补全缺失的 schema 列
    if schema is not None:
        for col in schema:
            if col not in result.columns:
                result[col] = pd.NA

    # 7. inf -> NaN
    result = _replace_inf_with_nan(result)

    # 8. 列排序 + 去重
    pk_list = _resolve_pk(primary_key)
    result = _order_columns(result, schema, pk_list)
    if pk_list:
        pk_present = [c for c in pk_list if c in result.columns]
        if pk_present:
            result = result.drop_duplicates(subset=pk_present, keep="last")

    return result


# ── 内部辅助函数 ──────────────────────────────────────────────────────


def _drop_index_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = [c for c in df.columns if c.startswith("__index_level_0")]
    if cols_to_drop:
        return df.drop(columns=cols_to_drop)
    return df


def _normalize_symbol_column(df: pd.DataFrame) -> pd.DataFrame:
    for col in _SYMBOL_COLUMN_NAMES:
        if col not in df.columns:
            continue
        if not (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])):
            df[col] = df[col].astype(str)
        with contextlib.suppress(Exception):
            df[col] = df[col].apply(
                lambda x: _norm_symbol(x) if isinstance(x, str) else x
            )
            df[col] = df[col].str.lower()
        break
    return df


def _normalize_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """检测日期列并转为 datetime64[ns]（按列名而非内容判断）。"""
    for col in df.columns:
        col_lower = col.lower()
        if col_lower not in _DATE_COLUMN_NAMES:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        with contextlib.suppress(Exception):
            converted = pd.to_datetime(df[col], errors="coerce")
            valid_ratio = converted.notna().sum() / max(len(df), 1)
            if valid_ratio > _DATE_VALID_RATIO:
                df[col] = converted
    return df


def _align_to_schema(
    df: pd.DataFrame,
    schema: dict[str, str],
    preserve_extra: bool = False,
) -> pd.DataFrame:
    """按 schema 补全缺失列 + 类型转换。

    Args:
        preserve_extra: 为 True 时不删除 schema 外的列，保留在原 DataFrame 中。
    """
    # 补全缺失列
    for col in schema:
        if col not in df.columns:
            df[col] = pd.NA

    # 类型转换
    for col, dtype_str in schema.items():
        if col not in df.columns:
            continue
        df[col] = _cast_column(df[col], dtype_str)

    # preserve_extra 模式下不删除额外列
    if preserve_extra:
        return df

    # 仅保留 schema 列
    valid = [c for c in schema if c in df.columns]
    return df[valid]


def _cast_column(series: pd.Series, target_type: str) -> pd.Series:
    """将 Series 转为目标类型。"""
    with contextlib.suppress(ValueError, TypeError):
        if target_type in ("date", "datetime", "timestamp"):
            return pd.to_datetime(series, errors="coerce")
        if target_type == "string":
            return series.where(series.notna(), pd.NA).astype("string")
        if target_type in ("float64", "float32"):
            return pd.to_numeric(series, errors="coerce").astype(
                "float64" if target_type == "float64" else "float32"
            )
        if target_type in ("int64", "int32"):
            return pd.to_numeric(series, errors="coerce").astype(
                "Int64" if target_type == "int64" else "Int32"
            )
        if target_type == "bool":
            return series.astype("boolean")
    return series


def _basic_numeric_coerce(df: pd.DataFrame) -> pd.DataFrame:
    """无 schema 时的基础清理：尝试将 object 列转为数值。"""
    for col in df.columns:
        if df[col].dtype == object:
            with contextlib.suppress(Exception):
                numeric = pd.to_numeric(df[col], errors="coerce")
                non_null_ratio = numeric.notna().sum() / max(len(df), 1)
                if non_null_ratio > _NUMERIC_COERCE_RATIO:
                    df[col] = numeric
    return df


def _restore_schema_types(df: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
    """读取后类型修复：DuckDB 可能将含 NaN 的 int 列返回为 float。"""
    for col, dtype_str in schema.items():
        if col not in df.columns:
            continue
        if dtype_str in ("int64", "int32"):
            current = df[col].dtype
            if pd.api.types.is_float_dtype(current):
                target = "Int64" if dtype_str == "int64" else "Int32"
                with contextlib.suppress(ValueError, TypeError):
                    df[col] = df[col].astype(target)
        elif dtype_str in ("float64", "float32"):
            current = df[col].dtype
            if not pd.api.types.is_float_dtype(current):
                with contextlib.suppress(ValueError, TypeError):
                    target = "float64" if dtype_str == "float64" else "float32"
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(target)
    return df


def _validate_data_quality(
    df: pd.DataFrame, schema: dict[str, str] | None
) -> pd.DataFrame:
    """数据质量校验：OHLC 一致性 + 业务规则告警（仅警告，不阻断）。"""
    if df is None or df.empty:
        return df

    min_ratio_warn = 0.5

    # --- OHLC 一致性 ---
    has_ohlc = all(c in df.columns for c in ["open", "high", "low", "close"])
    if has_ohlc:
        h = df["high"].astype(float)
        lv = df["low"].astype(float)
        c = df["close"].astype(float)
        bad_high_low = (h < lv).sum()
        bad_high_close = (h < c).sum()
        bad_close_low = (c < lv).sum()
        bad_price = (c <= 0).sum()

        if bad_high_low > 0:
            logger.warning("数据质量: %s 行 high < low", bad_high_low)
        if bad_high_close > 0:
            logger.warning("数据质量: %s 行 high < close", bad_high_close)
        if bad_close_low > 0:
            logger.warning("数据质量: %s 行 close < low", bad_close_low)
        if bad_price > 0:
            logger.warning("数据质量: %s 行 close <= 0", bad_price)

    # --- volume 零值检查 ---
    if "volume" in df.columns:
        zero_vol = (df["volume"].astype(float) == 0).sum()
        if zero_vol > 0 and zero_vol > len(df) * min_ratio_warn:
            logger.warning("数据质量: %s/%s 行 volume=0", zero_vol, len(df))

    # --- 估值业务规则 ---
    if schema:
        for col in ("pe_ratio", "pb_ratio", "ps_ratio"):
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                valid = (vals > 0) & (vals < 0.5) | (vals > 500)
                suspicious = valid.sum()
                if suspicious > len(df) * min_ratio_warn:
                    logger.warning(
                        "数据质量: %s 中 %s/%s 行值异常",
                        col,
                        suspicious,
                        len(df),
                    )
        for col in ("roe", "roa"):
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                suspicious = (vals.abs() > 2).sum()
                if suspicious > len(df) * min_ratio_warn:
                    logger.warning(
                        "数据质量: %s 中 %s/%s 行 |值|>200%%",
                        col,
                        suspicious,
                        len(df),
                    )

    # --- 单位乘数一致性检测（amount/元, market_cap/元, volume/股） ---
    if "amount" in df.columns:
        bad_amount = (df["amount"] > 0) & (df["amount"] < 1)
        if bad_amount.any():
            logger.warning(
                "Unit mismatch: %d rows have amount < 1 (possible cents/milli 元)",
                bad_amount.sum(),
            )
    if "market_cap" in df.columns:
        bad_mcap = (df["market_cap"] > 0) & (df["market_cap"] < 1e4)
        if bad_mcap.any():
            logger.warning(
                "Unit mismatch: %d rows have market_cap < 1e4 (possible 万元→元 mismatch)",
                bad_mcap.sum(),
            )
    if "volume" in df.columns:
        bad_vol = (df["volume"] > 0) & (df["volume"] < 100)
        if bad_vol.any():
            logger.warning(
                "Unit mismatch: %d rows have volume < 100 (possible 手→股 mismatch)",
                bad_vol.sum(),
            )

    return df


def _replace_inf_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    """将 inf/-inf 替换为 NaN。"""
    numeric_cols = df.select_dtypes(
        include=["float64", "float32", "Int64", "Int32"]
    ).columns
    for col in numeric_cols:
        with contextlib.suppress(Exception):
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    return df


def _resolve_pk(primary_key: list[str] | str | None) -> list[str]:
    if primary_key is None:
        return []
    if isinstance(primary_key, str):
        return [primary_key]
    return primary_key


def _order_columns(
    df: pd.DataFrame,
    schema: dict[str, str] | None,
    pk_cols: list[str],
) -> pd.DataFrame:
    """排序列：schema 顺序（或主键列优先 + 字母排序）。"""
    if schema is not None:
        schema_cols = list(schema.keys())
        present = [c for c in schema_cols if c in df.columns]
        return df[present]

    pk_present = [c for c in pk_cols if c in df.columns]
    other = sorted(c for c in df.columns if c not in pk_present)
    return df[pk_present + other]


__all__ = ["compat_after_read", "normalize_for_storage"]
