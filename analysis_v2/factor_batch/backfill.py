"""慢变因子自动回填 — 跨日期前向传播。

季报/年报驱动型因子在报告发布前为空值。本模块在管线末尾自动执行：
  1. 合并所有日期的 parquet 为一个 DataFrame
  2. 按 symbol + date 排序，对每个因子列做 groupby(symbol).ffill()
  3. 按日期切片写回各 parquet 文件

注意：仅做 ffill，不做 bfill，避免用未来财报值回填历史空白。
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA

from ..core.store.normalize import normalize_for_storage
from ..core.store.parquet import write_atomic_parquet
from .config import (
    BACKFILL_CATEGORIES as _BACKFILL_CATEGORIES,
)
from .config import (
    get_file_group_for_category,
)

logger = logging.getLogger(__name__)


def backfill_slow_factors(
    dates: list[str],
    output_dir: str,
    categories: set[str] | None = None,
) -> None:
    """对慢变因子执行跨日期值传播。

    以文件组为单位处理（同一 parquet 文件内的所有因子列一起回填）。

    Parameters
    ----------
    dates : list[str]
        要处理的日期列表。
    output_dir : str
        因子缓存根目录（如 data_cache/factors）。
    categories : set[str] | None
        要回填的分类，None 使用默认集合。
    """
    if categories is None:
        categories = _BACKFILL_CATEGORIES

    if not categories:
        return

    groups: dict[str, list[str]] = {}
    for cat in categories:
        fg = get_file_group_for_category(cat)
        groups.setdefault(fg, []).append(cat)

    logger.info(
        "Backfill: %d categories in %d file groups: %s",
        len(categories),
        len(groups),
        {fg: cats for fg, cats in groups.items()},
    )

    for fg_name in sorted(groups):
        _ffill_bfill_file_group(dates, output_dir, fg_name)


def _ffill_bfill_file_group(
    dates: list[str],
    output_dir: str,
    fg_name: str,
) -> None:
    """对一个文件组的所有日期 parquet 做 ffill。

    步骤：
    1. 读取所有日期 parquet → concat
    2. sort by (symbol, date)
    3. 每个因子列 groupby(symbol).transform(ffill)
    4. 按日期切片写回

    注意：仅做 ffill，不做 bfill，避免未来函数。
    """
    file_name = (
        f"factors_{fg_name}.parquet" if fg_name != "factors" else "factors.parquet"
    )

    dfs: list[pd.DataFrame] = []
    read_dates: list[str] = []
    for date in dates:
        path = os.path.join(output_dir, date[:4], date, file_name)
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_parquet(path)
            if df.empty:
                continue
            dfs.append(df)
            read_dates.append(date)
        except Exception:
            logger.warning("Backfill: failed to read %s", path)
            continue

    if len(dfs) <= 1:
        return

    combined = pd.concat([d for d in dfs if not d.empty], ignore_index=True)
    combined = combined.drop_duplicates(subset=["symbol", "date"], keep="last")
    if combined.empty:
        return

    factor_cols = [c for c in combined.columns if c not in ("date", "symbol")]
    if not factor_cols:
        return

    n_before = combined[factor_cols].isna().sum().sum()

    combined = combined.sort_values(["symbol", "date"])

    for col in factor_cols:
        combined[col] = combined.groupby("symbol")[col].transform(
            lambda x: x.ffill()
        )

    n_after = combined[factor_cols].isna().sum().sum()
    n_filled = n_before - n_after
    if n_filled > 0:
        logger.info(
            "Backfill [%s]: filled %d NaN values, %d remaining",
            fg_name,
            n_filled,
            n_after,
        )
    else:
        logger.debug(
            "Backfill [%s]: no NaN to fill (all %d values already present)",
            fg_name,
            n_before,
        )

    for date in sorted(read_dates):
        day = combined[combined["date"].astype(str) == date].copy()
        if day.empty:
            continue
        day = normalize_for_storage(
            day,
            schema=FACTOR_BASE_SCHEMA,
            primary_key=["symbol", "date"],
            preserve_extra=True,
        )
        path = os.path.join(output_dir, date[:4], date, file_name)
        write_atomic_parquet(day, path, schema=FACTOR_BASE_SCHEMA)
