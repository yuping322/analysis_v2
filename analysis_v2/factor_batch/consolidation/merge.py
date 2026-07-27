"""Parquet 文件合并工具 — 将日期分组的因子 parquet 合并为 consolidated 格式。

作为脚本运行:
    uv run python -m analysis_v2.factor_batch.consolidation.merge \
        --factor-root data_cache/factors \
        --output-dir data_cache/factors/consolidated \
        --start-date 2024-01-01 --end-date 2024-12-31

作为模块导入:
    from analysis_v2.factor_batch.consolidation import merge_factors
    merge_factors(["--factor-root", ..., "--output-dir", ...])
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core.store.normalize import normalize_for_storage

logger = logging.getLogger(__name__)
from analysis_v2.core.schemas.factor_schemas import FACTOR_BASE_SCHEMA
from analysis_v2.core.store.parquet import write_atomic_parquet


def parse_date_from_dir(date_dir: str) -> str:
    """将日期目录名转换为 YYYYMMDD 格式。

    Args:
        date_dir: 形如 "2024-01-02" 的日期字符串。

    Returns:
        形如 "20240102" 的紧凑日期字符串。
    """
    parts = date_dir.split("-")
    return "".join(parts)


def load_factor_panel(factor_root: str, date: str) -> pd.DataFrame | None:
    """加载指定日期的因子面板。

    搜索路径: <factor_root>/<YYYY>/<date>/*.parquet
    当日期目录不存在或 parquet 全为空时返回 None。

    Args:
        factor_root: 因子数据根目录。
        date: 形如 "2024-01-02" 的日期字符串。

    Returns:
        合并后的 DataFrame，或 None（无数据）。
    """
    date_compact = parse_date_from_dir(date)
    year = date[:4]
    date_dir = Path(factor_root) / year / date

    if not date_dir.exists() or not date_dir.is_dir():
        return None

    parquet_files = sorted(date_dir.glob("*.parquet"))
    if not parquet_files:
        return None

    dfs: list[pd.DataFrame] = []
    for pf in parquet_files:
        try:
            df = pd.read_parquet(pf)
            if df.empty:
                continue
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        return None

    if len(dfs) == 1:
        return dfs[0]

    # 多 parquet 合并: 检测键列命名（symbol/date 或 Qlib 风格 instrument/trade_date）
    key_candidates = [["symbol", "date"], ["instrument", "trade_date"]]
    join_keys = next(
        (ks for ks in key_candidates if all(k in dfs[0].columns for k in ks)),
        None,
    )

    def _ensure_key_dtype(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """确保键列 dtypes 一致（symbol/instrument 转大写 str，日期统一格式）。"""
        df = df.copy()
        date_key = keys[1]
        for k in keys:
            if k in df.columns:
                if k == date_key:
                    # date dtype 不一致时 astype(str) 产生不同格式，
                    # 统一先转 datetime 再格式化为 YYYY-MM-DD
                    df[k] = pd.to_datetime(df[k], errors="coerce")
                    df[k] = df[k].dt.strftime("%Y-%m-%d")
                else:
                    df[k] = df[k].astype(str).str.upper()
        return df

    # 合并策略：按键对齐后逐列 combine——base（首个文件）优先，base 为 NaN 处
    # 用后续文件填充；键并集补齐新增 symbol，列并集保留所有因子列（含全 NaN 列）。
    # - 按键对齐（combine_first）而非按行位置（旧实现的 reindex(base.index)），
    #   避免不同文件行序不一致时把值错配到别的 symbol 上。
    # - 逐文件 combine_first 累积，避免按行 concat 造成的 N 倍瞬时内存膨胀。
    # 原实现直接 drop(columns=dup_cols) 会丢整列，导致 v3 schema 列只有
    # ~1405 列而非理论 ~1906 列。详见 docs/plans/missing_factors_root_cause_20260723.md
    can_key_align = join_keys is not None and all(
        all(k in df.columns for k in join_keys) for df in dfs
    )
    if can_key_align:
        assert join_keys is not None  # for type-checker; guarded by can_key_align
        base = None
        for raw in dfs:
            keyed = _ensure_key_dtype(raw, join_keys)
            keyed = keyed.drop_duplicates(subset=join_keys, keep="first").set_index(
                join_keys
            )
            base = keyed if base is None else base.combine_first(keyed)
        base = base.reset_index()
    else:
        # 回退：无统一键列时按列拼接（保持旧行为，位置对齐），去掉重复列名
        base = pd.concat(dfs, axis=1)
        base = base.loc[:, ~base.columns.duplicated()]

    if base.empty:
        return base

    # 保留全 NaN 列：schema-defined factors 即使当日无数据，列名仍应保留在
    # consolidated 文件中，便于下游 _scan_all_factors() 列扫发现因子名。
    # Parquet 列式压缩使全 NaN 列几乎不占空间。
    return base


def write_consolidated(
    df: pd.DataFrame,
    output_dir: str,
    year: str,
    date_str: str,
) -> str:
    """将因子面板写入 consolidated parquet。

    输出路径: <output_dir>/<year>/factors_<YYYYMMDD>.parquet
    输出包含列: instrument, trade_date, 以及所有因子列。

    Args:
        df: 因子面板 DataFrame。
        output_dir: 输出根目录。
        year: 年份字符串，如 "2024"。
        date_str: 日期字符串，如 "2024-12-01"。

    Returns:
        输出文件的完整路径。
    """
    date_compact = parse_date_from_dir(date_str)
    year_dir = Path(output_dir) / year
    year_dir.mkdir(parents=True, exist_ok=True)

    # 保留全 NaN 列：schema-defined factors 即使当日无数据，列名仍应出现在
    # consolidated 文件中，便于下游 _scan_all_factors() 列扫发现因子名。
    # Parquet 列式压缩使全 NaN 列几乎不占空间。
    out_path = year_dir / f"factors_{date_compact}.parquet"
    normalized = normalize_for_storage(
        df,
        schema=FACTOR_BASE_SCHEMA,
        primary_key=["symbol", "date"],
        preserve_extra=True,
    )
    write_atomic_parquet(normalized, out_path)
    return str(out_path.resolve())


# ══════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并因子 parquet 文件")
    parser.add_argument("--factor-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # 改为扫描实际存在的因子目录，避免 freq="B" 包含节假日
    factor_root = Path(args.factor_root)
    all_dates: list[pd.Timestamp] = []
    for year_dir in sorted(factor_root.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            if args.start_date <= date_dir.name <= args.end_date:
                all_dates.append(pd.Timestamp(date_dir.name))

    for d in all_dates:
        date_str = d.strftime("%Y-%m-%d")
        df = load_factor_panel(args.factor_root, date_str)
        if df is None:
            continue
        write_consolidated(df, args.output_dir, str(d.year), date_str)
        print(
            f"Merged: {date_str} -> {args.output_dir}/{d.year}/factors_{d.strftime('%Y%m%d')}.parquet"
        )


if __name__ == "__main__":
    main()
