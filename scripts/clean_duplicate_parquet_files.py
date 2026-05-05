#!/usr/bin/env python3
"""
Clean duplicate part_*.parquet files, keeping only the latest data.parquet per partition.
"""
import os
import shutil
from pathlib import Path
from typing import Optional

from analysis_v2.store.parquet import PartitionManager
from analysis_v2.data_fetch.schemas import get_table_schema, TABLES


def clean_partition(
    base_dir: Path,
    table_name: str,
    partition_value: Optional[str] = None,
    dry_run: bool = False,
) -> int:
    """Clean a single partition: remove all part_*.parquet files and keep the latest."""
    schema = get_table_schema(table_name)
    if not schema:
        print(f"Unknown table: {table_name}")
        return 0

    partition_manager = PartitionManager(base_dir)

    # Find the right directory path
    if schema.partition_by and partition_value:
        partition_dir = partition_manager.raw_partition_path(
            table_name, schema.storage_layer, schema.partition_by, partition_value
        )
    elif schema.partition_by and not partition_value:
        return 0
    else:
        partition_dir = partition_manager.raw_partition_path(
            table_name, schema.storage_layer, None, None
        )

    if not partition_dir.exists():
        return 0

    # meta 表的目标文件名是 {table}.parquet，分区表是 data.parquet
    if schema.partition_by:
        target_name = "data.parquet"
    else:
        target_name = f"{table_name}.parquet"

    all_parquet = [f for f in partition_dir.glob("*.parquet") if not f.name.endswith(".tmp")]
    part_files = [f for f in all_parquet if f.name.startswith("part_")]
    if not part_files:
        return 0

    # 检查目标文件是否存在（write_meta/data.parquet 固定名）
    target_path = partition_dir / target_name
    has_target = target_path in all_parquet

    if has_target:
        # 已有正确文件名，直接删 part_* 即可
        for f in part_files:
            if dry_run:
                print(f"Would delete: {f}")
            else:
                print(f"Deleting: {f}")
                f.unlink()
        return len(part_files)

    # 没目标文件，把最新的 part_* 重命名
    part_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    latest_part = part_files[0]
    if dry_run:
        print(f"Would rename {latest_part} -> {target_name}")
    else:
        print(f"Renaming {latest_part} -> {target_name}")
        latest_part.rename(partition_dir / target_name)
        for f in part_files[1:]:
            print(f"Deleting: {f}")
            f.unlink()
    return len(part_files)


def clean_table(base_dir: Path, table_name: str, dry_run: bool = False) -> int:
    """Clean all partitions for a table."""
    schema = get_table_schema(table_name)
    if not schema:
        return 0

    partition_manager = PartitionManager(base_dir)

    total = 0

    if schema.partition_by:
        partitions = partition_manager.list_all_partitions(
            table_name, schema.storage_layer, schema.partition_by
        )
        for pv in partitions:
            total += clean_partition(base_dir, table_name, pv, dry_run=dry_run)
    else:
        # Non-partitioned table - meta directory
        total += clean_partition(base_dir, table_name, None, dry_run=dry_run)

    return total


def fix_partition_dirs(base_dir: Path, dry_run: bool = False) -> int:
    """Fix old-format partition directories: rename dirs with spaces/timestamps to normalized form."""
    total = 0
    for storage_layer in ("daily", "snapshot"):
        layer_dir = base_dir / storage_layer
        if not layer_dir.exists():
            continue
        for table_dir in layer_dir.iterdir():
            if not table_dir.is_dir():
                continue
            schema = TABLES.get_or_none(table_dir.name)
            if not schema or not schema.partition_by:
                continue
            for old_dir in sorted(table_dir.iterdir()):
                if not old_dir.is_dir() or not old_dir.name.startswith(f"{schema.partition_by}="):
                    continue
                old_value = old_dir.name.split("=", 1)[1]
                norm_value = PartitionManager._normalize_partition_value(schema.partition_by, old_value)
                if norm_value == old_value:
                    continue
                new_dir_name = f"{schema.partition_by}={norm_value}"
                new_dir = old_dir.parent / new_dir_name
                if new_dir.exists():
                    # 目标目录已存在，合并内容
                    for f in old_dir.iterdir():
                        if dry_run:
                            print(f"Would move {f} -> {new_dir / f.name}")
                        else:
                            print(f"Moving {f} -> {new_dir / f.name}")
                            f.rename(new_dir / f.name)
                    if dry_run:
                        print(f"Would remove {old_dir}")
                    else:
                        print(f"Removing {old_dir}")
                        old_dir.rmdir()
                else:
                    if dry_run:
                        print(f"Would rename {old_dir} -> {new_dir}")
                    else:
                        print(f"Renaming {old_dir} -> {new_dir}")
                        old_dir.rename(new_dir)
                total += 1
    return total


META_TABLES = {"financial_income", "financial_balance", "financial_cashflow",
               "finance_indicators", "shareholder", "analyst_forecast"}


def migrate_financial_to_meta(base_dir: Path, dry_run: bool = False) -> int:
    """Migrate financial tables from old daily/partitioned format to meta format."""
    from analysis_v2.store.duckdb import DuckDBEngine

    migrated = 0
    engine = DuckDBEngine(base_dir)

    for table_name in META_TABLES:
        schema = TABLES.get(table_name)
        if not schema:
            continue

        meta_dir = base_dir / "meta" / table_name
        meta_file = meta_dir / f"{table_name}.parquet"
        old_dir = base_dir / "daily" / table_name
        if not old_dir.exists():
            continue

        # 如果 meta 文件已存在且较大（>=10MB），视为已迁移
        if meta_file.exists() and meta_file.stat().st_size >= 10 * 1024 * 1024:
            print(f"  {table_name}: meta file already exists ({meta_file.stat().st_size} bytes), skipping")
            continue

        glob_path = str(old_dir / "**/*.parquet")
        if dry_run:
            print(f"Would migrate {table_name}: {old_dir} -> {meta_file}")
            migrated += 1
            continue

        print(f"Migrating {table_name}: reading from {old_dir} ...")
        try:
            conn = engine._get_connection()
            df = conn.execute(
                f"SELECT * FROM read_parquet('{glob_path}', union_by_name=true)"
            ).fetchdf()

            if df.empty:
                print(f"  {table_name}: no data, skipping")
                continue

            # Deduplicate
            if schema.primary_key:
                pk_cols = [c for c in schema.primary_key if c in df.columns]
                if pk_cols:
                    df = df.drop_duplicates(subset=pk_cols, keep="last")

            # Write to meta format
            meta_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(meta_file, index=False, compression="snappy")
            print(f"  {table_name}: migrated {len(df)} rows -> {meta_file}")
            migrated += 1

            # Optionally remove old data
            import shutil
            shutil.rmtree(old_dir)
            print(f"  {table_name}: removed old partition dir {old_dir}")
        except Exception as e:
            print(f"  {table_name}: migration failed: {e}")

    return migrated


def main(base_dir: str = "data_cache/market_data", dry_run: bool = False):
    print(f"Cleaning parquet files in {base_dir} (dry_run={dry_run})...")
    print("=" * 80)

    base_path = Path(base_dir)

    # Step 1: 修复旧格式分区目录
    dirs_fixed = fix_partition_dirs(base_path, dry_run=dry_run)
    if dirs_fixed:
        print(f"Fixed {dirs_fixed} old-format partition directories")

    # Step 2: 迁移财务表到 meta 格式
    migrated = migrate_financial_to_meta(base_path, dry_run=dry_run)
    if migrated:
        print(f"Migrated {migrated} tables to meta format")

    # Step 3: 清理 part_* 文件
    all_tables = list(TABLES.list_all().keys())
    total_cleaned = 0

    for table in all_tables:
        cleaned = clean_table(base_path, table, dry_run=dry_run)
        if cleaned:
            print(f"Table {table}: cleaned {cleaned} part_*.parquet files")
        total_cleaned += cleaned

    print("=" * 80)
    print(f"Done! Total cleaned {total_cleaned} files")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean old part_*.parquet files")
    parser.add_argument("--base-dir", type=str, default="data_cache/market_data", help="Market data base dir")
    parser.add_argument("--dry-run", action="store_true", help="Dry run only - don't modify anything")
    args = parser.parse_args()

    main(args.base_dir, args.dry_run)
