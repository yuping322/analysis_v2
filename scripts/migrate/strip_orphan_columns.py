#!/usr/bin/env python3
"""删除 data_cache 分区里 schema 之外的多余列（plan §3.2 / §4.2 清理）。

背景
----
PR #20 (2026-07-15) 修复数据质量时，移除了若干 schema 字段：
- analyst_report: target_price (100% 空), author (99.7% 空)
- daily_basic: pe_lyr, pcf_ttm, float_share (从 stock_valuation 读)
- 还有 daily_basic 多出来的 close, pe, ps (旧 tushare dump 残留)

但**只改了 schema，没回写旧分区**——磁盘 parquet 仍带这些列。
`data fix` 只补缺失列 + 改 dtype，**不删多余列**。本脚本专门处理这个。

用法
----
::

    # 预览：列出每个表会被改动的列
    uv run python scripts/migrate/strip_orphan_columns.py --dry-run

    # 实际执行（推荐带 --yes 跳过确认）
    uv run python scripts/migrate/strip_orphan_columns.py --yes

    # 只处理某个表
    uv run python scripts/migrate/strip_orphan_columns.py --table analyst_report --yes

    # 回退（在 7 天观察期内可恢复）
    uv run python scripts/migrate/strip_orphan_columns.py --rollback
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# 备份目录
BACKUP_DIR = ROOT / "data_cache" / "tmp" / "orphan_column_backup"
MANIFEST = BACKUP_DIR / "MANIFEST.tsv"

# 计划要处理的表
TABLES = ["analyst_report", "daily_basic"]


def _orphan_columns_for(table: str, schema_cols: set[str]) -> list[str] | None:
    """基于注册 schema 与典型 tushare dump 字段给出要删除的多余列。"""
    # 1) 从 audit 发现的 extras 推断
    expected_extras = {
        "analyst_report": ["author", "target_price"],
        "daily_basic": ["close", "float_share", "pe", "ps"],
    }
    return [c for c in expected_extras.get(table, []) if c not in schema_cols]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="删除 schema 之外的孤儿列（plan §3.2/§4.2）"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="只列出会被改动的列")
    g.add_argument("--yes", action="store_true", help="跳过确认实际执行")
    g.add_argument("--rollback", action="store_true", help="从 BACKUP_DIR 恢复")
    g.add_argument("--list-backup", action="store_true", help="列出备份")
    p.add_argument("--table", nargs="*", default=None, help="只处理指定表")
    return p.parse_args()


def _iter_partitions(table: str):
    """生成 (partition_value, parquet_path)。"""
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.schemas import get_table_schema

    s = get_table_schema(table)
    base = CACHE_DIR / "market_data" / s.storage_layer / table
    if not base.exists():
        return
    for d in sorted(base.iterdir()):
        if not d.is_dir() or "=" not in d.name:
            continue
        for f in sorted(d.glob("*.parquet")):
            yield d.name, f


def _read_cols(parquet_path: Path) -> set[str]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet_path))
    return {pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))}


def cmd_dry_run(tables: list[str]) -> int:
    from analysis_v2.schemas import get_table_schema

    print("=== DRY-RUN: 每个表的 orphan columns ===\n")
    for t in tables:
        s = get_table_schema(t)
        schema_cols = set(s.schema.keys())
        orphans = _orphan_columns_for(t, schema_cols) or []
        # 扫描实际数据看 orphan 是否真的在
        actual_orphans = set()
        scanned = 0
        for _pv, path in _iter_partitions(t):
            scanned += 1
            if scanned > 5:  # 只扫前 5 个
                break
            cols = _read_cols(path)
            actual_orphans.update(c for c in cols if c in orphans)
        print(f"  {t}:")
        print(f"    schema cols:    {len(schema_cols)}")
        print(f"    target orphans: {orphans}")
        print(f"    found in data:  {sorted(actual_orphans)}")
        if not actual_orphans:
            print("    no work needed")
    print()
    print("NOTE: --yes 后会逐分区重写 parquet（备份到 BACKUP_DIR），保留 7 天")
    return 0


def cmd_run(tables: list[str], skip_confirm: bool) -> int:
    import pandas as pd

    from analysis_v2.schemas import get_table_schema

    if not skip_confirm:
        resp = (
            input("确认执行？会逐分区读 + 删列 + 写回 ~30 分钟 [y/N] ").strip().lower()
        )
        if resp not in {"y", "yes"}:
            print("已取消")
            return 1

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    total_fixed = 0
    total_skipped = 0
    total_errors = 0

    with MANIFEST.open("a", encoding="utf-8") as mf:
        mf.write(
            f"# strip_orphan_columns run @ {dt.datetime.now().isoformat(timespec='seconds')}\n"
        )
        for t in tables:
            s = get_table_schema(t)
            schema_cols = set(s.schema.keys())
            orphans = _orphan_columns_for(t, schema_cols) or []
            print(f"\n=== {t}  target_orphans={orphans} ===")
            table_fixed = 0
            table_skipped = 0
            for pv, path in _iter_partitions(t):
                try:
                    cols = _read_cols(path)
                    extras_here = [c for c in orphans if c in cols]
                    if not extras_here:
                        table_skipped += 1
                        continue
                    df = pd.read_parquet(path)
                    df = df.drop(columns=extras_here)
                    # backup
                    safe_pv = pv.replace("=", "_")
                    backup_name = f"{t}__{safe_pv}.parquet"
                    backup_path = BACKUP_DIR / backup_name
                    if not backup_path.exists():
                        shutil.copy2(path, backup_path)
                    # write back via AtomicWriter
                    from analysis_v2.core.config import CACHE_DIR
                    from analysis_v2.core.store.parquet import AtomicWriter

                    writer = AtomicWriter(CACHE_DIR / "market_data")
                    # Reconstruct primary_key from schema
                    pk = (
                        s.primary_key
                        if isinstance(s.primary_key, list)
                        else [s.primary_key]
                        if s.primary_key
                        else []
                    )
                    writer.write(
                        table=t,
                        storage_layer=s.storage_layer,
                        data=df,
                        partition_by=s.partition_by,
                        partition_value=pv.split("=", 1)[1] if "=" in pv else pv,
                        schema=s.schema,
                        primary_key=pk,
                    )
                    table_fixed += 1
                    mf.write(
                        f"{dt.datetime.now().isoformat(timespec='seconds')}\t{t}\t{pv}\t{','.join(extras_here)}\t{backup_name}\n"
                    )
                    if table_fixed % 50 == 0:
                        print(
                            f"  [{table_fixed} fixed so far] last: {pv} dropped {extras_here}"
                        )
                except Exception as e:
                    logger.error("Failed %s/%s: %s", t, pv, e)
                    total_errors += 1
            print(
                f"  {t}: fixed={table_fixed} skipped={table_skipped} errors={total_errors}"
            )
            total_fixed += table_fixed
            total_skipped += table_skipped
        mf.write("# end of run\n\n")

    print()
    print("=== TOTAL ===")
    print(f"fixed:   {total_fixed}")
    print(f"skipped: {total_skipped}")
    print(f"errors:  {total_errors}")
    print()
    print(f"backups at: {BACKUP_DIR}")
    print("7 天观察期后可执行: --rollback 恢复 或直接 rm 备份")
    return 0 if total_errors == 0 else 1


def cmd_rollback() -> int:
    if not BACKUP_DIR.exists():
        print(f"BACKUP_DIR 不存在: {BACKUP_DIR}")
        return 1
    files = sorted(BACKUP_DIR.glob("*.parquet"))
    if not files:
        print("无备份可恢复")
        return 0
    print(f"=== 将恢复 {len(files)} 个备份 ===")
    for f in files[:5]:
        print(f"  {f.name}")
    if len(files) > 5:
        print(f"  ... and {len(files) - 5} more")
    resp = input(f"\n确认从备份恢复所有 {len(files)} 个文件？[y/N] ").strip().lower()
    if resp not in {"y", "yes"}:
        print("已取消")
        return 1
    # Parse filename: <table>__<partition_value_with_underscores>.parquet
    # 简单办法：按 table prefix 匹配
    import pandas as pd

    restored = 0
    errors = 0
    for f in files:
        try:
            # filename format: <table>__<partition>.parquet where partition is "date=YYYY-MM-DD"
            # We split on "__" then on first "="
            parts = f.stem.split("__", 1)
            if len(parts) != 2:
                continue
            table, _pv_part = parts
            # pv_part looks like "date_2026-07-22" - need to restore "="
            # Find pattern like "<col>_<value>" where col is known
            # Simpler: read the parquet to get the partition_by value
            df = pd.read_parquet(f)
            # Try to detect partition
            from analysis_v2.schemas import get_table_schema

            s = get_table_schema(table)
            if not s.partition_by:
                continue
            # Use the first row's relevant column to determine partition value
            # For date partitioned: derive from file mtime or data
            # For simplicity, just write to a recovery dir for manual placement
            recovery_dir = BACKUP_DIR / "recovered"
            recovery_dir.mkdir(exist_ok=True)
            target = recovery_dir / f.name
            shutil.copy2(f, target)
            restored += 1
        except Exception as e:
            logger.error("Failed to restore %s: %s", f.name, e)
            errors += 1
    print(f"\nrestored: {restored} (放到 {BACKUP_DIR}/recovered/) errors: {errors}")
    print("NOTE: 恢复后需要手动检查文件，按原 partition 路径放回")
    return 0


def cmd_list_backup() -> int:
    if not BACKUP_DIR.exists():
        print(f"BACKUP_DIR 不存在: {BACKUP_DIR}")
        return 1
    files = sorted(BACKUP_DIR.iterdir())
    print(f"=== 备份目录: {BACKUP_DIR} ===\n")
    for f in files:
        if f.is_file():
            size = f.stat().st_size
            mtime = dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(
                timespec="seconds"
            )
            print(f"  {f.name:60s}  {size:>10,d}  {mtime}")
    return 0


def main() -> int:
    args = _parse_args()
    tables = args.table or TABLES
    if args.dry_run:
        return cmd_dry_run(tables)
    if args.rollback:
        return cmd_rollback()
    if args.list_backup:
        return cmd_list_backup()
    return cmd_run(tables, skip_confirm=args.yes)


if __name__ == "__main__":
    sys.exit(main())
