#!/usr/bin/env python3
"""清理 meta 层游离 parquet 文件（plan §6.3）。

背景
----
旧版本直接 ``df.to_parquet()`` 落地的单文件，与新版的 Hive 分区结构并存：

    data_cache/market_data/meta/concept_list/concept_list.parquet   <- 游离
    data_cache/market_data/meta/concept_list/fetch_date=.../        <- 正确分区

解析器 ``list_all_partitions`` 只读 ``partition_by=`` 子目录下的 ``*.parquet``，
根目录文件被自动忽略，**不影响任何读取路径**。本脚本按 plan §6.3 流程清理：

1. 备份到 ``data_cache/tmp/legacy_free_parquet_backup/<table>__<filename>``
2. 删除原文件
3. 观察期 7 天
4. 7 天后人工运行 ``--delete-backup`` 删备份

用法
----
::

    # 预览：不实际移动 / 删除，只打印计划
    uv run python scripts/migrate/cleanup_free_parquets.py --dry-run

    # 实际执行（推荐带 --yes 跳过确认）
    uv run python scripts/migrate/cleanup_free_parquets.py --yes

    # 7 天观察期过后删备份
    uv run python scripts/migrate/cleanup_free_parquets.py --delete-backup

    # 列出已备份的文件
    uv run python scripts/migrate/cleanup_free_parquets.py --list-backup
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import shutil
import sys
from pathlib import Path

# 允许脚本独立运行（无需安装包）
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 1) 计划要清理的游离文件清单（与 docs/data_quality_remediation_plan.md §6.2 对齐）
# -----------------------------------------------------------------------------
MARKET_DATA = ROOT / "data_cache" / "market_data"
BACKUP_DIR = ROOT / "data_cache" / "tmp" / "legacy_free_parquet_backup"
MANIFEST = BACKUP_DIR / "MANIFEST.txt"

# 相对路径，相对 MARKET_DATA
FREE_PARQUETS: list[str] = [
    "meta/concept_list/concept_list.parquet",
    "meta/concept_member/concept_member.parquet",
    "meta/convert_bond_list/convert_bond_list.parquet",
    "meta/dividend/dividend.parquet",
    "meta/equity_pledge/data.parquet",
    "meta/etf_list/etf_list.parquet",
    "meta/fund_list/fund_list.parquet",
    "meta/industry/industry.parquet",
    "meta/insider_trade/data.parquet",
    "meta/lof_list/lof_list.parquet",
    "meta/name_history/name_history.parquet",
    "meta/news_sources/data.parquet",
    "meta/st_history/st_history.parquet",
    "meta/stock_info/stock_info.parquet",
    "meta/trading_calendar/trading_calendar.parquet",
]


def _safe_name(relative: str) -> str:
    """把 ``meta/concept_list/concept_list.parquet`` 转成 ``meta__concept_list__concept_list.parquet``。"""
    return relative.replace("/", "__")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="清理 meta 层游离 parquet 文件（plan §6.3）"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--dry-run", action="store_true", help="只打印计划，不实际移动 / 删除"
    )
    g.add_argument("--yes", action="store_true", help="跳过交互确认直接执行备份 + 删除")
    g.add_argument(
        "--delete-backup",
        action="store_true",
        help="删除 BACKUP_DIR 下所有内容（7 天观察期后人工执行）",
    )
    g.add_argument("--list-backup", action="store_true", help="列出已备份的文件")
    return p.parse_args()


def cmd_dry_run() -> int:
    print("=== DRY-RUN: 计划清理的游离文件 ===\n")
    missing = []
    for rel in FREE_PARQUETS:
        full = MARKET_DATA / rel
        if full.exists():
            size = full.stat().st_size
            mtime = dt.datetime.fromtimestamp(full.stat().st_mtime).isoformat(
                timespec="seconds"
            )
            print(f"  [exists]  {rel:60s}  size={size:>10,d}  mtime={mtime}")
        else:
            print(f"  [MISSING] {rel:60s}  (不会备份)")
            missing.append(rel)
    print()
    print(f"backup_dir: {BACKUP_DIR}")
    print(
        f"total targets: {len(FREE_PARQUETS)}  (existing: {len(FREE_PARQUETS) - len(missing)})"
    )
    if missing:
        print(f"missing:      {len(missing)}")
    return 0


def cmd_run(skip_confirm: bool) -> int:
    print("=== 备份 + 移除 ===\n")
    print(f"backup_dir: {BACKUP_DIR}")
    print(f"targets:    {len(FREE_PARQUETS)}")
    print()

    if not skip_confirm:
        resp = input("确认执行？[y/N] ").strip().lower()
        if resp not in {"y", "yes"}:
            print("已取消")
            return 1

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    moved: list[tuple[str, str, int]] = []
    skipped: list[str] = []
    errors: list[tuple[str, str]] = []

    with MANIFEST.open("a", encoding="utf-8") as mf:
        mf.write(
            f"# cleanup_free_parquets run @ {dt.datetime.now().isoformat(timespec='seconds')}\n"
        )
        for rel in FREE_PARQUETS:
            full = MARKET_DATA / rel
            if not full.exists():
                skipped.append(rel)
                continue
            backup_name = _safe_name(rel)
            backup_path = BACKUP_DIR / backup_name
            try:
                shutil.copy2(full, backup_path)
                size = backup_path.stat().st_size
                full.unlink()
                moved.append((rel, backup_name, size))
                mf.write(
                    f"{dt.datetime.now().isoformat(timespec='seconds')}  moved  {rel}  ->  {backup_name}  ({size} bytes)\n"
                )
                print(f"  [moved]  {rel}  ->  {backup_name}")
            except Exception as e:
                errors.append((rel, str(e)))
                mf.write(
                    f"{dt.datetime.now().isoformat(timespec='seconds')}  ERROR  {rel}  ->  {e}\n"
                )
                print(f"  [ERROR]  {rel}  ->  {e}")
        mf.write("# end of run\n\n")

    print()
    print(f"moved:   {len(moved)}")
    print(f"skipped: {len(skipped)}")
    print(f"errors:  {len(errors)}")
    print()
    print("7 天观察期：")
    print(
        "  1. 确认所有 CLI 正常运行：analysis-v2 data meta / factor list / assess-run"
    )
    print(
        "  2. 7 天后运行：uv run python scripts/migrate/cleanup_free_parquets.py --delete-backup"
    )
    return 0 if not errors else 1


def cmd_list_backup() -> int:
    if not BACKUP_DIR.exists():
        print(f"BACKUP_DIR 不存在：{BACKUP_DIR}")
        return 1
    print(f"=== 备份目录：{BACKUP_DIR} ===\n")
    files = sorted(BACKUP_DIR.iterdir())
    if not files:
        print("（空）")
        return 0
    total_size = 0
    for f in files:
        if f.is_file():
            size = f.stat().st_size
            mtime = dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(
                timespec="seconds"
            )
            total_size += size
            print(f"  {f.name:60s}  {size:>10,d}  {mtime}")
    print()
    print(
        f"total: {len([f for f in files if f.is_file()])} files, {total_size:,d} bytes"
    )
    if MANIFEST.exists():
        print()
        print("=== MANIFEST ===")
        print(MANIFEST.read_text(encoding="utf-8"))
    return 0


def cmd_delete_backup() -> int:
    if not BACKUP_DIR.exists():
        print(f"BACKUP_DIR 不存在：{BACKUP_DIR}")
        return 0
    files = [
        f for f in BACKUP_DIR.iterdir() if f.is_file() and f.name != "MANIFEST.txt"
    ]
    if not files:
        print("无文件可删")
        return 0
    print(f"=== 将删除 {len(files)} 个备份文件 ===\n")
    for f in files:
        print(f"  {f.name}")
    resp = input("\n确认删除（不可恢复）？[y/N] ").strip().lower()
    if resp not in {"y", "yes"}:
        print("已取消")
        return 1
    for f in files:
        f.unlink()
    print(f"\n已删除 {len(files)} 个文件。MANIFEST.txt 保留以备查。")
    return 0


def main() -> int:
    args = _parse_args()
    if args.dry_run:
        return cmd_dry_run()
    if args.list_backup:
        return cmd_list_backup()
    if args.delete_backup:
        return cmd_delete_backup()
    return cmd_run(skip_confirm=args.yes)


if __name__ == "__main__":
    sys.exit(main())
