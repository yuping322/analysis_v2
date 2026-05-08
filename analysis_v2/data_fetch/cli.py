"""数据下载 CLI 入口

用法:
    # 自动增量更新（探测缺失 / TTL 过期）
    python -m analysis_v2.data_fetch.cli

    # 指定日期（单日/范围/回填）
    python -m analysis_v2.data_fetch.cli --date 2026-04-28
    python -m analysis_v2.data_fetch.cli --start 2026-03-01 --end 2026-03-15
    python -m analysis_v2.data_fetch.cli --backfill --years 5

    # 维护
    python -m analysis_v2.data_fetch.cli --clean --dry-run
    python -m analysis_v2.data_fetch.cli --clean
    python -m analysis_v2.data_fetch.cli --migrate --dry-run
    python -m analysis_v2.data_fetch.cli --migrate
"""
import argparse
import logging
import sys
import time

from .fetcher import DataFetcher
from .config import DEFAULT_SYMBOLS, BACKFILL_YEARS


def main():
    parser = argparse.ArgumentParser(description="离线数据下载（默认自动增量更新）")
    parser.add_argument("--date", type=str, help="日期 YYYY-MM-DD（单日模式）")
    parser.add_argument("--start", type=str, help="开始日期 YYYY-MM-DD（范围模式）")
    parser.add_argument("--end", type=str, help="结束日期 YYYY-MM-DD（范围模式）")
    parser.add_argument("--backfill", action="store_true", help="全量回填模式")
    parser.add_argument("--years", type=int, default=BACKFILL_YEARS, help=f"回填年数（默认{BACKFILL_YEARS}年）")
    parser.add_argument("--table", action="append", help="只处理指定表")
    parser.add_argument("--force", action="store_true", help="强制刷新（忽略缓存）")
    parser.add_argument("--symbols", type=str, nargs="*", help="股票代码列表，默认全市场")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    parser.add_argument("--clean", action="store_true", help="清理垃圾数据（part残留/错位数据/过期锁）")
    parser.add_argument("--migrate", action="store_true", help="迁移旧 flat 格式 → 新分区格式")
    parser.add_argument("--dry-run", action="store_true", help="预览模式（配合 --clean / --migrate）")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    fetcher = DataFetcher()

    if args.clean:
        logging.info("=== Clean mode ===")
        fetcher.clean(dry_run=args.dry_run)
        return

    if args.migrate:
        logging.info("=== Migrate mode ===")
        fetcher.migrate(dry_run=args.dry_run)
        return

    symbols = args.symbols or DEFAULT_SYMBOLS
    start_time = time.time()
    tables = args.table if args.table else None

    if args.backfill:
        logging.info("=== Backfill mode: years=%d, tables=%s ===", args.years, tables or "all")
        fetcher.backfill(symbols, years=args.years, tables=tables, force=args.force)
    elif args.date:
        logging.info("=== Daily fetch mode: date=%s ===", args.date)
        success = fetcher.fetch_daily(args.date, symbols, force=args.force, tables=tables)
        if not success:
            logging.error("Daily fetch failed for %s", args.date)
            sys.exit(1)
    elif args.start or args.end:
        logging.info("=== Range fetch mode: start=%s, end=%s ===", args.start, args.end)
        success = fetcher.fetch(symbols, start_date=args.start, end_date=args.end, tables=tables, force=args.force)
        if not success:
            logging.error("Range fetch failed")
            sys.exit(1)
    else:
        # 无参数 → 自动增量更新，传 None 让 auto_update 自行加载全市场
        logging.info("=== Auto incremental update mode ===")
        success = fetcher.auto_update(symbols=None, force=args.force)
        if not success:
            logging.error("Auto update had failures")
            sys.exit(1)

    elapsed = time.time() - start_time
    logging.info("=== Done in %.1fs ===", elapsed)


if __name__ == "__main__":
    sys.exit(main())
