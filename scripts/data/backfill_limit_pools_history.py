"""批量补拉 limit_up_pool / limit_down_pool 历史日期 (近 12 个月).

策略:
  - 用 EventLive().limit_up_pool(date) / limit_down_pool(date)
  - 走 storage fallback → eastmoney, 拉到就 write_cache=True 落本地
  - 拉不到 (NoData) 跳过, 不报错
  - 并发 5 worker 避免被限流

用法:
  uv run python3 scripts/data/backfill_limit_pools_history.py \\
      --start 2025-07-08 --end 2026-07-08 --workers 5

退出码:
  0 = 成功 (无论实际拉到多少, 失败的日期已记录)
  1 = 参数错 / 无可用交易日
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.data.event_live import EventLive

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_limit_pools")

SUBS = ["limit_up_pool", "limit_down_pool"]


def _list_trading_days(start: str, end: str) -> list[str]:
    """从 stock_daily 分区推断交易日."""
    sd = MARKET_DATA_DIR / "daily" / "stock_daily"
    if not sd.exists():
        return []
    have = sorted({p.name[5:] for p in sd.iterdir() if p.name.startswith("date=")})
    return [d for d in have if start <= d <= end]


def _existing_dates(sub: str) -> set[str]:
    p = MARKET_DATA_DIR / "daily" / sub
    if not p.exists():
        return set()
    return {x.name[5:] for x in p.iterdir() if x.name.startswith("date=")}


def _pull_one(event_live: EventLive, sub: str, date: str) -> tuple[str, str, int, str]:
    """返回 (sub, date, rows, status)."""
    method = getattr(event_live, sub)
    try:
        df = method(date, write_cache=True)
    except Exception as e:
        return (sub, date, 0, f"ERR: {e}")
    if df is None or df.empty:
        return (sub, date, 0, "EMPTY")
    return (sub, date, len(df), "OK")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="结束日期 YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=5, help="并发数 (默认 5)")
    parser.add_argument("--overwrite", action="store_true", help="已有分区也重拉")
    args = parser.parse_args(argv)

    td = _list_trading_days(args.start, args.end)
    if not td:
        logger.error("无可用交易日 (检查 stock_daily 是否同步)")
        return 1
    logger.info("交易日: %d (from %s to %s)", len(td), td[0], td[-1])

    el = EventLive()
    total_ok, total_empty, total_err = 0, 0, 0
    for sub in SUBS:
        existing = _existing_dates(sub)
        targets = td if args.overwrite else [d for d in td if d not in existing]
        if not targets:
            logger.info("[%s] 已有 %d 分区, 无需补拉", sub, len(existing))
            continue
        logger.info("[%s] 已有 %d, 待拉 %d", sub, len(existing), len(targets))
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_pull_one, el, sub, d) for d in targets]
            for fut in as_completed(futures):
                _sub, _date, _rows, status = fut.result()
                if status == "OK":
                    total_ok += 1
                elif status == "EMPTY":
                    total_empty += 1
                else:
                    total_err += 1
        new_count = len(_existing_dates(sub))
        logger.info(
            "[%s] 完成, OK=%d EMPTY=%d ERR=%d, 总分区=%d",
            sub,
            sum(1 for f in futures if f.done() and f.result()[3] == "OK"),
            sum(1 for f in futures if f.done() and f.result()[3] == "EMPTY"),
            sum(
                1 for f in futures if f.done() and f.result()[3] not in ("OK", "EMPTY")
            ),
            new_count,
        )
    logger.info("汇总: OK=%d EMPTY=%d ERR=%d", total_ok, total_empty, total_err)
    return 0


if __name__ == "__main__":
    sys.exit(main())
