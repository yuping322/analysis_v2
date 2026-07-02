"""补全 index_components 历史快照。

按月（每年 12 月最后一个交易日 + 当年最近快照）拉取 HS300/ZZ500/ZZ800/ZZ1000
四个核心指数的成分股到 `data_cache/market_data/snapshot/index_components/date=YYYY-MM-DD/`。

缺口自动探测：扫描现有快照，列出缺失年份，对每个缺失年份生成 12 月最后一个交易日
作为目标日期。可指定 `--years 2015 2016 2024` 或 `--years 2015-2024`。

用法:
    # 干跑：列出缺失年份
    python scripts/data/backfill_index_membership.py --dry-run

    # 回补特定年份
    python scripts/data/backfill_index_membership.py --years 2015 2016 2024

    # 默认回补所有缺失年份（2015、2016、2024 等）
    python scripts/data/backfill_index_membership.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("backfill_idx")

# 核心四个指数：M1 验收要用 (HS300+ZZ500=ZZ800 也好，单独 ZZ800 也行；四个全做最稳)
TARGET_INDICES: list[str] = ["000300.SH", "000905.SH", "000906.SH", "000852.SH"]
INDEX_LABEL = {
    "000300.SH": "HS300",
    "000905.SH": "ZZ500",
    "000906.SH": "ZZ800",
    "000852.SH": "ZZ1000",
}

COMPONENTS_DIR = MARKET_DATA_DIR / "snapshot" / "index_components"


def list_existing_dates() -> list[str]:
    """扫描现有快照目录，返回所有已落盘的 date=YYYY-MM-DD 字符串列表。"""
    if not COMPONENTS_DIR.exists():
        return []
    return sorted(p.name.split("=", 1)[1] for p in COMPONENTS_DIR.iterdir() if p.name.startswith("date="))


def missing_years(existing_dates: list[str]) -> list[int]:
    """根据已有日期列出缺失年份（每年至少要有 1 个快照）。"""
    have_years = {int(d[:4]) for d in existing_dates}
    # 2015-01-01 至今全部年份都要
    current_year = datetime.now().year
    all_years = list(range(2015, current_year + 1))
    return [y for y in all_years if y not in have_years]


def last_trading_day_of_month(year: int, month: int) -> str:
    """取指定年月的最后一个日历日作为回填日期。

    注：实际交易日判定由下游 fetcher 处理；这里取月末最后一天是保守做法，
    数据源会按 date_str 截取最近一期快照。
    """
    if month == 12:
        next_month_first = datetime(year + 1, 1, 1)
    else:
        next_month_first = datetime(year, month + 1, 1)
    last_day = next_month_first - timedelta(days=1)
    return last_day.strftime("%Y-%m-%d")


def target_dates_for_year(year: int) -> list[str]:
    """为指定年份生成 12 个月末日期。"""
    return [last_trading_day_of_month(year, m) for m in range(1, 13)]


def fetch_and_write(date_str: str, force: bool = False) -> dict[str, int]:
    """拉取指定日期四个指数的成分股并落盘。返回 {index_code: count}。"""
    out_dir = COMPONENTS_DIR / f"date={date_str}"
    out_path = out_dir / "data.parquet"

    if out_path.exists() and not force:
        logger.info("[SKIP] %s 已存在", date_str)
        return {}

    from analysis_v2.data import get_index_components  # noqa: PLC0415

    results: dict[str, int] = {}
    frames: list[pd.DataFrame] = []
    for idx in TARGET_INDICES:
        try:
            members = get_index_components(idx, date_str)
        except Exception as e:
            logger.warning("[%s @ %s] 获取失败: %s", INDEX_LABEL[idx], date_str, e)
            continue

        if not members:
            logger.warning("[%s @ %s] 成分股为空", INDEX_LABEL[idx], date_str)
            continue

        df = pd.DataFrame(
            {
                "index_code": idx,
                "date": pd.Timestamp(date_str),
                "symbol": members,
            }
        )
        frames.append(df)
        results[idx] = len(df)
        # API 节流
        time.sleep(0.4)

    if not frames:
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(out_path, index=False)
    logger.info(
        "[OK] %s 写入 %d 行 (%s)",
        date_str,
        len(combined),
        ", ".join(f"{INDEX_LABEL[k]}={v}" for k, v in results.items()),
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years",
        type=int,
        nargs="*",
        default=None,
        help="要回补的年份列表；不指定则自动补全所有缺失年份",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已有快照",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只列出缺失年份与目标日期，不实际下载",
    )
    args = parser.parse_args()

    existing = list_existing_dates()
    have_years = sorted({int(d[:4]) for d in existing})
    logger.info("现有快照年份: %s (%d 个)", have_years, len(existing))

    if args.years is not None:
        target_years = args.years
    else:
        target_years = missing_years(existing)

    if not target_years:
        logger.info("无缺失年份，无需回补")
        return 0

    all_dates: list[tuple[int, str]] = []
    for y in target_years:
        for d in target_dates_for_year(y):
            all_dates.append((y, d))
    logger.info("缺失年份: %s → 计划生成 %d 个目标日期", target_years, len(all_dates))

    if args.dry_run:
        for y, d in all_dates:
            print(f"  {y}: {d}")
        return 0

    ok = 0
    fail = 0
    for y, d in all_dates:
        try:
            r = fetch_and_write(d, force=args.force)
            if r:
                ok += 1
        except Exception as e:
            logger.error("[FAIL] %s: %s", d, e)
            fail += 1

    logger.info("完成：%d 成功 / %d 失败", ok, fail)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
