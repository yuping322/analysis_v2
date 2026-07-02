"""补全指数成分股历史快照（PIT 修复版）。

用法：
    # 预览缺失月份
    python scripts/data/backfill_index_membership.py --dry-run

    # 回补缺失月份
    python scripts/data/backfill_index_membership.py

    # 覆盖重写所有月份
    python scripts/data/backfill_index_membership.py --force --years 2017 2018
"""

from __future__ import annotations

import argparse
import logging
import os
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

TARGET_INDICES: list[tuple[str, str]] = [
    ("000300.SH", "HS300"),
    ("000905.SH", "ZZ500"),
    ("000906.SH", "ZZ800"),
    ("000852.SH", "ZZ1000"),
]

COMPONENTS_DIR = MARKET_DATA_DIR / "snapshot" / "index_components"
API_DELAY = 0.5


def month_end_dates(year: int) -> list[str]:
    dates = []
    for m in range(1, 13):
        if m == 12:
            d = datetime(year + 1, 1, 1) - timedelta(days=1)
        else:
            d = datetime(year, m + 1, 1) - timedelta(days=1)
        dates.append(d.strftime("%Y-%m-%d"))
    return dates


def build_all_dates(target_years: list[int]) -> list[tuple[int, str]]:
    result = []
    for y in target_years:
        for d in month_end_dates(y):
            result.append((y, d))
    return result


def fetch_index_weight_tushare(
    index_code: str,
    date_str: str,
) -> pd.DataFrame | None:
    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource
    except Exception:
        logger.error("tushare_adapter 导入失败")
        return None

    candidates = [date_str]
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    for i in range(1, 8):
        prev = (dt - timedelta(days=i)).strftime("%Y-%m-%d")
        candidates.append(prev)

    last_err = None
    for d in candidates:
        try:
            ds = TushareDataSource()
            df = ds.get_index_weight(index_code, d)
            if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
                return df
        except Exception as e:
            last_err = e
            continue

    if last_err:
        logger.warning("tushare %s @ %s 全部失败: %s", index_code, date_str, last_err)
    return None


def normalize_tushare_df(df: pd.DataFrame, index_code: str, date_str: str) -> pd.DataFrame:
    df = df.copy()
    df["index_code"] = index_code
    df = df.rename(columns={"con_code": "symbol"})
    df["date"] = pd.Timestamp(date_str)
    df["symbol"] = df["symbol"].str.replace(".SH", ".sh").str.replace(".SZ", ".sz")
    keep = [c for c in ["index_code", "symbol", "date", "weight"] if c in df.columns]
    return df[keep]


def write_month_snapshot(date_str: str, frames: dict[str, pd.DataFrame]) -> bool:
    if not frames:
        return False
    out_dir = COMPONENTS_DIR / f"date={date_str}"
    out_path = out_dir / "data.parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(list(frames.values()), ignore_index=True)
    combined.to_parquet(out_path, index=False)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="*", default=None, help="目标年份")
    parser.add_argument("--force", action="store_true", help="覆盖已有数据")
    parser.add_argument("--dry-run", action="store_true", help="预览")
    args = parser.parse_args()

    cur_year = datetime.now().year
    target_years = args.years or list(range(2015, cur_year + 1))

    all_dates = build_all_dates(target_years)

    if args.dry_run:
        for y, d in all_dates:
            print(f"  {y}: {d}")
        return 0

    logger.info(
        "目标: %d 个年, %d 个月 × %d 指数 = %d 次 API 调用",
        len(target_years),
        len(all_dates),
        len(TARGET_INDICES),
        len(all_dates) * len(TARGET_INDICES),
    )

    ok_count = 0
    fail_count = 0
    for y, d in all_dates:
        p = COMPONENTS_DIR / f"date={d}" / "data.parquet"
        if p.exists() and not args.force:
            continue

        frames: dict[str, pd.DataFrame] = {}
        for idx_code, label in TARGET_INDICES:
            df = fetch_index_weight_tushare(idx_code, d)
            if df is not None and not df.empty:
                frames[idx_code] = normalize_tushare_df(df, idx_code, d)
            else:
                logger.warning("[SKIP] %s %s @ %s 无数据", label, idx_code, d)
            time.sleep(API_DELAY)

        if frames:
            if write_month_snapshot(d, frames):
                ok_count += 1
        else:
            fail_count += 1

    logger.info("完成: %d 个月成功 / %d 个月失败", ok_count, fail_count)
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
