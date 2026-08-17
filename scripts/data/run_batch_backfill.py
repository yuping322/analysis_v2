"""批量因子补算 - 小批次版本

每个批次 2-3 天，并发运行，独立进程，失败跳。
无 `--workers` CLI 参数，所以每个进程自己顺序跑内部日期。
通过多进程并发来加速。
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("backfill")

LOG_DIR = "logs/backfill"


@dataclass
class Batch:
    name: str
    start: str
    end: str
    trading_days: int
    desc: str = ""


def chunk_dates(dates: list[str], chunk_size: int) -> list[list[str]]:
    """将日期列表按 chunk_size 分组。"""
    return [dates[i : i + chunk_size] for i in range(0, len(dates), chunk_size)]


# ========== 2022 交易日 (242天) ==========
DATES_2022 = [
    "2022-01-04",
    "2022-01-05",
    "2022-01-06",
    "2022-01-07",
    "2022-01-10",
    "2022-01-11",
    "2022-01-12",
    "2022-01-13",
    "2022-01-14",
    "2022-01-17",
    "2022-01-18",
    "2022-01-19",
    "2022-01-20",
    "2022-01-21",
    "2022-01-24",
    "2022-01-25",
    "2022-01-26",
    "2022-01-27",
    "2022-01-28",
    "2022-02-07",
    "2022-02-08",
    "2022-02-09",
    "2022-02-10",
    "2022-02-11",
    "2022-02-14",
    "2022-02-15",
    "2022-02-16",
    "2022-02-17",
    "2022-02-18",
    "2022-02-21",
    "2022-02-22",
    "2022-02-23",
    "2022-02-24",
    "2022-02-25",
    "2022-02-28",
    "2022-03-01",
    "2022-03-02",
    "2022-03-03",
    "2022-03-04",
    "2022-03-07",
    "2022-03-08",
    "2022-03-09",
    "2022-03-10",
    "2022-03-11",
    "2022-03-14",
    "2022-03-15",
    "2022-03-16",
    "2022-03-17",
    "2022-03-18",
    "2022-03-21",
    "2022-03-22",
    "2022-03-23",
    "2022-03-24",
    "2022-03-25",
    "2022-03-28",
    "2022-03-29",
    "2022-03-30",
    "2022-03-31",
    "2022-04-01",
    "2022-04-06",
    "2022-04-07",
    "2022-04-08",
    "2022-04-11",
    "2022-04-12",
    "2022-04-13",
    "2022-04-14",
    "2022-04-15",
    "2022-04-18",
    "2022-04-19",
    "2022-04-20",
    "2022-04-21",
    "2022-04-22",
    "2022-04-25",
    "2022-04-26",
    "2022-04-27",
    "2022-04-28",
    "2022-04-29",
    "2022-05-05",
    "2022-05-06",
    "2022-05-09",
    "2022-05-10",
    "2022-05-11",
    "2022-05-12",
    "2022-05-13",
    "2022-05-16",
    "2022-05-17",
    "2022-05-18",
    "2022-05-19",
    "2022-05-20",
    "2022-05-23",
    "2022-05-24",
    "2022-05-25",
    "2022-05-26",
    "2022-05-27",
    "2022-05-30",
    "2022-05-31",
    "2022-06-01",
    "2022-06-02",
    "2022-06-06",
    "2022-06-07",
    "2022-06-08",
    "2022-06-09",
    "2022-06-10",
    "2022-06-13",
    "2022-06-14",
    "2022-06-15",
    "2022-06-16",
    "2022-06-17",
    "2022-06-20",
    "2022-06-21",
    "2022-06-22",
    "2022-06-23",
    "2022-06-24",
    "2022-06-27",
    "2022-06-28",
    "2022-06-29",
    "2022-06-30",
    "2022-07-01",
    "2022-07-04",
    "2022-07-05",
    "2022-07-06",
    "2022-07-07",
    "2022-07-08",
    "2022-07-11",
    "2022-07-12",
    "2022-07-13",
    "2022-07-14",
    "2022-07-15",
    "2022-07-18",
    "2022-07-19",
    "2022-07-20",
    "2022-07-21",
    "2022-07-22",
    "2022-07-25",
    "2022-07-26",
    "2022-07-27",
    "2022-07-28",
    "2022-07-29",
    "2022-08-01",
    "2022-08-02",
    "2022-08-03",
    "2022-08-04",
    "2022-08-05",
    "2022-08-08",
    "2022-08-09",
    "2022-08-10",
    "2022-08-11",
    "2022-08-12",
    "2022-08-15",
    "2022-08-16",
    "2022-08-17",
    "2022-08-18",
    "2022-08-19",
    "2022-08-22",
    "2022-08-23",
    "2022-08-24",
    "2022-08-25",
    "2022-08-26",
    "2022-08-29",
    "2022-08-30",
    "2022-08-31",
    "2022-09-01",
    "2022-09-02",
    "2022-09-05",
    "2022-09-06",
    "2022-09-07",
    "2022-09-08",
    "2022-09-09",
    "2022-09-13",
    "2022-09-14",
    "2022-09-15",
    "2022-09-16",
    "2022-09-19",
    "2022-09-20",
    "2022-09-21",
    "2022-09-22",
    "2022-09-23",
    "2022-09-26",
    "2022-09-27",
    "2022-09-28",
    "2022-09-29",
    "2022-09-30",
    "2022-10-10",
    "2022-10-11",
    "2022-10-12",
    "2022-10-13",
    "2022-10-14",
    "2022-10-17",
    "2022-10-18",
    "2022-10-19",
    "2022-10-20",
    "2022-10-21",
    "2022-10-24",
    "2022-10-25",
    "2022-10-26",
    "2022-10-27",
    "2022-10-28",
    "2022-10-31",
    "2022-11-01",
    "2022-11-02",
    "2022-11-03",
    "2022-11-04",
    "2022-11-07",
    "2022-11-08",
    "2022-11-09",
    "2022-11-10",
    "2022-11-11",
    "2022-11-14",
    "2022-11-15",
    "2022-11-16",
    "2022-11-17",
    "2022-11-18",
    "2022-11-21",
    "2022-11-22",
    "2022-11-23",
    "2022-11-24",
    "2022-11-25",
    "2022-11-28",
    "2022-11-29",
    "2022-11-30",
    "2022-12-01",
    "2022-12-02",
    "2022-12-05",
    "2022-12-06",
    "2022-12-07",
    "2022-12-08",
    "2022-12-09",
    "2022-12-12",
    "2022-12-13",
    "2022-12-14",
    "2022-12-15",
    "2022-12-16",
    "2022-12-19",
    "2022-12-20",
    "2022-12-21",
    "2022-12-22",
    "2022-12-23",
    "2022-12-26",
    "2022-12-27",
    "2022-12-28",
    "2022-12-29",
    "2022-12-30",
]


# ========== 2025 缺失交易日 ==========
DATES_2025_MISSING = [
    "2025-01-02",
    "2025-01-03",
    "2025-01-10",
    "2025-01-16",
    "2025-01-17",
    "2025-01-20",
    "2025-01-21",
    "2025-01-27",
    "2025-02-06",
    "2025-02-07",
    "2025-02-12",
    "2025-02-13",
    "2025-02-14",
    "2025-02-24",
    "2025-02-25",
    "2025-03-07",
    "2025-03-12",
    "2025-03-13",
    "2025-03-14",
    "2025-03-24",
    "2025-03-25",
    "2025-03-31",
    "2025-04-02",
    "2025-04-03",
    "2025-04-10",
    "2025-04-17",
    "2025-04-21",
    "2025-04-28",
    "2025-05-16",
    "2025-05-19",
    "2025-05-20",
    "2025-05-21",
    "2025-05-26",
    "2025-05-27",
    "2025-05-28",
    "2025-05-29",
    "2025-06-06",
    "2025-06-09",
    "2025-06-12",
    "2025-06-13",
    "2025-06-23",
    "2025-06-24",
    "2025-06-25",
    "2025-06-30",
    "2025-07-01",
    "2025-07-08",
    "2025-07-14",
    "2025-07-15",
    "2025-07-22",
    "2025-07-23",
    "2025-07-24",
    "2025-07-25",
    "2025-07-28",
    "2025-07-29",
    "2025-07-30",
    "2025-07-31",
    # 8-12 月全部缺失
    "2025-08-01",
    "2025-08-04",
    "2025-08-05",
    "2025-08-06",
    "2025-08-07",
    "2025-08-08",
    "2025-08-11",
    "2025-08-12",
    "2025-08-13",
    "2025-08-14",
    "2025-08-15",
    "2025-08-18",
    "2025-08-19",
    "2025-08-20",
    "2025-08-21",
    "2025-08-22",
    "2025-08-25",
    "2025-08-26",
    "2025-08-27",
    "2025-08-28",
    "2025-08-29",
    "2025-09-01",
    "2025-09-02",
    "2025-09-03",
    "2025-09-04",
    "2025-09-05",
    "2025-09-08",
    "2025-09-09",
    "2025-09-10",
    "2025-09-11",
    "2025-09-12",
    "2025-09-15",
    "2025-09-16",
    "2025-09-17",
    "2025-09-18",
    "2025-09-19",
    "2025-09-22",
    "2025-09-23",
    "2025-09-24",
    "2025-09-25",
    "2025-09-26",
    "2025-09-29",
    "2025-09-30",
    "2025-10-09",
    "2025-10-10",
    "2025-10-13",
    "2025-10-14",
    "2025-10-15",
    "2025-10-16",
    "2025-10-17",
    "2025-10-20",
    "2025-10-21",
    "2025-10-22",
    "2025-10-23",
    "2025-10-24",
    "2025-10-27",
    "2025-10-28",
    "2025-10-29",
    "2025-10-30",
    "2025-10-31",
    "2025-11-03",
    "2025-11-04",
    "2025-11-05",
    "2025-11-06",
    "2025-11-07",
    "2025-11-10",
    "2025-11-11",
    "2025-11-12",
    "2025-11-13",
    "2025-11-14",
    "2025-11-17",
    "2025-11-18",
    "2025-11-19",
    "2025-11-20",
    "2025-11-21",
    "2025-11-24",
    "2025-11-25",
    "2025-11-26",
    "2025-11-27",
    "2025-11-28",
    "2025-12-01",
    "2025-12-02",
    "2025-12-03",
    "2025-12-04",
    "2025-12-05",
    "2025-12-08",
    "2025-12-09",
    "2025-12-10",
    "2025-12-11",
    "2025-12-12",
    "2025-12-15",
    "2025-12-16",
    "2025-12-17",
    "2025-12-18",
    "2025-12-19",
    "2025-12-22",
    "2025-12-23",
    "2025-12-24",
    "2025-12-25",
    "2025-12-26",
    "2025-12-29",
    "2025-12-30",
    "2025-12-31",
]

DATES_2026_MISSING = [
    "2026-05-07",  # 异常，仅50行
    "2026-05-11",
    "2026-05-12",
    "2026-05-13",
]

DATES_2024_FIX = [
    "2024-06-03",
    "2024-06-04",
]

CHUNK_DAYS = 2  # 每批 2 天


def build_batches(
    name_prefix: str, dates: list[str], chunk_size: int, desc: str = ""
) -> list[Batch]:
    chunks = chunk_dates(dates, chunk_size)
    batches = []
    for i, chunk in enumerate(chunks):
        first, last = chunk[0], chunk[-1]
        batch = Batch(
            name=f"{name_prefix}-{i + 1:02d}",
            start=first,
            end=last,
            trading_days=len(chunk),
            desc=f"{first}~{last[-5:]} ({desc})" if desc else f"{first}~{last[-5:]}",
        )
        batches.append(batch)
    return batches


def run_batch(batch: Batch, idx: int, total: int) -> dict:
    """执行一个批次。"""
    start_time = time.time()
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_file = f"{LOG_DIR}/{batch.name}_{ts}.log"

    cmd = [
        sys.executable,
        "-m",
        "analysis_v2.factor_batch",
        "--start-date",
        batch.start,
        "--end-date",
        batch.end,
    ]

    logger.info(
        "[%d/%d] %s: %s~%s (%d天) 开始",
        idx,
        total,
        batch.name,
        batch.start,
        batch.end,
        batch.trading_days,
    )

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,  # 2h max
            cwd="/Users/yuping/Downloads/git/analysis_v2",
        )

        elapsed = time.time() - start_time
        stdout, stderr = result.stdout or "", result.stderr or ""

        summary = ""
        for line in stdout.split("\n"):
            if "Status:" in line or "Dates:" in line or "Elapsed:" in line:
                summary += line.strip() + " | "

        with open(log_file, "w") as f:
            f.write(f"Batch: {batch.name}\n")
            f.write(f"Range: {batch.start} ~ {batch.end}\n")
            f.write(f"CMD: {' '.join(cmd)}\n")
            f.write(f"RC: {result.returncode}\n")
            f.write(f"Wall: {elapsed:.1f}s\n\n")
            f.write("=== STDOUT ===\n{stdout}\n=== STDERR ===\n{stderr}\n")

        success = result.returncode == 0
        status_icon = "✅" if success else "❌"
        logger.info(
            "[%d/%d] %s %s (%.1fs) %s",
            idx,
            total,
            batch.name,
            status_icon,
            elapsed,
            summary.strip(),
        )
        if not success:
            for line in stderr.split("\n"):
                if "ERROR" in line or "Traceback" in line:
                    logger.error("  %s", line[:200])

        return {"name": batch.name, "success": success, "elapsed": elapsed}

    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        logger.error("[%d/%d] %s ⏰超时 (%.1fs)", idx, total, batch.name, elapsed)
        return {"name": batch.name, "success": False, "elapsed": elapsed}

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error("[%d/%d] %s 💥异常: %s", idx, total, batch.name, e)
        return {"name": batch.name, "success": False, "elapsed": elapsed}


def run_phase(
    batches: list[Batch], phase_name: str, concurrency: int = 2
) -> list[dict]:
    """按批执行，最多 concurrency 个并发。"""
    n = len(batches)
    if n == 0:
        logger.info("阶段 %s: 无待执行批次", phase_name)
        return []

    logger.info("=" * 55)
    logger.info(
        "阶段: %s | %d 批 x %d天/批 | 并发=%d", phase_name, n, CHUNK_DAYS, concurrency
    )
    logger.info("=" * 55)

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(run_batch, b, i + 1, n): b for i, b in enumerate(batches)}
        for future in as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda r: r["name"])
    ok = sum(1 for r in results if r["success"])
    fail = sum(1 for r in results if not r["success"])

    total_elapsed = sum(r["elapsed"] for r in results)
    logger.info("-" * 55)
    logger.info(
        "阶段 %s 完成: %d/%d ✅, %d ❌, 总耗时 %.1fs (%.1f 分钟)",
        phase_name,
        ok,
        n,
        fail,
        total_elapsed,
        total_elapsed / 60,
    )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="仅预览")
    parser.add_argument(
        "--concurrency", type=int, default=2, help="并发批次 (default 2)"
    )
    parser.add_argument(
        "--chunk-days", type=int, default=2, help="每天批天数 (default 2)"
    )
    parser.add_argument(
        "--only", type=str, default=None, help="仅运行: 2022/2025/2024fix/2026new"
    )
    args = parser.parse_args()

    global CHUNK_DAYS
    CHUNK_DAYS = args.chunk_days
    os.makedirs(LOG_DIR, exist_ok=True)

    phases = []

    if args.only is None or args.only == "2022":
        phases.append(
            ("2022年(完全空白)", build_batches("2022", DATES_2022, CHUNK_DAYS, "2022"))
        )
    if args.only is None or args.only == "2025":
        phases.append(
            (
                "2025年(缺失)",
                build_batches("2025", DATES_2025_MISSING, CHUNK_DAYS, "2025"),
            )
        )
    if args.only is None or args.only == "2024fix":
        phases.append(
            ("2024异常重算", build_batches("2024fix", DATES_2024_FIX, 1, "2024fix"))
        )
    if args.only is None or args.only == "2026new":
        phases.append(
            ("2026最近补算", build_batches("2026new", DATES_2026_MISSING, 1, "2026new"))
        )

    if not phases:
        logger.warning("无可用阶段 (--only: 2022/2025/2024fix/2026new)")
        return

    if args.dry_run:
        logger.info("=== 预览 ===")
        total = 0
        for phase_name, batches in phases:
            logger.info("\n--- %s: %d 批 ---", phase_name, len(batches))
            for b in batches:
                logger.info("  %s: %s ~ %s", b.name, b.start, b.end)
            total += len(batches)
        logger.info("\n共 %d 个批次 (每批 %d 天)", total, CHUNK_DAYS)
        return

    all_results = []
    for phase_name, batches in phases:
        results = run_phase(batches, phase_name, concurrency=args.concurrency)
        all_results.extend(results)

    ok = sum(1 for r in all_results if r["success"])
    fail = sum(1 for r in all_results if not r["success"])
    total_time = sum(r["elapsed"] for r in all_results)

    logger.info("=" * 55)
    logger.info(
        "🏁 全部完成: %d/%d ✅, %d ❌, 总耗时 %.1fs (%.1f 分钟)",
        ok,
        len(all_results),
        fail,
        total_time,
        total_time / 60,
    )
    if fail:
        for r in all_results:
            if not r["success"]:
                logger.warning("  ❌ %s (%.1fs)", r["name"], r["elapsed"])


if __name__ == "__main__":
    main()
