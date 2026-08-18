#!/usr/bin/env python3
"""
Phase 2b Resilient Wrapper — 一年一个独立子进程，DuckDB temp 文件完全隔离。

问题: factor_batch 内 DuckDB 默认写 .tmp/duckdb_temp_storage_*.tmp，
      前序进程崩溃后残留 stale file，新进程读到半截文件就 IO Error 挂掉。
方案:
  1. 每年作为独立 subprocess 运行（Python 进程完全隔离）
  2. 每年启动前清理 .tmp/ 目录
  3. 每年捕获所有异常，失败不影响下一年
  4. 输出年度报告 + 全量汇总

用法:
    uv run python3 scripts/phase2b_resilient.py                          # 全量 2017-2023
    uv run python3 scripts/phase2b_resilient.py --years 2022 2023        # 仅指定年
    uv run python3 scripts/phase2b_resilient.py --dry-run                # 只打印计划
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROJ = _HERE.parent
sys.path.insert(0, str(_PROJ))

LOG_DIR = _PROJ / "logs" / "factor_batch"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"phase2b_resilient_{datetime.now():%Y%m%d_%H%M%S}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(str(LOG_FILE), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("phase2b_resilient")

BAD_FACTORS = {"DELTA_ROE", "DELTA_ROA1", "DELTA_ROA2", "F_SCORE"}


def _clean_tmp():
    """清理 .tmp/ 下 DuckDB 残留 temp 文件。"""
    tmp_dir = _PROJ / ".tmp"
    if tmp_dir.exists():
        for f in tmp_dir.iterdir():
            if f.name.startswith("duckdb_temp_storage"):
                try:
                    f.unlink()
                    logger.debug("  Cleaned stale: %s", f.name)
                except OSError as e:
                    logger.warning("  Failed to clean %s: %s", f.name, e)
    else:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    logger.info("  .tmp/ cleaned")


def _count_factor_groups(year: int) -> int:
    """统计某年已有多少因子 group 的 parquet 文件（取年中一个样本日）。"""
    base = _PROJ / "data_cache" / "factors" / str(year)
    if not base.exists():
        return 0
    dates = sorted(base.iterdir())
    if not dates:
        return 0
    sample = dates[len(dates) // 2]
    if not sample.is_dir():
        return 0
    return len(list(sample.iterdir()))


def _check_existing_data(years: list[int]) -> dict:
    """检查各年已有数据。"""
    status = {}
    for y in years:
        groups = _count_factor_groups(y)
        has_raw = has_technical = has_momentum = False
        base = _PROJ / "data_cache" / "factors" / str(y)
        dates = sorted(base.iterdir()) if base.exists() else []
        if dates:
            sample = dates[len(dates) // 2]
            if sample.is_dir():
                for f in sample.iterdir():
                    name = f.name
                    if "raw" in name:
                        has_raw = True
                    if "technical" in name:
                        has_technical = True
                    if "momentum" in name:
                        has_momentum = True
        status[y] = {
            "groups": groups,
            "has_raw": has_raw,
            "has_technical": has_technical,
            "has_momentum": has_momentum,
        }
    return status


def run_year(year: int, workers: int = 2, window_months: int = 6) -> dict:
    """运行单年回填。"""
    logger.info("")
    logger.info("=" * 60)
    logger.info(">>> Year %d START at %s", year, datetime.now().strftime("%H:%M:%S"))
    logger.info("=" * 60)

    _clean_tmp()
    before = _count_factor_groups(year)
    logger.info("[Year %d] Existing groups before run: %d", year, before)

    cmd = [
        "uv",
        "run",
        "python3",
        str(_HERE / "phase2b_backfill.py"),
        "--year",
        str(year),
        "--window-months",
        str(window_months),
        "--workers",
        str(workers),
    ]
    logger.info("[Year %d] Running: %s", year, " ".join(str(c) for c in cmd))

    t0 = time.time()
    result = {
        "year": year,
        "success": False,
        "elapsed": 0.0,
        "exit_code": -1,
        "error": "",
        "groups_before": before,
    }

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(_PROJ),
            capture_output=False,
            timeout=12 * 3600,
        )
        elapsed = time.time() - t0
        result["elapsed"] = elapsed
        result["exit_code"] = proc.returncode
        if proc.returncode == 0:
            result["success"] = True
        else:
            result["error"] = f"exit_code={proc.returncode}"
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        result["elapsed"] = elapsed
        result["error"] = "TIMEOUT (>12h)"
    except Exception as e:
        elapsed = time.time() - t0
        result["elapsed"] = elapsed
        result["error"] = str(e)[:200]

    _clean_tmp()
    after = _count_factor_groups(year)
    new_groups = after - before
    result["groups_after"] = after
    result["new_groups"] = new_groups

    icon = "OK" if result["success"] else "FAIL"
    logger.info(
        "[Year %d] %s (exit=%d, %.1fs, groups: %d->%d, +%d) %s",
        year,
        icon,
        result["exit_code"],
        elapsed,
        before,
        after,
        new_groups,
        f"({result['error'][:80]})" if result["error"] else "",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Phase 2b Resilient Wrapper")
    parser.add_argument("--years", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--window-months", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    years = args.years or list(range(2017, 2024))

    logger.info("=" * 60)
    logger.info("Phase 2b Resilient Wrapper START")
    logger.info("  Years: %s", years)
    logger.info("  Workers: %d", args.workers)
    logger.info("  Window months: %d", args.window_months)
    logger.info("  BAD_FACTORS: %s", sorted(BAD_FACTORS))
    logger.info("  Log: %s", LOG_FILE)
    logger.info("=" * 60)

    status = _check_existing_data(years)
    logger.info("Existing data:")
    logger.info(
        "  %-6s  %6s  %6s  %12s  %10s",
        "Year",
        "Groups",
        "HasRaw",
        "HasTechnical",
        "HasMomentum",
    )
    for y in years:
        s = status[y]
        logger.info(
            "  %-6d  %6d  %6s  %12s  %10s",
            y,
            s["groups"],
            "Y" if s["has_raw"] else "N",
            "Y" if s["has_technical"] else "N",
            "Y" if s["has_momentum"] else "N",
        )

    if args.dry_run:
        logger.info("Dry-run: would run years %s", years)
        return

    results = []
    for y in years:
        r = run_year(y, workers=args.workers, window_months=args.window_months)
        results.append(r)
        with open(LOG_FILE.with_suffix(".checkpoint.json"), "w") as f:
            json.dump(
                {"updated_at": datetime.now().isoformat(), "results": results},
                f,
                ensure_ascii=False,
                indent=2,
            )

    successes = [r for r in results if r["success"]]
    failures = [r for r in results if not r["success"]]
    total_elapsed = sum(r["elapsed"] for r in results)
    total_new_groups = sum(r.get("new_groups", 0) for r in results)

    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info("  Processed: %d years", len(results))
    logger.info("  Succeeded: %d", len(successes))
    logger.info("  Failed: %d", len(failures))
    logger.info("  Total time: %.1fs (%.1f min)", total_elapsed, total_elapsed / 60)
    logger.info("  New groups: %d", total_new_groups)
    for r in results:
        icon = "OK" if r["success"] else "FAIL"
        extra = f" ({r['error'][:80]})" if r["error"] else ""
        logger.info(
            "  Year %d: %s (%.1fs, %d->%d, +%d)%s",
            r["year"],
            icon,
            r["elapsed"],
            r.get("groups_before", 0),
            r.get("groups_after", 0),
            r.get("new_groups", 0),
            extra,
        )
    if failures:
        logger.info("  Failed years: %s", ", ".join(str(r["year"]) for r in failures))

    _clean_tmp()
    logger.info("Log: %s", LOG_FILE)
    logger.info("Phase 2b Resilient Wrapper DONE")


if __name__ == "__main__":
    main()
