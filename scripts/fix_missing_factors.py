"""
修复缺失因子：计算07-16和07-17上缺失的因子分类。
直接调用 factor-batch pipeline，绕过CLI的import开销。

用法: python3 scripts/fix_missing_factors.py
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

# 确保在项目根目录运行
os.chdir(str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, os.getcwd())

# 日志配置
log_file = Path("/tmp/fix_logs/fix_factors_comprehensive.log")
log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(log_file)),
    ],
)
log = logging.getLogger(__name__)


def load_all_symbols() -> list[str]:
    """从 all_symbols.txt 加载全部股票代码。"""
    syms = []
    with open("analysis_v2/core/all_symbols.txt") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                syms.append(s)
    log.info(f"Loaded {len(syms)} symbols from all_symbols.txt")
    return syms


def compute_categories(
    symbols: list[str],
    start_date: str,
    end_date: str,
    categories: list[str],
) -> dict:
    """批量计算指定分类的因子。"""
    from analysis_v2.factor_batch.pipeline import run
    from analysis_v2.factor_batch.types import BatchConfig

    config = BatchConfig(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        categories=categories,
        lookback_days=60,
    )

    log.info(f"Computing: {start_date}~{end_date} categories={categories}")
    log.info(f"  Symbols: {len(symbols)}")

    t0 = time.time()
    result = run(config)
    elapsed = time.time() - t0

    log.info(f"  Status: {result.status}")
    log.info(f"  Dates processed: {result.dates_processed}/{result.dates_total}")
    log.info(f"  Factors: {result.factors_total}")
    log.info(f"  Elapsed: {elapsed:.1f}s")

    return {
        "status": result.status,
        "dates_processed": result.dates_processed,
        "dates_total": result.dates_total,
        "factors_total": result.factors_total,
        "elapsed_seconds": elapsed,
    }


def main():
    start_time = time.time()
    log.info("=" * 60)
    log.info("COMPREHENSIVE FACTOR FIX - STARTING")
    log.info("=" * 60)

    # 加载所有股票代码
    all_symbols = load_all_symbols()

    # Phase 1: 07-16 缺失因子（全pool ~5500 symbols）
    categories_0716 = [
        "defense_event",
        "industry",
        "macro",
        "momentum",
        "sentiment",
        "defense_value",
        "gs_quant",
        "return_derived",
        "risk_factors",
        "strategy_a",
    ]

    log.info(f"\n{'=' * 50}")
    log.info("Phase 1: 07-16 missing categories")
    result_0716 = compute_categories(
        symbols=all_symbols,
        start_date="2026-07-16",
        end_date="2026-07-16",
        categories=categories_0716,
    )
    log.info(f"Phase 1 complete: {json.dumps(result_0716, indent=2)}")

    # Phase 2: 07-17 缺失因子
    categories_0717 = [
        "defense_event",
        "industry",
        "macro",
        "sentiment",
        "defense_value",
        "gs_quant",
        "return_derived",
        "risk_factors",
        "strategy_a",
        "cross_sectional",
    ]

    log.info(f"\n{'=' * 50}")
    log.info("Phase 2: 07-17 missing categories")
    result_0717 = compute_categories(
        symbols=all_symbols,
        start_date="2026-07-17",
        end_date="2026-07-17",
        categories=categories_0717,
    )
    log.info(f"Phase 2 complete: {json.dumps(result_0717, indent=2)}")

    # Phase 3: factors_talib for recent dates
    log.info(f"\n{'=' * 50}")
    log.info("Phase 3: talib factors for July dates")
    # Talib factors need different approach - compute for each date
    for date in ["2026-07-16", "2026-07-17"]:
        result_talib = compute_categories(
            symbols=all_symbols,
            start_date=date,
            end_date=date,
            categories=["talib"],
        )
        log.info(f"  talib {date}: {json.dumps(result_talib, indent=2)}")

    total_elapsed = time.time() - start_time
    log.info("\n" + "=" * 60)
    log.info(
        f"ALL PHASES COMPLETE - Total time: {total_elapsed:.0f}s ({total_elapsed / 60:.1f}min)"
    )
    log.info("=" * 60)


if __name__ == "__main__":
    main()
