"""
市场评估统一入口 — 一次性跑所有验证。

使用方法:
    python3 -c "from analysis_v2.evaluation.market_assessment.run_all import run; run()"

输出目录: data_cache/evaluation/market_analysis/YYYYMMDD_RANDOM6/
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from . import create_output_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("market_assessment")


def run(out_dir: Path | None = None) -> dict:
    """Run all market assessment modules.

    Args:
        out_dir: 输出目录，None 则自动创建 data_cache/evaluation/market_analysis/<run_id>/。
    """
    from . import dim_significance, dim_framework, factor_audit, blind_spot, analyst_supplement

    if out_dir is None:
        out_dir = create_output_dir("market_analysis")

    results: dict = {}
    start = time.time()

    logger.info("%s", "=" * 70)
    logger.info("Market Assessment — Full Run")
    logger.info("  Output: %s", out_dir)
    logger.info("%s", "=" * 70)

    # 1. Significance
    t0 = time.time()
    logger.info("\n[1/5] Dimension Significance...")
    results["significance"] = dim_significance.run_all(out_dir)
    logger.info("  done in %.1fs", time.time() - t0)

    # 2. Framework validation
    t0 = time.time()
    logger.info("\n[2/5] Dimension Framework Validation...")
    results["framework"] = dim_framework.validate()
    logger.info("  done in %.1fs", time.time() - t0)

    # 3. Factor audit
    t0 = time.time()
    logger.info("\n[3/5] Factor Audit...")
    results["audit"] = factor_audit.audit()
    logger.info("  done in %.1fs", time.time() - t0)

    # 4. Blind spots
    t0 = time.time()
    logger.info("\n[4/5] Blind Spot Validation...")
    results["blind_spot"] = blind_spot.validate()
    logger.info("  done in %.1fs", time.time() - t0)

    # 5. Analyst supplement
    t0 = time.time()
    logger.info("\n[5/5] Analyst Supplement Status...")
    results["analyst"] = analyst_supplement.status()
    logger.info("  done in %.1fs", time.time() - t0)

    elapsed = time.time() - start
    logger.info("%s", "=" * 70)
    logger.info("Market Assessment Complete. %.1f seconds", elapsed)
    logger.info("Output: %s", out_dir)
    logger.info("%s", "=" * 70)

    return results


if __name__ == "__main__":
    run()
