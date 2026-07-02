"""
市场评估统一入口 — 一次性跑所有验证。

使用方法:
    python3 -c "from analysis_v2.evaluation.market_assessment.run_all import run; run()"
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("market_assessment")

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run() -> dict:
    """Run all market assessment modules."""
    from . import dim_significance, dim_framework, factor_audit, blind_spot, analyst_supplement

    results = {}
    start = time.time()

    logger.info("%s", "=" * 70)
    logger.info("Market Assessment — Full Run")
    logger.info("%s", "=" * 70)

    # 1. Significance
    t0 = time.time()
    logger.info("\n[1/5] Dimension Significance...")
    results["significance"] = dim_significance.run_all()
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
    logger.info("%s", "=" * 70)

    return results


if __name__ == "__main__":
    run()
