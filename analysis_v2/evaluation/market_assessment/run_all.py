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

from . import create_output_dir, verify_run_output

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
    from analysis_v2.evaluation.regime.market_state import run_full_validation, save_state_history
    from analysis_v2.evaluation.regime.market_state import StateConfig as MarketStateConfig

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
    logger.info("\n[1/6] Dimension Significance...")
    results["significance"] = dim_significance.run_all(out_dir)
    logger.info("  done in %.1fs", time.time() - t0)

    # 2. Framework validation
    t0 = time.time()
    logger.info("\n[2/6] Dimension Framework Validation...")
    results["framework"] = dim_framework.validate()
    logger.info("  done in %.1fs", time.time() - t0)

    # 3. Factor audit
    t0 = time.time()
    logger.info("\n[3/6] Factor Audit...")
    results["audit"] = factor_audit.audit()
    logger.info("  done in %.1fs", time.time() - t0)

    # 4. Blind spots
    t0 = time.time()
    logger.info("\n[4/6] Blind Spot Validation...")
    results["blind_spot"] = blind_spot.validate()
    logger.info("  done in %.1fs", time.time() - t0)

    # 5. Analyst supplement
    t0 = time.time()
    logger.info("\n[5/6] Analyst Supplement Status...")
    results["analyst"] = analyst_supplement.status()
    logger.info("  done in %.1fs", time.time() - t0)

    # 6. Market state (v0 pure-2D classification)
    t0 = time.time()
    logger.info("\n[6/6] Market State Classification (v0 pure-2D)...")
    try:
        mscfg = MarketStateConfig(min_state_days=1)
        results["market_state"] = run_full_validation(mscfg)
        logger.info("  done in %.1fs", time.time() - t0)
    except Exception as e:
        logger.error("  market_state failed: %s", e)
        results["market_state"] = {"error": str(e)}

    elapsed = time.time() - start
    logger.info("%s", "=" * 70)
    logger.info("Market Assessment Complete. %.1f seconds", elapsed)
    logger.info("Output: %s", out_dir)
    logger.info("%s", "=" * 70)

    # 7. Factor-based market assessment (4d preset)
    t0 = time.time()
    logger.info("\n[7/6] Factor-Based Market Assessment (4D)...")
    try:
        from .four_dim_report import assess_market
        ma_result = assess_market(
            preset="4d",
            start_date="2026-01-01",
            end_date="2026-06-30",
            out_dir=str(out_dir / "factor_assessment"),
        )
        results["factor_market_assessment"] = ma_result
        logger.info("  done in %.1fs", time.time() - t0)
    except Exception as e:
        logger.error("  factor_market_assessment failed: %s", e)
        results["factor_market_assessment"] = {"error": str(e)}

    # 8. Factor availability summary
    t0 = time.time()
    logger.info("\n[8/6] Factor Availability Summary...")
    try:
        from .factor_loader import summarize_availability, get_preset
        summ = summarize_availability(
            get_preset("4d"),
            start_date="2026-05-01",
            end_date="2026-05-30",
        )
        results["factor_availability"] = summ
        logger.info("  done in %.1fs", time.time() - t0)
    except Exception as e:
        logger.error("  factor_availability failed: %s", e)
        results["factor_availability"] = {"error": str(e)}

    # ── 运行后自检 ──
    results["_output_check"] = verify_run_output(out_dir)
    n_created = sum(1 for v in results["_output_check"].values() if v["exists"])
    total = len(results["_output_check"])
    logger.info("Output files: %d/%d created", n_created, total)

    return results


if __name__ == "__main__":
    run()
