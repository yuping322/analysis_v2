#!/usr/bin/env python3
"""Run G2 + G3 with reduced baseline scope (just MA20, downside_risk, atr_norm).

Reuses existing G1 result.json from the same out_dir if present.
Usage:
    uv run python3 scripts/factor_discovery/run_remaining.py <existing_run_dir>
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.research.factor_discovery.discover import (
    GROUP2,
    GROUP3,
    evaluate_group,
)

logger = logging.getLogger("factor_discovery_continue")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# Slim baseline set: only the most informative reps for cross-correlation.
SLIM_BASELINE = {
    "MA20": "talib_SMA_20",
    "MA60": "talib_SMA_60",
    "EMA20": "talib_EMA_20",
    "DOWNSIDE_RISK": "downside_risk",
    "ATR_NORM": "atr_norm",
    "PARKINSON_VOL": "parkinson_vol_20",
    "VOL_20": "volatility_20",
}


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: run_remaining.py <out_dir>")
        sys.exit(1)
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Patch module-level BASELINE_FACTORS via discover's globals() before
    # evaluate_group reads it.
    import scripts.research.factor_discovery.discover as mod

    mod.BASELINE_FACTORS.clear()
    mod.BASELINE_FACTORS.update(SLIM_BASELINE)

    logger.info("=== Group 2 (PV / Micro) ===")
    g2 = evaluate_group(
        "group2_pv_micro",
        GROUP2,
        "Price-volume microstructure",
        "Tests whether intraday structure (range, body, shadows) and event-driven "
        "flow proxies add alpha beyond vol-of-volume / prod_amt_std.",
        out_dir,
    )

    logger.info("=== Group 3 (Events / info-diffusion) ===")
    g3 = evaluate_group(
        "group3_events",
        GROUP3,
        "Events & info-diffusion — earnings, repurchase, unlock, analyst",
        "Tests PIT-aligned event-driven factors: earnings surprise, buyback "
        "intensity, restricted unlock overhang, shareholder count, "
        "performance surprise, plus analyst attention / coverage proxies.",
        out_dir,
    )

    (out_dir / "groups_done.json").write_text(
        json.dumps(
            {
                "g2": list(g2.keys()),
                "g3": list(g3.keys()),
            },
            indent=2,
        )
    )
    logger.info("Done.")


if __name__ == "__main__":
    main()
