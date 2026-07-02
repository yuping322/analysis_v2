"""Generate charts 5-10 (the 6 missing dimension analysis charts)."""
from __future__ import annotations

import logging
from pathlib import Path

from analysis_v2.evaluation.market_assessment import INPUT_DIR
from analysis_v2.evaluation.market_assessment.charts import generate_all_charts

logger = logging.getLogger(__name__)


def generate_dimension_charts(out_dir: Path) -> list[str]:
    """Generate the 6 dimension analysis charts (dim_*.png) into out_dir.

    Reads input CSVs from INPUT_DIR (data_cache/temp/...).
    Returns list of saved paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        saved = generate_all_charts(out_dir=out_dir, input_dir=INPUT_DIR)
        for p in saved:
            logger.info("  ✅ %s", Path(p).name)
        return saved
    except FileNotFoundError as e:
        logger.warning("  ⚠️ 维度图表跳过: %s", e)
        return []
