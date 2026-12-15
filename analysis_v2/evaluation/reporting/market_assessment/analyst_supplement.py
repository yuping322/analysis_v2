"""
分析师数据补充 (analyst_supplement.py)

复用: scripts/data/backfill_analyst_data.py / build_analyst_panel.py / recompute_analyst_dim.py
从 INPUT_DIR (= data_cache/temp/evaluation/market_analysis/) 读取已有数据状态。

使用方法:
    from analysis_v2.evaluation.reporting.market_assessment.analyst_supplement import status
    result = status()
"""

from __future__ import annotations

import logging

import pandas as pd

from . import INPUT_DIR

logger = logging.getLogger(__name__)


def status() -> dict:
    """Check analyst data availability."""
    logger.info("%s", "=" * 70)
    logger.info("Analyst Supplement — Data Status")
    logger.info("%s", "=" * 70)

    result = {}

    # 1. Performance forecasts (akshare)
    pf_dir = (
        INPUT_DIR.parent.parent.parent
        / "market_data"
        / "event"
        / "performance_forecast"
    )
    if pf_dir.exists():
        n_dates = len(list(pf_dir.glob("announce_date=*")))
        if n_dates == 0:
            _cfiles = sorted(f for f in pf_dir.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp"))
            for _cf in _cfiles:
                try:
                    n_dates += int(pd.read_parquet(_cf, columns=["announce_date"])["announce_date"].nunique())
                except Exception:
                    pass
        logger.info("业绩预告 (akshare): %d 个分区日期", n_dates)
        result["forecast_dates"] = n_dates
    else:
        logger.warning("performance_forecast 数据不存在")
        result["forecast_dates"] = 0

    # 2. Analyst panel
    panel_file = INPUT_DIR / "analyst_panel.csv"
    if panel_file.exists():
        df = pd.read_csv(panel_file, nrows=1)
        total_lines = sum(1 for _ in open(panel_file)) - 1
        logger.info(
            "Analyst panel: %d symbols x %d days (%d 行)",
            df["symbol"].nunique() if "symbol" in df.columns else 0,
            df["date"].nunique() if "date" in df.columns else 0,
            total_lines,
        )
        result["panel_rows"] = total_lines
    else:
        logger.warning("analyst_panel.csv 不存在 (需运行 build_analyst_panel.py)")
        result["panel_rows"] = 0

    # 3. Analyst daily alpha in merged
    merged_file = INPUT_DIR / "merged_daily_alpha.csv"
    if merged_file.exists() and merged_file.stat().st_size > 80:
        merged = pd.read_csv(merged_file, parse_dates=["date"])
        analyst = merged["Analyst"].dropna()
        logger.info(
            "Analyst 维度: %d 天有效 (%.1f%% 覆盖率), 均值 %+.2fbp",
            len(analyst),
            len(analyst) / len(merged) * 100,
            analyst.mean() * 10000,
        )
        result["analyst_days"] = len(analyst)
        result["analyst_coverage_pct"] = len(analyst) / len(merged) * 100
        result["analyst_mean"] = analyst.mean() * 10000

    if not result:
        logger.warning("  No analyst data available")
        result["error"] = "all data missing"
    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    status()
