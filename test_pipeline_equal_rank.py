"""Test pipeline with equal_rank method — lightweight, good for debugging."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from analysis_v2.ml.v2.data.pit_panel import _supply_close_and_pchg
from analysis_v2.ml.v2.pipeline import PipelineConfig, WeakFactorPipelineV2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logging.getLogger("matplotlib").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def load_self_factor_subset(
    base_path: str = "data_cache/factors",
    years: list[str] | None = None,
) -> pd.DataFrame:
    """Load self-built factors for specific years only."""
    base = Path(base_path)
    if years is None:
        years = ["2025", "2026"]

    chunks = []
    for year in years:
        year_dir = base / year
        if not year_dir.exists():
            logger.warning("Year directory not found: %s", year_dir)
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            parquet_file = date_dir / "factors.parquet"
            if parquet_file.exists():
                df_part = pd.read_parquet(parquet_file)
                chunks.append(df_part)

    if not chunks:
        raise FileNotFoundError(f"No data found for years {years}")

    df = pd.concat(chunks, ignore_index=True)
    logger.info(
        "Loaded %d rows from years %s (%s ~ %s)",
        len(df),
        years,
        df["date"].min() if "date" in df.columns else "?",
        df["date"].max() if "date" in df.columns else "?",
    )
    return df


def main():
    # Load just 2025-2026 data (more manageable)
    df = load_self_factor_subset(years=["2025", "2026"])
    logger.info("Loaded data: %s", df.shape)
    logger.info("Unique dates: %d", df["date"].nunique())
    logger.info("Unique stocks: %d", df["stock_id"].nunique())

    # Run pipeline with equal_rank (lightweight)
    config = PipelineConfig(
        factor_source="self",
        self_factor_path="data_cache/factors",
        self_factor_date_dir=True,
        commercial_factor_path="data_cache/ml_data/factors_weekly",
        intra_family_method="equal_rank",
        new_stock_cooldown_days=12,
        n_stocks=50,
        preloaded_df=df,
    )

    pipeline = WeakFactorPipelineV2(config)
    result = pipeline.run(use_holdout=False)

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info("OOF predictions: %s", result["oof_predictions"].shape)
    logger.info("Number of weight dates: %d", len(result["weights"]))
    logger.info("Family beta: %s", result["family_beta"])

    # Quick evaluation
    alpha = result["oof_predictions"]
    dates = alpha.index.get_level_values("date").unique()
    logger.info("Alpha predictions summary:")
    logger.info(f"  Date range: {dates[0]} ~ {dates[-1]}")
    logger.info(f"  Total predictions: {len(alpha)}")
    logger.info(f"  Mean: {alpha.mean():.6f}")
    logger.info(f"  Std: {alpha.std():.6f}")
    logger.info(f"  Min: {alpha.min():.6f}")
    logger.info(f"  Max: {alpha.max():.6f}")

    return result


if __name__ == "__main__":
    main()
