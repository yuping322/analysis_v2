"""Test pipeline with equal_rank and expanded data range."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from analysis_v2.ml.v2.family.family_map import FAMILY_MAP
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

    # Column mapping: symbol → stock_id
    if "symbol" in df.columns and "stock_id" not in df.columns:
        df = df.rename(columns={"symbol": "stock_id"})
        logger.info("Mapped 'symbol' → 'stock_id'")

    # Parse date
    if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])

    # Drop 'Unnamed: 0' if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    logger.info(
        "Loaded %d rows from years %s (%s ~ %s, %d dates, %d stocks, %d columns)",
        len(df),
        years,
        df["date"].min(),
        df["date"].max(),
        df["date"].nunique(),
        df["stock_id"].nunique(),
        len(df.columns),
    )
    return df


def main():
    # Load 2024-2026 data (about 549 dates)
    df = load_self_factor_subset(years=["2024", "2025", "2026"])
    logger.info("Total memory: %.1f MB", df.memory_usage(deep=True).sum() / 1024 / 1024)

    # Filter to keep only essential cols + FAMILY_MAP factor cols
    # This dramatically reduces memory and compute
    all_family_factors = set()
    for factors in FAMILY_MAP.values():
        all_family_factors.update(factors)

    # Keep only date, stock_id, pchg (if exists), close (if exists), and mapped factors
    essential_cols = {"date", "stock_id", "pchg", "close"}
    keep_cols = essential_cols.intersection(df.columns) | all_family_factors.intersection(df.columns)
    drop_cols = [c for c in df.columns if c not in keep_cols]
    logger.info(
        "Filtering: %d essential + %d family factors out of %d total columns (dropping %d)",
        len(essential_cols & set(df.columns)),
        len(all_family_factors & set(df.columns)),
        len(df.columns),
        len(drop_cols),
    )
    df = df[list(keep_cols)]
    logger.info("After filtering: %s, memory: %.1f MB", df.shape, df.memory_usage(deep=True).sum() / 1024 / 1024)

    # Run pipeline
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
