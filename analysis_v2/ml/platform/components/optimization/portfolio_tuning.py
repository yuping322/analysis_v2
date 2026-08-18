"""Portfolio Construction Tuning — vendored from v2/optimization/portfolio_tuning.py."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.ml.platform.components.optimization.utils import (
    OptimizationConfig,
    calculate_portfolio_metrics,
)

logger = logging.getLogger(__name__)


class PortfolioTuner:
    """Portfolio construction tuner — tests different holding sizes."""

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.output_dir = Path(config.output_dir) / "portfolio_tuning"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def test_holding_sizes(
        self,
        predictions_df: pd.DataFrame,
        sizes: list[int] | None = None,
    ) -> pd.DataFrame:
        if sizes is None:
            sizes = [30, 40, 50, 60, 80, 100]
        logger.info("\n" + "=" * 80)
        logger.info("Testing Portfolio Sizes")
        logger.info("=" * 80)
        results = []
        for size in sizes:
            logger.info(f"\nTesting n_stocks = {size}")
            metrics = calculate_portfolio_metrics(predictions_df, n_stocks=size)
            result = {"n_stocks": size, **metrics}
            results.append(result)
            logger.info(
                f"  IC IR: {metrics.get('sharpe', 0):.2f}  Annual Return: {metrics['annual_return']:.2f}%"
            )
        df_results = pd.DataFrame(results)
        output_path = self.output_dir / "holding_sizes.csv"
        df_results.to_csv(output_path, index=False)
        logger.info(f"\nResults saved to {output_path}")
        return df_results


__all__ = ["PortfolioTuner"]
