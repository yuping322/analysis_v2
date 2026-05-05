#!/usr/bin/env python3
"""Simple factor validation script"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import random
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Mock Data Source
# ============================================================================
class MockDataSource:
    """Simple mock data source"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rand = random.Random(seed)
        self._np_rand = np.random.RandomState(seed)

    def _generate_dates(self, end_date: Optional[str] = None, count: int = 200) -> pd.DatetimeIndex:
        if end_date is None:
            end_date = datetime.now()
        else:
            end_date = pd.to_datetime(end_date)
        dates = []
        current = end_date - timedelta(days=count * 2)
        while len(dates) < count and current <= end_date:
            if current.weekday() < 5:
                dates.append(current)
            current += timedelta(days=1)
        return pd.DatetimeIndex(dates)

    def get_stock_daily(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        **kwargs
    ) -> pd.DataFrame:
        if count is None:
            count = 200
        dates = self._generate_dates(end_date, count)
        base_price = 10 + self._np_rand.rand() * 90
        prices = self._np_rand.randn(len(dates)).cumsum() + base_price
        prices = np.clip(prices, 1, 1000)
        df = pd.DataFrame(index=dates)
        df['open'] = prices + self._np_rand.randn(len(dates)) * 0.5
        df['high'] = np.maximum(df['open'], prices + self._np_rand.rand(len(dates)) * 1)
        df['low'] = np.minimum(df['open'], prices - self._np_rand.rand(len(dates)) * 1)
        df['close'] = prices
        df['volume'] = self._np_rand.randint(100000, 100000000, len(dates))
        df['amount'] = df['close'] * df['volume']
        df['turnover_rate'] = self._np_rand.rand(len(dates)) * 0.2
        return df


# Set up mock data source
try:
    from alt_data_pipeline.data.abstract_data_source import DataSourceContext
    mock_ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(mock_ds)
    logger.info("Set mock data source")
except Exception as e:
    logger.warning(f"Could not set data source: {e}")


# ============================================================================
# Load Factors
# ============================================================================
try:
    # Import all factor modules
    from alt_data_pipeline.factors import (
        technical,
        momentum,
        risk,
        style_value,
        style_growth,
        style_quality,
        financials,
        northbound,
        custom,
        sentiment,
        barra,
        qlib_alpha,
        volume,
        technical_talib,
        candlestick,
        volatility_extended,
        money_flow,
        price_position,
        volume_extended,
        trend_efficiency,
        return_derived,
        gs_quant_factors,
        qlib_factors,
        analyst,
        events,
        macro,
        industry,
    )
    from alt_data_pipeline.factors.base import FactorRegistry

    all_factor_names = FactorRegistry.list_factors()
    logger.info(f"Loaded {len(all_factor_names)} factors")

except Exception as e:
    logger.error(f"Failed to load factors: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


# ============================================================================
# Validation
# ============================================================================
def validate_factor(factor, symbol: str, end_date: str) -> Dict[str, Any]:
    """Validate a single factor"""
    result = {
        "name": factor.name,
        "category": getattr(factor, "category", "unknown"),
        "status": "PASS",
        "errors": [],
        "warnings": []
    }
    try:
        value = factor.compute(symbol, end_date=end_date)
        if value is None:
            result["status"] = "P2"
            result["warnings"].append("Returned None")
        elif isinstance(value, (pd.Series, pd.DataFrame)):
            if len(value) == 0:
                result["status"] = "P2"
                result["warnings"].append("Returned empty")
        else:
            result["status"] = "P1"
            result["errors"].append(f"Returned {type(value)}, expected Series/DataFrame")
    except Exception as e:
        result["status"] = "P0"
        result["errors"].append(f"Exception: {str(e)}")
    return result


def main():
    # Configuration
    random.seed(42)
    test_symbol = "000001.XSHE"
    test_dates = ["2025-06-01", "2025-03-01", "2024-12-01"]
    num_samples = min(20, len(all_factor_names))
    sampled_factor_names = random.sample(all_factor_names, num_samples)
    logger.info(f"Sampled factors: {sampled_factor_names}")

    # Run validation
    results = []
    for factor_name in sampled_factor_names:
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            logger.warning(f"Could not get factor: {factor_name}")
            continue
        for date in test_dates:
            result = validate_factor(factor, test_symbol, date)
            result["date"] = date
            results.append(result)

    # Generate report
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    report_path = os.path.join(os.path.dirname(__file__), "docs", f"factor-validation-{timestamp}.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # Write report
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Factor Validation Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Summary stats
        status_counts: Dict[str, int] = {}
        for r in results:
            status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        f.write("## Summary\n\n")
        for status, count in status_counts.items():
            f.write(f"- {status}: {count}\n")
        f.write("\n")

        # Errors
        f.write("## Issues\n\n")
        for r in results:
            if r["status"] != "PASS":
                f.write(f"### {r['name']} ({r['category']}) - {r['date']}\n\n")
                for err in r["errors"]:
                    f.write(f"- Error: {err}\n")
                for warn in r["warnings"]:
                    f.write(f"- Warning: {warn}\n")
                f.write("\n")

    logger.info(f"Report written to {report_path}")
    print(f"\nValidation complete! Report: {report_path}")

    # Print summary to console
    print("\nSummary:")
    for r in results:
        print(f"{r['name']:30} {r['category']:20} {r['status']:10} {r['date']}")


if __name__ == "__main__":
    main()
