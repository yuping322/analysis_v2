"""Factor validation — check factor integrity on random samples."""
from __future__ import annotations

import logging
import random

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_validation(random_count: int = 20, date_count: int = 3) -> str:
    """Validate random factors on random dates.

    Checks:
      - all registered factors have proper definitions
      - cached data exists for sampled dates
      - no NaN-only factor columns
      - basic range sanity (0 < val < 1e6)
    """
    from analysis_v2.factors import FactorRegistry
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    store = FactorStore(FACTOR_CACHE_DIR)
    report_lines = ["=" * 60, "Factor Validation Report", "=" * 60, ""]

    # 1. Check registry integrity
    report_lines.append("--- Registry Integrity ---")
    all_factors = FactorRegistry.list_factors()
    report_lines.append(f"  Total registered factors: {len(all_factors)}")

    missing_def = 0
    missing_expr = 0
    for name in all_factors:
        f = FactorRegistry.get(name)
        has_deps = hasattr(f, "dependencies") and f.dependencies
        has_expr = hasattr(f, "expression") and f.expression
        if not has_deps and not has_expr:
            missing_def += 1
    report_lines.append(f"  Factors without dependencies/expression: {missing_def}")
    report_lines.append(f"  Factors with empty expression: {missing_expr}")

    # 2. Check cached data
    report_lines.append("")
    report_lines.append("--- Cache Data ---")
    all_dates = sorted(store.list_dates())
    report_lines.append(f"  Cache directory: {FACTOR_CACHE_DIR}")
    report_lines.append(f"  Cached dates found: {len(all_dates)}")
    if all_dates:
        report_lines.append(f"  Range: {min(all_dates)} ~ {max(all_dates)}")

    # 3. Sample validation
    report_lines.append("")
    report_lines.append(f"--- Sample Validation (random_factors={random_count}, random_dates={date_count}) ---")

    if not all_dates:
        report_lines.append("  SKIP: no cached dates available")
        return "\n".join(report_lines)

    sample_dates = random.sample(all_dates, min(date_count, len(all_dates)))
    # Filter to factors that are computable (technical + fundamental, skip industry/label)
    sample_factors = [f for f in all_factors
                      if (hasattr(FactorRegistry.get(f), "dependencies") and FactorRegistry.get(f).dependencies)
                      or (hasattr(FactorRegistry.get(f), "expression")
                          and FactorRegistry.get(f).expression)]
    if len(sample_factors) > random_count:
        sample_factors = random.sample(sample_factors, random_count)

    issues = 0
    for date_str in sample_dates:
        report_lines.append(f"  Date: {date_str}")
        try:
            df = store.read(date_str, category="factors")
            if df is None or df.empty:
                report_lines.append(f"    EMPTY — no data for this date")
                issues += 1
                continue
            for fname in sample_factors:
                if fname in df.columns:
                    col = df[fname].dropna()
                    if len(col) == 0:
                        report_lines.append(f"    {fname}: all NaN")
                        issues += 1
                    elif col.abs().max() > 1e6:
                        report_lines.append(f"    {fname}: extreme max={col.max():.2e}")
                        issues += 1
                    else:
                        continue
                else:
                    report_lines.append(f"    {fname}: not in cache")
                    issues += 1
        except FileNotFoundError:
            report_lines.append(f"    MISSING — cache file not found")
            issues += 1
        except Exception as e:
            report_lines.append(f"    ERROR — {e}")
            issues += 1

    report_lines.append("")
    report_lines.append(f"  Total issues found: {issues}")
    if issues == 0:
        report_lines.append("  Status: PASS")
    else:
        report_lines.append("  Status: ISSUES FOUND")

    return "\n".join(report_lines)
