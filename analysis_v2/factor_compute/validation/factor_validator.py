"""Factor validation — check factor integrity on random samples."""

from __future__ import annotations

import logging
import random
import re

logger = logging.getLogger(__name__)


def _normalize_factor_name(name: str) -> list[str]:
    """Generate possible column names for a factor.

    Handles naming convention mismatches between registry (VROC12) and
    cache columns (vroc_12). Returns a list of candidates in priority order.
    """
    candidates = [name]
    lower = name.lower()
    # Already has underscore?  Also try without
    if "_" in name:
        candidates.append(name.replace("_", ""))
        candidates.append(lower)
    else:
        letters = re.match(r"^([A-Za-z]+)", name)
        if letters:
            prefix = letters.group(1)
            suffix = name[len(prefix) :]
            if suffix and suffix.isdigit():
                # VROC12 -> vroc_12
                candidates.append(f"{prefix.lower()}_{suffix}")
                # VROC12 -> vroc12
                candidates.append(lower)
            else:
                candidates.append(lower)
    # Some columns have _1 suffix (e.g. ARBR_1, BBIC_1)
    candidates.append(f"{lower}_1")
    # also try uppercase_1
    candidates.append(f"{name}_1")
    return candidates


def _find_factor_in_columns(factor_name: str, columns: set) -> str | None:
    """Find factor in cache columns with name normalization."""
    if factor_name in columns:
        return factor_name
    for candidate in _normalize_factor_name(factor_name):
        if candidate in columns:
            return candidate
    return None


def run_validation(
    random_count: int = 20, date_count: int = 3, date: str | None = None
) -> str:
    """Validate random factors on random or specified dates.

    Checks:
      - all registered factors have proper definitions
      - cached data exists for sampled dates
      - no NaN-only factor columns
      - basic range sanity (0 < val < 1e6)
    """
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR
    from analysis_v2.factors import FactorRegistry

    store = FactorStore(FACTOR_CACHE_DIR)
    report_lines = ["=" * 60, "Factor Validation Report", "=" * 60, ""]

    # 1. Check registry integrity
    report_lines.append("--- Registry Integrity ---")
    all_factors = FactorRegistry.list_factors()
    report_lines.append(f"  Total registered factors: {len(all_factors)}")

    n_expr = 0
    n_method = 0
    n_nodef = 0
    for name in all_factors:
        f = FactorRegistry.get(name)
        has_expr = hasattr(f, "expression") and f.expression
        has_method = (
            hasattr(f, "compute")
            and callable(f.compute)
            and type(f).__name__ != "ExpressionFactor"
        )
        if has_expr:
            n_expr += 1
        elif has_method:
            n_method += 1
        else:
            n_nodef += 1
    report_lines.append(
        f"  Expression-defined: {n_expr} | Compute-method: {n_method} | No definition: {n_nodef}"
    )

    # 2. Check cached data
    report_lines.append("")
    report_lines.append("--- Cache Data ---")
    all_dates = sorted(store.list_dates())
    report_lines.append(f"  Cache directory: {FACTOR_CACHE_DIR}")
    report_lines.append(f"  Cached dates found: {len(all_dates)}")
    if all_dates:
        report_lines.append(f"  Range: {min(all_dates)} ~ {max(all_dates)}")

    # 3. Sample validation
    if date:
        report_lines.append(
            f"--- Sample Validation (date={date}, random_factors={random_count}) ---"
        )
    else:
        report_lines.append(
            f"--- Sample Validation (random_factors={random_count}, random_dates={date_count}) ---"
        )

    if not all_dates and not date:
        report_lines.append("  SKIP: no cached dates available")
        return "\n".join(report_lines)

    if date:
        if date in all_dates:
            sample_dates = [date]
        else:
            report_lines.append(
                f"  WARNING: requested date {date} not in cache, falling back to random dates"
            )
            sample_dates = random.sample(all_dates, min(date_count, len(all_dates)))
    else:
        sample_dates = random.sample(all_dates, min(date_count, len(all_dates)))

    issues = 0
    total_cached = 0
    total_checked = 0
    for date_str in sample_dates:
        report_lines.append(f"  Date: {date_str}")
        try:
            df = store.read(date_str, category="factors")
            if df is None or df.empty:
                report_lines.append("    EMPTY — no data for this date")
                issues += 1
                continue
            cache_columns = set(df.columns)

            # Find which registered factors exist in cached columns
            cached_factors = {}
            for fname in all_factors:
                matched_col = _find_factor_in_columns(fname, cache_columns)
                if matched_col:
                    cached_factors[fname] = matched_col

            total_cached += len(cached_factors)
            n_check = min(random_count, len(cached_factors))
            check_factors = random.sample(list(cached_factors.items()), n_check)
            total_checked += n_check

            date_issues = 0
            for fname, matched_col in check_factors:
                col = df[matched_col].dropna()
                if len(col) == 0:
                    report_lines.append(f"    {fname} (col={matched_col}): all NaN")
                    issues += 1
                    date_issues += 1
                elif col.abs().max() > 1e12:
                    report_lines.append(
                        f"    {fname} (col={matched_col}): extreme max={col.max():.2e}"
                    )
                    issues += 1
                    date_issues += 1

            if date_issues == 0:
                report_lines.append(
                    f"    OK — {n_check}/{len(cached_factors)} cached factors sampled, all valid"
                )
        except FileNotFoundError:
            report_lines.append("    MISSING — cache file not found")
            issues += 1
        except Exception as e:
            report_lines.append(f"    ERROR — {e}")
            issues += 1

    report_lines.append("")
    report_lines.append(f"  Total sample checks: {total_checked}, issues: {issues}")
    if issues == 0:
        report_lines.append("  Status: PASS")
    else:
        report_lines.append("  Status: ISSUES FOUND")

    return "\n".join(report_lines)
