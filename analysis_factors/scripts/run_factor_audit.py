"""Audit which registered factors are actually computed vs missing in parquet output."""
import sys
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
from collections import defaultdict

import pandas as pd

from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS
from analysis_v2.factor_compute.config import ALL_FACTORS
from analysis_v2.factors import FactorRegistry

_BATCH_COMPUTABLE_FACTORS_SET = set(_BATCH_COMPUTABLE_FACTORS)

# --- Load parquet columns ---
df = pd.read_parquet("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors/2024/2024-06-04/factors.parquet")
parquet_cols = set(df.columns) - {"date", "symbol"}
print("=== PARQUET OUTPUT ===")
print(f"Total factor columns in parquet: {len(parquet_cols)}")
print(f"Parquet columns: {sorted(parquet_cols)[:20]}...")
print()

# --- Load registered factors (with categories) ---
all_registered = FactorRegistry.list_factors()
print("=== FACTOR REGISTRY ===")
print(f"Total registered factors: {len(all_registered)}")

reg_by_cat = defaultdict(list)
reg_cats = {}
for f in all_registered:
    try:
        inst = FactorRegistry.get(f)
        cat = inst.category if inst else "unknown"
    except Exception:
        cat = "unknown"
    reg_by_cat[cat].append(f)
    reg_cats[f] = cat

# Print categories
print("\nCategories distribution:")
for cat, factors in sorted(reg_by_cat.items(), key=lambda x: -len(x[1])):
    print(f"  {cat}: {len(factors)}")

# --- What ALL_FACTORS selects ---
computed_set = set(ALL_FACTORS)
print(f"\nALL_FACTORS (after excluding intraday, ai_, qlib_alpha, alpha): {len(computed_set)}")

# --- Cross reference ---
in_parquet = computed_set & parquet_cols
not_in_parquet = computed_set - parquet_cols
extra_in_parquet = parquet_cols - computed_set

print("\n=== CROSS-REFERENCE ===")
print(f"In ALL_FACTORS AND in parquet: {len(in_parquet)}")
print(f"In ALL_FACTORS but NOT in parquet: {len(not_in_parquet)}")
print(f"In parquet but NOT in ALL_FACTORS: {len(extra_in_parquet)}")
if extra_in_parquet:
    print(f"  Extra in parquet: {sorted(extra_in_parquet)}")

# --- Missing factors grouped by category ---
missing_by_cat = defaultdict(list)
for f in sorted(not_in_parquet):
    cat = reg_cats.get(f, "unknown")
    missing_by_cat[cat].append(f)

print("\n=== MISSING FACTORS BY CATEGORY ===")
total_by_reason = defaultdict(int)
for cat in sorted(missing_by_cat.keys()):
    factors = missing_by_cat[cat]
    print(f"\n  {cat}: {len(factors)} missing")
    for f in factors:
        if f in _BATCH_COMPUTABLE_FACTORS_SET:
            reason = "in _BATCH_COMPUTABLE_FACTORS (should be batch-computed, possibly runtime fail)"
        else:
            reason = "not in _BATCH_COMPUTABLE_FACTORS (goes through individual FactorRegistry path)"
        print(f"    {f} — {reason}")
        total_by_reason[reason] += 1

# --- Factors excluded from ALL_FACTORS entirely ---
print("\n=== FACTORS EXCLUDED FROM ALL_FACTORS ===")
excluded_cats = defaultdict(list)
excluded_prefix = defaultdict(list)
for f in all_registered:
    if f in computed_set:
        continue
    cat = reg_cats.get(f, "unknown")
    if cat == "intraday":
        excluded_cats["intraday"].append(f)
    elif f.startswith("ai_"):
        excluded_prefix["ai_"].append(f)
    elif f.startswith("qlib_alpha"):
        excluded_prefix["qlib_alpha"].append(f)
    elif f.startswith("alpha"):
        excluded_prefix["alpha"].append(f)

for reason, factors in excluded_cats.items():
    print(f"  Category '{reason}': {len(factors)} factors")
    print(f"    E.g.: {sorted(factors)[:5]}")
for prefix, factors in sorted(excluded_prefix.items()):
    print(f"  Prefix '{prefix}*': {len(factors)} factors")

# --- Which financial/commercial factors are NOT in output ---
FINANCIAL_CATEGORIES = {"financial", "quality", "valuation", "growth", "barra", "analyst", "northbound", "events", "macro", "multi_factor"}
print("\n=== FINANCIAL/COMMERCIAL FACTORS NOT IN OUTPUT ===")
financial_missing = [(f, reg_cats.get(f,"?")) for f in sorted(not_in_parquet) if reg_cats.get(f,"") in FINANCIAL_CATEGORIES]
if not financial_missing:
    print("  (none - all financial factors are in output)")
else:
    for f, cat in financial_missing:
        print(f"  {f} ({cat})")

# --- Ratios per category ---
print("\n=== COMPUTED vs MISSING per Category ===")
for cat in sorted(reg_by_cat.keys()):
    total = len(reg_by_cat[cat])
    # How many of this category end up in ALL_FACTORS?
    in_all = len([f for f in reg_by_cat[cat] if f in computed_set])
    in_parq = len([f for f in reg_by_cat[cat] if f in parquet_cols])
    missing = total - in_parq
    if total > 0:
        print(f"  {cat:25s}  registered={total:4d}  in_all_factors={in_all:4d}  in_parquet={in_parq:4d}  missing={missing:4d}")

# --- Summary ---
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"Registered factors:                              {len(all_registered):4d}")
print(f"ALL_FACTORS (after intraday/ai/qlib/alpha excl): {len(computed_set):4d}")
print(f"  Actually in parquet:                           {len(in_parquet):4d}")
print(f"  Missing from parquet:                          {len(not_in_parquet):4d}")
print(f"Extra in parquet (flatten/individual extras):    {len(extra_in_parquet):4d}")
print(f"Excluded from ALL_FACTORS:                       {sum(len(v) for v in excluded_cats.values()) + sum(len(v) for v in excluded_prefix.values()):4d}")
print(f"  → intraday category:                           {len(excluded_cats.get('intraday',[])):4d}")
print(f"  → ai_* prefix:                                 {len(excluded_prefix.get('ai_',[])):4d}")
print(f"  → qlib_alpha* prefix:                          {len(excluded_prefix.get('qlib_alpha',[])):4d}")
print(f"  → alpha* prefix (alpha101+alpha191):           {len(excluded_prefix.get('alpha',[])):4d}")
