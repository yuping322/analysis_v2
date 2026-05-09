"""计算商业源有但我方缺的因子

用法:
    python3 analysis_factors/compute_missing.py 2024-06-04
"""
import logging
import sys
from pathlib import Path

import pandas as pd


def load_commercial(date_str: str):
    date_file = date_str.replace("-", "")
    year = date_str[:4]
    path = f"data_cache/ml_data/factors/{year}/factors_{date_file}.csv"
    df = pd.read_csv(path)
    df["symbol"] = df["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    return df


def load_our_factors(date_str: str):
    year = date_str[:4]
    path = f"data_cache/factors/{year}/{date_str}/factors.parquet"
    return pd.read_parquet(path)


def main():
    date_str = sys.argv[1] if len(sys.argv) > 1 else "2024-06-04"

    print(f"{'='*70}")
    print(f"  Missing Factor Analysis — {date_str}")
    print(f"{'='*70}")

    # 1. Load data
    comm = load_commercial(date_str)
    our = load_our_factors(date_str)

    # 2. Load registered factors + batch aliases
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS
    from analysis_v2.factors import FactorRegistry

    # Check FactorRegistry for canonical names AND aliases
    registered = set(FactorRegistry.list_factors())
    registered_lower = {f.lower() for f in registered}

    # Check batch alias map (our_name → comm_name)
    try:
        # Extract ALIAS_MAP from the method
        import inspect

        from analysis_v2.factor_compute.computer import _compute_batch_factors
        src = inspect.getsource(_compute_batch_factors)
        # Find _ALIAS_MAP dict entries
        alias_comm_names = set()
        for line in src.split("\n"):
            line = line.strip()
            if ':"' in line and line.endswith('",'):
                parts = line.split('"')
                if len(parts) >= 3:
                    alias_comm_names.add(parts[3])  # commercial name
    except Exception as e:
        logging.warning("Failed to load alias file: %s", e)
        alias_comm_names = set()

    comm_cols = set(comm.columns) - {"instrument", "trade_date", "symbol", "is_suspended", "is_st", "risk_flag", "future_return_1d", "label"}
    our_cols = set(our.columns) - {"date", "symbol"}

    # 3. Find commercial factors not in our output
    missing = sorted(comm_cols - our_cols)
    matched = sorted(comm_cols & our_cols)

    # 4. Group by status
    not_registered = []
    registered_not_batch = []
    registered_batch = []
    alias_only = []  # have batch alias but not in FactorRegistry
    for f in missing:
        in_registry = f.lower() in registered_lower or f in registered
        has_alias = f in alias_comm_names
        in_batch = f in _BATCH_COMPUTABLE_FACTORS

        if in_registry and in_batch:
            registered_batch.append(f)
        elif in_registry:
            registered_not_batch.append(f)
        elif has_alias or in_batch:
            alias_only.append(f)
        else:
            not_registered.append(f)

    print(f"\nCommercial total factors: {len(comm_cols)}")
    print(f"Our parquet factor columns: {len(our_cols)}")
    print(f"Matched (in both): {len(matched)}")
    print(f"Missing from our output: {len(missing)}")
    print(f"  Not registered / no alias: {len(not_registered)}")
    print(f"  Has batch alias (will appear after recompute): {len(alias_only)}")
    print(f"  Registered + batch path: {len(registered_batch)}")
    print(f"  Registered, individual path: {len(registered_not_batch)}")

    if not_registered:
        print(f"\n--- Truly Missing (not registered, no alias) ({len(not_registered)}) ---")
        for f in not_registered:
            print(f"  {f}")

    if alias_only:
        print(f"\n--- Has Batch Alias (will populate on recompute) ({len(alias_only)}) ---")
        for f in alias_only:
            print(f"  {f}")

    if registered_batch:
        print(f"\n--- Registered, in _BATCH_COMPUTABLE_FACTORS ({len(registered_batch)}) ---")
        for f in registered_batch:
            print(f"  {f}")

    if registered_not_batch:
        print(f"\n--- Registered, individual path ({len(registered_not_batch)}) ---")
        for f in registered_not_batch:
            print(f"  {f}")

    # 5. Show NaN cols in our parquet (columns exist but all NaN)
    nan_cols = []
    for c in our_cols:
        if our[c].isna().all():
            nan_cols.append(c)

    if nan_cols:
        nan_comm = [c for c in nan_cols if c in comm_cols]
        nan_only = [c for c in nan_cols if c not in comm_cols]
        print(f"\n--- Columns in our parquet but all NaN ({len(nan_cols)}) ---")
        if nan_comm:
            print("  (also in commercial — these need fixing):")
            for c in nan_comm:
                print(f"    {c}")
        if nan_only:
            print("  (our only — may be for other purposes):")
            for c in nan_only:
                print(f"    {c}")


if __name__ == "__main__":
    main()
