"""1-month factor comparison: Our factors vs Commercial data

Compares all overlapping dates in April 2026, aggregating results
to identify MATCH, BAD, MISSING, and NaN factors.

Usage:
    python3 analysis_factors/scripts/run_comparison_month.py
"""
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

OUR_DIR = os.path.join(PROJECT_ROOT, "data_cache/factors/2026")
COMM_DIR = os.path.join(PROJECT_ROOT, "data_cache/ml_data/factors/2026")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "analysis_factors")
REPORT_PATH = os.path.join(OUTPUT_DIR, "comparison_april2026_report.md")


def find_overlap_dates():
    our_dates = set()
    for d in os.listdir(OUR_DIR):
        if os.path.isdir(os.path.join(OUR_DIR, d)):
            our_dates.add(d)

    comm_dates = set()
    for f in os.listdir(COMM_DIR):
        if f.startswith("factors_") and f.endswith(".csv"):
            date_str = f[8:16]
            date_fmt = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
            comm_dates.add(date_fmt)

    overlap = sorted(our_dates & comm_dates)
    return [d for d in overlap if d.startswith("2026-04")]


def load_data(date_str):
    date_file = date_str.replace("-", "")
    year = date_str[:4]

    our_path = os.path.join(PROJECT_ROOT, f"data_cache/factors/{year}/{date_str}/factors.parquet")
    comm_path = os.path.join(PROJECT_ROOT, f"data_cache/ml_data/factors/{year}/factors_{date_file}.csv")

    if not os.path.exists(our_path) or not os.path.exists(comm_path):
        return None, None

    our = pd.read_parquet(our_path)
    comm = pd.read_csv(comm_path)
    comm['symbol'] = comm['instrument'].str.replace('.XSHE', '.SZ').str.replace('.XSHG', '.SH')

    return our, comm


def compute_factor_stats(our_val, comm_val):
    valid_mask = our_val.notna() & comm_val.notna()
    n_valid = valid_mask.sum()
    if n_valid < 3:
        return None

    o = our_val[valid_mask].values.astype(float)
    c = comm_val[valid_mask].values.astype(float)

    abs_diff = np.abs(o - c)
    denom = np.maximum(np.abs(c), np.abs(o))
    rel_diff = np.where(denom > 1e-10, abs_diff / denom, abs_diff)

    match_1pct = (rel_diff <= 0.01).sum()
    match_5pct = (rel_diff <= 0.05).sum()

    return {
        'n': n_valid,
        'match_1pct': match_1pct / n_valid,
        'match_5pct': match_5pct / n_valid,
        'mean_rel_diff': float(np.mean(rel_diff)),
        'median_rel_diff': float(np.median(rel_diff)),
        'our_mean': float(np.mean(o)),
        'comm_mean': float(np.mean(c)),
        'mean_abs_diff': float(np.mean(abs_diff)),
    }


def _build_alias_resolver():
    aliases = {}
    try:
        from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS
        import inspect
        source = inspect.getsource(FactorComputer._compute_batch_factors)
        in_map = False
        for line in source.split('\n'):
            line = line.strip()
            if '_ALIAS_MAP' in line:
                in_map = True
                continue
            if in_map:
                if line == '}':
                    break
                if ':"' in line and ':' in line:
                    parts = line.replace('"', '').replace(',', '').strip().split(':')
                    if len(parts) == 2:
                        our_name = parts[0].strip()
                        comm_name = parts[1].strip()
                        aliases[comm_name] = our_name
    except Exception:
        pass

    try:
        from analysis_factors.commercial_aliases import COMMERCIAL_ALIASES
        for comm_name, our_name in COMMERCIAL_ALIASES.items():
            if comm_name not in aliases:
                aliases[comm_name] = our_name
    except Exception:
        pass

    try:
        from analysis_factors.factor_mapping import ALL_MAPPINGS
        for m in ALL_MAPPINGS:
            if m.match_type == "exact" and m.our_name and m.comm_name not in aliases:
                aliases[m.comm_name] = m.our_name
    except Exception:
        pass

    reverse_aliases = {}
    for comm, our in aliases.items():
        if our not in reverse_aliases:
            reverse_aliases[our] = comm
    reverse_aliases.update({v: k for k, v in aliases.items()})

    return aliases, reverse_aliases


def _resolve_column(col_name, our_cols, comm_cols, aliases, reverse_aliases):
    """Resolve a column name to find matching columns in both datasets."""
    results = []

    # Direct match
    if col_name in our_cols and col_name in comm_cols:
        results.append(('direct', col_name, col_name))

    # Our name matches (col is commercial name, resolve to our name)
    our_equiv = aliases.get(col_name, None)
    if our_equiv and our_equiv in our_cols and col_name in comm_cols:
        results.append(('alias_to_our', our_equiv, col_name))

    # Reverse: our name matches commercial (col is our name)
    comm_equiv = reverse_aliases.get(col_name, col_name)
    if col_name in our_cols and comm_equiv in comm_cols:
        results.append(('alias_to_comm', col_name, comm_equiv))

    return results if results else None


def main():
    overlap_dates = find_overlap_dates()
    print(f"Found {len(overlap_dates)} overlapping dates in April 2026: {overlap_dates[0]} ~ {overlap_dates[-1]}")

    # per-factor aggregated stats
    factor_dates = defaultdict(list)
    factor_daily = {}

    # Track which commercial columns exist
    comm_cols_all = set()

    for date_str in overlap_dates:
        our, comm = load_data(date_str)
        if our is None:
            print(f"  Skipping {date_str}: data missing")
            continue

        # Track all commercial columns
        comm_cols = set(comm.columns) - {'instrument', 'trade_date', 'symbol', 'is_suspended', 'is_st', 'risk_flag', 'future_return_1d', 'label'}
        comm_cols_all |= comm_cols

        our_cols = set(our.columns) - {'date', 'symbol'}

        # Find overlapping columns
        overlap_cols = sorted(comm_cols & our_cols)

        our_idx = our.set_index('symbol')
        comm_idx = comm.set_index('symbol')
        common_symbols = set(our_idx.index) & set(comm_idx.index)
        our_idx = our_idx.loc[list(common_symbols)]
        comm_idx = comm_idx.loc[list(common_symbols)]

        for col in overlap_cols:
            stats = compute_factor_stats(our_idx[col], comm_idx[col])
            if stats:
                stats['date'] = date_str
                factor_dates[col].append(stats)

        if len(overlap_dates) <= 5 or overlap_dates.index(date_str) % 5 == 0:
            print(f"  {date_str}: {len(overlap_cols)} overlap columns, {len(common_symbols)} common stocks")

    # Aggregate
    print(f"\nAggregating results across {len(overlap_dates)} dates...")

    factor_summary = {}
    for factor, stats_list in factor_dates.items():
        if not stats_list:
            continue

        match_1pct_vals = [s['match_1pct'] for s in stats_list]
        match_5pct_vals = [s['match_5pct'] for s in stats_list]
        rel_diff_vals = [s['mean_rel_diff'] for s in stats_list]

        factor_summary[factor] = {
            'n_dates': len(stats_list),
            'avg_match_1pct': float(np.mean(match_1pct_vals)),
            'avg_match_5pct': float(np.mean(match_5pct_vals)),
            'avg_rel_diff': float(np.mean(rel_diff_vals)),
            'best_match_1pct': float(np.max(match_1pct_vals)),
            'worst_match_1pct': float(np.min(match_1pct_vals)),
            'our_mean': float(np.mean([s['our_mean'] for s in stats_list])),
            'comm_mean': float(np.mean([s['comm_mean'] for s in stats_list])),
        }

    # Now load a single date to get NaN/missing info
    ref_date = None
    for d in reversed(overlap_dates):
        our_ref, comm_ref = load_data(d)
        if our_ref is not None and comm_ref is not None:
            ref_date = d
            break
    if ref_date is None:
        ref_date = overlap_dates[-1]
        our_ref, comm_ref = load_data(ref_date)

    our_ref_cols = set(our_ref.columns) - {'date', 'symbol'} if our_ref is not None else set()
    comm_ref_cols = set(comm_ref.columns) - {'instrument', 'trade_date', 'symbol', 'is_suspended', 'is_st', 'risk_flag', 'future_return_1d', 'label'} if comm_ref is not None else set()

    # Classification
    matched = {}
    bad = {}
    na_in_our = {}
    missing_in_our = {}

    for col in sorted(comm_ref_cols):
        if col in factor_summary:
            fs = factor_summary[col]
            if fs['avg_match_1pct'] >= 0.9:
                matched[col] = fs
            else:
                bad[col] = fs
        elif col in our_ref_cols:
            # Column exists but all NaN
            na_pct = our_ref[col].isna().mean()
            na_in_our[col] = na_pct
        else:
            missing_in_our[col] = None

    # Count truly missing (COLUMN doesn't exist at all in our parquet)
    truly_missing = [c for c in sorted(comm_ref_cols) if c not in our_ref_cols]

    # BAD: exists in both but poor match
    # NaN: exists in our parquet but all NaN
    # Missing: column doesn't exist in our parquet
    nan_list = [c for c in sorted(na_in_our.keys())]
    bad_list = sorted(bad.keys(), key=lambda x: -bad[x]['avg_rel_diff'])

    print(f"\n{'='*70}")
    print(f"  APRIL 2026 FACTOR COMPARISON REPORT")
    print(f"  {len(overlap_dates)} trading days analyzed")
    print(f"{'='*70}")

    print(f"\nTotal commercial factors: {len(comm_ref_cols)}")
    print(f"  MATCHED (≥90% within 1%): {len(matched)}")
    print(f"  BAD (exists but poor match): {len(bad)}")
    print(f"  NaN in our parquet: {len(nan_list)}")
    print(f"  Missing column entirely: {len(truly_missing)}")

    if matched:
        print(f"\n{'─'*70}")
        print(f"  MATCHED FACTORS ({len(matched)})")
        print(f"{'─'*70}")
        for f, s in sorted(matched.items(), key=lambda x: -x[1]['avg_match_1pct']):
            print(f"  ✅ {f:<40s} match={s['avg_match_1pct']:.1%}  rel_diff={s['avg_rel_diff']:.4f}")

    if bad:
        print(f"\n{'─'*70}")
        print(f"  BAD FACTORS ({len(bad)}) — exist in both but values differ")
        print(f"{'─'*70}")
        print(f"  {'Factor':<35s} {'Match%':>8s} {'RelDiff':>8s} {'OurMean':>10s} {'CommMean':>10s}")
        print(f"  {'-'*71}")
        for f in bad_list:
            s = bad[f]
            print(f"  ❌ {f:<35s} {s['avg_match_1pct']:>7.1%} {s['avg_rel_diff']:>7.4f} {s['our_mean']:>10.4f} {s['comm_mean']:>10.4f}")

    if nan_list:
        print(f"\n{'─'*70}")
        print(f"  NaN FACTORS ({len(nan_list)}) — column exists but all/partial NaN")
        print(f"{'─'*70}")
        for f in nan_list:
            pct = na_in_our[f]
            print(f"  ⚠️  {f:<40s} NaN%={pct:.1%}")

    if truly_missing:
        print(f"\n{'─'*70}")
        print(f"  MISSING FACTORS ({len(truly_missing)}) — column not in our parquet")
        print(f"{'─'*70}")
        for f in truly_missing:
            print(f"  ❌ {f}")

    # Generate report
    print(f"\nGenerating report to {REPORT_PATH}...")
    write_report(overlap_dates, matched, bad, nan_list, truly_missing, bad_list, factor_summary)
    print("Done!")


def write_report(dates, matched, bad, nan_list, truly_missing, bad_list, factor_summary):
    lines = []
    lines.append("# April 2026 Factor Comparison Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"**Period:** {dates[0]} ~ {dates[-1]} ({len(dates)} trading days)")
    lines.append("")

    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"| Category | Count |")
    lines.append(f"|----------|------:|")
    lines.append(f"| Total commercial factors compared | {len(matched) + len(bad) + len(nan_list) + len(truly_missing)} |")
    lines.append(f"| ✅ Matched (≥90% within 1%) | {len(matched)} |")
    lines.append(f"| ❌ Bad (exist in both but differ) | {len(bad)} |")
    lines.append(f"| ⚠️  NaN in our parquet (not computed) | {len(nan_list)} |")
    lines.append(f"| ❌ Missing from our parquet entirely | {len(truly_missing)} |")
    lines.append("")

    if matched:
        lines.append("## ✅ Matched Factors")
        lines.append("")
        lines.append("| Factor | Avg Match% | Avg RelDiff | Our Mean | Comm Mean |")
        lines.append("|--------|----------:|----------:|--------:|----------:|")
        for f, s in sorted(matched.items(), key=lambda x: -x[1]['avg_match_1pct']):
            lines.append(f"| {f} | {s['avg_match_1pct']:.1%} | {s['avg_rel_diff']:.4f} | {s['our_mean']:.4f} | {s['comm_mean']:.4f} |")
        lines.append("")

    if bad:
        lines.append("## ❌ Bad Factors (Significant Differences)")
        lines.append("")
        lines.append("These factors exist in both datasets but the values differ significantly:")
        lines.append("")
        lines.append("| Factor | Avg Match% | Avg RelDiff | Our Mean | Comm Mean |")
        lines.append("|--------|----------:|----------:|--------:|----------:|")
        for f in bad_list:
            s = bad[f]
            lines.append(f"| {f} | {s['avg_match_1pct']:.1%} | {s['avg_rel_diff']:.4f} | {s['our_mean']:.4f} | {s['comm_mean']:.4f} |")
        lines.append("")

    if nan_list:
        lines.append("## ⚠️ NaN in Our Parquet (Not Computed)")
        lines.append("")
        lines.append("These columns exist in our parquet but values are all/partially NaN:")
        lines.append("")
        for f in sorted(nan_list):
            lines.append(f"- `{f}`")
        lines.append("")

    if truly_missing:
        lines.append("## ❌ Missing From Our Parquet")
        lines.append("")
        lines.append("These commercial factors have no corresponding column in our parquet:")
        lines.append("")
        for f in truly_missing:
            lines.append(f"- `{f}`")
        lines.append("")

    lines.append("## Summary by Status")
    lines.append("")
    lines.append(f"- **Matched**: {len(matched)} factors — values consistent across datasets")
    lines.append(f"- **Bad**: {len(bad)} factors — need formula or data source investigation")
    lines.append(f"- **NaN**: {len(nan_list)} factors — computation pipeline didn't produce values")
    lines.append(f"- **Missing**: {len(truly_missing)} factors — not yet implemented in our system")
    lines.append("")

    report = "\n".join(lines)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"  Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
