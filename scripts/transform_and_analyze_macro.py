"""
Step 1: Transform per-factor → per-date (traditional) format
Step 2: Analyze factor values

Output: data_cache/temp/macro_factors/YYYY/YYYY-MM-DD/macro_factors.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


INPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "macro_factors"
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "macro_factors"

# Layer 1 pure macro factors
L1_DIR = INPUT_DIR / "layer1_pure"
L1_FILES = sorted(L1_DIR.glob("*.parquet")) if L1_DIR.exists() else []

# Layer 2 regime factors
L2_DIR = INPUT_DIR / "layer2_regime"
L2_FILES = sorted(L2_DIR.glob("*.parquet")) if L2_DIR.exists() else []

# Layer 3 sensitivity (oil_beta for now)
L3_DIR = INPUT_DIR / "layer3_sensitivity"
L3_FILES = sorted(L3_DIR.rglob("*.parquet")) if L3_DIR.exists() else []


def transform_to_day_format():
    """Convert per-factor files to per-date traditional format"""
    out_root = OUTPUT_DIR / "by_date"

    # === Layer 1 & 2: Pure macro (same value for all symbols) ===
    all_pure = {}
    for path in L1_FILES + L2_FILES:
        name = path.stem
        df = pd.read_parquet(path)
        if "date" in df.columns and name not in df.columns:
            s = df.set_index("date").iloc[:, 0]
        elif not df.index.name and name in df.columns:
            s = df[name]
        else:
            s = df.iloc[:, 0] if df.shape[1] == 1 else df[name]
            if df.index.name == "date" or df.index.name is not None:
                pass  # index already date
            else:
                s.index = pd.to_datetime(s.index)
        s.name = name
        all_pure[name] = s.dropna()

    if not all_pure:
        print("[WARN] No Layer 1/2 data found")
        return

    # Combine all pure macro factors into one DataFrame
    # Deduplicate each series first (forward-fill can create dupes)
    for name in list(all_pure.keys()):
        s = all_pure[name]
        if s.index.duplicated().any():
            all_pure[name] = s[~s.index.duplicated(keep="last")]
    combined = pd.DataFrame(all_pure)
    combined.index.name = "date"
    combined = combined[combined.index >= "2026-01-01"]

    # Write per-date files
    dates = combined.index.unique()
    count = 0
    for dt in dates:
        date_str = dt.strftime("%Y-%m-%d")
        year_dir = out_root / date_str[:4] / date_str
        year_dir.mkdir(parents=True, exist_ok=True)
        path = year_dir / "macro_factors.parquet"

        # One row: date, symbol="", all factor values
        row = {"date": date_str, "symbol": ""}
        row.update({k: v for k, v in combined.loc[dt].items() if pd.notna(v)})
        pdf = pd.DataFrame([row])
        pdf.to_parquet(path, index=False, compression="snappy")
        count += 1

    print(f"[OK] Layer 1+2: {count} day files, {len(all_pure)} factors each")

    # === Layer 3: Sensitivity (one row per symbol per date) ===
    if not L3_FILES:
        print("[OK] Layer 3: no data")
        return

    all_sens = {}
    for path in L3_FILES:
        stem = path.stem
        parts = stem.split("_")
        factor_name = "_".join(parts[:-2])
        sym = f"{parts[-2]}.{parts[-1]}"
        df = pd.read_parquet(path)
        val = df[factor_name] if factor_name in df.columns else df.iloc[:, 0]
        val.index = (
            pd.to_datetime(val.index)
            if not isinstance(val.index, pd.DatetimeIndex)
            else val.index
        )
        val.name = sym
        all_sens.setdefault(factor_name, []).append(val)

    for fname, series_list in all_sens.items():
        combined_sens = pd.concat(series_list, axis=1)
        combined_sens.index.name = "date"
        combined_sens = combined_sens[combined_sens.index >= "2026-01-01"]

        sens_count = 0
        for dt in combined_sens.index:
            date_str = dt.strftime("%Y-%m-%d")
            year_dir = out_root / date_str[:4] / date_str
            year_dir.mkdir(parents=True, exist_ok=True)
            path = year_dir / f"{fname}.parquet"

            row_data = {"date": date_str}
            row_data.update(
                {
                    sym: combined_sens.loc[dt, sym]
                    for sym in combined_sens.columns
                    if pd.notna(combined_sens.loc[dt, sym])
                }
            )
            pdf = pd.DataFrame([row_data])
            pdf.to_parquet(path, index=False, compression="snappy")
            sens_count += 1

        print(
            f"[OK] Layer 3 {fname}: {sens_count} day files, {len(series_list)} symbols"
        )

    total = sum(1 for _ in out_root.rglob("*.parquet"))
    print(f"\n[OK] Total: {total} parquet files in day format")
    print(f"     Location: {out_root}")


def analyze_factor_values():
    """Analyze computed macro factor values"""
    print("\n" + "=" * 70)
    print("MACRO FACTOR VALUE ANALYSIS")
    print("=" * 70)

    all_series = {}

    # Read Layer 1&2
    for path in L1_FILES + L2_FILES:
        name = path.stem
        df = pd.read_parquet(path)
        s = df.iloc[:, 0] if df.shape[1] == 1 else df[name]
        s.name = name
        all_series[name] = s.dropna()

    if not all_series:
        print("[WARN] No data to analyze")
        return

    for name in list(all_series.keys()):
        s = all_series[name]
        if s.index.duplicated().any():
            all_series[name] = s[~s.index.duplicated(keep="last")]

    combined = pd.DataFrame(all_series)
    combined = combined[combined.index >= "2023-01-01"]
    print(f"Total trading days: {len(combined)}")
    print(f"Factors available: {len(combined.columns)}")

    # 1. Summary Statistics
    print("\n--- 1. DESCRIPTIVE STATISTICS ---")
    stats = combined.describe().T
    stats = stats[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats.index.name = "factor"
    print(stats.round(4).to_string())

    # 2. Correlation Analysis
    print("\n--- 2. FACTOR CORRELATIONS (|r| > 0.6) ---")
    corr = combined.corr()
    corr_triu = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = [
        (corr_triu.columns[i], corr_triu.index[j], corr_triu.iloc[i, j])
        for i in range(len(corr_triu.columns))
        for j in range(len(corr_triu.index))
        if abs(corr_triu.iloc[i, j]) > 0.6
    ]
    pairs.sort(key=lambda x: -abs(x[2]))
    if pairs:
        print(f"{'Factor A':<30} {'Factor B':<30} {'Corr':>8}")
        print("-" * 70)
        for a, b, c in pairs[:20]:
            print(f"{a:<30} {b:<30} {c:>8.4f}")
    else:
        print("(No strong correlations > 0.6)")

    # 3. 2026 Data Summary
    print("\n--- 3. 2026 YEAR SUMMARY ---")
    d2026 = combined[combined.index >= "2026-01-01"]
    print(f"2026 trading days: {len(d2026)}")
    s2026 = d2026.describe().T[["count", "mean", "std", "min", "max"]]
    s2026.index.name = "factor"
    print(s2026.round(4).to_string())

    # 4. Level vs Change analysis
    print("\n--- 4. FACTOR RELATIONSHIPS ---")
    if "cpi_yoy" in combined.columns and "ppi_yoy" in combined.columns:
        gap = combined["cpi_yoy"] - combined["ppi_yoy"]
        print(
            f"CPI-PPI gap: mean={gap.mean():.2f}%, latest={gap.dropna().iloc[-1]:.2f}%"
        )

    if "m1_yoy" in combined.columns and "m2_yoy" in combined.columns:
        spread = combined["m1_yoy"] - combined["m2_yoy"]
        print(
            f"M1-M2 spread: mean={spread.mean():.2f}%, latest={spread.dropna().iloc[-1]:.2f}%"
        )

    if "bond_yield_10y" in combined.columns and "bond_yield_1y" in combined.columns:
        spread = combined["bond_yield_10y"] - combined["bond_yield_1y"]
        print(
            f"10Y-1Y spread: mean={spread.mean():.2f}%, latest={spread.dropna().iloc[-1]:.2f}%"
        )

    # 5. Identify extreme values
    print("\n--- 5. EXTREME VALUES (beyond 3-sigma) ---")
    for col in combined.columns:
        s = combined[col].dropna()
        if len(s) < 10:
            continue
        mean, std = s.mean(), s.std()
        extreme = s[(s > mean + 3 * std) | (s < mean - 3 * std)]
        if len(extreme) > 0:
            print(
                f"  {col}: {len(extreme)} extreme dates, "
                f"latest extreme: {extreme.index[-1].date() if len(extreme) > 0 else 'none'} = {extreme.iloc[-1]:.4f} "
                f"(mean={mean:.4f}, std={std:.4f})"
            )

    # 6. Regime distribution (if available)
    print("\n--- 6. REGIME DISTRIBUTION (2026) ---")
    for rname in [
        "inflation_regime",
        "growth_regime",
        "liquidity_regime",
        "cycle_phase",
    ]:
        if rname in d2026.columns:
            dist = d2026[rname].value_counts().sort_index()
            regime_labels = {
                "inflation_regime": {0: "通缩", 1: "温和", 2: "过热"},
                "growth_regime": {0: "减速", 1: "平稳", 2: "加速"},
                "liquidity_regime": {0: "紧缩", 1: "中性", 2: "宽松"},
                "cycle_phase": {0: "衰退", 1: "复苏", 2: "过热", 3: "滞胀"},
            }
            labels = regime_labels.get(rname, {})
            print(f"  {rname}:")
            for k, v in dist.items():
                label = labels.get(int(k), "")
                pct = v / len(d2026) * 100
                print(f"    {int(k)} {label}: {v} days ({pct:.1f}%)")


if __name__ == "__main__":
    transform_to_day_format()
    analyze_factor_values()
