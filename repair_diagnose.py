"""Diagnose the root causes of the 5 issues in full_eval trend/splitting."""

import pandas as pd

# Paths
EVAL_DIR = (
    "/Users/fengzhi/Downloads/git2/analysis_v2/"
    "data_cache/temp/evaluation/evaluation_full-scan_20260726_172757_b9ea17"
)
STYLE_DATA = "/Users/fengzhi/Downloads/git2/analysis_v2/data_style_fix.md"

CSV = pd.read_csv(f"{EVAL_DIR}/full_eval.csv")
TREND_CSV = pd.read_csv(f"{EVAL_DIR}/trend_half_split.csv")

STYLES = [
    {"class": "champion", "label": "champion (★)"},
    {"class": "gate-pass", "label": "gate-pass (✓)"},
    {"class": "dedup", "label": "dedup-dropped"},
    {"class": "trend-up", "label": "trend-up"},
    {"class": "trend-down", "label": "trend-down"},
    {"class": "empty-h1", "label": "empty-h1"},
    {"class": "empty-h2", "label": "empty-h2"},
]

ARTIFACTS = {
    "gate_results": f"{EVAL_DIR}/gate_results.csv",
    "champions": f"{EVAL_DIR}/champions_dedup.csv",
    "high_corr_pairs": f"{EVAL_DIR}/high_corr_pairs.csv",
    "trend_half_split": f"{EVAL_DIR}/trend_half_split.csv",
}
STYLE_PROPERTIES = {
    "champion": "background: #fff7e6",
    "gate-pass": "background: #f0faef",
    "dedup": "background: #f5f5f5; opacity: 0.7",
    "trend-up": "color: #389e0d",
    "trend-down": "color: #cf1322",
    "empty-h1": "background: #fffbe6",
    "empty-h2": "background: #f0f5ff",
}

print("=== ISSUE 1: Coverage threshold at 0.3 too permissive ===")
low_cov = CSV[(CSV["coverage_stock"] >= 0) & (CSV["coverage_stock"] < 0.5)]
print(
    f"Factors with coverage 0.3-0.5 (currently passing gate): {len(low_cov[low_cov['gate_pass']])}"
)
print(f"Factors with coverage < 0.3: {len(CSV[CSV['coverage_stock'] < 0.3])}")
print()

print("=== ISSUE 2: Half-split trend degradation ===")
top_trend = TREND_CSV.head(30)
print("Top 30 trend factors and their delta_ir:")
for _, row in top_trend.iterrows():
    flag = ""
    if row.get("empty_h1") == 1 or row.get("empty_h2") == 1:
        flag = " [EMPTY HALF]"
    elif pd.notna(row.get("delta_ir")) and row["delta_ir"] < -0.5:
        flag = " [DEGRADED >0.5]"
    elif pd.notna(row.get("delta_ir")) and row["delta_ir"] > 0.5:
        flag = " [IMPROVED >0.5]"
    print(
        f"  {row['factor']:15s} H1={row.get('ir_h1', 'NA'):.3f} "
        f"H2={row.get('ir_h2', 'NA'):.3f} "
        f"Δ={row.get('delta_ir', 'NA')} "
        f"n_h2_rates={row.get('n_h2', 'NA')}{flag}"
    )
print()

print("=== ISSUE 3: Half-split empty halves ===")
empty_h1 = TREND_CSV[TREND_CSV.get("empty_h1", 0) == 1]
empty_h2 = TREND_CSV[TREND_CSV.get("empty_h2", 0) == 1]
print(f"Factors with empty H1: {len(empty_h1)}")
print(f"Factors with empty H2: {len(empty_h2)}")
print("Empty H2 factors:", empty_h2["factor"].tolist()[:20])
print()

print("=== ISSUE 4: Champions instability ===")
champions_raw = pd.read_csv(f"{EVAL_DIR}/champions_dedup.csv")
kept = champions_raw[champions_raw["kept"].notna()]["kept"].tolist()
print(f"Current champions ({len(kept)}): {kept}")
print()

print("=== ISSUE 5: p_value = 0 for many factors ===")
p0 = CSV[CSV["ic_p_value"] == 0]
print(f"Factors with p_value exactly 0: {len(p0)}")
print("These factors:", p0["factor"].tolist())
print()

print("=== Root Cause Analysis ===")
print()
print("1. COVERAGE_THRESHOLD = 0.3")
print("   - Used in gate evaluation script (_full_eval_v5.py) line 706")
print("   - Used in server-side trend split logic (trend_half_split.py) line 156")
print()
print("   Fix A: Raise COVERAGE_THRESHOLD to 0.5 for gate_pass criteria.")
print("   Rationale: IR-based strategies need broad market coverage.")
print(
    f"   Impact: {len(CSV[(CSV['coverage_stock'] < 0.5) & (CSV['gate_pass'])])}"
    f" gate-passed factors will be excluded.\n"
)
print("   Fix B (optional): Add COVERAGE_TREND_THRESHOLD = 0.4 for trend-split.")
print("   Rationale: trend split requires even more data to be meaningful.")
print()

print("2. HALF_SPLIT_DEGRADATION")
print("   Root cause: date midpoint split at 2026-04-15 cuts through data voids.")
print(
    "   Many factors (especially EMA-based) have NO DATA from mid-April to early May."
)
print(
    "   When H2 starts in a data-void period, median stocks per day drops from ~4300 to ~88."
)
print()
print("   Fix A: Replace fixed date-midpoint split with 'valid-half' split.")
print(
    "   Algorithm: sort dates by per-day stock coverage DESC, find midpoint by valid date count."
)
print("   This ensures both halves have similar data availability.")
print()
print(
    "   Fix B: For factors with asymmetric data availability, drop trend split entirely."
)
print(
    "   Add gate: if H2 median stocks / H1 median stocks < 0.3, mark trend as unreliable."
)
print()

print("3. HALF_SPLIT EMPTY_HALVES")
print("   Root cause: MIN_MEDIAN_STOCKS_PER_DATE = 30 threshold too low.")
print(
    "   When 0 stocks available on some dates but >30 on others, trend split still runs"
)
print("   on the sparse subset, producing highly biased IC estimates.")
print()
print("   Fix: Raise MIN_MEDIAN_STOCKS_PER_DATE to 500 (or 10% of universe).")
print(
    "   This ensures trend split only runs when there's truly sufficient cross-section."
)
print()

print("4. GATE ALPHA CONFLATION")
print("   Root cause: current gate uses a fixed 5e-5 alpha across all factor counts.")
print("   When n_champions varies between runs, p_value significance changes.")
print()
print("   Fix: Use FDR-controlled alpha (Benjamini-Hochberg) instead of Bonferroni.")
print("   BH-FDR is less conservative and adapts to the actual number of tests.")
print()

print("5. CHAMPIONS INSTABILITY")
print("   Root cause: Champions are selected by p_value threshold, which is highly")
print("   sensitive to the number of passing factors (n_gate_pass changes).")
print()
print("   Fix: Replace p_value-based champion selection with IR + stability ranking.")
print(
    "   Champions should require: |IR| > 0.5 AND trend_delta_ir > -0.3 AND coverage > 0.5"
)
print()

print("=== Style class fix plan ===")
print("Current style classes in the HTML renderer have conflicts:")
print("  'empty-h1'/'empty-h2' → FN matches 'empty' class, but FN is a function object")
print(
    "  This causes empty cells to render as 'Function &lt;function empty at 0x...&gt;'"
)
print()
print("Fix: In _full_eval_render_html.py and full_eval HTML output:")
print("  1. Rename 'empty-h1'/'empty-h2' to avoid CSS class/FN name collision")
print("  2. Use 'no-data-h1'/'no-data-h2' for CSS classes")
print("  3. Use numeric codes in CSV: 0=valid, 1=no-data, 2=no-variance")
print()
