"""Agent 5: K=8 cluster top factor analysis."""

import re
from pathlib import Path

import pandas as pd

K8_DIR = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/by_cluster/K8"
)
OUT_DIR = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/phase1_2026/agents"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_CLUSTER_SIZE = 30

# Parse k8_{concept}({n}只).csv pattern
PATTERN = re.compile(r"^k8_(.+?)\((\d+)只\)\.csv$")


def parse_filename(name: str) -> tuple[str, int] | None:
    m = PATTERN.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


# 1. List all CSV files
all_csvs = [
    p for p in K8_DIR.iterdir() if p.suffix == ".csv" and p.name.startswith("k8_")
]
print(f"Found {len(all_csvs)} K8 cluster CSV files")

# 2. Read all + dedupe by concept (keep largest stock count)
records = []
for p in all_csvs:
    parsed = parse_filename(p.name)
    if parsed is None:
        continue
    concept, n_stocks = parsed
    df = pd.read_csv(p)
    df["cluster_name"] = concept
    df["cluster_size"] = n_stocks
    df["source_file"] = p.name
    records.append(df)

all_df = pd.concat(records, ignore_index=True)
print(f"Total rows (with dupes): {len(all_df)}")

# Dedupe: for each concept keep the row group from the file with max n_stocks
# all_clusters file shows the canonical K8 set; we keep largest n per concept
deduped = (
    all_df.sort_values("cluster_size", ascending=False)
    .groupby("cluster_name", as_index=False)
    .head(1)  # placeholder
)
# Better: pick file with max cluster_size per concept, then filter to that file only
best_files = (
    all_df[["cluster_name", "cluster_size", "source_file"]]
    .drop_duplicates()
    .sort_values("cluster_size", ascending=False)
    .groupby("cluster_name")
    .head(1)
)
print("\nBest file per concept (largest n_stocks):")
print(best_files.to_string(index=False))

# Build deduped dataframe: keep only rows from the chosen file per concept
keep_files = set(best_files["source_file"].tolist())
deduped = all_df[all_df["source_file"].isin(keep_files)].copy()
print(
    f"\nDeduped rows: {len(deduped)} across {deduped['cluster_name'].nunique()} concepts"
)

# 3. Filter small clusters (< 30 stocks)
size_by_cluster = deduped.groupby("cluster_name")["cluster_size"].first()
valid_clusters = size_by_cluster[size_by_cluster >= MIN_CLUSTER_SIZE].index.tolist()
print(f"Valid clusters (size >= {MIN_CLUSTER_SIZE}): {valid_clusters}")
filtered = deduped[deduped["cluster_name"].isin(valid_clusters)].copy()

# 4. Per cluster: top 10 by total_score
filtered_sorted = filtered.sort_values(
    ["cluster_name", "total_score"], ascending=[True, False]
)
top10 = filtered_sorted.groupby("cluster_name").head(10).copy()

# Output columns
out_cols = ["cluster_name", "cluster_size", "factor", "ic_mean", "ic_ir", "total_score"]
top10_out = top10[out_cols].sort_values(
    ["cluster_size", "total_score"], ascending=[False, False]
)
all_top10_path = OUT_DIR / "agent5_K8_all_top10.csv"
top10_out.to_csv(all_top10_path, index=False)
print(f"\nSaved: {all_top10_path}  ({len(top10_out)} rows)")

# 5. Best per cluster
best = (
    filtered.sort_values("total_score", ascending=False)
    .groupby("cluster_name", as_index=False)
    .head(1)[out_cols]
    .sort_values("cluster_size", ascending=False)
)
best_path = OUT_DIR / "agent5_K8_best_per_cluster.csv"
best.to_csv(best_path, index=False)
print(f"Saved: {best_path}")

# 6. Cross-cluster consensus factors (in top10 of >=2 clusters)
counts = top10.groupby("factor")["cluster_name"].nunique().reset_index()
counts.columns = ["factor", "n_clusters_in_top10"]
consensus = counts[counts["n_clusters_in_top10"] >= 2].sort_values(
    "n_clusters_in_top10", ascending=False
)
print("\nConsensus factors (>=2 clusters):")
print(consensus.to_string(index=False))

# Save consensus list for the report
consensus_path = OUT_DIR / "agent5_K8_consensus_factors.csv"
consensus.to_csv(consensus_path, index=False)
print(f"Saved: {consensus_path}")

# Stats for report
print("\n=== Summary for report ===")
for c in valid_clusters:
    sub = top10[top10["cluster_name"] == c].sort_values("total_score", ascending=False)
    n = size_by_cluster[c]
    print(f"\n[{c}] n={n}, top3:")
    for _, r in sub.head(3).iterrows():
        print(
            f"  {r['factor']:35s}  score={r['total_score']:.2f}  ic={r['ic_mean']:.4f}  ir={r['ic_ir']:.3f}"
        )

# Per-cluster top10 listing (for detailed report)
print("\n=== Per-cluster top10 (full) ===")
for c in valid_clusters:
    sub = top10[top10["cluster_name"] == c].sort_values("total_score", ascending=False)
    n = size_by_cluster[c]
    print(f"\n[{c}] n={n}")
    for i, (_, r) in enumerate(sub.iterrows(), 1):
        print(
            f"  {i:2d}. {r['factor']:35s} score={r['total_score']:.2f} ic={r['ic_mean']:+.4f} ir={r['ic_ir']:+.3f}"
        )
