"""Agent 6: K=12 cluster factor evaluation - top factors per cluster."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

K12_DIR = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/by_cluster/K12"
)
OUT_DIR = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/phase1_2026/agents"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_STOCKS = 30
TOP_N = 10

PATTERN = re.compile(r"^k12_(.+?)\((\d+)只\)\.csv$")


def parse_filename(name: str) -> tuple[str, int] | None:
    m = PATTERN.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def main() -> None:
    rows: list[dict] = []
    skipped: list[tuple[str, int]] = []

    for csv_path in sorted(K12_DIR.glob("k12_*.csv")):
        parsed = parse_filename(csv_path.name)
        if parsed is None:
            continue
        concept, n_stocks = parsed
        if n_stocks < MIN_STOCKS:
            skipped.append((concept, n_stocks))
            continue

        df = pd.read_csv(csv_path)
        df["cluster_name"] = f"{concept}({n_stocks}只)"
        df["concept"] = concept
        df["cluster_size"] = n_stocks
        rows.append(df)

    if not rows:
        raise SystemExit("No cluster files passed the size filter.")

    full = pd.concat(rows, ignore_index=True)
    full_sorted = full.sort_values(
        ["cluster_name", "total_score"], ascending=[True, False]
    )
    top10 = full_sorted.groupby("cluster_name", sort=False).head(TOP_N).copy()

    out_cols = [
        "cluster_name",
        "cluster_size",
        "factor",
        "ic_mean",
        "ic_ir",
        "ic_pos_ratio",
        "spread_ret",
        "total_score",
        "grade",
    ]
    top10[out_cols].to_csv(
        OUT_DIR / "agent6_K12_all_top10.csv", index=False
    )

    best = (
        top10.sort_values("total_score", ascending=False)
        .groupby("cluster_name", as_index=False)
        .first()
    )
    best_out = best[
        [
            "cluster_name",
            "cluster_size",
            "factor",
            "ic_mean",
            "ic_ir",
            "total_score",
            "grade",
        ]
    ]
    best_out.to_csv(OUT_DIR / "agent6_K12_best_per_cluster.csv", index=False)

    counts = top10.groupby("factor").size().reset_index(name="n_clusters_in_top10")
    consensus = counts[counts["n_clusters_in_top10"] >= 2].sort_values(
        "n_clusters_in_top10", ascending=False
    )

    best_per_cluster = top10.loc[
        top10.groupby("cluster_name")["total_score"].idxmax()
    ].set_index("cluster_name")

    return full, top10, best_per_cluster, consensus, skipped


if __name__ == "__main__":
    full, top10, best_per_cluster, consensus, skipped = main()
    print("Clusters processed:", full["cluster_name"].nunique())
    print("Top10 rows:", len(top10))
    print("Skipped (size<30):", skipped)
    print("\nBest per cluster:")
    print(
        best_per_cluster[["factor", "total_score", "ic_ir", "ic_mean"]].to_string()
    )
    print("\nConsensus factors (>=2 clusters in top10):")
    print(consensus.to_string(index=False))
