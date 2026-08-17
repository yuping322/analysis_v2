"""Direction A: cross-sectional clustering of behavior metrics.

Inputs:  data_cache/temp/research/behavior_*/panel/snapshot_*.parquet
Outputs: kmeans_clusters_*.parquet, kmeans_inertia.csv, cluster_summary.md,
         umap_2d.png, transition_stability.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

METRICS = [
    "limit_up_freq",
    "limit_down_freq",
    "dt_appearances",
    "dt_net_amount",
    "block_trade_count",
    "block_premium_avg",
    "up_streak_freq",
    "down_streak_freq",
    "vol_abnormality_freq",
    "volatility_60d",
    "volatility_rank",
    "turnover_rank",
]


def _load_snapshots(panel_dir: Path) -> dict[pd.Timestamp, pd.DataFrame]:
    snaps = {}
    for p in sorted(panel_dir.glob("snapshot_*.parquet")):
        date_str = p.stem.removeprefix("snapshot_")
        date = pd.Timestamp(date_str)
        df = pd.read_parquet(p)
        snaps[date] = df
    return snaps


def _scale(snap: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """Standardize features, drop rows with NaN in any metric."""
    df = snap.dropna(subset=METRICS).set_index("symbol")[METRICS].copy()
    # log-transform skewed count metrics
    for c in [
        "dt_appearances",
        "dt_net_amount",
        "block_trade_count",
        "limit_up_freq",
        "limit_down_freq",
        "up_streak_freq",
        "down_streak_freq",
        "vol_abnormality_freq",
    ]:
        df[c] = np.log1p(df[c].clip(lower=0))
    X = StandardScaler().fit_transform(df.values)
    return X, df.index


def explore_k(snap: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Try k=4..12, return inertia/silhouette table and recommended k."""
    X, _ = _scale(snap)
    rows = []
    for k in range(4, 13):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        sil = (
            silhouette_score(X, km.labels_, sample_size=2000, random_state=42)
            if len(X) > 2000
            else silhouette_score(X, km.labels_)
        )
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    df = pd.DataFrame(rows)
    # use elbow: pick smallest k where silhouette gain drops by < 30%
    df["sil_gain"] = df["silhouette"].diff().fillna(0)
    recommended = df.loc[df["silhouette"].idxmax(), "k"]
    return df, int(recommended)


def fit_kmeans(snap: pd.DataFrame, k: int) -> tuple[KMeans, pd.Series]:
    X, symbols = _scale(snap)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    labels = pd.Series(km.labels_, index=symbols, name="cluster_id")
    return km, labels


def cluster_summary(snap: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Per-cluster mean of raw metrics + size."""
    df = snap.set_index("symbol").copy()
    df["cluster_id"] = labels
    summary = df.groupby("cluster_id")[METRICS].mean()
    summary["size"] = df.groupby("cluster_id").size()
    # cross-section mean for reference
    summary["__mean_market"] = df[METRICS].mean()
    return summary


def stability(
    snapshots: dict[pd.Timestamp, pd.DataFrame], km: KMeans, k: int
) -> pd.DataFrame:
    """Assign each stock in each snapshot using nearest cluster centroid; track identity."""
    assignments = {}
    for date, snap in snapshots.items():
        X, symbols = _scale(snap)
        labels = km.predict(X)
        assignments[date] = pd.Series(labels, index=symbols, name="cluster_id")
    # union all symbols
    all_symbols = sorted(set().union(*[set(a.index) for a in assignments.values()]))
    mat = pd.DataFrame(
        index=all_symbols, columns=list(snapshots.keys()), dtype="Float64"
    )
    for d, a in assignments.items():
        mat[d] = a
    # per-stock stability: mode share
    mode_share = []
    for sym, row in mat.iterrows():
        vals = row.dropna()
        if len(vals) == 0:
            continue
        counts = vals.value_counts()
        mode_share.append(
            {
                "symbol": sym,
                "n_snapshots": len(vals),
                "mode": counts.idxmax(),
                "mode_share": counts.max() / len(vals),
            }
        )
    return pd.DataFrame(mode_share)


def umap_plot(snap: pd.DataFrame, labels: pd.Series, out_path: Path) -> None:
    try:
        import umap
    except ImportError:
        print("[A] umap not installed; skipping 2D plot")
        return
    X, _symbols = _scale(snap)
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.3)
    emb = reducer.fit_transform(X)
    fig, ax = plt.subplots(figsize=(10, 8))
    for c in sorted(labels.unique()):
        mask = labels.values == c
        ax.scatter(emb[mask, 0], emb[mask, 1], s=4, alpha=0.5, label=f"C{c}")
    ax.set_title("UMAP 2D — behavior metrics")
    ax.legend(markerscale=3)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def run(panel_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshots = _load_snapshots(panel_dir)
    print(f"[A] loaded {len(snapshots)} snapshots")
    if not snapshots:
        msg = "no snapshots found"
        raise RuntimeError(msg)

    # use latest snapshot for k exploration
    latest_date = max(snapshots.keys())
    latest = snapshots[latest_date]
    print(f"[A] explore k on {latest_date.date()}")
    k_df, rec_k = explore_k(latest)
    k_df.to_csv(out_dir / "kmeans_inertia.csv", index=False)
    print(f"[A] k recommendation (max silhouette): {rec_k}")
    print(k_df.to_string(index=False))

    # fit on latest, apply to all
    km, latest_labels = fit_kmeans(latest, rec_k)
    latest_labels.to_frame("cluster_id").to_parquet(
        out_dir / f"kmeans_clusters_{latest_date.strftime('%Y%m%d')}.parquet"
    )

    summary = cluster_summary(latest, latest_labels)
    summary.to_csv(out_dir / "cluster_summary.csv")
    print("[A] cluster summary (raw metric means + size):")
    print(summary.round(3).to_string())

    stability_df = stability(snapshots, km, rec_k)
    stability_df.to_csv(out_dir / "cluster_stability.csv", index=False)
    mode_share_dist = stability_df["mode_share"].value_counts(bins=10).sort_index()
    print("[A] mode_share distribution (1.0 = always same cluster):")
    print(mode_share_dist.to_string())
    pct_stable = (stability_df["mode_share"] >= 0.8).mean() * 100
    print(f"[A] % stocks in same cluster ≥ 80% of snapshots: {pct_stable:.1f}%")

    # UMAP plot
    umap_plot(latest, latest_labels, out_dir / "umap_2d.png")

    # write markdown report
    with open(out_dir / "report.md", "w") as f:
        f.write("# Direction A — Cross-Sectional Clustering\n\n")
        f.write(
            "## Methodology\n\nKMeans on 12 standardized behavior metrics (log1p on count metrics), "
        )
        f.write("k=4..12 swept on latest snapshot, selected by max silhouette.\n\n")
        f.write(f"## Result\n\n- Chosen k: **{rec_k}**\n")
        f.write(f"- # snapshots: {len(snapshots)}\n")
        f.write(f"- Latest reference snapshot: {latest_date.date()}\n")
        f.write(f"- % stocks stable (≥80% same cluster): {pct_stable:.1f}%\n\n")
        f.write("## Cluster summary\n\n")
        f.write(summary.round(3).to_markdown())
        f.write("\n\n## k sweep (silhouette / inertia)\n\n")
        f.write(k_df.round(3).to_markdown(index=False))
        f.write("\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--panel-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run(Path(args.panel_dir), Path(args.out_dir))
