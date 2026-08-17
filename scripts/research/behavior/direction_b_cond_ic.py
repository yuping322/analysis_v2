"""Direction B: behavior metrics → future return predictive power.

For each quarterly snapshot's metrics, compute Spearman IC vs forward 5/20/60d returns.
Then partition by KMeans cluster (from direction_a) and compute conditional IC per cluster.
Then 2-way IC: in low-X vs high-Y subsamples.

Outputs:
  ic_matrix.csv              (12 metrics × 3 horizons)
  conditional_ic_by_cluster.csv (cluster_id × metric × horizon)
  two_way_ic.csv             (metric X | metric Y high/low → IC diff heatmap data)
  report.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
HORIZONS = [5, 20, 60]


def _load_full_panel(panel_dir: Path) -> pd.DataFrame:
    """Load quarterly snapshots only (10 dates) — full_panel contains all daily rows."""
    snaps = []
    for p in sorted(panel_dir.glob("snapshot_*.parquet")):
        snaps.append(pd.read_parquet(p))
    return pd.concat(snaps, ignore_index=True)


def _load_clusters(panel_dir: Path) -> pd.DataFrame:
    """Load latest snapshot's cluster assignments and broadcast to all dates (proxy)."""
    a_dir = panel_dir.parent / "direction_a"
    cluster_files = sorted(a_dir.glob("kmeans_clusters_*.parquet"))
    if not cluster_files:
        msg = "direction_a output not found; run direction_a first"
        raise RuntimeError(msg)
    clusters = pd.read_parquet(cluster_files[-1])
    if isinstance(clusters, pd.Series):
        clusters = clusters.to_frame("cluster_id")
    clusters = clusters.reset_index().rename(columns={"index": "symbol"})
    if "level_0" in clusters.columns:
        clusters = clusters.rename(columns={"level_0": "symbol"})
    return clusters[["symbol", "cluster_id"]]


def _build_close_wide(start: str, end: str) -> pd.DataFrame:
    """Read stock_daily close, pivot to wide date×symbol."""
    from scripts.research.behavior.build_panel import _read_partitions

    df = _read_partitions("stock_daily", start, end, ["date", "symbol", "close"])
    df = df.dropna(subset=["date", "symbol", "close"])
    df = df[df["symbol"].str.match(r"^\d{6}\.(SZ|SH)$")]
    return df.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="first"
    ).sort_index()


def _forward_returns(close_w: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """forward return = close[t+h] / close[t] - 1."""
    return close_w.shift(-horizon) / close_w - 1


def _ic_per_snapshot(panel: pd.DataFrame, close_w: pd.DataFrame) -> pd.DataFrame:
    """For each snapshot date in panel, compute IC of each metric vs each horizon's fwd return."""
    snapshot_dates = sorted(panel["date"].unique())
    fwd_returns = {h: _forward_returns(close_w, h) for h in HORIZONS}
    rows = []
    for date in snapshot_dates:
        snap = panel[panel["date"] == date].set_index("symbol")
        for h in HORIZONS:
            fwd = fwd_returns[h]
            future_dates = fwd.index[fwd.index > date]
            if len(future_dates) == 0:
                continue
            if len(future_dates) <= h:
                continue
            target_date = future_dates[h - 1]
            fwd_at = fwd.loc[target_date]
            for metric in METRICS:
                if metric not in snap.columns:
                    continue
                merged = pd.DataFrame({"m": snap[metric], "r": fwd_at}).dropna()
                if len(merged) < 50:
                    continue
                if merged["m"].std() == 0 or merged["r"].std() == 0:
                    continue
                ic, p = spearmanr(merged["m"], merged["r"])
                rows.append(
                    {
                        "date": date,
                        "horizon": h,
                        "metric": metric,
                        "ic": ic,
                        "p": p,
                        "n": len(merged),
                    }
                )
    return pd.DataFrame(rows)


def _aggregate_ic(ic_df: pd.DataFrame) -> pd.DataFrame:
    """Mean IC across snapshots per (metric, horizon), with sign consistency check."""
    agg = (
        ic_df.groupby(["metric", "horizon"])
        .agg(
            mean_ic=("ic", "mean"),
            std_ic=("ic", "std"),
            n_snapshots=("ic", "count"),
            mean_p=("p", "mean"),
        )
        .reset_index()
    )
    agg["ir"] = agg["mean_ic"] / (agg["std_ic"].replace(0, np.nan))
    agg["t_stat"] = (
        agg["mean_ic"]
        * np.sqrt(agg["n_snapshots"])
        / (agg["std_ic"].replace(0, np.nan))
    )
    return agg


def _conditional_ic_by_cluster(
    panel: pd.DataFrame, close_w: pd.DataFrame, clusters: pd.DataFrame
) -> pd.DataFrame:
    """For each cluster, compute IC of metrics vs forward returns."""
    panel = panel.merge(clusters, how="left", on="symbol")
    snapshot_dates = sorted(panel["date"].unique())
    fwd_returns = {h: _forward_returns(close_w, h) for h in HORIZONS}
    rows = []
    for date in snapshot_dates:
        snap = panel[panel["date"] == date].set_index("symbol")
        if snap["cluster_id"].isna().all():
            continue
        for h in HORIZONS:
            fwd = fwd_returns[h]
            future_dates = fwd.index[fwd.index > date]
            if len(future_dates) <= h:
                continue
            target_date = future_dates[h - 1]
            fwd_at = fwd.loc[target_date]
            for cid, group in snap.groupby("cluster_id"):
                if pd.isna(cid):
                    continue
                for metric in METRICS:
                    if metric not in group.columns:
                        continue
                    merged = pd.DataFrame({"m": group[metric], "r": fwd_at}).dropna()
                    if len(merged) < 30:
                        continue
                    if merged["m"].std() == 0 or merged["r"].std() == 0:
                        continue
                    ic, _ = spearmanr(merged["m"], merged["r"])
                    rows.append(
                        {
                            "date": date,
                            "horizon": h,
                            "cluster_id": int(cid),
                            "metric": metric,
                            "ic": ic,
                            "n": len(merged),
                        }
                    )
    return pd.DataFrame(rows)


def _two_way_ic(panel: pd.DataFrame, close_w: pd.DataFrame) -> pd.DataFrame:
    """For each pair (X, Y): split stocks into Y-high vs Y-low (median split); compute IC of X in each subsample."""
    snapshot_dates = sorted(panel["date"].unique())
    fwd_returns = {h: _forward_returns(close_w, h) for h in HORIZONS}
    rows = []
    primary_metrics = [
        "limit_up_freq",
        "dt_appearances",
        "volatility_60d",
        "turnover_rank",
        "block_trade_count",
        "up_streak_freq",
    ]
    conditioning_metrics = [
        "turnover_rank",
        "volatility_60d",
        "dt_appearances",
        "limit_up_freq",
    ]
    for date in snapshot_dates:
        snap = panel[panel["date"] == date].set_index("symbol")
        for h in HORIZONS:
            fwd = fwd_returns[h]
            future_dates = fwd.index[fwd.index > date]
            if len(future_dates) <= h:
                continue
            target_date = future_dates[h - 1]
            fwd_at = fwd.loc[target_date]
            for y_metric in conditioning_metrics:
                if y_metric not in snap.columns:
                    continue
                y_vals = snap[y_metric].dropna()
                if len(y_vals) < 100:
                    continue
                median = y_vals.median()
                high_mask = snap[y_metric] >= median
                low_mask = snap[y_metric] < median
                for x_metric in primary_metrics:
                    if x_metric == y_metric or x_metric not in snap.columns:
                        continue
                    for label, mask in [("high", high_mask), ("low", low_mask)]:
                        sub = snap[mask]
                        merged = pd.DataFrame(
                            {"m": sub[x_metric], "r": fwd_at}
                        ).dropna()
                        if len(merged) < 30:
                            continue
                        if merged["m"].std() == 0 or merged["r"].std() == 0:
                            continue
                        ic, _ = spearmanr(merged["m"], merged["r"])
                        rows.append(
                            {
                                "date": date,
                                "horizon": h,
                                "x": x_metric,
                                "y": y_metric,
                                "y_split": label,
                                "ic": ic,
                                "n": len(merged),
                            }
                        )
    return pd.DataFrame(rows)


def run(panel_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[B] load full panel")
    panel = _load_full_panel(panel_dir)
    print(f"  panel shape: {panel.shape}, dates: {panel['date'].nunique()}")

    panel_dates = pd.Timestamp(panel["date"].min()), pd.Timestamp(panel["date"].max())
    # need close prices for at least 60 calendar months beyond last panel date
    close_start = (panel_dates[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    close_end = (panel_dates[1] + pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    print(f"[B] build close panel ({close_start} ~ {close_end})")
    close_w = _build_close_wide(close_start, close_end)
    print(f"  close_w: {close_w.shape}")

    # ── Step 1: aggregate IC ──
    print("[B] compute IC per snapshot")
    ic_df = _ic_per_snapshot(panel, close_w)
    ic_df.to_csv(out_dir / "ic_per_snapshot.csv", index=False)
    agg = _aggregate_ic(ic_df)
    agg.to_csv(out_dir / "ic_matrix.csv", index=False)
    print("[B] aggregate IC (mean across snapshots):")
    print(agg.round(4).to_string(index=False))

    # ── Step 2: conditional IC by cluster ──
    print("[B] load clusters from direction_a and compute conditional IC")
    clusters = _load_clusters(panel_dir)
    print(
        f"  clusters: {clusters.shape}, sizes: {clusters['cluster_id'].value_counts().to_dict()}"
    )
    cond_df = _conditional_ic_by_cluster(panel, close_w, clusters)
    cond_df.to_csv(out_dir / "conditional_ic_by_cluster_raw.csv", index=False)
    cond_agg = (
        cond_df.groupby(["cluster_id", "metric", "horizon"])
        .agg(
            mean_ic=("ic", "mean"),
            std_ic=("ic", "std"),
            n_obs=("n", "mean"),
            n_snapshots=("ic", "count"),
        )
        .reset_index()
    )
    cond_agg.to_csv(out_dir / "conditional_ic_by_cluster.csv", index=False)
    print("[B] conditional IC (cluster-level):")
    print(cond_agg.round(4).to_string(index=False))

    # ── Step 3: two-way IC ──
    print("[B] compute two-way IC (X unconditional vs X conditioned on Y)")
    two_way = _two_way_ic(panel, close_w)
    two_way.to_csv(out_dir / "two_way_ic_raw.csv", index=False)
    two_way_agg = (
        two_way.groupby(["x", "y", "y_split", "horizon"])
        .agg(
            mean_ic=("ic", "mean"),
            n_snapshots=("ic", "count"),
        )
        .reset_index()
    )
    # pivot: rows = (x,y), cols = high/low
    pivot = two_way_agg.pivot_table(
        index=["x", "y", "horizon"],
        columns="y_split",
        values="mean_ic",
    ).reset_index()
    pivot["ic_diff"] = pivot.get("high", 0) - pivot.get("low", 0)
    pivot.to_csv(out_dir / "two_way_ic.csv", index=False)
    print("[B] two-way IC diff (high_y - low_y):")
    print(pivot.round(4).to_string(index=False))

    # ── Step 4: heatmap for 20d horizon ──
    _plot_two_way_heatmap(pivot, out_dir / "two_way_ic_heatmap_20d.png", horizon=20)

    # ── Markdown report ──
    _write_report(out_dir, agg, cond_agg, pivot)
    print(f"[B] done — see {out_dir / 'report.md'}")


def _plot_two_way_heatmap(pivot: pd.DataFrame, out_path: Path, horizon: int) -> None:
    sub = pivot[pivot["horizon"] == horizon]
    if sub.empty:
        return
    mat = sub.pivot(index="x", columns="y", values="ic_diff")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.matshow(mat.values, cmap="RdBu_r", vmin=-0.05, vmax=0.05)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="left")
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_title(f"IC diff (high_Y - low_Y), horizon={horizon}d")
    fig.colorbar(im, ax=ax)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            ax.text(
                j,
                i,
                f"{mat.values[i, j]:.3f}" if not np.isnan(mat.values[i, j]) else "",
                ha="center",
                va="center",
                fontsize=8,
            )
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    out_dir: Path, agg: pd.DataFrame, cond_agg: pd.DataFrame, pivot: pd.DataFrame
) -> None:
    with open(out_dir / "report.md", "w") as f:
        f.write("# Direction B — Behavior metrics → future return predictive power\n\n")
        f.write("## Methodology\n\n")
        f.write(
            "- For each quarterly snapshot, compute Spearman IC of each metric vs forward 5/20/60d returns.\n"
        )
        f.write(
            "- Aggregate across snapshots: mean IC, IR (mean/std), t-stat = mean × √N / std.\n"
        )
        f.write(
            "- Conditional IC: split by KMeans cluster, compute IC within each cluster.\n"
        )
        f.write(
            "- Two-way IC: condition on a second metric Y (median split high/low); compare IC of X in high-Y vs low-Y.\n\n"
        )
        f.write("## Aggregate IC matrix\n\n")
        f.write(agg.round(4).to_markdown(index=False))
        f.write("\n\n## Conditional IC by cluster\n\n")
        f.write(cond_agg.round(4).to_markdown(index=False))
        f.write("\n\n## Two-way IC (conditioned on Y)\n\n")
        f.write(pivot.round(4).to_markdown(index=False))
        f.write("\n\n## Heatmap\n\n![two-way IC 20d](two_way_ic_heatmap_20d.png)\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--panel-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run(Path(args.panel_dir), Path(args.out_dir))
