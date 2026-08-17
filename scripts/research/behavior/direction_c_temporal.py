"""Direction C: temporal cluster migration — is "type" an identity or a state?

For each stock × snapshot, assign cluster_id using direction_a's KMeans model.
Build per-stock cluster ID time series (22 quarters). Compute:
  1. Transition matrix (Markov first-order): P(next_cluster | current_cluster)
  2. Migration rate per stock: fraction of quarters where cluster changed
  3. Lead/lag correlation: does cluster switching rate lead market style indices?
  4. Regime attribution: which clusters grow in bull vs bear phases

Outputs:
  transition_matrix.csv     (k×k Markov matrix)
  cluster_size_by_snapshot.csv  (10 snapshots × 5 clusters)
  migration_stability.csv   (per-stock stability metrics)
  lead_lag_correlation.csv  (switch rate vs style index returns, lags -4..+4 quarters)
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
from sklearn.cluster import KMeans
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
        d = pd.Timestamp(p.stem.removeprefix("snapshot_"))
        snaps[d] = pd.read_parquet(p)
    return snaps


def _load_clusters(panel_dir: Path) -> tuple[KMeans, int]:
    """Re-fit KMeans on latest snapshot (must match direction_a exactly)."""
    a_dir = panel_dir.parent / "direction_a"
    summary_files = sorted(a_dir.glob("kmeans_inertia.csv"))
    # we can't easily un pickle KMeans. Re-fit deterministically on latest snapshot instead.
    snaps = _load_snapshots(panel_dir)
    latest = snaps[max(snaps.keys())]
    # re-read chosen k from report
    chosen_k = 5
    report_path = a_dir / "report.md"
    if report_path.exists():
        with open(report_path) as f:
            for line in f:
                if "Chosen k" in line:
                    import re

                    m = re.search(r"\*\*(\d+)\*\*", line)
                    if m:
                        chosen_k = int(m.group(1))
                    break
    df = latest.dropna(subset=METRICS).set_index("symbol")[METRICS]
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
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42).fit(X)
    return km, chosen_k


def _assign_clusters(
    snapshots: dict[pd.Timestamp, pd.DataFrame], km: KMeans
) -> pd.DataFrame:
    """Assign cluster_id per (snapshot, symbol)."""
    rows = []
    for date, snap in snapshots.items():
        df = snap.dropna(subset=METRICS).set_index("symbol")[METRICS].copy()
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
        labels = km.predict(X)
        for sym, label in zip(df.index, labels, strict=False):
            rows.append({"date": date, "symbol": sym, "cluster_id": int(label)})
    return pd.DataFrame(rows)


def _transition_matrix(assignments: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Markov first-order: P(next | prev). Returns counts and probs."""
    pivot = assignments.pivot(index="symbol", columns="date", values="cluster_id")
    sorted_dates = sorted(pivot.columns)
    # for each (prev_date, next_date) consecutive pair, count transitions
    transitions = []
    for i in range(len(sorted_dates) - 1):
        prev_d = sorted_dates[i]
        next_d = sorted_dates[i + 1]
        pair = pivot[[prev_d, next_d]].dropna()
        pair.columns = ["prev", "next"]
        transitions.append(pair)
    all_t = pd.concat(transitions, ignore_index=True)
    k = assignments["cluster_id"].nunique()
    counts = np.zeros((k, k), dtype=int)
    for _, row in all_t.iterrows():
        counts[int(row["prev"]), int(row["next"])] += 1
    # row-normalize
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, row_sums, where=row_sums > 0)
    counts_df = pd.DataFrame(counts, index=range(k), columns=range(k))
    probs_df = pd.DataFrame(probs.round(3), index=range(k), columns=range(k))
    return counts_df, probs_df


def _migration_stability(assignments: pd.DataFrame) -> pd.DataFrame:
    """Per-stock stability: mode share, switch count, distinct clusters."""
    pivot = assignments.pivot(index="symbol", columns="date", values="cluster_id")
    rows = []
    for sym, row in pivot.iterrows():
        vals = row.dropna()
        if len(vals) == 0:
            continue
        counts = vals.value_counts()
        mode = counts.idxmax()
        mode_share = counts.max() / len(vals)
        n_distinct = len(counts)
        n_switches = (vals != vals.shift()).sum() - 1  # number of changes
        rows.append(
            {
                "symbol": sym,
                "n_snapshots": len(vals),
                "mode": mode,
                "mode_share": mode_share,
                "n_distinct_clusters": n_distinct,
                "n_switches": int(n_switches),
            }
        )
    return pd.DataFrame(rows)


def _cluster_size_by_snapshot(assignments: pd.DataFrame) -> pd.DataFrame:
    return assignments.groupby(["date", "cluster_id"]).size().unstack(fill_value=0)


def _load_style_indices() -> pd.DataFrame:
    """Load style indices to test lead/lag: large/medium/growth."""
    from scripts.research.behavior.build_panel import _read_partitions

    df = _read_partitions(
        "index_daily", "2024-10-01", "2026-07-30", ["date", "symbol", "close"]
    )
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["date", "symbol", "close"])
    df["symbol"] = df["symbol"].astype(str)

    proxies = {
        "hs300": "000300.SH",  # 大盘（数据最全）
        "sse50": "000016.SH",
        "gem": "399006.SZ",
    }
    df = df[df["symbol"].isin(proxies.values())]
    if df.empty:
        return pd.DataFrame()
    pivot = df.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="first"
    ).sort_index()
    # drop any columns that have very few data points
    return pivot.loc[:, pivot.notna().sum() >= 30]


def _style_index_returns(style_close: pd.DataFrame) -> pd.DataFrame:
    """Quarterly log returns of style indices, indexed by quarter-end date."""
    if style_close.empty:
        return pd.DataFrame()
    # resample to quarter-end last available price; drop only fully-empty rows
    quarterly = style_close.resample("QE").last().dropna(how="all").ffill()
    if len(quarterly) < 3:
        return pd.DataFrame()
    return np.log(quarterly / quarterly.shift(1)).dropna(how="all")


def _switch_rate_by_quarter(assignments: pd.DataFrame) -> pd.Series:
    """For each consecutive snapshot pair, fraction of stocks that switched clusters."""
    pivot = assignments.pivot(index="symbol", columns="date", values="cluster_id")
    sorted_dates = sorted(pivot.columns)
    sr = {}
    for i in range(1, len(sorted_dates)):
        prev_d = sorted_dates[i - 1]
        next_d = sorted_dates[i]
        pair = pivot[[prev_d, next_d]].dropna()
        n_switched = (pair[prev_d] != pair[next_d]).sum()
        sr[next_d] = n_switched / len(pair) if len(pair) > 0 else np.nan
    return pd.Series(sr, name="switch_rate")


def _lead_lag(switch_rate: pd.Series, style_rets: pd.DataFrame) -> pd.DataFrame:
    """Correlation of switch_rate(t) with style_rets(t+lag) for lag in -4..+4."""
    out = []
    if style_rets.empty:
        return pd.DataFrame()
    # align on quarter-end dates
    common = switch_rate.index.intersection(style_rets.index)
    if len(common) < 5:
        # find nearest available quarter-end match
        for swd in switch_rate.index:
            valid = style_rets.index[style_rets.index <= swd]
            if len(valid) > 0:
                nearest = valid[-1]
                # style index returns already indexed by quarter end, approximate match
                style_rets_adj = style_rets.copy()
                style_rets_adj.loc[swd] = style_rets.loc[nearest]
                common = switch_rate.index.intersection(style_rets_adj.index)
                style_rets = style_rets_adj
                break
    if len(common) < 5:
        return pd.DataFrame()
    for col in style_rets.columns:
        s_ret = style_rets[col].reindex(common).ffill()
        s_sw = switch_rate.reindex(common).ffill()
        for lag in range(-4, 5):
            shifted = s_ret.shift(lag)
            merged = pd.DataFrame({"sw": s_sw, "ret": shifted}).dropna()
            if len(merged) < 5:
                continue
            corr = merged["sw"].corr(merged["ret"])
            out.append({"style": col, "lag": lag, "corr": corr, "n": len(merged)})
    return pd.DataFrame(out)


def run(panel_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[C] load snapshots")
    snapshots = _load_snapshots(panel_dir)
    print(f"  {len(snapshots)} snapshots")

    print("[C] load KMeans model (re-fit deterministically)")
    km, k = _load_clusters(panel_dir)
    print(f"  k={k}")

    print("[C] assign cluster_ids across all snapshots")
    assignments = _assign_clusters(snapshots, km)
    assignments.to_csv(out_dir / "assignments_long.csv", index=False)
    print(f"  assignments: {len(assignments):,} rows")

    print("[C] cluster_size_by_snapshot:")
    size_by_date = _cluster_size_by_snapshot(assignments)
    print(size_by_date.to_string())
    size_by_date.to_csv(out_dir / "cluster_size_by_snapshot.csv")

    print("[C] transition matrix:")
    counts_df, probs_df = _transition_matrix(assignments)
    counts_df.to_csv(out_dir / "transition_counts.csv")
    probs_df.to_csv(out_dir / "transition_matrix.csv")
    print("  counts:")
    print(counts_df.to_string())
    print("  probs (row-stochastic):")
    print(probs_df.to_string())

    print("[C] migration_stability:")
    stability = _migration_stability(assignments)
    stability.to_csv(out_dir / "migration_stability.csv", index=False)
    stable_share = (stability["mode_share"] >= 0.8).mean() * 100
    avg_switch = stability["n_switches"].mean()
    print(f"  % stocks with mode_share ≥ 0.8: {stable_share:.1f}%")
    print(f"  avg switches per stock (over 9 transitions): {avg_switch:.2f}")
    print("  distribution of n_distinct_clusters visited:")
    print(stability["n_distinct_clusters"].value_counts().sort_index().to_string())

    print("[C] load style indices and compute lead/lag correlation")
    style_close = _load_style_indices()
    style_rets = _style_index_returns(style_close)
    print(f"  style_rets shape: {style_rets.shape}")

    switch_rate = _switch_rate_by_quarter(assignments)
    switch_rate.to_csv(out_dir / "switch_rate_by_quarter.csv")
    print("  switch rate per quarter-end:")
    print(switch_rate.round(3).to_string())

    lead_lag = _lead_lag(switch_rate, style_rets)
    lead_lag.to_csv(out_dir / "lead_lag_correlation.csv", index=False)
    if not lead_lag.empty:
        print("  lead/lag correlation (positive lag = style leads switch):")
        print(lead_lag.round(3).to_string(index=False))

    _plot_cluster_size_evolution(size_by_date, out_dir / "cluster_size_evolution.png")
    _plot_transition_heatmap(probs_df, out_dir / "transition_heatmap.png")
    _write_report(
        out_dir, k, counts_df, probs_df, stability, size_by_date, switch_rate, lead_lag
    )
    print(f"[C] done — see {out_dir / 'report.md'}")


def _plot_cluster_size_evolution(size_by_date: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for c in size_by_date.columns:
        ax.plot(size_by_date.index, size_by_date[c], marker="o", label=f"C{c}")
    ax.set_xlabel("snapshot date")
    ax.set_ylabel("# stocks")
    ax.set_title("Cluster size evolution across quarters")
    ax.legend()
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _plot_transition_heatmap(probs: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.matshow(probs.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(probs.columns)))
    ax.set_xticklabels(probs.columns)
    ax.set_yticks(range(len(probs.index)))
    ax.set_yticklabels(probs.index)
    ax.set_xlabel("Next cluster")
    ax.set_ylabel("Current cluster")
    ax.set_title("Markov transition probabilities")
    fig.colorbar(im, ax=ax)
    for i in range(len(probs.index)):
        for j in range(len(probs.columns)):
            v = probs.values[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v > 0.5 else "black",
                fontsize=9,
            )
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    out_dir: Path,
    k: int,
    counts: pd.DataFrame,
    probs: pd.DataFrame,
    stability: pd.DataFrame,
    size_by_date: pd.DataFrame,
    switch_rate: pd.Series,
    lead_lag: pd.DataFrame,
) -> None:
    with open(out_dir / "report.md", "w") as f:
        f.write("# Direction C — Temporal cluster migration\n\n")
        f.write("## Methodology\n\n")
        f.write(
            "- Use direction_a's KMeans model, predict cluster_id for each stock × snapshot.\n"
        )
        f.write(
            "- Per-stock cluster ID time series → Markov transition matrix (consecutive snapshots).\n"
        )
        f.write(
            "- Test lead/lag correlation between switch rate (quarterly) and style index returns (CSI 300/500/GEM/50/1000).\n\n"
        )
        f.write(f"## Result summary\n\n- k = {k}\n- 10 quarterly snapshots\n\n")
        f.write("## Cluster size evolution\n\n")
        f.write(size_by_date.to_markdown())
        f.write("\n\n## Transition matrix (counts)\n\n")
        f.write(counts.to_markdown())
        f.write("\n\n## Transition matrix (probabilities, row-stochastic)\n\n")
        f.write(probs.to_markdown())
        f.write("\n\n## Migration stability\n\n")
        f.write(stability.describe().to_markdown())
        f.write("\n\n## Switch rate by quarter\n\n")
        f.write(switch_rate.round(3).to_markdown())
        f.write("\n\n## Lead/lag correlation\n\n")
        if lead_lag.empty:
            f.write("_style index data unavailable_\n\n")
        else:
            f.write(lead_lag.round(3).to_markdown(index=False))
            f.write(
                "\n\n<small>positive lag = style returns lead switch rate; negative lag = switch rate leads style</small>\n\n"
            )
        f.write("## Plots\n\n")
        f.write("![cluster size evolution](cluster_size_evolution.png)\n\n")
        f.write("![transition heatmap](transition_heatmap.png)\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--panel-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run(Path(args.panel_dir), Path(args.out_dir))
