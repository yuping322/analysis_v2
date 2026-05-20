"""Stock clustering engine.

Load factor data, run KMeans clustering, name clusters, output CSV files.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from analysis_v2.core.config import PROJECT_ROOT
from analysis_v2.core.symbols import STOCK_POOL_CONFIG, get_stock_pool

from .config import ClusterConfig

logger = logging.getLogger(__name__)


class ClusterInfo(TypedDict):
    cluster_id: int
    name: str
    n_stocks: int
    top_features_high: list[str]
    top_features_low: list[str]
    stock_codes: list[str]


def _normalize_to_sz_sh(code: str) -> str:
    """Normalize stock codes to XXXXXX.SZ / XXXXXX.SH format."""
    c = str(code).strip().upper()
    if c.endswith(".XSHE"):
        return c.replace(".XSHE", ".SZ")
    if c.endswith(".XSHG"):
        return c.replace(".XSHG", ".SH")
    if c.endswith(".SZ") or c.endswith(".SH"):
        return c
    if "." in c:
        parts = c.split(".")
        return f"{parts[0].zfill(6)}.{parts[1]}"
    return c


def _load_latest_factors(
    factor_dir: str, target_date: str | None = None
) -> pd.DataFrame:
    """Load factor data from the factors_all directory."""
    root = Path(factor_dir) if Path(factor_dir).is_absolute() else PROJECT_ROOT / factor_dir

    if target_date:
        target_str = pd.Timestamp(target_date).strftime("%Y%m%d")
    else:
        target_str = None

    frames: list[pd.DataFrame] = []
    for year_dir in sorted(root.iterdir()):
        if not year_dir.is_dir():
            continue
        for f in sorted(year_dir.iterdir()):
            if not f.name.endswith(".csv"):
                continue
            if target_str and target_str not in f.name:
                continue
            # Take the latest matching file
            df = pd.read_csv(f)
            frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No factor files found in {factor_dir}")

    # Use the latest file
    df = frames[-1]
    logger.info("Loaded %d rows from %d files (latest used)", len(df), len(frames))
    return df


def _prepare_features(
    df: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Select and clean clustering features."""
    available = [f for f in features if f in df.columns]
    missing = [f for f in features if f not in df.columns]
    if missing:
        logger.warning("Missing features: %s", missing)

    X = df[["instrument"] + available].copy()
    X = X.dropna(subset=available)
    logger.info(
        "Feature matrix: %d stocks × %d features (dropped %d with NaN)",
        len(X), len(available), len(df) - len(X),
    )
    return X, available


def _winsorize(df: pd.DataFrame, cols: list[str], sigma: float = 5.0) -> pd.DataFrame:
    """Winsorize features at sigma * std from median."""
    df = df.copy()
    for c in cols:
        med = df[c].median()
        std = df[c].std()
        if std > 0:
            lo = med - sigma * std
            hi = med + sigma * std
            df[c] = df[c].clip(lo, hi)
    return df


def _run_kmeans(
    X: pd.DataFrame, feature_cols: list[str], n_clusters: int, random_state: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run plain KMeans and return labels, distances, scaled data."""
    X_win = _winsorize(X, feature_cols, sigma=5.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_win[feature_cols])

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # Compute distance to each cluster center
    centers = kmeans.cluster_centers_
    distances = np.zeros((len(X_scaled), n_clusters))
    for i in range(n_clusters):
        distances[:, i] = np.linalg.norm(X_scaled - centers[i], axis=1)

    return labels, distances, X_scaled


def _assign_overlap(
    labels: np.ndarray,
    distances: np.ndarray,
    overlap_ratio: float,
) -> list[list[int]]:
    """Assign overlapping cluster memberships.

    A stock belongs to multiple clusters if the distance to the 2nd closest
    center is within (1 + overlap_ratio) of the closest.
    """
    memberships: list[list[int]] = []
    for i in range(len(labels)):
        sorted_idx = np.argsort(distances[i])
        best = sorted_idx[0]
        second = sorted_idx[1]
        best_dist = distances[i][best]
        second_dist = distances[i][second]

        if best_dist > 0 and second_dist / best_dist < (1 + overlap_ratio):
            memberships.append([int(best), int(second)])
        else:
            memberships.append([int(best)])

    n_overlap = sum(1 for m in memberships if len(m) > 1)
    logger.info(
        "Overlap: %d/%d stocks (%.1f%%) belong to multiple clusters",
        n_overlap, len(memberships), n_overlap / len(memberships) * 100,
    )
    return memberships


def _name_cluster(
    cluster_df: pd.DataFrame,
    global_means: pd.Series,
    feature_cols: list[str],
    n_stocks: int,
) -> str:
    """Name cluster by its most distinctive features vs global mean."""
    cm = cluster_df[feature_cols].mean()

    # Compute z-score: (cluster_mean - global_mean) / cluster_std
    z_scores: dict[str, float] = {}
    for f in feature_cols:
        if f not in cm or f not in global_means:
            continue
        gm = global_means[f]
        cstd = cluster_df[f].std()
        if abs(gm) < 1e-10 or cstd < 1e-10:
            continue
        z_scores[f] = float((cm[f] - gm) / cstd)

    # Select features with strong positive or negative deviation (z >= 0.3 or z <= -0.3)
    positive = sorted(
        [(f, z) for f, z in z_scores.items() if z > 0.3],
        key=lambda x: -x[1],
    )
    negative = sorted(
        [(f, z) for f, z in z_scores.items() if z < -0.3],
        key=lambda x: x[1],
    )

    # Label maps (positive direction)
    POS_LABELS = {
        "natural_log_of_market_cap": "大盘", "circulating_market_cap": "大盘",
        "market_cap": "大盘",
        "book_to_price_ratio": "价值",
        "earnings_yield": "价值", "sales_to_price_ratio": "价值",
        "roe_ttm": "高利", "roa_ttm": "高利",
        "DEGM": "成长", "earnings_growth": "成长", "sales_growth": "成长",
        "daily_standard_deviation": "高波", "residual_volatility": "高波",
        "Variance60": "高波", "Variance120": "高波",
        "average_share_turnover_annual": "高换手",
        "share_turnover_monthly": "高换手",
        "momentum": "高动量", "beta": "高Beta",
        "book_leverage": "高杠杆", "debt_to_equity_ratio": "高杠杆",
        "long_debt_to_asset_ratio": "高杠杆",
    }
    # Negative-direction overrides (when z < 0)
    NEG_LABELS = {
        "natural_log_of_market_cap": "小盘",
        "roe_ttm": "低利", "roa_ttm": "低利",
        "DEGM": "低成长",
        "daily_standard_deviation": "低波",
        "average_share_turnover_annual": "低换手",
        "momentum": "低动量",
        "book_to_price_ratio": "成长",  # negative BP = growth
    }

    tags: list[str] = []
    for f, _ in positive[:4]:
        tag = POS_LABELS.get(f)
        if tag and tag not in tags:
            tags.append(tag)
    for f, _ in negative[:3]:
        tag = NEG_LABELS.get(f)
        if not tag:
            continue
        if tag not in tags:
            tags.append(tag)

    if not tags:
        return f"板块({n_stocks}支)"

    return f"{'·'.join(tags[:5])}({n_stocks}支)"


def _analyze_clusters(
    df: pd.DataFrame,
    memberships: list[list[int]],
    feature_cols: list[str],
    n_clusters: int,
) -> list[ClusterInfo]:
    """Analyze each cluster and name them."""

    # Prepare: assign each stock its primary cluster
    df = df.copy()
    df["_primary"] = [m[0] for m in memberships]
    df["_all_clusters"] = [m for m in memberships]

    global_means = df[feature_cols].mean()
    clusters_info: list[ClusterInfo] = []

    for cid in range(n_clusters):
        cluster_stocks = df[df["_primary"] == cid]
        n = len(cluster_stocks)
        if n < 1:
            continue

        name = _name_cluster(cluster_stocks, global_means, feature_cols, n)
        stock_codes = sorted(cluster_stocks["instrument"].tolist())

        clusters_info.append(ClusterInfo(
            cluster_id=cid,
            name=name,
            n_stocks=n,
            top_features_high=[],
            top_features_low=[],
            stock_codes=stock_codes,
        ))

    return clusters_info


def _generate_overlap_summary(
    memberships: list[list[int]], n_clusters: int
) -> list[dict]:
    """Generate overlap summary between clusters."""
    overlap_matrix = np.zeros((n_clusters, n_clusters), dtype=int)
    for m in memberships:
        for i in m:
            for j in m:
                if i != j:
                    overlap_matrix[i][j] += 1

    summary: list[dict] = []
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            if overlap_matrix[i][j] > 0:
                summary.append({
                    "cluster_a": i,
                    "cluster_b": j,
                    "overlap_count": int(overlap_matrix[i][j]),
                })
    return summary


def run_clustering(config: ClusterConfig | None = None) -> list[ClusterInfo]:
    """Run the full clustering pipeline.

    Returns list of ClusterInfo, one per cluster.
    Writes CSV files to output_dir.
    """
    config = config or ClusterConfig()
    logger.info("=" * 60)
    logger.info("Starting clustering: n=%d, pool=%s", config.n_clusters, config.pool_name or "全A")
    logger.info("=" * 60)

    # 1. Load data
    df = _load_latest_factors(config.factor_dir, config.date)

    trade_date = df["trade_date"].iloc[0] if "trade_date" in df.columns else None
    date_str = (
        pd.Timestamp(trade_date).strftime("%Y%m%d")
        if trade_date is not None
        else "latest"
    )
    logger.info("Data date: %s, %d stocks total", date_str, len(df))

    # 2. Pool filter
    if config.pool_name:
        pool_codes = get_stock_pool(config.pool_name, config.date)
        logger.info("Pool '%s': %d stocks", config.pool_name, len(pool_codes))
        df = df[df["instrument"].isin(pool_codes)]
        logger.info("After pool filter: %d stocks", len(df))

    # 3. Separate ST stocks (exclude from clustering but re-attach after)
    st_mask = df.get("is_st", pd.Series(0, index=df.index)).fillna(0).astype(bool)
    df_normal = df[~st_mask].copy()
    df_st = df[st_mask].copy()
    logger.info("Non-ST: %d, ST: %d", len(df_normal), len(df_st))

    # 4. Prepare features
    X, available_features = _prepare_features(df_normal, config.cluster_features)
    if len(X) < config.n_clusters:
        raise ValueError(
            f"Only {len(X)} valid stocks for {config.n_clusters} clusters"
        )

    # 5. KMeans
    labels, distances, X_scaled = _run_kmeans(
        X, available_features, config.n_clusters, config.random_state
    )

    # 6. Overlap assignment
    memberships = _assign_overlap(labels, distances, config.overlap_ratio)

    # 7. Build output DataFrame
    X["_primary_cluster"] = [m[0] for m in memberships]
    X["_all_clusters"] = [m for m in memberships]

    # 8. Analyze & name clusters
    clusters_info = _analyze_clusters(
        X, memberships, available_features, config.n_clusters
    )

    # 9. Attach ST stocks to the nearest cluster
    if len(df_st) > 0:
        st_assignments = _assign_st_to_clusters(
            df_st, X, available_features, config
        )
        for cid, st_codes in st_assignments.items():
            for ci in clusters_info:
                if ci["cluster_id"] == cid:
                    ci["stock_codes"].extend(st_codes)
                    ci["n_stocks"] = ci["n_stocks"] + len(st_codes)
                    ci["stock_codes"] = sorted(set(ci["stock_codes"]))

    # 10. Write output
    output_root = (
        Path(config.output_dir)
        if Path(config.output_dir).is_absolute()
        else PROJECT_ROOT / config.output_dir
    )
    out_dir = output_root / date_str
    _write_outputs(clusters_info, memberships, df, config, date_str, out_dir)

    # 11. Print summary
    _print_summary(
        clusters_info, memberships, config.n_clusters,
        output_dir=str(out_dir),
        stable_dir=config.stable_output_dir,
    )

    return clusters_info


def _assign_st_to_clusters(
    df_st: pd.DataFrame,
    X: pd.DataFrame,
    feature_cols: list[str],
    config: ClusterConfig,
) -> dict[int, list[str]]:
    """Assign ST stocks to the nearest cluster center based on available features."""
    st_features = [f for f in feature_cols if f in df_st.columns]
    if not st_features:
        logger.warning("No features available for ST stocks, skipping assignment")
        return {}

    st_data = df_st[st_features].copy()
    valid = st_data.dropna()
    if len(valid) < 1:
        return {}

    scaler = StandardScaler()
    scaler.fit(X[feature_cols])
    st_scaled = scaler.transform(valid[st_features])

    # Compute distances to cluster centers using the same scaler
    from sklearn.cluster import KMeans
    X_scaled = scaler.transform(X[feature_cols])
    kmeans = KMeans(
        n_clusters=config.n_clusters, random_state=config.random_state, n_init=10
    )
    kmeans.fit(X_scaled)

    assignments: dict[int, list[str]] = {}
    for i, idx in enumerate(valid.index):
        dists = np.linalg.norm(st_scaled[i] - kmeans.cluster_centers_, axis=1)
        nearest = int(np.argmin(dists))
        code = df_st.loc[idx, "instrument"]
        assignments.setdefault(nearest, []).append(code)

    logger.info(
        "Assigned %d ST stocks to %d clusters",
        len(valid), len(assignments),
    )
    return assignments


def _write_outputs(
    clusters_info: list[ClusterInfo],
    memberships: list[list[int]],
    df: pd.DataFrame,
    config: ClusterConfig,
    date_str: str,
    out_dir: Path,
) -> None:
    """Write cluster results to CSV + metadata JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-cluster CSVs
    for ci in clusters_info:
        safe_name = (
            ci["name"]
            .replace("(", "_")
            .replace(")", "")
            .replace("·", "_")
            .replace(",", "_")
            .replace("支", "")
        )
        cluster_df = pd.DataFrame({"stock_id": ci["stock_codes"]})
        fpath = out_dir / f"cluster_{ci['cluster_id']}_{safe_name}.csv"
        cluster_df.to_csv(fpath, index=False)
        logger.info("  Wrote %s: %d stocks", fpath.name, ci["n_stocks"])

    # Master labels CSV
    labels_rows: list[dict] = []
    for i, m in enumerate(memberships):
        labels_rows.append({
            "stock_id": df.iloc[i]["instrument"],
            "primary_cluster": m[0],
            "all_clusters": ",".join(str(x) for x in m),
        })
    labels_df = pd.DataFrame(labels_rows)
    labels_df.to_csv(out_dir / "labels.csv", index=False)

    # ── cluster_config.json (metadata) ──────────────────────────────────
    feature_cols_used = config.cluster_features
    cluster_profiles = []
    for ci in clusters_info:
        cluster_df_inner = df[df["instrument"].isin(ci["stock_codes"])]
        means = {}
        for f in feature_cols_used:
            if f in cluster_df_inner.columns:
                means[f] = round(float(cluster_df_inner[f].mean()), 4)
        # Compute global means for comparison
        global_means = {}
        for f in feature_cols_used:
            if f in df.columns:
                global_means[f] = round(float(df[f].mean()), 4)

        cluster_profiles.append({
            "id": ci["cluster_id"],
            "name": ci["name"],
            "n_stocks": ci["n_stocks"],
            "feature_means": means,
        })

    config_meta = {
        "method": "KMeans",
        "n_clusters": config.n_clusters,
        "random_state": config.random_state,
        "overlap_ratio": config.overlap_ratio,
        "pool_name": config.pool_name,
        "date": date_str,
        "features_used": feature_cols_used,
        "n_total_stocks": len(df),
        "clusters": cluster_profiles,
        "feature_global_means": global_means,
    }
    config_path = out_dir / "cluster_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_meta, f, ensure_ascii=False, indent=2)
    logger.info("  Wrote metadata: %s", config_path.name)

    # Overlap summary
    overlap = _generate_overlap_summary(memberships, config.n_clusters)
    overlap_path = out_dir / "overlap_summary.json"
    with open(overlap_path, "w", encoding="utf-8") as f:
        json.dump(overlap, f, ensure_ascii=False, indent=2)

    logger.info("Output written to %s", out_dir)


def _print_summary(
    clusters_info: list[ClusterInfo],
    memberships: list[list[int]],
    n_clusters: int,
    output_dir: str = "",
    stable_dir: str = "",
) -> None:
    """Print clustering results summary."""
    print("\n" + "=" * 70)
    print("聚类结果")
    print("=" * 70)
    total = sum(ci["n_stocks"] for ci in clusters_info)
    print(f"{'总计':>6s}: {total} 支")
    print()

    for ci in clusters_info:
        print(f"  群{ci['cluster_id']}: {ci['name']}")
        print(f"        股票数: {ci['n_stocks']} 支")
        if ci["stock_codes"]:
            print(f"        示例: {', '.join(ci['stock_codes'][:8])}")

    overlap_count = sum(1 for m in memberships if len(m) > 1)
    print(f"\n  重叠股票: {overlap_count} 支")
    print("=" * 70)
    if output_dir:
        print(f"\n  临时输出: {output_dir}")
    if stable_dir:
        print(f"  确认后执行: cp -r {output_dir}/* {stable_dir}/")
