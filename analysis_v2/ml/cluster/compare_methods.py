"""Multi-method clustering comparison.

Runs KMeans, Hierarchical, GMM, DBSCAN on factor data and reports:
- Which clusters emerge from each method
- Factor profiles (top distinctive features per cluster)
- Quality metrics (silhouette, CH score, size balance)

Usage:
    python -m analysis_v2.ml.cluster.compare_methods
    python -m analysis_v2.ml.cluster.compare_methods --pool SMALL
    python -m analysis_v2.ml.cluster.compare_methods --methods kmeans,hierarchical
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import (
    AgglomerativeClustering,
    DBSCAN,
    KMeans,
)
from sklearn.metrics import (
    calinski_harabasz_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── Extended feature set for discovery ───────────────────────────────────────

DISCOVERY_FEATURES = [
    # 规模
    "natural_log_of_market_cap", "circulating_market_cap",
    # 估值
    "book_to_price_ratio", "earnings_yield", "sales_to_price_ratio",
    "earnings_to_price_ratio",
    # 盈利
    "roe_ttm", "roa_ttm", "profit_margin_ttm",
    # 成长
    "DEGM", "earnings_growth", "sales_growth",
    "net_profit_growth_rate", "operating_revenue_growth_rate",
    # 波动
    "daily_standard_deviation", "residual_volatility", "Variance20",
    "Variance60", "Variance120",
    # 换手
    "average_share_turnover_annual", "share_turnover_monthly",
    "turnover_volatility",
    # 动量
    "momentum", "beta", "relative_strength",
    # 杠杆
    "book_leverage", "debt_to_equity_ratio",
    "long_debt_to_asset_ratio", "debt_to_asset_ratio",
    # 质量
    "roe_ttm_8y", "roa_ttm_8y", "eps_ttm",
    "net_asset_per_share", "operating_profit_ratio",
    # 流动性
    "liquidity",
]

# Shorter feature display names
FEATURE_DISPLAY = {
    "natural_log_of_market_cap": "规模(log市值)",
    "circulating_market_cap": "流通市值",
    "book_to_price_ratio": "BP(价值)",
    "earnings_yield": "EP(盈利收益率)",
    "sales_to_price_ratio": "SP(营收比价)",
    "earnings_to_price_ratio": "EP",
    "roe_ttm": "ROE",
    "roa_ttm": "ROA",
    "profit_margin_ttm": "利润率",
    "DEGM": "成长(DEGM)",
    "earnings_growth": "盈利增长",
    "sales_growth": "营收增长",
    "net_profit_growth_rate": "净利增长",
    "operating_revenue_growth_rate": "营收增长率",
    "daily_standard_deviation": "日波动率",
    "residual_volatility": "残差波动",
    "Variance20": "方差20d",
    "Variance60": "方差60d",
    "Variance120": "方差120d",
    "average_share_turnover_annual": "年化换手",
    "share_turnover_monthly": "月换手",
    "turnover_volatility": "换手波动",
    "momentum": "动量",
    "beta": "Beta",
    "relative_strength": "相对强弱",
    "book_leverage": "账面杠杆",
    "debt_to_equity_ratio": "负债权益比",
    "long_debt_to_asset_ratio": "长期负债率",
    "debt_to_asset_ratio": "负债率",
    "roe_ttm_8y": "ROE(8年)",
    "roa_ttm_8y": "ROA(8年)",
    "eps_ttm": "EPS(TTM)",
    "net_asset_per_share": "每股净资产",
    "operating_profit_ratio": "营业利润率",
    "liquidity": "流动性",
}


def load_data(pool_name: str | None = None, max_stocks: int = 5000) -> pd.DataFrame:
    """Load and prepare factor data."""
    from analysis_v2.core.config import ML_FACTORS_ALL_DIR
    from analysis_v2.ml.cluster.engine import (
        _load_latest_factors,
        _normalize_to_sz_sh,
    )

    df = _load_latest_factors(str(ML_FACTORS_ALL_DIR))
    df["instrument"] = df["instrument"].apply(_normalize_to_sz_sh)

    if pool_name:
        pool_codes = get_stock_pool(pool_name)
        df = df[df["instrument"].isin(pool_codes)]
        logger.info("Pool '%s': %d stocks", pool_name, len(df))

    # Remove ST
    if "is_st" in df.columns:
        df = df[df["is_st"].fillna(0) == 0]

    if len(df) > max_stocks:
        df = df.sample(max_stocks, random_state=42)

    return df


def prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """Extract feature matrix, return (X_scaled, valid_features, stock_ids)."""
    available = [f for f in DISCOVERY_FEATURES if f in df.columns]
    logger.info("Using %d/%d features", len(available), len(DISCOVERY_FEATURES))

    # Drop rows with too many NaN
    sub = df[["instrument"] + available].copy()
    sub = sub.dropna(thresh=len(available) * 0.5)
    logger.info("%d stocks after NaN filter (from %d)", len(sub), len(df))

    # Winsorize at 5-sigma
    for c in available:
        med = sub[c].median()
        std = sub[c].std()
        if std > 0:
            sub[c] = sub[c].clip(med - 5 * std, med + 5 * std)

    # Fill remaining NaN with median
    for c in available:
        sub[c] = sub[c].fillna(sub[c].median())

    scaler = StandardScaler()
    X = scaler.fit_transform(sub[available])

    return X, available, sub["instrument"].tolist()


def _cluster_profile(
    X: np.ndarray, labels: np.ndarray, feature_names: list[str], top_n: int = 8
) -> dict[int, dict]:
    """Compute distinctive feature profile for each cluster."""
    unique_labels = sorted(set(labels))
    if -1 in unique_labels:
        unique_labels.remove(-1)
    global_mean = X[labels != -1].mean(axis=0) if -1 in unique_labels else X.mean(axis=0)

    profiles: dict[int, dict] = {}
    for cid in unique_labels:
        mask = labels == cid
        n = mask.sum()
        if n < 5:
            continue
        cm = X[mask].mean(axis=0)

        # Z-score of cluster mean vs global
        z_scores = {}
        for i, name in enumerate(feature_names):
            diff = cm[i] - global_mean[i]
            if abs(diff) > 0.01:
                z_scores[name] = round(float(diff), 3)

        sorted_high = sorted(z_scores.items(), key=lambda x: -x[1])[:top_n]
        sorted_low = sorted(z_scores.items(), key=lambda x: x[1])[:top_n]

        profiles[cid] = {
            "n": int(n),
            "high": [(name, val) for name, val in sorted_high if val > 0.1],
            "low": [(name, val) for name, val in sorted_low if val < -0.1],
        }
    return profiles


def _size_balance(labels: np.ndarray) -> float:
    """Measure cluster size balance (1.0 = perfectly balanced, 0 = all in one)."""
    unique = [l for l in set(labels) if l >= 0]
    if len(unique) < 2:
        return 0.0
    counts = [np.sum(labels == u) for u in unique]
    total = sum(counts)
    # Gini-like measure: 1 - (max/min ratio normalized)
    max_ratio = max(counts) / min(counts) if min(counts) > 0 else float("inf")
    return round(1.0 / (1.0 + np.log(max_ratio + 1)), 3)


def _silhouette_safe(X: np.ndarray, labels: np.ndarray, sample: int = 5000) -> float:
    """Compute silhouette with sampling for large data."""
    mask = labels >= 0
    if mask.sum() < 2:
        return 0.0
    n_labels = len(set(labels[mask]))
    if n_labels < 2:
        return 0.0

    if X[mask].shape[0] > sample:
        idx = np.random.RandomState(42).choice(
            mask.sum(), sample, replace=False
        )
        return float(silhouette_score(X[mask][idx], labels[mask][idx]))
    return float(silhouette_score(X[mask], labels[mask]))


def _print_delimiter(title: str) -> None:
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")


def _format_tag(feature_en: str) -> str:
    return FEATURE_DISPLAY.get(feature_en, feature_en)


def run_kmeans(X: np.ndarray, feature_names: list[str], n_range: list[int]) -> list[dict]:
    results = []
    for n in n_range:
        t0 = time.time()
        km = KMeans(n_clusters=n, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        elapsed = time.time() - t0

        profile = _cluster_profile(X, labels, feature_names)
        sil = _silhouette_safe(X, labels)
        ch = calinski_harabasz_score(X, labels)
        bal = _size_balance(labels)

        sizes = [(cid, info["n"]) for cid, info in profile.items()]
        sizes_str = ", ".join(f"{s}" for _, s in sorted(sizes))

        results.append({
            "method": f"KMeans(n={n})",
            "labels": labels,
            "profile": profile,
            "silhouette": round(sil, 3),
            "ch_score": round(ch, 1),
            "balance": bal,
            "time": round(elapsed, 1),
            "sizes": sizes_str,
            "n_clusters": n,
        })

        _print_delimiter(f"KMeans(n={n})  sil={sil:.3f}  CH={ch:.0f}  bal={bal:.3f}  {elapsed:.1f}s")
        print(f"  规模: {sizes_str}")
        for cid in sorted(profile):
            p = profile[cid]
            high_str = ", ".join(
                f"{_format_tag(f)}↑" for f, _ in p["high"][:4]
            )
            low_str = ", ".join(
                f"{_format_tag(f)}↓" for f, _ in p["low"][:4]
            )
            tag = f"  C{cid}({p['n']:>4d})"
            if high_str:
                tag += f"  [+]: {high_str}"
            if low_str:
                tag += f"  [-]: {low_str}"
            print(tag)
    return results


def run_hierarchical(
    X: np.ndarray, feature_names: list[str], n_range: list[int]
) -> list[dict]:
    results = []
    for linkage in ["ward", "complete", "average"]:
        for n in n_range:
            if len(X) > 3000:
                continue  # Too slow for big data
            t0 = time.time()
            agg = AgglomerativeClustering(n_clusters=n, linkage=linkage)  # type: ignore[arg-type]
            labels = agg.fit_predict(X)
            elapsed = time.time() - t0

            profile = _cluster_profile(X, labels, feature_names)
            sil = _silhouette_safe(X, labels)
            bal = _size_balance(labels)

            sizes = [(cid, info["n"]) for cid, info in profile.items()]
            sizes_str = ", ".join(f"{s}" for _, s in sorted(sizes))

            results.append({
                "method": f"Hier({linkage}, n={n})",
                "labels": labels,
                "profile": profile,
                "silhouette": round(sil, 3),
                "balance": bal,
                "time": round(elapsed, 1),
                "sizes": sizes_str,
                "n_clusters": n,
            })
    return results


def run_gmm(X: np.ndarray, feature_names: list[str], n_range: list[int]) -> list[dict]:
    results = []
    for n in n_range:
        t0 = time.time()
        try:
            gmm = GaussianMixture(
                n_components=n, random_state=42, n_init=5,
                covariance_type="full", max_iter=200,
            )
            gmm.fit(X)
            labels = gmm.predict(X)
        except API_EXCEPTIONS as e:
            logger.warning("GMM(n=%d) failed: %s", n, e)
            continue
        elapsed = time.time() - t0

        profile = _cluster_profile(X, labels, feature_names)
        sil = _silhouette_safe(X, labels)
        bal = _size_balance(labels)

        sizes = [(cid, info["n"]) for cid, info in profile.items()]
        sizes_str = ", ".join(f"{s}" for _, s in sorted(sizes))

        results.append({
            "method": f"GMM(n={n})",
            "labels": labels,
            "profile": profile,
            "silhouette": round(sil, 3),
            "balance": bal,
            "time": round(elapsed, 1),
            "sizes": sizes_str,
            "n_clusters": n,
        })

        _print_delimiter(f"GMM(n={n})  sil={sil:.3f}  bal={bal:.3f}  {elapsed:.1f}s")
        print(f"  规模: {sizes_str}")
        for cid in sorted(profile):
            p = profile[cid]
            high_str = ", ".join(
                f"{_format_tag(f)}↑" for f, _ in p["high"][:4]
            )
            low_str = ", ".join(
                f"{_format_tag(f)}↓" for f, _ in p["low"][:4]
            )
            tag = f"  C{cid}({p['n']:>4d})"
            if high_str:
                tag += f"  [+]: {high_str}"
            if low_str:
                tag += f"  [-]: {low_str}"
            print(tag)
    return results


def run_dbscan(X: np.ndarray, feature_names: list[str]) -> list[dict]:
    results = []
    eps_candidates = [1.0, 1.5, 2.0, 2.5, 3.0]

    for eps in eps_candidates:
        t0 = time.time()
        db = DBSCAN(eps=eps, min_samples=max(10, int(len(X) * 0.005)), n_jobs=-1)
        labels = db.fit_predict(X)
        elapsed = time.time() - t0

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))

        profile = _cluster_profile(X, labels, feature_names)
        sil = _silhouette_safe(X, labels) if n_clusters >= 2 else 0.0

        sizes = [(cid, info["n"]) for cid, info in profile.items()]
        sizes_str = ", ".join(f"{s}" for _, s in sorted(sizes))

        results.append({
            "method": f"DBSCAN(eps={eps})",
            "labels": labels,
            "profile": profile,
            "silhouette": round(sil, 3),
            "balance": 0.0,
            "time": round(elapsed, 1),
            "sizes": sizes_str,
            "n_clusters": n_clusters,
            "n_noise": n_noise,
        })

        _print_delimiter(
            f"DBSCAN(eps={eps})  clusters={n_clusters}  noise={n_noise}  sil={sil:.3f}  {elapsed:.1f}s"
        )
        print(f"  规模: {sizes_str}")
        for cid in sorted(profile):
            p = profile[cid]
            high_str = ", ".join(
                f"{_format_tag(f)}↑" for f, _ in p["high"][:4]
            )
            low_str = ", ".join(
                f"{_format_tag(f)}↓" for f, _ in p["low"][:4]
            )
            tag = f"  C{cid}({p['n']:>4d})"
            if high_str:
                tag += f"  [+]: {high_str}"
            if low_str:
                tag += f"  [-]: {low_str}"
            print(tag)
    return results


def print_summary(all_results: list[dict]) -> None:
    """Print comparison summary table."""
    print(f"\n\n{'=' * 90}")
    print("  综合对比")
    print(f"{'=' * 90}")
    print(f"{'方法':<25s} {'组数':>4s} {'轮廓':>6s} {'均衡':>6s} {'耗时':>6s} {'规模分布'}")
    print(f"{'─' * 90}")

    # Sort by silhouette score descending
    sorted_results = sorted(all_results, key=lambda r: r.get("silhouette", 0), reverse=True)

    for r in sorted_results[:30]:
        method = r["method"][:24]
        n = r.get("n_clusters", "?")
        sil = r.get("silhouette", 0)
        bal = r.get("balance", 0)
        t = r.get("time", 0)
        sizes = r.get("sizes", "")

        noise = r.get("n_noise", 0)
        if noise:
            sizes += f" [noise:{noise}]"

        print(
            f"{method:<25s} {n:>4d} {sil:>6.3f} {bal:>6.3f} {t:>5.1f}s {sizes[:60]}"
        )

    print(f"\n{'─' * 90}")
    print("轮廓系数(silhouette): 越接近1越好，表示聚类内聚度高、分离度好")
    print("均衡度(balance): 越接近1越好，表示各组规模均匀")


def main() -> None:
    parser = argparse.ArgumentParser(description="多方法聚类对比")
    parser.add_argument("--pool", type=str, default=None, help="预过滤池子")
    parser.add_argument(
        "--methods", type=str, default="kmeans,gmm,dbscan,hierarchical",
        help="逗号分隔: kmeans,gmm,dbscan,hierarchical",
    )
    parser.add_argument(
        "--n-range", type=str, default="4,5,6,7,8,9,10",
        help="聚类数范围"
    )
    args = parser.parse_args()

    methods = [m.strip().lower() for m in args.methods.split(",")]
    n_range = [int(x) for x in args.n_range.split(",")]

    # Load data once
    df = load_data(args.pool)
    X, feature_names, stock_ids = prepare_features(df)
    logger.info("Data: %d stocks × %d features", len(X), len(feature_names))

    all_results: list[dict] = []

    if "kmeans" in methods:
        print(f"\n{'#' * 70}")
        print("# KMeans 聚类")
        print(f"{'#' * 70}")
        all_results.extend(run_kmeans(X, feature_names, n_range))

    if "gmm" in methods:
        print(f"\n{'#' * 70}")
        print("# GMM (高斯混合模型)")
        print(f"{'#' * 70}")
        all_results.extend(run_gmm(X, feature_names, n_range))

    if "dbscan" in methods:
        print(f"\n{'#' * 70}")
        print("# DBSCAN (密度聚类)")
        print(f"{'#' * 70}")
        all_results.extend(run_dbscan(X, feature_names))

    if "hierarchical" in methods:
        print(f"\n{'#' * 70}")
        print("# 层次聚类")
        print(f"{'#' * 70}")
        all_results.extend(run_hierarchical(X, feature_names, n_range))

    print_summary(all_results)


if __name__ == "__main__":
    main()
