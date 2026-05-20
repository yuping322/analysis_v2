"""Run stock clustering and compare with STOCK_POOL_CONFIG pools.

用法:
    python -m analysis_v2.ml.cluster.run_cluster                         # 全A聚类
    python -m analysis_v2.ml.cluster.run_cluster --pool SMALL            # 中小盘内聚类
    python -m analysis_v2.ml.cluster.run_cluster --pool HS300            # 沪深300内聚类
    python -m analysis_v2.ml.cluster.run_cluster --n-clusters 6          # 自定义组数
    python -m analysis_v2.ml.cluster.run_cluster --compare               # 聚类 vs 池子对比
"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from analysis_v2.core.symbols import STOCK_POOL_CONFIG, get_stock_pool

from .config import ClusterConfig
from .engine import _normalize_to_sz_sh, run_clustering
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def compare_clusters_with_pools(cluster_name: str, cluster_stocks: list[str]) -> None:
    """Compare one cluster's stocks against existing STOCK_POOL_CONFIG pools."""
    cluster_set = set(cluster_stocks)
    print(f"\n{'─' * 60}")
    print(f"  {cluster_name} ({len(cluster_stocks)} 支) vs STOCK_POOL_CONFIG")
    print(f"{'─' * 60}")

    rows: list[dict] = []
    # Get all pools (skip very small ones)
    for pool_name in STOCK_POOL_CONFIG:
        try:
            pool_stocks = get_stock_pool(pool_name)
        except API_EXCEPTIONS:
            continue
        if not pool_stocks:
            continue
        pool_set = set(pool_stocks)
        overlap = len(cluster_set & pool_set)
        pct = overlap / len(cluster_set) * 100 if cluster_set else 0
        rows.append({
            "pool": pool_name,
            "pool_size": len(pool_set),
            "overlap": overlap,
            "overlap_pct": round(pct, 1),
        })

    df = pd.DataFrame(rows).sort_values("overlap", ascending=False)
    for _, row in df.head(8).iterrows():
        bar = "█" * int(row["overlap_pct"] / 5)
        print(
            f"  {row['pool']:>10s} ({row['pool_size']:>4d}支) → 重合 {row['overlap']:>4d}支 "
            f"({row['overlap_pct']:>5.1f}%) {bar}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="股票聚类工具")
    parser.add_argument("--n-clusters", type=int, default=4, help="聚类组数 (默认 4)")
    parser.add_argument(
        "--pool", type=str, default=None,
        help="预过滤池子 (HS300/ZZ500/SMALL/AA 等, 默认全A)",
    )
    parser.add_argument("--date", type=str, default=None, help="目标日期 YYYY-MM-DD")
    parser.add_argument(
        "--overlap", type=float, default=0.10, help="重叠阈值 (默认 0.10)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="输出目录 (默认 data_cache/temp/evaluation/stock_clusters)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="聚类完成后，与 STOCK_POOL_CONFIG 各池子做重合度对比",
    )
    parser.add_argument(
        "--list-pools", action="store_true",
        help="列出所有可用池子及其大小",
    )

    args = parser.parse_args()

    if args.list_pools:
        print("\nSTOCK_POOL_CONFIG 可用池子:\n")
        for name in STOCK_POOL_CONFIG:
            try:
                stocks = get_stock_pool(name)
            except API_EXCEPTIONS:
                stocks = []
            desc = STOCK_POOL_CONFIG[name].get("desc", "")
            print(f"  {name:>12s}  ({len(stocks):>4d}支)  {desc}")
        return

    config = ClusterConfig(
        n_clusters=args.n_clusters,
        pool_name=args.pool,
        date=args.date,
        overlap_ratio=args.overlap,
    )
    if args.output_dir:
        config.output_dir = args.output_dir

    clusters = run_clustering(config)

    if args.compare and clusters:
        for ci in clusters:
            compare_clusters_with_pools(ci["name"], ci["stock_codes"])


if __name__ == "__main__":
    main()
