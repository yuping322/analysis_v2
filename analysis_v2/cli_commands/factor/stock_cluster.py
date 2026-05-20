"""因子聚类选股工具：通过因子值将股票聚类为概念板块。

通过分析因子值的组合模式，自动发现具有相似特征的股票群组，
形成"隐含概念板块"，用于选股和轮动。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TypedDict

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .._console import err, out

from analysis_v2.core.symbols import normalize_stock_symbol

logger = logging.getLogger(__name__)

# 数据目录
_DATA_CACHE = Path(__file__).resolve().parents[3] / "data_cache"
FACTORS_ALL_DIR = _DATA_CACHE / "ml_data" / "factors_all"
OUTPUT_DIR = _DATA_CACHE / "evaluation" / "stock_clusters"


class ClusterInfo(TypedDict):
    """聚类板块信息"""

    name: str
    description: str
    n_stocks: int
    top_factors_high: list[str]
    top_factors_low: list[str]
    stock_codes: list[str]
    avg_returns: dict[str, float]  # 各期收益


def get_latest_factor_file() -> Path:
    """获取最新的因子数据文件"""
    # 搜索所有年份子目录下的文件
    files = list(FACTORS_ALL_DIR.glob("**/factors_*.csv"))
    if not files:
        raise FileNotFoundError(f"No factor files found in {FACTORS_ALL_DIR}")
    return sorted(files)[-1]


def load_latest_factors() -> pd.DataFrame:
    """加载最新的因子数据"""
    latest_file = get_latest_factor_file()
    df = pd.read_csv(latest_file)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    logger.info("Loaded %d stocks from %s", len(df), latest_file.name)
    return df


def get_core_factors() -> list[str]:
    """获取用于聚类的核心因子"""
    return [
        # 估值
        "pe_ratio",
        "pb_ratio",
        "pcf_ratio",
        # 盈利
        "roe_ttm",
        "roa_ttm",
        "net_profit_ttm",
        "operating_profit_ttm",
        # 成长
        "DEGM",
        "sales_growth",
        "net_profit_growth",
        "growth",
        "operating_revenue_growth",
        "np_parent_company_owners_growth_rate",
        # 杠杆
        "long_debt_to_asset_ratio",
        "long_term_debt_to_asset_ratio",
        "book_leverage",
        "debt_to_equity_ratio",
        # 动量
        "boll_down",
        "boll_up",
        "MAC60",
        "MAC20",
        "MAC120",
        "EMAC26",
        "EMAC20",
        "EMAC12",
        # 规模
        "market_cap",
        "circulating_market_cap",
        # 每股指标
        "net_asset_per_share",
        "retained_earnings_per_share",
        "operating_revenue_per_share",
        "eps_ttm",
        # 现金流
        "net_operating_cash_flow_coverage",
        "net_operate_cash_flow_to_operate_income",
    ]


def cluster_stocks(df: pd.DataFrame, n_clusters: int = 8) -> pd.DataFrame:
    """根据因子值对股票进行聚类

    Args:
        df: 因子数据
        n_clusters: 聚类数量

    Returns:
        添加了 cluster 列的 DataFrame
    """
    core_factors = get_core_factors()
    valid_factors = [f for f in core_factors if f in df.columns]

    if len(valid_factors) < 5:
        logger.warning(
            "Only %d valid factors found, using all numeric columns", len(valid_factors)
        )
        valid_factors = [
            c
            for c in df.columns
            if c
            not in [
                "instrument",
                "trade_date",
                "close",
                "open",
                "high",
                "low",
                "amount",
                "volume",
                "is_suspended",
                "is_st",
                "risk_flag",
                "is_limit",
                "future_return_1d",
            ]
            and df[c].dtype in ["float64", "int64"]
        ]

    logger.info(
        "Using %d factors for clustering: %s", len(valid_factors), valid_factors[:10]
    )

    # 提取因子矩阵
    X = df[["instrument"] + valid_factors].copy()
    X = X.dropna(subset=valid_factors)
    if len(X) < n_clusters:
        raise ValueError(f"Not enough stocks ({len(X)}) for {n_clusters} clusters")

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[valid_factors])

    # 聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    X["cluster"] = clusters

    return X


def analyze_cluster(df: pd.DataFrame, cluster_id: int) -> ClusterInfo:
    """分析单个聚类板块的特征

    Args:
        df: 带 cluster 列的因子数据
        cluster_id: 聚类ID

    Returns:
        ClusterInfo 板块信息
    """
    stocks = df[df["cluster"] == cluster_id].copy()
    n = len(stocks)

    # 计算各因子均值
    factor_cols = [c for c in df.columns if c not in ["instrument", "cluster"]]
    means = stocks[factor_cols].mean()
    global_means = df[factor_cols].mean()

    # 找出显著高/低的因子
    high_factors = []
    low_factors = []
    for f in factor_cols:
        if global_means[f] != 0:
            ratio = means[f] / global_means[f]
            if ratio > 1.2:
                high_factors.append(f"{f}({ratio:.2f}x)")
            elif ratio < 0.8:
                low_factors.append(f"{f}({ratio:.2f}x)")

    # 根据特征命名
    name = name_cluster(means, global_means, n)

    return ClusterInfo(
        name=name,
        description=f"{n}只股票",
        n_stocks=n,
        top_factors_high=high_factors[:5],
        top_factors_low=low_factors[:5],
        stock_codes=stocks["instrument"].tolist(),
        avg_returns={},
    )


def name_cluster(means: pd.Series, global_means: pd.Series, n: int) -> str:
    """根据聚类特征给板块命名"""
    # 检测特征模式
    patterns = {
        "大盘价值": ["market_cap", "roe_ttm", "net_profit_ttm"],
        "高成长": ["DEGM", "sales_growth", "operating_revenue_growth", "growth"],
        "高杠杆": ["long_debt_to_asset_ratio", "book_leverage", "debt_to_equity_ratio"],
        "低估值": ["pe_ratio", "pb_ratio"],
        "高盈利": ["roe_ttm", "roa_ttm", "operating_profit_ttm"],
        "小市值": ["market_cap"],
        "高动量": ["MAC60", "EMAC26", "boll_up"],
        "低价动量": ["boll_down"],
    }

    for pattern_name, factors in patterns.items():
        score = 0
        for f in factors:
            if f in means and f in global_means and global_means[f] != 0:
                if means[f] / global_means[f] > 1.3:
                    score += 1
        if score >= 2:
            return f"{pattern_name}({n}只)"

    # 默认命名
    return f"板块{n}只"


def run_clustering(
    n_clusters: int = 8, output_dir: Path | None = None
) -> list[ClusterInfo]:
    """运行聚类分析

    Args:
        n_clusters: 聚类数量
        output_dir: 输出目录

    Returns:
        聚类板块列表
    """
    logger.info("Loading factors...")
    df = load_latest_factors()

    logger.info("Clustering %d stocks into %d groups...", len(df), n_clusters)
    df_clustered = cluster_stocks(df, n_clusters)

    # 分析每个聚类
    clusters_info = []
    for c in range(n_clusters):
        info = analyze_cluster(df_clustered, c)
        clusters_info.append(info)
        logger.info("Cluster %d: %s - %d stocks", c, info["name"], info["n_stocks"])

    # 保存结果
    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存为 JSON
    result_file = (
        output_dir / f"clusters_{df['trade_date'].iloc[0].strftime('%Y%m%d')}.json"
    )
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(clusters_info, f, ensure_ascii=False, indent=2)
    logger.info("Saved clusters to %s", result_file)

    # 保存股票列表 CSV
    for i, info in enumerate(clusters_info):
        csv_file = (
            output_dir
            / f"cluster_{i}_{info['name'].replace('(', '_').replace(')', '')}.csv"
        )
        stocks_in_cluster = [s for s in info["stock_codes"]]
        result_df = pd.DataFrame({"instrument": stocks_in_cluster})
        result_df.to_csv(csv_file, index=False)

    return clusters_info


def print_clusters(clusters: list[ClusterInfo]) -> None:
    """打印聚类结果"""
    out("\n" + "=" * 80)
    out("因子聚类选股板块")
    out("=" * 80)

    for i, cluster in enumerate(clusters):
        out(f"\n{i + 1}. {cluster['name']}")
        out(f"   股票数: {cluster['n_stocks']}")

        if cluster["top_factors_high"]:
            out(f"   特征高: {', '.join(cluster['top_factors_high'][:3])}")
        if cluster["top_factors_low"]:
            out(f"   特征低: {', '.join(cluster['top_factors_low'][:3])}")

        out(f"   示例股票: {', '.join(cluster['stock_codes'][:5])}")


def main():
    parser = argparse.ArgumentParser(description="因子聚类选股工具")
    parser.add_argument("--n-clusters", type=int, default=8, help="聚类数量")
    parser.add_argument("--output", type=str, default=None, help="输出目录")

    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else OUTPUT_DIR

    clusters = run_clustering(n_clusters=args.n_clusters, output_dir=output_dir)
    print_clusters(clusters)

    out(f"\n输出目录: {output_dir}")


if __name__ == "__main__":
    main()
