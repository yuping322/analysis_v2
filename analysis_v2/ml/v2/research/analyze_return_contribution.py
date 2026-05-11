"""
分析各策略中每支股票对总收益的贡献度

分析内容：
1. 每支股票的累计收益贡献
2. Top N股票的收益占比
3. 收益分布的集中度（基尼系数）
4. 正负收益股票的比例

使用方法:
    python3 v2/research/analyze_return_contribution.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/return_contribution_analysis.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("return_contribution")


def load_historical_data(data_path: str) -> pd.DataFrame:
    from v2.data.pit_panel import load_dataframe

    logger.info(f"加载历史数据: {data_path}")
    df = load_dataframe(data_path)

    # 重命名列
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "stock_id"})

    # 转换日期
    df["date"] = pd.to_datetime(df["date"])

    # 过滤异常周
    bad = []
    for d, g in df.groupby("date"):
        valid = g["pchg"].dropna()
        if (
            len(valid) == 0
            or (valid == -1.0).sum() > len(valid) * 0.5
            or np.isinf(valid).any()
        ):
            bad.append(d)
    if bad:
        logger.warning(f"过滤 {len(bad)} 个异常周")
        df = df[~df["date"].isin(bad)]

    logger.info(
        f"加载数据: {len(df)} 行, {df['date'].nunique()} 周, {df['stock_id'].nunique()} 只股票"
    )
    logger.info(f"日期范围: {df['date'].min()} 至 {df['date'].max()}")

    return df


def calculate_gini_coefficient(values: np.ndarray) -> float:
    """计算基尼系数（衡量收益分布的不平等程度）"""
    if len(values) == 0:
        return 0.0

    # 排序
    sorted_values = np.sort(values)
    n = len(values)

    # 计算基尼系数
    cumsum = np.cumsum(sorted_values)
    gini = (2 * np.sum((np.arange(1, n + 1)) * sorted_values)) / (n * cumsum[-1]) - (
        n + 1
    ) / n

    return gini


def analyze_strategy_contribution(
    panel: pd.DataFrame, n_stocks: int, strategy_name: str
) -> dict:
    """
    分析简单规则策略中每支股票的收益贡献

    Returns:
        Dict包含：
        - stock_contributions: 每支股票的累计收益贡献
        - top_n_contribution: Top N股票的收益占比
        - gini_coefficient: 基尼系数
        - positive_ratio: 正收益股票比例
    """
    logger.info(f"\n分析策略: {strategy_name}")

    # 存储每支股票在每周的收益
    stock_weekly_returns = defaultdict(list)

    # 按周遍历
    for date in sorted(panel["date"].unique()):
        df_date = panel[panel["date"] == date]

        # 过滤掉市值为空或异常的股票
        df_valid = df_date[
            (df_date["circulating_market_cap"].notna())
            & (df_date["circulating_market_cap"] > 0)
        ]

        if len(df_valid) == 0:
            continue

        # 选择最小市值的N支股票
        selected = df_valid.nsmallest(
            min(n_stocks, len(df_valid)), "circulating_market_cap"
        )

        # 记录每支股票的收益
        for _, row in selected.iterrows():
            stock_id = row["stock_id"]
            pchg = row["pchg"]
            if not np.isnan(pchg) and not np.isinf(pchg):
                stock_weekly_returns[stock_id].append(pchg)

    # 计算每支股票的累计收益贡献
    stock_contributions = {}
    for stock_id, returns in stock_weekly_returns.items():
        # 累计收益 = (1 + r1) * (1 + r2) * ... - 1
        cum_return = np.prod([1 + r for r in returns]) - 1
        stock_contributions[stock_id] = {
            "cum_return": cum_return,
            "n_weeks": len(returns),
            "avg_weekly_return": np.mean(returns),
            "total_contribution": cum_return * len(returns),  # 简化的贡献度计算
        }

    # 按累计收益排序
    sorted_stocks = sorted(
        stock_contributions.items(), key=lambda x: x[1]["cum_return"], reverse=True
    )

    # 计算总收益
    total_return = sum([v["cum_return"] for v in stock_contributions.values()])

    # 计算Top N的贡献占比
    top_contributions = {}
    for top_n in [1, 3, 5, 10, 20]:
        if len(sorted_stocks) >= top_n:
            top_return = sum([v[1]["cum_return"] for v in sorted_stocks[:top_n]])
            top_contributions[f"top_{top_n}"] = (
                top_return / total_return if total_return != 0 else 0
            )

    # 计算基尼系数
    cum_returns = np.array([v["cum_return"] for v in stock_contributions.values()])
    gini = calculate_gini_coefficient(cum_returns)

    # 计算正负收益股票比例
    positive_stocks = sum(
        [1 for v in stock_contributions.values() if v["cum_return"] > 0]
    )
    positive_ratio = (
        positive_stocks / len(stock_contributions)
        if len(stock_contributions) > 0
        else 0
    )

    # 输出统计信息
    logger.info(f"  总股票数: {len(stock_contributions)}")
    logger.info(f"  正收益股票: {positive_stocks} ({positive_ratio * 100:.1f}%)")
    logger.info(f"  基尼系数: {gini:.4f}")

    if len(sorted_stocks) > 0:
        logger.info("\n  Top 10 贡献股票:")
        for i, (stock_id, contrib) in enumerate(sorted_stocks[:10], 1):
            pct = contrib["cum_return"] / total_return * 100 if total_return != 0 else 0
            logger.info(
                f"    {i}. {stock_id}: 累计收益={contrib['cum_return'] * 100:.2f}%, "
                f"贡献占比={pct:.2f}%, 持有周数={contrib['n_weeks']}"
            )

    return {
        "strategy_name": strategy_name,
        "n_stocks_target": n_stocks,
        "n_stocks_actual": len(stock_contributions),
        "total_return": total_return,
        "gini_coefficient": gini,
        "positive_ratio": positive_ratio,
        **top_contributions,
        "top_10_stocks": sorted_stocks[:10]
        if len(sorted_stocks) >= 10
        else sorted_stocks,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="历史训练数据CSV文件")
    parser.add_argument(
        "--out", default="data_cache/temp/research/return_contribution_analysis.csv"
    )

    args = parser.parse_args()

    # 加载完整历史数据
    panel = load_historical_data(args.data)

    # 分析不同持仓数量的策略
    strategies = [
        (5, "简单规则-最小市值前5"),
        (10, "简单规则-最小市值前10"),
        (30, "简单规则-最小市值前30"),
        (50, "简单规则-最小市值前50"),
    ]

    results = []

    for n_stocks, strategy_name in strategies:
        result = analyze_strategy_contribution(panel, n_stocks, strategy_name)
        results.append(result)

    # 生成对比报告
    logger.info("\n" + "=" * 100)
    logger.info("收益贡献度对比分析")
    logger.info("=" * 100)

    print(
        f"\n{'策略':<30} | {'实际股票数':<10} | {'基尼系数':<10} | {'正收益比例':<10} | "
        f"{'Top1贡献':<10} | {'Top5贡献':<10} | {'Top10贡献':<10}"
    )
    print("-" * 120)

    for result in results:
        print(
            f"{result['strategy_name']:<30} | {result['n_stocks_actual']:<10} | "
            f"{result['gini_coefficient']:<10.4f} | {result['positive_ratio'] * 100:<9.1f}% | "
            f"{result.get('top_1', 0) * 100:<9.1f}% | "
            f"{result.get('top_5', 0) * 100:<9.1f}% | "
            f"{result.get('top_10', 0) * 100:<9.1f}%"
        )

    # 保存详细结果
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存汇总数据
    summary_data = []
    for result in results:
        summary_data.append(
            {
                "strategy_name": result["strategy_name"],
                "n_stocks_target": result["n_stocks_target"],
                "n_stocks_actual": result["n_stocks_actual"],
                "total_return": result["total_return"],
                "gini_coefficient": result["gini_coefficient"],
                "positive_ratio": result["positive_ratio"],
                "top_1_contribution": result.get("top_1", 0),
                "top_3_contribution": result.get("top_3", 0),
                "top_5_contribution": result.get("top_5", 0),
                "top_10_contribution": result.get("top_10", 0),
                "top_20_contribution": result.get("top_20", 0),
            }
        )

    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n汇总结果已保存: {output_path}")

    # 保存详细的Top股票信息
    detail_path = output_path.parent / (output_path.stem + "_detail.txt")
    with open(detail_path, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write("各策略Top贡献股票详细信息\n")
        f.write("=" * 100 + "\n\n")

        for result in results:
            f.write(f"\n策略: {result['strategy_name']}\n")
            f.write("-" * 100 + "\n")
            f.write(f"实际股票数: {result['n_stocks_actual']}\n")
            f.write(f"基尼系数: {result['gini_coefficient']:.4f}\n")
            f.write(f"正收益股票比例: {result['positive_ratio'] * 100:.1f}%\n\n")

            f.write("Top 10 贡献股票:\n")
            for i, (stock_id, contrib) in enumerate(result["top_10_stocks"], 1):
                pct = (
                    contrib["cum_return"] / result["total_return"] * 100
                    if result["total_return"] != 0
                    else 0
                )
                f.write(
                    f"  {i:2d}. {stock_id}: "
                    f"累计收益={contrib['cum_return'] * 100:>8.2f}%, "
                    f"贡献占比={pct:>6.2f}%, "
                    f"持有周数={contrib['n_weeks']:>4d}, "
                    f"周均收益={contrib['avg_weekly_return'] * 100:>6.2f}%\n"
                )
            f.write("\n")

    logger.info(f"详细结果已保存: {detail_path}")

    # 生成可视化分析报告
    report_path = output_path.parent / (output_path.stem + "_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 收益贡献度分析报告\n\n")
        f.write("## 核心发现\n\n")

        f.write("### 1. 收益集中度对比\n\n")
        f.write("| 策略 | 实际股票数 | 基尼系数 | Top1贡献 | Top5贡献 | Top10贡献 |\n")
        f.write("|------|-----------|---------|---------|---------|----------|\n")
        for result in results:
            f.write(
                f"| {result['strategy_name']} | {result['n_stocks_actual']} | "
                f"{result['gini_coefficient']:.4f} | "
                f"{result.get('top_1', 0) * 100:.1f}% | "
                f"{result.get('top_5', 0) * 100:.1f}% | "
                f"{result.get('top_10', 0) * 100:.1f}% |\n"
            )

        f.write("\n### 2. 正负收益分布\n\n")
        f.write("| 策略 | 正收益股票比例 | 负收益股票比例 |\n")
        f.write("|------|--------------|---------------|\n")
        for result in results:
            f.write(
                f"| {result['strategy_name']} | "
                f"{result['positive_ratio'] * 100:.1f}% | "
                f"{(1 - result['positive_ratio']) * 100:.1f}% |\n"
            )

        f.write("\n### 3. 关键洞察\n\n")
        f.write("#### 基尼系数解读\n")
        f.write("- 基尼系数越高，收益分布越不平等（少数股票贡献大部分收益）\n")
        f.write("- 基尼系数越低，收益分布越平均（各股票贡献相对均衡）\n\n")

        f.write("#### Top贡献占比解读\n")
        f.write("- Top1贡献：单只股票对总收益的贡献\n")
        f.write("- Top5贡献：前5只股票对总收益的贡献\n")
        f.write("- Top10贡献：前10只股票对总收益的贡献\n\n")

        f.write("## 详细分析\n\n")
        for result in results:
            f.write(f"### {result['strategy_name']}\n\n")
            f.write(f"- **实际股票数**: {result['n_stocks_actual']}\n")
            f.write(f"- **基尼系数**: {result['gini_coefficient']:.4f}\n")
            f.write(f"- **正收益股票比例**: {result['positive_ratio'] * 100:.1f}%\n")
            f.write(f"- **Top1贡献**: {result.get('top_1', 0) * 100:.1f}%\n")
            f.write(f"- **Top5贡献**: {result.get('top_5', 0) * 100:.1f}%\n")
            f.write(f"- **Top10贡献**: {result.get('top_10', 0) * 100:.1f}%\n\n")

            f.write("**Top 10 贡献股票**:\n\n")
            f.write("| 排名 | 股票代码 | 累计收益 | 贡献占比 | 持有周数 | 周均收益 |\n")
            f.write("|------|---------|---------|---------|---------|----------|\n")
            for i, (stock_id, contrib) in enumerate(result["top_10_stocks"], 1):
                pct = (
                    contrib["cum_return"] / result["total_return"] * 100
                    if result["total_return"] != 0
                    else 0
                )
                f.write(
                    f"| {i} | {stock_id} | {contrib['cum_return'] * 100:.2f}% | "
                    f"{pct:.2f}% | {contrib['n_weeks']} | "
                    f"{contrib['avg_weekly_return'] * 100:.2f}% |\n"
                )
            f.write("\n")

    logger.info(f"分析报告已保存: {report_path}")


if __name__ == "__main__":
    main()
