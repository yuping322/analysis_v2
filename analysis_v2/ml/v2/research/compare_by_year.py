"""
按年份对比ML模型和Rule Library策略

分别测试2024、2025、2026年，以及全部时期（2024-2026）

使用方法:
    python3 v2/research/compare_by_year.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/compare_by_year.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# 导入对比函数
from v2.research.compare_ml_vs_rule import (
    calculate_metrics,
    generate_ml_predictions,
    load_panel,
    simulate_ml_rule_intersection,
    simulate_ml_simple,
    simulate_ml_with_filter,
    simulate_rule_strategy,
)
from v2.rule_library import (
    Strategy,
    load_aliases,
    load_base_filters,
)
from v2.rule_library.schema import Rule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compare_by_year")


def run_comparison_for_period(
    data_path: str, date_start: str, date_end: str, period_name: str, n_stocks: int = 50
) -> list[dict]:
    """在指定时期运行对比"""

    logger.info("\n" + "=" * 100)
    logger.info(f"测试时期: {period_name} ({date_start} 至 {date_end})")
    logger.info("=" * 100)

    # 加载数据
    panel = load_panel(data_path, date_start, date_end)

    if len(panel) == 0:
        logger.warning(f"时期 {period_name} 无数据")
        return []

    # 生成ML预测
    ml_pred = generate_ml_predictions(panel)

    # 计算基准收益
    bench_returns = panel.groupby("date")["pchg"].mean()

    # 策略1: ML简单Top-50
    logger.info("\n策略1: ML模型简单Top-50")
    ml_simple_returns = simulate_ml_simple(panel, ml_pred, n_stocks)
    ml_simple_metrics = calculate_metrics(
        ml_simple_returns, bench_returns, "ML简单Top-50"
    )
    ml_simple_metrics["period"] = period_name

    # 策略2: ML + 市值EPS过滤
    logger.info("\n策略2: ML模型 + 市值EPS过滤")
    ml_filter_returns = simulate_ml_with_filter(panel, ml_pred, n_stocks)
    ml_filter_metrics = calculate_metrics(
        ml_filter_returns, bench_returns, "ML+市值EPS过滤"
    )
    ml_filter_metrics["period"] = period_name

    # 策略3: Rule Library最优策略 (S0259)
    logger.info("\n策略3: Rule Library最优策略 (S0259)")
    aliases = load_aliases(_HERE.parent / "rule_library/configs/column_aliases.yaml")
    base = load_base_filters(
        _HERE.parent / "rule_library/configs/small_cap_base.yaml", aliases
    )

    s0259 = Strategy(
        name="Rule_S0259",
        hard_filters=base,
        soft_filters=[
            Rule(op="gt", column="gross_income_ratio", params={"value": 0.30}),
            Rule(op="between", column="PEG", params={"low": 0, "high": 1.0}),
            Rule(op="gt", column="MAC60", params={"value": 1.0}),
        ],
        sort_by=Rule(op="sort", column="Rank1M", params={"ascending": False}),
        n_stocks=30,
        rebalance_weeks=1,
    )

    rule_returns = simulate_rule_strategy(panel, s0259)
    if rule_returns is None or len(rule_returns) == 0:
        logger.warning(f"Rule策略在{period_name}无有效收益数据")
        rule_metrics = {
            "name": "Rule_S0259",
            "period": period_name,
            "n_weeks": 0,
            "ann_return": 0,
            "ann_vol": 0,
            "sharpe": 0,
            "sortino": 0,
            "max_drawdown": 0,
            "calmar": 0,
            "win_rate": 0,
            "bench_ann": 0,
            "excess_ann": 0,
        }
    else:
        rule_metrics = calculate_metrics(rule_returns, bench_returns, "Rule_S0259")
        rule_metrics["period"] = period_name

    # 策略4: ML + Rule交集
    logger.info("\n策略4: ML + Rule交集")
    intersection_returns = simulate_ml_rule_intersection(
        panel, ml_pred, s0259, n_stocks
    )
    if intersection_returns is None or len(intersection_returns) == 0:
        logger.warning(f"ML+Rule交集策略在{period_name}无有效收益数据")
        intersection_metrics = {
            "name": "ML+Rule交集",
            "period": period_name,
            "n_weeks": 0,
            "ann_return": 0,
            "ann_vol": 0,
            "sharpe": 0,
            "sortino": 0,
            "max_drawdown": 0,
            "calmar": 0,
            "win_rate": 0,
            "bench_ann": 0,
            "excess_ann": 0,
        }
    else:
        intersection_metrics = calculate_metrics(
            intersection_returns, bench_returns, "ML+Rule交集"
        )
        intersection_metrics["period"] = period_name

    # 基准
    bench_metrics = calculate_metrics(
        bench_returns, bench_returns, "基准（小票池平均）"
    )
    bench_metrics["period"] = period_name

    return [
        bench_metrics,
        ml_simple_metrics,
        ml_filter_metrics,
        rule_metrics,
        intersection_metrics,
    ]


def generate_comparison_report(all_results: list[dict], output_path: Path):
    """生成对比报告"""
    df = pd.DataFrame(all_results)

    logger.info("\n" + "=" * 120)
    logger.info("按年份对比报告")
    logger.info("=" * 120)

    # 按时期分组显示
    periods = df["period"].unique()

    for period in periods:
        logger.info(f"\n{'=' * 100}")
        logger.info(f"时期: {period}")
        logger.info(f"{'=' * 100}")

        df_period = df[df["period"] == period]

        print(
            f"\n{'策略':<25} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
            f"{'超额收益':<10} | {'胜率':<8}"
        )
        print("-" * 100)

        for _, row in df_period.iterrows():
            print(
                f"{row['name']:<25} | {row['ann_return'] * 100:>9.2f}% | "
                f"{row['sortino']:>8.2f} | {row['max_drawdown'] * 100:>9.2f}% | "
                f"{row['excess_ann'] * 100:>9.2f}% | {row['win_rate'] * 100:>7.2f}%"
            )

        # 找出最优策略
        best_idx = df_period["sharpe"].idxmax()
        best = df_period.loc[best_idx]
        print(
            f"\n最优策略: {best['name']} (Sharpe={best['sharpe']:.2f}, 年化={best['ann_return'] * 100:.2f}%)"
        )

    # 保存CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n结果已保存: {output_path}")

    # 生成汇总表
    logger.info("\n" + "=" * 120)
    logger.info("各策略在不同时期的表现汇总")
    logger.info("=" * 120)

    strategies = ["ML简单Top-50", "ML+市值EPS过滤", "Rule_S0259", "ML+Rule交集"]

    for strategy in strategies:
        logger.info(f"\n策略: {strategy}")
        logger.info("-" * 100)

        df_strategy = df[df["name"] == strategy]

        print(
            f"\n{'时期':<15} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
            f"{'超额收益':<10} | {'胜率':<8}"
        )
        print("-" * 90)

        for _, row in df_strategy.iterrows():
            print(
                f"{row['period']:<15} | {row['ann_return'] * 100:>9.2f}% | "
                f"{row['sortino']:>8.2f} | {row['max_drawdown'] * 100:>9.2f}% | "
                f"{row['excess_ann'] * 100:>9.2f}% | {row['win_rate'] * 100:>7.2f}%"
            )

        # 计算平均表现
        if len(df_strategy) > 1:
            avg_return = df_strategy["ann_return"].mean()
            avg_sortino = df_strategy["sortino"].mean()
            avg_mdd = df_strategy["max_drawdown"].mean()

            print("-" * 90)
            print(
                f"{'平均':<15} | {avg_return * 100:>9.2f}% | {avg_sortino:>8.2f} | "
                f"{avg_mdd * 100:>9.2f}% |"
            )

    # 保存详细报告
    report_path = output_path.parent / (output_path.stem + "_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 120 + "\n")
        f.write("按年份对比报告\n")
        f.write("=" * 120 + "\n\n")

        for period in periods:
            f.write(f"\n时期: {period}\n")
            f.write("-" * 100 + "\n")
            df_period = df[df["period"] == period]
            f.write(df_period.to_string(index=False))
            f.write("\n\n")

        f.write("\n" + "=" * 120 + "\n")
        f.write("各策略在不同时期的表现汇总\n")
        f.write("=" * 120 + "\n\n")

        for strategy in strategies:
            f.write(f"\n策略: {strategy}\n")
            f.write("-" * 100 + "\n")
            df_strategy = df[df["name"] == strategy]
            f.write(
                df_strategy[
                    [
                        "period",
                        "ann_return",
                        "sortino",
                        "max_drawdown",
                        "excess_ann",
                        "win_rate",
                    ]
                ].to_string(index=False)
            )
            f.write("\n\n")

    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument("--n-stocks", type=int, default=50, help="持仓数量")
    parser.add_argument("--out", default="data_cache/temp/research/compare_by_year.csv")

    args = parser.parse_args()

    # 定义测试时期
    periods = [
        ("2024年", "2024-01-01", "2024-12-31"),
        ("2025年", "2025-01-01", "2025-12-31"),
        ("2026年", "2026-01-01", "2026-12-31"),
        ("2024-2026全期", "2024-01-01", "2026-12-31"),
    ]

    all_results = []

    for period_name, start_date, end_date in periods:
        results = run_comparison_for_period(
            args.data, start_date, end_date, period_name, args.n_stocks
        )
        all_results.extend(results)

    # 生成报告
    if all_results:
        generate_comparison_report(all_results, Path(args.out))
    else:
        logger.error("没有对比结果")


if __name__ == "__main__":
    main()
