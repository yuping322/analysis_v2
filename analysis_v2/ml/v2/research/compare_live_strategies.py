"""
对比线上实际使用的策略（历史15年回测）

对比四种策略:
1. ML+10%市值过滤+50: Top10%预测值 → EPS>0.5 → 按预测值Top50
2. ML+10%市值过滤+小市值前5: Top10%预测值 → EPS>0.5 → 最小市值前5
3. 基准（小票池平均）
4. ML+Rule交集

使用方法:
    python3 v2/research/compare_live_strategies.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/live_strategies_15years.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from v2.research.compare_ml_vs_rule import (
    calculate_metrics,
    generate_ml_predictions,
    load_panel,
)
from v2.rule_library import (
    Strategy,
    load_aliases,
    load_base_filters,
)
from v2.rule_library.engine import apply_strategy
from v2.rule_library.schema import Rule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("compare_live")


# ── 线上策略参数 ──
TOP_PCT = 0.10  # 第一阶段：预测值前 10%
EPS_MIN = 0.5  # EPS 过滤阈值
SMALLCAP_N = 5  # 策略 A：最小市值取 N 支
PRED_N = 50  # 策略 B：按预测值取 N 支
MIN_POOL_SIZE = 50  # 第一阶段最少保留支数


def simulate_strategy_a_smallcap5(
    panel: pd.DataFrame, ml_pred: pd.DataFrame
) -> pd.Series:
    """
    策略A（线上实际使用）：
    Top10%预测值 → EPS>0.5 → 最小市值前5
    """
    logger.info(f"模拟策略A: Top10% → EPS>{EPS_MIN} → 最小市值前{SMALLCAP_N}...")

    required_cols = ["date", "stock_id", "pchg", "circulating_market_cap", "eps_ttm"]
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        logger.error(f"缺少字段: {missing}")
        return pd.Series()

    merged = panel[required_cols].merge(
        ml_pred[["date", "stock_id", "ml_prediction"]],
        on=["date", "stock_id"],
        how="inner",
    )

    returns = []
    holdings = []
    for date in sorted(merged["date"].unique()):
        df_date = merged[merged["date"] == date]

        # 1. Top10%预测值
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, "ml_prediction")

        # 2. EPS > 0.5
        stage2 = stage1[stage1["eps_ttm"] > EPS_MIN]

        if len(stage2) < SMALLCAP_N:
            # 降低EPS阈值
            stage2 = stage1[stage1["eps_ttm"] > 0.1]
            if len(stage2) < SMALLCAP_N:
                stage2 = stage1

        # 3. 最小市值前N
        if len(stage2) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue

        selected = stage2.nsmallest(
            min(SMALLCAP_N, len(stage2)), "circulating_market_cap"
        )
        ret = selected["pchg"].mean()
        returns.append(ret)
        holdings.append(len(selected))

    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged["date"].unique()))


def simulate_strategy_b_pred50(panel: pd.DataFrame, ml_pred: pd.DataFrame) -> pd.Series:
    """
    策略B（线上实际使用）：
    Top10%预测值 → EPS>0.5 → 按预测值Top50
    """
    logger.info(f"模拟策略B: Top10% → EPS>{EPS_MIN} → 按预测值Top{PRED_N}...")

    required_cols = ["date", "stock_id", "pchg", "circulating_market_cap", "eps_ttm"]
    missing = [c for c in required_cols if c not in panel.columns]
    if missing:
        logger.error(f"缺少字段: {missing}")
        return pd.Series()

    merged = panel[required_cols].merge(
        ml_pred[["date", "stock_id", "ml_prediction"]],
        on=["date", "stock_id"],
        how="inner",
    )

    returns = []
    holdings = []
    for date in sorted(merged["date"].unique()):
        df_date = merged[merged["date"] == date]

        # 1. Top10%预测值
        n_stage1 = max(int(len(df_date) * TOP_PCT), MIN_POOL_SIZE)
        stage1 = df_date.nlargest(n_stage1, "ml_prediction")

        # 2. EPS > 0.5
        stage2 = stage1[stage1["eps_ttm"] > EPS_MIN]

        if len(stage2) < PRED_N:
            # 降低EPS阈值
            stage2 = stage1[stage1["eps_ttm"] > 0.1]
            if len(stage2) < PRED_N:
                stage2 = stage1

        # 3. 按预测值Top N
        if len(stage2) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue

        n = min(PRED_N, len(stage2))
        selected = stage2.nlargest(n, "ml_prediction")
        ret = selected["pchg"].mean()
        returns.append(ret)
        holdings.append(len(selected))

    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged["date"].unique()))


def simulate_ml_rule_intersection(
    panel: pd.DataFrame, ml_pred: pd.DataFrame, strategy: Strategy, n_stocks: int = 50
) -> pd.Series:
    """ML + Rule 交集策略"""
    logger.info("模拟ML + Rule交集策略...")

    merged = panel.merge(
        ml_pred[["date", "stock_id", "ml_prediction"]],
        on=["date", "stock_id"],
        how="inner",
    )

    returns = []
    holdings = []
    for date in sorted(merged["date"].unique()):
        df_date = merged[merged["date"] == date]

        # ML选出的Top-100
        ml_top = set(df_date.nlargest(100, "ml_prediction")["stock_id"])

        # Rule选出的股票
        rule_selected = apply_strategy(df_date, strategy)
        rule_stocks = (
            set(rule_selected["stock_id"]) if len(rule_selected) > 0 else set()
        )

        # 取交集
        intersection = ml_top & rule_stocks

        if len(intersection) == 0:
            returns.append(0.0)
            holdings.append(0)
            continue

        # 从交集中按ML预测选Top-N
        df_intersection = df_date[df_date["stock_id"].isin(intersection)]
        if len(df_intersection) <= n_stocks:
            ret = df_intersection["pchg"].mean()
            returns.append(ret)
            holdings.append(len(df_intersection))
        else:
            top_n = df_intersection.nlargest(n_stocks, "ml_prediction")
            ret = top_n["pchg"].mean()
            returns.append(ret)
            holdings.append(len(top_n))

    logger.info(f"  平均持仓: {np.mean(holdings):.1f}只")
    return pd.Series(returns, index=sorted(merged["date"].unique()))


def run_comparison_for_period(
    data_path: str, date_start: str, date_end: str, period_name: str
) -> list[dict]:
    """在指定时期运行对比"""

    logger.info("\n" + "=" * 100)
    logger.info(f"测试时期: {period_name} ({date_start} 至 {date_end})")
    logger.info("=" * 100)

    # 加载数据
    try:
        panel = load_panel(data_path, date_start, date_end)
    except Exception as e:
        logger.warning(f"时期 {period_name} 加载数据失败: {e}")
        return []

    if len(panel) == 0:
        logger.warning(f"时期 {period_name} 无数据")
        return []

    # 生成ML预测
    ml_pred = generate_ml_predictions(panel)

    # 计算基准收益
    bench_returns = panel.groupby("date")["pchg"].mean()

    # 策略1: ML+10%市值过滤+50
    logger.info("\n策略1: ML+10%市值过滤+50")
    strategy_b_returns = simulate_strategy_b_pred50(panel, ml_pred)
    strategy_b_metrics = calculate_metrics(
        strategy_b_returns, bench_returns, "ML+10%市值过滤+50"
    )
    strategy_b_metrics["period"] = period_name

    # 策略2: ML+10%市值过滤+小市值前5
    logger.info("\n策略2: ML+10%市值过滤+小市值前5")
    strategy_a_returns = simulate_strategy_a_smallcap5(panel, ml_pred)
    strategy_a_metrics = calculate_metrics(
        strategy_a_returns, bench_returns, "ML+10%市值过滤+小市值前5"
    )
    strategy_a_metrics["period"] = period_name

    # 策略3: ML + Rule交集
    logger.info("\n策略3: ML + Rule交集")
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

    intersection_returns = simulate_ml_rule_intersection(panel, ml_pred, s0259, 50)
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
        strategy_b_metrics,
        strategy_a_metrics,
        intersection_metrics,
    ]


def generate_comparison_report(all_results: list[dict], output_path: Path):
    """生成对比报告"""
    df = pd.DataFrame(all_results)

    logger.info("\n" + "=" * 120)
    logger.info("线上策略历史回测报告（15年）")
    logger.info("=" * 120)

    # 按时期分组显示
    periods = df["period"].unique()

    for period in periods:
        logger.info(f"\n{'=' * 100}")
        logger.info(f"时期: {period}")
        logger.info(f"{'=' * 100}")

        df_period = df[df["period"] == period]

        print(
            f"\n{'策略':<35} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
            f"{'超额收益':<10} | {'胜率':<8}"
        )
        print("-" * 110)

        for _, row in df_period.iterrows():
            print(
                f"{row['name']:<35} | {row['ann_return'] * 100:>9.2f}% | "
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

    strategies = ["ML+10%市值过滤+50", "ML+10%市值过滤+小市值前5", "ML+Rule交集"]

    for strategy in strategies:
        logger.info(f"\n策略: {strategy}")
        logger.info("-" * 100)

        df_strategy = df[df["name"] == strategy]

        if len(df_strategy) == 0:
            logger.info("  无数据")
            continue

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
        f.write("线上策略历史回测报告（15年）\n")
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
            if len(df_strategy) > 0:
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
            else:
                f.write("  无数据")
            f.write("\n\n")

    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument(
        "--out", default="data_cache/temp/research/live_strategies_15years.csv"
    )

    args = parser.parse_args()

    # 定义测试时期（15年：2010-2024，加上2025-2026）
    periods = [
        ("2010年", "2010-01-01", "2010-12-31"),
        ("2011年", "2011-01-01", "2011-12-31"),
        ("2012年", "2012-01-01", "2012-12-31"),
        ("2013年", "2013-01-01", "2013-12-31"),
        ("2014年", "2014-01-01", "2014-12-31"),
        ("2015年", "2015-01-01", "2015-12-31"),
        ("2016年", "2016-01-01", "2016-12-31"),
        ("2017年", "2017-01-01", "2017-12-31"),
        ("2018年", "2018-01-01", "2018-12-31"),
        ("2019年", "2019-01-01", "2019-12-31"),
        ("2020年", "2020-01-01", "2020-12-31"),
        ("2021年", "2021-01-01", "2021-12-31"),
        ("2022年", "2022-01-01", "2022-12-31"),
        ("2023年", "2023-01-01", "2023-12-31"),
        ("2024年", "2024-01-01", "2024-12-31"),
        ("2025年", "2025-01-01", "2025-12-31"),
        ("2026年", "2026-01-01", "2026-12-31"),
        ("全期2010-2026", "2010-01-01", "2026-12-31"),
    ]

    all_results = []

    for period_name, start_date, end_date in periods:
        results = run_comparison_for_period(
            args.data, start_date, end_date, period_name
        )
        all_results.extend(results)

    # 生成报告
    if all_results:
        generate_comparison_report(all_results, Path(args.out))
    else:
        logger.error("没有对比结果")


if __name__ == "__main__":
    main()
