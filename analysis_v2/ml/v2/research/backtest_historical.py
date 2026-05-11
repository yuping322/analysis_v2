"""
Rule Library策略的历史回测

在多个时间段测试策略的稳定性:
- 2022年
- 2023年
- 2024年
- 2022-2024全期

使用方法:
    python3 v2/research/backtest_historical.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/historical_backtest.csv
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

from v2.rule_library import (
    Strategy,
    load_aliases,
    load_base_filters,
    run_backtest,
)
from v2.rule_library.schema import Rule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("historical")


def load_panel(data_path: str, date_start: str = None, date_end: str = None):
    """加载周频数据面板"""
    import glob

    import numpy as np

    p = Path(data_path)
    files = sorted(glob.glob(str(p / "factors_*_all.csv")))

    dfs = []
    for fp in files:
        stem = Path(fp).stem
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        date_str = parts[1]
        try:
            date = pd.to_datetime(date_str, format="%Y%m%d")
        except Exception:
            continue
        if date_start and date < pd.to_datetime(date_start):
            continue
        if date_end and date > pd.to_datetime(date_end):
            continue
        df = pd.read_csv(fp)
        if "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "stock_id"})
        df["date"] = date
        dfs.append(df)

    panel = pd.concat(dfs, ignore_index=True)

    # 过滤异常周
    bad = []
    for d, g in panel.groupby("date"):
        valid = g["pchg"].dropna()
        if (
            len(valid) == 0
            or (valid == -1.0).sum() > len(valid) * 0.5
            or np.isinf(valid).any()
        ):
            bad.append(d)
    if bad:
        panel = panel[~panel["date"].isin(bad)]

    return panel


def create_top3_strategies(base_filters: list[Rule]) -> list[Strategy]:
    """创建Top 3策略"""
    strategies = []

    # S0259: 质量价值动量
    strategies.append(
        Strategy(
            name="S0259_质量价值动量",
            hard_filters=base_filters,
            soft_filters=[
                Rule(op="gt", column="gross_income_ratio", params={"value": 0.30}),
                Rule(op="between", column="PEG", params={"low": 0, "high": 1.0}),
                Rule(op="gt", column="MAC60", params={"value": 1.0}),
            ],
            sort_by=Rule(op="sort", column="Rank1M", params={"ascending": False}),
            n_stocks=30,
            rebalance_weeks=1,
        )
    )

    # S0238: 成长技术突破
    strategies.append(
        Strategy(
            name="S0238_成长技术突破",
            hard_filters=base_filters,
            soft_filters=[
                Rule(op="gt", column="net_profit_growth_rate", params={"value": 0.20}),
                Rule(op="gt", column="MAC60", params={"value": 1.0}),
            ],
            sort_by=Rule(op="sort", column="Rank1M", params={"ascending": False}),
            n_stocks=50,
            rebalance_weeks=1,
            stage1_top_pct=0.20,
            stage1_sort=Rule(op="sort", column="Rank1M", params={"ascending": False}),
        )
    )

    # S0344: 质量技术
    strategies.append(
        Strategy(
            name="S0344_质量技术",
            hard_filters=base_filters,
            soft_filters=[
                Rule(op="gt", column="eps_ttm", params={"value": 0.3}),
                Rule(op="gt", column="roe_ttm", params={"value": 0.08}),
                Rule(op="gt", column="MAC60", params={"value": 1.0}),
            ],
            sort_by=Rule(op="sort", column="Rank1M", params={"ascending": False}),
            n_stocks=50,
            rebalance_weeks=1,
        )
    )

    # 戴维斯双击
    strategies.append(
        Strategy(
            name="戴维斯双击",
            hard_filters=base_filters,
            soft_filters=[
                Rule(op="between", column="PEG", params={"low": 0, "high": 1.0}),
                Rule(op="gt", column="net_profit_growth_rate", params={"value": 0.20}),
            ],
            sort_by=Rule(op="sort", column="Rank1M", params={"ascending": False}),
            n_stocks=30,
            rebalance_weeks=1,
        )
    )

    return strategies


def backtest_period(
    panel: pd.DataFrame, strategies: list[Strategy], period_name: str
) -> list[dict]:
    """在指定时期回测所有策略"""
    logger.info(f"\n{'=' * 80}")
    logger.info(f"回测时期: {period_name}")
    logger.info(f"{'=' * 80}")
    logger.info(
        f"数据: {len(panel)} 行, {panel['date'].nunique()} 周, "
        f"{panel['stock_id'].nunique()} 只股票"
    )

    results = []
    for strategy in strategies:
        logger.info(f"\n回测策略: {strategy.name}")
        result = run_backtest(panel, strategy, periods_per_year=52)

        row = {
            "period": period_name,
            "strategy": strategy.name,
            "n_weeks": result.n_weeks,
            "ann_return": result.metrics["ann_return"],
            "ann_vol": result.metrics["ann_vol"],
            "sharpe": result.metrics["sharpe"],
            "sortino": result.metrics["sortino"],
            "max_drawdown": result.metrics["max_drawdown"],
            "calmar": result.metrics["calmar"],
            "ir": result.metrics["ir"],
            "win_rate": result.metrics["win_rate"],
            "avg_holdings": result.avg_holdings,
            "fill_rate": result.fill_rate,
            "composite_score": result.composite_score,
        }

        logger.info(f"  年化收益: {row['ann_return'] * 100:.2f}%")
        logger.info(f"  Sortino: {row['sortino']:.2f}")
        logger.info(f"  最大回撤: {row['max_drawdown'] * 100:.2f}%")
        logger.info(f"  平均持仓: {row['avg_holdings']:.1f}只")

        results.append(row)

    return results


def generate_historical_report(all_results: list[dict], output_path: Path):
    """生成历史回测报告"""
    df = pd.DataFrame(all_results)

    logger.info("\n" + "=" * 120)
    logger.info("历史回测汇总报告")
    logger.info("=" * 120)

    # 按策略分组
    for strategy_name in df["strategy"].unique():
        logger.info(f"\n策略: {strategy_name}")
        logger.info("-" * 100)

        df_strategy = df[df["strategy"] == strategy_name]

        print(
            f"\n{'时期':<15} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | "
            f"{'胜率':<8} | {'平均持仓':<10}"
        )
        print("-" * 80)

        for _, row in df_strategy.iterrows():
            print(
                f"{row['period']:<15} | {row['ann_return'] * 100:>9.2f}% | "
                f"{row['sortino']:>8.2f} | {row['max_drawdown'] * 100:>9.2f}% | "
                f"{row['win_rate'] * 100:>7.2f}% | {row['avg_holdings']:>9.1f}只"
            )

        # 计算平均表现
        avg_return = df_strategy["ann_return"].mean()
        avg_sortino = df_strategy["sortino"].mean()
        avg_mdd = df_strategy["max_drawdown"].mean()

        print("-" * 80)
        print(
            f"{'平均':<15} | {avg_return * 100:>9.2f}% | {avg_sortino:>8.2f} | "
            f"{avg_mdd * 100:>9.2f}% |"
        )

    # 保存CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n结果已保存: {output_path}")

    # 生成详细报告
    report_path = output_path.parent / (output_path.stem + "_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 120 + "\n")
        f.write("Rule Library策略历史回测报告\n")
        f.write("=" * 120 + "\n\n")

        for strategy_name in df["strategy"].unique():
            f.write(f"\n策略: {strategy_name}\n")
            f.write("-" * 100 + "\n")

            df_strategy = df[df["strategy"] == strategy_name]
            f.write(df_strategy.to_string(index=False))
            f.write("\n\n")

            # 稳定性分析
            std_return = df_strategy["ann_return"].std()
            std_sortino = df_strategy["sortino"].std()

            f.write("稳定性分析:\n")
            f.write(f"  年化收益标准差: {std_return * 100:.2f}%\n")
            f.write(f"  Sortino标准差: {std_sortino:.2f}\n")
            f.write(f"  {'稳定' if std_return < 0.15 else '波动较大'}\n")
            f.write("\n")

    logger.info(f"详细报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="周频数据目录")
    parser.add_argument(
        "--out", default="data_cache/temp/research/historical_backtest.csv"
    )

    args = parser.parse_args()

    # 加载配置
    aliases = load_aliases(_HERE.parent / "rule_library/configs/column_aliases.yaml")
    base = load_base_filters(
        _HERE.parent / "rule_library/configs/small_cap_base.yaml", aliases
    )

    # 创建策略
    strategies = create_top3_strategies(base)

    # 定义测试时期
    periods = [
        ("2022年", "2022-01-01", "2022-12-31"),
        ("2023年", "2023-01-01", "2023-12-31"),
        ("2024年", "2024-01-01", "2024-12-31"),
        ("2022-2024全期", "2022-01-01", "2024-12-31"),
    ]

    all_results = []

    for period_name, start_date, end_date in periods:
        # 加载数据
        panel = load_panel(args.data, start_date, end_date)

        if len(panel) == 0:
            logger.warning(f"时期 {period_name} 无数据，跳过")
            continue

        # 回测
        results = backtest_period(panel, strategies, period_name)
        all_results.extend(results)

    # 生成报告
    if all_results:
        generate_historical_report(all_results, Path(args.out))
    else:
        logger.error("没有回测结果")


if __name__ == "__main__":
    main()
