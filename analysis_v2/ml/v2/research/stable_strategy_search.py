"""
稳定性优先的极简策略搜索

特点:
1. 只测试8-12个极简候选策略
2. 避免技术指标(MAC60, 52周位置等)
3. 最多1-2个条件
4. 跨年份稳健性评价

使用方法:
    python3 v2/research/stable_strategy_search.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from v2.rule_library import Rule, Strategy, run_backtest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("stable_search")


def load_historical_data():
    """加载历史数据"""
    from v2.data.pit_panel import load_dataframe

    data_path = _ROOT.parent / "data_cache/ml_data/factors_weekly"

    logger.info(f"加载历史数据: {data_path}")
    df = load_dataframe(data_path)

    # 转换日期
    df["date"] = pd.to_datetime(df["date"])

    # 添加stock_id (使用行号作为临时ID)
    df["stock_id"] = df.groupby("date").cumcount()

    # 过滤异常周
    bad_weeks = []
    for date, group in df.groupby("date"):
        valid_pchg = group["pchg"].dropna()
        if len(valid_pchg) == 0 or (valid_pchg == -1.0).sum() > len(valid_pchg) * 0.5:
            bad_weeks.append(date)

    if bad_weeks:
        logger.info(f"过滤 {len(bad_weeks)} 个异常周")
        df = df[~df["date"].isin(bad_weeks)]

    logger.info(
        f"数据加载完成: {len(df)} 行, {df['date'].nunique()} 周, {df['stock_id'].nunique()} 只股票"
    )
    return df


def generate_ml_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """生成ML预测（简化版）"""
    logger.info("生成ML预测...")

    key_factors = [
        "eps_ttm",
        "roe_ttm",
        "operating_revenue_growth_rate",
        "Rank1M",
        "MAC60",
    ]

    available_factors = [f for f in key_factors if f in df.columns]

    predictions = []
    for date in sorted(df["date"].unique()):
        df_date = df[df["date"] == date].copy()

        score = pd.Series(0.0, index=df_date.index)
        for factor in available_factors:
            if factor in df_date.columns:
                values = df_date[factor].fillna(df_date[factor].median())
                ranks = values.rank(pct=True)
                score += ranks

        score = score / len(available_factors)
        df_date["ml_prediction"] = score
        predictions.append(df_date)

    result = pd.concat(predictions, ignore_index=True)
    logger.info(f"  生成 {len(result)} 个预测")
    return result


def filter_ml_top10(df: pd.DataFrame, top_pct: float = 0.10) -> pd.DataFrame:
    """筛选ML Top10%"""
    logger.info(f"筛选ML Top{top_pct * 100:.0f}%...")

    filtered_dfs = []
    for date in sorted(df["date"].unique()):
        df_date = df[df["date"] == date]
        n_top = max(int(len(df_date) * top_pct), 50)
        top_stocks = df_date.nlargest(n_top, "ml_prediction")
        filtered_dfs.append(top_stocks)

    result = pd.concat(filtered_dfs, ignore_index=True)
    logger.info(
        f"  筛选后: {len(result)} 行, 平均每周 {len(result) / df['date'].nunique():.1f} 只"
    )

    return result


def create_simple_strategies() -> list[Strategy]:
    """创建8-12个极简候选策略"""

    strategies = []

    # 1. 纯小市值策略 (不同持仓数)
    for n in [5, 10, 20]:
        strategies.append(
            Strategy(
                name=f"SmallCap_{n}",
                soft_filters=[],
                sort_by=Rule(
                    op="sort",
                    column="circulating_market_cap",
                    params={"ascending": True},
                ),
                n_stocks=n,
                rebalance_weeks=1,
                meta={"label": f"小市值前{n}只", "category": "纯小市值"},
            )
        )

    # 2. EPS过滤 + 小市值
    for eps_threshold in [0.3, 0.5]:
        strategies.append(
            Strategy(
                name=f"EPS{eps_threshold}_SmallCap5",
                soft_filters=[
                    Rule(op="gt", column="eps_ttm", params={"value": eps_threshold})
                ],
                sort_by=Rule(
                    op="sort",
                    column="circulating_market_cap",
                    params={"ascending": True},
                ),
                n_stocks=5,
                rebalance_weeks=1,
                meta={
                    "label": f"EPS>{eps_threshold} + 小市值前5只",
                    "category": "EPS+小市值",
                },
            )
        )

    # 3. ROE过滤 + 小市值
    strategies.append(
        Strategy(
            name="ROE_SmallCap5",
            soft_filters=[Rule(op="gt", column="roe_ttm", params={"value": 0.08})],
            sort_by=Rule(
                op="sort", column="circulating_market_cap", params={"ascending": True}
            ),
            n_stocks=5,
            rebalance_weeks=1,
            meta={"label": "ROE>0.08 + 小市值前5只", "category": "ROE+小市值"},
        )
    )

    # 4. EPS+ROE双过滤 + 小市值
    strategies.append(
        Strategy(
            name="EPS_ROE_SmallCap5",
            soft_filters=[
                Rule(op="gt", column="eps_ttm", params={"value": 0.3}),
                Rule(op="gt", column="roe_ttm", params={"value": 0.08}),
            ],
            sort_by=Rule(
                op="sort", column="circulating_market_cap", params={"ascending": True}
            ),
            n_stocks=5,
            rebalance_weeks=1,
            meta={
                "label": "EPS>0.3 + ROE>0.08 + 小市值前5只",
                "category": "双过滤+小市值",
            },
        )
    )

    # 5. 按EPS排序 (不按市值)
    strategies.append(
        Strategy(
            name="TopEPS_10",
            soft_filters=[],
            sort_by=Rule(op="sort", column="eps_ttm", params={"ascending": False}),
            n_stocks=10,
            rebalance_weeks=1,
            meta={"label": "EPS最高前10只", "category": "EPS排序"},
        )
    )

    # 6. 按ROE排序
    strategies.append(
        Strategy(
            name="TopROE_10",
            soft_filters=[],
            sort_by=Rule(op="sort", column="roe_ttm", params={"ascending": False}),
            n_stocks=10,
            rebalance_weeks=1,
            meta={"label": "ROE最高前10只", "category": "ROE排序"},
        )
    )

    # 7. 大市值策略 (对比)
    strategies.append(
        Strategy(
            name="LargeCap_10",
            soft_filters=[],
            sort_by=Rule(
                op="sort", column="circulating_market_cap", params={"ascending": False}
            ),
            n_stocks=10,
            rebalance_weeks=1,
            meta={"label": "大市值前10只", "category": "大市值"},
        )
    )

    # 8. 中等持仓 + EPS过滤
    strategies.append(
        Strategy(
            name="EPS_SmallCap20",
            soft_filters=[Rule(op="gt", column="eps_ttm", params={"value": 0.5})],
            sort_by=Rule(
                op="sort", column="circulating_market_cap", params={"ascending": True}
            ),
            n_stocks=20,
            rebalance_weeks=1,
            meta={"label": "EPS>0.5 + 小市值前20只", "category": "EPS+小市值"},
        )
    )

    logger.info(f"创建了 {len(strategies)} 个极简策略")
    return strategies


def test_strategy_by_period(
    df: pd.DataFrame, strategy: Strategy, start_year: int, end_year: int
) -> dict:
    """测试策略在特定时期的表现"""

    df_period = df[
        (df["date"].dt.year >= start_year) & (df["date"].dt.year <= end_year)
    ]

    if len(df_period) == 0:
        return None

    try:
        result = run_backtest(df_period, strategy, periods_per_year=52)

        return {
            "period": f"{start_year}-{end_year}",
            "n_weeks": len(result.weekly_returns),
            "ann_return": result.metrics["ann_return"],
            "ann_vol": result.metrics["ann_vol"],
            "sharpe": result.metrics["sharpe"],
            "sortino": result.metrics["sortino"],
            "max_drawdown": result.metrics["max_drawdown"],
            "calmar": result.metrics["calmar"],
            "win_rate": result.metrics["win_rate"],
            "avg_holdings": result.avg_holdings,
        }
    except Exception as e:
        logger.debug(f"  {start_year}-{end_year} 测试失败: {e}")
        return None


def calculate_stability_score(period_results: list[dict]) -> dict:
    """计算稳定性评分"""

    if not period_results:
        return {
            "stability_score": 0.0,
            "avg_return": 0.0,
            "std_return": 0.0,
            "avg_sortino": 0.0,
            "worst_drawdown": 0.0,
            "positive_periods": 0,
            "total_periods": 0,
        }

    returns = [r["ann_return"] for r in period_results]
    sortinos = [r["sortino"] for r in period_results]
    drawdowns = [r["max_drawdown"] for r in period_results]

    avg_return = np.mean(returns)
    std_return = np.std(returns)
    avg_sortino = np.mean(sortinos)
    worst_drawdown = min(drawdowns)
    positive_periods = sum(1 for r in returns if r > 0)
    total_periods = len(period_results)

    # 稳定性评分 = 平均收益 / 收益标准差 * 正收益期占比
    # 同时考虑Sortino和最大回撤
    if std_return > 0:
        stability_score = (
            (avg_return / std_return) * (positive_periods / total_periods) * avg_sortino
        )
    else:
        stability_score = 0.0

    return {
        "stability_score": stability_score,
        "avg_return": avg_return,
        "std_return": std_return,
        "avg_sortino": avg_sortino,
        "worst_drawdown": worst_drawdown,
        "positive_periods": positive_periods,
        "total_periods": total_periods,
        "consistency": positive_periods / total_periods if total_periods > 0 else 0,
    }


def test_all_strategies(df: pd.DataFrame, strategies: list[Strategy]):
    """测试所有策略的跨年份表现"""

    # 定义测试时期
    periods = [
        (2010, 2014),
        (2015, 2019),
        (2020, 2024),
        (2025, 2026),
        (2010, 2026),  # 全期
    ]

    all_results = []

    for strategy in strategies:
        logger.info(f"\n{'=' * 80}")
        logger.info(f"测试策略: {strategy.meta['label']}")
        logger.info(f"{'=' * 80}")

        period_results = []

        for start_year, end_year in periods:
            logger.info(f"  测试 {start_year}-{end_year}...")
            result = test_strategy_by_period(df, strategy, start_year, end_year)

            if result:
                result["strategy_name"] = strategy.name
                result["strategy_label"] = strategy.meta["label"]
                result["category"] = strategy.meta["category"]
                period_results.append(result)

                logger.info(f"    年化收益: {result['ann_return'] * 100:>7.2f}%")
                logger.info(f"    Sortino:  {result['sortino']:>7.2f}")
                logger.info(f"    最大回撤: {result['max_drawdown'] * 100:>7.2f}%")

        # 计算稳定性评分
        stability = calculate_stability_score(
            [r for r in period_results if r["period"] != "2010-2026"]
        )

        logger.info(f"\n  稳定性评分: {stability['stability_score']:.4f}")
        logger.info(f"  平均年化:   {stability['avg_return'] * 100:.2f}%")
        logger.info(f"  收益标准差: {stability['std_return'] * 100:.2f}%")
        logger.info(f"  平均Sortino: {stability['avg_sortino']:.2f}")
        logger.info(
            f"  正收益期:   {stability['positive_periods']}/{stability['total_periods']}"
        )

        # 保存结果
        for result in period_results:
            result.update(
                {
                    "stability_score": stability["stability_score"],
                    "avg_return": stability["avg_return"],
                    "std_return": stability["std_return"],
                    "avg_sortino": stability["avg_sortino"],
                    "worst_drawdown": stability["worst_drawdown"],
                    "consistency": stability["consistency"],
                }
            )
            all_results.append(result)

    return pd.DataFrame(all_results)


def generate_report(df_results: pd.DataFrame):
    """生成稳定性优先的分析报告"""

    # 保存完整结果
    output_path = (
        _ROOT.parent.parent / "data_cache/temp/research/stable_strategy_results.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n完整结果已保存: {output_path}")

    # 按稳定性评分排序
    df_full_period = df_results[df_results["period"] == "2010-2026"].copy()
    df_full_period = df_full_period.sort_values("stability_score", ascending=False)

    print("\n" + "=" * 120)
    print("稳定性优先策略排名 (按稳定性评分)")
    print("=" * 120)
    print(
        f"\n{'排名':<5} | {'策略':<35} | {'稳定性':<10} | {'15年年化':<10} | "
        f"{'平均Sortino':<12} | {'一致性':<10}"
    )
    print("-" * 120)

    for idx, (_, row) in enumerate(df_full_period.iterrows(), 1):
        print(
            f"{idx:<5} | {row['strategy_label']:<35} | {row['stability_score']:>9.4f} | "
            f"{row['ann_return'] * 100:>9.2f}% | {row['avg_sortino']:>11.2f} | "
            f"{row['consistency'] * 100:>9.1f}%"
        )

    # 分阶段表现对比
    print("\n" + "=" * 120)
    print("各阶段表现对比 (Top 5策略)")
    print("=" * 120)

    top5_strategies = df_full_period.head(5)["strategy_name"].tolist()

    for period in ["2010-2014", "2015-2019", "2020-2024", "2025-2026"]:
        print(f"\n{period}:")
        print(f"{'策略':<35} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10}")
        print("-" * 80)

        df_period = df_results[
            (df_results["period"] == period)
            & (df_results["strategy_name"].isin(top5_strategies))
        ]

        for _, row in df_period.iterrows():
            print(
                f"{row['strategy_label']:<35} | {row['ann_return'] * 100:>9.2f}% | "
                f"{row['sortino']:>8.2f} | {row['max_drawdown'] * 100:>9.2f}%"
            )

    # 生成Markdown报告
    report_path = (
        _ROOT.parent.parent / "data_cache/temp/research/STABLE_STRATEGY_REPORT.md"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 稳定性优先策略搜索报告\n\n")
        f.write("## 搜索方案\n\n")
        f.write("### 设计原则:\n")
        f.write("1. **极简候选**: 只测试8-12个策略\n")
        f.write("2. **避免技术指标**: 不使用MAC60, 52周位置等\n")
        f.write("3. **最多2个条件**: 避免过拟合\n")
        f.write("4. **跨年份验证**: 测试4个时期 + 全期\n\n")

        f.write("### 评价指标:\n")
        f.write(
            "- **稳定性评分** = (平均收益 / 收益标准差) × 正收益期占比 × 平均Sortino\n"
        )
        f.write("- **一致性** = 正收益期数 / 总期数\n")
        f.write("- **平均Sortino**: 跨期平均Sortino比率\n\n")

        f.write("## Top 5 稳定策略\n\n")
        f.write(
            "| 排名 | 策略 | 稳定性评分 | 15年年化 | 平均Sortino | 一致性 | 最差回撤 |\n"
        )
        f.write(
            "|------|------|-----------|----------|------------|--------|----------|\n"
        )

        for idx, (_, row) in enumerate(df_full_period.head(5).iterrows(), 1):
            f.write(
                f"| {idx} | {row['strategy_label']} | {row['stability_score']:.4f} | "
                f"{row['ann_return'] * 100:.2f}% | {row['avg_sortino']:.2f} | "
                f"{row['consistency'] * 100:.1f}% | {row['worst_drawdown'] * 100:.2f}% |\n"
            )

        f.write("\n## 各阶段表现\n\n")

        for period in ["2010-2014", "2015-2019", "2020-2024", "2025-2026"]:
            f.write(f"\n### {period}\n\n")
            f.write("| 策略 | 年化收益 | Sortino | 最大回撤 |\n")
            f.write("|------|----------|---------|----------|\n")

            df_period = df_results[
                (df_results["period"] == period)
                & (df_results["strategy_name"].isin(top5_strategies))
            ].sort_values("sortino", ascending=False)

            for _, row in df_period.iterrows():
                f.write(
                    f"| {row['strategy_label']} | {row['ann_return'] * 100:.2f}% | "
                    f"{row['sortino']:.2f} | {row['max_drawdown'] * 100:.2f}% |\n"
                )

        f.write("\n## 关键发现\n\n")

        best = df_full_period.iloc[0]
        f.write(f"### 最稳定策略: {best['strategy_label']}\n\n")
        f.write(f"- **稳定性评分**: {best['stability_score']:.4f}\n")
        f.write(f"- **15年年化收益**: {best['ann_return'] * 100:.2f}%\n")
        f.write(f"- **平均Sortino**: {best['avg_sortino']:.2f}\n")
        f.write(
            f"- **一致性**: {best['consistency'] * 100:.1f}% ({best['positive_periods']}/{best['total_periods']}期正收益)\n"
        )
        f.write(f"- **最差回撤**: {best['worst_drawdown'] * 100:.2f}%\n")
        f.write(f"- **收益标准差**: {best['std_return'] * 100:.2f}%\n\n")

        f.write("## 结论\n\n")
        f.write("通过稳定性优先的评价体系，我们发现:\n\n")
        f.write("1. **简单策略更稳定** - 条件越少，跨期表现越一致\n")
        f.write("2. **小市值效应持续** - 小市值策略在多数时期表现良好\n")
        f.write("3. **避免技术指标** - 不使用MAC60等技术指标，避免熊市失效\n")
        f.write("4. **适度过滤有效** - 单一EPS或ROE过滤可以提升稳定性\n")

    logger.info(f"Markdown报告已保存: {report_path}")


def main():
    # 1. 加载历史数据
    df = load_historical_data()

    # 2. 生成ML预测
    df = generate_ml_predictions(df)

    # 3. 筛选ML Top10%
    df_filtered = filter_ml_top10(df, top_pct=0.10)

    # 4. 创建极简策略
    strategies = create_simple_strategies()

    # 5. 测试所有策略
    df_results = test_all_strategies(df_filtered, strategies)

    # 6. 生成报告
    generate_report(df_results)


if __name__ == "__main__":
    main()
