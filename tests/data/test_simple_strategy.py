"""
测试简单策略: ML Top10% + EPS>0.5 + 小市值前5

对比网格搜索发现的复杂策略 vs 简单策略的表现

使用方法:
    python3 v2/research/test_simple_strategy.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from v2.rule_library import Rule, Strategy, run_backtest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("test_simple")


def load_historical_data():
    """加载历史数据"""
    from v2.data.pit_panel import load_dataframe

    data_path = _ROOT.parent / "data_cache/ml_data/factors_weekly"

    logger.info(f"加载历史数据: {data_path}")
    df = load_dataframe(data_path)

    # 转换日期
    df["date"] = pd.to_datetime(df["date"])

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


def test_strategies(df: pd.DataFrame):
    """测试多个策略"""

    # 策略1: ML Top10% + 小市值前5 (最简单)
    strategy1 = Strategy(
        name="ML_Top10_SmallCap5",
        filters=[],
        sort_key=Rule(
            op="sort", column="circulating_market_cap", params={"ascending": True}
        ),
        n_stocks=5,
        rebalance_weeks=1,
        meta={"label": "ML Top10% + 小市值前5"},
    )

    # 策略2: ML Top10% + EPS>0.5 + 小市值前5
    strategy2 = Strategy(
        name="ML_Top10_EPS_SmallCap5",
        filters=[Rule(op="gt", column="eps_ttm", params={"value": 0.5})],
        sort_key=Rule(
            op="sort", column="circulating_market_cap", params={"ascending": True}
        ),
        n_stocks=5,
        rebalance_weeks=1,
        meta={"label": "ML Top10% + EPS>0.5 + 小市值前5"},
    )

    # 策略3: ML Top10% + EPS>0.3 + ROE>0.08 + 小市值前5
    strategy3 = Strategy(
        name="ML_Top10_EPS_ROE_SmallCap5",
        filters=[
            Rule(op="gt", column="eps_ttm", params={"value": 0.3}),
            Rule(op="gt", column="roe_ttm", params={"value": 0.08}),
        ],
        sort_key=Rule(
            op="sort", column="circulating_market_cap", params={"ascending": True}
        ),
        n_stocks=5,
        rebalance_weeks=1,
        meta={"label": "ML Top10% + EPS>0.3 + ROE>0.08 + 小市值前5"},
    )

    # 策略4: 网格搜索发现的策略 (ML_Rule_0285)
    # EPS>0.3 + ROE>0.08 + 净利润增速>0.2 + PE<25 + MAC60>1.0 + 小市值前5
    strategy4 = Strategy(
        name="ML_Rule_0285_Complex",
        filters=[
            Rule(op="gt", column="eps_ttm", params={"value": 0.3}),
            Rule(op="gt", column="roe_ttm", params={"value": 0.08}),
            Rule(
                op="gt", column="operating_revenue_growth_rate", params={"value": 0.2}
            ),
            Rule(op="gt", column="pe_ratio_inv", params={"value": 0.04}),  # PE < 25
            Rule(op="gt", column="MAC60", params={"value": 1.0}),
        ],
        sort_key=Rule(
            op="sort", column="circulating_market_cap", params={"ascending": True}
        ),
        n_stocks=5,
        rebalance_weeks=1,
        meta={"label": "网格搜索策略 (ML_Rule_0285)"},
    )

    strategies = [strategy1, strategy2, strategy3, strategy4]

    results = []
    for strategy in strategies:
        logger.info(f"\n测试策略: {strategy.meta['label']}")
        try:
            result = run_backtest(df, strategy, periods_per_year=52)

            results.append(
                {
                    "name": strategy.name,
                    "label": strategy.meta["label"],
                    "n_weeks": len(result.weekly_returns),
                    "ann_return": result.metrics["ann_return"],
                    "ann_vol": result.metrics["ann_vol"],
                    "sharpe": result.metrics["sharpe"],
                    "sortino": result.metrics["sortino"],
                    "max_drawdown": result.metrics["max_drawdown"],
                    "calmar": result.metrics["calmar"],
                    "win_rate": result.metrics["win_rate"],
                    "avg_holdings": result.avg_holdings,
                    "fill_rate": result.fill_rate,
                }
            )

            logger.info(f"  年化收益: {result.metrics['ann_return'] * 100:.2f}%")
            logger.info(f"  Sortino: {result.metrics['sortino']:.2f}")
            logger.info(f"  最大回撤: {result.metrics['max_drawdown'] * 100:.2f}%")
            logger.info(f"  平均持仓: {result.avg_holdings:.1f} 只")

        except API_EXCEPTIONS as e:
            logger.error(f"  策略测试失败: {e}")
            continue

    # 保存结果
    df_results = pd.DataFrame(results)
    output_path = (
        _ROOT.parent.parent
        / "data_cache/temp/research/simple_vs_complex_strategies.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n结果已保存: {output_path}")

    # 打印对比
    print("\n" + "=" * 120)
    print("简单策略 vs 复杂策略对比 (15年历史数据)")
    print("=" * 120)
    print(
        f"\n{'策略':<40} | {'年化收益':<10} | {'Sortino':<8} | {'最大回撤':<10} | {'平均持仓':<10}"
    )
    print("-" * 120)

    for _, row in df_results.iterrows():
        print(
            f"{row['label']:<40} | {row['ann_return'] * 100:>9.2f}% | "
            f"{row['sortino']:>8.2f} | {row['max_drawdown'] * 100:>9.2f}% | "
            f"{row['avg_holdings']:>9.1f}"
        )

    print("\n" + "=" * 120)
    print("关键发现:")
    print("=" * 120)

    # 找出最优策略
    best_idx = df_results["sortino"].idxmax()
    best = df_results.loc[best_idx]

    print(f"\n最优策略 (按Sortino排序): {best['label']}")
    print(f"  年化收益: {best['ann_return'] * 100:.2f}%")
    print(f"  Sortino: {best['sortino']:.2f}")
    print(f"  最大回撤: {best['max_drawdown'] * 100:.2f}%")
    print(f"  平均持仓: {best['avg_holdings']:.1f} 只")

    # 对比简单 vs 复杂
    simple = df_results[df_results["name"] == "ML_Top10_SmallCap5"].iloc[0]
    complex_grid = df_results[df_results["name"] == "ML_Rule_0285_Complex"].iloc[0]

    print("\n简单策略 vs 网格搜索复杂策略:")
    print(f"  简单策略年化收益: {simple['ann_return'] * 100:.2f}%")
    print(f"  复杂策略年化收益: {complex_grid['ann_return'] * 100:.2f}%")
    print(
        f"  收益差异: {(simple['ann_return'] - complex_grid['ann_return']) * 100:+.2f}%"
    )
    print(f"\n  简单策略Sortino: {simple['sortino']:.2f}")
    print(f"  复杂策略Sortino: {complex_grid['sortino']:.2f}")
    print(f"  Sortino差异: {simple['sortino'] - complex_grid['sortino']:+.2f}")
    print(f"\n  简单策略最大回撤: {simple['max_drawdown'] * 100:.2f}%")
    print(f"  复杂策略最大回撤: {complex_grid['max_drawdown'] * 100:.2f}%")
    print(
        f"  回撤差异: {(simple['max_drawdown'] - complex_grid['max_drawdown']) * 100:+.2f}%"
    )


def main():
    # 1. 加载历史数据
    df = load_historical_data()

    # 2. 生成ML预测
    df = generate_ml_predictions(df)

    # 3. 筛选ML Top10%
    df_filtered = filter_ml_top10(df, top_pct=0.10)

    # 4. 测试策略
    test_strategies(df_filtered)


if __name__ == "__main__":
    main()
