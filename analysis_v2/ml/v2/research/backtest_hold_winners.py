"""
持赢止损策略回测

策略逻辑：
- 初始：买入最小市值前N支股票
- 每周调仓规则：
  * 涨了的股票 → 继续持有（不动）
  * 跌了的股票 → 卖出，用空出的仓位买入当前最小市值的新股票（不在持仓中的）
- 对比基准：纯周调仓（每周完全重选最小市值前N支）

使用方法:
    python3 v2/research/backtest_hold_winners.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/hold_winners_backtest.csv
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("hold_winners")


def load_data(data_path: str) -> pd.DataFrame:
    from v2.data.pit_panel import load_dataframe

    logger.info(f"加载数据: {data_path}")
    df = load_dataframe(data_path)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "stock_id"})
    df["date"] = pd.to_datetime(df["date"])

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

    logger.info(f"数据: {df['date'].nunique()} 周, {df['stock_id'].nunique()} 只股票")
    return df


def simulate_weekly_rebalance(panel: pd.DataFrame, n_stocks: int) -> pd.Series:
    """
    基准策略：每周完全重选最小市值前N支
    """
    returns = []
    dates = sorted(panel["date"].unique())

    for date in dates:
        df_date = panel[panel["date"] == date]
        df_valid = df_date[
            df_date["circulating_market_cap"].notna()
            & (df_date["circulating_market_cap"] > 0)
        ]
        if len(df_valid) == 0:
            returns.append(0.0)
            continue
        selected = df_valid.nsmallest(
            min(n_stocks, len(df_valid)), "circulating_market_cap"
        )
        returns.append(selected["pchg"].mean())

    return pd.Series(returns, index=dates)


def simulate_hold_winners(panel: pd.DataFrame, n_stocks: int) -> tuple:
    """
    持赢止损策略：
    - 涨了的股票继续持有
    - 跌了的股票卖出，换入当前最小市值的新股票（不在持仓中的）

    Returns:
        (weekly_returns, turnover_stats)
    """
    dates = sorted(panel["date"].unique())
    holdings: set[str] = set()  # 当前持仓
    returns = []
    turnover_counts = []  # 每周换出的股票数

    for i, date in enumerate(dates):
        df_date = panel[panel["date"] == date]
        df_valid = df_date[
            df_date["circulating_market_cap"].notna()
            & (df_date["circulating_market_cap"] > 0)
            & df_date["pchg"].notna()
        ].copy()

        if len(df_valid) == 0:
            returns.append(0.0)
            turnover_counts.append(0)
            continue

        # 第一周：直接买入最小市值前N支
        if len(holdings) == 0:
            selected = df_valid.nsmallest(
                min(n_stocks, len(df_valid)), "circulating_market_cap"
            )
            holdings = set(selected["stock_id"].tolist())
            ret = selected["pchg"].mean()
            returns.append(ret)
            turnover_counts.append(len(holdings))
            continue

        # 计算当前持仓的本周收益
        held_df = df_valid[df_valid["stock_id"].isin(holdings)]

        # 找出跌了的股票（pchg < 0）
        losers = set(held_df[held_df["pchg"] < 0]["stock_id"].tolist())

        # 找出涨了或持平的股票（继续持有）
        winners = holdings - losers

        # 计算本周收益（所有持仓的平均）
        if len(held_df) > 0:
            ret = held_df["pchg"].mean()
        else:
            ret = 0.0
        returns.append(ret)

        # 调仓：卖出跌了的股票，买入新的最小市值股票
        n_to_buy = len(losers)  # 需要补充的仓位数
        turnover_counts.append(n_to_buy)

        if n_to_buy > 0:
            # 从当前最小市值股票中，排除已持有的winners，选新股票
            not_held = df_valid[~df_valid["stock_id"].isin(winners)]
            new_stocks = not_held.nsmallest(
                min(n_to_buy, len(not_held)), "circulating_market_cap"
            )
            new_holdings = winners | set(new_stocks["stock_id"].tolist())
        else:
            new_holdings = winners

        # 如果持仓不足N支（某些股票退市等），补充
        if len(new_holdings) < n_stocks:
            not_held = df_valid[~df_valid["stock_id"].isin(new_holdings)]
            extra = not_held.nsmallest(
                min(n_stocks - len(new_holdings), len(not_held)),
                "circulating_market_cap",
            )
            new_holdings = new_holdings | set(extra["stock_id"].tolist())

        holdings = new_holdings

    avg_turnover = np.mean(turnover_counts)
    logger.info(
        f"  平均每周换出: {avg_turnover:.1f}只 (目标持仓{n_stocks}只, "
        f"换手率{avg_turnover / n_stocks * 100:.1f}%)"
    )

    return pd.Series(returns, index=dates), turnover_counts


def calculate_metrics(returns: pd.Series, bench_returns: pd.Series, name: str) -> dict:
    if len(returns) == 0:
        return {}
    cum = (1 + returns).cumprod()
    bench_cum = (1 + bench_returns).cumprod()
    n = len(returns)
    ann_return = float(cum.iloc[-1] ** (52 / n) - 1)
    bench_ann = float(bench_cum.iloc[-1] ** (52 / n) - 1)
    ann_vol = float(returns.std() * np.sqrt(52))
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    downside = returns[returns < 0]
    dd_std = downside.std() if len(downside) > 1 else 0.0
    sortino = (returns.mean() / dd_std * np.sqrt(52)) if dd_std > 0 else 0.0
    running_max = cum.expanding().max()
    drawdown = (cum - running_max) / running_max
    max_dd = float(drawdown.min())
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0
    win_rate = float((returns > 0).mean())
    total_return = float(cum.iloc[-1] - 1)

    return {
        "name": name,
        "n_weeks": n,
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "bench_ann": bench_ann,
        "excess_ann": ann_return - bench_ann,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--out", default="data_cache/temp/research/hold_winners_backtest.csv"
    )
    args = parser.parse_args()

    panel = load_data(args.data)
    bench_returns = panel.groupby("date")["pchg"].mean()

    sizes = [5, 10, 30, 50]
    all_results = []

    for n in sizes:
        logger.info(f"\n{'=' * 70}")
        logger.info(f"持仓数量: {n}支")
        logger.info(f"{'=' * 70}")

        # 基准：纯周调仓
        logger.info(f"[基准] 每周完全重选最小市值前{n}支...")
        weekly_ret = simulate_weekly_rebalance(panel, n)
        m_weekly = calculate_metrics(weekly_ret, bench_returns, f"周调仓-前{n}")
        m_weekly["n_target"] = n
        m_weekly["strategy_type"] = "weekly_rebalance"
        all_results.append(m_weekly)

        # 持赢止损策略
        logger.info("[持赢] 涨了持有，跌了换新最小市值...")
        hw_ret, turnover = simulate_hold_winners(panel, n)
        m_hw = calculate_metrics(hw_ret, bench_returns, f"持赢止损-前{n}")
        m_hw["n_target"] = n
        m_hw["strategy_type"] = "hold_winners"
        m_hw["avg_weekly_turnover"] = np.mean(turnover)
        m_hw["avg_turnover_pct"] = np.mean(turnover) / n * 100
        all_results.append(m_hw)

        # 打印对比
        print(
            f"\n{'策略':<25} | {'年化收益':>9} | {'Sortino':>8} | {'最大回撤':>9} | "
            f"{'超额收益':>9} | {'胜率':>7} | {'周换手率':>8}"
        )
        print("-" * 100)
        for r in [m_weekly, m_hw]:
            turnover_str = f"{r.get('avg_turnover_pct', 100):.0f}%"
            print(
                f"{r['name']:<25} | {r['ann_return'] * 100:>8.2f}% | "
                f"{r['sortino']:>8.2f} | {r['max_drawdown'] * 100:>8.2f}% | "
                f"{r['excess_ann'] * 100:>8.2f}% | {r['win_rate'] * 100:>6.2f}% | "
                f"{turnover_str:>8}"
            )

        diff = m_hw["ann_return"] - m_weekly["ann_return"]
        sign = "+" if diff > 0 else ""
        print(f"\n  持赢止损 vs 周调仓: {sign}{diff * 100:.2f}% 年化收益差")

    # 汇总表
    print(f"\n\n{'=' * 100}")
    print("汇总对比：持赢止损 vs 周调仓")
    print(f"{'=' * 100}")
    print(
        f"\n{'策略':<25} | {'年化收益':>9} | {'Sortino':>8} | {'最大回撤':>9} | {'超额收益':>9} | {'周换手率':>8}"
    )
    print("-" * 90)
    for r in all_results:
        turnover_str = f"{r.get('avg_turnover_pct', 100):.0f}%"
        print(
            f"{r['name']:<25} | {r['ann_return'] * 100:>8.2f}% | "
            f"{r['sortino']:>8.2f} | {r['max_drawdown'] * 100:>8.2f}% | "
            f"{r['excess_ann'] * 100:>8.2f}% | {turnover_str:>8}"
        )

    # 保存
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(all_results)
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
