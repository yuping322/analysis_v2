"""
止盈换仓策略回测

策略逻辑：
- 初始：买入最小市值前N支股票，记录买入价
- 每周调仓规则：
  * 累计涨幅 > threshold（涨超过阈值）→ 卖出止盈，换入当前最小市值新股票
  * 其他情况 → 继续持有
- 对比基准：纯周调仓（每周完全重选）

测试阈值：10%, 15%, 20%, 30%, 50%, 100%

使用方法:
    python3 v2/research/backtest_take_profit.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/take_profit_backtest.csv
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
logger = logging.getLogger("take_profit")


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
        df = df[~df["date"].isin(bad)]
    return df


def simulate_weekly_rebalance(panel: pd.DataFrame, n_stocks: int) -> pd.Series:
    """基准：每周完全重选最小市值前N支"""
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


def simulate_take_profit(
    panel: pd.DataFrame, n_stocks: int, take_profit_threshold: float
) -> tuple:
    """
    止盈换仓策略：
    - 累计涨幅 > threshold → 卖出止盈，换入新的最小市值股票
    - 其他 → 继续持有

    take_profit_threshold: 正数，如0.20表示涨超20%就止盈

    Returns:
        (weekly_returns, avg_turnover, take_profit_count)
    """
    dates = sorted(panel["date"].unique())
    holdings = {}  # {stock_id: cumulative_return_since_buy}
    returns = []
    turnover_counts = []
    take_profit_counts = 0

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

        # 第一周：买入最小市值前N支
        if len(holdings) == 0:
            selected = df_valid.nsmallest(
                min(n_stocks, len(df_valid)), "circulating_market_cap"
            )
            for stock_id in selected["stock_id"]:
                holdings[stock_id] = 0.0  # 初始累计收益为0
            returns.append(selected["pchg"].mean())
            turnover_counts.append(len(holdings))
            continue

        # 当前持仓本周收益
        held_stocks = list(holdings.keys())
        held_df = df_valid[df_valid["stock_id"].isin(held_stocks)]

        # 计算本周收益
        ret = held_df["pchg"].mean() if len(held_df) > 0 else 0.0
        returns.append(ret)

        # 更新每只股票的累计收益
        new_holdings = {}
        take_profit_stocks = []

        for stock_id in held_stocks:
            stock_data = held_df[held_df["stock_id"] == stock_id]
            if len(stock_data) == 0:
                # 股票退市或数据缺失，移除
                continue

            weekly_return = stock_data["pchg"].iloc[0]
            # 更新累计收益：(1 + old_cum) * (1 + weekly) - 1
            old_cum = holdings[stock_id]
            new_cum = (1 + old_cum) * (1 + weekly_return) - 1

            # 判断是否触发止盈
            if new_cum > take_profit_threshold:
                take_profit_stocks.append(stock_id)
                take_profit_counts += 1
            else:
                new_holdings[stock_id] = new_cum

        # 需要补充的仓位数
        n_to_buy = len(take_profit_stocks) + (n_stocks - len(new_holdings))
        turnover_counts.append(len(take_profit_stocks))

        if n_to_buy > 0:
            # 从当前最小市值股票中，排除已持有的，选新股票
            not_held = df_valid[~df_valid["stock_id"].isin(new_holdings.keys())]
            new_stocks = not_held.nsmallest(
                min(n_to_buy, len(not_held)), "circulating_market_cap"
            )
            for stock_id in new_stocks["stock_id"]:
                new_holdings[stock_id] = 0.0  # 新买入，累计收益为0

        holdings = new_holdings

    avg_turnover = np.mean(turnover_counts)
    return pd.Series(returns, index=dates), avg_turnover, take_profit_counts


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
        "--out", default="data_cache/temp/research/take_profit_backtest.csv"
    )
    args = parser.parse_args()

    panel = load_data(args.data)
    bench_returns = panel.groupby("date")["pchg"].mean()

    # 测试的持仓数量和止盈阈值
    sizes = [5, 10]
    thresholds = [0.10, 0.15, 0.20, 0.30, 0.50, 1.0]

    all_results = []

    for n in sizes:
        logger.info(f"\n{'=' * 90}")
        logger.info(f"持仓数量: {n}支")
        logger.info(f"{'=' * 90}")

        # 基准：纯周调仓
        weekly_ret = simulate_weekly_rebalance(panel, n)
        m_base = calculate_metrics(weekly_ret, bench_returns, "周调仓(基准)")
        m_base["n_target"] = n
        m_base["threshold"] = -1
        m_base["avg_weekly_turnover"] = n
        m_base["avg_turnover_pct"] = 100.0
        m_base["take_profit_count"] = 0
        all_results.append(m_base)

        print(f"\n持仓{n}支 — 不同止盈阈值对比")
        print(
            f"{'止盈阈值':<15} | {'年化收益':>9} | {'Sortino':>8} | {'最大回撤':>9} | "
            f"{'超额收益':>9} | {'胜率':>7} | {'周换手率':>8} | {'止盈次数':>8} | {'vs基准':>9}"
        )
        print("-" * 120)

        base_ann = m_base["ann_return"]
        print(
            f"{'周调仓(基准)':<15} | {m_base['ann_return'] * 100:>8.2f}% | "
            f"{m_base['sortino']:>8.2f} | {m_base['max_drawdown'] * 100:>8.2f}% | "
            f"{m_base['excess_ann'] * 100:>8.2f}% | {m_base['win_rate'] * 100:>6.2f}% | "
            f"{'100%':>8} | {'—':>8} | {'—':>9}"
        )

        for thr in thresholds:
            label = f"止盈{thr * 100:.0f}%"
            ret_series, avg_to, tp_count = simulate_take_profit(panel, n, thr)
            m = calculate_metrics(ret_series, bench_returns, label)
            m["n_target"] = n
            m["threshold"] = thr
            m["avg_weekly_turnover"] = avg_to
            m["avg_turnover_pct"] = avg_to / n * 100
            m["take_profit_count"] = tp_count
            all_results.append(m)

            diff = m["ann_return"] - base_ann
            sign = "+" if diff >= 0 else ""
            print(
                f"{label:<15} | {m['ann_return'] * 100:>8.2f}% | "
                f"{m['sortino']:>8.2f} | {m['max_drawdown'] * 100:>8.2f}% | "
                f"{m['excess_ann'] * 100:>8.2f}% | {m['win_rate'] * 100:>6.2f}% | "
                f"{avg_to / n * 100:>7.0f}% | {tp_count:>8} | {sign}{diff * 100:>8.2f}%"
            )

    # 保存
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(all_results)
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
