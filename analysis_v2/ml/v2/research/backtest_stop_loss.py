"""
止损阈值策略回测

策略逻辑：
- 初始：买入最小市值前N支股票
- 每周调仓规则：
  * 本周跌幅 < -threshold（跌超过阈值）→ 卖出，换入当前最小市值新股票
  * 其他情况（涨了、小跌）→ 继续持有
- 对比基准：纯周调仓（每周完全重选）

测试阈值：0%, 3%, 5%, 10%, 15%, 20%（0%即跌了就换）

使用方法:
    python3 v2/research/backtest_stop_loss.py \
        --data data_cache/ml_data/factors_weekly \
        --out data_cache/temp/research/stop_loss_backtest.csv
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
logger = logging.getLogger("stop_loss")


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


def simulate_stop_loss(
    panel: pd.DataFrame, n_stocks: int, stop_loss_threshold: float
) -> tuple:
    """
    止损策略：
    - 本周跌幅 < -threshold → 卖出换新
    - 其他 → 继续持有（不管涨多少都不卖）

    stop_loss_threshold: 正数，如0.05表示跌超5%才换
    """
    dates = sorted(panel["date"].unique())
    holdings: set[str] = set()
    returns = []
    turnover_counts = []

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
            holdings = set(selected["stock_id"].tolist())
            returns.append(selected["pchg"].mean())
            turnover_counts.append(len(holdings))
            continue

        # 当前持仓本周收益
        held_df = df_valid[df_valid["stock_id"].isin(holdings)]

        # 计算本周收益
        ret = held_df["pchg"].mean() if len(held_df) > 0 else 0.0
        returns.append(ret)

        # 找出触发止损的股票（跌幅超过阈值）
        losers = set(
            held_df[held_df["pchg"] < -stop_loss_threshold]["stock_id"].tolist()
        )
        survivors = holdings - losers

        n_to_buy = len(losers)
        turnover_counts.append(n_to_buy)

        if n_to_buy > 0:
            not_held = df_valid[~df_valid["stock_id"].isin(survivors)]
            new_stocks = not_held.nsmallest(
                min(n_to_buy, len(not_held)), "circulating_market_cap"
            )
            new_holdings = survivors | set(new_stocks["stock_id"].tolist())
        else:
            new_holdings = survivors

        # 补充不足的仓位（退市等情况）
        if len(new_holdings) < n_stocks:
            not_held = df_valid[~df_valid["stock_id"].isin(new_holdings)]
            extra = not_held.nsmallest(
                min(n_stocks - len(new_holdings), len(not_held)),
                "circulating_market_cap",
            )
            new_holdings = new_holdings | set(extra["stock_id"].tolist())

        holdings = new_holdings

    avg_turnover = np.mean(turnover_counts)
    return pd.Series(returns, index=dates), avg_turnover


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
        "--out", default="data_cache/temp/research/stop_loss_backtest.csv"
    )
    args = parser.parse_args()

    panel = load_data(args.data)
    bench_returns = panel.groupby("date")["pchg"].mean()

    # 测试的持仓数量和止损阈值
    sizes = [5, 10]
    thresholds = [0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]

    all_results = []

    for n in sizes:
        logger.info(f"\n{'=' * 80}")
        logger.info(f"持仓数量: {n}支")
        logger.info(f"{'=' * 80}")

        # 基准：纯周调仓
        weekly_ret = simulate_weekly_rebalance(panel, n)
        m_base = calculate_metrics(weekly_ret, bench_returns, "周调仓(基准)")
        m_base["n_target"] = n
        m_base["threshold"] = -1  # 标记为基准
        m_base["avg_weekly_turnover"] = n
        m_base["avg_turnover_pct"] = 100.0
        all_results.append(m_base)

        print(f"\n持仓{n}支 — 不同止损阈值对比")
        print(
            f"{'止损阈值':<12} | {'年化收益':>9} | {'Sortino':>8} | {'最大回撤':>9} | "
            f"{'超额收益':>9} | {'胜率':>7} | {'周换手率':>8} | {'vs基准':>9}"
        )
        print("-" * 105)

        base_ann = m_base["ann_return"]
        print(
            f"{'周调仓(基准)':<12} | {m_base['ann_return'] * 100:>8.2f}% | "
            f"{m_base['sortino']:>8.2f} | {m_base['max_drawdown'] * 100:>8.2f}% | "
            f"{m_base['excess_ann'] * 100:>8.2f}% | {m_base['win_rate'] * 100:>6.2f}% | "
            f"{'100%':>8} | {'—':>9}"
        )

        for thr in thresholds:
            label = f"止损{thr * 100:.0f}%" if thr > 0 else "止损0%(跌即换)"
            ret_series, avg_to = simulate_stop_loss(panel, n, thr)
            m = calculate_metrics(ret_series, bench_returns, label)
            m["n_target"] = n
            m["threshold"] = thr
            m["avg_weekly_turnover"] = avg_to
            m["avg_turnover_pct"] = avg_to / n * 100
            all_results.append(m)

            diff = m["ann_return"] - base_ann
            sign = "+" if diff >= 0 else ""
            print(
                f"{label:<12} | {m['ann_return'] * 100:>8.2f}% | "
                f"{m['sortino']:>8.2f} | {m['max_drawdown'] * 100:>8.2f}% | "
                f"{m['excess_ann'] * 100:>8.2f}% | {m['win_rate'] * 100:>6.2f}% | "
                f"{avg_to / n * 100:>7.0f}% | {sign}{diff * 100:>8.2f}%"
            )

    # 保存
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(all_results)
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
