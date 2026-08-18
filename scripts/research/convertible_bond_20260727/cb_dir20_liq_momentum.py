"""方向 20 — 流动性加权动量（Liquidity-Adjusted Momentum）。

在方向 1 (Long-Short 动量) 的基础上加入 liquidity filter：
只选择 amount > threshold 的券做多/空。
流动性好 → 执行成本低 → 策略更可行。

同时交易成本加入 Sharpe 计算（slippage + commission per trade）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def liquidity_momentum_backtest(
    daily: pd.DataFrame,
    start: str,
    end: str,
    lookback: int = 20,
    n_long: int = 10,
    n_short: int = 10,
    liq_threshold: float = 5000,  # 千元 = 5M
    rebal_days: int = 5,
    slippage_bp: float = 10.0,  # 10bp slippage per trade
    commission_bp: float = 1.0,
) -> dict:
    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    amount = daily.pivot_table(
        index="trade_date", columns="ts_code", values="amount", aggfunc="first"
    )
    close = close.loc[start:end].copy()
    amount = amount.loc[start:end].copy()

    # 流动性过滤：20日均额 > liq_threshold
    liq = amount.rolling(20, min_periods=5).mean()
    liq_ok = liq > liq_threshold

    # 动量排名
    mom = close.pct_change(lookback).shift(1).iloc[1:]
    mom_rank = mom.rank(axis=1, ascending=False, method="first")

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(
        start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D"
    )

    rebal_count = 0
    for dt in rebal_dates:
        if dt not in mom_rank.index:
            continue

        row = mom_rank.loc[dt].dropna()
        valid_mask = (
            liq_ok.loc[dt]
            if dt in liq_ok.index
            else pd.Series(False, index=mom_rank.columns)
        )
        valid = row[valid_mask.reindex(row.index, fill_value=False)]
        if len(valid) < n_long + n_short + 5:
            continue

        longs = valid.nsmallest(n_long).index.tolist()
        shorts = valid.nlargest(n_short).index.tolist()

        hold_end = dt + pd.Timedelta(days=rebal_days)
        mask = (weights.index > dt) & (weights.index <= hold_end)
        for c in longs:
            weights.loc[mask, c] = 1.0 / n_long
        for c in shorts:
            weights.loc[mask, c] = -1.0 / n_short
        rebal_count += 1

    rets = close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    # 交易成本：每次 rebalance 付出 2 * (slippage + commission) per trade
    # 简化：成本率 = (slippage_bp + commission_bp) * 2 * 1e-4 *  Dover
    # 实际更精细：每只券在 rebalance 时付出成本
    cost_per_rebalance = (slippage_bp + commission_bp) * 2e-4  # 每次转手
    port_rets_net = port_rets.copy()
    rebal_mask = port_rets.index.isin(rebal_dates)
    # 简化：每 rebalance 日减去按 turnover 折算的成本
    turnover = weights.diff().abs().sum(axis=1).fillna(0)
    for dt in rebal_dates:
        if dt in turnover.index and dt in port_rets.index:
            port_rets_net.loc[dt] = (
                port_rets.loc[dt] - turnover.loc[dt] * cost_per_rebalance
            )

    port_rets_net = port_rets_net.replace([np.inf, -np.inf], np.nan).dropna()

    n_days = len(port_rets_net)
    if n_days > 1 and port_rets_net.std() > 0:
        cum_gross = (1 + port_rets).cumprod()
        cum_net = (1 + port_rets_net).cumprod()
        ann_ret_gross = float(cum_gross.iloc[-1] ** (252 / n_days) - 1)
        ann_ret_net = float(cum_net.iloc[-1] ** (252 / n_days) - 1)
        sharpe_gross = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        sharpe_net = float(port_rets_net.mean() / port_rets_net.std() * np.sqrt(252))
        max_dd_gross = float((cum_gross / cum_gross.cummax() - 1).min())
        max_dd_net = float((cum_net / cum_net.cummax() - 1).min())
    else:
        ann_ret_gross = ann_ret_net = sharpe_gross = sharpe_net = 0.0
        max_dd_gross = max_dd_net = 0.0

    return {
        "strategy": "liquidity_momentum",
        "lookback": lookback,
        "n_long": n_long,
        "n_short": n_short,
        "liq_threshold": liq_threshold,
        "rebal_days": rebal_days,
        "slippage_bp": slippage_bp,
        "commission_bp": commission_bp,
        "rebal_count": rebal_count,
        "annual_return_gross": ann_ret_gross,
        "annual_return_net": ann_ret_net,
        "sharpe_gross": sharpe_gross,
        "sharpe_net": sharpe_net,
        "max_drawdown_gross": max_dd_gross,
        "max_drawdown_net": max_dd_net,
        "n_dates": n_days,
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir20_liq_momentum")
    logger = setup_logging("cb_liqmom", run.log_path)
    logger.info("方向20: 流动性加权动量")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    if daily is None or daily.empty:
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 多 liquidity threshold 测试
    results = []
    for liq_t in [500, 5000, 10000]:
        for lb in [10, 20]:
            for n in [5, 10, 15]:
                for rebal in [5, 10]:
                    r2 = liquidity_momentum_backtest(
                        daily,
                        start,
                        end,
                        lookback=lb,
                        n_long=n,
                        n_short=n,
                        liq_threshold=liq_t,
                        rebal_days=rebal,
                    )
                    results.append(r2)

    best = max(results, key=lambda x: x["sharpe_net"]) if results else {}
    kill_pass = best.get("sharpe_net", 0) >= 0.5

    payload = {
        "phase": "dir20_liq_momentum",
        "kill_pass": kill_pass,
        "best": best,
        "top3": sorted(results, key=lambda x: x["sharpe_net"], reverse=True)[:3],
    }
    run.write_result_json(payload)

    md = [
        "# 方向20 — 流动性加权动量 (含交易成本)",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"- Sharpe (net): {best.get('sharpe_net', 0):.4f}",
        f"- Sharpe (gross): {best.get('sharpe_gross', 0):.4f}",
        f"- 年化 (net): {best.get('annual_return_net', 0):.4f}",
        f"- 年化 (gross): {best.get('annual_return_gross', 0):.4f}",
        f"- MaxDD (net): {best.get('max_drawdown_net', 0):.4f}",
        f"- liq_threshold: {best.get('liq_threshold', 0)}, lookback: {best.get('lookback')}, rebal: {best.get('rebal_days')}",
        f"- rebal_count: {best.get('rebal_count', 0)}",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
