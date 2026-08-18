"""方向 A — 纯动量策略（Alternative to 双低 baseline）。

中国 CB 市场强赎驱动 → 动量效应强于均值回归。
策略：近N日涨幅排名 Top-K，等权持仓 hold_days 天后调仓。

同时对比方向 B：纯溢价率（低溢价 = 接近转股价值 = 安全边际）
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


def momentum_backtest(
    daily: pd.DataFrame,
    start: str,
    end: str,
    lookback: int = 20,
    n_top: int = 15,
    hold_days: int = 5,
    rebal_days: int = 5,
) -> dict:
    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close = close.loc[start:end].copy()
    amount = daily.pivot_table(
        index="trade_date", columns="ts_code", values="amount", aggfunc="first"
    )
    amount = amount.loc[start:end].copy()

    # 流动性过滤：20日均额 > 5000（千元）
    liq = (
        amount.rolling(20, min_periods=5).mean().iloc[-1]
        if len(amount) >= 5
        else pd.Series(dtype=float)
    )
    liq_ok = liq.dropna() > 5_000 if not liq.empty else pd.Series(dtype=bool)

    # 动量因子：近lookback日涨幅排名
    mom = close.pct_change(lookback).shift(1).iloc[1:]
    mom_rank = mom.rank(axis=1, ascending=False, method="first")

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    rebal_dates = pd.date_range(start=start_dt, end=end_dt, freq=f"{rebal_days}D")

    for dt in rebal_dates:
        if dt not in mom_rank.index:
            continue
        row = mom_rank.loc[dt].dropna()
        # 只选有流动性的券
        valid = [
            c
            for c in row.index
            if c in liq_ok.index and liq_ok.get(c, False) and row[c] <= n_top
        ]
        if len(valid) < 5:
            continue
        w = 1.0 / len(valid)
        hold_end = dt + pd.Timedelta(days=hold_days)
        mask = (weights.index >= dt) & (weights.index <= hold_end)
        weights.loc[mask, valid] = w

    rets = close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    if not port_rets.empty and len(port_rets) > 1:
        cum = (1 + port_rets).cumprod()
        ann_ret = float(cum.iloc[-1] ** (252 / max(1, len(port_rets))) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
    else:
        ann_ret = 0.0
        sharpe = 0.0
        max_dd = 0.0

    return {
        "strategy": "momentum",
        "lookback": lookback,
        "n_top": n_top,
        "hold_days": hold_days,
        "rebal_days": rebal_days,
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": len(port_rets),
        "n_tradable": int(liq_ok.sum()),
    }


def premium_backtest(
    daily: pd.DataFrame,
    share: pd.DataFrame | None,
    start: str,
    end: str,
    n_top: int = 15,
    hold_days: int = 5,
    rebal_days: int = 5,
) -> dict:
    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close = close.loc[start:end].copy()

    # 用最新 conv_price 计算溢价率
    prem = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    if share is not None and "convert_price" in share.columns:
        latest_conv = share.groupby("ts_code")["convert_price"].last()
        for col in close.columns:
            if col in latest_conv.index:
                cp = latest_conv[col]
                if pd.notna(cp) and cp > 0:
                    prem[col] = (close[col] / cp - 1.0) * 100.0

    prem_rank = prem.rank(axis=1, ascending=True, method="first")  # 低溢价 = 排名靠前

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(
        start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D"
    )

    for dt in rebal_dates:
        if dt not in prem_rank.index:
            continue
        row = prem_rank.loc[dt].dropna()
        valid = row[row <= n_top].index.tolist()
        if len(valid) < 5:
            continue
        w = 1.0 / len(valid)
        hold_end = dt + pd.Timedelta(days=hold_days)
        mask = (weights.index >= dt) & (weights.index <= hold_end)
        weights.loc[mask, valid] = w

    rets = close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    if not port_rets.empty and len(port_rets) > 1:
        cum = (1 + port_rets).cumprod()
        ann_ret = float(cum.iloc[-1] ** (252 / max(1, len(port_rets))) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
    else:
        ann_ret = 0.0
        sharpe = 0.0
        max_dd = 0.0

    return {
        "strategy": "premium_rate",
        "n_top": n_top,
        "hold_days": hold_days,
        "rebal_days": rebal_days,
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": len(port_rets),
    }


def main() -> int:
    run = RunContext.create("research", "cb_alt_momentum")
    logger = setup_logging("cb_alt", run.log_path)

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    share = _load_cached("convert_bond_share")

    if daily is None or daily.empty:
        logger.error("no cb_daily data")
        run.write_result_json({"phase": "alt", "error": "no data"})
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 方向 A: 纯动量（多组参数）
    mom_results = []
    for lb in [5, 10, 20]:
        for n in [10, 15, 20]:
            for h in [5, 10]:
                for r in [5, 10]:
                    r2 = momentum_backtest(
                        daily,
                        start,
                        end,
                        lookback=lb,
                        n_top=n,
                        hold_days=h,
                        rebal_days=r,
                    )
                    mom_results.append(r2)

    # 方向 B: 纯溢价率
    prem_results = []
    for n in [10, 15, 20]:
        for h in [5, 10]:
            for r in [5, 10]:
                r2 = premium_backtest(
                    daily, share, start, end, n_top=n, hold_days=h, rebal_days=r
                )
                prem_results.append(r2)

    best_mom = max(mom_results, key=lambda x: x["sharpe_gross"]) if mom_results else {}
    best_prem = (
        max(prem_results, key=lambda x: x["sharpe_gross"]) if prem_results else {}
    )

    payload = {
        "phase": "alt",
        "direction_a_momentum": {
            "best_sharpe": best_mom.get("sharpe_gross", 0),
            "best_params": {
                k: best_mom.get(k)
                for k in ["lookback", "n_top", "hold_days", "rebal_days"]
            },
            "all_results": mom_results[:5],
            "total_combinations": len(mom_results),
        },
        "direction_b_premium": {
            "best_sharpe": best_prem.get("sharpe_gross", 0),
            "best_params": {
                k: best_prem.get(k) for k in ["n_top", "hold_days", "rebal_days"]
            },
            "all_results": prem_results[:5],
            "total_combinations": len(prem_results),
        },
        "conclusion": "",
        "start": start,
        "end": end,
    }

    # 判定
    if (
        best_mom.get("sharpe_gross", 0) >= 0.5
        and best_mom.get("annual_return", 0) >= 0.08
    ):
        payload["conclusion"] = "方向A动量 PASS → 进入 Phase 2"
        kill_pass = True
    elif (
        best_prem.get("sharpe_gross", 0) >= 0.5
        and best_prem.get("annual_return", 0) >= 0.08
    ):
        payload["conclusion"] = "方向B溢价率 PASS → 进入 Phase 2"
        kill_pass = True
    else:
        payload["conclusion"] = "方向A/B 均 FAIL → 路线关闭"
        kill_pass = False

    run.write_result_json(payload)

    md = [
        "# 方向 A/B — 可转债动量 vs 溢价率替代研究",
        "",
        f"## 结论: **{'PASS' if kill_pass else 'FAIL'}**",
        "",
        "### 方向 A: 纯动量",
        f"- 最佳 Sharpe: {best_mom.get('sharpe_gross', 0):.4f}",
        f"- 最佳年化: {best_mom.get('annual_return', 0):.4f}",
        f"- 最佳参数: lookback={best_mom.get('lookback')}, N={best_mom.get('n_top')}, hold={best_mom.get('hold_days')}, rebal={best_mom.get('rebal_days')}",
        f"- 可交易券数: {best_mom.get('n_tradable', 0)}",
        "",
        "### 方向 B: 纯溢价率",
        f"- 最佳 Sharpe: {best_prem.get('sharpe_gross', 0):.4f}",
        f"- 最佳年化: {best_prem.get('annual_return', 0):.4f}",
        f"- 最佳参数: N={best_prem.get('n_top')}, hold={best_prem.get('hold_days')}, rebal={best_prem.get('rebal_days')}",
        "",
        f"**最终判定**: {payload['conclusion']}",
    ]
    run.write_report_md("\n".join(md))
    run.write_manifest(notes=f"Alt={'PASS' if kill_pass else 'FAIL'}")
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
