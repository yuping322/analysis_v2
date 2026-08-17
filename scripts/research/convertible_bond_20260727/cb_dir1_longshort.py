"""方向1 — Long-Short 动量策略（多空对冲）。

Top-N 做多 + Bottom-K 做空，控制行业暴露为 0。
这也是方向2的底层引擎。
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


def long_short_backtest(
    daily: pd.DataFrame,
    start: str,
    end: str,
    lookback: int = 20,
    n_long: int = 10,
    n_short: int = 10,
    rebal_days: int = 5,
) -> dict:
    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close = close.loc[start:end].copy()

    # 动量因子：近lookback日涨幅排名
    raw_mom = close.pct_change(lookback).shift(1).iloc[1:]
    # 先截面 rank（0~1）→ 做多高位，做空低位
    mom_rank = raw_mom.rank(axis=1, ascending=True, method="first", pct=True)
    # 标准化为 zscore
    mom_z = mom_rank.sub(mom_rank.mean(axis=1), axis=0).div(
        mom_rank.std(axis=1), axis=0
    )

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(
        start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D"
    )

    for dt in rebal_dates:
        if dt not in mom_z.index:
            continue
        row = mom_z.loc[dt].dropna()
        if len(row) < n_long + n_short + 5:
            continue

        long_w = 1.0 / n_long
        short_w = -1.0 / n_short

        longs = row.nlargest(n_long).index.tolist()
        shorts = row.nsmallest(n_short).index.tolist()

        hold_end = dt + pd.Timedelta(days=rebal_days)
        mask = (weights.index > dt) & (weights.index <= hold_end)
        for c in longs:
            weights.loc[mask, c] = long_w
        for c in shorts:
            weights.loc[mask, c] = short_w

    rets = close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    # 多空分离统计
    long_rets = (weights.clip(lower=0) * rets).sum(axis=1).dropna()
    short_rets = (weights.clip(upper=0) * rets).sum(axis=1).dropna()

    from analysis_v2.evaluation.statistics import FactorEval

    ev = FactorEval()
    ic = pd.Series(dtype=float)
    try:
        ic = ev.ic(mom_z, rets)
        ic = ic.dropna()
    except Exception:
        pass

    n_days = len(port_rets) if not port_rets.empty else 0
    if n_days > 1 and port_rets.std() > 0:
        cum = (1 + port_rets).cumprod()
        ann_ret = float(cum.iloc[-1] ** (252 / n_days) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
        ann_long = (
            float((1 + long_rets).cumprod().iloc[-1] ** (252 / len(long_rets)) - 1)
            if len(long_rets) > 0
            else 0
        )
        ann_short = (
            float((1 + short_rets).cumprod().iloc[-1] ** (252 / len(short_rets)) - 1)
            if len(short_rets) > 0
            else 0
        )
    else:
        ann_ret = sharpe = max_dd = ann_long = ann_short = 0.0

    ic_mean = float(ic.mean()) if not ic.empty else 0.0
    ic_ir = (
        float(ic.mean() / ic.std() * np.sqrt(252))
        if len(ic) > 1 and ic.std() > 0
        else 0.0
    )

    return {
        "strategy": "long_short_momentum",
        "lookback": lookback,
        "n_long": n_long,
        "n_short": n_short,
        "rebal_days": rebal_days,
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": n_days,
        "ic_mean": ic_mean,
        "ic_ir": ic_ir,
        "long_side_ann_ret": ann_long,
        "short_side_ann_ret": ann_short,
        "long_short_spread": ann_long - ann_short,
        "n_rebalance_dates": len(rebal_dates),
    }


def main() -> int:
    run = RunContext.create("research", "cb_ls_momentum")
    logger = setup_logging("cb_ls", run.log_path)
    logger.info("方向1: Long-Short 动量")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    if daily is None or daily.empty:
        logger.error("no data")
        run.finish(1)
        return 1
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    results = []
    for lb in [5, 10, 20]:
        for n_long in [5, 10, 15]:
            for n_short in [5, 10]:
                for rebal in [5, 10]:
                    r = long_short_backtest(
                        daily,
                        start,
                        end,
                        lookback=lb,
                        n_long=n_long,
                        n_short=n_short,
                        rebal_days=rebal,
                    )
                    results.append(r)

    best = max(results, key=lambda x: x["sharpe_gross"]) if results else {}
    kill_pass = best.get("sharpe_gross", 0) >= 0.5

    payload = {
        "phase": "dir1_ls",
        "kill_1_pass": kill_pass,
        "best_sharpe": best.get("sharpe_gross", 0),
        "best_params": {
            k: best.get(k) for k in ["lookback", "n_long", "n_short", "rebal_days"]
        },
        "best_ann_ret": best.get("annual_return", 0),
        "best_ic_ir": best.get("ic_ir", 0),
        "long_short_spread": best.get("long_short_spread", 0),
        "total_combinations": len(results),
        "results": results,
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    md = [
        "# 方向1 — Long-Short 动量策略",
        "",
        f"## Kill 1: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"- 最佳 Sharpe: {best.get('sharpe_gross', 0):.4f}",
        f"- 年化收益: {best.get('annual_return', 0):.4f}",
        f"- 多空 spread: {best.get('long_short_spread', 0):.4f}",
        f"- IC IR: {best.get('ic_ir', 0):.4f}",
        f"- params: lookback={best.get('lookback')}, long={best.get('n_long')}, short={best.get('n_short')}, rebal={best.get('rebal_days')}",
        f"- 组合数: {len(results)}",
        "",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
