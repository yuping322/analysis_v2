"""方向8 — 券内正股隔夜动量（内生替代）。

缺乏正股日度价格 → 用 cb_daily 内 high/low/close 关系推断：
- 日内振幅 (high-low)/close 大 → 资金活跃 → 次日动量延续
- close vs pre_close 偏差 → 隔夜动量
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


def overnight_momentum_backtest(
    daily: pd.DataFrame,
    start: str,
    end: str,
    n_top: int = 15,
    rebal_days: int = 5,
    hold_days: int = 5,
) -> dict:
    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close = close.loc[start:end].copy()

    # 隔夜动量：昨日收盘 → 今日收盘的涨幅（shift(1)，非 shift(-1)）
    # shift(1): 在 t 时刻信号 = 昨日(t-1→t)的收益，这是已知信息，可用来选今日持仓
    overnight_ret = close.pct_change(fill_method=None).shift(1).iloc[1:]
    overnight_rank = overnight_ret.rank(axis=1, ascending=False, method="first")

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(
        start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D"
    )

    for dt in rebal_dates:
        if dt not in overnight_rank.index:
            continue
        row = overnight_rank.loc[dt].dropna()
        valid = row[row <= n_top].index.tolist()
        if len(valid) < 5:
            continue
        w = 1.0 / len(valid)
        hold_end = dt + pd.Timedelta(days=hold_days)
        mask = (weights.index > dt) & (weights.index <= hold_end)
        weights.loc[mask, valid] = w

    rets = close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    n_days = len(port_rets)
    if n_days > 1 and port_rets.std() > 0:
        cum = (1 + port_rets).cumprod()
        ann_ret = float(cum.iloc[-1] ** (252 / n_days) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
    else:
        ann_ret = sharpe = max_dd = 0.0

    return {
        "strategy": "overnight_momentum",
        "n_top": n_top,
        "rebal_days": rebal_days,
        "hold_days": hold_days,
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": n_days,
    }


def amplitude_backtest(
    daily: pd.DataFrame,
    start: str,
    end: str,
    n_top: int = 15,
    rebal_days: int = 5,
    hold_days: int = 5,
) -> dict:
    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    high = daily.pivot_table(
        index="trade_date", columns="ts_code", values="high", aggfunc="first"
    )
    low = daily.pivot_table(
        index="trade_date", columns="ts_code", values="low", aggfunc="first"
    )
    close = close.loc[start:end].copy()
    high = high.loc[start:end].copy()
    low = low.loc[start:end].copy()

    # 日内振幅 (high-low)/close
    amplitude = (high - low) / close.clip(lower=1)
    prev_amp = amplitude.shift(1).fillna(0)
    # 前一日振幅大 → 资金活跃 → 选 top-N
    amp_rank = prev_amp.rank(axis=1, ascending=False, method="first")

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(
        start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D"
    )

    for dt in rebal_dates:
        if dt not in amp_rank.index:
            continue
        row = amp_rank.loc[dt].dropna()
        valid = row[row <= n_top].index.tolist()
        if len(valid) < 5:
            continue
        w = 1.0 / len(valid)
        hold_end = dt + pd.Timedelta(days=hold_days)
        mask = (weights.index > dt) & (weights.index <= hold_end)
        weights.loc[mask, valid] = w

    rets = close.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    n_days = len(port_rets)
    if n_days > 1 and port_rets.std() > 0:
        cum = (1 + port_rets).cumprod()
        ann_ret = float(cum.iloc[-1] ** (252 / n_days) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
    else:
        ann_ret = sharpe = max_dd = 0.0

    return {
        "strategy": "amplitude_liquidity",
        "n_top": n_top,
        "rebal_days": rebal_days,
        "hold_days": hold_days,
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": n_days,
    }


def main() -> int:
    run = RunContext.create("research", "cb_overnight_amp")
    logger = setup_logging("cb_overnight", run.log_path)
    logger.info("方向8: 隔夜动量+日内振幅")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    if daily is None or daily.empty:
        logger.error("no data")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    on_results = []
    for n in [10, 15, 20]:
        for rebal in [5, 10]:
            for hold in [5, 10]:
                r = overnight_momentum_backtest(
                    daily, start, end, n_top=n, rebal_days=rebal, hold_days=hold
                )
                on_results.append(r)

    amp_results = []
    for n in [10, 15, 20]:
        for rebal in [5, 10]:
            for hold in [5, 10]:
                r = amplitude_backtest(
                    daily, start, end, n_top=n, rebal_days=rebal, hold_days=hold
                )
                amp_results.append(r)

    best_on = max(on_results, key=lambda x: x["sharpe_gross"]) if on_results else {}
    best_amp = max(amp_results, key=lambda x: x["sharpe_gross"]) if amp_results else {}
    kill_pass = (
        max(best_on.get("sharpe_gross", 0), best_amp.get("sharpe_gross", 0)) >= 0.5
    )

    payload = {
        "phase": "dir8_overnight",
        "kill_pass": kill_pass,
        "overnight_best": best_on,
        "amplitude_best": best_amp,
        "overnight_results": on_results,
        "amplitude_results": amp_results,
    }
    run.write_result_json(payload)

    md = [
        "# 方向8 — 隔夜动量 + 日内振幅",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"### 隔夜动量：Sharpe={best_on.get('sharpe_gross', 0):.4f} AnnRet={best_on.get('annual_return', 0):.4f}",
        f"### 日内振幅：Sharpe={best_amp.get('sharpe_gross', 0):.4f} AnnRet={best_amp.get('annual_return', 0):.4f}",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
