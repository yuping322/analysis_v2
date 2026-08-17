"""方向9 — 转股进度趋势（acc_convert_ratio）+ 信用评级分层。

acc_convert_ratio 是累计转股比例：
- 高 acc_ratio → 已大量转股 → 临近强赎 → 套利空间小
- 低 acc_ratio → 几乎未转股 → 还有博弈价值

策略：acc_convert_ratio 增速 → 转股动能 → 价格动量。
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


def conversion_ratio_velocity_backtest(
    daily: pd.DataFrame,
    share: pd.DataFrame,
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

    # 按 ts_code 计算 acc_convert_ratio 增量速度
    share = share.copy()
    share["publish_date"] = pd.to_datetime(share.get("publish_date"), errors="coerce")
    share["acc_convert_ratio"] = pd.to_numeric(
        share["acc_convert_ratio"], errors="coerce"
    )
    share = share.sort_values(["ts_code", "publish_date"])

    # 最近 30 日转股比例增量（按 ts_code 截面 → 时序展开）
    velocity = {}
    for ts_code, grp in share.groupby("ts_code"):
        if grp["acc_convert_ratio"].notna().sum() < 2:
            continue
        ratio_series = grp.set_index("publish_date")["acc_convert_ratio"]
        ratio_diff = ratio_series.diff()
        recent_velocity = ratio_diff.tail(10).sum()
        velocity[ts_code] = recent_velocity if pd.notna(recent_velocity) else 0

    velocity_series = pd.Series(velocity).sort_values(ascending=False)

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    start_dt = pd.Timestamp(start)
    rebal_dates = pd.date_range(
        start=start_dt, end=pd.Timestamp(end), freq=f"{rebal_days}D"
    )

    # 固定 top-N (基于历史 velocity 排序)
    top_codes = velocity_series.head(n_top).index.tolist()
    if not top_codes:
        return {"error": "no conversion velocity data"}

    valid_codes = [c for c in top_codes if c in close.columns]
    if len(valid_codes) < 5:
        return {"error": "not enough overlap with close data"}

    w = 1.0 / len(valid_codes)
    for dt in rebal_dates:
        if dt not in close.index:
            continue
        hold_end = dt + pd.Timedelta(days=hold_days)
        mask = (weights.index > dt) & (weights.index <= hold_end)
        weights.loc[mask, valid_codes] = w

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
        "strategy": "conversion_ratio_velocity",
        "n_top": n_top,
        "n_valid": len(valid_codes),
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": n_days,
        "top_codes": valid_codes[:10],
    }


def main() -> int:
    run = RunContext.create("research", "cb_conv_velocity")
    logger = setup_logging("cb_convvel", run.log_path)
    logger.info("方向9: 转股进度趋势")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    share = _load_cached("convert_bond_share")

    if daily is None or share is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    results = []
    for n in [5, 10, 15]:
        for rebal in [5, 10, 20]:
            for hold in [5, 10]:
                r = conversion_ratio_velocity_backtest(
                    daily,
                    share,
                    start,
                    end,
                    n_top=n,
                    rebal_days=rebal,
                    hold_days=hold,
                )
                if "error" not in r:
                    results.append(r)

    best = max(results, key=lambda x: x["sharpe_gross"]) if results else {}
    kill_pass = best.get("sharpe_gross", 0) >= 0.5

    payload = {
        "phase": "dir9_conv_velocity",
        "kill_pass": kill_pass,
        "best": best,
        "all_results": results[:10],
        "total_combinations": len(results),
    }
    run.write_result_json(payload)

    md = [
        "# 方向9 — 转股进度趋势",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"- 最佳 Sharpe: {best.get('sharpe_gross', 0):.4f}",
        f"- 最佳年化: {best.get('annual_return', 0):.4f}",
        f"- 最佳参数: N={best.get('n_top')}, rebal={best.get('rebal_days' if 'rebal_days' in best else 'rebal')}, hold={best.get('hold_days' if 'hold_days' in best else 'hold')}",
        f"- 涉及券数: {best.get('n_valid', 0)}",
        f"- Top 10: {best.get('top_codes', [])}",
        "",
        f"### 组合数: {len(results)}",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
