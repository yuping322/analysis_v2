"""方向 19 — 信用利差/评级分层策略。

按 cb_universe 的 rate_type + maturity 分层，
测试每个层内是否 alpha 显著。
做多高 YTM 层，做空低 YTM 层。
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


def segment_analysis(
    daily: pd.DataFrame,
    universe: pd.DataFrame,
    start: str,
    end: str,
) -> dict:
    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    universe = universe.copy()
    universe["maturity_date"] = pd.to_datetime(
        universe.get("maturity_date"), errors="coerce"
    )

    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close = close.loc[start:end].copy()
    latest_prices = close.iloc[-1].dropna()

    merged = pd.DataFrame({"close_price": latest_prices}).join(
        universe.set_index("ts_code")[["coupon_rate", "maturity_date"]]
    )
    merged = merged.dropna(subset=["coupon_rate", "maturity_date"])

    end_date = pd.Timestamp(end)
    merged["remaining_months"] = (
        (merged["maturity_date"] - end_date).dt.days / 30
    ).clip(lower=0)
    merged["remaining_years"] = merged["remaining_months"] / 12.0
    # 修复：cb_price 必须 > 0，避免除零
    merged["approx_ytm"] = np.where(
        (merged["remaining_years"] > 0) & (merged["close_price"] > 0),
        (100.0 / merged["close_price"] - 1.0) / merged["remaining_years"]
        + merged["coupon_rate"] / 100.0,
        0.0,
    )

    # 按 coupon rate 分层
    merged["coupon_bucket"] = pd.cut(
        merged["coupon_rate"],
        bins=[0, 0.5, 1.0, 1.5, 2.0, 3.0, 99],
        labels=["<0.5%", "0.5-1%", "1-1.5%", "1.5-2%", "2-3%", "3%+"],
    )
    # 按剩余期限分层
    merged["mat_bucket"] = pd.cut(
        merged["remaining_months"],
        bins=[0, 6, 12, 24, 60, 999],
        labels=["<6m", "6-12m", "1-2y", "2-5y", "5y+"],
    )

    results = {}
    for (cb, mb), grp in merged.groupby(["coupon_bucket", "mat_bucket"]):
        if len(grp) < 3:
            continue
        key = f"{cb}_{mb}"
        results[key] = {
            "n_bonds": len(grp),
            "avg_ytm": float(grp["approx_ytm"].mean()),
            "median_ytm": float(grp["approx_ytm"].median()),
        }

    sorted_segs = sorted(results.items(), key=lambda x: x[1].get("avg_ytm", 0))
    if len(sorted_segs) < 2:
        return {"error": "not enough segments", "segments": results}

    top3 = sorted_segs[-3:]
    bot3 = sorted_segs[:3]

    long_codes, short_codes = set(), set()
    for (cb, mb), _ in top3:
        long_codes.update(
            merged[
                (merged["coupon_bucket"] == cb) & (merged["mat_bucket"] == mb)
            ].index.tolist()
        )
    for (cb, mb), _ in bot3:
        short_codes.update(
            merged[
                (merged["coupon_bucket"] == cb) & (merged["mat_bucket"] == mb)
            ].index.tolist()
        )

    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for c in long_codes:
        if c in close.columns:
            weights[c] = 1.0 / max(len(long_codes), 1)
    for c in short_codes:
        if c in close.columns:
            weights[c] = -1.0 / max(len(short_codes), 1)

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
        "n_segments": len(results),
        "n_long": len(long_codes),
        "n_short": len(short_codes),
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": n_days,
        "long_segments": [f"{c}_{m}" for c, m, _, _ in top3],
        "short_segments": [f"{c}_{m}" for c, m, _, _ in bot3],
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir19_segment_coupon")
    logger = setup_logging("cb_seg", run.log_path)
    logger.info("方向19: 信用利差分层")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    universe = _load_cached("convert_bond_universe")
    if daily is None or universe is None:
        run.finish(1)
        return 1

    stats = segment_analysis(daily, universe, start, end)
    kill_pass = False
    if "sharpe_gross" in stats:
        kill_pass = stats["sharpe_gross"] >= 0.5

    payload = {"phase": "dir19_segment", "kill_pass": kill_pass, "stats": stats}
    run.write_result_json(payload)

    md = [
        "# 方向19 — 信用利差分层的策略",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- 分层数: {stats.get('n_segments', 0)}",
            f"- 长期多: {stats.get('n_long', 0)} 券",
            f"- 长期空: {stats.get('n_short', 0)} 券",
            f"- Sharpe: {stats.get('sharpe_gross', 0):.4f}",
            f"- 年化: {stats.get('annual_return', 0):.4f}",
            f"- 长期段: {stats.get('long_segments', [])}",
            f"- 短期段: {stats.get('short_segments', [])}",
        ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
