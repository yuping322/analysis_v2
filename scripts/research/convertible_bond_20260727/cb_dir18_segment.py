"""方向18 — 信用利差分层策略（合并 dir18 + dir19）。

按 coupon_rate × remaining_maturity 分层：
- YTM = (100/close - 1)/remaining_years + coupon_rate
- 做多高 YTM 层，做空低 YTM 层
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


def segment_backtest(
    daily: pd.DataFrame, universe: pd.DataFrame, start: str, end: str
) -> dict:
    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    universe = universe.copy()
    universe["maturity_date"] = pd.to_datetime(
        universe.get("maturity_date"), errors="coerce"
    )
    universe["coupon_rate"] = pd.to_numeric(
        universe.get("coupon_rate"), errors="coerce"
    )

    close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close = close.loc[start:end].copy()

    end_dt = pd.Timestamp(end)
    # 截面分层：用最后一天价格 + universe 属性
    snap = close.iloc[-1].dropna().to_frame("close_price")
    snap.index.name = "ts_code"
    snap = snap.reset_index()
    snap = snap.merge(
        universe[["ts_code", "coupon_rate", "maturity_date"]], on="ts_code", how="left"
    )
    snap = snap.dropna(subset=["coupon_rate", "maturity_date", "close_price"])
    snap["remaining_months"] = ((snap["maturity_date"] - end_dt).dt.days / 30).clip(
        lower=0.1
    )
    snap["remaining_years"] = snap["remaining_months"] / 12.0

    # YTM (approximate)
    snap["approx_ytm"] = np.where(
        snap["remaining_years"] > 0,
        (100.0 / snap["close_price"] - 1.0) / snap["remaining_years"]
        + snap["coupon_rate"] / 100.0,
        np.nan,
    )
    snap = snap.dropna(subset=["approx_ytm"])

    # 分层：coupon bucket × maturity bucket
    snap["coupon_bucket"] = pd.cut(
        snap["coupon_rate"],
        bins=[-1, 0.5, 1.0, 1.5, 2.0, 3.0, 99],
        labels=["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3+"],
    )
    snap["mat_bucket"] = pd.cut(
        snap["remaining_months"],
        bins=[-1, 6, 12, 24, 60, 999],
        labels=["<6m", "6-12m", "1-2y", "2-5y", "5y+"],
    )
    snap = snap.dropna(subset=["coupon_bucket", "mat_bucket"])

    seg = (
        snap.groupby(["coupon_bucket", "mat_bucket"], observed=True)
        .agg(n=("ts_code", "count"), avg_ytm=("approx_ytm", "mean"))
        .reset_index()
    )
    seg = seg[seg["n"] >= 3]

    if len(seg) < 4:
        return {
            "error": f"not enough segments: {len(seg)}",
            "segments": seg.to_dict("records"),
        }

    # 做多 top-3 YTM, 做空 bottom-3
    top3 = seg.nlargest(3, "avg_ytm")
    bot3 = seg.nsmallest(3, "avg_ytm")

    long_mask = snap.apply(
        lambda r: (
            (r["coupon_bucket"], r["mat_bucket"])
            in set(
                top3[["coupon_bucket", "mat_bucket"]].itertuples(index=False, name=None)
            )
        ),
        axis=1,
    )
    short_mask = snap.apply(
        lambda r: (
            (r["coupon_bucket"], r["mat_bucket"])
            in set(
                bot3[["coupon_bucket", "mat_bucket"]].itertuples(index=False, name=None)
            )
        ),
        axis=1,
    )

    long_codes = snap[long_mask]["ts_code"].tolist()
    short_codes = snap[short_mask]["ts_code"].tolist()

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
        ann = float(cum.iloc[-1] ** (252 / n_days) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        mdd = float((cum / cum.cummax() - 1).min())
    else:
        ann = sharpe = mdd = 0.0

    return {
        "n_segments": len(seg),
        "n_long": len(long_codes),
        "n_short": len(short_codes),
        "annual_return": ann,
        "sharpe_gross": sharpe,
        "max_drawdown": mdd,
        "n_dates": n_days,
        "long_segments": top3[["coupon_bucket", "mat_bucket", "avg_ytm"]].to_dict(
            "records"
        ),
        "short_segments": bot3[["coupon_bucket", "mat_bucket", "avg_ytm"]].to_dict(
            "records"
        ),
        "all_segments": seg.to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir18_segment")
    logger = setup_logging("cb_seg", run.log_path)
    logger.info("方向18: 信用利差分层")

    start, end = "2020-01-01", "2026-06-30"
    daily, universe = map(_load_cached, ["convert_bond_daily", "convert_bond_universe"])
    if daily is None or universe is None:
        run.finish(1)
        return 1

    stats = segment_backtest(daily, universe, start, end)
    kill_pass = stats.get("sharpe_gross", 0) >= 0.5

    payload = {"phase": "dir18_segment", "kill_pass": kill_pass, "stats": stats}
    run.write_result_json(payload)

    md = [
        "# 方向18 — 信用利差分层",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- 分层数: {stats['n_segments']}",
            f"- 长期多: {stats['n_long']} 券, 短期空: {stats['n_short']} 券",
            f"- Sharpe: {stats['sharpe_gross']:.4f}",
            f"- 年化: {stats['annual_return']:.4f}",
            f"- MaxDD: {stats['max_drawdown']:.4f}",
        ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
