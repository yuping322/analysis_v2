#!/usr/bin/env python3
"""
Cover A: Premium Extreme Overlay Backtest

Tests whether premium extreme signals improve risk-adjusted returns.
Base: always invested in CSI 500 (buy and hold proxy).
Overlay: modulate position ±10-20% when premium hits extreme thresholds.

Key question: does premium extreme timing add value on top of a passive investment?
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("cover_a")

PROJ = Path(__file__).resolve().parent.parent
OUTPUT_BASE = PROJ / "data_cache" / "temp" / "research"
CACHE_PATH = (
    PROJ / "data_cache" / "market_data" / "daily" / "premium" / "premium_regime.parquet"
)


def run_id():
    return f"cover_a_premium_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"


def run_backtest(
    df: pd.DataFrame,
    label: str,
    overlay_threshold: float = 0.05,
    overlay_size: float = 0.10,
    base_position: float = 1.0,
) -> dict:
    """Run backtest with base position + premium extreme overlay."""
    b = df.copy()
    init = 1_000_000

    b["base_pos"] = base_position
    b["overlay"] = 0.0
    b.loc[df["premium"] > overlay_threshold, "overlay"] = -overlay_size
    b.loc[df["premium"] < -overlay_threshold, "overlay"] = overlay_size
    b["position"] = (b["base_pos"] + b["overlay"]).clip(0.0, 1.0)

    b["ret"] = b["market_ret"].fillna(0)
    b["net_ret"] = b["position"].shift(1).fillna(1.0) * b["ret"]

    # Transaction costs
    comm_bp, stamp_bp = 3, 10
    pos_chg = b["position"].diff().abs().fillna(0)
    sell_chg = b["position"].diff().clip(upper=0).abs().fillna(0)
    b["daily_cost"] = pos_chg * (comm_bp / 10000) + sell_chg * (stamp_bp / 10000)
    b["net_ret"] -= b["daily_cost"]

    b["equity"] = init * (1 + b["net_ret"]).cumprod()
    b["bh_equity"] = init * (1 + b["ret"]).cumprod()
    b["peak"] = b["equity"].cummax()
    b["dd"] = b["equity"] / b["peak"] - 1

    n = len(b)
    total_ret = b["equity"].iloc[-1] / init - 1
    bh_total = b["bh_equity"].iloc[-1] / init - 1
    years = max(n / 252, 1 / 252)
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if total_ret > -1 else -1
    vol = b["net_ret"].std() * np.sqrt(252) if b["net_ret"].std() > 0 else 0
    rf = 0.03 / 252
    sharpe = (
        (b["net_ret"].mean() / b["net_ret"].std() * np.sqrt(252))
        if b["net_ret"].std() > 0
        else 0
    )
    max_dd = b["dd"].min()
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 0 else 0
    win = (b["net_ret"] > 0).mean()
    cost = b["daily_cost"].sum() * 10000

    return {
        "label": label,
        "n": n,
        "total_return_pct": total_ret * 100,
        "ann_return_pct": ann_ret * 100,
        "vol_pct": vol * 100,
        "sharpe": sharpe,
        "max_dd_pct": max_dd * 100,
        "calmar": calmar,
        "win_rate_pct": win * 100,
        "total_cost_bps": cost,
        "overlay_trigger_up": int((b["overlay"] > 0).sum()),
        "overlay_trigger_down": int((b["overlay"] < 0).sum()),
    }


def run():
    rid = run_id()
    od = OUTPUT_BASE / rid
    od.mkdir(parents=True, exist_ok=True)
    results = {"run_id": rid, "timestamp": datetime.now().isoformat()}

    # Load
    df = pd.read_parquet(CACHE_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    logger.info(
        f"Data: {len(df)} days, {df['date'].min().date()} → {df['date'].max().date()}"
    )

    # Strategies to test
    tests = [
        ("Base: 100% CSI 500", 0.0, 0.0),
        ("Overlay ±10%, threshold ±5%", 0.05, 0.10),
        ("Overlay ±20%, threshold ±5%", 0.05, 0.20),
        ("Overlay ±10%, threshold ±10%", 0.10, 0.10),
        ("Overlay ±20%, threshold ±10%", 0.10, 0.20),
    ]

    bt = []
    for label, thresh, size in tests:
        r = run_backtest(df, label, thresh, size)
        bt.append(r)
        logger.info(
            f"  {label}: Sharpe={r['sharpe']:.2f}, Ret={r['total_return_pct']:.1f}%, "
            f"DD={r['max_dd_pct']:.1f}%, Triggers: ↑{r['overlay_trigger_up']} ↓{r['overlay_trigger_down']}"
        )

    # RSI-based premium test: only trigger when premium has been extreme for 3+ days
    df2 = df.copy()
    df2["prem_signal"] = 0
    df2.loc[df2["premium"] > 0.05, "prem_signal"] = -1  # sell
    df2.loc[df2["premium"] < -0.05, "prem_signal"] = 1  # buy
    df2["consensus_signal"] = df2["prem_signal"].rolling(3, min_periods=2).sum()
    # Only act when consensus is strong (|consensus| >= 2 meaning 2-3 of last 3 days agree)
    df2["overlay"] = 0.0
    df2.loc[df2["consensus_signal"] >= 2, "overlay"] = 0.10  # sustained buy
    df2.loc[df2["consensus_signal"] <= -2, "overlay"] = -0.15  # sustained sell (larger)
    df2["position"] = (1.0 + df2["overlay"]).clip(0.0, 1.0)
    init = 1_000_000
    df2["ret"] = df2["market_ret"].fillna(0)
    df2["net_ret"] = df2["position"].shift(1).fillna(1.0) * df2["ret"]
    comm_bp, stamp_bp = 3, 10
    pos_chg = df2["position"].diff().abs().fillna(0)
    sell_chg = df2["position"].diff().clip(upper=0).abs().fillna(0)
    df2["daily_cost"] = pos_chg * (comm_bp / 10000) + sell_chg * (stamp_bp / 10000)
    df2["net_ret"] -= df2["daily_cost"]
    df2["equity"] = init * (1 + df2["net_ret"]).cumprod()
    df2["bh_equity"] = init * (1 + df2["ret"]).cumprod()
    df2["peak"] = df2["equity"].cummax()
    df2["dd"] = df2["equity"] / df2["peak"] - 1
    n = len(df2)
    total_ret = df2["equity"].iloc[-1] / init - 1
    ann_ret = (1 + total_ret) ** (252 / n) - 1
    vol = df2["net_ret"].std() * np.sqrt(252)
    sharpe = (
        (df2["net_ret"].mean() / df2["net_ret"].std() * np.sqrt(252))
        if df2["net_ret"].std() > 0
        else 0
    )
    max_dd = df2["dd"].min()
    rsi_bt = {
        "label": "3-day sustained signal overlay",
        "n": n,
        "total_return_pct": total_ret * 100,
        "ann_return_pct": ann_ret * 100,
        "vol_pct": vol * 100,
        "sharpe": sharpe,
        "max_dd_pct": max_dd * 100,
        "calmar": ann_ret / abs(max_dd) if abs(max_dd) > 0 else 0,
        "win_rate_pct": (df2["net_ret"] > 0).mean() * 100,
        "total_cost_bps": df2["daily_cost"].sum() * 10000,
        "overlay_trigger_up": int((df2["overlay"] > 0).sum()),
        "overlay_trigger_down": int((df2["overlay"] < 0).sum()),
    }
    bt.append(rsi_bt)
    logger.info(
        f"  3-day sustained signal: Sharpe={rsi_bt['sharpe']:.2f}, "
        f"Ret={rsi_bt['total_return_pct']:.1f}%, DD={rsi_bt['max_dd_pct']:.1f}%"
    )

    results["strategies"] = bt

    # Regime analysis
    regime_analysis = {}
    for regime in ["high", "mid", "low"]:
        sub = df[df["regime"] == regime]
        if len(sub) < 3:
            continue
        total = (1 + sub["market_ret"]).prod() - 1
        regime_analysis[regime] = {
            "n": len(sub),
            "total_return_pct": total * 100,
            "ann_return_pct": ((1 + total) ** (252 / len(sub)) - 1) * 100,
            "sharpe": sub["market_ret"].mean() / sub["market_ret"].std() * np.sqrt(252),
            "mean_daily_bps": sub["market_ret"].mean() * 10000,
        }
    results["regime_analysis"] = regime_analysis

    # Premium percentile analysis
    pcts = {}
    for p in [5, 10, 25, 50, 75, 90, 95]:
        v = df["premium"].quantile(p / 100)
        sub = df[df["premium"] <= v] if p < 50 else df[df["premium"] >= v]
        if len(sub) < 3:
            sub = df[df["premium"].between(v - 0.01, v + 0.01)]
        mean_ret = sub["market_ret"].mean() * 10000 if len(sub) > 0 else 0
        pcts[f"P{p} ({v:+.2%})"] = {"n": len(sub), "mean_next_day_bps": mean_ret}
    results["premium_percentile_returns"] = pcts

    with open(od / "result.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    lines = [
        "# Cover A: Premium Extreme Overlay Backtest",
        f"> Run: {rid}",
        f"> Period: {df['date'].min().date()} → {df['date'].max().date()}",
        "> Base: 100% CSI 500 (0.000905.SH)",
        "",
        "## Strategy Comparison",
        "",
        "| Strategy | Total Ret | Ann Ret | Vol | Sharpe | Max DD | Calmar | Win Rate | Cost(bps) | ↑Triggers | ↓Triggers |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in bt:
        lines.append(
            f"| {r['label']} | {r['total_return_pct']:.1f}% | {r['ann_return_pct']:.1f}% | "
            f"{r['vol_pct']:.1f}% | {r['sharpe']:.2f} | {r['max_dd_pct']:.1f}% | "
            f"{r['calmar']:.2f} | {r['win_rate_pct']:.0f}% | {r['total_cost_bps']:.0f} | "
            f"{r['overlay_trigger_up']} | {r['overlay_trigger_down']} |"
        )
    lines.append("")

    lines.append("## Regime Performance (Market)", "")
    lines.append("| Regime | Days | Total Ret | Ann Ret | Sharpe | Mean Daily(bps) |")
    lines.append("|---|---|---|---|---|---|")
    for r in ["high", "mid", "low"]:
        if r in regime_analysis:
            ra = regime_analysis[r]
            lines.append(
                f"| {r} | {ra['n']} | {ra['total_return_pct']:.1f}% | "
                f"{ra['ann_return_pct']:.1f}% | {ra['sharpe']:.2f} | "
                f"{ra['mean_daily_bps']:.1f} |"
            )
    lines.append("")

    lines.append("## Premium Percentile vs Next-Day CSI 500 Return", "")
    lines.append("| Percentile (premium value) | Days | Mean Next-Day (bps) |")
    lines.append("|---|---|---|")
    for k, v in pcts.items():
        lines.append(f"| {k} | {v['n']} | {v['mean_next_day_bps']:.1f} |")
    lines.append("")

    with open(od / "report.md", "w") as f:
        f.write("\n".join(lines))
    with open(od / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": rid,
                "script": "cover_a",
                "timestamp": datetime.now().isoformat(),
                "exit_code": 0,
            },
            f,
            indent=2,
        )

    logger.info(f"Saved to {od}")
    print(
        json.dumps(
            {
                r["label"]: {
                    "sharpe": r["sharpe"],
                    "ret": r["total_return_pct"],
                    "dd": r["max_dd_pct"],
                }
                for r in bt
            },
            indent=2,
        )
    )
    return results


if __name__ == "__main__":
    run()
