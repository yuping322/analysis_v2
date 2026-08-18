#!/usr/bin/env python3
"""B0-3: Validate Trailing Stop impact on P6 max drawdown.

Answer: "Does adding trailing stop (3% activation / 2% distance) reduce P6's max
        drawdown from -38% to -20%?"

Method:
  1. Run P6 equal-weight top-30 backtest on CSI1000 (same as P6_SecondSalaryV1)
  2. Apply trailing stop overlay to the daily return series:
     - Activate when portfolio NAV peak > 3%
     - Once activated, stop out when NAV drops 2% from peak
     - Re-enter on next rebalance
     - Hard stop: -8% flat from entry
     - Profit target: 15% flat from entry
  3. Compare DD, Sharpe, win rate before/after

Usage:
  uv run python3 scripts/validate_b03_trailing_stop.py

Output:
  data_cache/temp/research/validate_b03_<timestamp>/
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
logger = logging.getLogger(__name__)

START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
HOLDING_DAYS = 20
COMMISSION = 0.0003

P6_FACTORS = [
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_low_turnover_20d",
    "prod_close_rank_std",
]
P6_WEIGHTS = [0.30, 0.25, 0.25, 0.20]

# JQ trailing stop params
TS_ACTIVATION = 0.03
TS_DISTANCE = 0.02
TS_PROFIT_TARGET = 0.15
TS_HARD_STOP = -0.08

T0 = time.time()


def log(msg: str) -> None:
    logger.info("[%.1fs] %s", time.time() - T0, msg)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True, method="min").fillna(0.5)


def compute_p6_composite(cache: FactorCache) -> pd.DataFrame:
    panels = []
    for name in P6_FACTORS:
        p = cache.get(name, START, END)
        if p is None or p.empty:
            log(f"  WARN: {name} not available, skipping")
            continue
        panels.append(rank_pct(p))
    if len(panels) < 4:
        raise RuntimeError(f"Only {len(panels)} of 4 P6 factors available")

    common_idx = panels[0].index
    common_cols = set(panels[0].columns)
    for p in panels[1:]:
        common_idx = common_idx.intersection(p.index)
        common_cols = common_cols.intersection(p.columns)
    common_cols = sorted(common_cols)

    log(f"P6 common: {len(common_idx)} dates x {len(common_cols)} symbols")
    composite = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for w, p in zip(P6_WEIGHTS, panels, strict=False):
        composite += w * p.reindex(index=common_idx, columns=common_cols).fillna(0.5)
    return composite


def compute_metrics(daily_ret: pd.Series) -> dict:
    nav = (1 + daily_ret).cumprod()
    total_ret = float(nav.iloc[-1] / nav.iloc[0] - 1) if len(nav) > 1 else 0.0
    n = len(daily_ret)
    ann_ret = (1 + total_ret) ** (252 / max(n, 1)) - 1
    ann_vol = float(daily_ret.std() * np.sqrt(252))
    sharpe = ann_ret / max(ann_vol, 1e-8)

    rolling_max = nav.expanding().max()
    dd = (nav - rolling_max) / rolling_max
    max_dd = float(dd.min())
    calmar = ann_ret / max(-max_dd, 1e-8)

    pos = daily_ret > 0
    neg = daily_ret < 0
    win_rate = float(pos.sum() / max(pos.sum() + neg.sum(), 1))

    return {
        "total_return": total_ret,
        "annualized_return": round(ann_ret, 4),
        "annualized_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "trading_days": n,
    }


# ---------------------------------------------------------------------------
# Core backtest
# ---------------------------------------------------------------------------


def backtest_p6(
    score: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = TOP_K,
    holding_days: int = HOLDING_DAYS,
) -> pd.Series:
    """Run P6 top-k equal-weight rolling backtest, return daily return series."""
    dates = sorted(score.index)
    n = len(dates)
    daily_ret = pd.Series(0.0, index=dates, dtype=float)

    for i in range(0, n, holding_days):
        entry_date = dates[i]
        exit_idx = min(i + holding_days, n)
        exit_date = dates[exit_idx - 1]

        if entry_date not in score.index:
            continue

        s = score.loc[entry_date].dropna()
        if len(s) < top_k:
            continue

        picks = s.nlargest(top_k).index
        hold_dates = score.index[i:exit_idx]
        for j in range(len(hold_dates) - 1):
            dt = hold_dates[j + 1]
            if dt not in returns.index:
                continue
            r = returns.loc[dt, picks].dropna()
            if len(r) > 0:
                daily_ret[dt] = r.mean() - COMMISSION
    return daily_ret


# ---------------------------------------------------------------------------
# Trailing stop simulation
# ---------------------------------------------------------------------------


@dataclass
class TrailingStopResult:
    nav: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)
    triggers: list[dict] = field(default_factory=list)
    stopped_days: int = 0


def apply_trailing_stop(
    raw_returns: pd.Series,
    activation: float = TS_ACTIVATION,
    distance: float = TS_DISTANCE,
    profit_target: float = TS_PROFIT_TARGET,
    hard_stop: float = TS_HARD_STOP,
    rebalance_days: int = HOLDING_DAYS,
) -> TrailingStopResult:
    """Apply trailing stop + profit target + hard stop to a daily return series.

    Simulates per-holding-period stop logic:
    - Entry at rebalance. Track entry NAV.
    - If NAV rises past (1+activation) from entry, trailing activates.
    - Once active, if NAV drops `distance` from peak (since activation),
      the position is stopped.
    - If NAV reaches (1+profit_target) from entry, take profit.
    - If NAV drops below (1+hard_stop) from entry, hard stop.
    - After a stop, stay in cash until next rebalance.
    """
    n = len(raw_returns)
    dates = raw_returns.index
    modified = raw_returns.copy()

    triggers = []
    stopped_days = 0

    for i in range(0, n, rebalance_days):
        entry_idx = i
        exit_idx = min(i + rebalance_days, n)

        entry_nav = 1.0
        peak_since_entry = 1.0
        trailing_active = False
        stop_triggered = False
        stop_idx = None

        cum_ret = 1.0
        for j in range(entry_idx, exit_idx):
            cum_ret *= 1 + raw_returns.iloc[j]

            # Check hard stop first
            if cum_ret < (1 + hard_stop):
                stop_triggered = True
                stop_idx = j
                triggers.append(
                    {
                        "entry_date": str(dates[entry_idx]),
                        "stop_date": str(dates[j]),
                        "type": "hard_stop",
                        "cum_return": float(cum_ret - 1),
                        "peak_from_entry": float(peak_since_entry - 1),
                    }
                )
                break

            # Check profit target
            if cum_ret >= (1 + profit_target):
                stop_triggered = True
                stop_idx = j
                triggers.append(
                    {
                        "entry_date": str(dates[entry_idx]),
                        "stop_date": str(dates[j]),
                        "type": "profit_target",
                        "cum_return": float(cum_ret - 1),
                        "peak_from_entry": float(peak_since_entry - 1),
                    }
                )
                break

            # Update trailing
            peak_since_entry = max(peak_since_entry, cum_ret)

            if cum_ret >= (1 + activation):
                trailing_active = True
                stop_level = peak_since_entry * (1 - distance)

            if trailing_active and cum_ret <= stop_level:
                stop_triggered = True
                stop_idx = j
                triggers.append(
                    {
                        "entry_date": str(dates[entry_idx]),
                        "stop_date": str(dates[j]),
                        "type": "trailing_stop",
                        "cum_return": float(cum_ret - 1),
                        "peak_from_entry": float(peak_since_entry - 1),
                    }
                )
                break

        # If stopped, zero out the rest of this holding period
        if stop_triggered:
            stopped_days += exit_idx - stop_idx - 1
            for j in range(stop_idx + 1, exit_idx):
                modified.iloc[j] = 0.0

    nav = (1 + modified).cumprod()
    return TrailingStopResult(
        nav=nav,
        daily_returns=modified,
        triggers=triggers,
        stopped_days=stopped_days,
    )


# ---------------------------------------------------------------------------
# Multi-period breakdown
# ---------------------------------------------------------------------------


def period_dd_breakdown(daily_ret: pd.Series) -> list[dict]:
    """Compute max drawdown per calendar year."""
    results = []
    dates = pd.Series(daily_ret.index)
    for yr in sorted(set(d.year for d in dates)):
        mask = dates.dt.year == yr
        sub = daily_ret[mask.values]
        if len(sub) < 10:
            continue
        nav = (1 + sub).cumprod()
        rm = nav.expanding().max()
        dd = ((nav - rm) / rm).min()
        ret = float(nav.iloc[-1] / nav.iloc[0] - 1)
        ann_ret = (1 + ret) ** (252 / max(len(sub), 1)) - 1
        vol = float(sub.std() * np.sqrt(252))
        sharpe = ann_ret / max(vol, 1e-8)
        results.append(
            {
                "year": yr,
                "return": round(ret, 4),
                "ann_return": round(ann_ret, 4),
                "sharpe": round(sharpe, 4),
                "max_dd": round(float(dd), 4),
                "n_days": len(sub),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    log("Loading market data & factors...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    returns = close.pct_change()
    log(f"Market panel: {close.shape}")

    log("Computing P6 composite...")
    p6_score = compute_p6_composite(cache)

    log("Running P6 baseline backtest (no stops)...")
    raw_ret = backtest_p6(p6_score, returns)
    base_m = compute_metrics(raw_ret)
    base_periods = period_dd_breakdown(raw_ret)
    base_dd = base_m["max_drawdown"]
    log(
        f"  Base: Sharpe={base_m['sharpe_ratio']:.3f}  "
        f"DD={base_m['max_drawdown']:.2%}  AnnRet={base_m['annualized_return']:.2%}"
    )

    log("Running P6 with trailing stop (3% activation / 2% distance)...")
    ts_result = apply_trailing_stop(
        raw_ret,
        activation=TS_ACTIVATION,
        distance=TS_DISTANCE,
        profit_target=TS_PROFIT_TARGET,
        hard_stop=TS_HARD_STOP,
        rebalance_days=HOLDING_DAYS,
    )
    ts_m = compute_metrics(ts_result.daily_returns)
    ts_periods = period_dd_breakdown(ts_result.daily_returns)
    ts_dd = ts_m["max_drawdown"]
    n_triggers = len(ts_result.triggers)
    log(
        f"  TS:    Sharpe={ts_m['sharpe_ratio']:.3f}  "
        f"DD={ts_m['max_drawdown']:.2%}  AnnRet={ts_m['annualized_return']:.2%}  "
        f"Triggers={n_triggers}"
    )

    # Trigger breakdown
    trigger_types = {}
    for t in ts_result.triggers:
        trigger_types.setdefault(t["type"], {"count": 0, "dates": [], "returns": []})
        trigger_types[t["type"]]["count"] += 1
        trigger_types[t["type"]]["dates"].append(t["stop_date"])
        trigger_types[t["type"]]["returns"].append(t["cum_return"])

    log("\n  Trigger breakdown:")
    for tt, info in sorted(trigger_types.items()):
        avg_ret = np.mean(info["returns"])
        log(f"    {tt}: {info['count']} times, avg exit return={avg_ret:.2%}")

    # Additional: 3 separate OOS periods
    log("\n=== OOS Period Analysis ===")
    oos_periods = [
        ("2018-01-01", "2020-12-31"),
        ("2021-01-01", "2023-12-31"),
        ("2024-01-01", "2025-12-31"),
    ]
    oos_results = []
    for oos_start, oos_end in oos_periods:
        mask = (raw_ret.index >= oos_start) & (raw_ret.index <= oos_end)
        sub_raw = raw_ret[mask]
        if len(sub_raw) < 20:
            continue
        sub_base_m = compute_metrics(sub_raw)
        sub_ts = apply_trailing_stop(
            sub_raw,
            activation=TS_ACTIVATION,
            distance=TS_DISTANCE,
            profit_target=TS_PROFIT_TARGET,
            hard_stop=TS_HARD_STOP,
            rebalance_days=HOLDING_DAYS,
        )
        sub_ts_m = compute_metrics(sub_ts.daily_returns)
        oos_results.append(
            {
                "period": f"{oos_start} ~ {oos_end}",
                "base_sharpe": sub_base_m["sharpe_ratio"],
                "base_dd": sub_base_m["max_drawdown"],
                "ts_sharpe": sub_ts_m["sharpe_ratio"],
                "ts_dd": sub_ts_m["max_drawdown"],
                "ts_triggers": len(sub_ts.triggers),
            }
        )
        log(
            f"  {oos_start} ~ {oos_end}: "
            f"Base DD={sub_base_m['max_drawdown']:.2%} → "
            f"TS DD={sub_ts_m['max_drawdown']:.2%}  "
            f"(triggers={len(sub_ts.triggers)})"
        )

    # ── VERDICT ──
    dd_improvement = base_dd - ts_dd
    dd_target = -0.20
    hit_target = ts_dd >= dd_target
    dd_reduction_pct = (ts_dd - base_dd) / abs(base_dd) if base_dd < 0 else 0

    log("\n" + "=" * 60)
    log("VERDICT: Trailing Stop (3% activation / 2% distance) on P6")
    log("=" * 60)
    log(f"  Current P6 max DD:        {base_dd:.2%}")
    log(f"  With trailing stop:       {ts_dd:.2%}")
    log(f"  Target DD:                {dd_target:.0%}")
    log(
        f"  DD change:                {dd_improvement:+.2%} ({dd_reduction_pct:.0%} reduction)"
    )
    log(f"  Target reached:           {'YES ✓' if hit_target else 'NO ✗'}")
    log(
        f"  Sharpe change:            {base_m['sharpe_ratio']:.3f} → {ts_m['sharpe_ratio']:.3f}"
    )
    log(
        f"  Ann Return change:        {base_m['annualized_return']:.2%} → {ts_m['annualized_return']:.2%}"
    )
    log(f"  Total trailing stop triggers: {n_triggers}")

    # Determine result
    if ts_dd >= -0.25:
        verdict = "PASS — drawdown meaningfully reduced"
    elif ts_dd >= -0.30:
        verdict = "PARTIAL — drawdown improved but below target"
    else:
        verdict = "FAIL — trailing stop insufficient"

    log(f"\n  Final verdict: {verdict}")

    # ── Save results ──
    out_dir = Path("data_cache/temp/research")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_dir = out_dir / f"validate_b03_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    ts_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "baseline": base_m,
        "trailing_stop": ts_m,
        "verdict": verdict,
        "dd_improvement": round(dd_improvement, 4),
        "dd_reduction_pct": round(dd_reduction_pct, 4),
        "hit_target": hit_target,
        "triggers_total": n_triggers,
        "triggers_by_type": {
            k: {
                "count": v["count"],
                "avg_exit_return": round(float(np.mean(v["returns"])), 4),
            }
            for k, v in trigger_types.items()
        },
        "oos_periods": oos_results,
        "period_breakdown_base": base_periods,
        "period_breakdown_ts": ts_periods,
    }
    (ts_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    log(f"\nReport saved to {ts_dir / 'report.json'}")


if __name__ == "__main__":
    main()
