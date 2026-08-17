#!/usr/bin/env python3
"""A3: #47562 Small-Cap + CalendarGate Validation.

Question: Does adding CalendarGate (1/4/7/10 month cash-out) to market_cap_inv
          improve Sharpe and reduce drawdown?

JQ #47562 reference: 89.35% ann / Sharpe 3.00 / DD -18.63% / 26/26 positive months

Strategy:
  - Factor: prod_market_cap_inv (rank(-1 * circulating_market_cap))
  - Pool: all-A (top 30 stocks) weekly rebalance
  - CalendarGate: cash out buffer_days before months 1/4/7/10, re-enter after
  - Cash proxy: risk-free rate (0.025 / 252 daily)
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

PERIODS = [
    ("oos1", "2021-01-01", "2023-12-31"),
    ("oos2", "2024-01-01", "2026-07-01"),
]

FACTOR = "prod_market_cap_inv"
TOP_K = 30
REBALANCE_DAYS = 5
EXIT_MONTHS = [1, 4, 7, 10]
BUFFER_DAYS = 5
CASH_DAILY_RATE = 0.025 / 252

# ── Calendar Gate Logic ──────────────────────────────────────────────────────


def calendar_gate_schedule(
    start: str,
    end: str,
    exit_months: list[int] | None = None,
    buffer_days: int = 5,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Generate (exit_date, entry_date) pairs for calendar gate.

    Each pair: exit (sell all) `buffer_days` before month-start, re-enter
    on first business day after month-end.
    """
    if exit_months is None:
        exit_months = EXIT_MONTHS
    dates = pd.bdate_range(start, end)
    pairs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    seen = set()
    for d in dates:
        if d.month not in exit_months:
            continue
        key = (d.year, d.month)
        if key in seen:
            continue
        seen.add(key)
        month_start = pd.Timestamp(year=d.year, month=d.month, day=1)
        exit_day = month_start - pd.offsets.BDay(buffer_days + 1)
        if exit_day < pd.Timestamp(start):
            continue
        month_end = month_start + pd.offsets.MonthEnd(0)
        entry_day = month_end + pd.offsets.BDay(1)
        pairs.append((exit_day, entry_day))
    return pairs


def is_in_cash_mode(
    dt: pd.Timestamp, schedule: list[tuple[pd.Timestamp, pd.Timestamp]]
) -> bool:
    """Check if a given date falls within any cash-out window."""
    for exit_day, entry_day in schedule:
        if exit_day <= dt < entry_day:
            return True
    return False


# ── Strategy Implementation ───────────────────────────────────────────────────


def top_k_strategy(
    factor_panel: pd.DataFrame,
    close: pd.DataFrame,
    top_k: int = 30,
    rebalance_days: int = 5,
    calendar_schedule: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
) -> pd.Series:
    """Top-K equal-weight strategy with optional calendar gate.

    Rebalances every `rebalance_days` trading days.
    When calendar_schedule is provided, positions are liquidated to cash
    during exit windows.
    """
    dates = factor_panel.index.sort_values()
    rebalance_dates = dates[::rebalance_days]
    daily_rets = close.pct_change()
    port_rets: list[float] = []
    port_dates: list[pd.Timestamp] = []

    for i, rb_date in enumerate(rebalance_dates):
        if rb_date not in factor_panel.index:
            continue

        scores = factor_panel.loc[rb_date].dropna()
        if len(scores) < top_k:
            selected = scores.index.tolist()
        else:
            selected = scores.nlargest(top_k).index.tolist()

        next_rb = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else dates[-1]
        period_dates = daily_rets.loc[rb_date:next_rb].index

        for j, dt in enumerate(period_dates):
            if j == 0 and dt == rb_date:
                continue
            if dt not in daily_rets.index:
                continue

            in_cash = calendar_schedule is not None and is_in_cash_mode(
                dt, calendar_schedule
            )

            if in_cash:
                port_rets.append(CASH_DAILY_RATE)
            else:
                r = daily_rets.loc[dt, daily_rets.columns.intersection(selected)]
                port_rets.append(r.mean() if len(r) > 0 else 0.0)
            port_dates.append(dt)

    return pd.Series(port_rets, index=pd.DatetimeIndex(port_dates), name="strategy_ret")


# ── Metrics ───────────────────────────────────────────────────────────────────


def strategy_metrics(returns: pd.Series) -> dict:
    if returns.empty or returns.isna().all():
        return {
            "ann_ret": None,
            "ann_vol": None,
            "sharpe": None,
            "max_dd": None,
            "calmar": None,
        }
    ret = returns.dropna()
    ann_factor = 252
    ann_ret = ret.mean() * ann_factor
    ann_vol = ret.std() * np.sqrt(ann_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-10 else 0.0
    cum = (1 + ret).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    monthly = ret.groupby(pd.Grouper(freq="ME")).apply(lambda x: (1 + x).prod() - 1)
    pos_month_pct = (monthly > 0).mean()
    total_ret = (1 + ret).prod() - 1
    years = len(ret) / ann_factor
    cagr = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0.0
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "pos_month_pct": pos_month_pct,
        "total_ret": total_ret,
    }


def print_table(rows: list[dict], keys: list[str] | None = None) -> None:
    if not rows:
        return
    if keys is None:
        keys = list(rows[0].keys())
    header = "  " + " | ".join(f"{k:>12s}" for k in keys)
    sep = "  " + "-" * len(header)
    print(header)
    print(sep)
    for row in rows:
        vals = []
        for k in keys:
            v = row.get(k, "")
            if isinstance(v, float):
                vals.append(f"{v:>12.4f}" if abs(v) < 1e6 else f"{v:>12.0f}")
            elif v is None:
                vals.append("        NA")
            else:
                vals.append(f"{v!s:>12s}")
        print("  " + " | ".join(vals))


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    cache = FactorCache()
    eval_obj = FactorEval()

    all_ic_results: list[dict] = []
    all_strat_results: list[dict] = []

    for label, start, end in PERIODS:
        print(f"\n{'=' * 64}")
        print(f"  PERIOD: {label}  ({start} ~ {end})")
        print(f"{'=' * 64}")

        # ── Load factor ──
        mc = cache.get(FACTOR, start, end)
        if mc is None or mc.empty:
            print(f"  [SKIP] {FACTOR} not available")
            continue

        # ── Load market data ──
        ohlcv = cache.load_market_panel(start, end)
        close = ohlcv.get("close")
        if close is None or close.empty:
            print("  [SKIP] no market data")
            continue
        returns_5d = close.pct_change(5).shift(-5)

        # ── 1. IC / IR independent test ──
        print("\n  --- IC / IR ---")
        ic_series = eval_obj.ic(mc, returns_5d)
        ic_summary = eval_obj.ic_summary(ic_series)
        print(
            f"  mean_IC={ic_summary['mean_ic']:.4f}  IR={ic_summary['ir']:.4f}  "
            f"pos_pct={ic_summary['pos_pct']:.2%}  n_days={ic_summary['n_days']}"
        )
        all_ic_results.append({"period": label, **ic_summary})

        # ── 2. Calendar schedule ──
        cal = calendar_gate_schedule(start, end, EXIT_MONTHS, BUFFER_DAYS)

        # ── 3. Strategy: without calendar gate ──
        print("\n  --- Strategy: market_cap_inv only (no gate) ---")
        rets_no_gate = top_k_strategy(
            mc,
            close,
            top_k=TOP_K,
            rebalance_days=REBALANCE_DAYS,
        )
        m_no = strategy_metrics(rets_no_gate)
        print(
            f"  CAGR={m_no['cagr']:>+8.4f}  Sharpe={m_no['sharpe']:>8.4f}  "
            f"MaxDD={m_no['max_dd']:>8.4f}  Calmar={m_no['calmar']:>8.4f}  "
            f"PosM={m_no['pos_month_pct']:>8.2%}"
        )
        all_strat_results.append(
            {
                "period": label,
                "variant": "no_gate",
                **m_no,
            }
        )

        # ── 4. Strategy: with calendar gate ──
        print("\n  --- Strategy: market_cap_inv + CalendarGate ---")
        rets_gate = top_k_strategy(
            mc,
            close,
            top_k=TOP_K,
            rebalance_days=REBALANCE_DAYS,
            calendar_schedule=cal,
        )
        m_gate = strategy_metrics(rets_gate)
        print(
            f"  CAGR={m_gate['cagr']:>+8.4f}  Sharpe={m_gate['sharpe']:>8.4f}  "
            f"MaxDD={m_gate['max_dd']:>8.4f}  Calmar={m_gate['calmar']:>8.4f}  "
            f"PosM={m_gate['pos_month_pct']:>8.2%}"
        )
        all_strat_results.append(
            {
                "period": label,
                "variant": "with_gate",
                **m_gate,
            }
        )

        # ── 5. Improvement ──
        sharp_diff = m_gate["sharpe"] - m_no["sharpe"] if m_no["sharpe"] else 0
        dd_diff = m_gate["max_dd"] - m_no["max_dd"] if m_no["max_dd"] else 0
        cagr_diff = m_gate["cagr"] - m_no["cagr"] if m_no["cagr"] else 0
        print("\n  --- Improvement ---")
        print(
            f"  Sharpe Δ={sharp_diff:>+8.4f}  MaxDD Δ={dd_diff:>+8.4f}  CAGR Δ={cagr_diff:>+8.4f}"
        )

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 64}")
    print("  SUMMARY: IC")
    print(f"{'=' * 64}")
    ic_keys = ["period", "mean_ic", "ir", "pos_pct", "n_days"]
    print_table(all_ic_results, ic_keys)

    print(f"\n{'=' * 64}")
    print("  SUMMARY: STRATEGY (no_gate vs with_gate)")
    print(f"{'=' * 64}")
    strat_keys = [
        "period",
        "variant",
        "cagr",
        "sharpe",
        "max_dd",
        "calmar",
        "pos_month_pct",
    ]
    print_table(all_strat_results, strat_keys)

    # ── Aggregated verdict ──
    print(f"\n{'=' * 64}")
    print("  VERDICT")
    print(f"{'=' * 64}")

    no_gates = [r for r in all_strat_results if r["variant"] == "no_gate"]
    with_gates = [r for r in all_strat_results if r["variant"] == "with_gate"]

    avg_sharpe_no = np.mean([r["sharpe"] for r in no_gates if r["sharpe"] is not None])
    avg_sharpe_gate = np.mean(
        [r["sharpe"] for r in with_gates if r["sharpe"] is not None]
    )
    avg_dd_no = np.mean([r["max_dd"] for r in no_gates if r["max_dd"] is not None])
    avg_dd_gate = np.mean([r["max_dd"] for r in with_gates if r["max_dd"] is not None])
    avg_cagr_no = np.mean([r["cagr"] for r in no_gates if r["cagr"] is not None])
    avg_cagr_gate = np.mean([r["cagr"] for r in with_gates if r["cagr"] is not None])

    sharp_up = avg_sharpe_gate > avg_sharpe_no
    dd_down = avg_dd_gate > avg_dd_no
    cagr_change = avg_cagr_gate - avg_cagr_no

    print("\n  Avg (all periods):")
    print(
        f"    No Gate:  Sharpe={avg_sharpe_no:.4f}  MaxDD={avg_dd_no:.4f}  CAGR={avg_cagr_no:.4f}"
    )
    print(
        f"    With Gate: Sharpe={avg_sharpe_gate:.4f}  MaxDD={avg_dd_gate:.4f}  CAGR={avg_cagr_gate:.4f}"
    )
    print(
        f"    Δ Sharpe={avg_sharpe_gate - avg_sharpe_no:+.4f}  Δ MaxDD={avg_dd_gate - avg_dd_no:+.4f}  Δ CAGR={cagr_change:+.4f}"
    )

    if sharp_up and dd_down:
        print("\n  ✅ CalendarGate improves Sharpe AND reduces drawdown")
    elif sharp_up:
        print("\n  ⚠️  CalendarGate improves Sharpe but does NOT reduce drawdown")
    elif dd_down:
        print("\n  ⚠️  CalendarGate reduces drawdown but does NOT improve Sharpe")
    else:
        print("\n  ❌ CalendarGate does NOT improve Sharpe NOR reduce drawdown")

    print("\n  Targets from JQ #47562: 89.35% ann / Sharpe 3.00 / DD -18.63%")
    best_gate = max(
        with_gates, key=lambda r: r["sharpe"] if r["sharpe"] is not None else -np.inf
    )
    print(
        f"  Best gate period: {best_gate['period']} — "
        f"CAGR={best_gate['cagr']:.2%} Sharpe={best_gate['sharpe']:.2f} MaxDD={best_gate['max_dd']:.2%}"
    )


if __name__ == "__main__":
    main()
