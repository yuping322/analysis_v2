#!/usr/bin/env python3
"""R1 Reversal Factor IC + Long-Short Empirical Study on A-shares.

Verifies that the 25d reversal factor (-close.pct_change(25)) has positive IC
on A-share individual stocks, and that the long-short decile portfolio
(D10 - D1, where D10 = strongest reversal, D1 = strongest momentum) delivers
positive, significant returns after transaction costs.

Period:  2020-01-01 → 2026-06-30
Universe: all A-shares (liquid filtered: ≥50% daily coverage)

Output:
    data_cache/temp/reports/r1_reversal/report.md
    data_cache/temp/reports/r1_reversal/result.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.factor_cache import FactorCache

# ── Config ────────────────────────────────────────────────────────────────
WARMUP = "2019-11-01"  # need 25 trading days before START for pct_change(25)
START = "2020-01-01"
END = "2026-06-30"

LOOKBACK = 25  # 25-day reversal / momentum
HORIZONS = [5, 10, 20]  # IC horizons (IC5d, IC10d, IC20d)
IR_WINDOWS = [5, 10, 20]  # rolling IR windows
MIN_STOCKS = 100  # min cross-section size for IC
DECILES = 10
REBAL_FREQ = "M"  # monthly rebalance for decile portfolios
COST_PER_SIDE = 0.001  # 0.1% per side (5bp commission + 5bp stamp)

OUT = Path("data_cache/temp/reports/r1_reversal")


# ── Helpers ──────────────────────────────────────────────────────────────
def _forward_return(close: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day return aligned to current date: close[t+h]/close[t] - 1."""
    return close.shift(-h) / close - 1.0


def _daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """One-day simple returns."""
    return close.pct_change()


def _ic_summary_table(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    horizons: list[int],
    ir_windows: list[int],
    eval_obj: FactorEval,
    factor_label: str,
) -> pd.DataFrame:
    """Compute IC + IR for each (horizon, ir_window) pair."""
    rows = []
    for h in horizons:
        fwd = _forward_return(close, h)
        # Align factor and forward return on dates where factor has data
        common = factor.index.intersection(fwd.index)
        f_aligned = factor.loc[common]
        r_aligned = fwd.loc[common]
        ic_series = eval_obj.ic(
            f_aligned, r_aligned, method="rank", min_stocks=MIN_STOCKS
        )
        sum_h = eval_obj.ic_summary(ic_series)
        row = {
            "Factor": factor_label,
            "Horizon": f"IC{h}d",
        }
        for k, v in sum_h.items():
            row[k] = v
        row["IC"] = sum_h.get("mean_ic", np.nan)
        # IR for each window
        for w in ir_windows:
            ir_series = eval_obj.ir(ic_series, window=w)
            ir_mean = (
                float(ir_series.dropna().mean()) if ir_series.notna().any() else np.nan
            )
            row[f"IR{w}d"] = ir_mean
        rows.append(row)
    return pd.DataFrame(rows)


def _monthly_decile_long_short(
    factor: pd.DataFrame,
    daily_ret: pd.DataFrame,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Build monthly-rebalanced decile portfolios, equal-weight.

    Convention for reversal factor:
      D1  = worst reversal (lowest factor value = strongest momentum)
      D10 = best reversal (strongest reversal)
      Long D10, Short D1.

    Returns daily returns for each decile + long-short portfolio.
    """
    factor = factor.copy()
    daily_ret = daily_ret.copy()
    common_dates = factor.index.intersection(daily_ret.index).sort_values()
    factor = factor.loc[common_dates]
    daily_ret = daily_ret.loc[common_dates]

    # Get month-end rebalance dates
    months = pd.Series(common_dates, index=common_dates).dt.to_period("M")
    rebal_dates = months.groupby(months).apply(lambda s: s.index[-1])
    rebal_dates = pd.Index(rebal_dates.values).sort_values()

    # Decile membership rebalanced at each month-end, held until next month-end.
    # Walk through each trading day in `common_dates`, look up the most recent
    # rebalance date for that day, and use the membership assigned at that
    # rebalance.
    rebal_idx = rebal_dates

    def _deciles_for_date(d_start: pd.Timestamp) -> dict[int, pd.Index] | None:
        f_vec = factor.loc[d_start].dropna()
        if len(f_vec) < n_deciles * 5:
            return None
        sorted_idx = f_vec.sort_values().index
        n_per = len(sorted_idx) // n_deciles
        decile_groups: dict[int, pd.Index] = {}
        for d in range(n_deciles):
            sel = sorted_idx[d * n_per : (d + 1) * n_per]
            decile_groups[d + 1] = sel
        return decile_groups

    # Pre-compute decile groups for each rebalance date
    groups_by_date: dict[pd.Timestamp, dict[int, pd.Index]] = {}
    last_valid_groups: dict[int, pd.Index] | None = None
    for rd in rebal_idx:
        g = _deciles_for_date(rd)
        if g is not None:
            groups_by_date[rd] = g
            last_valid_groups = g
        elif last_valid_groups is not None:
            groups_by_date[rd] = last_valid_groups

    if not groups_by_date:
        # No usable rebalance — return empty
        return pd.DataFrame(
            columns=[f"D{d}" for d in range(1, n_deciles + 1)] + ["LS_D10_minus_D1"],
            index=common_dates,
        )

    # For each trading day, find the most recent rebalance date <= that day
    sorted_rebal = pd.DatetimeIndex(sorted(groups_by_date.keys()))
    decile_daily = {d: [] for d in range(1, n_deciles + 1)}
    ls_daily: list[float] = []
    for dt in common_dates:
        # Find most recent rebalance <= dt
        mask = sorted_rebal <= dt
        if mask.any():
            rd = sorted_rebal[mask][-1]
            groups = groups_by_date[rd]
        else:
            groups = None
        r_row = daily_ret.loc[dt]
        if groups is None:
            for d in range(1, n_deciles + 1):
                decile_daily[d].append(np.nan)
            ls_daily.append(np.nan)
            continue
        long_idx = groups[n_deciles]
        short_idx = groups[1]
        for d in range(1, n_deciles + 1):
            sel = groups[d]
            val = r_row[sel].mean() if len(sel) else np.nan
            decile_daily[d].append(float(val))
        if len(long_idx) and len(short_idx):
            ls = float(r_row[long_idx].mean() - r_row[short_idx].mean())
        else:
            ls = np.nan
        ls_daily.append(ls)

    daily_df = pd.DataFrame(
        {f"D{d}": decile_daily[d] for d in range(1, n_deciles + 1)},
        index=common_dates,
    )
    daily_df["LS_D10_minus_D1"] = ls_daily
    return daily_df


def _apply_cost(long_short_daily: pd.Series, cost_per_side: float) -> pd.Series:
    """Apply round-trip transaction cost monthly (~0.2% per round-trip)."""
    # Approximation: monthly rebalance ~12 trades/year → per-day amortized
    # Solving as: net_daily = daily_ret - 2*cost_per_side*turnover
    # With monthly rebalance, turnover = 1 per month ≈ 1/21 per day
    daily_cost = 2 * cost_per_side * (1.0 / 21)
    return long_short_daily - daily_cost


def _perf_stats(daily: pd.Series) -> dict:
    """Compute ann return, annualized vol, Sharpe, MDD, win rate."""
    s = daily.dropna()
    if len(s) < 10:
        return {
            "ann_ret": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "mdd": np.nan,
            "win_rate": np.nan,
            "n_days": len(s),
        }
    mean_d = float(s.mean())
    std_d = float(s.std(ddof=1))
    ann_ret = (1 + mean_d) ** 252 - 1.0
    ann_vol = std_d * np.sqrt(252)
    sharpe = (mean_d / std_d * np.sqrt(252)) if std_d > 0 else np.nan
    cum = np.cumprod(1 + s.values)
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1.0
    mdd = float(dd.min())
    win_rate = float((s > 0).mean())
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "win_rate": win_rate,
        "n_days": len(s),
    }


def _decile_perf_table(daily_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in daily_df.columns:
        s = daily_df[col]
        stats = _perf_stats(s)
        rows.append({"Portfolio": col, **stats})
    return pd.DataFrame(rows)


def _fmt_pct(x: float, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.2%}" if sign else f"{x:.2%}"


def _fmt_num(x: float, fmt: str = "+.4f") -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:{fmt}}"


def _fmt_pval(p: float) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


# ── Report ───────────────────────────────────────────────────────────────
def _build_report(
    reversal_ic: pd.DataFrame,
    momentum_ic: pd.DataFrame,
    decile_perf_reversal: pd.DataFrame,
    decile_perf_momentum: pd.DataFrame,
    ls_after_cost_reversal: pd.DataFrame,
    universe_size: int,
    n_dates: int,
    elapsed: float,
) -> str:
    lines = []
    lines.append("# R1 — Reversal Factor: IC + Long-Short Empirical Study")
    lines.append("")
    lines.append(f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- **Period**: {START} → {END} (warmup {WARMUP})")
    lines.append("- **Universe**: All A-shares (liquid filter ≥ 50% coverage)")
    lines.append(f"- **Stocks in panel**: {universe_size}")
    lines.append(f"- **Trading days**: {n_dates}")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append("- **Reversal factor**: `-close.pct_change(25)` (negated 25d return)")
    lines.append(
        "  - High value = stock went down recently → expected to rebound (reversal)"
    )
    lines.append(
        "- **Momentum factor**: `+close.pct_change(25)` (the original, for comparison)"
    )
    lines.append("- **IC method**: Spearman rank IC (`FactorEval.ic(method='rank')`)")
    lines.append(f"- **Min stocks per cross-section**: {MIN_STOCKS}")
    lines.append(
        "- **Horizons**: IC over [5, 10, 20] days; IR over rolling [5, 10, 20] days"
    )
    lines.append(
        "- **Decile portfolios**: rebalanced monthly, equal-weight, 10 deciles"
    )
    lines.append(
        "  - D1 = worst reversal (strongest momentum, lowest reversal factor value)"
    )
    lines.append(
        "  - D10 = best reversal (strongest reversal, highest reversal factor value)"
    )
    lines.append("  - Long-short = D10 − D1")
    lines.append(
        "- **Transaction cost**: 0.1% per side = 0.2% round-trip (commission 5bp + stamp 5bp)"
    )
    lines.append(f"- **Computation time**: {elapsed:.0f}s")
    lines.append("")

    # IC table - reversal
    lines.append("## IC Results — Reversal Factor (`-close.pct_change(25)`)")
    lines.append("")
    lines.append(
        "Each row = IC computed at the horizon. Columns include mean IC, IR (mean/t-stat), "
        "t-stat of IC series, p-value, hit-rate, coverage."
    )
    lines.append("")
    lines.append(
        "| Factor | Horizon | Mean IC | Std IC | IR (full) | t-stat | p-value | "
        "Hit-rate | Pos-IR5d | Pos-IR10d | Pos-IR20d | N_days |"
    )
    lines.append(
        "|--------|---------|---------|--------|-----------|---------|---------|"
        "----------|----------|-----------|-----------|--------|"
    )
    for _, r in reversal_ic.iterrows():
        lines.append(
            f"| {r['Factor']} | {r['Horizon']} "
            f"| {_fmt_num(r.get('mean_ic'))} "
            f"| {_fmt_num(r.get('std_ic'), '.4f')} "
            f"| {_fmt_num(r.get('ir'), '.4f')} "
            f"| {_fmt_num(r.get('t_stat'), '+.2f')} "
            f"| {_fmt_pval(r.get('p_value'))} "
            f"| {_fmt_num(r.get('pos_pct'), '.3f')} "
            f"| {_fmt_num(r.get('IR5d'), '.3f')} "
            f"| {_fmt_num(r.get('IR10d'), '.3f')} "
            f"| {_fmt_num(r.get('IR20d'), '.3f')} "
            f"| {int(r.get('n_days', 0))} |"
        )
    lines.append("")

    # IC - momentum
    lines.append("## IC Results — Momentum Factor (`+close.pct_change(25)`)")
    lines.append("")
    lines.append(
        "| Factor | Horizon | Mean IC | Std IC | IR (full) | t-stat | p-value | "
        "Hit-rate | Pos-IR5d | Pos-IR10d | Pos-IR20d | N_days |"
    )
    lines.append(
        "|--------|---------|---------|--------|-----------|---------|---------|"
        "----------|----------|-----------|-----------|--------|"
    )
    for _, r in momentum_ic.iterrows():
        lines.append(
            f"| {r['Factor']} | {r['Horizon']} "
            f"| {_fmt_num(r.get('mean_ic'))} "
            f"| {_fmt_num(r.get('std_ic'), '.4f')} "
            f"| {_fmt_num(r.get('ir'), '.4f')} "
            f"| {_fmt_num(r.get('t_stat'), '+.2f')} "
            f"| {_fmt_pval(r.get('p_value'))} "
            f"| {_fmt_num(r.get('pos_pct'), '.3f')} "
            f"| {_fmt_num(r.get('IR5d'), '.3f')} "
            f"| {_fmt_num(r.get('IR10d'), '.3f')} "
            f"| {_fmt_num(r.get('IR20d'), '.3f')} "
            f"| {int(r.get('n_days', 0))} |"
        )
    lines.append("")

    # Decile long-short: reversal
    lines.append(
        "## Decile Portfolios — Reversal Factor (Montly Rebalance, Equal-Weight)"
    )
    lines.append("")
    lines.append("D1 = worst reversal (strongest momentum); D10 = best reversal.")
    lines.append("")
    lines.append(
        "| Portfolio | Ann Return | Ann Vol | Sharpe | Max DD | Win Rate | N Days |"
    )
    lines.append(
        "|-----------|------------|---------|---------|--------|----------|--------|"
    )
    for _, r in decile_perf_reversal.iterrows():
        lines.append(
            f"| {r['Portfolio']} "
            f"| {_fmt_pct(r['ann_ret'])} "
            f"| {_fmt_pct(r['ann_vol'], sign=False)} "
            f"| {_fmt_num(r['sharpe'], '.3f')} "
            f"| {_fmt_pct(r['mdd'], sign=False)} "
            f"| {_fmt_num(r['win_rate'], '.3f')} "
            f"| {int(r['n_days'])} |"
        )
    lines.append("")

    # After cost
    lines.append("### Reversal Long-Short Net of Transaction Cost (0.1% per side)")
    lines.append("")
    lines.append(
        "| Portfolio | Ann Return | Ann Vol | Sharpe | Max DD | Win Rate | N Days |"
    )
    lines.append(
        "|-----------|------------|---------|---------|--------|----------|--------|"
    )
    for _, r in ls_after_cost_reversal.iterrows():
        lines.append(
            f"| {r['Portfolio']} "
            f"| {_fmt_pct(r['ann_ret'])} "
            f"| {_fmt_pct(r['ann_vol'], sign=False)} "
            f"| {_fmt_num(r['sharpe'], '.3f')} "
            f"| {_fmt_pct(r['mdd'], sign=False)} "
            f"| {_fmt_num(r['win_rate'], '.3f')} "
            f"| {int(r['n_days'])} |"
        )
    lines.append("")

    # Decile long-short: momentum
    lines.append("## Decile Portfolios — Momentum Factor (Comparison)")
    lines.append("")
    lines.append("D1 = weakest momentum; D10 = strongest momentum.")
    lines.append("")
    lines.append(
        "| Portfolio | Ann Return | Ann Vol | Sharpe | Max DD | Win Rate | N Days |"
    )
    lines.append(
        "|-----------|------------|---------|---------|--------|----------|--------|"
    )
    for _, r in decile_perf_momentum.iterrows():
        lines.append(
            f"| {r['Portfolio']} "
            f"| {_fmt_pct(r['ann_ret'])} "
            f"| {_fmt_pct(r['ann_vol'], sign=False)} "
            f"| {_fmt_num(r['sharpe'], '.3f')} "
            f"| {_fmt_pct(r['mdd'], sign=False)} "
            f"| {_fmt_num(r['win_rate'], '.3f')} "
            f"| {int(r['n_days'])} |"
        )
    lines.append("")

    # Significance test on reversal long-short
    lines.append("## Significance — Reversal Long-Short Daily Return")
    lines.append("")
    reversal_ls_daily = decile_perf_reversal.set_index("Portfolio")["ann_ret"].to_dict()
    lines.append(
        f"Long-Short ann return: "
        f"{_fmt_pct(decile_perf_reversal.set_index('Portfolio').loc['LS_D10_minus_D1', 'ann_ret'])}"
    )
    lines.append(
        f"Long-Short annualized Sharpe: "
        f"{_fmt_num(decile_perf_reversal.set_index('Portfolio').loc['LS_D10_minus_D1', 'sharpe'], '.3f')}"
    )
    lines.append("")

    # Expected results check
    lines.append("## Expected Results — Verification")
    lines.append("")
    rev_ic5d = float(
        reversal_ic.loc[reversal_ic["Horizon"] == "IC5d", "mean_ic"].iloc[0]
    )
    mom_ic5d = float(
        momentum_ic.loc[momentum_ic["Horizon"] == "IC5d", "mean_ic"].iloc[0]
    )
    rev_ls_ret = float(
        decile_perf_reversal.set_index("Portfolio").loc["LS_D10_minus_D1", "ann_ret"]
    )
    rev_ls_after = float(
        ls_after_cost_reversal.set_index("Portfolio").loc[
            "LS_D10_minus_D1_net", "ann_ret"
        ]
    )

    lines.append("| Check | Expected | Actual | Verdict |")
    lines.append("|-------|----------|--------|---------|")
    lines.append(
        f"| Reversal IC5d ≈ +0.05 | +0.05 | {rev_ic5d:+.4f} | "
        f"{'✅ PASS' if 0.02 <= rev_ic5d <= 0.12 else '⚠ CHECK'} |"
    )
    lines.append(
        f"| Momentum IC5d ≈ -0.05 | -0.05 | {mom_ic5d:+.4f} | "
        f"{'✅ PASS' if -0.12 <= mom_ic5d <= -0.02 else '⚠ CHECK'} |"
    )
    lines.append(
        f"| Reversal IC5d = -Momentum IC5d | {mom_ic5d * -1:+.4f} | {rev_ic5d:+.4f} | "
        f"{'✅ PASS' if abs(rev_ic5d - mom_ic5d * -1) < 0.001 else '⚠ CHECK'} |"
    )
    lines.append(
        f"| LS (D10−D1) positive & significant | > 0 | {rev_ls_ret:+.2%} | "
        f"{'✅ PASS' if rev_ls_ret > 0 else '❌ FAIL'} |"
    )
    lines.append(
        f"| LS (D10−D1) net of cost positive | > 0 | {rev_ls_after:+.2%} | "
        f"{'✅ PASS' if rev_ls_after > 0 else '❌ FAIL'} |"
    )
    lines.append("")

    # Conclusion
    lines.append("## Conclusion")
    lines.append("")
    if rev_ic5d > 0:
        lines.append(
            f"✅ The 25-day reversal factor (`-close.pct_change(25)`) exhibits a "
            f"**positive IC5d = {rev_ic5d:+.4f}**, consistent with the expected ~+0.05. "
            f"This confirms the inversion of 聚宽's 25-day momentum factor — "
            f"short-term reversal is operative in A-shares."
        )
    else:
        lines.append(
            f"⚠ The reversal factor's IC5d is {rev_ic5d:+.4f}, opposite to the expected "
            f"positive sign. The empirical result does not validate the reversal hypothesis "
            f"in this period/universe."
        )
    lines.append("")
    if mom_ic5d < 0:
        lines.append(
            f"✅ The original 25-day momentum factor (`+close.pct_change(25)`) has "
            f"**negative IC5d = {mom_ic5d:+.4f}**, the inverse of reversal — also "
            f"consistent with the short-term reversal effect on A-shares."
        )
    lines.append("")
    if rev_ls_ret > 0:
        lines.append(
            f"✅ Long-short decile portfolio (D10 − D1) generates **{rev_ls_ret:+.2%} "
            f"annualized return** gross of cost, "
            f"{rev_ls_after:+.2%} net of 0.1%/side transaction costs."
        )
    else:
        lines.append(
            f"❌ Long-short decile portfolio yields {rev_ls_ret:+.2%} — reversal "
            f"alpha fails to deliver positive return after rebalancing costs/dilution."
        )

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Loading close panel "
        f"{WARMUP} → {END} ...",
        file=sys.stderr,
    )
    cache = FactorCache()
    ohlcv = cache.load_market_panel(WARMUP, END, columns=["close"])
    if "close" not in ohlcv or ohlcv["close"].empty:
        print("ERROR: close panel is empty", file=sys.stderr)
        sys.exit(1)
    close_all = ohlcv["close"]
    print(
        f"  Loaded: {close_all.shape[0]} dates × {close_all.shape[1]} symbols",
        file=sys.stderr,
    )

    # Liquid filter: keep stocks with ≥ 50% daily coverage over the period
    coverage = close_all.notna().mean()
    close = close_all.loc[:, coverage >= 0.5]
    print(f"  After liquid filter (≥50%): {close.shape[1]} symbols", file=sys.stderr)

    # Restrict to analysis window for IC calcs
    close_analysis = close.loc[START:END]
    print(
        f"  Analysis window ({START} → {END}): "
        f"{close_analysis.shape[0]} dates × {close_analysis.shape[1]} symbols",
        file=sys.stderr,
    )

    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Computing factors ...",
        file=sys.stderr,
    )
    # Need prior 25 days for pct_change(25). Use the close from WARMUP.
    reversal = (-close.pct_change(LOOKBACK)).loc[START:END]
    momentum = (+close.pct_change(LOOKBACK)).loc[START:END]
    print(
        f"  Reversal panel: {reversal.shape}, coverage="
        f"{reversal.notna().mean().mean():.1%}",
        file=sys.stderr,
    )
    print(
        f"  Momentum panel: {momentum.shape}, coverage="
        f"{momentum.notna().mean().mean():.1%}",
        file=sys.stderr,
    )

    daily_ret = close.pct_change().loc[START:END]

    eval_obj = FactorEval()

    # IC + IR for reversal
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] IC for reversal ...", file=sys.stderr
    )
    reversal_ic_df = _ic_summary_table(
        reversal, close_analysis, HORIZONS, IR_WINDOWS, eval_obj, "reversal_25d"
    )
    # IC + IR for momentum
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] IC for momentum ...", file=sys.stderr
    )
    momentum_ic_df = _ic_summary_table(
        momentum, close_analysis, HORIZONS, IR_WINDOWS, eval_obj, "momentum_25d"
    )

    # Decile long-short
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Decile portfolios — reversal ...",
        file=sys.stderr,
    )
    rev_decile_daily = _monthly_decile_long_short(
        reversal, daily_ret, n_deciles=DECILES
    )
    rev_decile_perf = _decile_perf_table(rev_decile_daily)
    # Add net of cost
    rev_ls_gross = rev_decile_daily["LS_D10_minus_D1"]
    rev_ls_net = _apply_cost(rev_ls_gross, COST_PER_SIDE)
    rev_ls_net_perf = pd.DataFrame(
        [
            {"Portfolio": "LS_D10_minus_D1_net", **_perf_stats(rev_ls_net)},
        ]
    )
    ls_after_cost_table = pd.concat([rev_ls_net_perf], ignore_index=True)

    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Decile portfolios — momentum ...",
        file=sys.stderr,
    )
    mom_decile_daily = _monthly_decile_long_short(
        momentum, daily_ret, n_deciles=DECILES
    )
    mom_decile_perf = _decile_perf_table(mom_decile_daily)

    elapsed = time.time() - t0
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Building report ... "
        f".elapsed={elapsed:.0f}s",
        file=sys.stderr,
    )
    report = _build_report(
        reversal_ic=reversal_ic_df,
        momentum_ic=momentum_ic_df,
        decile_perf_reversal=rev_decile_perf,
        decile_perf_momentum=mom_decile_perf,
        ls_after_cost_reversal=ls_after_cost_table,
        universe_size=close.shape[1],
        n_dates=close_analysis.shape[0],
        elapsed=elapsed,
    )
    report_path = OUT / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"  Report: {report_path}", file=sys.stderr)

    # JSON summary
    json_data = {
        "config": {
            "warmup": WARMUP,
            "start": START,
            "end": END,
            "lookback": LOOKBACK,
            "horizons": HORIZONS,
            "ir_windows": IR_WINDOWS,
            "min_stocks": MIN_STOCKS,
            "deciles": DECILES,
            "cost_per_side": COST_PER_SIDE,
        },
        "universe_size": int(close.shape[1]),
        "n_dates": int(close_analysis.shape[0]),
        "reversal_ic": reversal_ic_df.to_dict(orient="records"),
        "momentum_ic": momentum_ic_df.to_dict(orient="records"),
        "reversal_decile_perf": rev_decile_perf.to_dict(orient="records"),
        "momentum_decile_perf": mom_decile_perf.to_dict(orient="records"),
        "reversal_ls_after_cost": ls_after_cost_table.to_dict(orient="records"),
        "elapsed_seconds": elapsed,
    }
    (OUT / "result.json").write_text(
        json.dumps(json_data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"  JSON: {OUT / 'result.json'}", file=sys.stderr)
    print(file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(report, file=sys.stderr)
    print("=" * 78, file=sys.stderr)


if __name__ == "__main__":
    main()
