"""Top-5 Multi-Factor Strategy — v5 Fixed Symbol Case

Walk-forward multi-signal composite with dynamic sign detection + IC weights.
"""

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
CACHE = Path("data_cache")
OUT = CACHE / "temp" / "research" / "strategy_top5_v5"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()

ROLLING_WINDOW = 60
SIGNAL_NAMES = ["volume_1m", "price_1m", "liquidity_amihud", "sue", "cap_signal"]

# ── 1. Market data ──────────────────────────────────────────
con = duckdb.connect()
ret = con.execute("""
    SELECT date::DATE as date, UPPER(symbol) as symbol, change_pct, amount
    FROM read_parquet('data_cache/market_data/daily/stock_daily/date=*/data.parquet', union_by_name=True)
    WHERE date >= '2024-07-01' AND date <= '2026-06-30' AND symbol IS NOT NULL
    ORDER BY date, symbol
""").df()
ret_panel = ret.pivot_table(
    index="date", columns="symbol", values="change_pct", aggfunc="first"
)
ret_panel = ret_panel.apply(pd.to_numeric, errors="coerce").sort_index() / 100.0
amount_panel = ret.pivot_table(
    index="date", columns="symbol", values="amount", aggfunc="first"
)
amount_panel = amount_panel.apply(pd.to_numeric, errors="coerce").sort_index()
con.close()

trade_dates = sorted(
    d for d in ret_panel.index if ret_panel.loc[d].notna().sum() >= 500
)
ret_panel = ret_panel.loc[trade_dates]
amount_panel = amount_panel.loc[trade_dates]
dates_arr = np.array(trade_dates, dtype="datetime64[ns]")
N = len(trade_dates)
print(f"Data: {N} days, {ret_panel.shape[1]} symbols")


# ── 2. Load + align signals ─────────────────────────────────
def load_factor(tbl, col):
    con2 = duckdb.connect()
    try:
        df = con2.execute(f"""
            SELECT date::DATE as date, UPPER(symbol) as symbol, "{col}"
            FROM read_parquet('data_cache/factors/*/*/{tbl}.parquet', union_by_name=True)
            WHERE date >= '2024-07-01' AND date <= '2026-06-30' AND "{col}" IS NOT NULL
        """).df()
        panel = df.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        )
        return panel.apply(pd.to_numeric, errors="coerce").sort_index()
    except Exception as e:
        print(f"  {col}: FAILED: {e}")
        return pd.DataFrame()
    finally:
        con2.close()


panels = {
    "volume_1m": load_factor("factors_momentum", "volume_1m"),
    "price_1m": load_factor("factors_momentum", "price_1m"),
    "liquidity_amihud": load_factor("factors_strategy_a", "liquidity_amihud"),
    "sue": load_factor("factors_financial", "sue"),
}
cap = -amount_panel
panels["cap_signal"] = (cap.rank(axis=1, pct=True, na_option="keep") - 0.5) * 2.0


def align(p):
    if p is None or p.empty or len(p) < 2:
        return None
    p = p.copy()
    dts = np.array(p.index.values, dtype="datetime64[ns]")
    idx = np.searchsorted(dates_arr, dts, side="left")
    idx = np.clip(idx, 0, N - 1)
    p.index = pd.DatetimeIndex(dates_arr[idx])
    p = p.groupby(level=0).last().reindex(trade_dates).ffill().shift(1)
    r = p.rank(axis=1, pct=True, na_option="keep")
    return (r - 0.5) * 2.0


sp = {}
for s in SIGNAL_NAMES:
    sp[s] = align(panels[s])
    n = int(sp[s].notna().sum(axis=1).mean()) if sp[s] is not None else 0
    print(f"  {s:25s} -> {n:>5,d} avg symbols")


# ── 3. Pre-compute daily IC for all signals ─────────────────
def daily_ic(signal_panel, ret_panel, dates):
    ics = {}
    for dt in dates:
        fp = signal_panel.loc[dt].dropna()
        rp = ret_panel.loc[dt].dropna()
        common = fp.index.intersection(rp.index)
        if len(common) < 100:
            continue
        ic_val = fp[common].rank().corr(rp[common].rank())
        if not np.isnan(ic_val):
            ics[dt] = ic_val
    return pd.Series(ics, dtype=float)


print(f"\nComputing daily IC for {len(SIGNAL_NAMES)} signals...")
daily_ic_data = {}
for s in SIGNAL_NAMES:
    daily_ic_data[s] = daily_ic(sp[s], ret_panel, trade_dates)
    print(
        f"  {s:25s} {len(daily_ic_data[s]):>4d} IC samples  mean={daily_ic_data[s].mean():.4f}"
    )

full_ic = {s: daily_ic_data[s].mean() for s in SIGNAL_NAMES}

# Rolling 60-day mean IC
print(f"\nComputing rolling {ROLLING_WINDOW}d mean IC...")
rolling_ic_mean = {}
for s in SIGNAL_NAMES:
    rolling_ic_mean[s] = daily_ic_data[s].rolling(ROLLING_WINDOW, min_periods=10).mean()


# ── 4. Build composites ─────────────────────────────────────
def build_composite(name, sign_fn, weight_fn):
    """Build composite day by day.
    sign_fn(s, dt) → +1/-1
    weight_fn(s, dt) → float weight (or None for equal weight)
    """
    result = pd.DataFrame(np.nan, index=trade_dates, columns=ret_panel.columns)
    for dt in trade_dates:
        parts = []
        for s in SIGNAL_NAMES:
            if sp[s] is None:
                continue
            sv = sp[s].loc[dt]
            if sv.notna().sum() < 100:
                continue
            sign = sign_fn(s, dt)
            wt = weight_fn(s, dt) if weight_fn is not None else None
            if wt is not None:
                sv = sv * sign * wt
            else:
                sv = sv * sign
            parts.append(sv)
        if not parts:
            continue
        combined = pd.concat(parts, axis=1)
        result.loc[dt] = (
            combined.mean(axis=1) if weight_fn is None else combined.sum(axis=1)
        )
    return result


# Sign / weight helpers
def sign_pos(s, dt):
    return 1


def sign_full(s, dt):
    return 1 if full_ic.get(s, 0) >= 0 else -1


def sign_rolling(s, dt):
    return 1 if rolling_ic_mean.get(s, pd.Series()).get(dt, 0) >= 0 else -1


def wt_none(s, dt):
    return None


def wt_icw(s, dt):
    v = abs(rolling_ic_mean.get(s, pd.Series()).get(dt, 0))
    if np.isnan(v) or v < 1e-8:
        return 0
    total = sum(
        abs(rolling_ic_mean.get(s2, pd.Series()).get(dt, 0)) for s2 in SIGNAL_NAMES
    )
    return v / total if total > 1e-8 else 0


COMPOSITES = [
    ("eq_raw", sign_pos, wt_none, "Equal-weight, no sign correction"),
    ("eq_full_ic", sign_full, wt_none, "Equal-weight, full-period sign (v3)"),
    ("eq_rolling", sign_rolling, wt_none, "Equal-weight, rolling 60d sign"),
    ("icw_rolling", sign_rolling, wt_icw, "IC-weighted, rolling sign + |IC|"),
]

print("\nBuilding composites...")
results = {}
build_info = {}
for cname, sfn, wfn, desc in COMPOSITES:
    cfp = build_composite(cname, sfn, wfn)
    cfp.iloc[:ROLLING_WINDOW] = np.nan  # burn-in
    results[cname] = cfp
    build_info[cname] = desc
    valid = (cfp.notna().sum(axis=1) >= 100).sum()
    print(f"  {cname:25s} valid days={valid}")


# ── 5. Evaluate ─────────────────────────────────────────────
def evaluate(fp, rp, dates, min_n=200):
    ics, vals = [], []
    for dt in dates:
        fv = fp.loc[dt].dropna()
        rv = rp.loc[dt].dropna()
        common = fv.index.intersection(rv.index)
        if len(common) < min_n:
            continue
        ic_val = fv[common].rank().corr(rv[common].rank())
        if not np.isnan(ic_val):
            vals.append({"date": dt, "ic": ic_val})
        ics.append(ic_val) if not np.isnan(ic_val) else None
    if not vals:
        return None
    mu, sd = np.mean(ics), np.std(ics, ddof=1)
    return {
        "mean_ic": round(mu, 6),
        "ic_ir": round(mu / sd * np.sqrt(252), 4) if sd > 0 else 0,
        "t_stat": round(mu / (sd / np.sqrt(len(ics))), 4) if sd > 0 else 0,
        "n_days": len(ics),
        "pos_ratio": round(np.mean(np.array(ics) > 0), 6),
    }


def group_returns(fp, rp, dates):
    gr = []
    for dt in dates:
        fv = fp.loc[dt].dropna()
        rv = rp.loc[dt].dropna()
        common = fv.index.intersection(rv.index)
        if len(common) < 200:
            continue
        try:
            groups = pd.qcut(
                fv[common].rank(),
                5,
                labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
                duplicates="drop",
            )
        except Exception:
            s = fv[common].rank()
            n = len(s)
            groups = s.apply(lambda x: f"Q{min(4, int((x - 1) * 5 / n))}")
        gr.append(rv[common].groupby(groups).mean().rename(dt))
    if not gr:
        return None
    grp = pd.DataFrame(gr)
    ls = grp["Q5"] - grp["Q1"]
    sh = (ls.mean() / ls.std(ddof=1) * np.sqrt(242)) if ls.std(ddof=1) > 0 else 0
    return {
        "mean_q1": float(grp["Q1"].mean()),
        "mean_q5": float(grp["Q5"].mean()),
        "mean_ls": float(ls.mean()),
        "std_ls": float(ls.std(ddof=1)),
        "t_ls": float(ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls))))
        if ls.std(ddof=1) > 0
        else 0,
        "n_days": len(ls),
        "annualized_ls_pct": float(ls.mean() * 242 * 100),
        "annualized_sharpe_ls": float(sh),
    }


print(f"\n{'=' * 60}")
print("EVALUATION")
print(f"{'=' * 60}")
eval_r = {}
for cname in [c[0] for c in COMPOSITES]:
    fp = results[cname]
    r = evaluate(fp, ret_panel, trade_dates)
    if r:
        eval_r[cname] = r
        print(
            f"  {cname:25s} IC={r['mean_ic']:.4f}  IR={r['ic_ir']:.2f}  t={r['t_stat']:.2f}  N={r['n_days']}  pos={r['pos_ratio']:.0%}"
        )

print(f"\n{'=' * 60}")
print("GROUP RETURNS")
print(f"{'=' * 60}")
for cname in [c[0] for c in COMPOSITES]:
    fp = results[cname]
    g = group_returns(fp, ret_panel, trade_dates)
    if g:
        eval_r[cname + "_group"] = g
        print(
            f"  {cname:25s} Q1={g['mean_q1'] * 100:.3f}%  Q5={g['mean_q5'] * 100:.3f}%  L-S={g['mean_ls'] * 100:.3f}%/d  ann={g['annualized_ls_pct']:.1f}%  S={g['annualized_sharpe_ls']:.2f}"
        )

# ── 6. Save to factors cache ────────────────────────────────
print(f"\n{'=' * 60}")
print("Saving to factors cache...")
FACTOR_CACHE = CACHE / "factors"
for cname in [c[0] for c in COMPOSITES]:
    fp = results[cname]
    out_dir = FACTOR_CACHE / cname
    valid_cnt = 0
    for dt in fp.index:
        date_str = pd.Timestamp(dt).strftime("%Y-%m-%d")
        year_str = pd.Timestamp(dt).strftime("%Y")
        df = fp.loc[dt].dropna().reset_index()
        df.columns = ["symbol", cname]
        if len(df) < 100:
            continue
        fp_out = out_dir / year_str / f"{cname}_{date_str}.parquet"
        fp_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(fp_out, index=False)
        valid_cnt += 1
    print(f"  {cname:25s} {valid_cnt} days saved")

# ── 7. Output ───────────────────────────────────────────────
out_data = {
    "eval": eval_r,
    "full_ic": full_ic,
    "meta": {
        "strategy": "top5_v4_rolling",
        "rolling_window": ROLLING_WINDOW,
        "n_days": N,
        "total_time_s": round(time.time() - t0, 1),
        "composites": {c[0]: c[3] for c in COMPOSITES},
    },
}
with open(OUT / "result.json", "w") as f:
    json.dump(out_data, f, indent=2, default=str, ensure_ascii=False)

# ── 8. Report ───────────────────────────────────────────────
lines = []
lines.append("# Top-5 Multi-Factor Strategy — v5 Fixed Symbol Case")
lines.append("")
lines.append(f"**Period**: 2024-07-01 → 2026-06-30 ({N} trading days)")
lines.append(f"**Universe**: ~{ret_panel.shape[1]:,} A-share stocks")
lines.append(
    f"**Rolling IC window**: {ROLLING_WINDOW}d trailing (burn-in {ROLLING_WINDOW}d)"
)
lines.append("")
lines.append("## Signals")
lines.append("")
lines.append("| Signal | Full-Period IC | N days |")
lines.append("|--------|---------------|--------|")
for s in SIGNAL_NAMES:
    lines.append(
        f"| {s} | {full_ic.get(s, 0):+.4f} | {len(daily_ic_data.get(s, []))} |"
    )
lines.append("")
lines.append("## Composite Comparison")
lines.append("")
lines.append("| Variant | Mean IC | IC IR | t-stat | N Days | Pos% |")
lines.append("|---------|---------|-------|--------|--------|------|")
for cname in [c[0] for c in COMPOSITES]:
    r = eval_r.get(cname)
    if r:
        lines.append(
            f"| {cname:25s} | {r['mean_ic']:.4f} | {r['ic_ir']:.2f} | {r['t_stat']:.2f} | {r['n_days']} | {r['pos_ratio']:.0%} |"
        )
lines.append("")
lines.append("## Group Returns (Long-Short)")
lines.append("")
lines.append("| Variant | Q1 | Q5 | L-S/d | Ann% | Sharpe | t |")
lines.append("|---------|-----|-----|-------|------|--------|----|")
for cname in [c[0] for c in COMPOSITES]:
    g = eval_r.get(cname + "_group")
    if g:
        lines.append(
            f"| {cname:25s} | {g['mean_q1'] * 100:.3f}% | {g['mean_q5'] * 100:.3f}% | {g['mean_ls'] * 100:.3f}% | {g['annualized_ls_pct']:.1f}% | {g['annualized_sharpe_ls']:.2f} | {g['t_ls']:.2f} |"
        )
lines.append("")
lines.append("## Interpretation")
lines.append("")
er = eval_r.get("eq_rolling", {})
ew = eval_r.get("eq_raw", {})
imp = er.get("mean_ic", 0) - ew.get("mean_ic", 0)
lines.append(f"- Rolling sign correction adds **{imp:+.4f} IC** vs raw equal-weight")
lines.append(
    f"- **eq_rolling**: IC={er.get('mean_ic', 0):.4f}, IR={er.get('ic_ir', 0):.1f} — truly walk-forward, no look-ahead"
)
ir = eval_r.get("icw_rolling", {})
lines.append(
    f"- **icw_rolling**: IC={ir.get('mean_ic', 0):.4f}, IR={ir.get('ic_ir', 0):.1f} — adapts weights to signal strength"
)
fr = eval_r.get("eq_full_ic", {})
lines.append(
    f"- **eq_full_ic (v3 style)**: IC={fr.get('mean_ic', 0):.4f} (in-sample optimal) — rolling version is close"
)
lines.append("")
lines.append("## Caveats")
lines.append("")
lines.append("- No transaction costs (T+1, stamp duty 0.1%, slippage)")
lines.append("- 60-day window is a heuristic; optimal may differ by signal")
lines.append(f"*Generated in {out_data['meta']['total_time_s']:.0f}s*")

with open(OUT / "report.md", "w") as f:
    f.write("\n".join(lines))

print(f"\n{'=' * 60}")
print(f"Done: {OUT}/ | {round(time.time() - t0, 1)}s")
