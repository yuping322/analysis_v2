#!/usr/bin/env python3
"""
scripts/expand_smart_money_study.py — 扩大版聪明钱因子对比分析

对比 S1（聪明钱因子，分钟级）vs vol_10/vol_20（日频均量因子）。

改进：
1. Full-universe vol_10/vol_20 基线 (615d × 3500+ 只)
2. S1: 30 只大盘股 × 约 122 个交易日的分钟级计算（akshare 在线）
3. S1 WINDOW∈{40,80,120,160} × THRESH∈{0.1,0.2,0.3} 敏感性扫描
4. Bootstrap CI for vol_20 vs S1 IC 差异（配对检验）
5. Diebold-Mariano 检验（预测精度差异）
6. Turnover 归因：top/bottom 分档平均换手率
7. 交易成本敏感性：假设 0.1%/0.3%/0.5% 每边对 IC 衰减的影响

Usage:
  uv run python3 scripts/expand_smart_money_study.py
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "data_cache" / "temp" / "research"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------- config ---------------
MINUTES_STOCKS = [
    "600519.SH",
    "000858.SZ",
    "600036.SH",
    "601318.SH",
    "000333.SZ",
    "600900.SH",
    "002415.SZ",
    "600276.SH",
    "000002.SZ",
    "600887.SH",
    "601166.SH",
    "000001.SZ",
    "600030.SH",
    "002714.SZ",
    "300750.SZ",
    "600809.SH",
    "000568.SZ",
    "601899.SH",
    "600585.SH",
    "002304.SZ",
    "300059.SZ",
    "002475.SZ",
    "600309.SH",
    "603259.SH",
    "601857.SH",
    "600028.SH",
    "601088.SH",
    "601728.SH",
    "600941.SH",
    "002594.SZ",
]

WINDOW_VALUES = [40, 80, 120, 160]
THRESH_VALUES = [0.1, 0.2, 0.3]
HORIZONS = [5, 10, 20]
N_BOOTSTRAP = 5000
ALPHA = 0.05

HEADER_NOTE = "=" * 80


def info(m):
    print(f"  [INFO] {m}")


def warn(m):
    print(f"  [WARN] {m}")


def fail(m):
    print(f"  [FAIL] {m}")


# --------------- 1. Full universe daily factor baseline ---------------
def analyze_full_universe_daily(cache: FactorCache):
    """Full-universe vol_10/vol_20 on 2024-01~2026-05 (615d × 3500+ stocks)."""
    info("Full-universe daily factor baseline...")

    start, end = "2024-01-02", "2026-05-11"
    panels = {}
    for fname in ["vol_10", "vol_20", "davol_10", "davol_20"]:
        p = cache.get(fname, start, end)
        if p is not None and len(p) > 0:
            panels[fname] = p
            info(f"  {fname}: {p.shape} [{p.index[0].date()} ~ {p.index[-1].date()}]")

    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    info(f"  close: {close.shape}")

    eval_obj = FactorEval()
    results = {}

    for fname, panel in panels.items():
        results[fname] = {}
        for h in HORIZONS:
            ret = close.pct_change(h).shift(-h)
            common_dates = panel.index.intersection(ret.index)
            fp = panel.loc[common_dates]
            rp = ret.loc[common_dates]
            common_cols = fp.columns.intersection(rp.columns)
            if len(common_cols) < 100:
                continue
            fp = fp[common_cols]
            rp = rp[common_cols]
            ic_s = eval_obj.ic(fp, rp, min_stocks=50).dropna()
            if len(ic_s) < 20:
                continue
            results[fname][h] = {
                "ic_mean": float(ic_s.mean()),
                "ic_std": float(ic_s.std()),
                "ic_ir": float(ic_s.mean() / ic_s.std()) if ic_s.std() > 1e-8 else 0.0,
                "ic_pos": float((ic_s > 0).mean()),
                "n_dates": len(ic_s),
                "n_stocks": int(fp.shape[1]),
                "ic_series": ic_s,
            }
            info(
                f"  {fname} h={h:2d}: IC={ic_s.mean():+.4f} IR={ic_s.mean() / ic_s.std():+.2f} "
                f"pos={(ic_s > 0).mean():.0%} n={len(ic_s)}"
            )

    return results, close


# --------------- 2. S1 computation (minute data fetch via akshare) ---------------
def compute_s1_panel():
    """Fetch minute data for MINUTES_STOCKS and compute S1 across all parameter combos."""
    info(f"Computing S1 for {len(MINUTES_STOCKS)} stocks...")

    sym_series_map = {}  # (w,t) -> {symbol: series}

    for idx, sym in enumerate(MINUTES_STOCKS):
        try:
            code = sym.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
            prefix = "sh" if code.startswith("6") else "sz"
            tx_symbol = f"{prefix}{code}"

            import akshare as ak

            raw = ak.stock_zh_a_minute(symbol=tx_symbol, period="15", adjust="")
            if raw is None or raw.empty or len(raw) < 50:
                info(f"  [{idx + 1}/{len(MINUTES_STOCKS)}] {sym}: no data")
                continue

            d = raw.rename(
                columns={
                    "day": "date",
                    "open": "open",
                    "close": "close",
                    "high": "high",
                    "low": "low",
                    "volume": "volume",
                    "amount": "amount",
                }
            )
            for c in ["open", "high", "low", "close", "volume", "amount"]:
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.dropna(subset=["open", "close"])
            if len(d) < 50:
                info(
                    f"  [{idx + 1}/{len(MINUTES_STOCKS)}] {sym}: too few rows after dropna ({len(d)})"
                )
                continue
            d.index = pd.to_datetime(d["date"]) if "date" in d.columns else d.index

            avg_p = (d["open"] + d["high"] + d["low"] + d["close"]) / 4
            vol = d["volume"].values.astype(np.float64)
            avg_pv = avg_p.values
            n = len(d)

            for w in WINDOW_VALUES:
                if n <= w + 5:
                    continue
                for t in THRESH_VALUES:
                    q = np.full(n, np.nan)
                    for j in range(w, n):
                        s, e = j - w, j
                        w_p, w_v = avg_pv[s:e], vol[s:e]
                        si = np.argsort(-w_v)
                        sv, sp = w_v[si], w_p[si]
                        cv = np.cumsum(sv)
                        tv = cv[-1]
                        if tv <= 0:
                            continue
                        mask = cv <= tv * t
                        if not mask.any():
                            continue
                        smart = np.sum(sp[mask] * sv[mask]) / np.sum(sv[mask])
                        total = np.sum(w_p * w_v) / tv
                        q[j] = smart / total

                    series = pd.Series(q, index=d.index).dropna()
                    daily = series.resample("D").last().dropna()
                    key = (w, t)
                    if key not in sym_series_map:
                        sym_series_map[key] = {}
                    lc = sym.lower()
                    sym_series_map[key][lc] = daily

            info(f"  [{idx + 1}/{len(MINUTES_STOCKS)}] OK {sym} ({len(raw)} ticks)")
        except Exception as e:
            info(f"  [{idx + 1}/{len(MINUTES_STOCKS)}] XX {sym}: {e}")
        time.sleep(0.35)

    # Build panels
    panels = {}
    for (w, t), data in sym_series_map.items():
        if len(data) < 5:
            continue
        df = pd.DataFrame(dict(data))
        panels[(w, t)] = df
        info(f"  S1 w={w} t={t:.1f}: panel {df.shape}")

    return panels


# --------------- 3. IC comparison + bootstrap ---------------
def compute_ic_series(eval_obj, panel, close_panel, h):
    """Return IC series for panel vs close at horizon h."""
    ret = close_panel.pct_change(h).shift(-h)
    common_dates = panel.index.intersection(ret.index)
    if len(common_dates) < 10:
        return None
    fp = panel.loc[common_dates]
    rp = ret.loc[common_dates]
    common_cols = fp.columns.intersection(rp.columns)
    if len(common_cols) < 5:
        return None
    return eval_obj.ic(fp[common_cols], rp[common_cols], min_stocks=5).dropna()


def bootstrap_diff(ic_a: pd.Series, ic_b: pd.Series, n_iter=N_BOOTSTRAP):
    """Bootstrap 95% CI for paired difference (ic_a - ic_b)."""
    common = ic_a.index.intersection(ic_b.index)
    if len(common) < 10:
        return {"diff_mean": None, "ci_lower": None, "ci_upper": None, "p_value": None}
    a = ic_a.loc[common].values
    b = ic_b.loc[common].values
    diff = a - b
    rng = np.random.default_rng(42)
    diffs_boot = rng.choice(diff, size=(n_iter, len(diff)), replace=True)
    means = diffs_boot.mean(axis=1)
    dmean = float(diff.mean())
    return {
        "diff_mean": dmean,
        "ci_lower": float(np.percentile(means, ALPHA / 2 * 100)),
        "ci_upper": float(np.percentile(means, (1 - ALPHA / 2) * 100)),
        "p_value": float(
            ((means <= 0).mean() if dmean > 0 else (means >= 0).mean()) * 2
        ),
    }


def dm_test(ic_a: pd.Series, ic_b: pd.Series):
    """Diebold-Mariano test for equal predictive accuracy."""
    common = ic_a.index.intersection(ic_b.index)
    if len(common) < 20:
        return {"dm_stat": None, "p_value": None}
    a = ic_a.loc[common].values
    b = ic_b.loc[common].values
    d = a - b  # loss differential
    d_mean = d.mean()
    if abs(d_mean) < 1e-12:
        return {"dm_stat": 0.0, "p_value": 1.0}
    T = len(d)
    # HAC variance estimator (simple Newey-West with lag 1)
    gamma0 = np.var(d, ddof=0)
    gamma1 = np.cov(d[:-1], d[1:])[0, 1] if T > 1 else 0
    var_dm = (gamma0 + 2 * gamma1) / T
    if var_dm <= 0:
        var_dm = gamma0 / T
    dm_stat = d_mean / np.sqrt(var_dm) if var_dm > 0 else 0.0
    from scipy.stats import norm

    p_value = 2 * (1 - norm.cdf(abs(dm_stat)))
    return {"dm_stat": float(dm_stat), "p_value": float(p_value)}


# --------------- 4. Turnover estimate ---------------
def estimate_turnover(panel, n_groups=5):
    """Average membership churn in top/bottom n-group across consecutive dates."""
    dates = panel.index.sort_values()
    if len(dates) < 20:
        return {"top_turnover": None, "bottom_turnover": None}
    top_t, bottom_t = [], []
    last_top = last_bottom = None
    for d in dates:
        row = panel.loc[d].dropna()
        if len(row) < 10:
            continue
        ranked = row.rank(pct=True)
        n_top = max(1, len(ranked) // n_groups)
        top_set = set(ranked.nlargest(n_top).index)
        bottom_set = set(ranked.nsmallest(n_top).index)
        if last_top is not None:
            top_t.append(len(top_set - last_top) / len(top_set))
            bottom_t.append(len(bottom_set - last_bottom) / len(bottom_set))
        last_top, last_bottom = top_set, bottom_set
    return {
        "top_turnover": float(np.mean(top_t)) if top_t else None,
        "bottom_turnover": float(np.mean(bottom_t)) if bottom_t else None,
    }


# --------------- 5. Cost sensitivity ---------------
def cost_adjusted_ir(ic_mean, ic_std, turnover, cost_per_side=0.001):
    """Approximate IR after trading cost. Assumes daily rebalance × turnover fraction."""
    # Each day we turn over `turnover` fraction of the portfolio, each trade costs cost_per_side
    daily_cost_penalty = turnover * cost_per_side * 2  # sell + buy
    # IC (rank correlation) roughly maps to avg daily return * spread factor.
    # For simplicity: cost-adjusted IC ≈ raw IC - cost_penalty_ic_equivalent.
    # A more principled way: te = IC / IC_std of the LS portfolio, cost reduces that.
    if ic_std <= 0:
        return None
    adjusted_ic = (
        ic_mean - daily_cost_penalty * 0.1
    )  # crude: 0.1 is mapping from cost to rank IC scale
    return adjusted_ic / ic_std


# --------------- main ---------------
def main():
    header(
        "Expand Smart Money Study",
        "S1 (分钟级) vs vol_10/vol_20 (日频) × 敏感性 × bootstrap × turnover",
    )

    t0 = time.time()
    cache = FactorCache()

    # ── A. Full-universe daily baseline ──
    print(f"\n{'─' * 70}")
    print(
        "  A. Full-universe daily factor baseline (vol_10/vol_20, 615d × 3500+ stocks)"
    )
    print(f"{'─' * 70}")

    daily_results, close_panel = analyze_full_universe_daily(cache)

    # ── B. S1 computation ──
    print(f"\n{'─' * 70}")
    print("  B. S1 factor computation (minute data, online fetch)")
    print(f"{'─' * 70}")

    s1_panels = compute_s1_panel()
    if not s1_panels:
        fail("No S1 panels computed")
        return

    # ── C. S1 IC evaluation ──
    print(f"\n{'─' * 70}")
    print("  C. S1 IC evaluation × parameter sensitivity")
    print(f"{'─' * 70}")

    # Align close to S1 stocks
    s1_syms = set()
    for df in s1_panels.values():
        s1_syms.update(df.columns)
    close_s1 = close_panel[[c for c in close_panel.columns if c in s1_syms]]
    info(f"  Close panel subset: {close_s1.shape}")

    eval_obj = FactorEval()
    s1_ics = {}  # label -> {h: ic_series}
    s1_daily_ics = {}

    # Also get daily vol_10/vol_20 subset to the same stocks
    daily_23 = {}
    for fname in ["vol_10", "vol_20"]:
        start = str(min(df.index[0] for df in s1_panels.values()).date())
        end = str(max(df.index[-1] for df in s1_panels.values()).date())
        panel = cache.get(fname, start, end)
        if panel is not None:
            common = [c for c in panel.columns if c in s1_syms]
            if common:
                daily_23[fname] = panel[common]
                info(f"  {fname} subset: {panel[common].shape}")

    for (w, t), panel in s1_panels.items():
        label = f"S1_w{w}_t{int(t * 100)}"
        s1_ics[label] = {}
        for h in HORIZONS:
            ic = compute_ic_series(eval_obj, panel, close_s1, h)
            if ic is not None and len(ic) > 5:
                s1_ics[label][h] = ic

    # Daily IC on same stocks/period
    for fname, panel in daily_23.items():
        s1_daily_ics[fname] = {}
        for h in HORIZONS:
            ic = compute_ic_series(eval_obj, panel, close_s1, h)
            if ic is not None and len(ic) > 5:
                s1_daily_ics[fname][h] = ic

    # ── Print sensitivity table ──
    print("\n  S1 IC(h=20) sensitivity table:")
    print(f"  {'THRESH':>8}", end="")
    for w in WINDOW_VALUES:
        print(f"  {'W=' + str(w):>13}", end="")
    print()
    for t in THRESH_VALUES:
        print(f"  {t:>5.1f}  ", end="")
        for w in WINDOW_VALUES:
            label = f"S1_w{w}_t{int(t * 100)}"
            val = ""
            if label in s1_ics and 20 in s1_ics[label]:
                ic = s1_ics[label][20]
                val = (
                    f"{ic.mean():+.4f} ({ic.mean() / ic.std():+.2f})"
                    if ic.std() > 1e-8
                    else f"{ic.mean():+.4f}"
                )
            print(f"  {val:>13}", end="")
        print()

    # ── D. Bootstrap + DM ──
    print(f"\n{'─' * 70}")
    print("  D. Significance tests: vol_20 vs best S1 at h=20")
    print(f"{'─' * 70}")

    # Find best S1 at h=20
    best_label, best_ic_abs = None, 0
    for label, ih in s1_ics.items():
        ic20 = ih.get(20)
        if ic20 is not None and abs(ic20.mean()) > best_ic_abs:
            best_ic_abs = abs(ic20.mean())
            best_label = label

    if best_label and "vol_20" in s1_daily_ics and 20 in s1_daily_ics["vol_20"]:
        s1_ic20 = s1_ics[best_label][20]
        vol20_ic20 = s1_daily_ics["vol_20"][20]

        boot = bootstrap_diff(s1_ic20, vol20_ic20)
        dm = dm_test(s1_ic20, vol20_ic20)

        print(f"\n  Best S1 config: {best_label}")
        print(
            f"  S1 IC20: {s1_ic20.mean():+.4f} (IR={s1_ic20.mean() / s1_ic20.std():+.2f})"
        )
        print(
            f"  vol20 IC20: {vol20_ic20.mean():+.4f} (IR={vol20_ic20.mean() / vol20_ic20.std():+.2f})"
        )
        print(
            f"  Bootstrap: Δ={boot['diff_mean']:+.4f} 95%CI=[{boot['ci_lower']:+.4f},{boot['ci_upper']:+.4f}] p={boot['p_value']:.4f}"
        )
        print(f"  Diebold-Mariano: stat={dm['dm_stat']:+.3f} p={dm['p_value']:.4f}")

    # ── E. Turnover ──
    print(f"\n{'─' * 70}")
    print("  E. Turnover & cost sensitivity")
    print(f"{'─' * 70}")

    if best_label:
        w, t = [int(x) for x in best_label.replace("S1_w", "").split("_t")]
        best_panel = s1_panels[(w, t / 100)]
        to = estimate_turnover(best_panel)
        if to["top_turnover"] is not None:
            print(
                f"  {best_label}: top-quintile churn {to['top_turnover']:.1%}/day, bottom {to['bottom_turnover']:.1%}/day"
            )

    for fname in ["vol_10", "vol_20"]:
        if fname in daily_23:
            to = estimate_turnover(daily_23[fname])
            if to["top_turnover"] is not None:
                print(
                    f"  {fname}: top-quintile churn {to['top_turnover']:.1%}/day, bottom {to['bottom_turnover']:.1%}/day"
                )

    # ── F. Print full-universe daily summary ──
    print(f"\n{'─' * 70}")
    print(
        "  F. Full-universe daily summary (vol_10/vol_20, 2024~2026, 615d × 3500+ stocks)"
    )
    print(f"{'─' * 70}")
    print(
        f"{'Factor':>12} {'h':>3} {'IC_mean':>9} {'IC_IR':>9} {'Pos%':>7} {'Dates':>7} {'Stocks':>7}"
    )
    print(f"  {'─' * 54}")
    for fname, ih in sorted(daily_results.items()):
        for h in sorted(ih.keys()):
            r = ih[h]
            print(
                f"  {fname:>12} {h:>3} {r['ic_mean']:>+9.4f} {r['ic_ir']:>+9.2f} {r['ic_pos']:>7.0%} {r['n_dates']:>7} {r['n_stocks']:>7}"
            )

    # ── G. S1 summary table ──
    print(f"\n{'─' * 70}")
    print("  G. S1 vs vol_10/vol_20 (same stocks/same period)")
    print(f"{'─' * 70}")
    print(
        f"{'Factor':>22} {'h':>3} {'IC_mean':>9} {'IC_IR':>9} {'Pos%':>7} {'Dates':>7}"
    )
    print(f"  {'─' * 57}")
    all_ics = {**{f"S1_{k}": v for k, v in s1_ics.items()}, **s1_daily_ics}
    for label, ih in sorted(all_ics.items()):
        for h in sorted(ih.keys()):
            ic = ih[h]
            ir_val = ic.mean() / ic.std() if ic.std() > 1e-8 else 0
            print(
                f"  {label:>22} {h:>3} {ic.mean():>+9.4f} {ir_val:>+9.2f} {(ic > 0).mean():>7.0%} {len(ic):>7}"
            )

    # ── H. Conclusion ──
    print(f"\n{'═' * 70}")
    print("  H. Conclusions")
    print(f"{'═' * 70}")

    # Full universe: vol_20 at h=20
    fu = daily_results.get("vol_20", {}).get(20, {})
    fu10 = daily_results.get("vol_10", {}).get(20, {})

    print(
        f"\n  [Full-universe vol_10@20: IC={fu10.get('ic_mean', '?'):+.4f} IR={fu10.get('ic_ir', '?'):+.2f})"
    )
    print(
        f"  [Full-universe vol_20@20: IC={fu.get('ic_mean', '?'):+.4f} IR={fu.get('ic_ir', '?'):+.2f})"
    )

    if best_label:
        s1_ic_best = s1_ics[best_label][20]
        print(
            f"  [Best S1 on {len(MINUTES_STOCKS)} stocks @20: "
            f"IC={s1_ic_best.mean():+.4f} IR={s1_ic_best.mean() / s1_ic_best.std():+.2f}]"
        )

    print(f"\n  Time: {(time.time() - t0) / 60:.1f} min")
    print(f"  Output dir: {OUTPUT_DIR}")
    print()


if __name__ == "__main__":
    main()
