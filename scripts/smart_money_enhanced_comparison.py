#!/usr/bin/env python3
"""
scripts/smart_money_enhanced_comparison.py — Enhanced S1 vs daily volume comparison

Improvements over smart_money_comparison.py:
  1. Stratified sample: CSI300/500/1000/创业板, 50 each, 200 total
  2. WINDOW & THRESH sensitivity scan
  3. Bootstrap CI for paired IC difference (vol_20 vs S1)
  4. Simple turnover analysis for top/bottom quantile portfolios
"""

import logging
import time

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import header
from analysis_v2.data.context import DataSourceContext

logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)


def info(m):
    print(f"  [INFO] {m}")


def warn(m):
    logger.warning(m)


def fail(m):
    print(f"  [FAIL] {m}")


def header_row(m):
    print(f"\n  {'─' * 70}\n  {m}\n  {'─' * 70}")


# --- CONFIG ---
N_PER_POOL = 50
HORIZONS = [5, 10, 20]
WINDOW_VALUES = [40, 80, 120, 160]
THRESH_VALUES = [0.1, 0.2, 0.3]
N_BOOTSTRAP = 5000
ALPHA = 0.05

# East money minute data date range (single call)
# We get ~6 months from one call: 2025-12-26 ~ 2026-07-06
MINUTE_CALL_DATE = "2025-06-01"  # ignored by akshare, returns latest N months

INDEX_POOLS = {
    "csi300": ("000300.SH", "沪深300"),
    "csi500": ("000905.SH", "中证500"),
    "csi1000": ("000852.SH", "中证1000"),
    "chinext": ("399006.SZ", "创业板指"),
}


def get_stratified_pools() -> dict[str, list[str]]:
    """Fetch index constituents, sample N_PER_POOL from each, return pool dict."""
    source = DataSourceContext.get_data_source()
    pools = {}
    for key, (idx_code, idx_name) in INDEX_POOLS.items():
        try:
            syms = source.get_index_components(idx_code, "2026-06-30")
            if not syms:
                warn(f"No components for {idx_code}")
                continue
            n = min(N_PER_POOL, len(syms))
            chosen = list(np.random.RandomState(42).choice(syms, size=n, replace=False))
            pools[key] = chosen
            info(f"  {key} ({idx_name}): {len(chosen)}/{len(syms)}")
        except Exception as e:
            warn(f"  {key}: {e}")
    return pools


def compute_s1_for_stock(symbol: str, verbose: bool = False) -> dict | None:
    """Compute S1 daily panel for one stock across all WINDOW/THRESH combos.
    Returns dict { (window, thresh): pd.Series(daily) } or None."""
    try:
        import time as _time

        _time.sleep(0.3)  # rate limit for akshare

        # Direct akshare call — skip DataSourceContext to avoid baostock timeout
        import akshare as ak

        code = symbol.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        prefix = "sh" if code.startswith("6") else "sz"
        tx_symbol = f"{prefix}{code}"
        raw = ak.stock_zh_a_minute(symbol=tx_symbol, period="15", adjust="")
        if raw is None or raw.empty or len(raw) < 50:
            return None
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
        # akshare returns object columns; convert to numeric
        for c in ["open", "high", "low", "close", "volume", "amount"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=["open", "close"])
        if len(d) < 50:
            return None
        d.index = pd.to_datetime(d["date"]) if "date" in d.columns else d.index

        avg_p = (d["open"] + d["high"] + d["low"] + d["close"]) / 4
        vol = d["volume"].values.astype(np.float64)
        avg_pv = avg_p.values
        n = len(d)

        results = {}
        for w in WINDOW_VALUES:
            if n <= w + 5:
                continue
            for t in THRESH_VALUES:
                q = np.full(n, np.nan)
                for j in range(w, n):
                    s_idx, e_idx = j - w, j
                    w_p, w_v = avg_pv[s_idx:e_idx], vol[s_idx:e_idx]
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
                results[(w, t)] = daily

        return results or None
    except Exception as e:
        if verbose:
            warn(f"{symbol}: {e}")
        return None


def load_daily_factors(
    pool: dict[str, list[str]], start_d: str, end_d: str
) -> dict[str, pd.DataFrame]:
    """Load vol_10, vol_20 from cache, subset to pool."""
    cache = FactorCache()
    daily: dict[str, pd.DataFrame] = {}
    for fname in ["vol_10", "vol_20"]:
        try:
            panel = cache.get(fname, start_d, end_d)
            if panel is not None and not panel.empty:
                all_syms = set()
                for syms in pool.values():
                    all_syms.update(syms)
                common = [c for c in panel.columns if c in all_syms]
                if common:
                    daily[fname] = panel[common]
                    info(f"  {fname}: {panel.shape} → {len(common)} symbols in pool")
        except Exception as e:
            warn(f"  {fname}: {e}")
    return daily


def compute_ic(
    eval_obj, panel: pd.DataFrame, close_panel: pd.DataFrame, h: int
) -> dict | None:
    """Cross-sectional IC for horizon h. Returns stats dict or None."""
    ret = close_panel.pct_change(h).shift(-h)
    common_dates = panel.index.intersection(ret.index)
    if len(common_dates) < 10:
        return None
    fp = panel.loc[common_dates]
    rp = ret.loc[common_dates]
    common_cols = fp.columns.intersection(rp.columns)
    if len(common_cols) < 5:
        return None
    fp = fp[common_cols]
    rp = rp[common_cols]
    ic_s = eval_obj.ic(fp, rp, min_stocks=10).dropna()
    if len(ic_s) < 5:
        return None
    return {
        "ic_mean": ic_s.mean(),
        "ic_std": ic_s.std(),
        "ic_ir": ic_s.mean() / ic_s.std() if ic_s.std() > 1e-8 else 0.0,
        "ic_pos": (ic_s > 0).mean(),
        "n_dates": len(ic_s),
        "n_stocks": fp.shape[1],
        "ic_series": ic_s,
    }


def bootstrap_diff(ic_a: pd.Series, ic_b: pd.Series, n_iter: int = N_BOOTSTRAP) -> dict:
    """Bootstrap CI for paired mean difference (ic_a - ic_b) from overlapping dates."""
    common = ic_a.index.intersection(ic_b.index)
    if len(common) < 10:
        return {
            "diff_mean": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value": np.nan,
        }
    a = ic_a.loc[common].values
    b = ic_b.loc[common].values
    diff = a - b
    diffs_boot = np.random.default_rng(42).choice(
        diff, size=(n_iter, len(diff)), replace=True
    )
    means = diffs_boot.mean(axis=1)
    return {
        "diff_mean": diff.mean(),
        "ci_lower": np.percentile(means, ALPHA / 2 * 100),
        "ci_upper": np.percentile(means, (1 - ALPHA / 2) * 100),
        "p_value": ((means <= 0).mean() if diff.mean() > 0 else (means >= 0).mean())
        * 2,
    }


def estimate_turnover(panel: pd.DataFrame, n_groups: int = 5) -> dict:
    """Estimate average churn of top/bottom quantile. Ranks each day, tracks membership change."""
    dates = panel.index.sort_values()
    if len(dates) < 20:
        return {
            "top_turnover": np.nan,
            "bottom_turnover": np.nan,
            "n_dates": len(dates),
        }

    top_turnovers = []
    bottom_turnovers = []
    last_top = None
    last_bottom = None

    for d in dates:
        row = panel.loc[d].dropna()
        if len(row) < 10:
            continue
        ranked = row.rank(pct=True)
        n_top = max(1, len(ranked) // n_groups)
        top_set = set(ranked.nlargest(n_top).index)
        bottom_set = set(ranked.nsmallest(n_top).index)

        if last_top is not None:
            churn_top = len(top_set - last_top) / len(top_set)
            churn_bottom = len(bottom_set - last_bottom) / len(bottom_set)
            top_turnovers.append(churn_top)
            bottom_turnovers.append(churn_bottom)
        last_top = top_set
        last_bottom = bottom_set

    return {
        "top_turnover": np.mean(top_turnovers) if top_turnovers else np.nan,
        "bottom_turnover": np.mean(bottom_turnovers) if bottom_turnovers else np.nan,
        "n_dates": len(top_turnovers) + 1,
    }


def load_market_and_compute(
    source,
    daily_dict,
    min_stocks,
    start_d,
    end_d,
    s1_panels,
    eval_obj,
    h_values,
    symbol_list,
):
    # load close panel
    cache = FactorCache()
    ohlcv = cache.load_market_panel(start_d, end_d)
    close_panel = ohlcv["close"]

    # subset close to our symbols
    all_syms = set(symbol_list)
    close_cols = [c for c in close_panel.columns if c in all_syms]
    close_sub = close_panel[close_cols]

    ics = {}

    # Daily factors
    for fname, panel in daily_dict.items():
        ics[fname] = {}
        for h in h_values:
            st = compute_ic(eval_obj, panel, close_sub, h)
            if st:
                ics[fname][h] = st
                info(
                    f"  {fname} h={h:2d}: IC={st['ic_mean']:+.4f} IR={st['ic_ir']:+.2f} pos={st['ic_pos']:.0%} n={st['n_dates']}"
                )

    # S1: best window per S1 at h=20
    s1_best_ic = {}
    for (w, t), panel in s1_panels.items():
        key = f"S1_w{w}_t{int(t * 100)}"
        s1_best_ic[key] = {}
        for h in h_values:
            st = compute_ic(eval_obj, panel, close_sub, h)
            if st:
                s1_best_ic[key][h] = st

    return ics, s1_best_ic, close_sub


def main():
    header(
        "Smart Money S1 Enhanced Comparison",
        "Stratified pools × WINDOW/THRESH sensitivity × bootstrap × turnover",
    )

    t_start = time.time()

    # --- Step 1: stratified pool ---
    header_row("Step 1: Building stratified stock pool")
    pools = get_stratified_pools()
    if not pools:
        fail("No pools available")
        return
    all_symbols = sum(pools.values(), [])
    info(f"  Total unique symbols: {len(set(all_symbols))}")

    # --- Step 2: S1 computation (serial — mini_racer not threadsafe) ---
    header_row("Step 2: Computing S1 (minute data, serial fetch)")
    s1_panels: dict[tuple, pd.DataFrame] = {}
    t0 = time.time()
    done = 0
    errors = 0
    for sym in all_symbols:
        done += 1
        try:
            res = compute_s1_for_stock(sym)
            if res:
                for (w, t), series in res.items():
                    key = (w, t)
                    if key not in s1_panels:
                        s1_panels[key] = {}
                    s1_panels[key][sym] = series
            else:
                errors += 1
        except Exception:
            errors += 1
        if done % 10 == 0 or done == len(all_symbols):
            elapsed = time.time() - t0
            info(
                f"  [{done}/{len(all_symbols)}] {elapsed:.0f}s elapsed, {errors} errors"
            )

    # Convert to DataFrames
    s1_dfs: dict[tuple, pd.DataFrame] = {}
    for key, sym_series in s1_panels.items():
        if not sym_series:
            continue
        df = pd.DataFrame(dict((sym, ser) for sym, ser in sym_series.items()))
        df.columns = [str(c).lower() for c in df.columns]
        s1_dfs[key] = df
        info(
            f"  S1 w={key[0]} t={key[1]:.1f}: panel {df.shape} [{df.index[0].date()} ~ {df.index[-1].date()}]"
        )

    if not s1_dfs:
        fail("S1 computation failed for all stocks")
        return

    # --- Step 3: Daily factors ---
    # Adjust start_d to 2026-01-01 (earliest daily factor available)
    common_start = min(df.index[0] for df in s1_dfs.values())
    common_end = max(df.index[-1] for df in s1_dfs.values())
    start_d = max("2026-01-01", str(common_start.date()))
    end_d = str(common_end.date())

    header_row("Step 3: Loading daily factors")
    daily_dict = load_daily_factors(pools, start_d, end_d)
    if not daily_dict:
        fail("No daily factors available")
        return

    # --- Step 4: IC evaluation ---
    header_row("Step 4: IC evaluation across all windows")
    eval_obj = FactorEval()
    ohlcv = FactorCache().load_market_panel(start_d, end_d)
    close_panel = ohlcv["close"]

    all_close_syms = set(close_panel.columns)
    pool_syms = [s for s in all_symbols if s in all_close_syms]
    close_sub = close_panel[[c for c in close_panel.columns if c in pool_syms]]
    info(
        f"  Close panel: {close_sub.shape} [{close_sub.index[0].date()} ~ {close_sub.index[-1].date()}]"
    )

    # Daily ICs
    daily_ics = {}
    for fname, panel in daily_dict.items():
        daily_ics[fname] = {}
        for h in HORIZONS:
            st = compute_ic(eval_obj, panel, close_sub, h)
            if st:
                daily_ics[fname][h] = st

    # S1 ICs
    s1_all_ics = {}
    for key, panel in s1_dfs.items():
        label = f"S1_w{key[0]}_t{int(key[1] * 100)}"
        s1_all_ics[label] = {}
        for h in HORIZONS:
            st = compute_ic(eval_obj, panel, close_sub, h)
            if st:
                s1_all_ics[label][h] = st

    # --- Step 5: Bootstrap CI: vol_20 vs best S1 at h=20 ---
    header_row("Step 5: Bootstrap CI — vol_20 vs best S1 (h=20)")

    # Find best S1 config at h=20
    best_s1_label = None
    best_s1_ic_abs = 0
    for label, ih in s1_all_ics.items():
        if 20 in ih:
            ic_abs = abs(ih[20]["ic_mean"])
            if ic_abs > best_s1_ic_abs:
                best_s1_ic_abs = ic_abs
                best_s1_label = label

    if best_s1_label and 20 in daily_ics.get("vol_20", {}):
        # Recompute IC series for bootstrap
        vol20_h20 = compute_ic(eval_obj, daily_dict["vol_20"], close_sub, 20)
        s1_h20 = s1_all_ics[best_s1_label][20]

        if vol20_h20 and s1_h20:
            boot = bootstrap_diff(s1_h20["ic_series"], vol20_h20["ic_series"])
            info(f"  Best S1: {best_s1_label} | vol_20: IC={vol20_h20['ic_mean']:+.4f}")
            info(
                f"  S1 − vol20 IC diff: {boot['diff_mean']:+.4f} "
                f"95%CI=[{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}] "
                f"p={boot['p_value']:.4f}"
            )
            print(f"\n  Bootstrap result (h=20, paired {N_BOOTSTRAP} resamples):")
            print(f"    vol_20 IC mean:         {vol20_h20['ic_mean']:+.4f}")
            print(f"    {best_s1_label} IC mean:      {s1_h20['ic_mean']:+.4f}")
            print(f"    Difference (S1−vol20):   {boot['diff_mean']:+.4f}")
            print(
                f"    95% CI:                 [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}]"
            )
            sig = boot["ci_lower"] > 0 or boot["ci_upper"] < 0
            print(
                f"    {'★ Significant' if sig and boot['p_value'] < ALPHA else 'Not significant'} "
                f"(p={boot['p_value']:.4f})"
            )

    # --- Step 6: Turnover ---
    header_row("Step 6: Turnover analysis")
    for fname, panel in daily_dict.items():
        to = estimate_turnover(panel, n_groups=5)
        if to and not np.isnan(to["top_turnover"]):
            info(
                f"  {fname}: top-bucket turnover {to['top_turnover']:.1%}/day, "
                f"bottom {to['bottom_turnover']:.1%}/day ({to['n_dates']} dates)"
            )

    # Best S1 turnover
    if best_s1_label and best_s1_label in s1_all_ics:
        key_parts = best_s1_label.replace("S1_w", "").split("_t")
        w, t = int(key_parts[0]), int(key_parts[1]) / 100
        s1_panel_best = s1_dfs.get((w, t))
        if s1_panel_best is not None:
            to = estimate_turnover(s1_panel_best, n_groups=5)
            if to and not np.isnan(to["top_turnover"]):
                info(
                    f"  {best_s1_label}: top-bucket turnover {to['top_turnover']:.1%}/day, "
                    f"bottom {to['bottom_turnover']:.1%}/day ({to['n_dates']} dates)"
                )

    # --- Step 7: Cross-sectional rank correlation ---
    header_row("Step 7: Cross-sectional rank correlation (S1 vs vol_20)")
    if best_s1_label and "vol_20" in daily_dict:
        key_parts = best_s1_label.replace("S1_w", "").split("_t")
        w, t = int(key_parts[0]), int(key_parts[1]) / 100
        s1_panel_best = s1_dfs.get((w, t))
        if s1_panel_best is not None:
            common_dates = s1_panel_best.index.intersection(daily_dict["vol_20"].index)
            rho_vals = []
            for d in common_dates:
                merged = pd.DataFrame(
                    {
                        "s1": s1_panel_best.loc[d],
                        "vol20": daily_dict["vol_20"].loc[d],
                    }
                ).dropna()
                if len(merged) >= 10:
                    rho_vals.append(
                        merged["s1"].corr(merged["vol20"], method="spearman")
                    )
            if rho_vals:
                m = np.mean(rho_vals)
                s = np.std(rho_vals)
                info(
                    f"  Rank corr({best_s1_label}, vol_20): mean={m:.3f} std={s:.3f} ({len(rho_vals)} dates)"
                )

    # --- Print Summary Table ---
    header_row("SUMMARY: Best IC at each horizon")

    print(
        f"\n{'Factor':>22} {'h':>3} {'IC_mean':>9} {'IC_IR':>9} {'Pos%':>7} {'Dates':>7} {'Stocks':>7}"
    )
    print(f"  {'─' * 64}")

    # Collect best for each horizon
    for h in HORIZONS:
        rows = []
        for label, ih in daily_ics.items():
            if h in ih:
                rows.append((label, ih[h]))
        for label, ih in s1_all_ics.items():
            if h in ih:
                rows.append((label, ih[h]))
        for name, r in sorted(rows, key=lambda x: -abs(x[1]["ic_mean"])):
            print(
                f"  {name:>22} {h:>3} {r['ic_mean']:>+9.4f} {r['ic_ir']:>+9.2f} {r['ic_pos']:>7.0%} {r['n_dates']:>7} {r['n_stocks']:>7}"
            )

    # --- Step 8: Sensitivity table ---
    header_row("S1 Sensitivity: IC(h=20) by WINDOW × THRESH")
    print(f"\n{'THRESH':>8}", end="")
    for w in WINDOW_VALUES:
        print(f"  {'W=' + str(w):>10}", end="")
    print()
    for t in THRESH_VALUES:
        print(f"  {t:>5.1f}  ", end="")
        for w in WINDOW_VALUES:
            label = f"S1_w{w}_t{int(t * 100)}"
            val = ""
            if label in s1_all_ics and 20 in s1_all_ics[label]:
                ic = s1_all_ics[label][20]["ic_mean"]
                ir = s1_all_ics[label][20]["ic_ir"]
                val = f"{ic:+.4f} ({ir:+.2f})"
            print(f"  {val:>10}", end="")
        print()

    # --- Bottom Line ---
    header_row("Bottom Line")

    vol20_h20 = daily_ics.get("vol_20", {}).get(20, {})
    vol10_h20 = daily_ics.get("vol_10", {}).get(20, {})

    print(
        f"\n  Sample: {len(set(all_symbols))} stocks ({len(pools)} pools, {N_PER_POOL}/pool)"
    )
    print(f"  Period: {common_start.date()} ~ {common_end.date()}")
    print(f"  Total time: {(time.time() - t_start) / 60:.1f} min")

    # Find best S1 at h=20
    best_s1 = None
    best_s1_ic = 0
    for label, ih in s1_all_ics.items():
        if 20 in ih:
            ic_abs = abs(ih[20]["ic_mean"])
            if ic_abs > best_s1_ic:
                best_s1_ic = ic_abs
                best_s1 = (label, ih[20])

    print(
        f"\n  Best daily vol_20@20: IC={vol20_h20.get('ic_mean', 'N/A'):+} IR={vol20_h20.get('ic_ir', 'N/A'):+}"
    )
    print(
        f"  Best daily vol_10@20: IC={vol10_h20.get('ic_mean', 'N/A'):+} IR={vol10_h20.get('ic_ir', 'N/A'):+}"
    )
    if best_s1:
        print(
            f"  Best S1 @20: {best_s1[0]} IC={best_s1[1]['ic_mean']:+.4f} IR={best_s1[1]['ic_ir']:+.2f}"
        )

    print(
        f"\n  Time cost: {(time.time() - t_start) / 60:.1f} min ({len(all_symbols)} stocks)"
    )
    print(f"  {'─' * 60}")
    print()


if __name__ == "__main__":
    main()
