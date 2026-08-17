#!/usr/bin/env python3
"""
Composite 5-Factor Strategy
Signals: volume_1m(低量) + cap_signal(低成交额) + lq_amihud(低流动性) + price_1m(短期动量) + SUE(盈利意外)

Reads market data + consolidated factors directly, builds composite z-score,
evaluates IC + long-short performance with walk-forward validation.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MARKET_DIR = ROOT / "data_cache/market_data/daily/stock_daily"
CONSOL_DIR = ROOT / "data_cache/factors/consolidated_full"
VALU_DIR = ROOT / "data_cache/market_data/daily/stock_valuation"
OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/composite_5factor"

DEFAULT_WEIGHTS = {
    "volume_1m": -1.0,
    "cap_signal": -1.0,
    "lq_amihud": 1.0,
    "price_1m": 1.0,
    "sue": 1.0,
}


def load_market_data(start, end):
    t0 = time.time()
    t1 = pd.Timestamp(start)
    t2 = pd.Timestamp(end)
    dates = sorted(MARKET_DIR.glob("date=*"))
    all_dfs = []
    fields = {"close", "volume", "amount"}
    for dp in dates:
        dt_str = dp.name.replace("date=", "")
        dt = pd.Timestamp(dt_str)
        if dt < t1 or dt > t2:
            continue
        f = dp / "data.parquet"
        if not f.exists():
            continue
        try:
            df = pd.read_parquet(f, columns=["symbol", "close", "volume", "amount"])
        except Exception:
            continue
        df["date"] = dt_str
        all_dfs.append(df)
    if not all_dfs:
        raise ValueError(f"No market data found for {start}..{end}")
    full = pd.concat(all_dfs, ignore_index=True)
    full["symbol"] = full["symbol"].str.strip().str.lower()
    print(
        f"  Market data: {len(full):,} rows, {full['date'].nunique()} dates, {full['symbol'].nunique()} symbols ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return full


def load_consolidated(factor_names, start, end):
    """Load factors from consolidated_full/{year}/ parquet files.
    Handles per-file schema differences (not all columns exist in all years/dates).
    """
    import pyarrow.parquet as pq

    t0 = time.time()
    t1, t2 = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for yr_dir in sorted(CONSOL_DIR.iterdir()):
        if not yr_dir.is_dir():
            continue
        try:
            int(yr_dir.name)
        except ValueError:
            continue
        for fp in sorted(yr_dir.glob("*.parquet")):
            try:
                dt = pd.Timestamp(fp.stem)
            except Exception:
                continue
            if dt < t1 or dt > t2:
                continue
            # Check which requested columns exist in this file
            try:
                file_cols = pq.read_schema(fp).names
            except Exception:
                continue
            available = [c for c in factor_names if c in file_cols]
            if not available:
                continue
            try:
                df = pd.read_parquet(fp, columns=["symbol", *available])
            except Exception:
                continue
            df["date"] = fp.stem
            rows.append(df)
    if not rows:
        print(
            f"  WARNING: No consolidated data for {factor_names} in {start}..{end}",
            file=sys.stderr,
        )
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    result["symbol"] = result["symbol"].str.strip().str.lower()
    print(
        f"  Consolidated: {len(result):,} rows, {result['date'].nunique()} dates ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return result


def load_valuation(start, end):
    """Load market cap data."""
    t0 = time.time()
    t1, t2 = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for dp in sorted(VALU_DIR.glob("date=*")):
        dt_str = dp.name.replace("date=", "")
        dt = pd.Timestamp(dt_str)
        if dt < t1 or dt > t2:
            continue
        f = dp / "data.parquet"
        if not f.exists():
            continue
        try:
            df = pd.read_parquet(
                f,
                columns=[
                    "symbol",
                    "circulating_market_cap",
                    "market_cap",
                    "turnover_ratio",
                ],
            )
        except Exception:
            continue
        df["date"] = dt_str
        rows.append(df)
    if not rows:
        print(f"  WARNING: No valuation data for {start}..{end}", file=sys.stderr)
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    result["symbol"] = result["symbol"].str.strip().str.lower()
    print(
        f"  Valuation: {len(result):,} rows, {result['date'].nunique()} dates ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return result


def cross_sectional_rank(series):
    """Cross-sectional rank normalization → [0, 1]."""
    s = series.dropna()
    if len(s) < 5:
        return series * np.nan
    ranks = s.rank(pct=True)
    result = pd.Series(np.nan, index=series.index)
    result.loc[ranks.index] = ranks
    return result


def cross_sectional_zscore(series):
    """Cross-sectional z-score (neutral scale)."""
    s = series.dropna()
    if len(s) < 5:
        return series * np.nan
    z = (s - s.mean()) / (s.std() + 1e-10)
    r = pd.Series(np.nan, index=series.index)
    r.loc[z.index] = z
    return r.clip(-5, 5)  # clip extremes


# ── Alternative cleaner approach ──────────────────────────────────────────


def build_date_panel(market_df, valu_df, consol_df, fac_names, lookback=21):
    """Build date-by-date panel using vectorized operations."""
    t0 = time.time()
    df = market_df.copy()
    df["symbol"] = df["symbol"].str.strip().str.lower()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Rolling volume mean (1m avg)
    df["vol_1m"] = df.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(window=lookback, min_periods=5).mean()
    )

    # 1m momentum: close / close_21d_ago - 1
    df["close_lag"] = df.groupby("symbol")["close"].shift(lookback)
    df["price_1m"] = df["close"] / df["close_lag"] - 1

    # Amihud illiquidity
    df["daily_ret"] = df.groupby("symbol")["close"].pct_change().fillna(0)
    df["daily_illiq"] = df["daily_ret"].abs() / (df["amount"] + 1e-10)
    df["lq_amihud_raw"] = df.groupby("symbol")["daily_illiq"].transform(
        lambda x: x.rolling(window=lookback, min_periods=5).median()
    )

    # Merge valuation (market cap)
    if not valu_df.empty:
        vdf = valu_df.copy()
        vdf["symbol"] = vdf["symbol"].str.strip().str.lower()
        vdf = vdf[["date", "symbol", "circulating_market_cap"]].dropna()
        vdf = vdf.drop_duplicates(subset=["date", "symbol"])
        df = df.merge(vdf, on=["date", "symbol"], how="left")
    df["cap_signal_raw"] = df["circulating_market_cap"].ffill()

    # Merge consolidated factors (sue, yoy_eps, liquidity_amihud)
    if not consol_df.empty:
        cdf = consol_df.copy()
        cdf["symbol"] = cdf["symbol"].str.strip().str.lower()
        merge_cols = ["date", "symbol"]
        for f in ["sue", "yoy_eps", "liquidity_amihud"]:
            if f in cdf.columns:
                merge_cols.append(f)
        cdf = cdf[merge_cols].dropna(
            how="all", subset=[c for c in merge_cols if c not in ("date", "symbol")]
        )
        cdf = cdf.drop_duplicates(subset=["date", "symbol"])
        df = df.merge(cdf, on=["date", "symbol"], how="left")

    # Combined SUE (prefer sue, fallback yoy_eps)
    if "sue" in df.columns and "yoy_eps" in df.columns:
        df["sue_final"] = df["sue"].fillna(df["yoy_eps"])
    elif "sue" in df.columns:
        df["sue_final"] = df["sue"]
    elif "yoy_eps" in df.columns:
        df["sue_final"] = df["yoy_eps"]
    else:
        df["sue_final"] = float("nan")

    # Cross-sectional rank each date
    dates = sorted(df["date"].unique())
    panels = {}
    valid_count = 0

    for dt in dates:
        day = df[df["date"] == dt]
        if len(day) < 50:
            continue
        day = day.set_index("symbol")

        def cs_rank(s, sign=1.0):
            clean = s.dropna()
            if len(clean) < 20:
                return pd.Series(dtype=float)
            r = clean.rank(pct=True)
            return (1.0 - r) if sign < 0 else r

        signals = {}
        vol_r = cs_rank(day["vol_1m"], sign=-1.0)
        if not vol_r.empty:
            signals["volume_1m"] = vol_r
        cap_r = cs_rank(day["cap_signal_raw"], sign=-1.0)
        if not cap_r.empty:
            signals["cap_signal"] = cap_r

        if (
            "liquidity_amihud" in day.columns
            and day["liquidity_amihud"].notna().sum() > 20
        ):
            amih_r = cs_rank(day["liquidity_amihud"], sign=1.0)
        else:
            amih_r = cs_rank(day["lq_amihud_raw"], sign=1.0)
        if not amih_r.empty:
            signals["lq_amihud"] = amih_r

        mom_r = cs_rank(day["price_1m"], sign=1.0)
        if not mom_r.empty:
            signals["price_1m"] = mom_r
        sue_r = cs_rank(
            day["sue_final"].replace([float("inf"), -float("inf")], float("nan")),
            sign=1.0,
        )
        if not sue_r.empty:
            signals["sue"] = sue_r

        # Composite: equal-weight
        all_syms = set()
        for s in signals.values():
            all_syms.update(s.index)
        composite = {}
        for sym in all_syms:
            vals = [s.get(sym) for s in signals.values()]
            vals = [
                v
                for v in vals
                if v is not None and not (isinstance(v, float) and np.isnan(v))
            ]
            if len(vals) >= 2:
                composite[sym] = float(np.mean(vals))

        if composite:
            panel_data = {"composite": pd.Series(composite)}
            for name, s in signals.items():
                panel_data[name] = s
            panels[dt] = pd.DataFrame(panel_data)
            valid_count += 1

    print(
        f"  Built panels: {valid_count} dates ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return panels


def compute_returns(market_df):
    """Build forward returns panel from close prices."""
    # Reshape to symbol × date matrix
    pivot = market_df.pivot_table(index="symbol", columns="date", values="close")
    pivot = pivot.sort_index(axis=1)
    return pivot.pct_change(axis=1).shift(-1, axis=1) * 100  # forward returns in %


def evaluate_composite(panels, fwd_ret):
    """Evaluate composite signal: IC, long-short returns, Sharpe."""
    dates = sorted(panels.keys())
    ic_list = []
    ls_list = []
    ls_detail = []

    for _i, dt in enumerate(dates):
        if dt not in panels:
            continue
        panel = panels[dt]
        if "composite" not in panel.columns:
            continue
        signal = panel["composite"].dropna()
        if len(signal) < 20:
            continue

        # fwd_ret[dt] = forward return from dt to next trading day
        if dt not in fwd_ret.columns:
            continue

        common = signal.index.intersection(fwd_ret.index)
        sig = signal[common]
        ret = fwd_ret.loc[common, dt].dropna()
        common2 = sig.index.intersection(ret.index)
        if len(common2) < 20:
            continue

        sig_use = sig[common2]
        ret_use = ret[common2]

        # IC
        ic_val = sig_use.corr(ret_use, method="spearman")
        if pd.notna(ic_val):
            ic_list.append(ic_val)

        # Long-short
        n_ls = max(1, len(sig_use) // 20)  # Top/bottom 5%
        top = sig_use.nlargest(n_ls).index
        bottom = sig_use.nsmallest(n_ls).index
        ls_ret = float(ret_use[top].mean() - ret_use[bottom].mean())
        ls_list.append(ls_ret)
        ls_detail.append(
            {
                "date": dt,
                "ic": ic_val if pd.notna(ic_val) else 0,
                "ls_ret": ls_ret,
                "n_stocks": len(sig_use),
            }
        )

    if not ic_list:
        return {"error": "No valid IC dates"}

    ic_arr = np.array(ic_list)
    ls_arr = np.array(ls_list)

    return {
        "n_dates": len(ic_list),
        "mean_ic": float(np.mean(ic_arr)),
        "ic_std": float(np.std(ic_arr)),
        "ir": float(np.mean(ic_arr) / (np.std(ic_arr) + 1e-10) * np.sqrt(252)),
        "ic_pos_pct": float((ic_arr > 0).mean()),
        "mean_ls": float(np.mean(ls_arr)),
        "ls_std": float(np.std(ls_arr)),
        "ls_sharpe": float(np.mean(ls_arr) / (np.std(ls_arr) + 1e-10) * np.sqrt(252)),
        "ls_cum": float(np.sum(ls_arr)),
        "ls_win_rate": float((ls_arr > 0).mean()),
        "daily_detail": ls_detail,
    }



def compute_daily_signal_ics(panels, fwd_ret):
    """
    Compute per-date per-signal IC values.

    Returns: dict of {signal_name: {date_str: ic_value}}
    IC at date dt = spearman_corr(signal(dt), forward_return(dt → dt+1))
    """
    signal_names = ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"]
    daily_ics = {s: {} for s in signal_names}

    for dt in sorted(panels.keys()):
        if dt not in fwd_ret.columns:
            continue
        panel = panels[dt]

        for signal in signal_names:
            if signal not in panel.columns:
                continue
            s = panel[signal].dropna()
            if len(s) < 20:
                continue
            common = s.index.intersection(fwd_ret.index)
            sig = s[common]
            ret = fwd_ret.loc[common, dt].dropna()
            common2 = sig.index.intersection(ret.index)
            if len(common2) < 20:
                continue
            ic_val = sig[common2].corr(ret[common2], method="spearman")
            if pd.notna(ic_val):
                daily_ics[signal][dt] = ic_val

    return daily_ics


def build_ic_dynamic_composite(panels, daily_ics, ic_window=40):
    """
    Build IC-weighted dynamic composite from individual signals.

    For each date t:
    1. Compute trailing IC for each signal using IC values from dates before t
    2. Direction = sign(trailing_IC)   — adapts to regime changes
    3. Weight = abs(trailing_IC)       — stronger signals get more weight
    4. Composite = weighted sum of direction × signal rank

    No look-ahead: trailing IC at date t uses only IC data from dates < t.
    """
    signal_names = ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"]
    dates = sorted(panels.keys())
    dynamic_panels = {}

    for dt in dates:
        if dt not in panels:
            continue

        # Compute trailing IC for each signal using only PRIOR dates (no look-ahead)
        signal_weight = {}
        signal_dir = {}

        for signal in signal_names:
            ic_map = daily_ics.get(signal, {})
            prior_dates = [d for d in ic_map if d < dt]
            if len(prior_dates) >= 10:
                recent = (
                    prior_dates[-ic_window:]
                    if len(prior_dates) > ic_window
                    else prior_dates
                )
                vals = [ic_map[d] for d in recent]
                vals = [v for v in vals if pd.notna(v)]
                if len(vals) >= 10:
                    mean_ic = float(np.mean(vals))
                    signal_dir[signal] = 1.0 if mean_ic >= 0 else -1.0
                    signal_weight[signal] = abs(mean_ic)
                else:
                    signal_dir[signal] = 1.0
                    signal_weight[signal] = 0.0
            else:
                signal_dir[signal] = 1.0
                signal_weight[signal] = 0.0

        total_weight = sum(signal_weight.values())
        if total_weight < 1e-6:
            continue

        norm_w = {s: w / total_weight for s, w in signal_weight.items() if w > 0}

        panel = panels[dt]
        all_syms = set()
        for signal in signal_names:
            if signal in panel.columns and signal_weight.get(signal, 0) > 0:
                all_syms.update(panel[signal].dropna().index)

        if not all_syms:
            continue

        composite = {}
        for sym in all_syms:
            weighted_sum = 0.0
            w_sum = 0.0
            for signal in signal_names:
                w = norm_w.get(signal, 0)
                if w <= 0 or signal not in panel.columns:
                    continue
                if sym in panel[signal].index:
                    val = panel[signal].loc[sym]
                    if pd.notna(val):
                        weighted_sum += signal_dir[signal] * w * val
                        w_sum += w
            if w_sum > 0:
                composite[sym] = weighted_sum / w_sum

        if composite:
            dynamic_panels[dt] = pd.DataFrame({"composite": pd.Series(composite)})

    return dynamic_panels


def build_signal_selection_composite(panels, selected_signals):
    """
    Build equal-weight composite from a selected subset of signals.
    Useful for dropping anti-signals (e.g., exclude price_1m when IC is negative).
    """
    dates = sorted(panels.keys())
    sel_panels = {}

    for dt in dates:
        if dt not in panels:
            continue
        panel = panels[dt]

        all_syms = set()
        sig_data = {}
        for sig in selected_signals:
            if sig in panel.columns:
                s = panel[sig].dropna()
                if len(s) > 20:
                    sig_data[sig] = s
                    all_syms.update(s.index)

        if not all_syms or len(sig_data) < 1:
            continue

        composite = {}
        for sym in all_syms:
            vals = []
            for sig, s in sig_data.items():
                if sym in s.index:
                    v = s[sym]
                    if pd.notna(v):
                        vals.append(v)
            if len(vals) >= 1:
                composite[sym] = float(np.mean(vals))

        if composite:
            sel_panels[dt] = pd.DataFrame({"composite": pd.Series(composite)})

    return sel_panels


def compute_individual_ics(panels, fwd_ret):
    """Compute IC for each component signal."""
    components = ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"]
    dates = sorted(panels.keys())
    results = {}

    for comp in components:
        ics = []
        for dt in dates:
            if dt not in panels:
                continue
            panel = panels[dt]
            if comp not in panel.columns:
                continue
            signal = panel[comp].dropna()
            if len(signal) < 20:
                continue

            if dt not in fwd_ret.columns:
                continue

            common = signal.index.intersection(fwd_ret.index)
            sig = signal[common]
            ret = fwd_ret.loc[common, dt].dropna()
            common2 = sig.index.intersection(ret.index)
            if len(common2) < 20:
                continue

            ic_val = sig[common2].corr(ret[common2], method="spearman")
            if pd.notna(ic_val):
                ics.append(ic_val)

        if ics:
            ic_arr = np.array(ics)
            results[comp] = {
                "n_dates": len(ics),
                "mean_ic": float(np.mean(ic_arr)),
                "ic_std": float(np.std(ic_arr)),
                "ir": float(np.mean(ic_arr) / (np.std(ic_arr) + 1e-10) * np.sqrt(252)),
                "ic_pos_pct": float((ic_arr > 0).mean()),
            }

    return results


def main():
    _t0 = time.time()
    parser = argparse.ArgumentParser(description="Composite 5-Factor Strategy")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument(
        "--lookback", type=int, default=21, help="lookback window for 1m signals"
    )
    parser.add_argument(
        "--ic-window",
        type=int,
        default=40,
        help="trailing window for IC-dynamic weighting",
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    OUTPUT = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70, file=sys.stderr)
    print("  Composite 5-Factor Strategy", file=sys.stderr)
    print(
        "  Signals: volume_1m + cap_signal + lq_amihud + price_1m + SUE",
        file=sys.stderr,
    )
    print(f"  Period: {args.start} -> {args.end}", file=sys.stderr)
    print(f"  Lookback: {args.lookback}d", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    # Load data
    print("\n[1/4] Loading data...", file=sys.stderr)
    market_df = load_market_data(args.start, args.end)
    valu_df = load_valuation(args.start, args.end)
    consol_df = load_consolidated(
        ["sue", "yoy_eps", "liquidity_amihud"], args.start, args.end
    )

    # Build signals
    print("\n[2/4] Computing signals...", file=sys.stderr)
    panels = build_date_panel(market_df, valu_df, consol_df, args.lookback)

    if not panels:
        print("ERROR: No panels built - check data availability", file=sys.stderr)
        sys.exit(1)

    # Forward returns
    print("\n[3/4] Computing returns and evaluating...", file=sys.stderr)
    fwd_ret = compute_returns(market_df)

    # ============================================================
    # Phase 1: Equal-weight composite (baseline)
    # ============================================================
    print("\n  --- Equal-weight baseline ---", file=sys.stderr)
    eq_results = evaluate_composite(panels, fwd_ret)
    ind_ics = compute_individual_ics(panels, fwd_ret)

    if "error" in eq_results:
        print(f"ERROR (equal-weight): {eq_results['error']}", file=sys.stderr)
        sys.exit(1)

    print(
        f"  Equal-weight: IC={eq_results['mean_ic']:.4f}  IR={eq_results['ir']:.2f}  LS Sharpe={eq_results['ls_sharpe']:.2f}  Cum={eq_results['ls_cum']:.1f}%",
        file=sys.stderr,
    )

    # Individual ICs
    print("\n  -- Individual Component ICs --", file=sys.stderr)
    for comp, res in sorted(ind_ics.items()):
        print(
            f"  {comp:15s}  IC={res['mean_ic']:.4f}  IR={res['ir']:.2f}  Pos={res['ic_pos_pct']:.0%}  N={res['n_dates']}",
            file=sys.stderr,
        )

    # ============================================================
    # Phase 2: Compute daily signal ICs for dynamic weighting
    # ============================================================
    print(
        "\n  --- Computing daily signal ICs for dynamic weighting...", file=sys.stderr
    )
    daily_ics = compute_daily_signal_ics(panels, fwd_ret)

    # Show trailing IC stats
    print("  Trailing IC summary (full period):", file=sys.stderr)
    for sig, ic_map in sorted(daily_ics.items()):
        vals = [v for v in ic_map.values() if pd.notna(v)]
        if vals:
            print(
                f"    {sig:15s}  mean_IC={np.mean(vals):+.4f}  std={np.std(vals):.4f}  n={len(vals)}",
                file=sys.stderr,
            )

    # ============================================================
    # Phase 3: Try multiple strategies
    # ============================================================
    print("\n  --- Dynamic weighting strategies ---", file=sys.stderr)

    strategies = {}

    # Strategy A: IC-dynamic with default window
    ic_window = args.ic_window
    dyn_panels = build_ic_dynamic_composite(panels, daily_ics, ic_window)
    if dyn_panels:
        dyn_result = evaluate_composite(dyn_panels, fwd_ret)
        if "error" not in dyn_result:
            strategies[f"IC-dynamic ({ic_window}d)"] = dyn_result
            print(
                f"  IC-dynamic ({ic_window}d): IC={dyn_result['mean_ic']:.4f}  IR={dyn_result['ir']:.2f}  LS Sharpe={dyn_result['ls_sharpe']:.2f}  Cum={dyn_result['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # Strategy B: IC-dynamic with other windows
    for w in [20, 60]:
        if w == ic_window:
            continue
        dp = build_ic_dynamic_composite(panels, daily_ics, w)
        if dp:
            dr = evaluate_composite(dp, fwd_ret)
            if "error" not in dr:
                strategies[f"IC-dynamic ({w}d)"] = dr
                print(
                    f"  IC-dynamic ({w}d):   IC={dr['mean_ic']:.4f}  IR={dr['ir']:.2f}  LS Sharpe={dr['ls_sharpe']:.2f}  Cum={dr['ls_cum']:.1f}%",
                    file=sys.stderr,
                )

    # Strategy C: Signal selection (drop anti-signals)
    selected = ["volume_1m", "lq_amihud", "sue"]
    sel_panels = build_signal_selection_composite(panels, selected)
    if sel_panels:
        sel_result = evaluate_composite(sel_panels, fwd_ret)
        if "error" not in sel_result:
            strategies["Signal selection"] = sel_result
            print(
                f"  Signal selection:   IC={sel_result['mean_ic']:.4f}  IR={sel_result['ir']:.2f}  LS Sharpe={sel_result['ls_sharpe']:.2f}  Cum={sel_result['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # Strategy D: IC-dynamic wide window
    dp120 = build_ic_dynamic_composite(panels, daily_ics, 120)
    if dp120:
        dr120 = evaluate_composite(dp120, fwd_ret)
        if "error" not in dr120:
            strategies["IC-dynamic (120d)"] = dr120
            print(
                f"  IC-dynamic (120d):  IC={dr120['mean_ic']:.4f}  IR={dr120['ir']:.2f}  LS Sharpe={dr120['ls_sharpe']:.2f}  Cum={dr120['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # Pick the best strategy
    best_name = "Equal-weight"
    best_result = eq_results
    all_strategies = {"Equal-weight": eq_results}
    all_strategies.update(strategies)

    best_sharpe = eq_results["ls_sharpe"]
    for name, result in strategies.items():
        if result["ls_sharpe"] > best_sharpe:
            best_sharpe = result["ls_sharpe"]
            best_name = name
            best_result = result

    print(f"\n  >> Best strategy: {best_name}", file=sys.stderr)
    print(
        f"     IC={best_result['mean_ic']:.4f}  IR={best_result['ir']:.2f}  LS Sharpe={best_result['ls_sharpe']:.2f}  Cum={best_result['ls_cum']:.1f}%",
        file=sys.stderr,
    )

    # ============================================================
    # Phase 4: Walk-forward validation
    # ============================================================
    print("\n[4/4] Walk-forward validation...", file=sys.stderr)
    all_dates = sorted(panels.keys())
    total_dates = len(all_dates)

    wf_results_eq = []
    wf_results_best = []

    if total_dates >= 126:
        n_folds = 3
        fold_size = total_dates // n_folds

        for fold in range(n_folds - 1):
            val_start = (fold + 1) * fold_size
            val_end = (fold + 2) * fold_size if fold < n_folds - 2 else total_dates
            val_dates_set = set(all_dates[val_start:val_end])

            # For the best strategy, build dynamic on training data only
            if best_name != "Equal-weight":
                # Use only ICs from training dates
                train_panels = {
                    d: panels[d] for d in all_dates[:val_start] if d in panels
                }
                train_fwd = fwd_ret  # Need to restrict fwd_ret to training period too
                train_ics = compute_daily_signal_ics(train_panels, fwd_ret)
                val_panel_subset = {d: panels[d] for d in val_dates_set if d in panels}
                best_val = build_ic_dynamic_composite(
                    val_panel_subset, train_ics, ic_window
                )
                if best_val:
                    bv = evaluate_composite(best_val, fwd_ret)
                    if "error" not in bv:
                        wf_results_best.append(
                            {
                                "fold": fold + 1,
                                "val_dates": f"{all_dates[val_start]}..{all_dates[val_end - 1]}",
                                "mean_ic": bv["mean_ic"],
                                "ir": bv["ir"],
                                "ls_sharpe": bv["ls_sharpe"],
                                "ls_cum": bv["ls_cum"],
                                "n_dates": bv["n_dates"],
                            }
                        )

            # Equal-weight validation
            val_eq = {d: panels[d] for d in val_dates_set if d in panels}
            if val_eq:
                ev = evaluate_composite(val_eq, fwd_ret)
                if "error" not in ev:
                    wf_results_eq.append(
                        {
                            "fold": fold + 1,
                            "val_dates": f"{all_dates[val_start]}..{all_dates[val_end - 1]}",
                            "mean_ic": ev["mean_ic"],
                            "ir": ev["ir"],
                            "ls_sharpe": ev["ls_sharpe"],
                            "ls_cum": ev["ls_cum"],
                            "n_dates": ev["n_dates"],
                        }
                    )

        # Print WF results
        for label, wf_res in [
            ("Equal-weight", wf_results_eq),
            (best_name, wf_results_best),
        ]:
            if wf_res:
                print(f"  {label} walk-forward:", file=sys.stderr)
                for wr in wf_res:
                    print(
                        f"    Fold {wr['fold']}: IC={wr['mean_ic']:.4f} IR={wr['ir']:.2f} LS_Sharpe={wr['ls_sharpe']:.2f} Cum={wr['ls_cum']:.1f}% N={wr['n_dates']}",
                        file=sys.stderr,
                    )
                if len(wf_res) > 1:
                    av_ic = float(np.mean([w["mean_ic"] for w in wf_res]))
                    av_ir = float(np.mean([w["ir"] for w in wf_res]))
                    av_sh = float(np.mean([w["ls_sharpe"] for w in wf_res]))
                    print(
                        f"    AVG: IC={av_ic:.4f} IR={av_ir:.2f} LS_Sharpe={av_sh:.2f}",
                        file=sys.stderr,
                    )
    else:
        print(
            f"  Not enough dates for walk-forward (need 126, have {total_dates})",
            file=sys.stderr,
        )

    # ============================================================
    # Phase 5: Save report + results
    # ============================================================
    OUTPUT_dir = OUTPUT
    report_path = OUTPUT_dir / "report.md"
    with open(report_path, "w") as f:
        f.write("# Composite 5-Factor Strategy Report\n\n")
        f.write(f"**Period**: {args.start} -> {args.end}\n")
        f.write(f"**Lookback**: {args.lookback}d\n\n")

        f.write("## Signals\n\n")
        f.write("| Signal | Direction | Description |\n")
        f.write("|--------|-----------|-------------|\n")
        f.write("| volume_1m | Low -> High | Low volume (neglected stocks) |\n")
        f.write("| cap_signal | Low -> High | Low market cap / trading value |\n")
        f.write("| lq_amihud | High -> High | Amihud illiquidity premium |\n")
        f.write("| price_1m | High -> High | Short-term price momentum |\n")
        f.write("| SUE / yoy_eps | High -> High | Earnings surprise |\n\n")

        f.write("## Strategy Comparison\n\n")
        f.write("| Strategy | IC | IR | LS Sharpe | Cum % |\n")
        f.write("|----------|-----|-----|-----------|-------|\n")
        for name, result in sorted(all_strategies.items()):
            marker = " **<< BEST**" if name == best_name else ""
            f.write(
                f"| {name}{marker} | {result['mean_ic']:.4f} | {result['ir']:.2f} | {result['ls_sharpe']:.2f} | {result['ls_cum']:.1f} |\n"
            )

        f.write("\n## Individual Component IC\n\n")
        f.write("| Component | Mean IC | IR | Pos% | N |\n")
        f.write("|-----------|---------|-----|------|---|\n")
        for comp, res in sorted(ind_ics.items()):
            f.write(
                f"| {comp} | {res['mean_ic']:.4f} | {res['ir']:.2f} | {res['ic_pos_pct']:.0%} | {res['n_dates']} |\n"
            )

        f.write("\n## Trailing IC Statistics\n\n")
        f.write("| Signal | Mean IC | Std IC | N Dates |\n")
        f.write("|--------|---------|--------|---------|\n")
        for sig, ic_map in sorted(daily_ics.items()):
            vals = [v for v in ic_map.values() if pd.notna(v)]
            if vals:
                f.write(
                    f"| {sig} | {np.mean(vals):+.4f} | {np.std(vals):.4f} | {len(vals)} |\n"
                )

        if wf_results_eq or wf_results_best:
            f.write("\n## Walk-Forward Validation\n\n")
            for label, wf_res in [
                ("Equal-weight", wf_results_eq),
                (best_name, wf_results_best),
            ]:
                if wf_res:
                    f.write(f"### {label}\n\n")
                    f.write("| Fold | IC | IR | LS Sharpe | Cum | N |\n")
                    f.write("|------|-----|-----|-----------|-----|---|\n")
                    for wr in wf_res:
                        f.write(
                            f"| {wr['fold']} | {wr['mean_ic']:.4f} | {wr['ir']:.2f} | {wr['ls_sharpe']:.2f} | {wr['ls_cum']:.1f}% | {wr['n_dates']} |\n"
                        )
                    if len(wf_res) > 1:
                        f.write(
                            f"| **AVG** | **{np.mean([w['mean_ic'] for w in wf_res]):.4f}** | **{np.mean([w['ir'] for w in wf_res]):.2f}** | **{np.mean([w['ls_sharpe'] for w in wf_res]):.2f}** | |\n"
                        )

    print(f"\n  Report saved: {report_path}", file=sys.stderr)

    # Build final output
    output = {
        "strategy": "composite_5factor",
        "signals": ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"],
        "period": {"start": args.start, "end": args.end},
        "equal_weight": eq_results,
        "individual_ics": ind_ics,
        "strategies": {name: result for name, result in all_strategies.items()},
        "best_strategy": best_name,
        "walk_forward": {"equal_weight": wf_results_eq, "best": wf_results_best},
        "parameters": {"lookback": args.lookback, "ic_window": ic_window},
    }

    with open(OUTPUT_dir / "results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"  Results saved: {OUTPUT_dir / 'results.json'}", file=sys.stderr)
    elapsed = time.time() - _t0
    print(f"  Total time: {elapsed:.1f}s", file=sys.stderr)

    # Print JSON to stdout for machine reading
    print(json.dumps({"status": "ok", "results": output}))


if __name__ == "__main__":
    main()
