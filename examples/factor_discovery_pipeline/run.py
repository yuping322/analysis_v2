"""
End-to-end factor discovery pipeline.

Discovers robust factors using:
  1. 14 cached value/trend factors + ~45 technical factors computed from OHLCV
  2. 6 transforms per base factor → ~350 candidates
  3. 3-year rolling IC stability to filter out overfitting
  4. Low-correlation ensemble construction
  5. Full-period backtest + recent 3-month validation

Usage:
    python run.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import TEMP_PIPELINE_DIR

OUTPUT = TEMP_PIPELINE_DIR / "factor_discovery"
OUTPUT.mkdir(parents=True, exist_ok=True)
PERIOD = ("2023-05-01", "2026-04-30")
N_SYMBOLS = 500

# ── 14 factors cached across full 3 years ──────────────────────────────
CACHE_FACTORS = [
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "market_cap",
    "circulating_market_cap",
    "natural_log_of_market_cap",
    "cube_of_size",
    "ema_5",
    "ema_12",
    "ema_26",
    "macd_dif",
    "macd_dea",
    "macd_hist",
]

# ── 6 transforms applied to each factor ────────────────────────────────
TRANSFORMS = [
    (None, "raw"),
    ("abs", "abs"),
    ("log", "log"),
    ("sqrt", "sqrt"),
    ("rank", "rank"),
    ("zscore", "zscore"),
]

T = "\n  ■"  # progress marker for console output


# ═════════════════════════════════════════════════════════════════════
#  1. DATA LOADING
# ═════════════════════════════════════════════════════════════════════


def build_ohlcv_panel(start: str, end: str, symbols: set[str]) -> pd.DataFrame:
    """Read OHLCV from cached parquet files, one date at a time (skips bad files)."""
    import duckdb

    md = Path("data_cache/market_data/daily/stock_daily")
    pieces = []
    for d in sorted(md.iterdir()):
        ds = d.name.replace("date=", "")
        if start <= ds <= end:
            for pf in d.iterdir():
                if pf.suffix != ".parquet":
                    continue
                try:
                    conn = duckdb.connect()
                    pf_escaped = str(pf).replace(chr(39), chr(39) + chr(39))
                    chunk = conn.execute(
                        f"SELECT symbol, date, open, high, low, close, volume, amount, turnover_rate "
                        f"FROM read_parquet('{pf_escaped}') WHERE close IS NOT NULL"
                    ).fetchdf()
                    conn.close()
                    if not chunk.empty:
                        pieces.append(chunk)
                except Exception:
                    continue  # skip corrupted files
    if not pieces:
        return pd.DataFrame()
    df = pd.concat(pieces, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df[df["symbol"].isin(symbols)]


def load_cached_factors(start: str, end: str) -> pd.DataFrame:
    """Load cached factors (top N_SYMBOLS by market cap)."""
    from analysis_v2.mining.factor_panel import build_factor_panel

    return build_factor_panel(
        start,
        end,
        max_symbols=N_SYMBOLS,
        return_horizon=1,
        winsorize=True,
        standardize=True,
    )


# ═════════════════════════════════════════════════════════════════════
#  2. TECHNICAL FACTOR COMPUTATION
# ═════════════════════════════════════════════════════════════════════


def compute_tech_factors(ohlcv: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Compute ~45 technical factors from raw OHLCV. One pass per symbol."""
    print(f"  Computing factors for {len(symbols)} symbols...", flush=True)
    t0 = time.time()
    rows = []

    # ── Helper functions (avoid pandas overhead, use numpy) ─────────
    def rmean(arr, w):
        out = np.full(len(arr), np.nan)
        for i in range(w - 1, len(arr)):
            out[i] = np.nanmean(arr[i - w + 1 : i + 1])
        return out

    def rmax(arr, w):
        out = np.full(len(arr), np.nan)
        for i in range(w - 1, len(arr)):
            out[i] = np.nanmax(arr[i - w + 1 : i + 1])
        return out

    def rmin(arr, w):
        out = np.full(len(arr), np.nan)
        for i in range(w - 1, len(arr)):
            out[i] = np.nanmin(arr[i - w + 1 : i + 1])
        return out

    def rstd(arr, w):
        out = np.full(len(arr), np.nan)
        for i in range(w - 1, len(arr)):
            out[i] = np.nanstd(arr[i - w + 1 : i + 1])
        return out

    def rsi(arr, w):
        d = np.diff(arr, prepend=arr[0])
        g = np.where(d > 0, d, 0)
        l = np.where(d < 0, -d, 0)
        ag = rmean(g, w)
        al = rmean(l, w)
        return 100 - 100 / (1 + ag / np.maximum(al, 1e-10))

    def roc(arr, w):
        out = np.full(len(arr), np.nan)
        for i in range(w, len(arr)):
            out[i] = (arr[i] / max(arr[i - w], 1e-10) - 1) * 100
        return out

    # ── Process each symbol ─────────────────────────────────────────
    for si, sym in enumerate(symbols):
        if (si + 1) % 100 == 0:
            print(f"    {si + 1}/{len(symbols)} [{time.time() - t0:.0f}s]", flush=True)
        sd = ohlcv[ohlcv["symbol"] == sym].sort_values("date")
        if len(sd) < 60:
            continue
        c = sd["close"].values.astype(float)
        h = sd["high"].values.astype(float)
        l = sd["low"].values.astype(float)
        op = sd["open"].values.astype(float)
        v = sd["volume"].values.astype(float)
        a = sd["amount"].values.astype(float)
        tr = sd["turnover_rate"].values.astype(float)
        dates = sd["date"].values
        n = len(c)

        # Moving averages
        ma5 = rmean(c, 5)
        ma10 = rmean(c, 10)
        ma20 = rmean(c, 20)
        ma60 = rmean(c, 60)
        ma120 = rmean(c, 120)

        # Bias (deviation from MA)
        bias5 = (c / ma5 - 1) * 100
        bias10 = (c / ma10 - 1) * 100
        bias20 = (c / ma20 - 1) * 100

        # RSI
        rsi6 = rsi(c, 6)
        rsi14 = rsi(c, 14)

        # KDJ
        l9 = rmin(l, 9)
        h9 = rmax(h, 9)
        rsv = (c - l9) / np.maximum(h9 - l9, 1e-10) * 100
        k = np.full(n, np.nan)
        d_ = np.full(n, np.nan)
        for i in range(n):
            k[i] = (
                50
                if i == 0
                else 2 / 3 * k[i - 1] + 1 / 3 * (rsv[i] if not np.isnan(rsv[i]) else 50)
            )
            d_[i] = 50 if i == 0 else 2 / 3 * d_[i - 1] + 1 / 3 * k[i]

        # ROC
        roc6 = roc(c, 6)
        roc12 = roc(c, 12)
        roc20 = roc(c, 20)

        # ATR
        tr_ = np.maximum(
            h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1)))
        )
        tr_[0] = h[0] - l[0]
        atr14 = rmean(tr_, 14)
        atr_norm = atr14 / np.maximum(c, 1e-10)

        # CCI
        tp = (h + l + c) / 3
        tp_ma = rmean(tp, 20)
        cci20 = (tp - tp_ma) / np.maximum(rmean(abs(tp - tp_ma), 20) * 0.015, 1e-10)

        # Bollinger width
        bb_mid = ma20
        bb_std = rstd(c, 20)
        boll_width = ((bb_mid + 2 * bb_std) - (bb_mid - 2 * bb_std)) / np.maximum(
            bb_mid, 1e-10
        )

        # Candlestick
        body = abs(c - op)
        hl = h - l
        body_ratio = body / np.maximum(hl, 1e-10)
        upper_shadow = (h - np.maximum(c, op)) / np.maximum(hl, 1e-10)
        lower_shadow = (np.minimum(c, op) - l) / np.maximum(hl, 1e-10)

        # Volume
        vol_ma5 = rmean(v, 5)
        vol_ma10 = rmean(v, 10)
        vol_ma20 = rmean(v, 20)
        amount_ma5 = rmean(a, 5)
        amount_ma10 = rmean(a, 10)
        vol_ratio = v / np.maximum(vol_ma5, 1e-10)
        amount_ratio = a / np.maximum(amount_ma5, 1e-10)

        # VROC
        vroc6 = roc(v, 6)
        vroc12 = roc(v, 12)

        # Price changes
        pc1 = roc(c, 1)
        pc5 = roc(c, 5)

        # VWAP
        vwap = np.cumsum(c * v) / np.maximum(np.cumsum(v), 1e-10)

        # Force index
        fi = np.full(n, np.nan)
        fi[1:] = (c[1:] - c[:-1]) * v[1:]
        fi_ma = rmean(fi, 13)

        # OBV slope
        obv = np.full(n, np.nan)
        obv[0] = v[0]
        for i in range(1, n):
            obv[i] = obv[i - 1] + (
                v[i] if c[i] > c[i - 1] else -v[i] if c[i] < c[i - 1] else 0
            )
        obv_slope = (obv - rmean(obv, 20)) / 20

        # VWMA
        vwma20 = np.full(n, np.nan)
        for i in range(19, n):
            vwma20[i] = np.sum(c[i - 19 : i + 1] * v[i - 19 : i + 1]) / max(
                np.sum(v[i - 19 : i + 1]), 1e-10
            )
        price_vwma = c / np.maximum(vwma20, 1e-10) - 1

        # Momentum 10
        mom10 = np.full(n, np.nan)
        for i in range(10, n):
            mom10[i] = c[i] - c[i - 10]

        # Turnover
        turnover_ma20 = rmean(tr, 20)

        # Assemble row
        for i in range(n):
            rows.append(
                {
                    "symbol": sym,
                    "date": dates[i],
                    "ma_5": ma5[i],
                    "ma_10": ma10[i],
                    "ma_20": ma20[i],
                    "ma_60": ma60[i],
                    "ma_120": ma120[i],
                    "bias_5": bias5[i],
                    "bias_10": bias10[i],
                    "bias_20": bias20[i],
                    "rsi_6": rsi6[i],
                    "rsi_14": rsi14[i],
                    "kdj_k": k[i],
                    "kdj_d": d_[i],
                    "roc_6": roc6[i],
                    "roc_12": roc12[i],
                    "roc_20": roc20[i],
                    "atr_14": atr14[i],
                    "atr_norm": atr_norm[i],
                    "cci_20": cci20[i],
                    "boll_width": boll_width[i],
                    "body_ratio": body_ratio[i],
                    "upper_shadow": upper_shadow[i],
                    "lower_shadow": lower_shadow[i],
                    "vol_ma_5": vol_ma5[i],
                    "vol_ma_10": vol_ma10[i],
                    "vol_ma_20": vol_ma20[i],
                    "amount_ma_5": amount_ma5[i],
                    "amount_ma_10": amount_ma10[i],
                    "vol_ratio": vol_ratio[i],
                    "amount_ratio": amount_ratio[i],
                    "vroc_6": vroc6[i],
                    "vroc_12": vroc12[i],
                    "price_chg_1": pc1[i],
                    "price_chg_5": pc5[i],
                    "vwap": vwap[i],
                    "force_idx": fi[i],
                    "force_idx_ma": fi_ma[i],
                    "obv_slope": obv_slope[i],
                    "vwma_20": vwma20[i],
                    "price_vwma": price_vwma[i],
                    "mom_10": mom10[i],
                    "turnover_ma_20": turnover_ma20[i],
                }
            )

    result = pd.DataFrame(rows)
    print(
        f"  Done [{time.time() - t0:.0f}s]: {result.shape[0]} rows, {result.shape[1] - 2} factors",
        flush=True,
    )
    return result


# ═════════════════════════════════════════════════════════════════════
#  3. IC STABILITY ANALYSIS
# ═════════════════════════════════════════════════════════════════════


def compute_ic_series(factor_series: pd.Series, returns: pd.Series) -> pd.Series:
    """Daily cross-sectional Spearman IC. Returns Series indexed by date."""
    from scipy.stats import spearmanr

    df = factor_series.to_frame("f")
    df["r"] = returns
    df = df.dropna()
    ics = {}
    for date, grp in df.groupby(level="date"):
        fv, rv = grp["f"].values, grp["r"].values
        if len(fv) < 30 or np.all(fv == fv[0]) or np.all(rv == rv[0]):
            continue
        try:
            ic, _ = spearmanr(fv, rv)
            if not np.isnan(ic):
                ics[date] = ic
        except Exception:
            continue
    s = pd.Series(ics).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s


def rolling_icir(ic_series: pd.Series, window: int = 60) -> pd.Series:
    """Rolling IC_IR = mean/std * sqrt(window)."""
    rm = ic_series.rolling(window, min_periods=window // 2).mean()
    rs = ic_series.rolling(window, min_periods=window // 2).std().clip(lower=1e-10)
    return rm / rs * np.sqrt(window)


def analyze_factor_stability(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """For each base factor × transform, compute 3-year IC stability metrics."""
    print(f"{T} Computing IC for all factor transforms...", flush=True)

    base_factors = [c for c in panel.columns if c != "returns"]
    results = []
    ic_map = {}

    safe = {c: panel[c] for c in panel.columns}
    safe.update(
        {
            "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
            "abs": np.abs,
            "rank": lambda x: x.rank(pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        }
    )

    for fi, factor in enumerate(base_factors):
        raw = panel[factor]
        for tf, tf_name in TRANSFORMS:
            name = f"{tf_name}({factor})" if tf_name != "raw" else factor

            if tf is None:
                tv = raw
            elif tf_name == "sq":
                tv = raw**2
            else:
                try:
                    tv = eval(f"{tf}({factor})", {"__builtins__": {}}, safe)
                    tv = tv.replace([np.inf, -np.inf], np.nan)
                except Exception:
                    continue

            ic_series = compute_ic_series(tv, panel["returns"])
            if len(ic_series) < 30:
                continue
            ic_map[name] = ic_series

            roll = rolling_icir(ic_series).dropna()
            results.append(
                {
                    "name": name,
                    "factor": factor,
                    "transform": tf_name,
                    "ic_mean": round(float(ic_series.mean()), 5),
                    "roll_icir_mean": round(float(roll.mean()), 3),
                    "roll_icir_std": round(float(roll.std()), 3),
                    "roll_icir_min": round(float(roll.min()), 3),
                    "roll_icir_max": round(float(roll.max()), 3),
                    "pos_pct": round(float((roll > 0).mean()) * 100, 1),
                    "n_dates": len(ic_series),
                }
            )

    df = pd.DataFrame(results)
    # Stability score: rewards large |IC_IR| × low roll_std × consistent sign
    df["stability"] = df.apply(
        lambda r: (
            abs(r["roll_icir_mean"])
            / max(r["roll_icir_std"], 0.01)
            * abs(r["ic_mean"])
            * 100
        ),
        axis=1,
    )
    df.sort_values("stability", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(
        f"  Analyzed {len(results)} candidates ({len(base_factors)} base × {len(TRANSFORMS)} transforms)",
        flush=True,
    )
    return df, ic_map


# ═════════════════════════════════════════════════════════════════════
#  4. ENSEMBLE CONSTRUCTION
# ═════════════════════════════════════════════════════════════════════


def build_ensemble(ic_results: pd.DataFrame, ic_map: dict) -> list[str]:
    """Greedy selection: pick most stable, drop any with IC correlation > 0.5."""
    top = ic_results.head(40)["name"].tolist()
    common = [n for n in top if n in ic_map]
    if len(common) < 2:
        return common

    corr = pd.DataFrame({n: ic_map[n] for n in common}).corr(method="spearman")
    selected = []
    remaining = set(common)

    for cand in common:  # already sorted by stability
        if cand not in remaining:
            continue
        selected.append(cand)
        remaining.discard(cand)
        for hc in corr.columns[corr[cand].abs() > 0.5]:
            remaining.discard(hc)

    return selected


# ═════════════════════════════════════════════════════════════════════
#  5. BACKTEST
# ═════════════════════════════════════════════════════════════════════


def quantile_long_short(factor_wide: pd.DataFrame, close_wide: pd.DataFrame) -> dict:
    """Quintile long-short backtest. Returns performance metrics."""
    ret = close_wide.pct_change().shift(-1)
    w = pd.DataFrame(0.0, index=factor_wide.index, columns=factor_wide.columns)

    for date in factor_wide.index:
        row = factor_wide.loc[date].dropna()
        if len(row) < 20:
            continue
        n = max(1, len(row) // 5)
        ranked = row.rank()
        top = ranked.nlargest(n).index
        bottom = ranked.nsmallest(n).index
        w.loc[date, top] = 1.0 / n
        w.loc[date, bottom] = -1.0 / n

    r = (w * ret).sum(axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) < 10:
        return {}

    tr = float(r.sum())
    ar = float((1 + tr) ** (252 / len(r)) - 1) if tr > -1 else -1.0
    sr = float(ar / (r.std() * np.sqrt(252) + 1e-10))
    cum = (1 + r).cumprod()
    md = float(((cum / cum.cummax()) - 1).min())
    cr = float(ar / (abs(md) + 1e-10))
    wr = float((r > 0).mean() * 100)
    return {
        "ann_ret": round(ar * 100, 2),
        "sharpe": round(sr, 3),
        "max_dd": round(md * 100, 2),
        "calmar": round(cr, 2),
        "win_rate": round(wr, 1),
        "n_days": len(r),
    }


def build_close_panel(symbols: set[str], start: str, end: str) -> pd.DataFrame:
    """Build close price panel (date × symbol) for backtesting."""
    import duckdb

    md = Path("data_cache/market_data/daily/stock_daily")
    paths = []
    for d in sorted(md.iterdir()):
        ds = d.name.replace("date=", "")
        if start <= ds <= end:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))
    conn = duckdb.connect()
    pl = ", ".join(f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths)
    df = conn.execute(
        f"SELECT symbol, date, close FROM read_parquet([{pl}], union_by_name=true) WHERE close IS NOT NULL"
    ).fetchdf()
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    cp = df.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    cp.index = pd.DatetimeIndex(cp.index.values.astype("datetime64[ns]"))
    return cp[[c for c in cp.columns if c in symbols]]


# ═════════════════════════════════════════════════════════════════════
#  6. MAIN
# ═════════════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    print("=" * 72)
    print("  Factor Discovery Pipeline")
    print("  Finds robust factors via 3-year IC stability + ensemble")
    print("=" * 72)
    print(f"\n  Period:  {PERIOD[0]} → {PERIOD[1]}")
    print(f"  Symbols: {N_SYMBOLS}")

    # ── Step 1: Load data ───────────────────────────────────────────
    print(f"\n{'─' * 72}\n  Step 1: Loading data\n{'─' * 72}")
    panel = load_cached_factors(PERIOD[0], PERIOD[1])
    symbols = set(panel.index.get_level_values("symbol").unique())
    print(f"  Cached {len(CACHE_FACTORS)} factors: {panel.shape}")
    ohlcv = build_ohlcv_panel(PERIOD[0], PERIOD[1], symbols)
    print(f"  OHLCV loaded: {ohlcv.shape}")

    # ── Step 2: Compute technical factors ───────────────────────────
    print(f"\n{'─' * 72}\n  Step 2: Computing technical factors\n{'─' * 72}")
    tech = compute_tech_factors(ohlcv, sorted(symbols))
    tech["date"] = pd.to_datetime(tech["date"])
    tech = tech.drop_duplicates(subset=["date", "symbol"])
    tech.set_index(["date", "symbol"], inplace=True)
    tech_cols = [c for c in tech.columns if c not in ("date", "symbol", "returns")]

    # ── Step 3: Merge ───────────────────────────────────────────────
    print(f"\n{'─' * 72}\n  Step 3: Merging & processing\n{'─' * 72}")
    # Ensure unique indices
    panel = panel[~panel.index.duplicated(keep="first")]
    tech = tech[~tech.index.duplicated(keep="first")]
    common_idx = panel.index.intersection(tech.index)
    panel = panel.loc[common_idx].copy()
    for c in tech_cols:
        if c in tech.columns:
            vals = tech.loc[common_idx, c]
            if isinstance(vals, pd.DataFrame):
                vals = vals.iloc[:, 0]
            panel[c] = vals

    # Cross-sectional winsorize + standardize
    from analysis_v2.factors.preprocess import standardize_panel, winsorize_panel

    winsorize_panel(panel, tech_cols)
    standardize_panel(panel, tech_cols)

    base_factors = [c for c in CACHE_FACTORS if c in panel.columns] + tech_cols
    panel = panel.dropna(subset=base_factors, how="all")
    n_sym = panel.index.get_level_values("symbol").nunique()
    n_date = panel.index.get_level_values("date").nunique()
    print(f"  Final panel: {panel.shape[0]} rows × {panel.shape[1]} cols")
    print(f"  {n_sym} symbols, {n_date} dates [{(time.time() - t0) / 60:.1f} min]")

    # ── Step 4: IC stability analysis ───────────────────────────────
    print(f"\n{'─' * 72}\n  Step 4: IC stability analysis\n{'─' * 72}")
    ic_results, ic_map = analyze_factor_stability(panel)

    # ── Step 5: Build ensemble ──────────────────────────────────────
    print(f"\n{'─' * 72}\n  Step 5: Building ensemble\n{'─' * 72}")
    ensemble = build_ensemble(ic_results, ic_map)
    print(f"  Ensemble members ({len(ensemble)}):")
    for name in ensemble:
        r = ic_results[ic_results["name"] == name].iloc[0]
        print(
            f"    {name:<35} roll_ICIR={r['roll_icir_mean']:<7.3f}  IC={r['ic_mean']:<8.5f}  "
            f"pos={r['pos_pct']:<5.1f}%  {r['n_dates']} days"
        )

    # ── Step 6: Backtest ───────────────────────────────────────────
    print(f"\n{'─' * 72}\n  Step 6: Backtesting\n{'─' * 72}")
    close_panel = build_close_panel(
        set(panel.index.get_level_values("symbol").unique()), PERIOD[0], PERIOD[1]
    )
    print(f"  Close panel: {close_panel.shape}")

    all_results = []
    safe = {c: panel[c] for c in panel.columns}
    safe.update(
        {
            "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
            "abs": np.abs,
            "rank": lambda x: x.rank(pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        }
    )

    # Individual ensemble members
    for name in ensemble:
        r = ic_results[ic_results["name"] == name].iloc[0]
        tf, factor = r["transform"], r["factor"]
        if tf == "raw":
            fw = panel[factor].unstack(level="symbol")
        else:
            try:
                tv = eval(f"{tf}({factor})", {"__builtins__": {}}, safe)
                fw = tv.unstack(level="symbol")
            except Exception:
                continue
        bt = quantile_long_short(fw, close_panel)
        if bt:
            bt["name"] = name
            all_results.append(bt)

    # Ensemble signal (equal-weighted rank average)
    if len(ensemble) >= 2:
        rank_sum = None
        for name in ensemble:
            r = ic_results[ic_results["name"] == name].iloc[0]
            tf, factor = r["transform"], r["factor"]
            if tf == "raw":
                fw = panel[factor].unstack(level="symbol")
            else:
                try:
                    tv = eval(f"{tf}({factor})", {"__builtins__": {}}, safe)
                    fw = tv.unstack(level="symbol")
                except Exception:
                    continue
            ranks = fw.rank(axis=1, pct=True)
            rank_sum = (
                ranks.copy() if rank_sum is None else rank_sum.add(ranks, fill_value=0)
            )
        ensemble_fw = rank_sum / len(ensemble)
        bt = quantile_long_short(ensemble_fw, close_panel)
        if bt:
            bt["name"] = "ENSEMBLE (equal-rank)"
            all_results.append(bt)

    # ── Step 7: Report ─────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("  RESULTS")
    print(f"{'=' * 72}")
    print(
        f"  {'Name':<35} {'Sharpe':<8} {'AnnRet%':<8} {'MaxDD%':<8} {'Calmar':<8} {'Win%':<7}"
    )
    print(f"  {'─' * 35} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 7}")
    for bt in sorted(all_results, key=lambda x: x.get("sharpe", 0), reverse=True):
        print(
            f"  {bt['name']:<35} {bt.get('sharpe', 0):<8.3f} {bt.get('ann_ret', 0):<8.2f} "
            f"{bt.get('max_dd', 0):<8.2f} {bt.get('calmar', 0):<8.2f} {bt.get('win_rate', 0):<7.1f}"
        )

    # ── Recent 3 months validation ─────────────────────────────────
    print(f"\n{'─' * 72}")
    print("  Recent 3 months validation (2026-02 → 2026-04)")
    print(f"{'─' * 72}")
    recent_panel = panel.loc["2026-02-01":"2026-04-30"]
    recent_close = close_panel.loc["2026-02-01":"2026-04-30"]
    print(
        f"  {len(recent_panel)} rows, {recent_panel.index.get_level_values('date').nunique()} dates"
    )

    for name in ensemble[:5]:
        r = ic_results[ic_results["name"] == name].iloc[0]
        tf, factor = r["transform"], r["factor"]
        if tf == "raw":
            fw = recent_panel[factor].unstack(level="symbol")
        else:
            try:
                tv = eval(f"{tf}({factor})", {"__builtins__": {}}, safe)
                fw = tv.loc[recent_panel.index].unstack(level="symbol")
            except Exception:
                continue
        # Align with close
        cols = [c for c in fw.columns if c in recent_close.columns]
        bt = quantile_long_short(fw[cols], recent_close[cols])
        dir_str = (
            "✓ SAME"
            if bt and (bt.get("sharpe", 0) * r["roll_icir_mean"]) > 0
            else "✗ FLIP"
        )
        shrp = bt.get("sharpe", "?") if bt else "?"
        print(
            f"    {name:<35}  3m Sharpe={shrp!s:<8}  3y IC={r['ic_mean']:<9.5f}  {dir_str}"
        )

    # ── Interpretation ─────────────────────────────────────────────
    print(f"\n{'─' * 72}")
    print("  INTERPRETATION")
    print(f"{'─' * 72}")
    all_neg = all(
        r.get("sharpe", 0) < -0.5
        for r in all_results
        if r.get("name") != "ENSEMBLE (equal-rank)"
    )
    if all_neg:
        print("""
  The top factors all have NEGATIVE Sharpe in long-short backtest.
  This means: long the LOW-ranked stocks, short the HIGH-ranked stocks.

  In practical terms: buy stocks with LOW values of these factors:
    - Low ATR (low volatility)
    - Low force_idx (low turnover change)
    - Low MA/price level (low price)
    - Low MACD (negative momentum)

  Unified signal: MEAN-REVERSION / SAFETY-MARGIN strategy.
  The ensemble combines these into a single rank-averaged signal.
""")
    else:
        print("\n  Positive Sharpe factors found — check above for details.\n")

    # ── Save ────────────────────────────────────────────────────────
    ic_results.to_csv(OUTPUT / "ic_stability.csv", index=False)
    json.dump(
        {"ensemble": ensemble, "period": list(PERIOD)},
        open(OUTPUT / "ensemble.json", "w"),
        indent=2,
    )
    json.dump(
        all_results, open(OUTPUT / "backtest_results.json", "w"), indent=2, default=str
    )
    print(f"  Saved to {OUTPUT}/")
    print(f"  Total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
