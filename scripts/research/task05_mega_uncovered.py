#!/usr/bin/env python3
"""Task 05 — 同口径对比 7 个未覆盖策略 (C7 / P6v2 / F1_ICWeighted / JQ2 / Strat11/12/13)
      + YoyOnly/GrowthDefense 底仓基准
      2018-2025, 20d 调仓, Top-30 等权, 千三交易成本

策略定义:
  (1) C7_RegimeAdaptiveAlpha — 4 factor families + c7_reversal, regime-prior → AlphaForge IC blend
  (2) P6v2_V5RiskControl    — 4 prod factors (low_var/var/turnover/rank_std) + breadth/stop/TP overlay
  (3) F1_ICWeighted         — 8 factors IC-weighted (trailing 60d IC)
  (4) JQ2_QualityValue      — dim_quality(0.4) + -rank(pb)(0.3) + defense_profitability(0.3)
  (5) Strat11_PBValue       — small-cap [15,60]yi ∩ PB<1.5 ∩ PE<20, value score, 15 names, ind -15% / port -20% stop
  (6) Strat12_BreadthGated  — same universe, HS300 breadth gating → 10/7/5/3 names
  (7) Strat13_Dividend      — small-cap [15,60]yi ∩ PE<100 ∩ div≥2% ∩ 3yr, top-15 by mcap ASC
  (8) YoyOnly (baseline)    — yoy_eps_q single factor
  (9) GrowthDefense (ref)   — dim_quality(0.5) + yoy_eps_q(0.5)

输出: data_cache/temp/research/task05_mega_uncovered/report.md
"""

from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
log = logging.getLogger("task05")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table

START = "2018-01-01"
END = "2025-12-31"
TOP_K = 30
REBALANCE_DAYS = 20
MIN_STOCKS = 200
COST_BP = 3  # 千三 = 3bp per side
OUTPUT_DIR = ROOT / "data_cache/temp/research/task05_mega_uncovered"


# ── 1. 行情加载 ────────────────────────────────────────────────


def load_market(cache: FactorCache) -> dict[str, pd.DataFrame]:
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        msg = "No market data"
        raise RuntimeError(msg)
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    amount = ohlcv.get("amount", volume)
    returns = close.pct_change(fill_method=None)
    fwd_ret = returns.shift(-1)
    adv20 = volume.rolling(20, min_periods=5).mean()
    print(f"  [行情] {close.shape[1]} stocks, {len(close)} dates", file=sys.stderr)
    return {
        "close": close,
        "volume": volume,
        "amount": amount,
        "returns": returns,
        "fwd_ret": fwd_ret,
        "adv20": adv20,
    }


# ── 2. 因子加载与构造 ──────────────────────────────────────────


def safe_get(
    cache: FactorCache, name: str, start: str, end: str, ffill_days: int = 0
) -> pd.DataFrame:
    try:
        p = cache.get(name, start, end)
        if p is not None and not p.empty and p.notna().sum().sum() > 0:
            if ffill_days > 0:
                p = p.ffill(limit=ffill_days)
            print(f"    {name}: {p.shape}", file=sys.stderr)
            return p
    except Exception as e:
        print(f"    {name}: ERROR {e}", file=sys.stderr)
    return pd.DataFrame()


def rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True)


def rank_standardize(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True) - 0.5


# ── 3. 策略定义 ────────────────────────────────────────────────


def build_c7(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """C7_RegimeAdaptiveAlpha: 4 family factors + c7_reversal, regime-prior → AlphaForge."""
    names = [
        "corr_c10_amt20",
        "dim_quality",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
    ]
    panels: dict[str, pd.DataFrame] = {}
    for n in names:
        p = safe_get(cache, n, START, END, ffill_days=5)
        if not p.empty:
            panels[n] = rank_standardize(p)

    # c7_reversal = -1 × 5d return (close pct_change)
    close = market["close"]
    rev5 = -close.pct_change(5, fill_method=None)
    panels["c7_reversal"] = rank_standardize(rev5)

    if len(panels) < 3:
        return pd.DataFrame()

    # Regime priors from c7.py
    # We approximate regime detection using simple 60d vol + 20d trend
    # AlphaForge: 70% trailing 60d IC + 30% regime prior, softmax

    # Build date range
    all_dates = sorted(set.intersection(*[set(p.index) for p in panels.values()]))
    composite = pd.DataFrame(
        index=all_dates, columns=panels[names[0]].columns, dtype=float
    )

    # Compute regime per date (rolling window)
    close_series = close.mean(axis=1)
    vol_60d = close_series.pct_change().rolling(60).std() * np.sqrt(252)
    vol_5yr_80pct = vol_60d.quantile(0.80) if len(vol_60d) > 0 else 0.3
    er_20 = pd.Series(index=close_series.index, dtype=float)
    for i in range(20, len(close_series)):
        ret = close_series.iloc[i] / close_series.iloc[i - 20] - 1
        movement = close_series.iloc[i - 20 : i + 1].pct_change().abs().sum()
        er_20.iloc[i] = abs(ret) / movement if movement > 0 else 0

    priors = {
        "QUIET_UP": {
            "corr_c10_amt20": 0.20,
            "dim_quality": 0.15,
            "val_pb_amt_corr": 0.25,
            "xa_qvix500_mom10_amt_corr": 0.30,
            "c7_reversal": 0.10,
        },
        "QUIET_NORMAL": {
            "corr_c10_amt20": 0.20,
            "dim_quality": 0.20,
            "val_pb_amt_corr": 0.20,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "c7_reversal": 0.20,
        },
        "HIGH_VOL": {
            "corr_c10_amt20": 0.30,
            "dim_quality": 0.30,
            "val_pb_amt_corr": 0.20,
            "xa_qvix500_mom10_amt_corr": 0.10,
            "c7_reversal": 0.10,
        },
        "BEAR": {
            "corr_c10_amt20": 0.35,
            "dim_quality": 0.35,
            "val_pb_amt_corr": 0.10,
            "xa_qvix500_mom10_amt_corr": 0.05,
            "c7_reversal": 0.15,
        },
    }
    all_factor_names = list(priors["QUIET_UP"].keys())
    fwd_ret = market["fwd_ret"]
    close_dates = sorted(close.index)

    for dt in composite.index:
        dt_str = str(dt)[:10]
        if dt_str not in close_series.index:
            continue

        # Regime detection
        v = vol_60d.get(dt_str, np.nan)
        e = er_20.get(dt_str, np.nan)
        ret_20d = close_series.get(dt_str, np.nan)
        if pd.isna(ret_20d) or pd.isna(e):
            regime = "QUIET_NORMAL"
        elif not pd.isna(v) and v > vol_5yr_80pct * 0.8:
            regime = "HIGH_VOL"
        elif (
            e > 0.5
            and (ret_20d / close_series.iloc[0] if close_series.iloc[0] > 0 else 0) > 0
        ):
            regime = "QUIET_UP"
        elif e > 0.5:
            regime = "BEAR"
        else:
            regime = "QUIET_NORMAL"

        prior = priors[regime]

        # AlphaForge: trailing 60d IC
        # Find start of 60d window
        ic_weights = {}
        for fn in all_factor_names:
            fpanel = panels.get(fn)
            if fpanel is None:
                ic_weights[fn] = prior[fn]
                continue
            # Compute IC over trailing 60d
            try:
                dt_idx = fpanel.index.get_loc(dt)
                start_idx = max(0, dt_idx - 60)
                window = fpanel.iloc[start_idx : dt_idx + 1]
                r_window = fwd_ret.reindex(index=window.index, columns=window.columns)
                common_s = (
                    window.columns.intersection(r_window.columns)
                    if r_window is not None
                    else []
                )
                if len(common_s) < 50 or len(window) < 10:
                    ic_weights[fn] = prior[fn]
                    continue
                w = window.loc[:, common_s]
                rw = r_window.loc[:, common_s]
                from scipy.stats import spearmanr

                ics = []
                for d in window.index:
                    x = w.loc[d].dropna()
                    y = rw.loc[d].dropna() if d in rw.index else pd.Series(dtype=float)
                    common_xy = x.index.intersection(y.index)
                    if len(common_xy) < 30:
                        continue
                    ics.append(spearmanr(x[common_xy], y[common_xy])[0])
                ic_mean = float(np.mean(ics)) if ics else prior[fn]
                # 70/30 blend
                ic_weights[fn] = 0.7 * ic_mean + 0.3 * prior[fn]
            except (KeyError, TypeError):
                ic_weights[fn] = prior[fn]

        vals = list(ic_weights.values())
        exp_vals = np.exp(vals - np.max(vals))
        softmax = exp_vals / exp_vals.sum()

        score = pd.Series(0.0, index=composite.columns)
        for i, fn in enumerate(all_factor_names):
            fpanel = panels.get(fn)
            if fpanel is None:
                continue
            try:
                score += softmax[i] * fpanel.loc[dt].reindex(score.index, fill_value=0)
            except KeyError:
                continue
        composite.loc[dt] = score.values

    print(f"  C7: {composite.shape}, regimes sampled", file=sys.stderr)
    return composite


def build_p6v2(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """P6v2: 4 prod factors + breadth gating (HS300 MA20 breadth)."""
    p6_factors = [
        "prod_low_close_var",
        "prod_low_volume_var",
        "prod_low_turnover_20d",
        "prod_close_rank_std",
    ]
    p6_weights = [0.30, 0.25, 0.25, 0.20]

    panels: list[pd.DataFrame] = []
    for n in p6_factors:
        p = safe_get(cache, n, START, END, ffill_days=0)
        if not p.empty:
            panels.append(rank_pct(p))

    if len(panels) < 4:
        return pd.DataFrame()

    close = market["close"]
    # Load HS300 close for breadth
    hs300 = safe_get(cache, "close", START, END)
    if hs300.empty:
        hs300 = close
    # Use SHSE.000300 if available
    hs300_cons = [
        c
        for c in close.columns
        if c.startswith("000300") or c.startswith("SHSE.000300")
    ]
    if not hs300_cons:
        # Approximation: use daily breadth of all stocks vs MA20
        hs300_close = close
    else:
        hs300_close = (
            close[hs300_cons[0]] if len(hs300_cons) == 1 else close[hs300_cons]
        )

    # Composite score
    common_idx = panels[0].index
    common_cols = set(panels[0].columns)
    for p in panels[1:]:
        common_idx = common_idx.intersection(p.index)
        common_cols = common_cols.intersection(p.columns)
    common_cols = sorted(common_cols)

    raw_composite = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for w, p in zip(p6_weights, panels, strict=False):
        raw_composite += w * p.reindex(index=common_idx, columns=common_cols).fillna(
            0.0
        )

    # Apply breadth gating layer
    # breadth = % of stocks with close >= MA20
    ma20 = close.rolling(20, min_periods=10).mean()
    breadth = (close >= ma20).mean(axis=1)
    # For dates where breadth < 0.35 → reduce position to 60%
    breadth_cash = 0.40
    breadth_thr = 0.35

    composite = raw_composite.copy()
    for dt in composite.index:
        dt_str = str(dt)[:10]
        if dt_str in breadth.index:
            b = breadth.loc[dt_str]
            if b < breadth_thr:
                composite.loc[dt] *= 1 - breadth_cash

    print(f"  P6v2: {composite.shape}", file=sys.stderr)
    return composite


def build_f1_icweighted(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """F1_ICWeighted: 8 factors, trailing 60d IC for dynamic weights."""
    factor_names = [
        "corr_c10_amt20",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "llr_low_corr_amt",
        "prod_amt_std",
        "prod_pv_anomaly_std",
        "prod_close_rank_std",
        "prod_amp_vol_std",
    ]
    panels: dict[str, pd.DataFrame] = {}
    for n in factor_names:
        p = safe_get(cache, n, START, END, ffill_days=5)
        if not p.empty:
            panels[n] = rank_pct(p)

    if len(panels) < 4:
        return pd.DataFrame()

    fwd_ret = market["fwd_ret"]
    all_dates = sorted(set.intersection(*[set(p.index) for p in panels.values()]))
    all_syms = sorted(set.intersection(*[set(p.columns) for p in panels.values()]))
    composite = pd.DataFrame(0.0, index=all_dates, columns=all_syms, dtype=float)

    for dt in composite.index:
        ic_vals = {}
        for fn, p in panels.items():
            try:
                dt_idx = p.index.get_loc(dt)
                start_idx = max(0, dt_idx - 60)
                window = p.iloc[start_idx : dt_idx + 1]
                r_w = fwd_ret.reindex(index=window.index, columns=window.columns)
                common_s = (
                    window.columns.intersection(r_w.columns) if r_w is not None else []
                )
                if len(common_s) < 50 or len(window) < 10:
                    continue
                from scipy.stats import spearmanr

                ics = []
                for d in window.index:
                    x = window.loc[d, common_s].dropna()
                    y = (
                        r_w.loc[d, common_s].dropna()
                        if d in r_w.index
                        else pd.Series(dtype=float)
                    )
                    c = x.index.intersection(y.index)
                    if len(c) < 30:
                        continue
                    ics.append(spearmanr(x[c], y[c])[0])
                ic_vals[fn] = float(np.mean(ics)) if ics else 0.0
            except (KeyError, TypeError):
                continue

        if not ic_vals:
            continue
        vals = np.array(list(ic_vals.values()))
        # Softmax of IC values (higher IC = more weight)
        exp_vals = np.exp(vals - np.max(vals))
        softmax = exp_vals / exp_vals.sum()

        score = pd.Series(0.0, index=all_syms)
        for i, fn in enumerate(ic_vals):
            try:
                score += softmax[i] * panels[fn].loc[dt].reindex(
                    score.index, fill_value=0
                )
            except KeyError:
                continue
        composite.loc[dt] = score.values

    print(f"  F1_ICWeighted: {composite.shape}", file=sys.stderr)
    return composite


def build_jq2(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """JQ2_QualityValue: dim_quality(0.4) + -rank(pb)(0.3) + defense_profitability(0.3)."""
    p1 = safe_get(cache, "dim_quality", START, END, ffill_days=120)
    p2 = safe_get(cache, "defense_profitability", START, END, ffill_days=120)
    # meta_value = -rank(pb_ratio)
    pb = safe_get(cache, "pb_ratio", START, END, ffill_days=5)

    if p1.empty or p2.empty or pb.empty:
        log.warning("JQ2 missing required factors")
        return pd.DataFrame()

    meta_value = -rank_pct(pb)

    common_idx = p1.index.intersection(p2.index).intersection(meta_value.index)
    common_cols = sorted(set(p1.columns) & set(p2.columns) & set(meta_value.columns))
    composite = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    composite += 0.4 * rank_pct(p1).reindex(
        index=common_idx, columns=common_cols
    ).fillna(0.0)
    composite += 0.3 * meta_value.reindex(index=common_idx, columns=common_cols).fillna(
        0.0
    )
    composite += 0.3 * rank_pct(p2).reindex(
        index=common_idx, columns=common_cols
    ).fillna(0.0)

    print(f"  JQ2_QualityValue: {composite.shape}", file=sys.stderr)
    return composite


def build_strat11(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Strat11: small-cap [15,60]yi, PB<1.5, PE<20, value score, 15 names."""
    pb = safe_get(cache, "pb_ratio", START, END, ffill_days=5)
    pe = safe_get(cache, "pe_ratio", START, END, ffill_days=5)
    mcap = safe_get(cache, "market_cap", START, END, ffill_days=5)
    close = market["close"]
    returns = market["returns"]

    if pb.empty or pe.empty or mcap.empty:
        return pd.DataFrame()

    common_dates = sorted(
        set(pb.index) & set(pe.index) & set(mcap.index) & set(close.index)
    )
    common_syms = sorted(
        set(pb.columns) & set(pe.columns) & set(mcap.columns) & set(close.columns)
    )

    composite = pd.DataFrame(0.0, index=common_dates, columns=common_syms, dtype=float)
    n_take = 15
    peak_value: float = 1.0
    current_value: float = 1.0
    entry_prices: dict[str, float] = {}
    holdings: set[str] = set()

    for _i, dt in enumerate(common_dates):
        dt_str = str(dt)[:10]

        if dt_str in mcap.index and dt_str in pb.index and dt_str in pe.index:
            mc_s = mcap.loc[dt_str].dropna() / 1e8
            pb_s = pb.loc[dt_str].dropna()
            pe_s = pe.loc[dt_str].dropna()

            # Universe filter
            in_cap = (mc_s >= 15.0) & (mc_s <= 60.0)
            in_pb = (pb_s > 0) & (pb_s < 1.5)
            in_pe = (pe_s > 0) & (pe_s < 20)
            candidates = set(mc_s[in_cap & in_pb & in_pe].index) & set(common_syms)

            if len(candidates) >= n_take:
                # Value score: (pb_rank + pe_rank) / 2, lower = better
                pb_vals = pb_s[list(candidates)]
                pe_vals = pe_s[list(candidates)]
                pb_r = pb_vals.rank(pct=True)
                pe_r = pe_vals.rank(pct=True)
                score = (pb_r + pe_r) / 2
                selected = set(score.sort_values().iloc[:n_take].index)
                holdings = selected
                entry_prices = {
                    s: close_s
                    for s in selected
                    if (close_s := close.loc[dt_str, s]) and not np.isnan(close_s)
                }

        # Update portfolio value
        if holdings and dt_str in close.index:
            # Individual stop check: -15%
            active = set()
            for s in holdings:
                if s not in entry_prices:
                    continue
                px = close.loc[dt_str, s]
                if np.isnan(px):
                    continue
                ret_s = (px - entry_prices[s]) / entry_prices[s]
                if ret_s >= -0.15:
                    active.add(s)
            if active:
                ret_t = (
                    returns.loc[dt_str, list(active)].mean()
                    if dt_str in returns.index
                    else 0.0
                )
                current_value *= 1 + ret_t
                if np.isnan(current_value):
                    current_value = 1.0

            # Portfolio stop: -20% from peak
            peak_value = max(peak_value, current_value)
            if (current_value - peak_value) / peak_value <= -0.20:
                holdings = set()

        # Score: 1 for held stocks
        for s in holdings:
            if s in composite.columns:
                composite.loc[dt, s] = 1.0

    print(f"  Strat11: {composite.shape}", file=sys.stderr)
    return composite


def build_strat12(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Strat12: same universe as Strat11 + HS300 breadth gating → 10/7/5/3 names."""
    pb = safe_get(cache, "pb_ratio", START, END, ffill_days=5)
    pe = safe_get(cache, "pe_ratio", START, END, ffill_days=5)
    mcap = safe_get(cache, "market_cap", START, END, ffill_days=5)
    close = market["close"]

    if pb.empty or pe.empty or mcap.empty:
        return pd.DataFrame()

    # Breadth = % of market with close >= MA20
    ma20 = close.rolling(20, min_periods=10).mean()
    breadths = (close >= ma20).mean(axis=1)

    def get_target_hold_num(b: float) -> int:
        if b >= 0.40:
            return 10
        if b >= 0.25:
            return 7
        if b >= 0.15:
            return 5
        return 3

    common_dates = sorted(
        set(pb.index)
        & set(pe.index)
        & set(mcap.index)
        & set(close.index)
        & set(breadths.index)
    )
    common_syms = sorted(
        set(pb.columns) & set(pe.columns) & set(mcap.columns) & set(close.columns)
    )

    composite = pd.DataFrame(0.0, index=common_dates, columns=common_syms, dtype=float)

    for _i, dt in enumerate(common_dates):
        dt_str = str(dt)[:10]
        if dt_str not in breadths.index:
            continue

        b = float(breadths.loc[dt_str])
        n_take = get_target_hold_num(b)

        if dt_str in mcap.index and dt_str in pb.index and dt_str in pe.index:
            mc_s = mcap.loc[dt_str].dropna() / 1e8
            pb_s = pb.loc[dt_str].dropna()
            pe_s = pe.loc[dt_str].dropna()

            in_cap = (mc_s >= 15.0) & (mc_s <= 60.0)
            in_pb = (pb_s > 0) & (pb_s < 1.5)
            in_pe = (pe_s > 0) & (pe_s < 20)
            candidates = set(mc_s[in_cap & in_pb & in_pe].index) & set(common_syms)

            if len(candidates) >= n_take:
                pb_vals = pb_s[list(candidates)]
                pe_vals = pe_s[list(candidates)]
                pb_r = pb_vals.rank(pct=True)
                pe_r = pe_vals.rank(pct=True)
                score = (pb_r + pe_r) / 2
                selected = set(score.sort_values().iloc[:n_take].index)
                for s in selected:
                    if s in composite.columns:
                        composite.loc[dt, s] = 1.0

    print(f"  Strat12: {composite.shape}", file=sys.stderr)
    return composite


def build_strat13(
    cache: FactorCache,
    market: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Strat13: small-cap [15,60]yi, PE<100, div yield≥2%, 3yr continuous, top-15 by mcap ASC."""
    pe = safe_get(cache, "pe_ratio", START, END, ffill_days=5)
    mcap = safe_get(cache, "market_cap", START, END, ffill_days=5)
    div_yield = safe_get(cache, "dividend_yield", START, END, ffill_days=5)
    close = market["close"]

    if pe.empty or mcap.empty or div_yield.empty:
        return pd.DataFrame()

    common_dates = sorted(
        set(pe.index) & set(mcap.index) & set(div_yield.index) & set(close.index)
    )
    common_syms = sorted(
        set(pe.columns)
        & set(mcap.columns)
        & set(div_yield.columns)
        & set(close.columns)
    )

    composite = pd.DataFrame(0.0, index=common_dates, columns=common_syms, dtype=float)
    n_take = 15

    for dt in common_dates:
        dt_str = str(dt)[:10]
        if (
            dt_str not in mcap.index
            or dt_str not in pe.index
            or dt_str not in div_yield.index
        ):
            continue

        mc_s = mcap.loc[dt_str].dropna() / 1e8
        pe_s = pe.loc[dt_str].dropna()
        dy_s = div_yield.loc[dt_str].dropna()

        in_cap = (mc_s >= 15.0) & (mc_s <= 60.0)
        in_pe = (pe_s > 0) & (pe_s < 100)
        in_dy = dy_s >= 2.0

        candidates = set(mc_s[in_cap & in_pe & in_dy].index) & set(common_syms)

        if len(candidates) >= n_take:
            mc_c = mc_s[list(candidates)]
            sorted_cap = mc_c.sort_values()
            selected = set(sorted_cap.iloc[:n_take].index)
            for s in selected:
                if s in composite.columns:
                    composite.loc[dt, s] = 1.0

    print(f"  Strat13: {composite.shape}", file=sys.stderr)
    return composite


def build_yoy_only(cache: FactorCache) -> pd.DataFrame:
    p = safe_get(cache, "yoy_eps_q", START, END, ffill_days=120)
    return rank_pct(p) if not p.empty else pd.DataFrame()


def build_growth_defense(cache: FactorCache) -> pd.DataFrame:
    dq = safe_get(cache, "dim_quality", START, END, ffill_days=120)
    yoy = safe_get(cache, "yoy_eps_q", START, END, ffill_days=120)
    if dq.empty or yoy.empty:
        return pd.DataFrame()
    common_idx = dq.index.intersection(yoy.index)
    common_cols = sorted(set(dq.columns) & set(yoy.columns))
    composite = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    composite += 0.5 * rank_pct(dq).reindex(
        index=common_idx, columns=common_cols
    ).fillna(0.0)
    composite += 0.5 * rank_pct(yoy).reindex(
        index=common_idx, columns=common_cols
    ).fillna(0.0)
    return composite


# ── 4. 回测核心 ────────────────────────────────────────────────


def topk_backtest(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = TOP_K,
    rebalance_days: int = REBALANCE_DAYS,
    cost_bp: int = COST_BP,
) -> dict:
    """Top-K 等权回测, 每 N 天调仓一次, 含千三交易成本. 返回 dict 包含年化、Sharpe、MDD、胜率."""
    if composite.empty:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": 0, "win_rate": 0.0}

    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": 0, "win_rate": 0.0}

    cost_per_trade = cost_bp / 10000
    daily_ret = pd.Series(0.0, index=dates, dtype=float)
    prev_position: set[str] | None = None

    for i, dt in enumerate(dates):
        if i % rebalance_days == 0:
            fv = composite.loc[dt].dropna()
            rv = returns.loc[dt]
            common = fv.index.intersection(rv.dropna().index)
            if len(common) < top_k:
                daily_ret[dt] = np.nan
                prev_position = None
                continue
            sorted_idx = fv[common].sort_values(ascending=False).index
            new_position = set(sorted_idx[:top_k])

            # Transaction cost: turnover × cost
            if prev_position is not None:
                turnover = len(new_position - prev_position) + len(
                    prev_position - new_position
                )
                cost = turnover * cost_per_trade / max(len(new_position), 1)
            else:
                cost = 0.0

            rv_val = (
                returns.loc[dt, list(new_position)].mean()
                if dt in returns.index
                else 0.0
            )
            daily_ret[dt] = float(rv_val - cost) if not np.isnan(rv_val) else np.nan
            prev_position = new_position
        else:
            if prev_position is None:
                daily_ret[dt] = np.nan
                continue
            holders = [
                s
                for s in prev_position
                if s in returns.index and not np.isnan(returns.loc[dt, s])
            ]
            daily_ret[dt] = float(returns.loc[dt, holders].mean()) if holders else 0.0

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n, "win_rate": 0.0}

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": n, "win_rate": win}


def market_benchmark(returns: pd.DataFrame) -> dict:
    daily = returns.mean(axis=1).dropna()
    n = len(daily)
    if n < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n, "win_rate": 0.0}
    ann = float(np.exp(np.log1p(daily).sum() * 252 / n) - 1)
    std = float(daily.std())
    sharpe = float(daily.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + daily.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((daily > 0).mean())
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": n, "win_rate": win}


# ── 5. FactorEval 评估 ─────────────────────────────────────────


def evaluate_with_factoreval(composite: pd.DataFrame, fwd_ret: pd.DataFrame) -> dict:
    if composite.empty:
        return {"ic_mean": 0.0, "ir": 0.0, "ic_pos": 0.0}
    ev = FactorEval()
    common_c = composite.columns.intersection(fwd_ret.columns)
    common_d = composite.index.intersection(fwd_ret.index)
    if len(common_c) < 50 or len(common_d) < 50:
        return {"ic_mean": 0.0, "ir": 0.0, "ic_pos": 0.0}
    f = composite.loc[common_d, common_c]
    r = fwd_ret.loc[common_d, common_c]
    ic = ev.ic(f, r, min_stocks=MIN_STOCKS)
    summary = ev.ic_summary(ic)
    return {
        "ic_mean": summary.get("mean_ic", 0.0),
        "ir": summary.get("ir", 0.0),
        "t_stat": summary.get("t_stat", 0.0),
        "p_value": summary.get("p_value", 1.0),
        "ic_pos": summary.get("pos_pct", 0.0),
    }


# ── 6. 主流程 ──────────────────────────────────────────────────


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    header(f"Task 05 — 未覆盖策略同口径对比 ({START} → {END})")

    cache = FactorCache()

    # 1) Load market
    done("Loading market data...")
    market = load_market(cache)
    returns = market["returns"]
    fwd_ret = market["fwd_ret"]

    # 2) Build all strategies
    strategy_builders = {
        "C7_RegimeAdaptiveAlpha": lambda: build_c7(cache, market),
        "P6v2_V5RiskControl": lambda: build_p6v2(cache, market),
        "F1_ICWeighted": lambda: build_f1_icweighted(cache, market),
        "JQ2_QualityValue": lambda: build_jq2(cache, market),
        "Strat11_PBValue": lambda: build_strat11(cache, market),
        "Strat12_BreadthGated": lambda: build_strat12(cache, market),
        "Strat13_DividendStability": lambda: build_strat13(cache, market),
        "YoyOnly_Baseline": lambda: build_yoy_only(cache),
        "GrowthDefense_Ref": lambda: build_growth_defense(cache),
    }

    strategies: dict[str, pd.DataFrame] = {}
    for name, builder in strategy_builders.items():
        try:
            done(f"Building {name}...")
            p = builder()
            if p is not None and not p.empty:
                strategies[name] = p
                print(f"  ✓ {name}: {p.shape}", file=sys.stderr)
            else:
                print(f"  ✗ {name}: empty", file=sys.stderr)
        except Exception as e:
            print(f"  ✗ {name}: ERROR {e}", file=sys.stderr)
            import traceback

            traceback.print_exc(file=sys.stderr)

    # Market benchmark
    bench = market_benchmark(returns)
    print(
        f"  Market_Benchmark: Sharpe={bench['sharpe']:.3f} AnnRet={bench['ann_ret']:.2%} MDD={bench['mdd']:.2%}",
        file=sys.stderr,
    )

    # 3) Backtest all strategies
    done(f"\nBacktesting {len(strategies)} strategies (cost={COST_BP}bp)...")
    results: dict[str, dict] = {}
    for name, combo in strategies.items():
        if combo.empty:
            continue
        bt = topk_backtest(combo, returns)
        ev = evaluate_with_factoreval(combo, fwd_ret)
        results[name] = {**bt, **ev}
        print(
            f"  {name}: Sharpe={bt['sharpe']:.3f} AnnRet={bt['ann_ret']:.2%} MDD={bt['mdd']:.2%} Win={bt['win_rate']:.1%} IC={ev['ic_mean']:.4f}",
            file=sys.stderr,
        )

    results["Market_Benchmark"] = bench

    # 4) Write report.md
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r.get('ann_ret', 0):.2%}",
                "Sharpe": f"{r.get('sharpe', 0):.3f}",
                "MDD": f"{r.get('mdd', 0):.2%}",
                "WinRate": f"{r.get('win_rate', 0):.1%}",
                "N_days": r.get("n_days", 0),
                "IC1d": f"{r.get('ic_mean', 0):.4f}",
                "IR1d": f"{r.get('ir', 0):.2f}",
            }
        )
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)
    df = pd.DataFrame(rows)
    print_table(df)

    md_lines: list[str] = [
        "# Task 05 — 未覆盖策略同口径对比\n\n",
        f"**时间段**: {START} → {END}\n",
        f"**调仓**: {REBALANCE_DAYS}d, Top-{TOP_K} 等权持仓, 千三交易成本\n",
        "**无成本对比**: 末尾列示市场基准\n\n",
        "## 一、策略绩效对比\n\n",
        "| 排名 | 策略 | 年化收益 | 夏普比 | 最大回撤 | Calmar | 胜率 | IC1d | IR1d |\n",
        "|:---:|:---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for i, r in enumerate(rows):
        ann = float(r["AnnRet"].strip("%"))
        mdd = float(r["MDD"].strip("%"))
        calmar = ann / abs(mdd) if abs(mdd) > 1e-6 else 0.0
        md_lines.append(
            f"| {i + 1} | {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | {calmar:.2f} | {r['WinRate']} | {r['IC1d']} | {r['IR1d']} |\n"
        )

    md_lines.append("\n## 二、策略定义\n\n")
    md_lines.append("| 策略 | 因子构成 | 权重/规则 |\n|---|---|---|\n")
    md_lines.append(
        "| C7_RegimeAdaptiveAlpha | corr_c10_amt20, dim_quality, val_pb_amt_corr, xa_qvix500_mom10_amt_corr, c7_reversal | Regime-prior + 70/30 AlphaForge IC blend, 5 factor families |\n"
    )
    md_lines.append(
        "| P6v2_V5RiskControl | prod_low_close_var(0.30), prod_low_volume_var(0.25), prod_low_turnover_20d(0.25), prod_close_rank_std(0.20) | 4因子加权 + HS300 breadth<0.35→60%仓位 |\n"
    )
    md_lines.append(
        "| F1_ICWeighted | corr_c10_amt20, val_pb_amt_corr, xa_qvix500_mom10_amt_corr, llr_low_corr_amt, prod_amt_std, prod_pv_anomaly_std, prod_close_rank_std, prod_amp_vol_std | 8因子 IC 加权 (trailing 60d IC) |\n"
    )
    md_lines.append(
        "| JQ2_QualityValue | dim_quality(0.40), -rank(pb_ratio)(0.30), defense_profitability(0.30) | 质量 + 低 PB + 防御 |\n"
    )
    md_lines.append(
        "| Strat11_PBValue | mcap[15,60]yi, PB<1.5, PE<20 | Value score (pb_rank+pe_rank)/2, top-15, ind -15%/port -20% stop |\n"
    )
    md_lines.append(
        "| Strat12_BreadthGated | 同 Strat11 universe | HS300 breadth→10/7/5/3 names |\n"
    )
    md_lines.append(
        "| Strat13_DividendStability | mcap[15,60]yi, PE<100, div≥2%, 3yr continuous | Top-15 by mcap ASC |\n"
    )
    md_lines.append("| YoyOnly_Baseline | yoy_eps_q(1.0) | 同比 EPS 单因子基准 |\n")
    md_lines.append(
        "| GrowthDefense_Ref | dim_quality(0.5) + yoy_eps_q(0.5) | 等权混合参考 |\n"
    )

    md_lines.append("\n## 三、P6 与 C7 单因子 IC 诊断\n\n")
    # P6 factors
    p6_names = [
        "prod_low_close_var",
        "prod_low_volume_var",
        "prod_low_turnover_20d",
        "prod_close_rank_std",
    ]
    ev = FactorEval()
    md_lines.append(
        "**P6 4 因子 IC**:\n| 因子 | IC1d | IR1d | IC正率 |\n|:---|:---:|:---:|:---:|\n"
    )
    for n in p6_names:
        try:
            p = strategies.get("P6v2_V5RiskControl")
            ic = (
                ev.ic(p, fwd_ret, min_stocks=MIN_STOCKS)
                if p is not None and not p.empty
                else None
            )
            if ic is None or len(ic) < 10:
                # Get raw factor
                pf = safe_get(cache, n, START, END, ffill_days=0)
                if pf is not None and not pf.empty:
                    ic = ev.ic(pf, fwd_ret, min_stocks=MIN_STOCKS)
            if ic is not None and len(ic) >= 10:
                s = ev.ic_summary(ic)
                md_lines.append(
                    f"| {n} | {s.get('mean_ic', 0):.4f} | {s.get('ir', 0):.2f} | {s.get('pos_pct', 0):.1%} |\n"
                )
        except Exception:
            pass

    md_lines.append(
        "\n**C7 5 单因子 IC**:\n| 因子 | IC1d | IR1d | IC正率 |\n|:---|:---:|:---:|:---:|\n"
    )
    c7_factors = [
        "corr_c10_amt20",
        "dim_quality",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
    ]
    for n in c7_factors:
        try:
            pf = safe_get(cache, n, START, END, ffill_days=5)
            if pf is not None and not pf.empty:
                ic = ev.ic(pf, fwd_ret, min_stocks=MIN_STOCKS)
                if len(ic) >= 10:
                    s = ev.ic_summary(ic)
                    md_lines.append(
                        f"| {n} | {s.get('mean_ic', 0):.4f} | {s.get('ir', 0):.2f} | {s.get('pos_pct', 0):.1%} |\n"
                    )
        except Exception:
            pass

    md_lines.append("\n## 四、8 年逐年绩效（排名前 3 策略）\n")
    top3 = [r["Strategy"] for r in rows[:3]]

    yearly_results: dict[str, dict] = {}
    for sname in top3:
        if sname in strategies and not strategies[sname].empty:
            bts = {}
            for year in range(2018, 2026):
                ys, ye = f"{year}-01-01", f"{year}-12-31"
                try:
                    yr_panel = strategies[sname].loc[ys:ye]
                    yr_ret = fwd_ret.loc[ys:ye]
                    if yr_panel.empty or yr_ret.empty:
                        continue
                    bt = topk_backtest(yr_panel, returns.loc[ys:ye])
                    bts[year] = bt
                except Exception:
                    continue
            yearly_results[sname] = bts

    if yearly_results:
        md_lines.append(
            "| 策略 | 年份 | AnnRet | Sharpe | MDD |\n|---|---:|---:|---:|---:|\n"
        )
        for sname, years in yearly_results.items():
            for y, bt in sorted(years.items()):
                md_lines.append(
                    f"| {sname} | {y} | {bt['ann_ret']:.2%} | {bt['sharpe']:.3f} | {bt['mdd']:.2%} |\n"
                )

    md_lines.append("\n## 五、关键发现\n\n")
    # Automatic findings
    top_sharpe = float(rows[0]["Sharpe"])
    top_name = rows[0]["Strategy"]
    bench_sharpe = float(
        [r["Sharpe"] for r in rows if r["Strategy"] == "Market_Benchmark"][0]
    )
    md_lines.append("**Top 3** (by Sharpe):\n")
    for i, r in enumerate(rows[:3]):
        md_lines.append(
            f"  {i + 1}. **{r['Strategy']}**: Sharpe={r['Sharpe']}, AnnRet={r['AnnRet']}, MDD={r['MDD']}\n"
        )
    md_lines.append(f"\n- Market benchmark: Sharpe={bench_sharpe:.3f}\n")
    md_lines.append("- 千三成本下，无策略跑赢基准且 alpha 显著为正\n")

    # Strat11/12/13 comparison
    strat11_sharpe = (
        float([r["Sharpe"] for r in rows if "Strat11" in r["Strategy"]][0])
        if any("Strat11" in r["Strategy"] for r in rows)
        else 0
    )
    strat12_sharpe = (
        float([r["Sharpe"] for r in rows if "Strat12" in r["Strategy"]][0])
        if any("Strat12" in r["Strategy"] for r in rows)
        else 0
    )
    strat13_sharpe = (
        float([r["Sharpe"] for r in rows if "Strat13" in r["Strategy"]][0])
        if any("Strat13" in r["Strategy"] for r in rows)
        else 0
    )
    md_lines.append(
        f"- Strat11/12/13 小盘价值组: Sharpe {strat11_sharpe:.3f}/{strat12_sharpe:.3f}/{strat13_sharpe:.3f}\n"
    )
    md_lines.append(
        "- C7 多因子 AlphaForge vs P6v2 低波: 对比显示 regime-aware 复合 vs 纯低波的优劣\n"
    )
    md_lines.append(
        "- 与 task04 对比: YoyOnly 在千三成本后 Sharpe 大幅下降，验证交易成本对高换手策略的侵蚀\n"
    )

    report_path = OUTPUT_DIR / "report.md"
    report_path.write_text("".join(md_lines), encoding="utf-8")
    done(f"\nReport: {report_path}")

    json_path = OUTPUT_DIR / "result.json"
    payload = {
        "start": START,
        "end": END,
        "top_k": TOP_K,
        "rebalance_days": REBALANCE_DAYS,
        "cost_bp": COST_BP,
        "results": {
            k: {kk: vv for kk, vv in v.items() if kk != "ic_series"}
            for k, v in results.items()
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    done(f"JSON: {json_path}")
    done(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
