#!/usr/bin/env python3
"""
Beta Factor Search — Systematic factor discovery for ETF rotation (Beta layer).

Goal: Find which factors and combinations actually produce robust Beta returns
across multiple market regimes.

Approach:
  1. Test each factor INDIVIDUALLY across 8 walk-forward windows
  2. Test smart hypothesis-driven combinations
  3. Report which factors actually have predictive power
  4. Identify regime dependence per factor

Key question: is risk_mom20 actually the best, or is there a better combination?
"""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_START = "2020-04-01"
DATA_END = "2026-06-30"

WINDOWS = [
    {
        "name": "w1_2022crash",
        "train": ("2020-06-01", "2021-12-31"),
        "test": ("2022-01-01", "2022-12-31"),
    },
    {
        "name": "w2_2022bear",
        "train": ("2021-01-01", "2022-06-30"),
        "test": ("2022-07-01", "2023-06-30"),
    },
    {
        "name": "w3_2023bottom",
        "train": ("2021-06-01", "2022-12-31"),
        "test": ("2023-01-01", "2023-12-31"),
    },
    {
        "name": "w4_2024recovery",
        "train": ("2022-01-01", "2023-06-30"),
        "test": ("2023-07-01", "2024-06-30"),
    },
    {
        "name": "w5_2024rally",
        "train": ("2022-06-01", "2023-12-31"),
        "test": ("2024-01-01", "2024-12-31"),
    },
    {
        "name": "w6_2025",
        "train": ("2023-01-01", "2024-06-30"),
        "test": ("2024-07-01", "2025-06-30"),
    },
    {
        "name": "w7_2025_2026",
        "train": ("2023-06-01", "2024-12-31"),
        "test": ("2025-01-01", "2025-12-31"),
    },
    {
        "name": "w8_2026",
        "train": ("2024-01-01", "2025-06-30"),
        "test": ("2025-07-01", "2026-06-30"),
    },
]

COMM = 0.0005
SLIP_E = 0.0005
ETF_COST = COMM * 2 + SLIP_E * 2
BETA_TOP_N = 3

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/factor_search_beta_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

# ═══════════════════════════════════════════════════════════════════════════════
# Factor Computation
# ═══════════════════════════════════════════════════════════════════════════════


def _risk_mom(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def _r2(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return 1 - ss_res / ss_tot
    except np.linalg.LinAlgError:
        return np.nan


def _volume_ratio(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr: np.ndarray) -> float:
    if len(arr) < 15:
        return np.nan
    deltas = np.diff(arr)
    gains = np.maximum(deltas, 0)
    losses = -np.minimum(deltas, 0)
    avg_g = np.mean(gains[-14:])
    avg_l = np.mean(losses[-14:])
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


def compute_beta_scores(close, volume, config, hs300_close=None):
    """Compute beta factor composite score. Returns (composite_df, {factor_name: df})."""
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif factor == "mom20":
            fv = close / close.shift(20) - 1
            fv = fv.clip(-1, 10)
        elif factor == "mom60":
            fv = close / close.shift(60) - 1
            fv = fv.clip(-1, 10)
        elif factor == "mom10":
            fv = close / close.shift(10) - 1
            fv = fv.clip(-1, 10)
        elif factor == "lowvol_20d":
            vol = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "lowvol_60d":
            vol = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "r2_20d":
            fv = close.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif factor == "volume_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_volume_ratio, raw=True)
            else:
                continue
        elif factor == "rsi_14":
            fv = close.rolling(20, min_periods=16).apply(_rsi, raw=True)
            fv = (fv - 50) / 50
        elif factor == "rel_strength":
            if hs300_close is not None:
                etf_ret = close / close.shift(20) - 1
                bench_ret = hs300_close / hs300_close.shift(20) - 1
                fv = etf_ret.sub(bench_ret, axis=0)
            else:
                continue
        else:
            continue

        if factor in ("lowvol_20d", "lowvol_60d"):
            result[factor] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[factor] = fv.rank(axis=1, pct=True).fillna(0)

    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score, result


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest & Metrics
# ═══════════════════════════════════════════════════════════════════════════════


def run_beta_backtest(etf_close, beta_scores):
    """Simple Beta backtest using pre-computed scores."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        if positions:
            dret = 0.0
            for item, weight in positions:
                if today in etf_close.index and yesterday in etf_close.index:
                    p_ret = (
                        etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1
                    )
                    dret += weight * p_ret if np.isfinite(p_ret) else 0.0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal_dates:
            top = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            if top:
                w = 1.0 / len(top)
                if positions:
                    nav.iloc[i] *= 1 - ETF_COST
                positions = [(e, w) for e in top]
    return nav


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    if len(nav) < 5:
        return {}
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {}
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    result = {
        "ann_ret": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
    }
    if bench is not None:
        brets = bench.pct_change().dropna()
        ix = rets.index.intersection(brets.index)
        ex = rets.loc[ix] - brets.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(brets)) - 1
        result["ir"] = round(ir, 4)
        result["bench_ann"] = round(bench_ann, 4)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Factor definitions
# ═══════════════════════════════════════════════════════════════════════════════

INDIVIDUAL_FACTORS = OrderedDict(
    [
        ("risk_mom20", {"risk_mom20": 1.0}),
        ("mom20", {"mom20": 1.0}),
        ("mom60", {"mom60": 1.0}),
        ("mom10", {"mom10": 1.0}),
        ("lowvol_20d", {"lowvol_20d": 1.0}),
        ("lowvol_60d", {"lowvol_60d": 1.0}),
        ("r2_20d", {"r2_20d": 1.0}),
        ("volume_20d", {"volume_20d": 1.0}),
        ("rsi_14", {"rsi_14": 1.0}),
        ("rel_strength", {"rel_strength": 1.0}),
    ]
)

COMBINATIONS = OrderedDict(
    [
        # Baseline
        ("v3_simple", {"risk_mom20": 1.0}),
        (
            "v3_enhanced",
            {
                "mom20": 0.20,
                "mom60": 0.10,
                "rel_strength": 0.20,
                "rsi_14": 0.15,
                "lowvol_20d": 0.15,
                "volume_20d": 0.10,
                "mom10": 0.10,
            },
        ),
        # Momentum focused
        ("mom_ensemble", {"mom20": 0.50, "mom60": 0.30, "mom10": 0.20}),
        ("mom_plus_rel", {"mom20": 0.50, "rel_strength": 0.50}),
        # Quality trend
        ("trend_quality", {"mom20": 0.40, "lowvol_20d": 0.30, "r2_20d": 0.30}),
        (
            "trend_boosted",
            {"mom20": 0.35, "rel_strength": 0.20, "r2_20d": 0.25, "lowvol_20d": 0.20},
        ),
        # Mean reversion blend
        ("trend_rev", {"mom20": 0.50, "rsi_14": 0.25, "lowvol_20d": 0.25}),
        # Multi-factor with dominance
        ("risk_mom_dom", {"risk_mom20": 0.50, "rel_strength": 0.25, "r2_20d": 0.25}),
        ("mom_lowvol", {"mom20": 0.40, "lowvol_20d": 0.30, "r2_20d": 0.30}),
        ("momentum_reversal", {"mom20": 0.40, "rsi_14": 0.30, "volume_20d": 0.30}),
        ("lowvol_value", {"lowvol_20d": 0.50, "lowvol_60d": 0.50}),
    ]
)


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_etf_data(start, end):
    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{start}' AND date <= '{end}'
        """).fetchdf()
    df = df.drop_duplicates(["date", "symbol"])
    close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    volume = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    print(f"  ETFs: {close.shape}")
    return close, volume


def load_hs300():
    df = C.execute(f"""SELECT etf_code AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code = '510300.SH' AND date >= '{DATA_START}' AND date <= '{DATA_END}'
    """).fetchdf()
    df = df.drop_duplicates(subset=["date"])
    return df.set_index("date")["close"].sort_index()


# ═══════════════════════════════════════════════════════════════════════════════


def slice_panel(p, ps, pe):
    return p.loc[ps:pe]


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    print("=" * 70)
    print("BETA FACTOR SEARCH — Systematic Discovery for ETF Rotation")
    print("=" * 70)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    print(f"  Individual factors: {len(INDIVIDUAL_FACTORS)}")
    print(f"  Combinations: {len(COMBINATIONS)}")
    print()

    # Load data
    print("[1/3] Loading ETF data + HS300 benchmark...")
    etf_close_full, etf_volume_full = load_etf_data(DATA_START, DATA_END)
    hs300_close_full = load_hs300()
    print(f"  Dates: {len(etf_close_full)}")

    # Pre-compute ALL individual factor scores once for full range
    print("\n[2/3] Pre-computing individual factor scores...")
    factor_scores = {}  # {config_name: composite_score_df}
    factor_components = {}  # {factor_name: score_df}

    # First compute all individual factors
    for fname, fconfig in INDIVIDUAL_FACTORS.items():
        score, comps = compute_beta_scores(
            etf_close_full, etf_volume_full, fconfig, hs300_close_full
        )
        factor_scores[fname] = score
        for k, v in comps.items():
            factor_components[k] = v
        print(f"    {fname:15s}: {score.shape}")

    # Then compute composite combinations
    for cname, cconfig in COMBINATIONS.items():
        if cname in ("v3_simple", "risk_mom20"):
            factor_scores[cname] = factor_scores.get(
                "risk_mom20", factor_scores.get("risk_mom20")
            )
        elif len(cconfig) == 1 and list(cconfig.keys())[0] in factor_components:
            # Single factor from individual set
            factor_scores[cname] = factor_scores[list(cconfig.keys())[0]]
        else:
            # Composite: use stored component scores
            score = pd.DataFrame(
                0.0, index=etf_close_full.index, columns=etf_close_full.columns
            )
            has_data = False
            for factor, w in cconfig.items():
                if factor in factor_components:
                    score += factor_components[factor] * w
                    has_data = True
            if has_data:
                factor_scores[cname] = score
            else:
                # Fall back to computing directly
                score, _ = compute_beta_scores(
                    etf_close_full, etf_volume_full, cconfig, hs300_close_full
                )
                factor_scores[cname] = score
        print(f"    {cname:15s}: {factor_scores[cname].shape}")

    # Run walk-forward for all configurations
    print(
        f"\n[3/3] Running 8-window walk-forward for {len(factor_scores)} configurations..."
    )
    print(
        f"  This will run {len(factor_scores) * 8} backtests ({len(factor_scores)} configs × 8 windows × 2 IS/OOS)"
    )
    print()

    results = {}  # {config_name: {window_name: {IS_metrics, OOS_metrics}}}
    all_metrics = {}  # {config_name_window_phase: metrics_dict}

    for cname, cscore in factor_scores.items():
        results[cname] = {}

        for _wi, win in enumerate(WINDOWS):
            wn = win["name"]
            ts, te = win["train"]
            vs, ve = win["test"]

            ef_train = slice_panel(etf_close_full, ts, te)
            ef_test = slice_panel(etf_close_full, vs, ve)
            sc_train = slice_panel(cscore, ts, te)
            sc_test = slice_panel(cscore, vs, ve)
            hsc_train = slice_panel(hs300_close_full, ts, te)
            hsc_test = slice_panel(hs300_close_full, vs, ve)

            # IS
            nav = run_beta_backtest(ef_train, sc_train)
            m_is = compute_metrics(nav, hsc_train)
            all_metrics[f"{cname}_{wn}_IS"] = m_is

            # OOS
            nav = run_beta_backtest(ef_test, sc_test)
            m_oos = compute_metrics(nav, hsc_test)
            all_metrics[f"{cname}_{wn}_OOS"] = m_oos

            results[cname][wn] = {"IS": m_is, "OOS": m_oos}

    # ── Aggregation ──

    print("\n" + "=" * 130)
    print("RESULTS — Factor Search Summary")
    print("=" * 130)

    # First: Individual factor ranking
    print("\n[INDIVIDUAL FACTORS — Average OOS Sharpe Across 8 Windows]")
    print(
        f"{'Factor':<20} {'AvgShp':>8} {'StdShp':>8} {'AnnRet%':>8} {'Calmar':>8} {'Win%':>6} {'BeatHS%':>8}"
    )
    print("-" * 64)

    individual_rows = []
    for fname in INDIVIDUAL_FACTORS:
        oos_sharpe_list = []
        oos_ann_list = []
        oos_calmar_list = []
        beats_hs300 = 0
        total = 0

        for win in WINDOWS:
            wn = win["name"]
            key = f"{fname}_{wn}_OOS"
            if key in all_metrics:
                m = all_metrics[key]
                oos_sharpe_list.append(m.get("sharpe", 0))
                oos_ann_list.append(m.get("ann_ret", 0))
                oos_calmar_list.append(m.get("calmar", 0))
                bench_ann = m.get("bench_ann", 0)
                if m.get("ann_ret", 0) > max(bench_ann, 0):
                    beats_hs300 += 1
                total += 1

        if total > 0:
            avg_shp = float(np.mean(oos_sharpe_list))
            std_shp = float(np.std(oos_sharpe_list))
            avg_ann = float(np.mean(oos_ann_list))
            avg_calmar = float(np.mean(oos_calmar_list))
            pos_win = sum(1 for s in oos_sharpe_list if s > 0)
            win_rate = pos_win / total
            beat_rate = beats_hs300 / total
            individual_rows.append(
                {
                    "name": fname,
                    "avg_shp": avg_shp,
                    "std_shp": std_shp,
                    "avg_ann": avg_ann,
                    "avg_calmar": avg_calmar,
                    "win_rate": win_rate,
                    "beat_rate": beat_rate,
                }
            )

    # Sort by avg OOS Sharpe
    individual_rows.sort(key=lambda r: r["avg_shp"], reverse=True)
    for r in individual_rows:
        print(
            f"{r['name']:<20} {r['avg_shp']:>+7.3f}  {r['std_shp']:>7.3f}  {r['avg_ann'] * 100:>+6.1f}%  {r['avg_calmar']:>7.3f}  {r['win_rate']:>5.0%}  {r['beat_rate']:>7.0%}"
        )

    # Combinations ranking
    print("\n[COMBINATIONS — Average OOS Sharpe Across 8 Windows]")
    print(
        f"{'Combination':<20} {'AvgShp':>8} {'StdShp':>8} {'AnnRet%':>8} {'Calmar':>8} {'Win%':>6} {'BeatHS%':>8}"
    )
    print("-" * 64)

    combo_rows = []
    for cname in COMBINATIONS:
        oos_sharpe_list = []
        oos_ann_list = []
        oos_calmar_list = []
        beats_hs300 = 0
        total = 0

        for win in WINDOWS:
            wn = win["name"]
            key = f"{cname}_{wn}_OOS"
            if key in all_metrics:
                m = all_metrics[key]
                oos_sharpe_list.append(m.get("sharpe", 0))
                oos_ann_list.append(m.get("ann_ret", 0))
                oos_calmar_list.append(m.get("calmar", 0))
                bench_ann = m.get("bench_ann", 0)
                if m.get("ann_ret", 0) > max(bench_ann, 0):
                    beats_hs300 += 1
                total += 1

        if total > 0:
            avg_shp = float(np.mean(oos_sharpe_list))
            std_shp = float(np.std(oos_sharpe_list))
            avg_ann = float(np.mean(oos_ann_list))
            avg_calmar = float(np.mean(oos_calmar_list))
            pos_win = sum(1 for s in oos_sharpe_list if s > 0)
            win_rate = pos_win / total
            beat_rate = beats_hs300 / total
            combo_rows.append(
                {
                    "name": cname,
                    "avg_shp": avg_shp,
                    "std_shp": std_shp,
                    "avg_ann": avg_ann,
                    "avg_calmar": avg_calmar,
                    "win_rate": win_rate,
                    "beat_rate": beat_rate,
                }
            )

    combo_rows.sort(key=lambda r: r["avg_shp"], reverse=True)
    for r in combo_rows:
        print(
            f"{r['name']:<20} {r['avg_shp']:>+7.3f}  {r['std_shp']:>7.3f}  {r['avg_ann'] * 100:>+6.1f}%  {r['avg_calmar']:>7.3f}  {r['win_rate']:>5.0%}  {r['beat_rate']:>7.0%}"
        )

    # ── Per-window detail for top 5 ──
    print("\n[TOP 5 CONFIGS — Per-Window OOS Sharpe]")
    top5 = combo_rows[:5]
    header = f"{'Config':<20}"
    for win in WINDOWS:
        header += f" {win['name']:>15}"
    header += "  Avg"
    print(header)
    print("-" * len(header))

    for r in top5:
        row = f"{r['name']:<20}"
        cname = r["name"]
        for win in WINDOWS:
            wn = win["name"]
            key = f"{cname}_{wn}_OOS"
            if key in all_metrics:
                row += f" {all_metrics[key].get('sharpe', 0):>+8.3f}  "
            else:
                row += f" {'N/A':>10} "
        row += f" {r['avg_shp']:>+7.3f}"
        print(row)

    # ── Detailed per-window for ALL combos ──
    print("\n[FULL PER-WINDOW — All Configs OOS Sharpe]")
    header2 = f"{'Config':<20}"
    for win in WINDOWS:
        header2 += f" {win['name']:>8}"
    header2 += "  Avg"
    print(header2)
    print("-" * len(header2))

    for r in combo_rows + individual_rows:
        cname = r["name"]
        row = f"{cname:<20}"
        for win in WINDOWS:
            wn = win["name"]
            key = f"{cname}_{wn}_OOS"
            if key in all_metrics:
                row += f" {all_metrics[key].get('sharpe', 0):>+7.3f}"
            else:
                row += f" {'N/A':>8}"
        row += f" {r['avg_shp']:>+7.3f}"
        print(row)

    # ── Key Insights ──
    print("\n" + "=" * 100)
    print("KEY INSIGHTS")
    print("=" * 100)

    # Best individual factor
    if individual_rows:
        best_ind = individual_rows[0]
        print(
            f"\n  Best single factor: {best_ind['name']} (Avg OOS Sharpe {best_ind['avg_shp']:+.3f})"
        )

    # Best combination
    if combo_rows:
        best_combo = combo_rows[0]
        worst_combo = combo_rows[-1]
        print(
            f"  Best combination:  {best_combo['name']} (Avg OOS Sharpe {best_combo['avg_shp']:+.3f})"
        )
        print(
            f"  Worst combination: {worst_combo['name']} (Avg OOS Sharpe {worst_combo['avg_shp']:+.3f})"
        )

    # Compare v3_simple vs best
    v3_row = next((r for r in combo_rows if r["name"] == "v3_simple"), None)
    if v3_row and combo_rows:
        print(f"\n  v3_simple (baseline): Avg OOS Sharpe {v3_row['avg_shp']:+.3f}")
        print(
            f"  Best improvement:     {best_combo['avg_shp'] - v3_row['avg_shp']:+.3f} Sharpe points"
        )

        if best_combo["avg_shp"] > v3_row["avg_shp"] + 0.1:
            print("  ✅ Significant improvement over baseline!")
        elif best_combo["avg_shp"] > v3_row["avg_shp"]:
            print("  ⚠️  Marginal improvement over baseline.")
        else:
            print("  ❌ No configuration meaningfully beats risk_mom20 alone.")

    # Regime analysis
    print("\n  [Regime Dependence — Best Config]")
    if combo_rows:
        best = combo_rows[0]
        std_shp = best["std_shp"]
        avg_shp = best["avg_shp"]
        if abs(avg_shp) > 0:
            ratio = std_shp / abs(avg_shp)
            print(f"    σ/μ ratio: {ratio:.1f}x")
            if ratio > 2:
                print("    Status: HIGH regime dependence — not deployable as-is")
            elif ratio > 1:
                print("    Status: MODERATE regime dependence")
            else:
                print("    Status: LOW regime dependence — robust across regimes")

    # Which factors have positive average Sharpe?
    pos_factors = [r for r in individual_rows if r["avg_shp"] > 0]
    neg_factors = [r for r in individual_rows if r["avg_shp"] <= 0]
    print("\n  Factors with positive avg OOS Sharpe:")
    for r in pos_factors:
        print(
            f"    ✅ {r['name']:15s} (Sharpe {r['avg_shp']:+.3f}, Win {r['win_rate']:.0%}, BeatHS {r['beat_rate']:.0%})"
        )
    print("  Factors with negative avg OOS Sharpe:")
    for r in neg_factors:
        print(f"    ❌ {r['name']:15s} (Sharpe {r['avg_shp']:+.3f})")

    # ── Save ──
    print(f"\n{'=' * 60}")
    print(f"Total time: {time.time() - t0:.0f}s")
    print(f"Saved: {OUT}")

    result_data = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_individual_factors": len(INDIVIDUAL_FACTORS),
            "n_combinations": len(COMBINATIONS),
        },
        "individual_factors": individual_rows,
        "combinations": combo_rows,
        "per_window": {k: v for k, v in all_metrics.items() if isinstance(v, dict)},
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)

    print("Done.")


if __name__ == "__main__":
    main()
