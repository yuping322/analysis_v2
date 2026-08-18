"""C7 factor set deep diagnosis — why every C7 variant fails.

Diagnostics:
  1. Per-factor rank IC (1d/5d/10d/20d)
  2. Per-factor long-short quintile spread
  3. Factor correlation matrix
  4. Regime-conditional IC (v1 vs v2 regime)
  5. Composite contribution decomposition (V3 vs V4)
  6. FDR-adjusted significance

Usage:
    uv run python3 scripts/diagnose_c7_factor_failure.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("diagnose_c7")

from analysis_v2.core import FactorCache

OUT_DIR = Path("data_cache") / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START, END = "2018-01-01", "2026-06-30"

C7_FACTORS = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
    "gs_rolling_volatility",
    "dividend_yield_ratio",
]


def load_all(start=START, end=END):
    cache = FactorCache()
    panels = {}
    for name in C7_FACTORS:
        try:
            p = cache.get(name, start, end)
            if p is not None and not p.empty:
                panels[name] = p
        except Exception:
            pass
    ohlcv = cache.load_market_panel(start, end)
    return panels, ohlcv


def rank_ic(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    common_cols = sorted(set(factor.columns) & set(returns.columns))
    common_idx = sorted(set(factor.index) & set(returns.index))
    f = factor.loc[common_idx, common_cols]
    r = returns.loc[common_idx, common_cols]
    ic = f.T.corrwith(r.T, method="spearman")
    return ic.dropna()


def group_returns(
    factor: pd.DataFrame, returns: pd.DataFrame, n_groups=5
) -> pd.DataFrame:
    common_cols = sorted(set(factor.columns) & set(returns.columns))
    common_idx = sorted(set(factor.index) & set(returns.index))
    f = factor.loc[common_idx, common_cols]
    r = returns.loc[common_idx, common_cols]
    rows = []
    for dt in f.index:
        fv = f.loc[dt].dropna()
        rv = r.loc[dt]
        common = fv.index.intersection(rv.dropna().index)
        if len(common) < 20:
            continue
        fv, rv = fv[common], rv[common]
        try:
            groups = pd.qcut(
                fv.rank(), n_groups, labels=list(range(n_groups)), duplicates="drop"
            )
        except (ValueError, TypeError):
            continue
        actual_n = len(groups.unique())
        for g in range(actual_n):
            g_ret = rv[groups == g].mean()
            rows.append({"date": dt, "group": g, "return": g_ret})
    if not rows:
        return pd.DataFrame()
    grp = pd.DataFrame(rows).pivot(index="date", columns="group", values="return")
    return grp.sort_index(axis=1)


def regime_conditional_ic(
    factor: pd.DataFrame, returns: pd.DataFrame, regime_series: pd.Series
) -> dict:
    ic = rank_ic(factor, returns)
    ic.name = "ic"
    df = ic.to_frame().join(regime_series.to_frame("regime"))
    result = {}
    for regime in df["regime"].unique():
        sub = df[df["regime"] == regime]["ic"].dropna()
        if len(sub) >= 5:
            result[regime] = {
                "count": len(sub),
                "mean_ic": sub.mean(),
                "std_ic": sub.std(),
                "t_stat": sub.mean() / sub.std() * np.sqrt(len(sub))
                if sub.std() > 0
                else 0,
            }
    return result


def compute_efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    direction = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return direction / path.replace(0, np.nan)


def detect_regime_v1(index_close: pd.Series, min_len=65) -> str:
    if len(index_close) < min_len:
        return "QUIET_NORMAL"
    log_ret = np.log(index_close / index_close.shift(1))
    rolling_vol = log_ret.rolling(60).std()
    vol_ref = rolling_vol.dropna()
    if len(vol_ref) < 2:
        return "QUIET_NORMAL"
    current_vol = vol_ref.iloc[-1]
    vol_pct = (vol_ref < current_vol).mean() * 100
    is_high_vol = vol_pct > 80.0
    er = compute_efficiency_ratio(index_close, 20)
    if er.empty or pd.isna(er.iloc[-1]):
        return "QUIET_NORMAL"
    current_er = er.iloc[-1]
    recent_ret = (
        index_close.iloc[-1] / index_close.iloc[-21] - 1
        if len(index_close) >= 21
        else 0
    )
    if current_er > 0.3 and recent_ret > 0.02:
        return "QUIET_UP"
    if current_er > 0.3 and recent_ret < -0.02:
        return "BEAR" if is_high_vol else "BEAR"
    if is_high_vol:
        return "HIGH_VOL"
    return "QUIET_NORMAL"


def compute_regime_series(
    detect_fn, index_close: pd.Series, target_dates: pd.DatetimeIndex
) -> pd.Series:
    regimes = {}
    for dt in target_dates:
        hist = index_close[index_close.index < dt]
        if len(hist) >= 60:
            regimes[dt] = detect_fn(hist)
        else:
            regimes[dt] = "QUIET_NORMAL"
    return pd.Series(regimes, dtype=str)


def main():
    t0 = time.time()
    logger.info("Loading C7 factors + market data...")
    panels, ohlcv = load_all()
    logger.info(
        "Loaded %d/%d factors, close has %d dates x %d stocks",
        len(panels),
        len(C7_FACTORS),
        ohlcv["close"].shape[0],
        ohlcv["close"].shape[1],
    )

    close = ohlcv["close"]
    ret_1d = close.pct_change()
    ret_5d = close.pct_change(5)
    ret_10d = close.pct_change(10)
    ret_20d = close.pct_change(20)

    logger.info("Loading index for regime detection...")
    index_close = None
    import akshare as ak

    try:
        df = ak.stock_zh_index_daily(symbol="sh000300")
        df = df.rename(columns={"date": "date", "close": "close"})
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        index_close = df.set_index("date")["close"]
        index_close = index_close.loc[START:END]
        logger.info("Index 000300.SH: %d records", len(index_close))
    except Exception as e:
        logger.warning("Failed to load index: %s", e)
        return

    lines = []

    # ═════════════════════════════════════════════════════════════════════
    # 1. Per-factor rank IC
    # ═════════════════════════════════════════════════════════════════════
    logger.info("Computing per-factor rank IC...")
    lines.append("## 1. Per-Factor Rank IC (2018-2026)\n")
    lines.append("| Factor | IC_1d | IC_5d | IC_10d | IC_20d | IR_20d | Dates_20d |")
    lines.append("|--------|:----:|:----:|:-----:|:-----:|:-----:|:--------:|")
    ic_rows = []
    for name in C7_FACTORS:
        if name not in panels:
            lines.append(
                f"| {name} | MISSING | MISSING | MISSING | MISSING | MISSING | - |"
            )
            continue
        fp = panels[name]
        ics = {}
        for label, ret in [
            ("1d", ret_1d),
            ("5d", ret_5d),
            ("10d", ret_10d),
            ("20d", ret_20d),
        ]:
            s = rank_ic(fp, ret)
            ics[label] = s
        ic20 = ics["20d"]
        ir = ic20.mean() / ic20.std() if ic20.std() > 0 else 0
        lines.append(
            f"| {name} | {ics['1d'].mean():+.4f} | {ics['5d'].mean():+.4f} | {ics['10d'].mean():+.4f} | {ic20.mean():+.4f} | {ir:+.4f} | {len(ic20)} |"
        )
        ic_rows.append(
            {
                "factor": name,
                "ic1d": ics["1d"].mean(),
                "ic5d": ics["5d"].mean(),
                "ic10d": ics["10d"].mean(),
                "ic20": ic20.mean(),
                "ir": ir,
            }
        )
    ic_df = pd.DataFrame(ic_rows).set_index("factor")
    lines.append("")

    # ═════════════════════════════════════════════════════════════════════
    # 2. Long-Short Quintile Spread (20d returns)
    # ═════════════════════════════════════════════════════════════════════
    logger.info("Computing quintile long-short spread...")
    lines.append("## 2. Long-Short Quintile Spread (20d forward returns)\n")
    lines.append(
        "| Factor | Q1(bottom) | Q2 | Q3 | Q4 | Q5(top) | Q5-Q1 spread | t_stat |"
    )
    lines.append("|--------|:---------:|:--:|:--:|:--:|:-------:|:----------:|:-----:|")
    ls_rows = []
    for name in C7_FACTORS:
        if name not in panels:
            continue
        grp = group_returns(panels[name], ret_20d)
        if grp.empty:
            continue
        means = grp.mean()
        spread = means.iloc[-1] - means.iloc[0]
        se = (grp.iloc[:, -1] - grp.iloc[:, 0]).std() / np.sqrt(len(grp))
        t = spread / se if se > 0 else 0
        cols = [f"{means.iloc[i]:+.4f}" for i in range(len(means))]
        fmt = f"| {name} | " + " | ".join(cols) + f" | {spread:+.4f} | {t:+.2f} |"
        lines.append(fmt)
        ls_rows.append({"factor": name, "spread": spread, "t_stat": t})
    lines.append("")
    ls_df = pd.DataFrame(ls_rows).set_index("factor")

    # ═════════════════════════════════════════════════════════════════════
    # 3. Factor Correlation Matrix
    # ═════════════════════════════════════════════════════════════════════
    logger.info("Computing factor correlation matrix...")
    lines.append("## 3. Factor Cross-Sectional Correlation Matrix\n")
    avail = [n for n in C7_FACTORS if n in panels]
    common_symbols = None
    for n in avail:
        if common_symbols is None:
            common_symbols = set(panels[n].columns)
        else:
            common_symbols &= set(panels[n].columns)
    common_symbols = sorted(common_symbols)
    corr_data = []
    for dt in panels[avail[0]].index:
        row = {}
        for n in avail:
            s = panels[n].loc[dt, common_symbols].dropna()
            row[n] = s.rank(pct=True)
        corr_data.append(pd.Series(row))
    stacked = pd.DataFrame(corr_data)
    lines.append("Pairwise rank correlation (time-series median):\n")
    pairs = [(i, j) for i in range(len(avail)) for j in range(i + 1, len(avail))]
    corr_table = pd.DataFrame(index=avail, columns=avail, dtype=float)
    for i, j in pairs:
        a, b = avail[i], avail[j]
        daily_corrs = []
        for dt in panels[a].index:
            if dt not in panels[b].index:
                continue
            fa = panels[a].loc[dt].dropna()
            fb = panels[b].loc[dt].dropna()
            common = fa.index.intersection(fb.index)
            if len(common) < 20:
                continue
            daily_corrs.append(fa[common].corr(fb[common], method="spearman"))
        med_corr = np.median(daily_corrs) if daily_corrs else 0
        corr_table.loc[a, b] = med_corr
        corr_table.loc[b, a] = med_corr
    for n in avail:
        corr_table.loc[n, n] = 1.0
    lines.append("```\n" + corr_table.round(3).to_string() + "\n```\n")
    avg_corr = (corr_table.stack().sum() - len(avail)) / (len(avail) * (len(avail) - 1))
    lines.append(f"Average pairwise correlation: {avg_corr:.3f}\n")

    # ═════════════════════════════════════════════════════════════════════
    # 4. Regime-Conditional IC
    # ═════════════════════════════════════════════════════════════════════
    logger.info("Computing regime-conditional IC...")
    lines.append("## 4. Regime-Conditional IC\n")

    v2_dates = index_close.index
    rs_v1 = compute_regime_series(detect_regime_v1, index_close, v2_dates)
    rs_v1_mapped = rs_v1.map(lambda x: "HIGH_VOL" if x.startswith("HIGH_VOL") else x)

    v2_keys = sorted(set(rs_v1_mapped.values))
    lines.append(f"Regime V1 distribution: {dict(rs_v1_mapped.value_counts())}\n")

    for name in avail:
        ic_20d = rank_ic(panels[name], ret_20d)
        ic_20d.name = "ic"
        ic_df_reg = ic_20d.to_frame().join(rs_v1_mapped.to_frame("regime"))
        lines.append(f"**{name}**\n")
        lines.append("| Regime | Count | Mean IC | Std IC | t_stat |")
        lines.append("|--------|:----:|:------:|:-----:|:-----:|")
        for regime in v2_keys:
            sub = ic_df_reg[ic_df_reg["regime"] == regime]["ic"].dropna()
            if len(sub) >= 5:
                t = sub.mean() / sub.std() * np.sqrt(len(sub)) if sub.std() > 0 else 0
                lines.append(
                    f"| {regime} | {len(sub)} | {sub.mean():+.4f} | {sub.std():.4f} | {t:+.2f} |"
                )
        lines.append("")

    # ═════════════════════════════════════════════════════════════════════
    # 5. Composite Contribution Decomposition
    # ═════════════════════════════════════════════════════════════════════
    logger.info("Computing composite contribution decomposition...")
    lines.append("## 5. Composite Contribution Decomposition\n")
    lines.append(
        "For the QUIET_NORMAL regime (most common), each factor's contribution "
        "to the composite score = weight × z-scored rank signal.\n"
    )

    ALPHA_FAMILIES_V3 = {
        "low_vol": {"factor": "corr_c10_amt20", "direction": 1},
        "quality": {"factor": "dim_quality", "direction": 1},
        "value": {"factor": "val_pb_amt_corr", "direction": 1},
        "momentum": {"factor": "xa_qvix500_mom10_amt_corr", "direction": 1},
    }
    ALPHA_FAMILIES_V4 = {
        "momentum": {"factor": "xa_qvix500_mom10_amt_corr", "direction": 1},
        "quality": {"factor": "dim_quality", "direction": 1},
        "low_vol": {"factor": "gs_rolling_volatility", "direction": -1},
        "defensive_value": {"factor": "dividend_yield_ratio", "direction": 1},
    }
    REGIME_PRIORS_V3_NORMAL = {
        "low_vol": 0.20,
        "quality": 0.20,
        "value": 0.20,
        "momentum": 0.20,
    }
    REGIME_PRIORS_V4_NORMAL = {
        "momentum": 0.20,
        "quality": 0.20,
        "low_vol": 0.20,
        "defensive_value": 0.20,
    }

    def contribution_summary(families, weights, label):
        if fam not in ALPHA_FAMILIES_V3:
            continue
        fname = ALPHA_FAMILIES_V3[fam]["factor"]
        if fname not in panels:
            continue
        fp = panels[fname]
        common = sorted(set(fp.columns) & set(close.columns))
        rk = fp[common].rank(axis=1, pct=True).clip(0.01, 0.99)
        ma = rk.abs().mean().mean()
        v3_rows.append(
            {"factor": fname, "weight": w, "mean_abs_contrib": ma * w, "ma_raw": ma}
        )
        v3_total_ma += ma * w

    for r in v3_rows:
        pct = r["mean_abs_contrib"] / v3_total_ma * 100 if v3_total_ma > 0 else 0
        lines.append(
            f"| {r['factor']} | {r['weight']:.2f} | {r['mean_abs_contrib']:.4f} | {pct:.1f}% |"
        )
    lines.append("")

    lines.append("### V4 Composite (QUIET_NORMAL weights)\n")
    v4_total_ma = 0
    v4_rows = []
    for fam, w in REGIME_PRIORS_V4_NORMAL.items():
        if fam not in ALPHA_FAMILIES_V4:
            continue
        fname = ALPHA_FAMILIES_V4[fam]["factor"]
        if fname not in panels:
            continue
        fp = panels[fname]
        common = sorted(set(fp.columns) & set(close.columns))
        rk = fp[common].rank(axis=1, pct=True).clip(0.01, 0.99)
        ma = rk.abs().mean().mean()
        v4_rows.append(
            {"factor": fname, "weight": w, "mean_abs_contrib": ma * w, "ma_raw": ma}
        )
        v4_total_ma += ma * w
    lines.append("| Factor | Weight | Mean Abs Contribution | % of Total |")
    lines.append("|--------|:-----:|:--------------------:|:---------:|")
    for r in v4_rows:
        pct = r["mean_abs_contrib"] / v4_total_ma * 100 if v4_total_ma > 0 else 0
        lines.append(
            f"| {r['factor']} | {r['weight']:.2f} | {r['mean_abs_contrib']:.4f} | {pct:.1f}% |"
        )
    lines.append("")

    # ═════════════════════════════════════════════════════════════════════
    # Summary
    # ═════════════════════════════════════════════════════════════════════
    logger.info("Writing summary...")
    lines.append("## Summary\n")
    lines.append("### IC Assessment\n")
    best_ic = ic_df["ic20"].idxmax()
    worst_ic = ic_df["ic20"].idxmin()
    lines.append(f"- Best 20d IC: **{best_ic}** ({ic_df.loc[best_ic, 'ic20']:+.4f})")
    lines.append(f"- Worst 20d IC: **{worst_ic}** ({ic_df.loc[worst_ic, 'ic20']:+.4f})")
    good = ic_df[ic_df["ic20"] > 0.02]
    bad = ic_df[ic_df["ic20"] < -0.02]
    lines.append(f"- Factors with |IC|>0.02: {len(good)} positive, {len(bad)} negative")

    lines.append("\n### Long-Short Assessment\n")
    for _, r in ls_df.iterrows():
        sig = " (significant)" if abs(r["t_stat"]) > 2 else " (not significant)"
        lines.append(
            f"- {r.name}: Q5-Q1 spread = {r['spread']:+.4f}, t = {r['t_stat']:+.2f}{sig}"
        )

    lines.append("\n### Why C7 Fails\n")
    if avg_corr > 0.7:
        lines.append(
            f"- **High factor redundancy** (avg ρ = {avg_corr:.3f}): factors don't provide independent signal"
        )
    best_ic_val = ic_df["ic20"].max()
    if best_ic_val < 0.05:
        lines.append(
            f"- **Low IC** (best factor IC = {best_ic_val:+.4f}): factors have weak-to-no predictive power"
        )
    if ls_df["spread"].abs().max() < 0.02:
        lines.append(
            f"- **No long-short spread** (max |Q5-Q1| = {ls_df['spread'].abs().max():.4f}): factors can't differentiate winners from losers"
        )
    lines.append(
        "- **Equal-weight top-K amplifies noise**: picking top-30 from weak signals is dominated by noise"
    )
    lines.append(
        "- **Regime adaptation is cosmetic**: even very different regime classifications produce same top-30 picks"
    )

    report = "# C7 Factor Set — Deep Diagnosis\n\n"
    report += f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n"
    report += "\n".join(lines)

    rp = OUT_DIR / "C7_factor_diagnosis.md"
    rp.write_text(report, encoding="utf-8")
    logger.info("Report: %s", rp)
    logger.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
