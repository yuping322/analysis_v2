"""R1: Reversal Factor IC Scan — definitive single-factor comparison.

Compares three reversal/momentum factor definitions across all relevant
lookback windows and forward return horizons on A-shares:

  - Factor A:  -close.pct_change(w)              (negated ROC = reversal)
  - Factor B:  +close.pct_change(w)              (momentum, baseline)
  - Factor C:  -(slope * R^2) of log(close)~t    (negated, 聚宽 strategy)

For every (lookback w, forward horizon h) pair, computes:
  - cross-sectional Spearman IC per day
  - mean IC, IR (mean/std), t-stat, p-value, hit-rate
  - min stocks per cross-section = 100

Period: 2020-01-01 .. 2026-06-30
Output: data_cache/temp/reports/r1_reversal_scan/report.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.factor_cache import FactorCache

# ───────────────────────── Config ─────────────────────────
START = "2020-01-01"
END = "2026-06-30"
LOOKBACKS = [3, 5, 10, 15, 20, 25, 30, 40, 60]
HORIZONS = [1, 3, 5, 10, 15, 20, 30]
MIN_STOCKS = 100
OUT_DIR = Path("data_cache/temp/reports/r1_reversal_scan")


# ───────────────────────── Data ───────────────────────────
def load_close_panel() -> pd.DataFrame:
    cache = FactorCache()
    panels = cache.load_market_panel(START, END, columns=["close"])
    close = panels["close"]
    # filter illiquid columns: require ≥ 50% non-NaN coverage
    non_nan_frac = close.notna().mean()
    close = close.loc[:, non_nan_frac >= 0.5]
    print(f"[load] close panel: {close.shape[0]} dates × {close.shape[1]} symbols")
    return close


# ───────────────────────── Factor definitions ─────────────
def factor_neg_pct(close: pd.DataFrame, w: int) -> pd.DataFrame:
    """Factor A: -close.pct_change(w) — negated ROC reversal."""
    return -close.pct_change(w)


def factor_pos_pct(close: pd.DataFrame, w: int) -> pd.DataFrame:
    """Factor B: +close.pct_change(w) — momentum baseline."""
    return close.pct_change(w)


def factor_neg_slope_r2(close: pd.DataFrame, w: int) -> pd.DataFrame:
    """Factor C: -(slope * R^2) of log(close) ~ time regression, per stock per day."""
    log_close = np.log(close)
    vals = log_close.to_numpy(dtype=float, copy=True)
    n, _n_cols = vals.shape

    out = np.full_like(vals, np.nan)

    x_arr = np.arange(w, dtype=float)
    x_mean = x_arr.mean()
    xc = x_arr - x_mean
    ss_xx = (xc**2).sum()
    ann_factor = 252.0

    for t in range(w - 1, n):
        window = vals[t - w + 1 : t + 1]  # (w, n_cols)
        if window.shape[0] != w:
            continue
        bad = np.isnan(window).any(axis=0)
        y_mean = np.nanmean(window, axis=0)
        yc = window - y_mean[None, :]
        ss_xy = np.nansum(xc[:, None] * yc, axis=0)
        slope = ss_xy / ss_xx
        ss_yy = np.nansum(yc**2, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = (ss_xy**2) / (ss_xx * ss_yy)
            r2 = np.where(ss_yy <= 0, np.nan, r2)
        out[t] = -(slope * ann_factor) * r2
        out[t, bad] = np.nan

    return pd.DataFrame(out, index=log_close.index, columns=log_close.columns)


# ───────────────────────── Forward returns ────────────────
def forward_returns(close: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day return: close.shift(-h) / close - 1."""
    return close.shift(-h) / close - 1


# ───────────────────────── IC stats ────────────────────────
def cross_section_ic(factor: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Daily cross-sectional Spearman IC, vectorized."""
    # align
    common = factor.index.intersection(fwd.index)
    f = factor.loc[common]
    r = fwd.loc[common]
    # rank cross-section per day (column-wise across symbols → axis=1)
    fr = f.rank(axis=1, pct=True)
    rr = r.rank(axis=1, pct=True)
    # cov(rank_x, rank_y) / (std_x * std_y) per row = per date
    # use mean-centered products
    fr_c = fr.sub(fr.mean(axis=1), axis=0)
    rr_c = rr.sub(rr.mean(axis=1), axis=0)
    num = (fr_c * rr_c).sum(axis=1)
    den_x = np.sqrt((fr_c**2).sum(axis=1))
    den_y = np.sqrt((rr_c**2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = num / (den_x * den_y)
    ic = ic.replace([np.inf, -np.inf], np.nan)

    # require min stocks per cross-section
    n_valid = f.notna().sum(axis=1)
    return ic.where(n_valid >= MIN_STOCKS, np.nan)


def ic_stats(ic: pd.Series) -> dict:
    ic_clean = ic.dropna()
    n = len(ic_clean)
    if n < 5:
        return {
            "n_dates": n,
            "mean_ic": np.nan,
            "ir": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "hit_rate": np.nan,
        }
    mean_ic = float(ic_clean.mean())
    std_ic = float(ic_clean.std(ddof=1))
    ir = mean_ic / std_ic if std_ic > 0 else np.nan
    se = std_ic / np.sqrt(n)
    t_stat = mean_ic / se if se > 0 else np.nan
    p_value = (
        2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1)) if not np.isnan(t_stat) else np.nan
    )
    hit_rate = float((ic_clean > 0).mean())
    return {
        "n_dates": n,
        "mean_ic": mean_ic,
        "ir": ir,
        "t_stat": t_stat,
        "p_value": p_value,
        "hit_rate": hit_rate,
    }


# ───────────────────────── Main ───────────────────────────
def main() -> None:
    t0 = time.time()
    print(f"[r1] loading close panel {START} → {END} ...")
    close = load_close_panel()

    # pre-compute all forward returns
    print("[r1] precomputing forward returns ...")
    fwd_returns = {h: forward_returns(close, h) for h in HORIZONS}

    # factor family to evaluate
    families = {
        "A_neg_pct": lambda c, w: factor_neg_pct(c, w),
        "B_pos_pct": lambda c, w: factor_pos_pct(c, w),
        "C_neg_slopeR2": lambda c, w: factor_neg_slope_r2(c, w),
    }

    # results: family → (lookback, horizon) → stats
    all_results: dict[str, dict[tuple[int, int], dict]] = {}

    for fam_name, fam_fn in families.items():
        print(f"\n[r1] === family {fam_name} ===")
        fam_t0 = time.time()
        all_results[fam_name] = {}
        for w in LOOKBACKS:
            print(f"  computing factor w={w} ...")
            f = fam_fn(close, w)
            for h in HORIZONS:
                ic = cross_section_ic(f, fwd_returns[h])
                stats_d = ic_stats(ic)
                all_results[fam_name][(w, h)] = stats_d
            print(f"    done w={w} ({time.time() - fam_t0:.1f}s)")
        print(f"[r1] family {fam_name} done in {time.time() - fam_t0:.1f}s")

    # ── Build report ──
    print("\n[r1] building report ...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "report.md"
    json_path = OUT_DIR / "result.json"

    lines: list[str] = []
    lines.append("# R1 — Reversal Factor IC Scan")
    lines.append("")
    lines.append(f"- **Period**: {START} → {END}")
    lines.append(
        f"- **Universe**: All A-shares with ≥50% non-NaN coverage; min {MIN_STOCKS} stocks per cross-section"
    )
    lines.append(f"- **Lookback windows**: {LOOKBACKS}")
    lines.append(f"- **Forward horizons**: {HORIZONS}")
    lines.append("- **Factor families**:")
    lines.append("  - **A** = `-close.pct_change(w)`  (negated ROC, **reversal**)")
    lines.append("  - **B** = `+close.pct_change(w)`  (momentum, baseline)")
    lines.append(
        "  - **C** = `-(slope × R²)` of `log(close)~time` (annualized × 252, negated; 聚宽 style)"
    )
    lines.append(
        "- **IC**: cross-sectional Spearman, per-trading-day; mean IC, IR (mean/std), t-stat, p-value, hit-rate"
    )
    lines.append("")
    lines.append("## Methodology notes")
    lines.append("")
    lines.append(
        "- **A vs C**: Factor A uses simple arithmetic ROC over the window. Factor C regresses `log(close)` on `[0..w-1]` per stock-day, then takes `slope × R²` (annualized ×252), negated. R² weighting penalizes noisy trends; A-shares commonly have low-R² noisy segments where C dampens signal — so A may not strictly dominate C."
    )
    lines.append(
        "- **Negation**: A and C are negated so that **positive factor → lower future return** (reversal reading). B is the same magnitude with opposite sign, serving as a sanity check (B IC should be ≈ −A IC)."
    )
    lines.append("")

    for fam_name in families.keys():
        lines.append(f"## Family {fam_name} — IC heatmap (rows=lookback, cols=horizon)")
        lines.append("")
        lines.append("### Mean IC")
        lines.append("")
        # table
        header = (
            "| lookback \\ horizon | " + " | ".join(str(h) for h in HORIZONS) + " |"
        )
        lines.append(header)
        lines.append("|" + "---|" * (len(HORIZONS) + 1))
        for w in LOOKBACKS:
            row = [f"**w={w}**"]
            for h in HORIZONS:
                v = all_results[fam_name].get((w, h), {}).get("mean_ic", np.nan)
                row.append(f"{v:+.4f}" if not np.isnan(v) else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines.append("### IR (mean/std)")
        lines.append("")
        lines.append(header)
        lines.append("|" + "---|" * (len(HORIZONS) + 1))
        for w in LOOKBACKS:
            row = [f"**w={w}**"]
            for h in HORIZONS:
                v = all_results[fam_name].get((w, h), {}).get("ir", np.nan)
                row.append(f"{v:+.3f}" if not np.isnan(v) else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines.append("### t-stat")
        lines.append("")
        lines.append(header)
        lines.append("|" + "---|" * (len(HORIZONS) + 1))
        for w in LOOKBACKS:
            row = [f"**w={w}**"]
            for h in HORIZONS:
                v = all_results[fam_name].get((w, h), {}).get("t_stat", np.nan)
                row.append(f"{v:+.2f}" if not np.isnan(v) else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines.append("### Hit-rate (fraction IC>0)")
        lines.append("")
        lines.append(header)
        lines.append("|" + "---|" * (len(HORIZONS) + 1))
        for w in LOOKBACKS:
            row = [f"**w={w}**"]
            for h in HORIZONS:
                v = all_results[fam_name].get((w, h), {}).get("hit_rate", np.nan)
                row.append(f"{v:.3f}" if not np.isnan(v) else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # ── Best per-family ──
    lines.append("## Best (window, horizon) per family")
    lines.append("")
    lines.append(
        "Ranked by |t-stat| (sign must match the family's economic direction):"
    )
    lines.append("")
    lines.append(
        "| Family | Best (w, h) | Mean IC | IR | t-stat | p-value | Hit-rate |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    summary_best = {}
    for fam_name in families.keys():
        # for A and C: positive IC is the reversal signal; pick max t-stat
        # for B (momentum): negative IC; pick min t-stat (most negative)
        items = []
        for (w, h), s in all_results[fam_name].items():
            t = s.get("t_stat", np.nan)
            if np.isnan(t):
                continue
            items.append((w, h, s))
        if not items:
            continue
        if fam_name == "B_pos_pct":
            items.sort(key=lambda x: x[2]["t_stat"])  # most negative t first
            best_w, best_h, best_s = items[0]
        else:
            items.sort(key=lambda x: -x[2]["t_stat"])  # most positive t first
            best_w, best_h, best_s = items[0]
        summary_best[fam_name] = (best_w, best_h, best_s)
        lines.append(
            f"| {fam_name} | (w={best_w}, h={best_h}) | "
            f"{best_s['mean_ic']:+.4f} | {best_s['ir']:+.3f} | "
            f"{best_s['t_stat']:+.2f} | {best_s['p_value']:.2e} | "
            f"{best_s['hit_rate']:.3f} |"
        )
    lines.append("")

    # ── Verdict ──
    a_best = summary_best.get("A_neg_pct")
    c_best = summary_best.get("C_neg_slopeR2")
    lines.append("## Verdict: Does simple negated ROC (A) beat slope×R² (C)?")
    lines.append("")
    if a_best and c_best:
        aw, ah, as_ = a_best
        cw, ch, cs_ = c_best
        a_t = as_["t_stat"]
        c_t = cs_["t_stat"]
        a_ic = as_["mean_ic"]
        c_ic = cs_["mean_ic"]
        if a_t > c_t and a_ic > c_ic:
            verdict = (
                f"**Yes — A wins.** A's best (w={aw}, h={ah}) gives "
                f"IC={a_ic:+.4f}, t={a_t:+.2f} vs C's best (w={cw}, h={ch}) "
                f"IC={c_ic:+.4f}, t={c_t:+.2f}. The simple negated ROC dominates."
            )
        elif c_t > a_t and c_ic > a_ic:
            verdict = (
                f"**No — C wins.** C's best (w={cw}, h={ch}) gives "
                f"IC={c_ic:+.4f}, t={c_t:+.2f} vs A's best (w={aw}, h={ah}) "
                f"IC={a_ic:+.4f}, t={a_t:+.2f}. The 聚宽-style slope×R² dominates."
            )
        else:
            verdict = (
                f"**Mixed.** A best: (w={aw}, h={ah}) IC={a_ic:+.4f} t={a_t:+.2f}; "
                f"C best: (w={cw}, h={ch}) IC={c_ic:+.4f} t={c_t:+.2f}. "
                f"A has higher IC; C has higher |t| (or vice versa). "
                f"No unambiguous winner; consider Robustness check."
            )
        lines.append(verdict)
        lines.append("")
        lines.append("**Interpretation**:")
        lines.append("")
        if a_ic > c_ic:
            lines.append(
                "- The simple arithmetic `-pct_change(w)` captures reversal more directly because A-share reversal is largely driven by short-term retail herding + ±10% limit-up/down mechanics — pure return magnitude is the most actionable signal, and R² weighting actually *damps* the extreme-momentum stocks that reverse most."
            )
        else:
            lines.append(
                "- The slope×R² weighting provides noise filtering — A-shares have many trending/noisy segments and R² helps select 'genuine' trends. Pure ROC can be confused by ±10% limit moves that look like strong momentum but are mechanically extended."
            )
        lines.append(
            f"- The best lookback for A-share reversal is **w={aw if a_ic > c_ic else cw}**, optimal forward horizon **h={ah if a_ic > c_ic else ch}**."
        )
        lines.append("")

    # ── Best overall ranking ──
    lines.append("## Top-15 (family, w, h) by |t-stat|")
    lines.append("")
    lines.append(
        "| Rank | Family | w | h | Mean IC | IR | t-stat | p-value | Hit-rate |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    flat = []
    for fam_name in families.keys():
        for (w, h), s in all_results[fam_name].items():
            t = s.get("t_stat", np.nan)
            if np.isnan(t):
                continue
            flat.append((fam_name, w, h, s))
    # rank by abs(t) but report sign — for reversal reading we expect A,C positive t and B negative
    flat.sort(key=lambda x: -abs(x[3]["t_stat"]))
    for i, (fam_name, w, h, s) in enumerate(flat[:15], 1):
        lines.append(
            f"| {i} | {fam_name} | {w} | {h} | "
            f"{s['mean_ic']:+.4f} | {s['ir']:+.3f} | "
            f"{s['t_stat']:+.2f} | {s['p_value']:.2e} | "
            f"{s['hit_rate']:.3f} |"
        )
    lines.append("")

    # Write files
    report_text = "\n".join(lines)
    report_path.write_text(report_text, encoding="utf-8")

    # JSON serialization
    json_results = {
        fam: {f"{w}_{h}": s for (w, h), s in d.items()}
        for fam, d in all_results.items()
    }
    json_path.write_text(
        json.dumps(json_results, indent=2, default=float), encoding="utf-8"
    )

    elapsed = time.time() - t0
    print(f"\n[r1] DONE in {elapsed:.1f}s")
    print(f"[r1] report → {report_path}")
    print()
    print("=" * 80)
    print(report_text)
    print("=" * 80)


if __name__ == "__main__":
    main()
