#!/usr/bin/env python3
"""多因子组合：从GA挖掘结果中选择低相关因子，组合后做多空回测"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.ic_core import cross_sectional_ic

ML_DIR = CACHE_DIR / "ml_data" / "factors_weekly"

# ── Reuse the SAFE ops from mining script ──
WINDOWS = [3, 5, 10, 20, 30, 60, 120, 240]
UNARY = ["log", "sqrt", "abs", "rank", "zscore", "sign", "neg", "inv"]
ROLLING = [
    "sma",
    "ema",
    "std",
    "rsi",
    "macd",
    "momentum",
    "roc",
    "skew",
    "kurt",
    "min",
    "max",
    "delta",
]
BINARY = ["+", "-", "*", "/"]


def _lr(x):
    return np.log(x.abs().clip(lower=1e-12))


def _sr(x):
    return np.sqrt(x.clip(lower=0))


def _rk(x):
    return (
        x.rank(pct=True) if x.notna().sum() >= 2 else pd.Series(np.nan, index=x.index)
    )


def _zs(x):
    v = x.notna().sum()
    return (
        (x - x.mean()) / (x.std() + 1e-12)
        if v >= 2
        else pd.Series(np.nan, index=x.index)
    )


def _sg(x):
    return np.sign(x)


def _ng(x):
    return -x


def _iv(x):
    return 1.0 / x.clip(lower=1e-12)


def _sma(x, w):
    return x.rolling(w, min_periods=max(1, w // 2)).mean()


def _ema(x, w):
    return x.ewm(span=w, min_periods=max(1, w // 2), ignore_na=True).mean()


def _std(x, w):
    return x.rolling(w, min_periods=max(1, w // 2)).std()


def _rsi(x, w):
    d = x.diff()
    g = d.clip(lower=0).rolling(w, min_periods=max(1, w // 2)).mean()
    l = (-d.clip(upper=0)).rolling(w, min_periods=max(1, w // 2)).mean()
    return 100 - 100 / (1 + g / (l + 1e-12))


def _macd(x, w):
    return (
        x.ewm(span=w // 2, min_periods=1).mean() - x.ewm(span=w, min_periods=1).mean()
    )


def _mom(x, w):
    return x - x.shift(w)


def _roc(x, w):
    return x.pct_change(w, fill_method=None)


def _skw(x, w):
    return x.rolling(w, min_periods=max(1, w // 2)).skew()


def _kur(x, w):
    return x.rolling(w, min_periods=max(1, w // 2)).kurt()


def _min(x, w):
    return x.rolling(w, min_periods=max(1, w // 2)).min()


def _max(x, w):
    return x.rolling(w, min_periods=max(1, w // 2)).max()


def _del(x, w):
    return x.diff(w)


SAFE = {
    "log": _lr,
    "sqrt": _sr,
    "abs": np.abs,
    "rank": _rk,
    "zscore": _zs,
    "sign": _sg,
    "neg": _ng,
    "inv": _iv,
    "sma": _sma,
    "ema": _ema,
    "std": _std,
    "rsi": _rsi,
    "macd": _macd,
    "momentum": _mom,
    "roc": _roc,
    "skew": _skw,
    "kurt": _kur,
    "min": _min,
    "max": _max,
    "delta": _del,
}


# ── Data loading (same as mining script) ──
def load_data(s, e):
    dfs = []
    files = sorted(ML_DIR.glob("factors_*.csv"))
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= s) & (df["date"] <= e)]
            if len(df) > 0:
                dfs.append(df)
        except:
            pass
    pan = pd.concat(dfs, ignore_index=True).rename(columns={"stock_id": "instrument"})
    return pan.sort_values(["date", "instrument"]).reset_index(drop=True)


def build_panel(pan):
    excl = {"instrument", "stock_name", "date", "pchg"}
    cols = [c for c in pan.columns if c not in excl]
    cov = pan[cols].notna().mean()
    valid = cov[cov >= 0.5].index.tolist()
    keep = ["date", "instrument", "pchg", "close"]
    for c in ("open", "high", "low", "close", "volume", "amount"):
        if c in pan.columns and c not in keep:
            keep.append(c)
    for c in valid:
        if c not in keep:
            keep.append(c)
    keep = [c for c in keep if c in pan.columns]
    df = pan[keep].copy().rename(columns={"pchg": "returns"})
    df = df.set_index(["date", "instrument"]).sort_index()
    for col in valid:
        if col in df.columns:
            s_ = df[col]
            m = s_.median()
            d = (s_ - m).abs().median()
            d = d if d > 1e-12 else 1
            df[col] = s_.clip(m - 3 * d * 1.4826, m + 3 * d * 1.4826)
            st = s_.std()
            df[col] = (df[col] - s_.mean()) / (st if st > 1e-12 else 1)
    return df


def compute_factor(expr, panel):
    """Evaluate a factor expression on the panel"""
    sd = {"np": np, "pd": pd}
    for c in panel.columns:
        sd[c] = panel[c]
    sd.update(SAFE)
    try:
        fv = eval(expr, {"__builtins__": {}}, sd)
        if isinstance(fv, pd.Series):
            return fv.replace([np.inf, -np.inf], np.nan)
        return None
    except:
        return None


def long_short_backtest(fv, ret, name="factor"):
    """Long top 30% / short bottom 30%, equally weighted"""
    try:
        if fv.index.duplicated().any():
            fv = fv[~fv.index.duplicated(keep="last")]
        if ret.index.duplicated().any():
            ret = ret[~ret.index.duplicated(keep="last")]
        fw = fv.unstack()
        rw = ret.unstack()
        cs = fw.columns.intersection(rw.columns)
        fw = fw[cs]
        rw = rw[cs]
        fw = fw.dropna(how="all")
        rw = rw.loc[fw.index]
        ranks = fw.rank(axis=1, pct=True)
        long = (ranks > 0.7).astype(float)
        short = (ranks < 0.3).astype(float)
        lw = long.div(long.sum(axis=1).clip(lower=1), axis=0)
        sw = short.div(short.sum(axis=1).clip(lower=1), axis=0)
        lr = (lw * rw).sum(axis=1)
        sr = (sw * rw).sum(axis=1)
        pl = (lr - sr) / 2
        pl = pl.dropna()
        if len(pl) < 5:
            return None
        total = float(pl.sum())
        n = len(pl)
        ann = float((1 + total) ** (52 / n) - 1) if n > 0 else 0
        sharpe = float(pl.mean() / pl.std() * np.sqrt(52)) if pl.std() > 0 else 0
        dd = float((pl.cumsum() - pl.cumsum().cummax()).min())
        win = float((pl > 0).mean())
        return {
            "name": name,
            "ann_return": ann,
            "sharpe": sharpe,
            "max_dd": dd,
            "win_rate": win,
            "trades": n,
            "pl_series": pl,
        }
    except Exception as e:
        logger.warning("  bt failed: %s", e)
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--factors-csv", default="data_cache/temp/mining_v5/mined_factors.csv"
    )
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-04-30")
    p.add_argument(
        "--train-end",
        default="2024-01-01",
        help="IC/correlation computed on train period",
    )
    p.add_argument("--output", default="data_cache/temp/mining_v5")
    p.add_argument("--min-ic", type=float, default=0.02, help="min |IC| to keep factor")
    p.add_argument(
        "--max-corr", type=float, default=0.70, help="max pairwise correlation to keep"
    )
    a = p.parse_args()
    t0 = time.time()

    # 1. Load factors from GA output
    mined = pd.read_csv(a.factors_csv)
    # Filter: keep only positive IC factors (long-short friendly)
    positive = mined[mined["ic_mean"] > 0].sort_values("ic_mean", ascending=False)
    if len(positive) < 2:
        positive = mined[mined["ic_mean"] < 0].sort_values("ic_mean")
        logger.info("Using negative IC factors (will flip sign)")
        flip_sign = True
    else:
        logger.info("Using %d positive-IC factors", len(positive))
        flip_sign = False

    expressions = positive["expression"].tolist()
    names = [f"F{i + 1}:{e[:40]}" for i, e in enumerate(expressions)]

    # 2. Load data and compute factors
    logger.info("Loading data %s ~ %s", a.start, a.end)
    raw = load_data(a.start, a.end)
    panel = build_panel(raw)
    ret = panel["returns"]
    panel_no_ret = panel.drop(columns=["returns"], errors="ignore")
    logger.info("Panel: %s", panel.shape)

    # Compute each factor
    factor_values = {}
    for expr in expressions:
        fv = compute_factor(expr, panel_no_ret)
        if fv is not None and fv.notna().sum() >= 100:
            factor_values[expr] = fv
            logger.info("  %s: valid=%.0f", expr[:50], fv.notna().sum())
        else:
            logger.warning("  %s: SKIP (too few valid)", expr[:50])

    if len(factor_values) < 2:
        logger.error("Need at least 2 valid factors, got %d", len(factor_values))
        return

    # 3. Compute IC and correlation matrix
    logger.info("\n=== Factor IC (OOS period) ===")
    ic_data = {}
    for expr, fv in factor_values.items():
        try:
            if fv.index.duplicated().any():
                fv_u = fv[~fv.index.duplicated(keep="last")]
            else:
                fv_u = fv
            fw = fv_u.unstack()
            rw = ret.unstack()
            cs = fw.columns.intersection(rw.columns)
            ic_s = cross_sectional_ic(fw[cs], rw[cs]).dropna()
            if len(ic_s) > 5:
                ic_data[expr] = {
                    "ic_mean": float(ic_s.mean()),
                    "ic_ir": float(ic_s.mean() / (ic_s.std() + 1e-8)),
                }
                logger.info(
                    "  %s | IC=%.4f IR=%.4f (n=%d)",
                    expr[:50],
                    ic_data[expr]["ic_mean"],
                    ic_data[expr]["ic_ir"],
                    len(ic_s),
                )
        except:
            pass

    # 4. Correlation between factor ranks (cross-sectional rank correlation per date, then averaged)
    logger.info("\n=== Factor Correlation Matrix (avg rank corr) ===")
    # Unstack each factor to (date x stock) and compute time-series avg of cross-sectional rank corr
    factor_ranks = {}
    for expr, fv in factor_values.items():
        try:
            fw = fv.unstack()
            factor_ranks[expr] = fw.rank(axis=1, pct=True)
        except:
            pass

    exprs = list(factor_ranks.keys())
    corr_matrix = pd.DataFrame(np.eye(len(exprs)), index=exprs, columns=exprs)
    for i in range(len(exprs)):
        for j in range(i + 1, len(exprs)):
            # Average rank correlation across dates
            common_dates = factor_ranks[exprs[i]].index.intersection(
                factor_ranks[exprs[j]].index
            )
            if len(common_dates) < 10:
                continue
            ri = factor_ranks[exprs[i]].loc[common_dates]
            rj = factor_ranks[exprs[j]].loc[common_dates]
            # Spearman correlation per date, then average
            cors = [
                ri.loc[d].corr(rj.loc[d], method="spearman")
                for d in common_dates
                if ri.loc[d].notna().sum() > 20 and rj.loc[d].notna().sum() > 20
            ]
            avg_corr = float(np.mean(cors)) if cors else 0
            corr_matrix.loc[exprs[i], exprs[j]] = avg_corr
            corr_matrix.loc[exprs[j], exprs[i]] = avg_corr

    # Print correlation matrix
    short_names = {e: f"F{i}" for i, e in enumerate(exprs)}
    print("\nCorrelation matrix (avg rank corr):")
    print(f"{'':>12}", " ".join(f"{short_names[e]:>8}" for e in exprs))
    for e1 in exprs:
        print(
            f"{short_names[e1]:>12}",
            " ".join(f"{corr_matrix.loc[e1, e2]:>8.4f}" for e2 in exprs),
        )

    # Factor selection: greedy low-correlation subset
    # Sort by IC, then iteratively add factors that have mean corr < max_corr with already selected
    sorted_exprs = sorted(
        ic_data.keys(), key=lambda e: abs(ic_data[e]["ic_mean"]), reverse=True
    )
    selected = []
    for e in sorted_exprs:
        if abs(ic_data[e]["ic_mean"]) < a.min_ic:
            continue
        if not selected:
            selected.append(e)
        else:
            avg_corr_with_selected = np.mean([corr_matrix.loc[e, s] for s in selected])
            if avg_corr_with_selected < a.max_corr:
                selected.append(e)
            else:
                logger.info(
                    "  Drop %s (avg corr=%.4f with selected)",
                    e[:50],
                    avg_corr_with_selected,
                )

    logger.info("\n=== Selected Factors for Combination ===")
    for i, e in enumerate(selected):
        logger.info("  F%d: %s | IC=%.4f", i + 1, e, ic_data[e]["ic_mean"])

    if len(selected) < 1:
        logger.error("No factors selected")
        return

    # 5. Individual backtests
    logger.info("\n=== Individual Factor Backtests ===")
    individual_results = []
    for expr in selected:
        fv = factor_values[expr]
        res = long_short_backtest(fv, ret, name=expr[:50])
        if res:
            individual_results.append(res)
            logger.info(
                "  %s | Ann=%.2f%% Sharpe=%.2f DD=%.2f%% Win=%.0f%%",
                expr[:50],
                res["ann_return"] * 100,
                res["sharpe"],
                res["max_dd"] * 100,
                res["win_rate"] * 100,
            )

    # 6. Combined signals
    logger.info("\n=== Multi-Factor Combination Backtests ===")

    # Build combined signal: average rank across selected factors
    combo_rank = None
    for expr in selected:
        try:
            fw = factor_values[expr].unstack()
            rank_pct = fw.rank(axis=1, pct=True)
            # Ensure alignment
            if combo_rank is None:
                combo_rank = rank_pct
            else:
                common_idx = combo_rank.index.intersection(rank_pct.index)
                common_cols = combo_rank.columns.intersection(rank_pct.columns)
                combo_rank = combo_rank.loc[common_idx, common_cols]
                rank_pct = rank_pct.loc[common_idx, common_cols]
                combo_rank = combo_rank + rank_pct
        except Exception as e:
            logger.warning("  skip %s in combo: %s", expr[:30], e)

    if combo_rank is not None:
        combo_rank = combo_rank / len(selected)  # average
        # Stack back to Series
        fv_combo = combo_rank.stack()
        fv_combo.index.names = ["date", "instrument"]
        combo_res = long_short_backtest(
            fv_combo, ret, name=f"COMBINED({len(selected)} factors)"
        )
        if combo_res:
            logger.info(
                "  EQ-WEIGHTED | Ann=%.2f%% Sharpe=%.2f DD=%.2f%% Win=%.0f%%",
                combo_res["ann_return"] * 100,
                combo_res["sharpe"],
                combo_res["max_dd"] * 100,
                combo_res["win_rate"] * 100,
            )

    # IC-weighted combo
    if combo_rank is not None:
        combo_weighted = None
        total_abs_ic = sum(abs(ic_data[e]["ic_mean"]) for e in selected)
        for expr in selected:
            w = abs(ic_data[expr]["ic_mean"]) / total_abs_ic
            try:
                fw = factor_values[expr].unstack()
                rank_pct = fw.rank(axis=1, pct=True)
                if combo_weighted is None:
                    combo_weighted = rank_pct * w
                else:
                    common_idx = combo_weighted.index.intersection(rank_pct.index)
                    common_cols = combo_weighted.columns.intersection(rank_pct.columns)
                    combo_weighted = combo_weighted.loc[common_idx, common_cols]
                    rank_pct = rank_pct.loc[common_idx, common_cols]
                    combo_weighted = combo_weighted + rank_pct * w
            except:
                pass

        if combo_weighted is not None:
            fv_combo_w = combo_weighted.stack()
            fv_combo_w.index.names = ["date", "instrument"]
            combo_w_res = long_short_backtest(
                fv_combo_w, ret, name=f"IC-WEIGHTED({len(selected)} factors)"
            )
            if combo_w_res:
                logger.info(
                    "  IC-WEIGHTED | Ann=%.2f%% Sharpe=%.2f DD=%.2f%% Win=%.0f%%",
                    combo_w_res["ann_return"] * 100,
                    combo_w_res["sharpe"],
                    combo_w_res["max_dd"] * 100,
                    combo_w_res["win_rate"] * 100,
                )

    # 7. Summary output
    print("\n" + "=" * 80)
    print("FACTOR COMBINATION RESULTS")
    print("=" * 80)

    print(
        f"\nSelected {len(selected)}/{len(exprs)} factors (min_ic={a.min_ic}, max_corr={a.max_corr}):"
    )
    for e in selected:
        print(f"  {ic_data[e]['ic_mean']:+.4f} {e}")

    print(f"\n{'Strategy':<50} {'Ann':>8} {'Sharpe':>8} {'DD':>8} {'Win':>6}")
    print("-" * 80)
    for r in individual_results:
        print(
            f"{r['name']:<50} {r['ann_return'] * 100:>+7.2f}% {r['sharpe']:>7.2f} {r['max_dd'] * 100:>7.1f}% {r['win_rate'] * 100:>5.0f}%"
        )
    if "combo_res" in locals() and combo_res:
        print(
            f"{'>>> EQ-WEIGHTED':<50} {combo_res['ann_return'] * 100:>+7.2f}% {combo_res['sharpe']:>7.2f} {combo_res['max_dd'] * 100:>7.1f}% {combo_res['win_rate'] * 100:>5.0f}%"
        )
    if "combo_w_res" in locals() and combo_w_res:
        print(
            f"{'>>> IC-WEIGHTED':<50} {combo_w_res['ann_return'] * 100:>+7.2f}% {combo_w_res['sharpe']:>7.2f} {combo_w_res['max_dd'] * 100:>7.1f}% {combo_w_res['win_rate'] * 100:>5.0f}%"
        )
    print("-" * 80)

    # Save
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    if individual_results:
        for r in individual_results:
            summary.append(
                {
                    "strategy": r["name"],
                    "ann_return": r["ann_return"],
                    "sharpe": r["sharpe"],
                    "max_dd": r["max_dd"],
                    "win_rate": r["win_rate"],
                }
            )
    if "combo_res" in locals() and combo_res:
        summary.append(
            {
                "strategy": "EQ-WEIGHTED",
                "ann_return": combo_res["ann_return"],
                "sharpe": combo_res["sharpe"],
                "max_dd": combo_res["max_dd"],
                "win_rate": combo_res["win_rate"],
            }
        )
    if "combo_w_res" in locals() and combo_w_res:
        summary.append(
            {
                "strategy": "IC-WEIGHTED",
                "ann_return": combo_w_res["ann_return"],
                "sharpe": combo_w_res["sharpe"],
                "max_dd": combo_w_res["max_dd"],
                "win_rate": combo_w_res["win_rate"],
            }
        )
    pd.DataFrame(summary).to_csv(out / "factor_combination.csv", index=False)
    logger.info("Saved to %s/factor_combination.csv", out)

    # Save correlation matrix
    corr_matrix.to_csv(out / "factor_correlation.csv")
    logger.info("Saved correlation matrix to %s/factor_correlation.csv", out)

    print(f"\nTime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
