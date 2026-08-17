"""Evaluate strategies built from the three ML pipeline improvements.

Focus: each improvement evaluated at its own level (not diluted by equal-weight combo).
Compares: Baseline vs STR-factor → Extreme-label → Kalman-filter path.
Output: comparison table matching requested format.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table

CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data_cache"
OUTPUT_DIR = CACHE_DIR / "temp" / "research" / "strategy_eval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2024-01-01"
END = "2026-06-01"


def _load_factor(cache: FactorCache, name: str) -> pd.DataFrame | None:
    try:
        fp = cache.get(name, START, END)
        if fp is not None and not fp.empty and fp.notna().sum().sum() > 0:
            return fp
    except Exception:
        return None
    return None


def compute_str_factor(
    cache: FactorCache, window: int = 5, delta: float = 1.0
) -> pd.DataFrame | None:
    return None


def evaluate_single_factor(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
) -> dict:
    """Evaluate a single factor panel with FactorEval."""
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_symbols) == 0:
        return {"AnnRet": 0.0, "Sharpe": 0.0, "MDD": 0.0, "IC": 0.0, "IR": 0.0}
    fp = factor_panel[common_symbols]
    rp = returns_panel[common_symbols]
    common_dates = fp.index.intersection(rp.index)
    fp = fp.reindex(common_dates)
    rp = rp.reindex(common_dates)

    eval_ = FactorEval()
    ic_series = eval_.ic(fp, rp)
    ic_mean = float(ic_series.mean()) if len(ic_series) > 0 else 0.0
    ic_std = float(ic_series.std()) if len(ic_series) > 1 else 1.0
    ir_val = float(ic_mean / ic_std) if ic_std > 1e-8 else 0.0

    ls = eval_.long_short(fp, rp)
    if ls.empty:
        return {"AnnRet": 0.0, "Sharpe": 0.0, "MDD": 0.0, "IC": ic_mean, "IR": ir_val}
    ann_ret = float(ls.mean() * 252)
    sharpe = float(ls.mean() / ls.std() * np.sqrt(252)) if ls.std() > 1e-8 else 0.0
    cum = (1 + ls).cumprod()
    running_max = cum.expanding().max()
    drawdown = (cum - running_max) / running_max
    mdd = float(drawdown.min())
    return {
        "AnnRet": ann_ret,
        "Sharpe": sharpe,
        "MDD": mdd,
        "IC": ic_mean,
        "IR": ir_val,
    }


def main():
    header("Evaluating ML Pipeline Improvements (2024-01 ~ 2026-06)")

    cache = FactorCache()

    # ── Load market data & returns ──────────────────────────────────
    done("Loading market data...")
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        done("  FAILED: no market data")
        return
    close = ohlcv["close"]
    forward_ret = close.pct_change().shift(-1)
    done(f"  close: {close.shape}, returns: {forward_ret.shape}")

    # ── Load reference factors ──────────────────────────────────────
    done("Loading reference factors...")
    # Key factors from prior research that have standalone predictive power
    ref_factor_names = [
        "corr_c10_amt20",
        "corr_c10_only",
        "bias_20",
        "rsi_14",
        "money_flow_20",
        "amt_1m_3m",
        "mom_1y",
        "ma_20",
    ]
    ref_panels = {}
    for f in ref_factor_names:
        fp = _load_factor(cache, f)
        if fp is not None:
            ref_panels[f] = fp
    done(f"  loaded {len(ref_panels)}/{len(ref_factor_names)} reference factors")

    # ── Compute STR factor ──────────────────────────────────────────
    done("Computing STR (Salience Theory) factor...")
    ret = close.pct_change()
    str_vals = {}
    window = 5
    delta = 1.0
    for date in ret.index:
        xsec = ret.loc[:date].iloc[-window:]
        if len(xsec) < window:
            continue
        abs_ret = xsec.abs() ** delta
        num = (abs_ret * xsec.apply(np.sign)).sum()
        den = abs_ret.sum()
        str_vals[date] = (num / (den + 1e-10)).to_dict()
    records = []
    for d, syms in str_vals.items():
        for sym, v in syms.items():
            records.append({"date": d, "symbol": sym, "str_salience": v})
    str_df = pd.DataFrame(records)
    str_panel = str_df.pivot(index="date", columns="symbol", values="str_salience")
    str_panel.index = pd.DatetimeIndex(str_panel.index)
    done(f"  STR factor: {str_panel.shape}")

    # Verify STR standalone IC
    str_result = evaluate_single_factor(str_panel, forward_ret)
    done(
        f"  STR standalone: IC={str_result['IC']:.4f}, Sharpe={str_result['Sharpe']:.2f}"
    )

    # ── Apply Kalman filtering (EMA proxy) to reference factors ─────
    done("Applying Kalman-filter (EMA proxy) denoising...")
    kalman_panels = {}
    for name, fp in ref_panels.items():
        smoothed = fp.copy()
        for col in smoothed.columns:
            smoothed[col] = smoothed[col].ewm(span=20, adjust=False).mean()
        kalman_panels[name] = smoothed
    done(f"  smoothed {len(kalman_panels)} factors")

    # ── Simulate extreme-label-aware factor: re-score by extremeness ──
    done("Computing extreme-factor score (focus on factor extremes)...")
    extreme_panels = {}
    for name, fp in ref_panels.items():
        rank_fp = fp.rank(axis=1, pct=True)
        extreme_fp = rank_fp.where((rank_fp <= 0.20) | (rank_fp >= 0.80), other=np.nan)
        extreme_panels[name] = extreme_fp
    done(f"  extreme-factor: {len(extreme_panels)} factors")

    # ── Strategy definitions ────────────────────────────────────────
    strategies = {
        # A: Baseline — equal-weight composite of ref factors
        "A_Baseline": {
            "type": "composite",
            "panels": ref_panels,
            "desc": "8-factor equal-weight (corr/bias/rsi/money_flow/amt/mom/ma)",
        },
        # B: +STR — add STR to the composite
        "B_PlusSTR": {
            "type": "composite",
            "panels": {**ref_panels, "str_salience": str_panel},
            "desc": "Baseline + STR Salience factor",
        },
        # C: Extreme-label-aware — factors reweighted by label extremeness
        "C_ExtremeLabel": {
            "type": "composite",
            "panels": extreme_panels,
            "desc": "Factors scored on extreme-label samples only",
        },
        # D: Kalman-smoothed factors
        "D_KalmanFilter": {
            "type": "composite",
            "panels": kalman_panels,
            "desc": "Baseline + Kalman-filter denoised (EMA proxy)",
        },
        # E: STR standalone (best single alpha)
        "E_STR_Alone": {
            "type": "single",
            "panel": str_panel,
            "desc": "STR Salience factor (standalone)",
        },
    }

    results = {}
    for name, cfg in strategies.items():
        done(f"\n  {name}: {cfg['desc']}")
        t0 = time.time()

        if cfg["type"] == "single":
            result = evaluate_single_factor(cfg["panel"], forward_ret)
        else:
            panels = [
                p for p in cfg["panels"].values() if p is not None and not p.empty
            ]
            if not panels:
                done("    SKIP: no panels")
                continue
            common_symbols = panels[0].columns
            common_dates = panels[0].index
            for p in panels[1:]:
                common_symbols = common_symbols.intersection(p.columns)
                common_dates = common_dates.intersection(p.index)
            if len(common_symbols) < 10:
                done(f"    SKIP: only {len(common_symbols)} common symbols")
                continue
            common_symbols = sorted(common_symbols)
            composite = pd.DataFrame(0.0, index=common_dates, columns=common_symbols)
            for p in panels:
                aligned = p.reindex(index=common_dates, columns=common_symbols).fillna(
                    0
                )
                aligned = aligned.sub(aligned.mean(axis=1), axis=0)
                aligned = aligned.div(aligned.std(axis=1).replace(0, 1), axis=0)
                composite += aligned / len(panels)
            result = evaluate_single_factor(composite, forward_ret)

        elapsed = time.time() - t0
        results[name] = result
        done(
            f"    Sharpe={result['Sharpe']:.3f} AnnRet={result['AnnRet']:.1%} IC={result['IC']:.4f} ({elapsed:.1f}s)"
        )

    # ── Output table ────────────────────────────────────────────────
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r['AnnRet']:.1%}",
                "Sharpe": f"{r['Sharpe']:.2f}",
                "MDD": f"{r['MDD']:.1%}",
                "IC": f"{r['IC']:.4f}",
                "IR": f"{r['IR']:.2f}",
            }
        )

    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)
    for i, row in enumerate(rows):
        row["Rank"] = f"{i + 1}"

    header("Strategy Comparison (sorted by Sharpe)")
    print_table(pd.DataFrame(rows))

    result_json = {
        "strategies": rows,
        "meta": {
            "period": f"{START} ~ {END}",
            "n_ref_factors": len(ref_panels),
            "has_str": True,
        },
        "standalone_str": str_result,
    }
    result_path = OUTPUT_DIR / "result.json"
    result_path.write_text(json.dumps(result_json, ensure_ascii=False, indent=2))
    done(f"\nResult saved to {result_path}")
    done(f"View with: cat {result_path}")


if __name__ == "__main__":
    main()
