"""Eval library for the 3-direction incremental screen.

Wraps the project's official APIs (FactorCache, FactorEval,
pool_filters, run_walk_forward_ic) so per-group runners do not have to
touch raw parquets, manual return calcs, or hand-rolled IC.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.pool_filters import filter_by_limit
from analysis_v2.evaluation.statistics.facade import FactorEval
logger = logging.getLogger(__name__)

EVAL = FactorEval()
CACHE = FactorCache()


DEFAULT_START = "2024-01-01"
DEFAULT_END = "2026-07-24"


def load_factor_panel(
    name: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    ffill_days: int = 5,
) -> pd.DataFrame:
    panel = CACHE.get(name, start, end, ffill_days=ffill_days, ohlcv_fallback=False)
    if panel is None or panel.empty:
        return pd.DataFrame()
    if not isinstance(panel.index, pd.DatetimeIndex):
        panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index().sort_index(axis=1)
    return panel


def build_universe_mask(
    close_panel: pd.DataFrame,
    factor_panel: pd.DataFrame,
    min_history: int = 60,
) -> pd.DataFrame:
    common_dates = close_panel.index.intersection(factor_panel.index)
    common_syms = close_panel.columns.intersection(factor_panel.columns)
    close = close_panel.loc[common_dates, common_syms]
    factor = factor_panel.loc[common_dates, common_syms]
    has_price = close.notna()
    no_limit = filter_by_limit(close).notna()
    history = (
        factor.notna().astype(int)
        .rolling(min_history, min_periods=min_history)
        .sum() >= int(min_history * 0.7)
    )
    return (has_price & no_limit & history).astype(bool)


def build_returns_panel(
    close_panel: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 20),
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for h in horizons:
        out[f"fwd_{h}d"] = close_panel.pct_change(periods=h).shift(-h)
    return out


def build_industry_panel(
    industry_meta: pd.DataFrame,
    index_dates: pd.DatetimeIndex,
    symbols: list[str],
) -> pd.DataFrame:
    """Return (date x symbol) sector-code panel (each cell = industry_l1 string).

    ``FactorEval.neutralized_ic`` demean-codes within each sector group, so it
    wants a sector label per cell rather than a one-hot frame.
    """
    if "industry_l1" not in industry_meta.columns:
        return pd.DataFrame(index=index_dates, columns=symbols, dtype=object)
    mapping = industry_meta.set_index("symbol")["industry_l1"]
    aligned = mapping.reindex(symbols).fillna("__other__")
    panel = pd.DataFrame(
        np.tile(aligned.values, (len(index_dates), 1)),
        index=index_dates,
        columns=symbols,
        dtype=object,
    )
    return panel


def factor_panel_quality(panel: pd.DataFrame) -> dict[str, float]:
    if panel is None or panel.empty:
        return {"coverage": 0.0, "nan_ratio": 1.0, "std": 0.0}
    coverage = float(panel.notna().sum().sum() / max(panel.size, 1))
    return {
        "coverage": coverage,
        "nan_ratio": float(1.0 - coverage),
        "std": float(panel.std(skipna=True).mean()),
    }


def _annual_ic(ic: pd.Series) -> dict[str, float]:
    if ic is None or ic.empty:
        return {}
    return {
        f"ic_{y}": float(ic[ic.index.year == y].mean())
        for y in sorted(set(ic.index.year))
    }


def evaluate_factor(
    name: str,
    panel: pd.DataFrame,
    returns: dict[str, pd.DataFrame],
    universe_mask: pd.DataFrame,
    industry_panel: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = (1, 5, 20),
    n_groups: int = 5,
) -> dict[str, Any]:
    if panel is None or panel.empty or not returns:
        return {"name": name, "available": False}
    mask = universe_mask.reindex(index=panel.index, columns=panel.columns).fillna(False)
    panel_masked = panel.where(mask)
    out: dict[str, Any] = {"name": name, "available": True, "horizons": {}}
    out["quality"] = {
        "coverage": float(panel_masked.notna().sum().sum() / max(panel_masked.size, 1)),
        "nan_ratio": float(1.0 - panel_masked.notna().sum().sum() / max(panel_masked.size, 1)),
        "std": float(panel_masked.std(skipna=True).mean()),
    }
    for horizon_key, ret_panel in returns.items():
        h = int(horizon_key.replace("fwd_", "").rstrip("d"))
        ret_aligned = ret_panel.reindex(index=panel.index, columns=panel.columns)
        try:
            ic_series = EVAL.ic(panel_masked, ret_aligned, method="rank", min_stocks=80, signal_delay=1)
        except Exception as exc:
            out["horizons"][f"h{h}"] = {"error": f"ic-fail: {exc}"}
            continue
        if ic_series is None or ic_series.empty:
            out["horizons"][f"h{h}"] = {"error": "ic-empty"}
            continue
        ic_clean = ic_series.dropna()
        ic_summary = EVAL.ic_summary(ic_clean)
        ir_series = EVAL.ir(ic_clean, window=60).dropna()
        try:
            grp = EVAL.group_returns(panel_masked, ret_aligned, n_groups=n_groups, signal_delay=1)
        except Exception:
            grp = None
        try:
            ls = EVAL.long_short(panel_masked, ret_aligned, n_groups=10, signal_delay=1)
        except Exception:
            ls = None
        h_metrics: dict[str, Any] = {
            "n_dates": int(len(ic_clean)),
            "ic_mean": float(ic_clean.mean()),
            "ic_std": float(ic_clean.std()),
            "ic_ir": float(ir_series.mean()) if len(ir_series) > 0 else 0.0,
            "ic_t": float(ic_summary.get("t_stat", 0.0)),
            "ic_p_value": float(ic_summary.get("p_value", 1.0)),
            "ic_pos_pct": float((ic_clean > 0).mean()),
            "annual_ic": _annual_ic(ic_clean),
        }
        if grp is not None and len(grp.columns) > 1:
            if "mean" in grp.columns:
                grp_means = grp["mean"]
                top = float(grp_means.iloc[-1])
                bot = float(grp_means.iloc[0])
            else:
                top = float(grp[grp.columns[-1]].mean())
                bot = float(grp[grp.columns[0]].mean())
            try:
                h_metrics["group_top_minus_bot"] = float(top - bot)
                h_metrics["group_top_annual"] = float(top * 252)
                h_metrics["group_bot_annual"] = float(bot * 252)
            except Exception:
                pass
        if ls is not None and len(ls.dropna()) > 50:
            ls_clean = ls.dropna()
            try:
                sharpe = float(ls_clean.mean() / ls_clean.std() * np.sqrt(252)) if ls_clean.std() > 0 else 0.0
            except Exception:
                sharpe = 0.0
            h_metrics["ls_annualized"] = float(ls_clean.mean() * 252)
            h_metrics["ls_sharpe_annual"] = sharpe
            h_metrics["ls_n_dates"] = int(len(ls_clean))
        if industry_panel is not None and not industry_panel.empty:
            try:
                sec_panel = industry_panel.reindex(index=panel.index, columns=panel.columns).fillna(0)
                ic_neut = EVAL.neutralized_ic(panel_masked, ret_aligned, sec_panel, method="rank", signal_delay=1)
                ic_neut_clean = ic_neut.dropna()
                if len(ic_neut_clean) > 30:
                    h_metrics["ic_neut_industry_mean"] = float(ic_neut_clean.mean())
                    h_metrics["ic_neut_industry_ir"] = (
                        float(ic_neut_clean.mean() / ic_neut_clean.std() * np.sqrt(252))
                        if ic_neut_clean.std() > 0
                        else 0.0
                    )
            except Exception as exc:
                h_metrics["ic_neut_error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
        out["horizons"][f"h{h}"] = h_metrics
    return out


def _slice_ic(panel: pd.DataFrame, ret: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Cross-sectional rank IC between panel & ret within [start, end]."""
    mask = (panel.index > start) & (panel.index <= end)
    if mask.sum() == 0:
        return 0.0
    f = panel.loc[mask]
    r = ret.reindex(index=f.index, columns=f.columns)
    ic_series = EVAL.ic(f, r, method="rank", min_stocks=80, signal_delay=1).dropna()
    return float(ic_series.mean()) if len(ic_series) > 0 else 0.0


def walk_forward_oos(
    name: str,
    factor_panel: pd.DataFrame,
    returns: pd.DataFrame,
    n_splits: int = 3,
    train_days: int = 252,
    test_days: int = 126,
    embargo_days: int = 21,
    cost_bps: float = 15.0,
) -> dict[str, Any]:
    """Manual purged walk-forward: chronological rolling OOS windows with embargo."""
    if factor_panel is None or factor_panel.empty or returns is None or returns.empty:
        return {"name": name, "folds": []}
    factor_panel = factor_panel.sort_index()
    returns = returns.reindex(index=factor_panel.index, columns=factor_panel.columns).sort_index()
    dates = factor_panel.index
    if not isinstance(dates, pd.DatetimeIndex) or len(dates) < train_days + test_days + 1:
        return {"name": name, "folds": [], "oos_ic_mean": 0.0, "reason": "insufficient-history"}
    step = max(int((len(dates) - train_days - test_days) // max(n_splits, 1)), 1)
    fold_metrics: list[dict[str, Any]] = []
    end_train = train_days
    for i in range(n_splits):
        train_start_dt = dates[max(end_train - train_days, 0)]
        train_end_dt = dates[end_train - 1]
        test_start_dt = dates[end_train + embargo_days]
        if end_train + test_days >= len(dates):
            break
        test_end_dt = dates[min(end_train + test_days, len(dates) - 1)]
        train_ic = _slice_ic(factor_panel, returns, dates[max(end_train - train_days - 1, 0)], train_end_dt)
        oos_ic = _slice_ic(factor_panel, returns, test_start_dt, test_end_dt)
        fold_metrics.append({
            "train_start": str(train_start_dt.date()),
            "train_end": str(train_end_dt.date()),
            "test_start": str(test_start_dt.date()),
            "test_end": str(test_end_dt.date()),
            "train_ic": train_ic,
            "oos_ic": oos_ic,
        })
        end_train += step
    oos_arr = np.array([f["oos_ic"] for f in fold_metrics])
    train_arr = np.array([f["train_ic"] for f in fold_metrics])
    out = {
        "name": name,
        "n_folds": len(fold_metrics),
        "oos_ic_mean": float(np.mean(oos_arr)) if len(oos_arr) > 0 else 0.0,
        "oos_ic_std": float(np.std(oos_arr)) if len(oos_arr) > 0 else 0.0,
        "train_ic_mean": float(np.mean(train_arr)) if len(train_arr) > 0 else 0.0,
        "embargo_days": embargo_days,
        "cost_bps_estimate": cost_bps,
        "folds": fold_metrics,
    }
    if len(oos_arr) > 0:
        signs = np.sign(oos_arr)
        out["oos_sign_unanimous"] = bool(abs(signs.sum()) == len(oos_arr))
        out["oos_sign_split"] = {
            "pos": int((signs > 0).sum()),
            "neg": int((signs < 0).sum()),
            "zero": int((signs == 0).sum()),
        }
    if cost_bps > 0 and len(oos_arr) > 0:
        avg_turnover = 0.4
        ic_decay_per_bps = 0.002
        out["oos_ic_cost_adj"] = float(out["oos_ic_mean"] - ic_decay_per_bps * (cost_bps / 10) * (1 + avg_turnover))
    return out


def factor_correlation_vs_baselines(
    candidate_panel: pd.DataFrame,
    baseline_panels: dict[str, pd.DataFrame],
) -> dict[str, float]:
    if candidate_panel is None or candidate_panel.empty or not baseline_panels:
        return {}
    panels = {"candidate": candidate_panel}
    for nm, df in baseline_panels.items():
        if df is None or df.empty:
            continue
        panels[nm] = df
    if len(panels) < 2:
        return {}
    try:
        corr = EVAL.factor_correlation_matrix(panels, method="rank")
    except Exception:
        return {}
    if "candidate" not in corr.columns:
        return {}
    out: dict[str, float] = {}
    for nm in corr.columns:
        if nm == "candidate":
            continue
        try:
            out[nm] = float(corr.loc["candidate", nm])
        except Exception:
            continue
    return out
