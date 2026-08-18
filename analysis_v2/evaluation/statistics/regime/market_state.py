"""
MarketState — v0 rule-based market state classifier.

States (4, v0 pure-2D, frozen after Phase 0):
  1. CLUSTER_UPSIDE (抱团上行): low dispersion + SMB 20d strong positive
  2. ROTATION_SPECULATIVE (轮动/妖股): high dispersion + SMB 20d near-zero/negative
  3. RISK_OFF_DEFENSIVE (普跌避险): high dispersion (moderate) + SMB 20d negative
  4. CALM (平静): default

Validation protocol (Phase 3):
  - Train: 2020-01–2023-12 (thresholds frozen)
  - OOS: 2024-01–2026-12 (run once, never refit)
  - Success: avg duration >= 20d, annual switches <= 6, conditional alpha diff >= 10bp
  - References: docs/market_dimension_analysis.md §Dim14, docs/tasks/backtest.md

Usage:
  # Full validation
  python -m analysis_v2.evaluation.regime.market_state

  # Programmatic
  from analysis_v2.evaluation.statistics.regime.market_state import classify_market_state, MarketState
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from analysis_v2.core.store.normalize import normalize_for_storage

log = logging.getLogger("market_state")

ROOT = Path(__file__).resolve().parents[3]
STATE_PANEL = (
    ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "state_panel.parquet"
)
OUT_DIR = ROOT / "data_cache" / "temp" / "evaluation" / "market_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = OUT_DIR / "state_history.parquet"
OOS_RESULT_FILE = OUT_DIR / "oos_validation.parquet"
ALPHA_FILE = (
    ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "merged_daily_alpha.csv"
)
STATE_LABELS = dict[str, str]
CONDITIONAL_RESULT = list[dict]


class MarketState(Enum):
    CLUSTER_UPSIDE = "cluster_upside"
    ROTATION_SPECULATIVE = "rotation_speculative"
    RISK_OFF_DEFENSIVE = "risk_off_defensive"
    CALM = "calm"

    def label_cn(self) -> str:
        return {
            MarketState.CLUSTER_UPSIDE: "抱团上行",
            MarketState.ROTATION_SPECULATIVE: "轮动/妖股",
            MarketState.RISK_OFF_DEFENSIVE: "普跌避险",
            MarketState.CALM: "平静",
        }[self]

    def smb_action(self) -> str:
        return {
            MarketState.CLUSTER_UPSIDE: "满仓 SMB",
            MarketState.ROTATION_SPECULATIVE: "清仓 SMB",
            MarketState.RISK_OFF_DEFENSIVE: "启用 Defense/CashFlow 过滤",
            MarketState.CALM: "持有 SMB 基准仓位",
        }[self]


@dataclass
class StateConfig:
    z_low_quantile: float = 0.20
    z_high_quantile: float = 0.80
    smb_relative_shift: float = 0.0
    min_state_days: int = 1
    lookback_window: int = 252
    smooth_window: int = 30


def compute_dynamic_thresholds(df: pd.DataFrame, cfg: StateConfig) -> pd.DataFrame:
    """Add rolling quantile columns for dynamic state classification (v0 pure-2D)."""
    df = df.sort_values("date").copy()
    w = cfg.lookback_window
    z_col = "industry_dispersion_z"
    smb_col = "SMB_20d"

    if z_col in df.columns:
        df[f"{z_col}_low"] = (
            df[z_col].rolling(w, min_periods=w // 2).quantile(cfg.z_low_quantile)
        )
        df[f"{z_col}_high"] = (
            df[z_col].rolling(w, min_periods=w // 2).quantile(cfg.z_high_quantile)
        )

    if smb_col in df.columns:
        df[f"{smb_col}_med"] = df[smb_col].rolling(w, min_periods=w // 2).median()
        df[f"{smb_col}_thresh"] = df[f"{smb_col}_med"] + cfg.smb_relative_shift

    return df


def classify_market_state(
    panel: pd.DataFrame,
    config: StateConfig | None = None,
) -> pd.DataFrame:
    """Classify market state using v0 pure-2D rule (dispersion + SMB only)."""
    cfg = config or StateConfig()
    df = compute_dynamic_thresholds(panel.sort_values("date").copy(), cfg)
    states: list[dict] = []
    prev_state = MarketState.CALM

    for _, row in df.iterrows():
        z = pd.to_numeric(row.get("industry_dispersion_z", np.nan), errors="coerce")
        smb = pd.to_numeric(row.get("SMB_20d", np.nan), errors="coerce")

        z_low = pd.to_numeric(
            row.get("industry_dispersion_z_low", np.nan), errors="coerce"
        )
        z_high = pd.to_numeric(
            row.get("industry_dispersion_z_high", np.nan), errors="coerce"
        )
        smb_thresh = pd.to_numeric(row.get("SMB_20d_thresh", np.nan), errors="coerce")

        state = MarketState.CALM
        reason = "default (calm)"

        has_z = not np.isnan(z) and not np.isnan(z_low) and not np.isnan(z_high)
        has_smb = not np.isnan(smb) and not np.isnan(smb_thresh)

        if has_z and has_smb and z <= z_low and smb > smb_thresh:
            state = MarketState.CLUSTER_UPSIDE
            reason = f"z={z:.2f}<={z_low:.2f}(q{cfg.z_low_quantile:.0%}), SMB_20d={smb * 10000:.0f}bp>{smb_thresh * 10000:.0f}bp"
        elif has_z and has_smb and z >= z_high and smb < smb_thresh * 0.5:
            state = MarketState.ROTATION_SPECULATIVE
            reason = f"z={z:.2f}>={z_high:.2f}(q{cfg.z_high_quantile:.0%}), SMB_20d={smb * 10000:.0f}bp<{smb_thresh * 0.5 * 10000:.0f}bp"
        elif has_z and has_smb and z >= z_high * 0.7 and smb < smb_thresh:
            state = MarketState.RISK_OFF_DEFENSIVE
            reason = f"z={z:.2f}>={z_high * 0.7:.2f}(mod-high-disp), SMB_20d={smb * 10000:.0f}bp<{smb_thresh * 10000:.0f}bp"
        else:
            state = MarketState.CALM
            if has_z and has_smb:
                reason = f"z={z:.2f}, SMB_20d={smb * 10000:.0f}bp (no regime triggered)"

        states.append({"date": row["date"], "state": state.value, "reason": reason})
        prev_state = state

    # — return DataFrame with optional short-run smoothing —
    states_df = pd.DataFrame(states)
    if cfg.min_state_days > 1 and len(states_df) > cfg.min_state_days:
        states_df["_state_orig"] = states_df["state"]
        states_df["_run_id"] = (
            states_df["state"] != states_df["state"].shift(1)
        ).cumsum()
        _run_sizes = states_df.groupby("_run_id").size()
        _short = _run_sizes[_run_sizes < cfg.min_state_days].index
        for rid in _short:
            mask = states_df["_run_id"] == rid
            prev_run = states_df.loc[states_df["_run_id"] == rid - 1, "state"]
            if not prev_run.empty:
                states_df.loc[mask, "state"] = prev_run.iloc[-1]
        states_df = states_df.drop(columns=["_state_orig", "_run_id"])
    return states_df


def compute_state_conditional_alpha(
    states: pd.DataFrame,
    alpha: pd.DataFrame,
    dims: list[str] | None = None,
) -> pd.DataFrame:
    merged = states.merge(alpha, on="date", how="inner")
    dims = dims or [c for c in alpha.columns if c not in ("date", "month")]
    groups = merged.groupby("state")
    results: CONDITIONAL_RESULT = []
    for state, group in groups:
        for dim in dims:
            if dim in group.columns:
                vals = group[dim].dropna()
                if len(vals) < 5:
                    continue
                t_stat, p_val = scipy_stats.ttest_1samp(vals, 0)
                results.append(
                    {
                        "state": state,
                        "dimension": dim,
                        "n": len(vals),
                        "mean_alpha_bp": vals.mean() * 10000,
                        "t_stat": t_stat,
                        "p_value": p_val,
                    }
                )
    return pd.DataFrame(results).sort_values(["state", "dimension"])


# ── Validation protocol (Phase 3) ──────────────────────────────────────────


def _load_panel() -> pd.DataFrame:
    return pd.read_parquet(STATE_PANEL)


def _load_alpha() -> pd.DataFrame:
    return pd.read_csv(ALPHA_FILE, parse_dates=["date"])


def _state_duration_stats(states: pd.DataFrame) -> dict:
    runs = states.groupby((states["state"] != states["state"].shift(1)).cumsum())
    durations = runs["date"].agg(["count", "first", "last"])
    n_switches = len(durations)
    years = (states["date"].max() - states["date"].min()).days / 365.25
    return {
        "total_days": len(states),
        "n_switches": n_switches,
        "annual_switches": n_switches / years if years > 0 else n_switches,
        "avg_duration_days": durations["count"].mean(),
        "min_duration_days": durations["count"].min(),
        "max_duration_days": durations["count"].max(),
        "years_covered": round(years, 1),
    }


def _conditional_separation_table(
    states: pd.DataFrame,
    alpha: pd.DataFrame,
    dims: list[str] | None = None,
    min_obs: int = 10,
) -> pd.DataFrame:
    cond = compute_state_conditional_alpha(states, alpha, dims)
    cond = cond[cond["n"] >= min_obs].copy()
    if cond.empty:
        return pd.DataFrame(
            columns=["state", "dimension", "n", "mean_alpha_bp", "t_stat", "p_value"]
        )
    sig = cond["p_value"] < 0.05
    cond["significant"] = sig
    return cond.sort_values(["state", "dimension"])


def _check_success_criteria(dur_stats: dict, cond: pd.DataFrame, label: str) -> dict:
    results: dict = {}
    results[f"{label}/annual_switches"] = dur_stats["annual_switches"]
    results[f"{label}/annual_switches_pass"] = dur_stats["annual_switches"] <= 6
    results[f"{label}/avg_duration_days"] = dur_stats["avg_duration_days"]
    results[f"{label}/avg_duration_pass"] = dur_stats["avg_duration_days"] >= 20

    if not cond.empty:
        smb = cond[cond["dimension"] == "SMB"].copy()
        if len(smb) >= 2:
            max_smb = smb["mean_alpha_bp"].max()
            min_smb = smb["mean_alpha_bp"].min()
            results[f"{label}/smb_alpha_spread_bp"] = max_smb - min_smb
            results[f"{label}/smb_spread_pass"] = (max_smb - min_smb) >= 10

        theme = cond[cond["dimension"] == "Theme"].copy()
        if len(theme) >= 2:
            max_th = theme["mean_alpha_bp"].max()
            min_th = theme["mean_alpha_bp"].min()
            results[f"{label}/theme_alpha_spread_bp"] = max_th - min_th
            results[f"{label}/theme_spread_pass"] = (max_th - min_th) >= 10

    return results


def _smb_timing_sharpe(
    states: pd.DataFrame,
    alpha: pd.DataFrame,
    oneway_cost_bp: float = 15,
    t_plus_delay: int = 0,
) -> dict:
    """Compute SMB timing strategy vs static SMB."""
    merged = states.merge(alpha[["date", "SMB"]], on="date", how="inner").sort_values(
        "date"
    )
    if len(merged) < 20:
        return {"error": "insufficient data"}

    merged["static_smb"] = merged["SMB"]

    smb_signal = 1.0
    state_signals = {
        MarketState.CLUSTER_UPSIDE.value: 1.0,
        MarketState.ROTATION_SPECULATIVE.value: 0.0,
        MarketState.RISK_OFF_DEFENSIVE.value: 0.5,
        MarketState.CALM.value: 0.5,
    }
    merged["target_signal"] = merged["state"].map(state_signals).fillna(0.5)
    merged["prev_signal"] = merged["target_signal"].shift(t_plus_delay).fillna(0.5)
    merged["signal_changed"] = merged["prev_signal"] != merged["prev_signal"].shift(
        1
    ).fillna(merged["prev_signal"].iloc[0])

    cost = oneway_cost_bp / 10000
    merged["timing_smb"] = merged["prev_signal"] * merged["SMB"]
    merged["timing_smb"] -= merged["signal_changed"] * cost

    static = merged["static_smb"].dropna() * 10000
    timed = merged["timing_smb"].dropna() * 10000

    def sharpe(s: pd.Series) -> float:
        return s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0.0

    def max_dd(s: pd.Series) -> float:
        cum = s.cumsum()
        peak = cum.cummax()
        return (cum - peak).min()

    ann_factor = 252
    return {
        "static_mean_bp": static.mean(),
        "timed_mean_bp": timed.mean(),
        "static_sharpe": sharpe(static),
        "timed_sharpe": sharpe(timed),
        "static_max_dd_bp": max_dd(static),
        "timed_max_dd_bp": max_dd(timed),
        "oneway_cost_bp": oneway_cost_bp,
        "t_plus_delay": t_plus_delay,
        "n_trades": int(merged["signal_changed"].sum() // 2),
    }


def _lag_robustness(
    states: pd.DataFrame,
    alpha: pd.DataFrame,
    delays: list[int] | None = None,
) -> pd.DataFrame:
    delays = delays or [0, 1, 3, 5]
    results: list[dict] = []
    for d in delays:
        r = _smb_timing_sharpe(states, alpha, oneway_cost_bp=0, t_plus_delay=d)
        if "error" not in r:
            results.append(
                {
                    "t_plus_delay": d,
                    "static_mean_bp": r["static_mean_bp"],
                    "timed_mean_bp": r["timed_mean_bp"],
                    "static_sharpe": r["static_sharpe"],
                    "timed_sharpe": r["timed_sharpe"],
                }
            )
    return (
        pd.DataFrame(results).sort_values("t_plus_delay") if results else pd.DataFrame()
    )


def _naive_benchmarks(states: pd.DataFrame, alpha: pd.DataFrame) -> dict:
    merged = states.merge(alpha[["date", "SMB"]], on="date", how="inner").sort_values(
        "date"
    )
    if len(merged) < 20:
        return {}

    merged = merged.merge(
        pd.read_parquet(STATE_PANEL)[["date", "volatility_percentile"]],
        on="date",
        how="left",
    )

    static_sharpe = _smb_timing_sharpe(states, alpha, 0, 0).get("static_sharpe", 0)

    # Benchmark 1: vol split (high vol → 0.5 SMB, low vol → 1.0 SMB)
    merged["vol_bench"] = np.where(
        merged["volatility_percentile"].fillna(0.5) > 0.8,
        0.5 * merged["SMB"],
        merged["SMB"],
    )
    vol_sharpe = (
        merged["vol_bench"].mean() / merged["vol_bench"].std() * np.sqrt(252)
        if merged["vol_bench"].std() > 0
        else 0
    )

    return {
        "static_sharpe": static_sharpe,
        "vol_bench_sharpe": vol_sharpe,
        "vol_bench_improvement": vol_sharpe - static_sharpe,
    }


def _log_val(label: str, dur: dict, cond: pd.DataFrame, checks: dict):
    log.info(f"  ── {label} ──")
    log.info(
        f"  days={dur['total_days']}, switches={dur['n_switches']}, "
        f"annual={dur['annual_switches']:.1f} (≤6: {checks.get(f'{label}/annual_switches_pass', '?')}), "
        f"avg_dur={dur['avg_duration_days']:.0f}d (≥20: {checks.get(f'{label}/avg_duration_pass', '?')})"
    )
    for _, r in cond.iterrows():
        sig = "✅" if r.get("significant") else ""
        log.info(
            f"    {r['state']:24s} | {r['dimension']:>10s}: "
            f"{r['mean_alpha_bp']:+.1f}bp (t={r['t_stat']:+.2f}, p={r['p_value']:.4f}) {sig}"
        )
    sp = checks.get(f"{label}/smb_alpha_spread_bp")
    tp = checks.get(f"{label}/theme_alpha_spread_bp")
    if sp is not None:
        log.info(
            f"  SMB spread: {sp:.1f}bp (≥10: {checks.get(f'{label}/smb_spread_pass')})"
        )
    if tp is not None:
        log.info(
            f"  Theme spread: {tp:.1f}bp (≥10: {checks.get(f'{label}/theme_spread_pass')})"
        )


# ── Main validation runner ─────────────────────────────────────────────────


def run_full_validation(config: StateConfig | None = None) -> dict:
    cfg = config or StateConfig()
    panel = _load_panel()
    alpha = _load_alpha()
    key_dims = ["SMB", "Theme", "Defense", "Alpha", "Activity"]

    # Full-period classification
    result = classify_market_state(panel, cfg)
    dur_full = _state_duration_stats(result)  # uses `result` not `states_full`
    cond_full = _conditional_separation_table(result, alpha, key_dims)
    chk_full = _check_success_criteria(dur_full, cond_full, "full")

    log.info("=== Market State v0 — Full-period validation ===")
    _log_val("full", dur_full, cond_full, chk_full)

    # In-sample: 2020-2023
    train_mask = (panel["date"] >= "2020-01-01") & (panel["date"] <= "2023-12-31")
    panel_train = panel[train_mask].copy()
    states_train = classify_market_state(panel_train, cfg)
    dur_train = _state_duration_stats(states_train)
    cond_train = _conditional_separation_table(states_train, alpha, key_dims)
    chk_train = _check_success_criteria(dur_train, cond_train, "train")
    log.info("---")
    _log_val("train", dur_train, cond_train, chk_train)

    # OOS: 2024-2026 (thresholds frozen)
    oos_mask = panel["date"] >= "2024-01-01"
    panel_oos = panel[oos_mask].copy()
    states_oos = classify_market_state(panel_oos, cfg)
    dur_oos = _state_duration_stats(states_oos)
    cond_oos = _conditional_separation_table(states_oos, alpha, key_dims)
    chk_oos = _check_success_criteria(dur_oos, cond_oos, "oos")
    log.info("---")
    _log_val("oos", dur_oos, cond_oos, chk_oos)

    # Lag robustness
    lag = _lag_robustness(states_oos, alpha)
    log.info("  ── Lag robustness (OOS) ──")
    for _, r in lag.iterrows():
        log.info(
            f"    T+{int(r['t_plus_delay']):d}: timed_mean={r['timed_mean_bp']:+.1f}bp, "
            f"sharpe={r['timed_sharpe']:.2f} (static={r['static_sharpe']:.2f})"
        )

    # Economic value (OOS, 15bp cost)
    ec = _smb_timing_sharpe(states_oos, alpha, oneway_cost_bp=15, t_plus_delay=0)
    log.info("  ── Economic value (OOS, 15bp cost) ──")
    log.info(
        f"    static SMB: mean={ec['static_mean_bp']:+.1f}bp, sharpe={ec['static_sharpe']:.2f}"
    )
    log.info(
        f"    timed SMB:  mean={ec['timed_mean_bp']:+.1f}bp, sharpe={ec['timed_sharpe']:.2f}"
    )
    log.info(f"    trades: {ec.get('n_trades', '?')}")

    # Naive benchmarks
    nb = _naive_benchmarks(states_oos, alpha)
    log.info("  ── Naive benchmarks (OOS) ──")
    log.info(f"    static sharpe: {nb.get('static_sharpe', 0):.2f}")
    log.info(f"    vol-split bench sharpe: {nb.get('vol_bench_sharpe', 0):.2f}")

    # Save frozen (immutable) OOS states
    normalize_for_storage(states_oos, preserve_extra=True).to_parquet(
        OOS_RESULT_FILE, index=False
    )
    log.info(f"  OOS states saved to {OOS_RESULT_FILE}")

    return {
        "config": {
            "z_low_quantile": cfg.z_low_quantile,
            "z_high_quantile": cfg.z_high_quantile,
            "smb_relative_shift": cfg.smb_relative_shift,
            "min_state_days": cfg.min_state_days,
            "lookback_window": cfg.lookback_window,
            "smooth_window": cfg.smooth_window,
        },
        "train": {**dur_train, **chk_train},
        "oos": {**dur_oos, **chk_oos},
        "full": {**dur_full, **chk_full},
        "economic": ec,
        "lag": lag.to_dict(orient="records") if not lag.empty else [],
        "benchmarks": nb,
    }


def save_state_history(states: pd.DataFrame):
    normalize_for_storage(states, preserve_extra=True).to_parquet(
        HISTORY_FILE, index=False
    )
    log.info(f"  state history saved to {HISTORY_FILE}")


def main_fit():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    config = StateConfig(min_state_days=1)
    result = run_full_validation(config)

    # Final verdict
    log.info("=== Verdict ===")
    oos = result.get("oos", {})
    all_pass = all(
        [
            oos.get("oos/annual_switches_pass", False),
            oos.get("oos/avg_duration_pass", False),
            oos.get("oos/smb_spread_pass", False),
        ]
    )
    log.info(
        f"  annual_switches ≤6: {oos.get('oos/annual_switches_pass', False)} ({oos.get('oos/annual_switches', '?'):.1f})"
    )
    log.info(
        f"  avg_duration ≥20d:  {oos.get('oos/avg_duration_pass', False)} ({oos.get('oos/avg_duration_days', '?'):.0f}d)"
    )
    log.info(
        f"  SMB spread ≥10bp:   {oos.get('oos/smb_spread_pass', False)} ({oos.get('oos/smb_alpha_spread_bp', '?'):.1f}bp)"
    )
    log.info(f"  ALL PASS: {all_pass}")


if __name__ == "__main__":
    main_fit()
