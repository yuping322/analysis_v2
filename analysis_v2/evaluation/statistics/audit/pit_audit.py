from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass
class PITAuditResult:
    pass_gate: bool
    leakage_score: float
    lookahead_warning: bool
    future_corr_mean: float
    future_corr_std: float
    n_future_dates_leaked: int
    details: dict[str, Any] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_gate": self.pass_gate,
            "leakage_score": self.leakage_score,
            "lookahead_warning": self.lookahead_warning,
            "future_corr_mean": self.future_corr_mean,
            "future_corr_std": self.future_corr_std,
            "n_future_dates_leaked": self.n_future_dates_leaked,
            "failure_reasons": self.failure_reasons,
        }


def run_pit_audit(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    *,
    lookback_warmup: int = 20,
    max_future_corr: float = 0.3,
    max_leak_dates_pct: float = 0.05,
) -> PITAuditResult:
    aligned_factor, aligned_close = _align(factor_panel, close_panel)
    if aligned_factor.empty or aligned_close.empty:
        return PITAuditResult(
            pass_gate=False,
            leakage_score=1.0,
            lookahead_warning=True,
            future_corr_mean=0.0,
            future_corr_std=0.0,
            n_future_dates_leaked=0,
            failure_reasons=["empty data after alignment"],
        )

    future_corrs = _compute_future_correlations(
        aligned_factor, aligned_close, lookback_warmup
    )
    if not future_corrs:
        return PITAuditResult(
            pass_gate=False,
            leakage_score=1.0,
            lookahead_warning=True,
            future_corr_mean=0.0,
            future_corr_std=0.0,
            n_future_dates_leaked=0,
            failure_reasons=["insufficient data for PIT audit"],
        )

    corr_mean = float(np.mean(future_corrs))
    corr_std = float(np.std(future_corrs)) if len(future_corrs) > 1 else 0.0
    n_leaked = sum(1 for c in future_corrs if abs(c) > max_future_corr)
    leak_pct = n_leaked / max(len(future_corrs), 1)
    leakage_score = float(np.clip(leak_pct / max_leak_dates_pct, 0.0, 1.0))

    failures = []
    if abs(corr_mean) > max_future_corr:
        failures.append(f"future correlation {corr_mean:.3f} > {max_future_corr}")
    if leak_pct > max_leak_dates_pct:
        failures.append(
            f"leaked dates {n_leaked}/{len(future_corrs)} ({leak_pct:.1%}) > {max_leak_dates_pct:.0%}"
        )

    return PITAuditResult(
        pass_gate=not failures,
        leakage_score=leakage_score,
        lookahead_warning=bool(failures),
        future_corr_mean=corr_mean,
        future_corr_std=corr_std,
        n_future_dates_leaked=n_leaked,
        failure_reasons=failures,
    )


def _align(
    factor: pd.DataFrame, close: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = factor.copy()
    c = close.copy()
    f.index = pd.to_datetime(f.index)
    c.index = pd.to_datetime(c.index)
    idx = f.index.intersection(c.index).sort_values()
    cols = f.columns.intersection(c.columns)
    return f.loc[idx, cols], c.loc[idx, cols]


def _compute_future_correlations(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    warmup: int,
) -> list[float]:
    returns = close.pct_change(fill_method=None).shift(-1).fillna(0.0)
    common_idx = factor.index.intersection(returns.index)
    if len(common_idx) <= warmup + 5:
        return []
    corrs = []
    for i in range(warmup, len(common_idx)):
        date = common_idx[i]
        f_slice = factor.loc[common_idx[i - warmup : i], :]
        r_slice = returns.loc[common_idx[i - warmup : i], :]
        f_vals = f_slice.values.ravel()
        r_vals = r_slice.values.ravel()
        mask = ~(np.isnan(f_vals) | np.isnan(r_vals))
        f_vals = f_vals[mask]
        r_vals = r_vals[mask]
        if len(f_vals) > 5:
            corr, _ = spearmanr(f_vals, r_vals)
            corrs.append(float(corr) if np.isfinite(corr) else 0.0)
    return corrs
