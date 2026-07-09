from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import ks_2samp

if TYPE_CHECKING:
    import pandas as pd


class FactorDriftDetector:
    """KS-test based drift detection for factor distributions.

    Compares live feature distribution to reference (training) distribution.
    Per-feature KS test; a feature is "drifted" if p_value < threshold.
    Global drift = proportion of drifted features > alert_pct.
    """

    def __init__(
        self,
        ref_features: pd.DataFrame,
        threshold: float = 0.05,
        alert_pct: float = 0.30,
    ):
        self.ref = ref_features
        self.threshold = threshold
        self.alert_pct = alert_pct

    def check(self, live: pd.DataFrame) -> dict:
        common = self.ref.columns.intersection(live.columns)
        if len(common) == 0:
            return {"n_features": 0, "n_drifted": 0, "drift_detected": True}
        results = {}
        for col in common:
            r = self.ref[col].dropna()
            live_col = live[col].dropna()
            if len(r) < 5 or len(live_col) < 5:
                continue
            stat, p = ks_2samp(r, live_col)
            results[col] = {"ks_stat": float(stat), "p_value": float(p)}
        n_drifted = sum(1 for v in results.values() if v["p_value"] < self.threshold)
        n_total = len(results)
        return {
            "n_features": n_total,
            "n_drifted": n_drifted,
            "drift_pct": n_drifted / max(n_total, 1),
            "drift_detected": n_drifted / max(n_total, 1) > self.alert_pct,
            "details": results,
        }
