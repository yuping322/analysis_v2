from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


class ICSpy:
    """Tracks rolling IC of a deployed model over time.

    Records daily cross-sectional Spearman IC between predictions and
    forward returns, then compares recent IC to baseline.
    """

    def __init__(self, model_name: str, window: int = 60):
        self.model_name = model_name
        self.window = window
        self.history: list[dict] = []

    def record(
        self, date: str, predictions: np.ndarray, forward_returns: np.ndarray
    ) -> float:
        mask = ~(np.isnan(predictions) | np.isnan(forward_returns))
        if mask.sum() < 10:
            return 0.0
        ic, _ = spearmanr(predictions[mask], forward_returns[mask])
        self.history.append({"date": date, "ic": float(ic)})
        return float(ic)

    def check(self) -> dict:
        if len(self.history) < self.window * 2:
            return {"status": "PASS", "msg": "accumulating"}
        early = np.mean([h["ic"] for h in self.history[: self.window]])
        recent = np.mean([h["ic"] for h in self.history[-self.window :]])
        decay = (early - recent) / max(abs(early), 1e-8)
        if decay > 0.40:
            status = "FAIL"
        elif decay > 0.20:
            status = "WARNING"
        else:
            status = "PASS"
        return {
            "status": status,
            "decay_pct": float(decay),
            "baseline_ic": float(early),
            "recent_ic": float(recent),
            "n_observations": len(self.history),
        }

    def summary(self) -> dict:
        if not self.history:
            return {}
        ics = [h["ic"] for h in self.history]
        return {
            "mean_ic": float(np.mean(ics)),
            "std_ic": float(np.std(ics)),
            "min_ic": float(min(ics)),
            "max_ic": float(max(ics)),
            "pos_pct": float(sum(1 for v in ics if v > 0) / len(ics)),
        }
