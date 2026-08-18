from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class OrthogonalityResult:
    effective_number_of_bets: float
    max_correlation: float
    mean_abs_correlation: float
    redundancy_ratio: float
    pass_gate: bool
    failure_reasons: list[str] = field(default_factory=list)
    correlation_matrix: list[list[float]] = field(default_factory=list)
    factor_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_number_of_bets": self.effective_number_of_bets,
            "max_correlation": self.max_correlation,
            "mean_abs_correlation": self.mean_abs_correlation,
            "redundancy_ratio": self.redundancy_ratio,
            "pass_gate": self.pass_gate,
            "failure_reasons": self.failure_reasons,
        }


def compute_orthogonality(
    factor_panels: dict[str, pd.DataFrame],
    *,
    max_correlation: float = 0.95,
    max_redundancy_ratio: float = 0.3,
) -> OrthogonalityResult:
    names = list(factor_panels.keys())
    if len(names) < 2:
        return OrthogonalityResult(
            effective_number_of_bets=float(len(names)),
            max_correlation=0.0,
            mean_abs_correlation=0.0,
            redundancy_ratio=0.0,
            pass_gate=True,
            factor_names=names,
        )

    stacked = {}
    for name in names:
        panel = factor_panels[name]
        stacked[name] = panel.stack().dropna().to_frame(name)

    merged = None
    for name, df in stacked.items():
        if merged is None:
            merged = df.rename(columns={name: name})
        else:
            merged = merged.join(df.rename(columns={name: name}), how="inner")
    if merged is None or merged.empty:
        return OrthogonalityResult(
            effective_number_of_bets=0.0,
            max_correlation=0.0,
            mean_abs_correlation=0.0,
            redundancy_ratio=1.0,
            pass_gate=False,
            failure_reasons=["no overlapping data"],
            factor_names=names,
        )

    corr = merged.corr(method="spearman")
    corr_values = corr.values
    n = len(names)
    triu_vals = []
    for i in range(n):
        for j in range(i + 1, n):
            v = float(corr_values[i, j]) if np.isfinite(corr_values[i, j]) else 0.0
            triu_vals.append(v)

    if not triu_vals:
        return OrthogonalityResult(
            effective_number_of_bets=0.0,
            max_correlation=0.0,
            mean_abs_correlation=0.0,
            redundancy_ratio=1.0,
            pass_gate=False,
            failure_reasons=["no pairwise correlations"],
            factor_names=names,
        )

    eigenvalues = _compute_eigenvalues(corr_values)
    enb = (
        float(np.sum(eigenvalues) ** 2 / np.sum(eigenvalues**2))
        if np.sum(eigenvalues**2) > 1e-12
        else 1.0
    )

    max_corr = float(max(abs(v) for v in triu_vals))
    mean_abs_corr = float(np.mean(np.abs(triu_vals)))
    redundancy_ratio = float(
        np.mean([1 for v in triu_vals if abs(v) > max_correlation])
    )

    failures = []
    if max_corr > max_correlation:
        failures.append(f"max correlation {max_corr:.3f} > {max_correlation}")
    if redundancy_ratio > max_redundancy_ratio:
        failures.append(
            f"redundancy ratio {redundancy_ratio:.1%} > {max_redundancy_ratio:.0%}"
        )

    return OrthogonalityResult(
        effective_number_of_bets=enb,
        max_correlation=max_corr,
        mean_abs_correlation=mean_abs_corr,
        redundancy_ratio=redundancy_ratio,
        pass_gate=not failures,
        failure_reasons=failures,
        correlation_matrix=corr_values.tolist(),
        factor_names=names,
    )


def compute_orthogonality_single(
    factor_panel: pd.DataFrame,
    zoo_panels: dict[str, pd.DataFrame],
    *,
    max_correlation: float = 0.95,
) -> OrthogonalityResult:
    panels = dict(zoo_panels)
    name = "candidate"
    while name in panels:
        name = name + "_x"
    panels[name] = factor_panel
    return compute_orthogonality(panels, max_correlation=max_correlation)


def _compute_eigenvalues(corr_matrix: np.ndarray) -> np.ndarray:
    try:
        eigenvalues = np.linalg.eigvalsh(corr_matrix)
        return np.maximum(eigenvalues, 0.0)
    except np.linalg.LinAlgError:
        n = corr_matrix.shape[0]
        return np.ones(n)
