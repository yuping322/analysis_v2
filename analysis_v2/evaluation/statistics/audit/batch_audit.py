from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BatchAuditResult:
    n_total: int
    n_significant: int
    n_fdr_passed: int
    fdr_alpha: float
    expected_false_discoveries: float
    data_mining_ratio: float
    pass_gate: bool
    failure_reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_significant": self.n_significant,
            "n_fdr_passed": self.n_fdr_passed,
            "fdr_alpha": self.fdr_alpha,
            "expected_false_discoveries": self.expected_false_discoveries,
            "data_mining_ratio": self.data_mining_ratio,
            "pass_gate": self.pass_gate,
            "failure_reasons": self.failure_reasons,
        }


@dataclass
class FDRCorrectedResult:
    p_values: list[float]
    corrected_p: list[float]
    rejected: list[bool]
    alpha: float
    n_significant_raw: int
    n_significant_corrected: int


def run_batch_audit(
    ic_p_values: list[float],
    *,
    fdr_alpha: float = 0.05,
    max_data_mining_ratio: float = 0.3,
) -> BatchAuditResult:
    if not ic_p_values:
        return BatchAuditResult(
            n_total=0,
            n_significant=0,
            n_fdr_passed=0,
            fdr_alpha=fdr_alpha,
            expected_false_discoveries=0.0,
            data_mining_ratio=0.0,
            pass_gate=True,
        )

    n_total = len(ic_p_values)
    n_significant = sum(1 for p in ic_p_values if p < 0.05)
    fdr = _bh_correction(ic_p_values, alpha=fdr_alpha)
    n_fdr_passed = sum(fdr.rejected)

    expected_false = n_fdr_passed * fdr_alpha
    data_mining_ratio = float(max(0.0, 1.0 - n_significant / max(n_total, 1)))

    failures = []
    if data_mining_ratio > max_data_mining_ratio:
        failures.append(
            f"data-mining ratio {data_mining_ratio:.1%} > {max_data_mining_ratio:.0%}"
        )
    if n_fdr_passed == 0 and n_significant > 0:
        failures.append("all nominally significant factors rejected by FDR")

    return BatchAuditResult(
        n_total=n_total,
        n_significant=n_significant,
        n_fdr_passed=n_fdr_passed,
        fdr_alpha=fdr_alpha,
        expected_false_discoveries=expected_false,
        data_mining_ratio=data_mining_ratio,
        pass_gate=not failures,
        failure_reasons=failures,
        details={
            "corrected_p_values": fdr.corrected_p,
            "rejected": [bool(r) for r in fdr.rejected],
        },
    )


def _bh_correction(p_values: list[float], alpha: float = 0.05) -> FDRCorrectedResult:
    """Benjamini-Hochberg 校正——委托 `significance.fdr.FDRController`。

    这里曾经是第三份独立的手写 BH 实现（另外两份见
    `evaluation/robustness/bootstrap.py::benjamini_hochberg_correction` 和
    `gates/fdr_gate.py` 实际使用的 `FDRController`），互不调用、容易只改
    一份就产生分歧。`FDRController` 是唯一真正接进 `fdr_gate.py`（阻断
    UnifiedEvaluator 证书裁决）的实现，这里改为复用它，不再维护第二套
    BH 数学。
    """
    from analysis_v2.evaluation.statistics.significance.fdr import FDRController

    result = FDRController(config={"alpha": alpha}).correct_multiple_testing(
        p_values, method="benjamini_hochberg"
    )
    corrected_p = np.asarray(result.corrected_pvalues, dtype=float).tolist()
    rejected = [bool(r) for r in result.rejected]

    return FDRCorrectedResult(
        p_values=p_values,
        corrected_p=corrected_p,
        rejected=rejected,
        alpha=alpha,
        n_significant_raw=int(np.sum(np.array(p_values) < 0.05)),
        n_significant_corrected=int(np.sum(rejected)),
    )
