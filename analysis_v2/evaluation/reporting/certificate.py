"""Deprecated — use FactorCertificate / BatchReport from unified_types instead.

These types are kept for backward compatibility with existing imports.
New code must import FactorCertificate from unified_types:

    from analysis_v2.evaluation.unified_types import FactorCertificate

This module will be removed in v2.0.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

CertificateStatus = Literal["pass", "watch", "fail"]


@dataclass
class FactorEvaluationCertificate:
    factor_id: str
    factor_name: str
    status: CertificateStatus
    grade: str
    ic: dict[str, Any] = field(default_factory=dict)
    oos: dict[str, Any] = field(default_factory=dict)
    backtest: dict[str, Any] = field(default_factory=dict)
    cost_capacity: dict[str, Any] = field(default_factory=dict)
    robustness: dict[str, Any] = field(default_factory=dict)
    orthogonality: dict[str, Any] = field(default_factory=dict)
    pit_audit: dict[str, Any] = field(default_factory=dict)
    neutralized_ic: dict[str, Any] = field(default_factory=dict)
    qsearch_metrics: dict[str, Any] = field(default_factory=dict)
    final_score: float = 0.0
    failure_reasons: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_gate(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchEvaluationReport:
    certificates: list[FactorEvaluationCertificate]
    n_candidates: int
    n_pass: int
    n_watch: int
    n_fail: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_certificates(
        cls,
        certificates: list[FactorEvaluationCertificate],
        metadata: dict[str, Any] | None = None,
    ) -> BatchEvaluationReport:
        return cls(
            certificates=certificates,
            n_candidates=len(certificates),
            n_pass=sum(c.status == "pass" for c in certificates),
            n_watch=sum(c.status == "watch" for c in certificates),
            n_fail=sum(c.status == "fail" for c in certificates),
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["certificates"] = [c.to_dict() for c in self.certificates]
        return data
