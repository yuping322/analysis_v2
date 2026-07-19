"""ChampionCertificate — persisted evidence pack for a promoted champion factor.

A :class:`ChampionCertificate` is the v2-schema single source of truth for
"is this champion eligible for graduation to a first-class FactorBase
subclass?". It bundles:

  * OOS out-of-sample certificate (sub-dict, mirrors
    :class:`OOSCertificate.to_dict`).
  * DSR (Deflated Sharpe Ratio) and PBO (Probability of Backtest Overfitting).
  * Neutralised IC (industry / market-cap neutralised cross-sectional IC).
  * cost_adjusted — whether the post-cost Sharpe is non-negative.
  * regime_cross — bull/bear/range IC sub-dict (advisory).
  * passed_gates — sorted list of gate names whose hard threshold was met.

Eligibility (:meth:`is_graduation_eligible`) requires:

  * OOS, DSR, PBO, and neutralized_ic present in ``passed_gates``.
  * DSR > 0 (not deflating to zero).
  * Caller may pass a higher ``min_citations`` floor; default is 2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar


REQUIRED_GRADUATION_GATES: frozenset[str] = frozenset(
    {"oos", "dsr", "pbo", "neutralized_ic"}
)


@dataclass
class ChampionCertificate:
    """Per-champion evidence pack persisted as JSON.

    Attributes:
        name: champion identifier (matches :class:`ChampionFactor.name`).
        generated_at: ISO8601 UTC timestamp when this certificate was produced.
        oos: sub-dict from :meth:`OOSCertificate.to_dict` (oos_sharpe etc.).
        dsr: Deflated Sharpe Ratio value.
        pbo: Probability of Backtest Overfitting in [0, 1].
        neutralized_ic: sub-dict ``{"mean_ic": float, "ir": float, ...}``.
        cost_adjusted: True iff post-cost Sharpe > 0.
        regime_cross: sub-dict ``{"bull": ic, "bear": ic, "range": ic}``.
        passed_gates: sorted list of gate names that passed (advisory gates
            included for audit; :meth:`is_graduation_eligible` only requires
            the hard gate set).
        evidence_version: schema version of this certificate JSON (default 1).
    """

    name: str
    generated_at: str
    oos: dict[str, Any] = field(default_factory=dict)
    dsr: float = 0.0
    pbo: float = 1.0
    neutralized_ic: dict[str, Any] = field(default_factory=dict)
    cost_adjusted: bool = False
    regime_cross: dict[str, Any] = field(default_factory=dict)
    passed_gates: list[str] = field(default_factory=list)
    evidence_version: int = 1

    EVIDENCE_VERSION: ClassVar[int] = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Stable JSON: passed_gates is always sorted canonically.
        if isinstance(d.get("passed_gates"), list):
            d["passed_gates"] = sorted(set(d["passed_gates"]))
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChampionCertificate":
        valid_fields = {"name", "generated_at", "oos", "dsr", "pbo",
                        "neutralized_ic", "cost_adjusted", "regime_cross",
                        "passed_gates", "evidence_version"}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "passed_gates" in filtered:
            filtered["passed_gates"] = list(filtered["passed_gates"])
        return cls(**filtered)

    # ── Eligibility ─────────────────────────────────────────────────────

    def is_graduation_eligible(self, *, min_citations: int = 2) -> bool:
        """Return True iff the certificate clears all hard gates.

        Citation count is not stored in the certificate; callers must
        cross-check :attr:`ChampionFactor.citation_count` separately.
        This method only inspects the certificate's own evidence.
        """
        if min_citations < 0:
            raise ValueError(f"min_citations must be >= 0, got {min_citations}")
        passed = set(self.passed_gates)
        if not REQUIRED_GRADUATION_GATES.issubset(passed):
            return False
        if not (self.dsr > 0):
            return False
        return True

    def missing_hard_gates(self) -> set[str]:
        return REQUIRED_GRADUATION_GATES - set(self.passed_gates)
