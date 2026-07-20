"""OOSDeployGate — deployment-time hard gate.

Distinction from :class:`~analysis_v2.evaluation.gates.oos_gate.OOSGateWrapper`:

* ``OOSGateWrapper`` runs inside the evaluation pipeline (per-factor, per-batch).
* ``OOSDeployGate`` runs at registration time (per-strategy, per-deployment).

A strategy whose ``production_status`` resolves to ``"ready"`` but lacks an OOS
certificate (or whose certificate fails thresholds) is **demoted** to
``"draft"`` at registration time.

Certificate file convention:
    ``<certificate_dir>/<strategy_name>.json``

Thresholds default to :class:`OOSGateConfig` and may be overridden per-strategy
via ``meta.config["oos_thresholds"]`` (dict).
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.reporting.oos_certificate import (
    OOSCertificate,
    OOSGateConfig,
)

if TYPE_CHECKING:
    from analysis_v2.strategies.config import StrategyMeta

logger = logging.getLogger(__name__)


@dataclass
class OOSDeployGateResult:
    """Result of running the OOS deploy gate against a single strategy.

    Attributes:
        strategy_name: identifier of the strategy that was checked.
        passed: True iff ``failures`` is empty.
        failures: human-readable list of threshold breaches (or I/O errors).
        cert: deserialized OOSCertificate on success; None if missing/invalid.
    """

    strategy_name: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    cert: OOSCertificate | None = None

    def format(self) -> str:
        if self.passed:
            return f"[OOSDeployGate] {self.strategy_name} PASS"
        return (
            f"[OOSDeployGate] {self.strategy_name} FAIL"
            + "; ".join(self.failures)
        )


@dataclass
class OOSDeployGate:
    """Deployment-time OOS hard gate.

    Args:
        certificate_dir: directory holding per-strategy certificate JSON files.
        default_thresholds: baseline thresholds; overridden by per-strategy
            ``meta.config["oos_thresholds"]`` when present.
        auto_demote: when True, mutates ``meta.config["production_status"]``
            to ``"draft"`` on failure. When False, only reports.
    """

    certificate_dir: Path = field(
        default_factory=lambda: Path("data_cache/strategy_certificates")
    )
    default_thresholds: OOSGateConfig = field(default_factory=OOSGateConfig)
    auto_demote: bool = True

    def _cert_path(self, strategy_name: str) -> Path:
        return self.certificate_dir / f"{strategy_name}.json"

    def check(self, strategy_meta: "StrategyMeta") -> OOSDeployGateResult:
        """Run the gate against ``strategy_meta``.

        Returns an :class:`OOSDeployGateResult` with ``passed`` set to True iff
        * the certificate file exists and parses, *and*
        * every threshold is satisfied.
        """
        name = strategy_meta.name
        cert_path = self._cert_path(name)

        if not cert_path.exists():
            result = OOSDeployGateResult(
                strategy_name=name,
                passed=False,
                failures=[
                    f"missing_oos_certificate at {cert_path}"
                ],
            )
            self._maybe_demote(strategy_meta, result)
            return result

        try:
            payload = json.loads(cert_path.read_text(encoding="utf-8"))
            payload.pop("manifest_version", None)
            cert = OOSCertificate(**payload)
        except (json.JSONDecodeError, TypeError) as exc:
            result = OOSDeployGateResult(
                strategy_name=name,
                passed=False,
                failures=[f"invalid_certificate_payload: {exc!r}"],
            )
            self._maybe_demote(strategy_meta, result)
            return result

        thresholds = self._thresholds_for(strategy_meta)
        failures: list[str] = []

        if cert.n_windows < thresholds.min_windows:
            failures.append(
                f"n_windows<min ({cert.n_windows} < {thresholds.min_windows})"
            )
        if cert.oos_sharpe < thresholds.min_oos_sharpe:
            failures.append(
                f"oos_sharpe<min ({cert.oos_sharpe:.3f} < "
                f"{thresholds.min_oos_sharpe:.3f})"
            )
        if cert.sharpe_decay_rate > thresholds.max_decay:
            failures.append(
                f"sharpe_decay>max ({cert.sharpe_decay_rate:.3f} > "
                f"{thresholds.max_decay:.3f})"
            )
        if cert.direction_consistency < thresholds.min_direction_consistency:
            failures.append(
                f"direction<min "
                f"({cert.direction_consistency:.3f} < "
                f"{thresholds.min_direction_consistency:.3f})"
            )

        result = OOSDeployGateResult(
            strategy_name=name,
            passed=not failures,
            failures=failures,
            cert=cert if not failures else None,
        )
        self._maybe_demote(strategy_meta, result)
        return result

    def check_many(
        self, strategy_metas: list["StrategyMeta"]
    ) -> list[OOSDeployGateResult]:
        return [self.check(m) for m in strategy_metas]

    def _thresholds_for(self, meta: "StrategyMeta") -> OOSGateConfig:
        overrides = meta.config.get("oos_thresholds", {}) if hasattr(
            meta, "config"
        ) else {}
        if not overrides:
            return self.default_thresholds
        # Only the four numeric fields are valid overrides.
        valid_keys = {
            "min_windows",
            "min_oos_sharpe",
            "max_decay",
            "min_direction_consistency",
        }
        clean = {k: v for k, v in overrides.items() if k in valid_keys}
        if not clean:
            return self.default_thresholds
        return dataclasses.replace(self.default_thresholds, **clean)

    def _maybe_demote(
        self, meta: "StrategyMeta", result: OOSDeployGateResult
    ) -> None:
        if not self.auto_demote:
            return
        current = str(meta.config.get("production_status", "draft"))
        if current == "ready" and not result.passed:
            cfg = dict(meta.config)
            cfg["production_status"] = "draft"
            try:
                # Mutate config dict in place; avoids dataclass replace semantics.
                meta.config.clear()
                meta.config.update(cfg)
            except AttributeError:
                pass
            logger.warning(
                "[OOSDeployGate] demote %s ready -> draft: %s",
                meta.name,
                "; ".join(result.failures) or "(no failures recorded)",
            )


def demote_ready_strategies(
    registry: Any,
    *,
    certificate_dir: Path | None = None,
    default_thresholds: OOSGateConfig | None = None,
) -> list[OOSDeployGateResult]:
    """Run the deploy gate against every ``"ready"`` entry in ``registry``.

    Used at strategy registration time (callable from
    ``strategies/registry.py::_register_builtin_strategies`` in M4). Returns
    the list of :class:`OOSDeployGateResult` for audit logging.
    """
    gate = OOSDeployGate(
        certificate_dir=certificate_dir or Path("data_cache/strategy_certificates"),
        default_thresholds=default_thresholds or OOSGateConfig(),
    )
    metas = [
        m
        for m in registry.all().values()
        if m.config.get("production_status", "draft") == "ready"
    ]
    return gate.check_many(metas)
