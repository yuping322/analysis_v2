"""Champion factor ingestion pipeline.

Function :func:`enrich_champion_certificate` runs the full v2-schema flow:

  1. Locate the champion in :class:`ChampionRegistry`.
  2. Run OOS, DSR, PBO, and NeutralizedIC gates to assemble evidence.
  3. Persist the resulting :class:`ChampionCertificate`.
  4. Persist the factor real-value panel (date x symbol).
  5. Update the :class:`ChampionFactor` schema v2 fields.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .champion_certificate import (
    ChampionCertificate,
    REQUIRED_GRADUATION_GATES,
)
from .champion_registry import (
    DEFAULT_CHAMPIONS_DIR,
    ChampionRegistry,
)

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    champion_name: str
    certificate_path: Path | None
    real_value_path: Path | None
    real_value_sha256: str | None
    graduation_status: str
    passed_gates: list[str]
    missing_gates: list[str]
    warnings: list[str] = field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gather_oos_gate(factor_panel: pd.DataFrame, close_panel: pd.DataFrame) -> dict[str, Any]:
    try:
        from analysis_v2.evaluation.reporting.oos_certificate import (
            OOSGateConfig,
            OOSValidationConfig,
            generate_oos_certificate,
        )
        cfg = OOSValidationConfig(gate_config=OOSGateConfig())
        cert = generate_oos_certificate(factor_panel, close_panel, config=cfg)
        return cert.to_dict()
    except Exception as exc:
        logger.warning("OOS gate failed: %r", exc)
        return {}


def _gather_dsr_gate(factor_panel: pd.DataFrame, close_panel: pd.DataFrame) -> float:
    try:
        from analysis_v2.evaluation.gates.dsr_gate import DSRGate
        from analysis_v2.evaluation.unified_types import GateContext

        returns = close_panel.pct_change(fill_method=None).shift(-1)
        ctx = GateContext(
            factor_panel=factor_panel,
            close_data=close_panel,
            returns_panel=returns,
            config={},
            cache={},
        )
        result = DSRGate().evaluate(ctx)
        return float(result.score)
    except Exception as exc:
        logger.warning("DSR gate failed: %r", exc)
        return 0.0


def _gather_pbo_gate(factor_panel: pd.DataFrame, close_panel: pd.DataFrame) -> float:
    try:
        from analysis_v2.evaluation.gates.pbo_gate import PBOGate
        from analysis_v2.evaluation.unified_types import GateContext

        returns = close_panel.pct_change(fill_method=None).shift(-1)
        ctx = GateContext(
            factor_panel=factor_panel,
            close_data=close_panel,
            returns_panel=returns,
            config={},
            cache={},
        )
        result = PBOGate().evaluate(ctx)
        return float(result.score)
    except Exception as exc:
        logger.warning("PBO gate failed: %r", exc)
        return 1.0


def _gather_neutralized_ic_gate(
    factor_panel: pd.DataFrame, close_panel: pd.DataFrame,
) -> dict[str, Any]:
    try:
        from analysis_v2.evaluation.gates.neutralized_ic_gate import NeutralizedICGate
        from analysis_v2.evaluation.unified_types import GateContext

        returns = close_panel.pct_change(fill_method=None).shift(-1)
        ctx = GateContext(
            factor_panel=factor_panel,
            close_data=close_panel,
            returns_panel=returns,
            config={},
            cache={},
        )
        result = NeutralizedICGate().evaluate(ctx)
        if result.passed:
            return {"score": float(result.score), "evidence": dict(result.evidence)}
        return {"score": 0.0, "evidence": {}}
    except Exception as exc:
        logger.warning("NeutralizedIC gate failed: %r", exc)
        return {}


def _gather_regime_cross(
    factor_panel: pd.DataFrame, close_panel: pd.DataFrame,
) -> dict[str, float]:
    try:
        from analysis_v2.evaluation.statistics.ic.conditional_ic import regime_bucket_ic

        returns = close_panel.pct_change(fill_method=None).shift(-1)
        out = regime_bucket_ic(factor_panel, returns)
        return {k: float(out.get(k, 0.0)) for k in ("bull", "bear", "range")}
    except Exception as exc:
        logger.warning("regime_cross failed: %r", exc)
        return {}


def _cost_adjusted_pass(oos_evidence: dict[str, Any]) -> bool:
    sh = oos_evidence.get("oos_sharpe") if isinstance(oos_evidence, dict) else None
    try:
        return bool(sh is not None and float(sh) > 0.0)
    except (TypeError, ValueError):
        return False


def enrich_champion_certificate(
    name: str,
    *,
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    registry: ChampionRegistry | None = None,
    certificates_dir: Path | None = None,
    real_value_dir: Path | None = None,
    write_real_value: bool = True,
) -> IngestResult:
    registry = registry or ChampionRegistry()
    champion = registry.get(name)
    if champion is None:
        raise ValueError(f"champion {name!r} not found in registry")

    cert_dir = Path(certificates_dir or registry.storage_path / "certificates")
    cert_dir.mkdir(parents=True, exist_ok=True)
    real_dir = Path(real_value_dir or registry.storage_path / "real_values")

    # Persist real value parquet.
    real_path: Path | None = None
    sha256: str | None = None
    if write_real_value and factor_panel is not None and not factor_panel.empty:
        real_dir.mkdir(parents=True, exist_ok=True)
        real_path = real_dir / f"{name}.parquet"
        try:
            factor_panel.to_parquet(real_path)
            sha256 = _file_sha256(real_path)
        except Exception as exc:
            logger.warning("could not write real_value parquet: %r", exc)
            real_path = None
            sha256 = None

    # Gather evidence.
    oos_evidence = _gather_oos_gate(factor_panel, close_panel)
    dsr_value = _gather_dsr_gate(factor_panel, close_panel)
    pbo_value = _gather_pbo_gate(factor_panel, close_panel)
    neut_ic = _gather_neutralized_ic_gate(factor_panel, close_panel)
    regime_cross = _gather_regime_cross(factor_panel, close_panel)
    cost_adjusted = _cost_adjusted_pass(oos_evidence)

    passed: list[str] = []
    if isinstance(oos_evidence, dict) and oos_evidence.get("pass_gate"):
        passed.append("oos")
    if dsr_value > 0:
        passed.append("dsr")
    if pbo_value < 0.5:
        passed.append("pbo")
    if neut_ic.get("score", 0.0) > 0:
        passed.append("neutralized_ic")
    if cost_adjusted:
        passed.append("cost")

    cert = ChampionCertificate(
        name=name,
        generated_at=_utc_now_iso(),
        oos=oos_evidence,
        dsr=dsr_value,
        pbo=pbo_value,
        neutralized_ic=neut_ic,
        cost_adjusted=cost_adjusted,
        regime_cross=regime_cross,
        passed_gates=sorted(set(passed)),
    )
    cert_path = cert_dir / f"{name}.json"
    cert_path.write_text(json.dumps(cert.to_dict(), indent=2, ensure_ascii=False))

    new_status = "certified" if REQUIRED_GRADUATION_GATES.issubset(
        set(passed)
    ) else "raw"
    champion.schema_version = 2
    champion.certificate_path = str(cert_path)
    champion.real_value_path = str(real_path) if real_path else None
    champion.real_value_sha256 = sha256
    champion.real_value_asof = (
        factor_panel.index.max().strftime("%Y-%m-%d")
        if hasattr(factor_panel.index, "max") and len(factor_panel) else None
    )
    champion.ingested_at = _utc_now_iso()
    champion.graduation_status = new_status
    registry.upsert(champion)

    missing = sorted(REQUIRED_GRADUATION_GATES - set(passed))
    return IngestResult(
        champion_name=name,
        certificate_path=cert_path,
        real_value_path=real_path,
        real_value_sha256=sha256,
        graduation_status=new_status,
        passed_gates=sorted(set(passed)),
        missing_gates=missing,
    )
