"""
Route factor pool IC pre-screen results to UnifiedEvaluator for full Gate eval.

Owned by ``evaluation/reporting/`` because it depends on ``UnifiedEvaluator``
(Layer 2).  ``evaluation/statistics/fast_batch_evaluator`` (Layer 1) calls
back into this module via an injected callable so it never needs to import
``reporting/`` directly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorCertificate, FactorSpec

logger = logging.getLogger("factor_pool_routing")


def candidates_to_unified(
    result: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    rets: pd.DataFrame,
    top_n: int = 20,
    **ue_kwargs,
) -> list[tuple[dict, FactorCertificate]]:
    """Route top candidates from fast_ic_eval to UnifiedEvaluator for full Gate evaluation.

    Args:
        result: DataFrame returned by fast_ic_eval(), sorted by score descending.
        panels: {name: panel} dict from make_factors().
        rets: Forward returns panel aligned with factor panels.
        top_n: Number of top candidates to route.
        **ue_kwargs: Passed to UnifiedEvaluator.evaluate().

    Returns:
        (row_dict, FactorCertificate) tuples for the top-N candidates.
    """

    candidates = result.head(top_n)
    ue = UnifiedEvaluator()
    certificates: list[tuple[dict, FactorCertificate]] = []

    for _, row in candidates.iterrows():
        name = row.get("factor", "")
        panel = panels.get(name)
        if panel is None:
            logger.warning(
                "candidates_to_unified: panel for %r not found, skipping", name
            )
            continue
        try:
            spec = FactorSpec(
                name=name,
                panel=panel,
                meta={
                    "ic_mean": row.get("ic_mean", 0.0),
                    "ic_ir": row.get("ic_ir", 0.0),
                },
            )
            cert = ue.evaluate(spec, rets=rets, **ue_kwargs)
            certificates.append((row.to_dict(), cert))
            logger.info(
                "Route %s: status=%s score=%.2f gates=%d",
                name,
                cert.status,
                cert.score,
                len(cert.gates),
            )
        except Exception:
            logger.warning(
                "candidates_to_unified: UnifiedEvaluator failed for %r",
                name,
                exc_info=True,
            )

    return certificates


def route_and_save(
    result: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    rets: pd.DataFrame,
    out_dir: Path,
    top_n: int = 20,
) -> None:
    """Convenience: route candidates then save certificates to ``out_dir/unified_certificates/``."""
    certs = candidates_to_unified(result, panels, rets, top_n=top_n)
    cert_output = out_dir / "unified_certificates"
    cert_output.mkdir(parents=True, exist_ok=True)
    for i, (row_data, cert) in enumerate(certs):
        summary = cert.summary()
        summary["rank"] = i + 1
        summary["ic_mean"] = row_data.get("ic_mean", 0.0)
        summary["ic_ir"] = row_data.get("ic_ir", 0.0)
        cert_path = cert_output / f"{cert.factor_name}_certificate.json"
        with open(cert_path, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("Certificates saved to %s (%d factors)", cert_output, len(certs))
