"""Enhanced reporting for FactorCertificate — family_map classification
and richer HTML/JSON output.

Public API:
    build_enhanced_report(cert, output_path, family_map_data)
    export_certificate_json(cert, path)
    generate_comparison_report(certificates, output_path)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import FactorCertificate

logger = logging.getLogger(__name__)

# ── Optional: family_map integration ──────────────────────────────────

_FAMILY_AVAILABLE = False
_FAMILY_MAP: dict[str, list[str]] = {}
_FACTOR_TO_FAMILY: dict[str, str] = {}
_FAMILY_DECAY_SPEED: dict[str, str] = {}

try:
    from analysis_v2.evaluation.family_map import (
        FAMILY_DECAY_SPEED as _FDS,
        FAMILY_MAP as _FM,
        FACTOR_TO_FAMILY as _FTF,
        classify_column,
        get_factor_family,
    )
    _FAMILY_AVAILABLE = True
    _FAMILY_MAP = _FM
    _FACTOR_TO_FAMILY = _FTF
    _FAMILY_DECAY_SPEED = _FDS
except ImportError:
    _FAMILY_AVAILABLE = False
    logger.debug("family_map not available; family classification disabled")

    def classify_column(col: str) -> str:  # type: ignore[misc]
        return "unknown"

    def get_factor_family(factor: str) -> str:  # type: ignore[misc]
        raise KeyError(factor)


# ── Public API ────────────────────────────────────────────────────────


def build_enhanced_report(
    cert: FactorCertificate,
    output_path: str,
    family_map_data: dict | None = None,
) -> str:
    """Enhanced HTML report generation with family classification.

    Parameters
    ----------
    cert : FactorCertificate
        The factor evaluation certificate.
    output_path : str
        Path to write the HTML file (and .json sibling).
    family_map_data : dict | None
        Optional override dict with 'family', 'subfamily', 'decay_speed' keys.

    Returns
    -------
    str
        Absolute path to the generated HTML report.
    """
    family_info = _resolve_family(cert.factor_name, family_map_data)
    html = _build_html(cert, family_info)
    json_path = _write_json(cert, family_info, output_path)

    path = Path(output_path)
    path.write_text(html, encoding="utf-8")

    report_path = str(path.resolve())
    logger.info(
        "Enhanced report written: %s (JSON: %s)", report_path, json_path
    )
    return report_path


def export_certificate_json(
    cert: FactorCertificate,
    path: str,
) -> None:
    """Enhanced JSON export with family classification and all evidence.

    Parameters
    ----------
    cert : FactorCertificate
    path : str
        Destination path for the JSON file.
    """
    family_info = _resolve_family(cert.factor_name)
    data = _build_export_dict(cert, family_info)
    _safe_json_write(data, path)


def generate_comparison_report(
    certificates: list[FactorCertificate],
    output_path: str,
) -> str:
    """Comparison report for batch evaluation.

    Ranks factors by score, renders a pass/fail matrix and a gate
    comparison heatmap as an HTML table.

    Parameters
    ----------
    certificates : list[FactorCertificate]
    output_path : str
        Path for the generated HTML file.

    Returns
    -------
    str
        Absolute path to the generated HTML report.
    """
    ranked = sorted(
        certificates, key=lambda c: c.score, reverse=True
    )
    all_gate_names = _collect_gate_names(ranked)
    rows = _build_comparison_rows(ranked, all_gate_names)

    html = _build_comparison_html(rows, all_gate_names)
    Path(output_path).write_text(html, encoding="utf-8")
    return str(Path(output_path).resolve())


# ── Internal helpers ──────────────────────────────────────────────────


def _resolve_family(
    factor_name: str,
    override: dict | None = None,
) -> dict[str, Any]:
    if override is not None:
        return {
            "family": override.get("family", ""),
            "subfamily": override.get("subfamily", ""),
            "decay_speed": override.get("decay_speed", ""),
            "source": "override",
        }
    if not _FAMILY_AVAILABLE:
        return {"family": "", "subfamily": "", "decay_speed": "", "source": "unavailable"}
    try:
        family = get_factor_family(factor_name)
        source = "exact"
    except KeyError:
        family = classify_column(factor_name)
        source = "pattern"
    decay_speed = _FAMILY_DECAY_SPEED.get(family, "")
    return {
        "family": family,
        "subfamily": factor_name,
        "decay_speed": decay_speed,
        "source": source,
    }


def _build_html(cert: FactorCertificate, family_info: dict[str, Any]) -> str:
    spec = cert.spec
    family = family_info["family"]
    decay = family_info["decay_speed"]

    status_badge = _status_html(cert.status)
    gate_table = _gate_table_html(cert)
    ic_html = _ic_section_html(cert)
    oos_html = _oos_section_html(cert)
    family_badge = _family_badge_html(family, decay, family_info["source"])
    recs_html = _list_section("Recommendations", cert.recommendations)
    failures_html = _list_section(
        "Failure Reasons", cert.failure_reasons
    ) if cert.status == "FAIL" else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_escape(cert.factor_name)} — Enhanced Factor Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f5f5f5; color: #333; padding: 20px; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  .card {{ background: #fff; border-radius: 8px; margin-bottom: 16px; padding: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .card h2 {{ font-size: 16px; color: #666; margin-bottom: 12px; border-bottom: 1px solid #eee; padding-bottom: 8px; }}
  .status-banner {{ padding: 12px 20px; border-radius: 6px; font-size: 18px; font-weight: 600; text-align: center; margin-bottom: 16px; }}
  .status-PASS {{ background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
  .status-WATCH {{ background: #fff3cd; color: #856404; border: 1px solid #ffeeba; }}
  .status-FAIL {{ background: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #eee; font-size: 14px; }}
  th {{ background: #f8f9fa; font-weight: 600; color: #555; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
  .badge-family {{ background: #e8f4fd; color: #0c5460; }}
  .badge-pass {{ background: #d4edda; color: #155724; }}
  .badge-fail {{ background: #f8d7da; color: #721c24; }}
  .badge-watch {{ background: #fff3cd; color: #856404; }}
  .score-bar {{ height: 6px; border-radius: 3px; background: #e9ecef; margin-top: 4px; }}
  .score-fill {{ height: 100%; border-radius: 3px; background: linear-gradient(90deg, #28a745, #20c997); }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }}
  .meta-item {{ }}
  .meta-label {{ font-size: 11px; color: #999; text-transform: uppercase; }}
  .meta-value {{ font-size: 15px; font-weight: 600; }}
  .section {{ margin-bottom: 16px; }}
  .section-title {{ font-size: 14px; font-weight: 600; color: #555; margin-bottom: 8px; }}
  ul {{ list-style: none; padding: 0; }}
  ul li {{ padding: 4px 0; font-size: 14px; }}
  ul li::before {{ content: "— "; color: #ccc; }}
  .failure {{ color: #721c24; background: #f8d7da; padding: 2px 8px; border-radius: 4px; font-size: 13px; }}
</style>
</head>
<body>
<div class="container">

<div class="status-banner status-{cert.status}">
  {status_badge} | Grade: {_escape(cert.grade)} | Score: {cert.score:.2f}
</div>

<div class="card">
  <h2>Factor Identity Card</h2>
  <div class="meta-grid">
    <div class="meta-item"><div class="meta-label">Name</div><div class="meta-value">{_escape(cert.factor_name)}</div></div>
    <div class="meta-item"><div class="meta-label">Universe</div><div class="meta-value">{_escape(spec.universe)}</div></div>
    <div class="meta-item"><div class="meta-label">Horizon</div><div class="meta-value">{spec.horizon}</div></div>
    <div class="meta-item"><div class="meta-label">Direction</div><div class="meta-value">{spec.direction}</div></div>
  </div>
</div>

{family_badge}

{gates_section_html(cert)}

{ic_html}

{oos_html}

<div class="card">
  <h2>Gate Results</h2>
  {gate_table}
</div>

{recs_html}

{failures_html}

</div>
</body>
</html>"""


def gates_section_html(cert: FactorCertificate) -> str:
    rows = "".join(
        f"<tr>"
        f"<td>{_escape(name)}</td>"
        f"<td><span class=\"badge badge-{'pass' if g.passed else 'fail'}\">{'PASS' if g.passed else 'FAIL'}</span></td>"
        f"<td>{g.score:.3f}</td>"
        f"<td>{'; '.join(_escape(w) for w in g.warnings[:3])}</td>"
        f"</tr>"
        for name, g in cert.gates.items()
    )
    return f"""<table>
<tr><th>Gate</th><th>Passed</th><th>Score</th><th>Warnings</th></tr>
{rows}
</table>"""


def _status_html(status: str) -> str:
    icons = {"PASS": "\u2705", "WATCH": "\u26a0\ufe0f", "FAIL": "\u274c"}
    return f"{icons.get(status, '')} {status}"


def _gate_table_html(cert: FactorCertificate) -> str:
    return gates_section_html(cert)


def _ic_section_html(cert: FactorCertificate) -> str:
    qg = cert.quality_gate_result
    if qg is None or qg.ic_analysis is None:
        return ""
    ic = qg.ic_analysis
    return f"""<div class="card">
  <h2>IC Analysis</h2>
  <div class="meta-grid">
    <div class="meta-item"><div class="meta-label">IC Mean</div><div class="meta-value">{ic.ic_mean:.4f}</div></div>
    <div class="meta-item"><div class="meta-label">IC IR</div><div class="meta-value">{ic.ic_ir:.3f}</div></div>
    <div class="meta-item"><div class="meta-label">Positive Ratio</div><div class="meta-value">{ic.ic_positive_ratio:.1%}</div></div>
    <div class="meta-item"><div class="meta-label">Half-Life</div><div class="meta-value">{ic.ic_half_life:.0f}</div></div>
    <div class="meta-item"><div class="meta-label">IC Std</div><div class="meta-value">{ic.ic_std:.4f}</div></div>
    <div class="meta-item"><div class="meta-label">IC Decay</div><div class="meta-value">{ic.ic_decay:.3f}</div></div>
  </div>
</div>"""


def _oos_section_html(cert: FactorCertificate) -> str:
    oos = cert.oos_certificate
    if oos is None:
        return ""
    return f"""<div class="card">
  <h2>OOS Certificate Summary</h2>
  <div class="meta-grid">
    <div class="meta-item"><div class="meta-label">OOS Sharpe</div><div class="meta-value">{oos.oos_sharpe:.3f}</div></div>
    <div class="meta-item"><div class="meta-label">Sharpe Decay</div><div class="meta-value">{oos.sharpe_decay_rate:.3f}</div></div>
    <div class="meta-item"><div class="meta-label">N Windows</div><div class="meta-value">{oos.n_windows}</div></div>
    <div class="meta-item"><div class="meta-label">IC Decay</div><div class="meta-value">{oos.ic_decay_rate:.3f}</div></div>
    <div class="meta-item"><div class="meta-label">Direction Consistency</div><div class="meta-value">{oos.direction_consistency:.1%}</div></div>
    <div class="meta-item"><div class="meta-label">Pass Gate</div><div class="meta-value">{'YES' if oos.pass_gate else 'NO'}</div></div>
  </div>
</div>"""


def _family_badge_html(family: str, decay_speed: str, source: str) -> str:
    if not family:
        return ""
    decay_part = f" | {_escape(decay_speed)} decay" if decay_speed else ""
    src_tag = f" <span style=\"font-size:11px;color:#999;\">({source})</span>" if source else ""
    return f"""<div class="card">
  <h2>Family Classification</h2>
  <div>
    <span class="badge badge-family">{_escape(family)}</span>{decay_part}{src_tag}
  </div>
</div>"""


def _list_section(title: str, items: list[str]) -> str:
    if not items:
        return ""
    lis = "".join(f"<li>{_escape(i)}</li>" for i in items)
    return f"""<div class="card">
  <h2>{_escape(title)}</h2>
  <ul>{lis}</ul>
</div>"""


def _build_export_dict(
    cert: FactorCertificate,
    family_info: dict[str, Any],
) -> dict[str, Any]:
    base = cert.to_dict()
    base["family_classification"] = {
        "family": family_info.get("family", ""),
        "subfamily": family_info.get("subfamily", ""),
        "decay_speed": family_info.get("decay_speed", ""),
        "classification_source": family_info.get("source", ""),
    }
    if cert.oos_certificate is not None:
        base["oos_certificate"] = cert.oos_certificate.to_dict()
    if cert.quality_gate_result is not None:
        qg = cert.quality_gate_result
        if qg.ic_analysis is not None:
            base["ic_analysis"] = {
                "ic_mean": qg.ic_analysis.ic_mean,
                "ic_std": qg.ic_analysis.ic_std,
                "ic_ir": qg.ic_analysis.ic_ir,
                "ic_positive_ratio": qg.ic_analysis.ic_positive_ratio,
                "ic_half_life": qg.ic_analysis.ic_half_life,
                "ic_decay": qg.ic_analysis.ic_decay,
            }
        if qg.group_analysis is not None:
            base["group_analysis"] = {
                "spread_return": qg.group_analysis.spread_return,
                "annualized_spread": qg.group_analysis.annualized_spread,
                "monotonicity": qg.group_analysis.monotonicity,
            }
    base["_enhanced_report_version"] = "1.0.0"
    return base


def _write_json(
    cert: FactorCertificate,
    family_info: dict[str, Any],
    html_path: str,
) -> str:
    json_path = str(Path(html_path).with_suffix(".json"))
    data = _build_export_dict(cert, family_info)
    _safe_json_write(data, json_path)
    return json_path


def _safe_json_write(data: dict[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


def _collect_gate_names(
    certificates: list[FactorCertificate],
) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for c in certificates:
        for name in c.gates:
            if name not in seen:
                seen.add(name)
                ordered.append(name)
    return ordered


def _build_comparison_rows(
    ranked: list[FactorCertificate],
    gate_names: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, c in enumerate(ranked, 1):
        gate_cells: dict[str, str] = {}
        for gn in gate_names:
            gr = c.gates.get(gn)
            if gr is None:
                gate_cells[gn] = "\u2014"
            else:
                gate_cells[gn] = "PASS" if gr.passed else "FAIL"

        family = ""
        if _FAMILY_AVAILABLE:
            try:
                family = get_factor_family(c.factor_name)
            except KeyError:
                family = classify_column(c.factor_name)

        rows.append({
            "rank": i,
            "name": c.factor_name,
            "status": c.status,
            "grade": c.grade,
            "score": c.score,
            "family": family,
            "gate_cells": gate_cells,
        })
    return rows


def _build_comparison_html(
    rows: list[dict[str, Any]],
    gate_names: list[str],
) -> str:
    gate_headers = "".join(f"<th>{_escape(g)}</th>" for g in gate_names)
    body_rows = "".join(
        _comparison_row_html(r, gate_names) for r in rows
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Factor Comparison Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f5f5f5; color: #333; padding: 20px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin-bottom: 16px; font-size: 24px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #eee; font-size: 13px; }}
  th {{ background: #f8f9fa; font-weight: 600; color: #555; position: sticky; top: 0; }}
  tr:hover {{ background: #f0f7ff; }}
  .pass {{ color: #155724; font-weight: 600; }}
  .fail {{ color: #721c24; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 600; }}
  .badge-PASS {{ background: #d4edda; color: #155724; }}
  .badge-WATCH {{ background: #fff3cd; color: #856404; }}
  .badge-FAIL {{ background: #f8d7da; color: #721c24; }}
  .score-bar-container {{ width: 80px; height: 6px; background: #e9ecef; border-radius: 3px; display: inline-block; vertical-align: middle; }}
  .score-bar-fill {{ height: 100%; border-radius: 3px; background: #28a745; }}
</style>
</head>
<body>
<div class="container">
<h1>Factor Comparison Report</h1>
<p style="color:#888;margin-bottom:16px;">{len(rows)} factors | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
<table>
<thead><tr><th>#</th><th>Factor</th><th>Status</th><th>Grade</th><th>Score</th><th>Family</th>{gate_headers}</tr></thead>
<tbody>{body_rows}</tbody>
</table>
</div>
</body>
</html>"""


def _comparison_row_html(
    row: dict[str, Any],
    gate_names: list[str],
) -> str:
    score_pct = min(max(row["score"] / 100.0, 0.0), 1.0) * 100 if row["score"] else 0
    score_html = (
        f'{row["score"]:.1f}'
        f'<div class="score-bar-container">'
        f'<div class="score-bar-fill" style="width:{score_pct:.0f}%"></div>'
        f'</div>'
    )
    gate_cells = "".join(
        f'<td class="{"pass" if v=="PASS" else "fail"}">{_escape(v)}</td>'
        for v in [row["gate_cells"].get(g, "\u2014") for g in gate_names]
    )
    return (
        f"<tr>"
        f"<td>{row['rank']}</td>"
        f"<td>{_escape(row['name'])}</td>"
        f"<td><span class=\"badge badge-{row['status']}\">{row['status']}</span></td>"
        f"<td>{_escape(row['grade'])}</td>"
        f"<td>{score_html}</td>"
        f"<td>{_escape(row['family'])}</td>"
        f"{gate_cells}"
        f"</tr>"
    )


def _escape(s: Any) -> str:
    if not isinstance(s, str):
        s = str(s)
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )
