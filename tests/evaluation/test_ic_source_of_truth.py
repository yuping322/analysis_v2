"""Architecture test: IC must come from ic_core, not be re-implemented.

Cross-sectional IC is the single-source-of-truth in analysis_v2/core/ic_core.py.
This test uses AST to scan the evaluation/ tree for direct spearmanr/rank().corrwith()
calls that could re-implement IC outside the canonical implementation.

Exempted files (legitimate non-IC spearmanr usage):
    - pit_audit.py: uses spearmanr for point-in-time audit (per-stock level)
    - adversarial.py: uses spearmanr for single-series shuffled comparison
    - anti_overfit.py: uses spearmanr for single-series shuffled comparison
    - quality_gate.py: uses spearmanr for quintile monotonicity test
    - factor_quality/comprehensive.py: compares two factor versions
"""

from __future__ import annotations

import ast
import pathlib
from typing import Any

import pytest

EVALUATION_DIR = (
    pathlib.Path(__file__).resolve().parent.parent.parent / "analysis_v2" / "evaluation"
)

# Files that legitimately call stats.spearmanr for non-IC purposes
SPEARMANR_WHITELIST: frozenset[str] = frozenset(
    {
        "statistics/audit/pit_audit.py",  # PIT audit: per-stock spearmanr (not cross-sectional IC)
        "statistics/adversarial.py",  # shuffled single-series comparison
        "statistics/anti_overfit.py",  # shuffled single-series comparison
        "statistics/quality_gate.py",  # quintile monotonicity test
        "statistics/factor_quality/comprehensive.py",  # compares two factor versions
    }
)

# Files that legitimately use .rank().corrwith() for non-IC purposes
RANK_CORRWITH_WHITELIST: frozenset[str] = frozenset(
    {
        "statistics/scoring.py",  # FactorScorer uses QualityGateResult, not raw IC
    }
)


def _find_py_files() -> list[pathlib.Path]:
    """Recursively find all .py files under evaluation/."""
    return sorted(EVALUATION_DIR.rglob("*.py"))


def _relative_name(path: pathlib.Path) -> str:
    """Get path relative to evaluation/."""
    return str(path.relative_to(EVALUATION_DIR))


def _check_spearmanr_calls(
    tree: ast.Module,
    rel_name: str,
) -> list[str]:
    """Check for stats.spearmanr or scipy.stats.spearmanr calls."""
    if rel_name in SPEARMANR_WHITELIST:
        return []

    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            # stats.spearmanr(...)
            if isinstance(func, ast.Attribute) and func.attr == "spearmanr":
                parent = func.value
                # scipy.stats.spearmanr or stats.spearmanr (from scipy import stats)
                if isinstance(parent, ast.Attribute) and (
                    parent.attr == "stats" or parent.attr == "scipy"
                ):
                    issues.append(
                        f"  Line {node.lineno}: potential IC re-implementation via stats.spearmanr"
                    )
                if isinstance(parent, ast.Name) and parent.id == "spearmanr":
                    # from scipy.stats import spearmanr
                    issues.append(
                        f"  Line {node.lineno}: potential IC re-implementation via direct spearmanr import"
                    )
        # Check imports: from scipy.stats import spearmanr
        if isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name == "spearmanr":
                        # Check for direct usage of spearmanr(...)
                        issues.append(
                            f"  Line {node.lineno}: direct spearmanr import from scipy.stats"
                        )
    return issues


def _check_rank_corrwith_calls(
    tree: ast.Module,
    rel_name: str,
) -> list[str]:
    """Check for .rank().corrwith() chains."""
    if rel_name in RANK_CORRWITH_WHITELIST:
        return []
    # Already done by previous agent: fast_batch_evaluator and composite/evaluation
    # are already converted. This is a regression guard.
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "corrwith":
                # Check if the receiver is a .rank() call
                if isinstance(func.value, ast.Call):
                    inner = func.value.func
                    if isinstance(inner, ast.Attribute) and inner.attr == "rank":
                        issues.append(
                            f"  Line {node.lineno}: potential IC re-implementation via .rank().corrwith()"
                        )
    return issues


def test_ic_source_of_truth() -> None:
    """Verify IC is not re-implemented in evaluation/."""
    py_files = _find_py_files()
    all_issues: list[tuple[str, list[str]]] = []

    for path in py_files:
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError:
            pytest.fail(f"Syntax error in {_relative_name(path)}")
        rel_name = _relative_name(path)

        spearmanr_issues = _check_spearmanr_calls(tree, rel_name)
        rank_issues = _check_rank_corrwith_calls(tree, rel_name)

        combined = spearmanr_issues + rank_issues
        if combined:
            all_issues.append((rel_name, combined))

    if all_issues:
        msg_lines = [
            "Cross-sectional IC is re-implemented outside core/ic_core.py.\n"
            "Use analysis_v2.core.ic_core.cross_sectional_ic() instead:\n"
            "    from analysis_v2.core.ic_core import cross_sectional_ic\n"
            "    ic_series = cross_sectional_ic(factor, returns, method='rank', min_stocks=10)\n"
        ]
        for fname, issues in all_issues:
            msg_lines.append(f"\n{fname}:")
            msg_lines.extend(issues)
        pytest.fail("\n".join(msg_lines))
