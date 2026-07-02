"""Architecture tests — prevent regression of known structural patterns."""

from __future__ import annotations

import ast
import pathlib
import sys

EVALUATION_ROOT = pathlib.Path("analysis_v2/evaluation")

# Known allowlisted files that legitimately use spearmanr for purposes OTHER
# than cross-sectional IC computation:
#   - quality_gate.py:  monotonicity check of group means (not IC)
#   - adversarial.py:    permutation test inner loop (per-shuffle IC, not cross-sectional)
#   - anti_overfit.py:   permutation test inner loop (per-shuffle IC, not cross-sectional)
#   - pit_audit.py:      pooled rolling window correlation (time × stocks, not per-date IC)
#
# All cross-sectional IC computation must go through core/ic_core.py.
ALLOWED_SPEARMANR_FILES: frozenset[str] = frozenset({
    "statistics/quality_gate.py",       # monotonicity check of group means (not IC)
    "statistics/adversarial.py",        # permutation test inner loop
    "statistics/anti_overfit.py",       # permutation test inner loop
    "statistics/pit_audit.py",          # pooled rolling window correlation
    "statistics/factor_quality/comprehensive.py",  # two-factor IC comparison (equiv test)
})


def _find_spearmanr_users(root: pathlib.Path) -> list[str]:
    """Scan evaluation/ for files that import and call spearmanr."""
    violators: list[str] = []
    for pyfile in sorted(root.rglob("*.py")):
        if pyfile.name == "__init__.py":
            continue
        try:
            tree = ast.parse(pyfile.read_text())
        except SyntaxError:
            continue

        # Check if scipy/spearmanr is imported AND used
        imports_scipy_stats = False
        imports_spearmanr = False

        for node in ast.walk(tree):
            # from scipy import stats
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "scipy"
                and any(a.name == "stats" for a in node.names)
            ):
                imports_scipy_stats = True
            # from scipy.stats import spearmanr
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "scipy.stats"
                and any(a.name == "spearmanr" for a in node.names)
            ):
                imports_spearmanr = True

        if not imports_scipy_stats and not imports_spearmanr:
            continue

        # Check if spearmanr is actually called
        spearmanr_called = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                # stats.spearmanr(...)
                if isinstance(func, ast.Attribute) and func.attr == "spearmanr":
                    if isinstance(func.value, ast.Name) and func.value.id == "stats":
                        spearmanr_called = True
                        break
                # spearmanr(...) — direct call after `from scipy.stats import spearmanr`
                if isinstance(func, ast.Name) and func.id == "spearmanr":
                    spearmanr_called = True
                    break

        if spearmanr_called:
            relpath = pyfile.relative_to(root).as_posix()
            if relpath not in ALLOWED_SPEARMANR_FILES:
                violators.append(relpath)

    return violators


def test_no_new_spearmanr_ic():
    """No NEW file in evaluation/ should re-implement spearmanr-based IC.

    All cross-sectional IC must converge on core/ic_core.py.
    The allowlisted files use spearmanr for structurally different purposes
    (monotonicity checks, permutation loops, pooled window correlation).
    """
    violators = _find_spearmanr_users(EVALUATION_ROOT)
    assert not violators, (
        f"Found NEW file(s) in evaluation/ re-implementing spearmanr IC:\n"
        f"  {chr(10).join('  ' + v for v in violators)}\n\n"
        f"All cross-sectional IC must go through core/ic_core.cross_sectional_ic().\n"
        f"Add new files to ALLOWED_SPEARMANR_FILES in this test ONLY if they\n"
        f"use spearmanr for a purpose structurally different from cross-sectional IC."
    )
