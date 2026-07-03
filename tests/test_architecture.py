"""Architecture tests — prevent regression of known structural patterns.

All cross-sectional IC computation must converge on core/ic_core.py.
Files allowed to use spearmanr directly are documented below by reason.
"""

from __future__ import annotations

import ast
import pathlib
import sys

SCAN_ROOTS: list[pathlib.Path] = [
    pathlib.Path("analysis_v2/evaluation"),
    pathlib.Path("analysis_v2/ml"),
    pathlib.Path("analysis_v2/scoring"),
]

# Allowlist: paths are relative to analysis_v2/.
# Each entry documents WHY the file uses spearmanr for a purpose OTHER than
# cross-sectional IC (the single source of truth is core/ic_core.py).
#
# Domains:
#   evaluation/ — factor / signal statistical evaluation
#   ml/         — model training (pooled spearmanr), factor selection (per-date IC via flat DF)
#   scoring/    — asset scoring (no spearmanr usage yet)
ALLOWED_SPEARMANR_FILES: frozenset[str] = frozenset({
    # ── evaluation/ ──────────────────────────────────────────────
    "evaluation/statistics/quality_gate.py",                     # monotonicity check of group means (not IC)
    "evaluation/statistics/adversarial.py",                      # permutation test inner loop (per-shuffle IC)
    "evaluation/statistics/anti_overfit.py",                     # permutation test inner loop (per-shuffle IC)
    "evaluation/statistics/pit_audit.py",                        # pooled rolling window correlation (time × stocks)
    "evaluation/statistics/factor_quality/comprehensive.py",     # two-factor IC comparison (equiv test)
    # ── ml/v2/research/ (select_significant — flat-DF per-date IC for factor preselection) ──
    "ml/v2/research/compute_dynamic.py",
    "ml/v2/research/compute_final.py",
    "ml/v2/research/compute_june.py",
    "ml/v2/research/compute_june_v2.py",
    "ml/v2/research/compute_multi_period.py",
    "ml/v2/research/compute_real.py",
    # ── ml/ (pooled spearmanr for model training / evaluation; NOT cross-sectional IC) ──
    "ml/train_commercial_factors.py",
    "ml/utils.py",
    "ml/v2/optimization/utils.py",
    "ml/v2/evaluation/metrics.py",
    "ml/v2/tests/test_pbt_p1_pit_consistency.py",
    "ml/v3/rules/rule_diagnostics.py",
    "ml/platform/evaluators/v2_metrics.py",  # factor-model rank correlation (not CS IC)
    "ml/v3/ml/model_training.py",
    "ml/platform/ml/v3_ml/model_training.py",  # pooled spearmanr for model training (not CS IC)
    "ml/platform/components/rules/rule_diagnostics.py",  # per-date IC for rule diagnostics (flat DF, not panel-based)
    "ml/v3/pipelines/train_composite_22.py",
    "ml/v3/tests/test_bug_conditions.py",
    "ml/v3/tests/test_ic_calculation_consistency.py",
    # ── ml/platform/evaluators/ (batch vector correlation, delegates panel IC to core/ic_core) ──
    "ml/platform/evaluators/v2_metrics.py",  # compute_rank_ic: pairwise Spearman, NOT cross-sectional IC
    # ── ml/platform/components/optimization/ (parameter optimization, uses rank correlation, not CS IC) ──
    "ml/platform/components/optimization/utils.py",
})

IC_CORE_SPEARMANR = pathlib.Path("analysis_v2/core/ic_core.py")
IC_KERNELS_NUMBA = pathlib.Path("analysis_v2/core/_ic_kernels.py")


def _find_spearmanr_users(root: pathlib.Path) -> list[str]:
    """Scan root/ for files that import and call spearmanr.

    Returns paths relative to *root* (not analysis_v2/).
    """
    users: list[str] = []
    for pyfile in sorted(root.rglob("*.py")):
        if pyfile.name == "__init__.py":
            continue
        # Exclude the single-source-of-truth and its Numba-accelerated extension
        if pyfile.resolve() in (IC_CORE_SPEARMANR.resolve(), IC_KERNELS_NUMBA.resolve()):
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
            users.append(pyfile.relative_to(root).as_posix())

    return users


def test_no_new_spearmanr_ic():
    """No NEW file should re-implement spearmanr-based IC.

    Scans evaluation/, ml/, and scoring/ for any spearmanr call not in the
    allowlist.  The single source of truth for cross-sectional IC is
    core/ic_core.py — all new IC code must go through that module.
    """
    violators: list[str] = []
    for root in SCAN_ROOTS:
        prefix = f"{root.name}/"
        for relpath in _find_spearmanr_users(root):
            fullpath = prefix + relpath
            if fullpath not in ALLOWED_SPEARMANR_FILES:
                violators.append(fullpath)

    assert not violators, (
        f"Found NEW file(s) re-implementing spearmanr IC:\n"
        f"  {chr(10).join('  ' + v for v in violators)}\n\n"
        f"All cross-sectional IC must go through core/ic_core.cross_sectional_ic().\n\n"
        f"To allowlist a file, add it to ALLOWED_SPEARMANR_FILES with a comment\n"
        f"explaining why its spearmanr usage is structurally different from IC."
    )


SCORING_ROOT = pathlib.Path("analysis_v2/scoring")


def _has_evaluation_internal_import(pyfile: pathlib.Path) -> bool:
    """Check if scoring file imports from evaluation internal submodules."""
    try:
        tree = ast.parse(pyfile.read_text())
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith("analysis_v2.evaluation."):
                return True
    return False


def test_scoring_no_evaluation_internals():
    """scoring/ must not import from evaluation internal submodules.

    Only the public API (from analysis_v2.evaluation import X) is permitted.
    Internal submodules like evaluation.statistics.*, evaluation.reporting.*
    are off-limits.
    """
    violators: list[str] = []
    for pyfile in sorted(SCORING_ROOT.rglob("*.py")):
        if pyfile.name == "__init__.py":
            continue
        if _has_evaluation_internal_import(pyfile):
            violators.append(pyfile.relative_to(SCORING_ROOT.parent).as_posix())
    assert not violators, (
        f"scoring/ imports from evaluation internal submodules:\n"
        f"  {chr(10).join(chr(32) * 4 + v for v in violators)}\n\n"
        f"Use the public API: from analysis_v2.evaluation import X"
    )
