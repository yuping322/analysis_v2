"""Architecture tests — prevent regression of known structural patterns.

All cross-sectional IC computation must converge on core/ic_core.py.
Files allowed to use spearmanr directly are documented below by reason.
"""

from __future__ import annotations

import ast
import pathlib
import re as _re
import sys

import pytest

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
    # ── ml/ (pooled spearmanr for model training / evaluation; NOT cross-sectional IC) ──
    "ml/train_commercial_factors.py",
    "ml/platform/ml/v3_ml/model_training.py",  # pooled spearmanr for model training (not CS IC)
    "ml/platform/components/rules/rule_diagnostics.py",  # per-date IC for rule diagnostics (flat DF, not panel-based)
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


# ═══════════════════════════════════════════════════════════════════════════
# ADR-0004 — unified strategy comparability guardrails
# ═══════════════════════════════════════════════════════════════════════════

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_IMPORT_RE = _re.compile(r"^\s*(?:from|import)\s+analysis_v2\.(strategies|ml)\b")


def test_no_root_strategies_package():
    """The repo-root strategies/ package (self-contained registry + engine,
    parallel to analysis_v2/strategies/) must not come back (ADR-0004)."""
    assert not (_REPO_ROOT / "strategies").exists(), (
        "Root-level strategies/ package reappeared — strategies belong in "
        "analysis_v2/strategies/ (see analysis_v2/strategies/regime/ for S1-S4)."
    )


def test_no_mining_module():
    """analysis_v2/mining/ was retired 2026-07-17 — GA-based factor mining
    now happens in the separate qsearch project (file-protocol boundary,
    no Python import). See docs/design/foundation_consolidation_plan_20260717.md
    and git tag pre-mining-retirement for history."""
    assert not (_REPO_ROOT / "analysis_v2" / "mining").exists(), (
        "analysis_v2/mining/ reappeared — factor mining belongs in the "
        "separate qsearch project; analysis_v2 only consumes its output "
        "via the api facade / file protocol, never via Python import."
    )
    assert not (_REPO_ROOT / "analysis_v2" / "ml" / "platform" / "mining").exists(), (
        "analysis_v2/ml/platform/mining/ reappeared (retired alongside "
        "analysis_v2/mining/)."
    )
    assert not (
        _REPO_ROOT / "analysis_v2" / "ml" / "platform" / "pipeline" / "alpha_lab"
    ).exists(), "analysis_v2/ml/platform/pipeline/alpha_lab/ reappeared (retired 2026-07-17)."


def test_no_qsearch_import():
    """analysis_v2 must never import qsearch — the two projects communicate
    only through analysis_v2.api / the file protocol (qsearch reads analysis_v2
    data_cache files directly; qsearch never becomes a Python dependency of
    analysis_v2)."""
    qsearch_import_re = _re.compile(r"^\s*(?:from|import)\s+qsearch\b")
    offenders = []
    for path in sorted((_REPO_ROOT / "analysis_v2").rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if qsearch_import_re.match(line):
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "analysis_v2/ must not import qsearch:\n" + "\n".join(offenders)


def test_backtesting_does_not_import_strategies_or_ml():
    backtesting_dir = _REPO_ROOT / "analysis_v2" / "backtesting"
    offenders = []
    for path in sorted(backtesting_dir.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = _IMPORT_RE.match(line)
            if m and m.group(1) in ("strategies", "ml"):
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "backtesting/ must not import strategies/ml:\n" + "\n".join(offenders)


def test_strategies_does_not_import_ml():
    strategies_dir = _REPO_ROOT / "analysis_v2" / "strategies"
    offenders = []
    for path in sorted(strategies_dir.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = _IMPORT_RE.match(line)
            if m and m.group(1) == "ml":
                offenders.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "strategies/ must not import ml:\n" + "\n".join(offenders)


def test_shared_cost_defaults_are_consistent():
    """All backtest entry points default to the same TradingCosts (ADR-0004)."""
    import inspect

    from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
    from analysis_v2.backtesting.engine import single_factor_backtest
    from analysis_v2.backtesting.factor_strategy import FactorStrategyConfig
    from analysis_v2.backtesting.types import BacktestConfig
    from analysis_v2.backtesting.unified_bt import run_backtest

    engine_sig = inspect.signature(single_factor_backtest)
    unified_sig = inspect.signature(run_backtest)

    assert engine_sig.parameters["commission"].default == DEFAULT_COSTS.commission
    assert engine_sig.parameters["slippage"].default == DEFAULT_COSTS.slippage
    assert engine_sig.parameters["stamp_tax"].default == DEFAULT_COSTS.stamp_tax
    assert FactorStrategyConfig().commission == DEFAULT_COSTS.commission
    assert FactorStrategyConfig().slippage == DEFAULT_COSTS.slippage
    assert BacktestConfig().commission == DEFAULT_COSTS.commission
    assert BacktestConfig().risk_free_rate == DEFAULT_COSTS.risk_free_rate
    assert unified_sig.parameters["cost_bp"].default == pytest.approx(DEFAULT_COSTS.cost_bp)


def test_run_strategy_backtest_is_exported():
    from analysis_v2.backtesting import DEFAULT_COSTS, TradingCosts, run_strategy_backtest

    assert callable(run_strategy_backtest)
    assert isinstance(DEFAULT_COSTS, TradingCosts)


@pytest.mark.parametrize(
    "name",
    ["S1_RegimeConditional", "S2_DynamicWeights", "S3_FscoreQuality", "S4_LowVolDefensive"],
)
def test_regime_strategy_registered_and_conformant(name):
    from analysis_v2.strategies.protocol import Strategy
    from analysis_v2.strategies.registry import ALL_STRATEGIES, strategy_registry

    assert name in ALL_STRATEGIES
    instance = strategy_registry.get(name)
    assert isinstance(instance, Strategy)
    assert instance.name


def test_legacy_strategy_metadata_has_single_source():
    """ml/platform's legacy strategy metadata must be the same object as the
    canonical analysis_v2.strategies.legacy registry, not a duplicate."""
    from analysis_v2.ml.platform.components.strategy import (
        legacy_strategies as ml_legacy_module,
    )
    from analysis_v2.strategies import legacy as canonical_legacy_module

    assert ml_legacy_module.LEGACY_STRATEGIES is canonical_legacy_module.LEGACY_STRATEGIES


# ═══════════════════════════════════════════════════════════════════════════
# ADR-0005 — backtest execution-core consolidation guardrails
# ═══════════════════════════════════════════════════════════════════════════

_ML_BACKTEST_DIR = _REPO_ROOT / "analysis_v2" / "ml" / "platform" / "components" / "backtest"
_MODULES_REQUIRING_DELEGATION = ("daily_engine.py", "long_only.py")
_DELEGATION_IMPORT_RE = _re.compile(
    r"from analysis_v2\.backtesting\.(strategy_runner|cost_model) import"
)


def _delegates_to_strategy_runner(path: pathlib.Path) -> bool:
    return bool(_DELEGATION_IMPORT_RE.search(path.read_text(encoding="utf-8")))


def test_ml_backtest_components_delegate_execution_core():
    """ml/platform/components/backtest/ must delegate return/cost math to
    analysis_v2.backtesting.strategy_runner / cost_model, per ADR-0005,
    instead of re-implementing the execution core locally."""
    offenders = []
    for name in _MODULES_REQUIRING_DELEGATION:
        path = _ML_BACKTEST_DIR / name
        if not path.exists():
            continue
        if not _delegates_to_strategy_runner(path):
            offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert not offenders, (
        "ml backtest components must import from "
        "analysis_v2.backtesting.strategy_runner/cost_model instead of "
        f"re-implementing execution math locally: {offenders}"
    )
