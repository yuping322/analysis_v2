"""Tests for backward-compatible import paths in evaluation/__init__.py.

Verifies that old-style lazy imports still resolve correctly
and that new-style direct imports are the recommended path.
"""

from __future__ import annotations

import importlib
import sys
import warnings

import pytest


def _check_lazy_import(name: str) -> bool:
    """Check that a name is accessible via evaluation.__getattr__."""
    mod = importlib.import_module("analysis_v2.evaluation")
    try:
        val = mod.__getattr__(name)
        return val is not None
    except AttributeError:
        return False


# The actual _LAZY entries in __init__.py (without is_deprecated flag):
#   TraceResult, trace_snapshot                         (no deprecation)
#   fast_ic_eval, run_factor_pool                       (no deprecation)
#   CandidatePackage, CandidatePackageManifest,
#   CertificatePackage, PackageIO                       (no deprecation)
#   compute_factor_correlation,
#   compute_factor_orthogonality                        (no deprecation)


class TestLazyNonDeprecatedImports:
    """Non-deprecated lazy imports work without warnings."""

    LAZY_NAMES = [
        "fast_ic_eval",
        "run_factor_pool",
        "TraceResult",
        "trace_snapshot",
        "CandidatePackage",
        "CandidatePackageManifest",
        "CertificatePackage",
        "PackageIO",
        "compute_factor_correlation",
        "compute_factor_orthogonality",
    ]

    @pytest.mark.parametrize("name", LAZY_NAMES)
    def test_lazy_import(self, name):
        """Lazy import resolves to a non-None object."""
        mod = importlib.import_module("analysis_v2.evaluation")
        # Verify via __getattr__
        assert _check_lazy_import(name), f"{name} not found via __getattr__"
        # Verify via actual import
        obj = getattr(mod, name)
        assert obj is not None

    @pytest.mark.parametrize("name", LAZY_NAMES)
    def test_lazy_import_no_warning(self, name):
        """No deprecation warning for non-deprecated lazy imports."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mod = importlib.import_module("analysis_v2.evaluation")
            try:
                _ = mod.__getattr__(name)
            except AttributeError:
                pass
            deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            assert len(deprecations) == 0, f"Unexpected deprecation warnings: {deprecations}"


class TestDirectSubmoduleImports:
    """Sub-module imports work without warnings."""

    def test_statistics_submodule(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from analysis_v2.evaluation.statistics import (
                QualityGate,
                FactorMonitor,
                FDRController,
                FactorCandidate,
                ICResult,
            )
            assert QualityGate is not None

    def test_reporting_submodule(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from analysis_v2.evaluation.reporting import (
                UnifiedEvaluator,
                OOSCertificate,
                FactorReport,
                CandidatePackage,
                PackageIO,
            )
            assert UnifiedEvaluator is not None

    def test_gates_submodule(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from analysis_v2.evaluation.gates import (
                Gate,
                GateRegistry,
                OOSGateWrapper,
                QualityGateWrapper,
                FDRGate,
            )
            assert Gate is not None

    def test_root_public_api(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from analysis_v2.evaluation import (
                UnifiedEvaluator,
                Gate,
                GateRegistry,
                QualityGate,
                FactorMonitor,
                FactorCertificate,
                FactorSpec,
                UnifiedConfig,
                OOSCertificate,
                generate_oos_certificate,
                ICResult,
            )
            assert QualityGate is not None

    def test_root_panel_utils(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from analysis_v2.evaluation import (
                build_factor_panel,
                build_returns_panel,
                align_panels,
                panel_to_multiindex,
                multiindex_to_panel,
            )
            assert callable(build_factor_panel)

    def test_ic_core_re_exports(self):
        """IC core functions are forwarded without warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from analysis_v2.evaluation import (
                cross_sectional_ic,
                ic_half_life,
                ic_ir,
                ic_mean,
                ic_summary,
            )
            assert callable(cross_sectional_ic)


class TestNoStaleDeprecatedPaths:
    """Names that were removed from __init__ are NOT accessible."""

    STALE_NAMES = [
        "FactorEvaluationCertificate",  # moved out of __init__ public API
        "create_tear_sheet",
        "create_summary_table",
        "BatchState",
        "EvalDirectory",
        "BatchEvaluationReport",
    ]

    @pytest.mark.parametrize("name", STALE_NAMES)
    def test_not_accessible_via_root(self, name):
        """These names are no longer in evaluation public API."""
        mod = importlib.import_module("analysis_v2.evaluation")
        assert not hasattr(mod, name), f"{name} should not be in evaluation root"
        # __getattr__ should raise AttributeError
        with pytest.raises(AttributeError, match=name):
            mod.__getattr__(name)
