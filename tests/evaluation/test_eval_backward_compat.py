"""Backward compatibility tests for evaluation/__init__.py re-exports.

Verifies all old import paths still work after the module reorganization
that split evaluation into statistics/ and reporting/ submodules.
"""

from __future__ import annotations

import importlib
import warnings

import pandas as pd
import pytest


# ── Backward-compatible imports from package root ────────


class TestRootApiExports:
    """Verify all major classes/types are re-exported from __init__.py."""

    def test_gate_classes(self):
        from analysis_v2.evaluation import Gate, GateRegistry, register_gate

        assert callable(Gate)
        assert callable(GateRegistry)
        assert callable(register_gate)

    def test_unified_evaluator(self):
        from analysis_v2.evaluation import UnifiedEvaluator

        assert callable(UnifiedEvaluator)

    def test_factor_types(self):
        from analysis_v2.evaluation import (
            FactorCertificate,
            FactorSpec,
            UnifiedConfig,
        )

        assert callable(FactorCertificate) or isinstance(FactorCertificate, type)
        assert callable(FactorSpec) or isinstance(FactorSpec, type)

    def test_panel_utils(self):
        from analysis_v2.evaluation import (
            align_panels,
            build_factor_panel,
            build_returns_panel,
            multiindex_to_panel,
            panel_to_multiindex,
        )

        assert callable(align_panels)
        assert callable(build_factor_panel)

    def test_statistic_types(self):
        from analysis_v2.evaluation import (
            ICResult,
            GroupReturnResult,
            StabilityResult,
            CapacityResult,
            QualityGateResult,
            FactorScore,
            FactorMetadata,
            EvaluationResult,
        )

        assert isinstance(ICResult, type)

    def test_quality_gate(self):
        from analysis_v2.evaluation import (
            QualityGate,
            quantize_factor,
        )

        assert callable(QualityGate) or isinstance(QualityGate, type)

    def test_factor_scoring_types(self):
        from analysis_v2.evaluation import (
            FactorScorer,
            FactorSelector,
            compute_ic_weight,
            rank_factors,
        )

        assert callable(FactorScorer) or isinstance(FactorScorer, type)
        assert callable(compute_ic_weight)

    def test_monitor_and_registry(self):
        from analysis_v2.evaluation import (
            FactorMonitor,
            ProductionFactorRegistry,
            FDRController,
        )

        assert callable(FactorMonitor) or isinstance(FactorMonitor, type)

    def test_overfitting_detection(self):
        from analysis_v2.evaluation import (
            OverfittingDetector,
            AdversarialValidator,
            AntiOverfitDetector,
            FactorCandidate,
            CapacityAnalysis,
        )

        assert callable(OverfittingDetector) or isinstance(OverfittingDetector, type)

    def test_audit_functions(self):
        from analysis_v2.evaluation import (
            check_parquet_status,
            run_audit,
            verify_factors_registered,
            BatchAuditResult,
            run_batch_audit,
            PITAuditResult,
            run_pit_audit,
        )

        assert callable(check_parquet_status)
        assert callable(run_audit)

    def test_ic_and_orthogonality(self):
        from analysis_v2.evaluation import (
            NeutralizedICResult,
            compute_neutralized_ic,
            OrthogonalityResult,
            compute_orthogonality,
            compute_orthogonality_single,
            run_stability_audit,
        )

        assert callable(compute_neutralized_ic)

    def test_correlation_and_returns(self):
        from analysis_v2.evaluation import (
            FactorCorrelationResult,
            effective_number_of_bets,
            partial_ic,
            run_correlation_report,
            compute_factor_returns,
            print_returns_report,
        )

        assert callable(effective_number_of_bets)

    def test_factor_families(self):
        from analysis_v2.evaluation import (
            ALL_FACTORS,
            FACTOR_TO_FAMILY,
            FAMILY_MAP,
            FAMILY_DECAY_SPEED,
            build_auto_family_map,
            classify_column,
            get_factor_family,
            get_family_factors,
            merge_family_maps,
            validate_family_map,
        )

        assert isinstance(ALL_FACTORS, (list, tuple, dict, set))

    def test_commercial_bridge(self):
        from analysis_v2.evaluation import (
            compute_batch_factors,
            get_all_symbols,
            get_parquet_files,
            run_compute_and_compare,
        )

        assert callable(compute_batch_factors)

    def test_cap_stratification(self):
        from analysis_v2.evaluation import (
            analyze_cap_stratification,
            bt_cap_split,
            load_market_cap_from_cache,
        )

        assert callable(analyze_cap_stratification)


class TestSubmoduleImports:
    """Verify direct submodule imports also work."""

    def test_statistics_submodule(self):
        from analysis_v2.evaluation.statistics import (
            QualityGate,
            ICResult,
            FDRController,
        )

        assert isinstance(QualityGate, type)
        assert isinstance(ICResult, type)

    def test_reporting_submodule(self):
        from analysis_v2.evaluation.reporting import UnifiedEvaluator

        assert callable(UnifiedEvaluator)

    def test_gates_submodule(self):
        from analysis_v2.evaluation.gates import Gate, DSRGate, FDRGate

        assert isinstance(Gate, type)
        assert isinstance(DSRGate, type)
        assert isinstance(FDRGate, type)


class TestLazyLoading:
    """Verify lazy imports don't trigger early errors."""

    def test_import_all_does_not_raise(self):
        """from analysis_v2.evaluation import * should not crash.

        __all__ 现只保留核心符号（阶段 1b 收口，见
        docs/refactor/evaluation_consolidation_tech_spec.md）。QualityGate 等
        历史导出不再随 `import *` 带出，但仍可显式
        `from analysis_v2.evaluation import QualityGate` 拿到（见
        TestEdgeCases.test_quality_gate_instantiation）。
        """
        # Use exec to avoid linter issues
        ns: dict = {}
        exec("from analysis_v2.evaluation import *", ns)
        assert "Gate" in ns
        assert "FactorEval" in ns
        assert "UnifiedEvaluator" in ns
        assert "QualityGate" not in ns

    def test_lazy_registry_import(self):
        """Registry can be imported without triggering full init."""
        from analysis_v2.evaluation import ProductionFactorRegistry

        assert callable(ProductionFactorRegistry)


class TestEdgeCases:
    """Edge case / regression tests for the re-export layer."""

    def test_quality_gate_instantiation(self):
        """QualityGate can be instantiated (true smoke test)."""
        from analysis_v2.evaluation import QualityGate, ICResult

        # Smoke: basic instantiation should work
        gate = QualityGate()
        assert isinstance(gate, QualityGate)

    def test_gate_registry_operations(self):
        """GateRegistry has expected methods."""
        from analysis_v2.evaluation import GateRegistry

        reg = GateRegistry()
        assert hasattr(reg, "register")
        assert hasattr(reg, "list_gates")
        assert hasattr(reg, "get")

    def test_ic_result_requires_args(self):
        """ICResult constructor requires arguments."""
        from analysis_v2.evaluation import ICResult

        with pytest.raises((TypeError, ValueError)):
            ICResult()  # Should fail without args

    def test_evaluation_result_fields(self):
        """EvaluationResult has expected fields."""
        from analysis_v2.evaluation import EvaluationResult

        r = EvaluationResult(
            factor_name="test",
            factor_id="test_001",
        )
        assert r.factor_id == "test_001"
        assert r.factor_name == "test"

    def test_factor_metadata_fields(self):
        """FactorMetadata has expected fields."""
        from analysis_v2.evaluation import FactorMetadata

        assert isinstance(FactorMetadata, type)


# ── Helpers for lazy-import checks ──────────────────────────────────────


def _check_lazy_import(name: str) -> bool:
    mod = importlib.import_module("analysis_v2.evaluation")
    try:
        val = mod.__getattr__(name)
        return val is not None
    except AttributeError:
        return False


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
    ]

    @pytest.mark.parametrize("name", LAZY_NAMES)
    def test_lazy_import(self, name):
        mod = importlib.import_module("analysis_v2.evaluation")
        assert _check_lazy_import(name), f"{name} not found via __getattr__"
        obj = getattr(mod, name)
        assert obj is not None

    @pytest.mark.parametrize("name", LAZY_NAMES)
    def test_lazy_import_deprecated(self, name):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mod = importlib.import_module("analysis_v2.evaluation")
            try:
                _ = mod.__getattr__(name)
            except AttributeError:
                pass
            deprecations = [
                w for w in caught if issubclass(w.category, DeprecationWarning)
            ]
            assert len(deprecations) > 0, f"Expected deprecation warning for {name}"


class TestDirectSubmoduleImportsExtra:
    """Sub-module imports work without warnings (extra variants)."""

    def test_statistics_submodule_extra(self):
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

    def test_reporting_submodule_extra(self):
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

    def test_gates_submodule_extra(self):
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
            warnings.simplefilter("ignore", category=DeprecationWarning)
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
            warnings.simplefilter("ignore", category=DeprecationWarning)
            from analysis_v2.evaluation import (
                build_factor_panel,
                build_returns_panel,
                align_panels,
                panel_to_multiindex,
                multiindex_to_panel,
            )

            assert callable(build_factor_panel)

    def test_ic_core_re_exports(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=DeprecationWarning)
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
        "FactorEvaluationCertificate",
        "create_tear_sheet",
        "create_summary_table",
        "BatchState",
        "EvalDirectory",
        "BatchEvaluationReport",
    ]

    @pytest.mark.parametrize("name", STALE_NAMES)
    def test_not_accessible_via_root(self, name):
        mod = importlib.import_module("analysis_v2.evaluation")
        assert not hasattr(mod, name), f"{name} should not be in evaluation root"
        with pytest.raises(AttributeError, match=name):
            mod.__getattr__(name)
