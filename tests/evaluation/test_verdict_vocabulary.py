"""架构不变式 #2 — 裁决词汇只有一个来源: PASS / WEAK / FAIL（+ SKIP）。

升级前状态词汇分裂成至少 4 套（协议 PASS/WEAK/FAIL、FactorCertificate
PASS/WATCH/FAIL、QualityGateResult PASSED/WARNING/FAILED、CLI 自定义
pass/watch/fail），见 docs/design/eval-pipeline-coherence-design.md D1。
这里锁两件事：
  1. analysis_v2/evaluation/ 生产代码里不再出现 "WATCH" 字面量。
  2. GateResult._gate_impact 的裁决语义按设计矩阵工作（穷举组合）。
"""

from __future__ import annotations

import ast
import pathlib

import pytest

EVALUATION_DIR = (
    pathlib.Path(__file__).resolve().parent.parent.parent / "analysis_v2" / "evaluation"
)
CLI_EVAL_FILE = (
    pathlib.Path(__file__).resolve().parent.parent.parent
    / "analysis_v2"
    / "cli_commands"
    / "evaluation.py"
)


def _string_constants(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def test_no_watch_literal_in_evaluation_package():
    offenders = []
    for path in sorted(EVALUATION_DIR.rglob("*.py")):
        for s in _string_constants(path):
            if s == "WATCH":
                offenders.append(str(path.relative_to(EVALUATION_DIR)))
                break
    assert not offenders, (
        f"Found bare 'WATCH' status literal in: {offenders} — "
        f"verdict vocabulary is PASS/WEAK/FAIL, see protocol/v1.yaml certificate.levels"
    )


def test_no_lowercase_watch_literal_in_cli_evaluation():
    offenders = [s for s in _string_constants(CLI_EVAL_FILE) if s == "watch"]
    assert not offenders, (
        "cli_commands/evaluation.py still uses 'watch' — should be 'weak'"
    )


class TestGateImpactMatrix:
    """穷举 status × severity 组合，锁定 _gate_impact 的裁决语义。"""

    @staticmethod
    def _make(status: str, severity: str):
        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name="probe",
            passed=(status == "PASSED"),
            status=status,
            severity=severity,
        )

    @pytest.mark.parametrize("severity", ["blocking", "advisory"])
    @pytest.mark.parametrize("status", ["PASSED", "SKIPPED"])
    def test_passed_and_skipped_never_impact(self, status, severity):
        from analysis_v2.evaluation.reporting.unified import _gate_impact

        assert _gate_impact(self._make(status, severity)) is None

    @pytest.mark.parametrize("severity", ["blocking", "advisory"])
    def test_warned_is_always_weak(self, severity):
        from analysis_v2.evaluation.reporting.unified import _gate_impact

        assert _gate_impact(self._make("WARNED", severity)) == "WEAK"

    @pytest.mark.parametrize("status", ["FAILED", "ERROR"])
    def test_blocking_failure_is_fail(self, status):
        from analysis_v2.evaluation.reporting.unified import _gate_impact

        assert _gate_impact(self._make(status, "blocking")) == "FAIL"

    @pytest.mark.parametrize("status", ["FAILED", "ERROR"])
    def test_advisory_failure_is_weak_not_fail(self, status):
        from analysis_v2.evaluation.reporting.unified import _gate_impact

        assert _gate_impact(self._make(status, "advisory")) == "WEAK"

    def test_status_auto_derives_from_passed_when_unset(self):
        """向后兼容：只传 passed=False 不传 status 时，自动推导为 FAILED。"""
        from analysis_v2.evaluation.unified_types import GateResult

        gr = GateResult(gate_name="probe", passed=False)
        assert gr.status == "FAILED"
        gr2 = GateResult(gate_name="probe", passed=True)
        assert gr2.status == "PASSED"


class TestSeverityBackfill:
    """UnifiedEvaluator 在 Gate 未显式设置 severity 时，从 Gate 类属性回填。"""

    def test_fdr_is_batch_scope(self):
        from analysis_v2.evaluation.gates.fdr_gate import FDRGate

        assert FDRGate.scope == "batch"

    def test_advisory_gates_marked(self):
        from analysis_v2.evaluation.gates.regime_gate import RegimeGate
        from analysis_v2.evaluation.gates.calendar_gate import CalendarGate
        from analysis_v2.evaluation.gates.cross_pool_gate import CrossPoolGate
        from analysis_v2.evaluation.gates.cross_asset_gate import CrossAssetGate
        from analysis_v2.evaluation.gates.wq_gate import WQGate
        from analysis_v2.evaluation.gates.calibration_gate import CalibrationGate
        from analysis_v2.evaluation.gates.adversarial_gate import AdversarialGate
        from analysis_v2.evaluation.gates.anti_overfit_gate import AntiOverfitGate
        from analysis_v2.evaluation.gates.cost_gate import CostGate

        for cls in (
            RegimeGate,
            CalendarGate,
            CrossPoolGate,
            CrossAssetGate,
            WQGate,
            CalibrationGate,
            AdversarialGate,
            AntiOverfitGate,
            CostGate,
        ):
            assert cls.severity == "advisory", cls.__name__

    def test_blocking_gates_are_default(self):
        from analysis_v2.evaluation.gates.quality_gate import QualityGateWrapper
        from analysis_v2.evaluation.gates.oos_gate import OOSGateWrapper
        from analysis_v2.evaluation.gates.dsr_gate import DSRGate
        from analysis_v2.evaluation.gates.pbo_gate import PBOGate
        from analysis_v2.evaluation.gates.neutralized_ic_gate import NeutralizedICGate

        for cls in (
            QualityGateWrapper,
            OOSGateWrapper,
            DSRGate,
            PBOGate,
            NeutralizedICGate,
        ):
            assert cls.severity == "blocking", cls.__name__
