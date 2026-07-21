"""Smoke-import 全部 evaluation/ 外部调用方用到的 import 路径。

用途: evaluation 模块整治过程中，每挪一批文件后跑一次，确认没有断链。
用完可删（scripts/debug/ 约定：调试用临时脚本，用完即删）。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

IMPORTS: list[str] = [
    # 统一入口
    "from analysis_v2.evaluation import UnifiedEvaluator, FactorSpec, FactorCertificate, UnifiedConfig",
    "from analysis_v2.evaluation import Gate, GateRegistry, register_gate",
    "from analysis_v2.evaluation import QualityGate, FactorMonitor, FactorScorer",
    "from analysis_v2.evaluation import ICResult, GroupReturnResult, EvaluationResult",
    "from analysis_v2.evaluation import align_panels, build_factor_panel, build_returns_panel",
    "from analysis_v2.evaluation import OOSCertificate, generate_oos_certificate",
    "from analysis_v2.evaluation import fast_ic_eval, run_factor_pool",
    "from analysis_v2.evaluation import CandidatePackage, CertificatePackage, PackageIO",
    "from analysis_v2.evaluation import EventStudyAnalyzer, QuarterlyFactorRefresh",
    # 统一门面 FactorEval（新旧路径都要通）
    "from analysis_v2.evaluation.statistics import FactorEval",
    "from analysis_v2.evaluation.statistics.facade import FactorEval",
    "from analysis_v2.evaluation.unified import FactorEval",
    "from analysis_v2.evaluation.unified.evaluator import FactorEval",
    # reporting.unified
    "from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator",
    "from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig, GateResult, GateContext",
    # statistics 门面 + 深路径
    "from analysis_v2.evaluation.statistics import QualityGate, FactorMonitor",
    "from analysis_v2.evaluation.statistics.quality_gate import QualityGate, QualityAnalyzer",
    "from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval",
    "from analysis_v2.evaluation.statistics.factor_correlation import compute_factor_correlation",
    "from analysis_v2.evaluation.statistics.ic import compute_neutralized_ic, run_correlation_report",
    "from analysis_v2.evaluation.statistics.ic.neutralized_ic import compute_neutralized_ic",
    "from analysis_v2.evaluation.statistics.ic.ic_stability import run_stability_audit",
    "from analysis_v2.evaluation.statistics.ic.factor_correlation import compute_factor_correlation",
    "from analysis_v2.evaluation.statistics.ic.orthogonality import compute_orthogonality",
    "from analysis_v2.evaluation.statistics.ic.factor_returns import compute_factor_returns",
    "from analysis_v2.evaluation.statistics.ic.conditional_ic import compute_conditional_ic",
    "from analysis_v2.evaluation.statistics.ic.rolling_ic import RollingICTest",
    "from analysis_v2.evaluation.statistics.neutralized_ic import compute_neutralized_ic",
    "from analysis_v2.evaluation.statistics.ic_stability import run_stability_audit",
    "from analysis_v2.evaluation.statistics.orthogonality import compute_orthogonality",
    "from analysis_v2.evaluation.statistics.factor_returns import compute_factor_returns",
    "from analysis_v2.evaluation.statistics.conditional_ic import compute_conditional_ic",
    "from analysis_v2.evaluation.statistics.rolling_ic import RollingICTest",
    "from analysis_v2.evaluation.conditional_ic import compute_conditional_ic",
    "from analysis_v2.evaluation.rolling_ic import RollingICTest",
    # gates
    "from analysis_v2.evaluation.gates import Gate, GateRegistry, register_gate",
    "from analysis_v2.evaluation.gates.quality_gate import QualityGateWrapper",
    "from analysis_v2.evaluation.gates.oos_gate import OOSGateWrapper",
    # reporting 深路径
    "from analysis_v2.evaluation.reporting.package_protocol import CandidatePackage, CertificatePackage, PackageIO",
    "from analysis_v2.evaluation.reporting.oos_certificate import OOSCertificate",
    "from analysis_v2.evaluation.reporting.eight_dimensions import add_eight_dim_composites",
    "from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import KNOWN_BAD_DATES",
    "from analysis_v2.evaluation.reporting.market_assessment import run_all",
    # pipeline（新路径）+ cli（旧路径 shim）
    "from analysis_v2.evaluation.pipeline import EvaluationEngine, DataLoader, ReportGenerator, FactorDiscovery",
    "from analysis_v2.evaluation.pipeline.discovery import FactorDiscovery",
    "from analysis_v2.evaluation.pipeline.loader import DataLoader",
    "from analysis_v2.evaluation.pipeline.engine import EvaluationEngine",
    "from analysis_v2.evaluation.cli import EvaluationEngine, DataLoader, ReportGenerator, FactorDiscovery",
    # market_assessment (root)
    "from analysis_v2.evaluation.market_assessment import _pipeline",
    # protocol
    "from analysis_v2.evaluation.protocol import load_protocol",
    # 根目录散件
    "from analysis_v2.evaluation.panel_utils import align_panels, build_factor_panel",
    "from analysis_v2.evaluation.rolling_ic import RollingICTest",
    "from analysis_v2.evaluation.curated_factors import *",
    "from analysis_v2.evaluation.conditional_ic import *",
    "from analysis_v2.evaluation.event_study import EventStudyAnalyzer",
    "from analysis_v2.evaluation.cost_adjustment import *",
    "from analysis_v2.evaluation.quarterly_reeval import QuarterlyFactorRefresh",
    # calibration
    "from analysis_v2.evaluation.statistics.calibration import calibrate_ic, check_calibration_health",
    "from analysis_v2.evaluation.statistics.calibration.core import calibrate_ic",
    "from analysis_v2.evaluation.statistics.calibration.drift import check_calibration_health",
    "from analysis_v2.evaluation.statistics.calibration_drift import check_calibration_health",
    # scoring
    "from analysis_v2.evaluation.statistics.scoring import TemporalFactorScore, get_all_dims",
    "from analysis_v2.evaluation.statistics.scoring.scoring import FactorScorer",
    "from analysis_v2.evaluation.statistics.scoring.dimension_mapping import get_all_dims",
    "from analysis_v2.evaluation.statistics.scoring.family_map import ALL_FACTORS",
    "from analysis_v2.evaluation.statistics.scoring.pool_selection import PoolSelectionConfig",
    "from analysis_v2.evaluation.statistics.scoring.temporal_scoring import FactorScore",
    "from analysis_v2.evaluation.statistics.temporal_scoring import FactorScore",
    "from analysis_v2.evaluation.statistics.pool_selection import PoolSelectionConfig",
    "from analysis_v2.evaluation.statistics.dimension_mapping import get_all_dims",
    "from analysis_v2.evaluation.statistics.family_map import ALL_FACTORS",
    # audit
    "from analysis_v2.evaluation.statistics.audit import Ledger, EvalDirectory",
    "from analysis_v2.evaluation.statistics.batch_audit import BatchAuditResult",
    "from analysis_v2.evaluation.statistics.pit_audit import PITAuditResult",
    "from analysis_v2.evaluation.statistics.trace import TraceResult",
    "from analysis_v2.evaluation.statistics.ledger import Ledger",
    "from analysis_v2.evaluation.statistics.eval_directory import EvalDirectory",
]


def main() -> int:
    failures = []
    for stmt in IMPORTS:
        try:
            exec(compile(stmt, "<smoke>", "exec"), {})
        except Exception:
            failures.append((stmt, traceback.format_exc()))

    ok = len(IMPORTS) - len(failures)
    print(f"{ok}/{len(IMPORTS)} import 语句成功")
    if failures:
        print("\n失败列表:")
        for stmt, tb in failures:
            print(f"\n--- {stmt}")
            print(tb.strip().splitlines()[-1])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
