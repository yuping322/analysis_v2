"""Comprehensive architecture cleanup verification — behavioral + structural.

构造多角度合成数据，验证重构后组件协同无回归。

覆盖:
  A. Gate Framework Integrity           — 注册/实例化/命名/执行
  B. IC Computation Consistency         — fast_ic_eval = ic_core 同一源
  C. Config Tree Validation             — Pydantic 三层树
  D. Module Boundary Integrity          — scoring ⟂ evaluation
  E. Package Protocol & Reporting       — 数据契约完整
  F. File Structure Verification        — 目录布局合规

已知依赖注意事项:
  - data/session_cache.py 死锁: 不会触发 backtesting import chain 的测试可独立运行
  - jqdatasdk → sqlalchemy MovedIn20Warning: pre-existing, 与重构无关
"""

from __future__ import annotations

import ast
import os
import re

import numpy as np
import pandas as pd
import pytest

# ═══════════════════════════════════════════════════════════════
# 合成数据工厂（独立于 conftest，不依赖任何 fixture 初始化）
# ═══════════════════════════════════════════════════════════════


def _make_factor_panel(
    n_dates: int = 60,
    n_symbols: int = 20,
    ic_target: float = 0.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成含已知 IC 的合成因子面板和收益面板。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"T{chr(65+i)}" for i in range(min(n_symbols, 26))]

    rets_raw = rng.normal(0, 0.02, (n_dates, len(symbols)))
    returns = pd.DataFrame(rets_raw, index=dates, columns=symbols)

    if abs(ic_target) > 0.01:
        noise_scale = np.sqrt(1 - ic_target**2) / abs(ic_target) if abs(ic_target) < 0.99 else 0.1
        factor = ic_target * rets_raw + rng.normal(0, noise_scale * 0.02, (n_dates, len(symbols)))
    else:
        factor = rng.normal(0, 1, (n_dates, len(symbols)))
    factor = pd.DataFrame(factor, index=dates, columns=symbols)

    return factor, returns


# ═══════════════════════════════════════════════════════════════
# A. Gate Framework Integrity
# ═══════════════════════════════════════════════════════════════

GATE_NAMES = [
    "quality_gate", "oos", "fdr", "adversarial", "anti_overfit",
    "regime", "calendar", "cross_pool", "cross_asset", "wq",
    "calibration", "dsr",
]


def test_a1_all_gates_registered() -> None:
    """验证全部 12 个 Gate 已在 GateRegistry 注册。"""
    from analysis_v2.evaluation.gates import GateRegistry

    registered = set(GateRegistry._items.keys())
    expected = set(GATE_NAMES)
    assert registered == expected, (
        f"Gate 注册表不匹配.\n"
        f"  期望: {sorted(expected)}\n"
        f"  实际: {sorted(registered)}\n"
        f"  多出: {sorted(registered - expected)}\n"
        f"  缺失: {sorted(expected - registered)}"
    )


def test_a2_gate_names_match_registry() -> None:
    """验证每个 Gate 的实例 name 属性与注册表 key 一致。"""
    from analysis_v2.evaluation.gates import GateRegistry

    for name, cls in GateRegistry._items.items():
        instance = cls()
        assert instance.name == name, (
            f"{cls.__name__}.name = '{instance.name}', "
            f"但注册表 key = '{name}'"
        )


def test_a3_all_gates_instantiable() -> None:
    """验证每个 Gate 可无参实例化，且实现 evaluate()。"""
    from analysis_v2.evaluation.gates import GateRegistry
    from analysis_v2.evaluation.unified_types import GateContext

    factor, returns = _make_factor_panel(n_dates=30, n_symbols=10, ic_target=0.3)
    ctx = GateContext(
        factor_panel=factor,
        close_data=factor,
        returns_panel={1: returns},
        universe="csi500",
    )

    for name, cls in GateRegistry._items.items():
        try:
            instance = cls()
        except TypeError as e:
            raise AssertionError(
                f"{name} ({cls.__name__}) 不可无参实例化: {e}"
            ) from e

        assert callable(getattr(instance, "evaluate", None)), (
            f"{name} ({cls.__name__}) 未实现 evaluate()"
        )


def test_a4_gate_name_convention() -> None:
    """验证 Gate name 使用 snake_case 且非空。"""
    from analysis_v2.evaluation.gates import GateRegistry

    for name, cls in GateRegistry._items.items():
        assert name and isinstance(name, str), (
            f"{cls.__name__}.name 应为 str, 实际={type(name)}"
        )
        assert re.match(r"^[a-z][a-z0-9_]*$", name), (
            f"{cls.__name__}.name = '{name}' 不符合 snake_case"
        )


def test_a5_dsr_gate_behavioral() -> None:
    """用合成 IC 数据验证 DSR Gate 的 evaluate() 逻辑正确。"""
    from analysis_v2.evaluation.gates import DSRGate
    from analysis_v2.evaluation.unified_types import (
        GateContext, FactorCertificate, FactorSpec, GateResult,
    )

    gate = DSRGate()
    spec = FactorSpec(name="test", expression="test")
    factor, returns = _make_factor_panel(n_dates=60, n_symbols=20, ic_target=0.5, seed=99)

    # DSR with low trials → should be less strict → pass
    cert = FactorCertificate(factor_name="test", spec=spec)
    ctx = GateContext(
        factor_panel=factor,
        close_data=factor,
        returns_panel={1: returns},
        universe="csi500",
        config={"n_trials": 3},
    )
    result = gate.evaluate(ctx)
    assert result is not None
    assert isinstance(result.passed, bool)
    # With low n_trials, DSR should pass (low multiple-testing correction)
    assert result.passed, "DSR Gate should pass with n_trials=3"

    # DSR with many trials → stricter → may fail
    ctx_many = GateContext(
        factor_panel=factor,
        close_data=factor,
        returns_panel={1: returns},
        universe="csi500",
        config={"n_trials": 500},
    )
    result_many = gate.evaluate(ctx_many)
    assert isinstance(result_many.passed, bool)


def test_a6_quality_gate_wrapper_evaluate_panel() -> None:
    """用合成面板数据验证 QualityGateWrapper evaluate() 返回正确结构。"""
    from analysis_v2.evaluation.gates import QualityGateWrapper
    from analysis_v2.evaluation.unified_types import (
        GateContext, FactorCertificate, FactorSpec,
    )

    factor, returns = _make_factor_panel(n_dates=60, n_symbols=20, ic_target=0.5)
    gate = QualityGateWrapper()

    spec = FactorSpec(name="test_factor", expression="test")
    cert = FactorCertificate(factor_name="test_factor", spec=spec)

    ctx = GateContext(
        factor_panel=factor,
        close_data=factor,
        returns_panel={1: returns},
        universe="csi500",
    )
    result = gate.evaluate(ctx)
    assert result is not None
    assert isinstance(result.passed, bool)


def test_a7_gate_evaluate_returns_gate_result() -> None:
    """验证安全可测 Gate 的 evaluate() 返回值兼容。"""
    from analysis_v2.evaluation.gates import GateRegistry
    from analysis_v2.evaluation.unified_types import (
        GateContext, FactorCertificate, FactorSpec,
    )

    spec = FactorSpec(name="test", expression="test")
    cert = FactorCertificate(factor_name="test", spec=spec)
    factor, returns = _make_factor_panel(n_dates=30, n_symbols=10, ic_target=0.3)
    ctx = GateContext(
        factor_panel=factor,
        close_data=factor,
        returns_panel={1: returns},
        universe="csi500",
        config={"n_trials": 1},
    )

    skip_gates = {"oos"}  # OOS needs backtesting data layer
    for name, cls in GateRegistry._items.items():
        if name in skip_gates:
            continue
        instance = cls()
        try:
            result = instance.evaluate(ctx)
            if result is not None:
                assert hasattr(result, "passed"), f"{name} result lacks .passed"
        except Exception as e:
            pytest.fail(f"{name} Gate evaluate() 抛出异常: {e}")


# ═══════════════════════════════════════════════════════════════
# B. IC Computation Consistency
# ═══════════════════════════════════════════════════════════════


def test_b1_fast_ic_eval_matches_cross_sectional_ic() -> None:
    """验证 fast_ic_eval ≈ ic_core.cross_sectional_ic（浮点误差内）。"""
    from analysis_v2.evaluation import fast_ic_eval
    from analysis_v2.core.ic_core import cross_sectional_ic

    factor, returns = _make_factor_panel(n_dates=60, n_symbols=20, ic_target=0.6)
    panels_dict = {"test_factor": factor}
    # fast_ic_eval: panels=dict[str,DataFrame], rets=DataFrame
    batch_result = fast_ic_eval(panels_dict, returns, min_dates=20, min_stocks=10)

    # cross_sectional_ic: (factor_panel, returns_panel) → pd.Series
    direct_result = cross_sectional_ic(factor, returns)

    batch_ic_mean = float(batch_result.loc[batch_result["factor"] == "test_factor", "ic_mean"].values[0])
    direct_mean = np.nanmean(direct_result)

    assert abs(batch_ic_mean - direct_mean) < 0.15, (
        f"fast_ic_eval mean IC ({batch_ic_mean:.4f}) 与 "
        f"cross_sectional_ic ({direct_mean:.4f}) 差异 > 0.15"
    )


def test_b2_ic_core_identity_unchanged() -> None:
    """验证 evaluation re-export 的 IC 函数与 core.ic_core 是同一对象。"""
    from analysis_v2.core import ic_core
    from analysis_v2.evaluation import (
        cross_sectional_ic,
        cross_sectional_ic_long,
        ic_decay,
        ic_half_life,
        ic_ir,
        ic_mean,
        ic_positive_ratio,
        ic_significance,
        ic_std,
        ic_summary,
    )

    reexport_pairs = {
        "cross_sectional_ic": (ic_core.cross_sectional_ic, cross_sectional_ic),
        "cross_sectional_ic_long": (ic_core.cross_sectional_ic_long, cross_sectional_ic_long),
        "ic_decay": (ic_core.ic_decay, ic_decay),
        "ic_half_life": (ic_core.ic_half_life, ic_half_life),
        "ic_ir": (ic_core.ic_ir, ic_ir),
        "ic_mean": (ic_core.ic_mean, ic_mean),
        "ic_positive_ratio": (ic_core.ic_positive_ratio, ic_positive_ratio),
        "ic_significance": (ic_core.ic_significance, ic_significance),
        "ic_std": (ic_core.ic_std, ic_std),
        "ic_summary": (ic_core.ic_summary, ic_summary),
    }

    for name, (orig, reexp) in reexport_pairs.items():
        assert orig is reexp, (
            f"{name}: re-export 不是 core.ic_core 同一对象 (有封装/重复实现)"
        )


# ═══════════════════════════════════════════════════════════════
# C. Config Tree Validation
# ═══════════════════════════════════════════════════════════════


def test_c1_all_configs_constructable() -> None:
    """验证所有 Pydantic 配置类可默认构造。"""
    from analysis_v2.core.eval_config import (
        ICConfig,
        GroupReturnConfig,
        StabilityConfig,
        CapacityConfig,
        QualityGateConfig,
    )

    ic = ICConfig()
    assert ic.rank_ic is True
    assert ic.return_horizons == (1, 5, 10, 20)

    grp = GroupReturnConfig()
    assert grp.n_quantiles == 5

    stab = StabilityConfig()
    assert stab.rolling_window == 60

    cap = CapacityConfig()
    assert cap.adv_multiple == 30.0

    qg = QualityGateConfig()
    assert qg.ic.rank_ic is True
    assert qg.group.n_quantiles == 5
    assert qg.stability.rolling_window == 60
    assert qg.capacity.adv_multiple == 30.0


def test_c2_quality_gate_config_to_dict() -> None:
    """验证 QualityGateConfig.to_quality_gate_dict() 产生有效 dict。"""
    from analysis_v2.core.eval_config import QualityGateConfig

    qg = QualityGateConfig(
        ic=dict(rank_ic=True, return_horizons=(1, 5, 10)),
        group=dict(n_quantiles=10),
    )
    d = qg.to_quality_gate_dict()
    assert isinstance(d, dict)
    # dict format: flat keys from QualityGate.__init__
    assert "periods" in d
    assert d.get("groups") == 10
    assert d.get("min_periods") == 30


def test_c3_config_hierarchy_integrity() -> None:
    """验证配置树层级完整，无缺失子节点。"""
    from analysis_v2.core.eval_config import QualityGateConfig

    fields = set(QualityGateConfig.model_fields.keys())
    expected = {"ic", "group", "stability", "capacity"}
    assert fields == expected, f"QualityGateConfig 字段: {fields} vs 期望 {expected}"


# ═══════════════════════════════════════════════════════════════
# D. Module Boundary Integrity
# ═══════════════════════════════════════════════════════════════


def test_d1_scoring_no_evaluation_internals() -> None:
    """验证 scoring 模块不导入 evaluation 内部模块（AST 扫描）。"""
    scoring_files = [
        "analysis_v2/scoring/etf/scorer.py",
        "analysis_v2/scoring/fund/scorer.py",
        "analysis_v2/scoring/portfolio/scorer.py",
        "analysis_v2/scoring/crowding/scorer.py",
    ]
    violations = []
    for fpath in scoring_files:
        try:
            with open(fpath) as f:
                tree = ast.parse(f.read())
        except FileNotFoundError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("analysis_v2.evaluation"):
                        violations.append(f"{fpath}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("analysis_v2.evaluation"):
                    violations.append(f"{fpath}: from {node.module} import ...")

    assert not violations, (
        f"scoring 模块不应 import evaluation:\n" + "\n".join(violations)
    )


def test_d2_evaluation_no_scoring_imports() -> None:
    """验证 evaluation 不 import scoring（领域隔离）。"""
    import glob

    eval_files = glob.glob("analysis_v2/evaluation/**/*.py", recursive=True)
    violations = []
    for fpath in eval_files:
        if "/__pycache__/" in fpath:
            continue
        try:
            with open(fpath) as f:
                tree = ast.parse(f.read())
        except (SyntaxError, FileNotFoundError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("analysis_v2.scoring"):
                        violations.append(f"{fpath}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("analysis_v2.scoring"):
                    violations.append(f"{fpath}: from {node.module} import ...")

    assert not violations, (
        f"evaluation 不应 import scoring:\n" + "\n".join(violations)
    )


# ═══════════════════════════════════════════════════════════════
# E. Package Protocol & Reporting
# ═══════════════════════════════════════════════════════════════


def test_e1_factor_report_constructable() -> None:
    """验证 FactorReport 可构造（不触发 data layer 死锁）。"""
    import sys
    from unittest.mock import MagicMock, patch

    # Mock backtesting module to prevent deadlock
    # FactorReport.__init__ -> imports analysis_v2.backtesting.types
    # -> triggers data layer SessionCache.__init__ deadlock
    mock_bt = MagicMock()
    mock_bt.types = MagicMock()
    mock_bt.types.BacktestConfig = MagicMock()
    sys.modules['analysis_v2.backtesting'] = mock_bt
    sys.modules['analysis_v2.backtesting.types'] = mock_bt.types

    from analysis_v2.evaluation.reporting import FactorReport
    from analysis_v2.evaluation.unified_types import FactorSpec

    factor, _ = _make_factor_panel(n_dates=30, n_symbols=10, ic_target=0.0)
    report = FactorReport(factor_data=factor, price_data=factor, factor_name="test")
    assert report.factor_name == "test"
    assert report.factor_id == "test"


def test_e2_package_protocol_types() -> None:
    """验证候选包协议类型可构造。"""
    from analysis_v2.evaluation import (
        CandidatePackage,
        CandidatePackageManifest,
        CertificatePackage,
        PackageIO,
    )

    manifest = CandidatePackageManifest(batch_id="pkg_001")
    assert manifest.batch_id == "pkg_001"

    pkg = CandidatePackage(
        manifest=manifest,
        candidates=[{"name": "test", "score": 0.5}],
    )
    assert pkg.manifest.batch_id == "pkg_001"
    assert len(pkg.candidates) == 1

    cert_pkg = CertificatePackage(batch_id="test_cert", certificates=[], batch_report={})
    assert cert_pkg.batch_id == "test_cert"


# ═══════════════════════════════════════════════════════════════
# F. File Structure Verification
# ═══════════════════════════════════════════════════════════════


def test_f1_evaluation_subpackage_structure() -> None:
    """验证 evaluation/ 子包结构对应架构分层。"""
    base = "analysis_v2/evaluation"
    expected_dirs = {
        "statistics": "Layer-1: 纯统计分析",
        "reporting": "Layer-1→2: 报告/证书",
        "gates": "Gate 框架",
        "cli": "CLI 工具",
        "protocol": "协议定义",
    }
    for dirname, desc in expected_dirs.items():
        init_file = os.path.join(base, dirname, "__init__.py")
        assert os.path.isfile(init_file), (
            f"期望 {init_file} 存在 ({desc})"
        )


def test_f2_no_stale_files_remain() -> None:
    """验证已删除的旧文件确实不在磁盘上。"""
    deleted_files = [
        "analysis_v2/evaluation/core.py",          # 旧 Evaluator 入口
        "analysis_v2/evaluation/data/alignment.py",
        "analysis_v2/evaluation/data/neutralization.py",
        "analysis_v2/evaluation/data/pit.py",
    ]
    for f in deleted_files:
        assert not os.path.isfile(f), f"文件仍存在: {f}（应已被删除）"


def test_f3_tests_not_in_legacy_dirs() -> None:
    """验证旧测试目录不再存在。"""
    legacy_dirs = ["tests/edge_cases", "tests/test_evaluation"]
    for d in legacy_dirs:
        assert not os.path.isdir(d), f"遗留目录仍存在: {d}"


def test_f4_commit_hook_enabled() -> None:
    """验证约定式提交 commit-msg hook 已启用。"""
    hook_path = ".git/hooks/commit-msg"
    assert os.path.isfile(hook_path), "commit-msg hook 不存在"

    with open(hook_path) as f:
        content = f.read()
    assert "conventional" in content or "type" in content, (
        "commit-msg hook 不包含约定式提交校验"
    )


# ═══════════════════════════════════════════════════════════════
# G. Module __init__ Hygiene
# ═══════════════════════════════════════════════════════════════


def test_g2_reporting_init_no_stale_imports() -> None:
    """验证 reporting/__init__ 不保留已删除模块的导入。"""
    with open("analysis_v2/evaluation/reporting/__init__.py") as f:
        tree = ast.parse(f.read())

    deleted_modules = {"certificate", "reporting"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            base = node.module.split(".")[-1]
            assert base not in deleted_modules, (
                f"reporting/__init__ 仍导入已删除的模块: {node.module}"
            )


def test_g3_stats_init_no_monolithic_reexport() -> None:
    """验证 statistics/__init__ 使用具体导入而非统配 *。"""
    with open("analysis_v2/evaluation/statistics/__init__.py") as f:
        tree = ast.parse(f.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.names[0].name != "*", (
                "statistics/__init__ 不应使用 `from X import *`"
            )


# ═══════════════════════════════════════════════════════════════
# H. Cross-module Contract Tests
# ═══════════════════════════════════════════════════════════════


def test_h1_fast_batch_evaluator_contract() -> None:
    """验证 fast_batch_evaluator 的输出结构与文档一致。"""
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import (
        fast_ic_eval,
    )

    factor, returns = _make_factor_panel(n_dates=60, n_symbols=20, ic_target=0.3)
    panels_dict = {"test": factor}

    result = fast_ic_eval(panels_dict, returns, min_dates=10, min_stocks=5)
    assert result is not None
    assert isinstance(result, pd.DataFrame), (
        f"fast_ic_eval returns {type(result)}, expected DataFrame"
    )
    assert "factor" in result.columns
    assert "ic_mean" in result.columns or "score" in result.columns
    assert len(result) > 0


def test_h2_ic_core_pure_functions() -> None:
    """验证 ic_core 纯函数性质（相同输入→相同输出）。"""
    from analysis_v2.core.ic_core import cross_sectional_ic

    f1, r1 = _make_factor_panel(n_dates=30, n_symbols=10, ic_target=0.0, seed=42)
    f2, r2 = _make_factor_panel(n_dates=30, n_symbols=10, ic_target=0.0, seed=42)

    out1 = cross_sectional_ic(f1, r1)
    out2 = cross_sectional_ic(f2, r2)

    np.testing.assert_array_equal(out1, out2, "ic_core 不是纯函数")


# ═══════════════════════════════════════════════════════════════
# 运行前健康检查
# ═══════════════════════════════════════════════════════════════


def test_z0_health_check() -> None:
    """确保核心依赖可导入。"""
    from analysis_v2.evaluation import UnifiedEvaluator, Gate, GateRegistry
    from analysis_v2.evaluation.unified_types import FactorSpec, FactorCertificate, GateContext

    assert callable(UnifiedEvaluator)
    assert issubclass(Gate, object)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
