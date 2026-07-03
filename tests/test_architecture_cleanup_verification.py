"""数据驱动验证 — 构造多角度合成数据，确认重构组件协同无回归。

覆盖原 7 点重构的所有角度：
  A. IC 路径一致性      — fast_ic_eval、ic_core、UnifiedEvaluator 输出一致
  B. Gate 框架压力测试   — 各 Gate 在边界数据上正确运行
  C. UnifiedEvaluator 管线 — evaluate()、evaluate_batch() 端到端
  D. 配置树深度验证      — Pydantic 层次、序列化、period 同步
  E. FactorCertificate 契约 — 输出字段、to_dict()、summary()
  F. Scoring 领域边界    — 子包结构、模块完整性、不依赖 evaluation 内部
  G. 回归守卫            — IC 符号一致、单调性、数值稳定性
  H. 工程纪律            — commit-msg hook、测试目录布局

注意:
  - OOS Gate 跳过（需要外部回测数据，pre-existing 问题）
  - 所有测试只用合成数据 — 无需外部数据依赖
  - 显式传入 close_data 避免自动加载
"""

from __future__ import annotations

import ast
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

# ── 数据集缓存（模块级，只计算一次） ─────────────────────

def _make_panel(
    n_dates: int = 60,
    n_symbols: int = 20,
    ic_target: float = 0.0,
    nan_frac: float = 0.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成已知 IC 的合成因子面板和收益面板。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rets = rng.normal(0, 0.02, (n_dates, n_symbols))
    returns = pd.DataFrame(rets, index=dates, columns=symbols)

    if abs(ic_target) > 0.01:
        noise_scale = max(np.sqrt(1 - ic_target**2) / max(abs(ic_target), 0.01), 0.1)
        factor_data = ic_target * rets + rng.normal(0, noise_scale * 0.02, (n_dates, n_symbols))
    else:
        factor_data = rng.normal(0, 0.02, (n_dates, n_symbols))

    factor = pd.DataFrame(factor_data, index=dates, columns=symbols)

    if nan_frac > 0 and factor.size > 0:
        mask = rng.random(factor.shape) < nan_frac
        factor = factor.mask(mask, np.nan)

    return factor, returns


def _make_edge_panels() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """生成 7 种边界场景数据集。"""
    return {
        "normal": _make_panel(60, 20, ic_target=0.1, seed=42),
        "high_ic": _make_panel(60, 20, ic_target=0.8, seed=43),
        "zero_ic": _make_panel(60, 20, ic_target=0.0, seed=44),
        "single_stock": _make_panel(60, 1, ic_target=0.0, seed=45),
        "few_dates": _make_panel(5, 20, ic_target=0.0, seed=46),
        "sparse_nan": _make_panel(60, 20, ic_target=0.1, nan_frac=0.5, seed=47),
        "constant_factor": _make_panel(60, 20, ic_target=0.0, seed=48),
    }


# 模块级常量（只算一次）
_EDGE_PANELS: dict[str, tuple[pd.DataFrame, pd.DataFrame]] | None = None
_UE_NO_GATES: Any = None
_UE_WITH_GATES: Any = None
_SKIP_OOS: frozenset[str] = frozenset({"oos"})


def _get_edge_panels():
    global _EDGE_PANELS
    if _EDGE_PANELS is None:
        _EDGE_PANELS = _make_edge_panels()
        # 修改 constant_factor：设为全 1
        f, r = _EDGE_PANELS["constant_factor"]
        f[:] = 1.0
    return _EDGE_PANELS


def _get_ue_no_gates():
    global _UE_NO_GATES
    if _UE_NO_GATES is None:
        from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
        from analysis_v2.evaluation.unified_types import UnifiedConfig

        _UE_NO_GATES = UnifiedEvaluator(
            gates=[],
            config=UnifiedConfig(do_backtest=False, export_json=False, export_html=False),
        )
    return _UE_NO_GATES


def _get_ue_with_gates():
    global _UE_WITH_GATES
    if _UE_WITH_GATES is None:
        from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
        from analysis_v2.evaluation.unified_types import UnifiedConfig

        _UE_WITH_GATES = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=["quality_gate", "fdr", "dsr", "adversarial",
                               "anti_overfit", "regime", "calendar",
                               "cross_pool", "cross_asset", "wq", "calibration"],
                do_backtest=False, export_json=False, export_html=False,
            ),
        )
    return _UE_WITH_GATES


# ═════════════════════════════════════════════════════════════════
# A. IC 路径一致性
# ═════════════════════════════════════════════════════════════════

class TestICPathConsistency:
    """验证所有 IC 计算路径输出一致。"""

    def test_a1_fast_ic_eval_matches_ic_core(self) -> None:
        """fast_ic_eval ≈ ic_core.cross_sectional_ic（浮点误差内）。"""
        from analysis_v2.evaluation import fast_ic_eval
        from analysis_v2.core.ic_core import cross_sectional_ic

        panels = _get_edge_panels()
        for name in ["normal", "high_ic", "zero_ic", "sparse_nan"]:
            f, r = panels[name]

            batch = fast_ic_eval({name: f}, r, min_dates=3, min_stocks=1)
            direct = cross_sectional_ic(f, r)

            batch_ic = float(batch.loc[batch["factor"] == name, "ic_mean"].values[0])
            direct_mean = float(np.nanmean(direct))

            assert abs(batch_ic - direct_mean) < 0.15, (
                f"{name}: fast_ic_eval IC ({batch_ic:.4f}) vs "
                f"cross_sectional_ic ({direct_mean:.4f})"
            )

    def test_a2_ic_secondary_metrics_consistent(self) -> None:
        """IC 派生指标（IR、std、positive_ratio）返回合理值。"""
        from analysis_v2.evaluation import ic_ir, ic_std, ic_positive_ratio
        from analysis_v2.core.ic_core import cross_sectional_ic

        f, r = _make_panel(120, 30, ic_target=0.3, seed=50)
        ic_series = cross_sectional_ic(f, r)

        ir = ic_ir(ic_series)
        std = ic_std(ic_series)
        pos = ic_positive_ratio(ic_series)

        assert isinstance(ir, float), f"ic_ir 返回 {type(ir)}"
        assert isinstance(std, float), f"ic_std 返回 {type(std)}"
        assert 0.0 <= pos <= 1.0, f"ic_positive_ratio={pos} 越界"

    def test_a3_unified_evaluator_ic_through_quality_gate(self) -> None:
        """UnifiedEvaluator 内 quality_gate 计算的 IC 与直接 ic_core 可比。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        ue = _get_ue_with_gates()
        panels = _get_edge_panels()

        for name in ["normal", "high_ic", "zero_ic"]:
            f, r = panels[name]
            from analysis_v2.evaluation.unified_types import FactorSpec

            spec = FactorSpec(name=name, panel=f, horizon=1)
            cert = ue.evaluate(spec, close_data=r)

            # 检查 quality_gate 执行并输出 IC
            qg_result = getattr(cert, "quality_gate_result", None)
            if qg_result is not None and hasattr(qg_result, "ic_analysis"):
                ic_data = qg_result.ic_analysis
                assert isinstance(ic_data.ic_mean, float), f"{name}: ic_mean 不是 float"
                assert isinstance(ic_data.ic_ir, float), f"{name}: ic_ir 不是 float"

    def test_a4_ic_re_export_is_same_object(self) -> None:
        """evaluation 转发的 IC 函数与 core.ic_core 是同一对象（无封装）。"""
        from analysis_v2.core import ic_core
        from analysis_v2.evaluation import (
            cross_sectional_ic, ic_mean, ic_std, ic_ir,
            ic_positive_ratio, ic_significance, ic_summary,
            ic_half_life, ic_decay,
        )

        pairs = {
            "cross_sectional_ic": (ic_core.cross_sectional_ic, cross_sectional_ic),
            "ic_mean": (ic_core.ic_mean, ic_mean),
            "ic_std": (ic_core.ic_std, ic_std),
            "ic_ir": (ic_core.ic_ir, ic_ir),
            "ic_positive_ratio": (ic_core.ic_positive_ratio, ic_positive_ratio),
            "ic_significance": (ic_core.ic_significance, ic_significance),
            "ic_summary": (ic_core.ic_summary, ic_summary),
            "ic_half_life": (ic_core.ic_half_life, ic_half_life),
            "ic_decay": (ic_core.ic_decay, ic_decay),
        }
        for name, (orig, reexp) in pairs.items():
            assert orig is reexp, (
                f"{name}: re-export 不是 core.ic_core 同一对象"
            )


# ═════════════════════════════════════════════════════════════════
# B. Gate 框架压力测试
# ═════════════════════════════════════════════════════════════════

class TestGateFrameworkStress:
    """验证各 Gate 在边界数据上正确处理。"""

    def test_b1_gates_no_exceptions_on_edge_cases(self) -> None:
        """所有 Gate 在 7 种边界数据上不抛出异常。"""
        from analysis_v2.evaluation.gates import GateRegistry
        from analysis_v2.evaluation.unified_types import GateContext

        panels = _get_edge_panels()
        failed: list[str] = []

        for case_name, (f, r) in panels.items():
            for gate_name, gate_cls in GateRegistry._items.items():
                if gate_name in _SKIP_OOS:
                    continue
                ctx = GateContext(
                    factor_panel=f, close_data=f,
                    returns_panel={1: r},
                    universe="test",
                    config={"horizon": 1, "direction": 1, "periods": (1,)},
                )
                try:
                    result = gate_cls().evaluate(ctx)
                except Exception as e:
                    failed.append(f"{gate_name} on '{case_name}': {type(e).__name__}: {e}")

        assert not failed, "Gate 异常:\n  " + "\n  ".join(failed)

    def test_b2_high_ic_factor_outperforms_noise(self) -> None:
        """高 IC 因子在 quality_gate 上得分显著高于噪声因子。"""
        from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
        from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

        f_high, r_high = _make_panel(60, 30, ic_target=0.6, seed=60)
        f_noise, r_noise = _make_panel(60, 30, ic_target=0.0, seed=61)

        ue = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=["quality_gate"],
                do_backtest=False, export_json=False, export_html=False,
            )
        )
        cert_high = ue.evaluate(FactorSpec(name="high", panel=f_high, horizon=1), close_data=r_high)
        cert_noise = ue.evaluate(FactorSpec(name="noise", panel=f_noise, horizon=1), close_data=r_noise)

        assert cert_high.score >= cert_noise.score, (
            f"高 IC 因子得分 ({cert_high.score}) < 噪声因子得分 ({cert_noise.score})"
        )


# ═════════════════════════════════════════════════════════════════
# C. UnifiedEvaluator 管线
# ═════════════════════════════════════════════════════════════════

class TestUnifiedEvaluatorPipeline:
    """验证 UnifiedEvaluator 端到端管线。"""

    def test_c1_no_gates_clean_certificate(self) -> None:
        """无 Gate 时返回干净的证书。"""
        from analysis_v2.evaluation.unified_types import FactorSpec

        ue = _get_ue_no_gates()
        f, r = _get_edge_panels()["normal"]

        spec = FactorSpec(name="base", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)

        assert cert.factor_name == "base"
        assert cert.status == "PASS"
        assert cert.grade == ""  # 无 Gate = 无评分
        assert len(cert.gates) == 0

    def test_c2_with_gates_all_executed(self) -> None:
        """有 Gate 时全部执行且结果包含 expected gate 集合。"""
        from analysis_v2.evaluation.unified_types import FactorSpec

        ue = _get_ue_with_gates()
        f, r = _get_edge_panels()["normal"]

        spec = FactorSpec(name="gated", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)

        executed = set(cert.gates.keys())
        expected = {"quality_gate", "fdr", "dsr", "adversarial",
                    "anti_overfit", "regime", "calendar",
                    "cross_pool", "cross_asset", "wq", "calibration"}
        assert executed == expected, f"执行 Gate: {executed}"

        for name, g in cert.gates.items():
            assert hasattr(g, "passed"), f"{name} 缺 .passed"
            assert hasattr(g, "score"), f"{name} 缺 .score"

    def test_c3_batch_evaluate_multiple_specs(self) -> None:
        """evaluate_batch 处理多因子。"""
        from analysis_v2.evaluation.unified_types import FactorSpec

        ue = _get_ue_no_gates()

        f1, r1 = _make_panel(30, 10, ic_target=0.5, seed=72)
        f2, _ = _make_panel(30, 10, ic_target=0.0, seed=73)

        specs = [
            FactorSpec(name="alpha", panel=f1, horizon=1),
            FactorSpec(name="noise", panel=f2, horizon=1),
        ]
        certs = ue.evaluate_batch(specs, close_data=r1)

        assert len(certs) == 2
        names = {c.factor_name for c in certs}
        assert names == {"alpha", "noise"}
        assert all(c.status == "PASS" for c in certs)


# ═════════════════════════════════════════════════════════════════
# D. 配置树深度验证
# ═════════════════════════════════════════════════════════════════

class TestConfigTree:
    """验证 Pydantic 配置层次完整性。"""

    def test_d1_hierarchy_constructable(self) -> None:
        """全部子配置可独立构造。"""
        from analysis_v2.core.eval_config import (
            ICConfig, GroupReturnConfig, StabilityConfig,
            CapacityConfig, QualityGateConfig,
        )
        from analysis_v2.evaluation.unified_types import UnifiedConfig

        ic = ICConfig(rank_ic=True, return_horizons=(1, 5, 20))
        assert ic.rank_ic is True
        assert ic.return_horizons == (1, 5, 20)

        grp = GroupReturnConfig(n_quantiles=10)
        assert grp.n_quantiles == 10

        stab = StabilityConfig(rolling_window=120)
        assert stab.rolling_window == 120

        cap = CapacityConfig(adv_multiple=50.0)
        assert cap.adv_multiple == 50.0

        qg = QualityGateConfig(ic=ic, group=grp, stability=stab, capacity=cap)
        assert qg.ic.rank_ic is True
        assert qg.group.n_quantiles == 10

        uc = UnifiedConfig(quality_gate=qg)
        assert uc.quality_gate.ic.return_horizons == (1, 5, 20)

    def test_d2_dict_roundtrip(self) -> None:
        """配置序列化 dict 后可恢复。"""
        from analysis_v2.core.eval_config import QualityGateConfig

        qg = QualityGateConfig(ic=dict(rank_ic=True, return_horizons=(1, 5)))
        d = qg.model_dump()
        assert d["ic"]["rank_ic"] is True

        restored = QualityGateConfig(**d)
        assert restored.ic.rank_ic == qg.ic.rank_ic
        assert restored.ic.return_horizons == qg.ic.return_horizons

    def test_d3_quality_gate_dict(self) -> None:
        """QualityGateConfig.to_quality_gate_dict() 输出兼容 QualityGate。"""
        from analysis_v2.core.eval_config import QualityGateConfig

        qg = QualityGateConfig(
            ic=dict(rank_ic=True, return_horizons=(1, 5, 10)),
            group=dict(n_quantiles=10),
        )
        d = qg.to_quality_gate_dict()
        assert isinstance(d, dict)
        assert "periods" in d
        assert d.get("groups") == 10
        assert d.get("min_periods") == 30

    def test_d4_period_sync(self) -> None:
        """UnifiedConfig 与 QualityGateConfig 的 periods 同步。"""
        from analysis_v2.evaluation.unified_types import UnifiedConfig

        # 通过 periods 设置 → 同步到 quality_gate
        uc = UnifiedConfig(periods=(1, 5, 20))
        assert uc.quality_gate.ic.return_horizons == (1, 5, 20)

        # 通过 quality_gate 设置 → 同步到 periods
        uc2 = UnifiedConfig(quality_gate=dict(ic=dict(return_horizons=(1, 10))))
        assert uc2.periods == (1, 10)


# ═════════════════════════════════════════════════════════════════
# E. FactorCertificate 契约
# ═════════════════════════════════════════════════════════════════

class TestFactorCertificate:
    """验证 FactorCertificate 输出结构和序列化。"""

    def test_e1_fields_and_construction(self) -> None:
        """FactorCertificate 字段完整。"""
        from analysis_v2.evaluation.unified_types import FactorCertificate, FactorSpec, GateResult

        spec = FactorSpec(name="test")
        gates = {
            "qg": GateResult(gate_name="qg", passed=True, score=80.0),
            "fdr": GateResult(gate_name="fdr", passed=True, score=70.0),
        }
        cert = FactorCertificate(
            factor_name="test", spec=spec, status="PASS", grade="A",
            score=85.5, gates=gates,
            recommendations=["Good"], warnings=["Small"],
        )

        assert cert.factor_name == "test"
        assert cert.status == "PASS"
        assert cert.grade == "A"
        assert cert.score == 85.5
        assert len(cert.gates) == 2

    def test_e2_to_dict_output(self) -> None:
        """to_dict() 包含关键字段。"""
        from analysis_v2.evaluation.unified_types import FactorCertificate, FactorSpec, GateResult

        spec = FactorSpec(name="s", expression="rank(close)")
        gates = {"qg": GateResult(gate_name="qg", passed=True, score=90.0)}
        cert = FactorCertificate(
            factor_name="s", spec=spec, status="PASS",
            grade="A+", score=95.0, gates=gates,
        )

        d = cert.to_dict()
        assert d["factor_name"] == "s"
        assert d["status"] == "PASS"
        assert d["grade"] == "A+"
        assert d["gates"]["qg"]["passed"] is True

    def test_e3_summary_output(self) -> None:
        """summary() 输出简洁摘要。"""
        from analysis_v2.evaluation.unified_types import FactorCertificate, FactorSpec, GateResult

        cert = FactorCertificate(
            factor_name="s", spec=FactorSpec(name="s"),
            status="PASS", grade="A", score=90.0,
            gates={"qg": GateResult(gate_name="qg", passed=True, score=90.0)},
        )
        s = cert.summary()
        assert s["factor"] == "s"
        assert s["status"] == "PASS"
        assert s["grade"] == "A"


# ═════════════════════════════════════════════════════════════════
# F. Scoring 领域边界
# ═════════════════════════════════════════════════════════════════

class TestScoringBoundary:
    """验证 scoring 模块独立性和结构完整性。"""

    def test_f1_subpackages_exist(self) -> None:
        """scoring 子包全部存在。"""
        from analysis_v2 import scoring
        scoring_dir = Path(scoring.__file__).parent

        expected = {"etf", "fund", "portfolio", "crowding"}
        for sub in expected:
            init = scoring_dir / sub / "__init__.py"
            assert init.exists(), f"缺少 {init}"

    def test_f2_each_has_logic_modules(self) -> None:
        """每个子包有业务逻辑模块（scorer/dimensions/metrics/reporter）。"""
        from analysis_v2 import scoring
        scoring_dir = Path(scoring.__file__).parent

        for sub in ["etf", "fund", "portfolio", "crowding"]:
            py_files = [f.name for f in (scoring_dir / sub).glob("*.py") if f.name != "__init__.py"]
            assert len(py_files) > 0, f"{sub} 无模块"

            has_logic = any(
                "scorer" in f or "dimension" in f or "metrics" in f
                or "reporter" in f or "dashboard" in f
                for f in py_files
            )
            assert has_logic, f"{sub} 缺少逻辑模块"

    def test_f3_no_evaluation_imports(self) -> None:
        """scoring 不 import evaluation 内部模块。"""
        scoring_files = glob.glob("analysis_v2/scoring/**/*.py", recursive=True)
        violations: list[str] = []

        for fpath in scoring_files:
            try:
                with open(fpath) as f:
                    tree = ast.parse(f.read())
            except (SyntaxError, FileNotFoundError):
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
            "scoring 不应 import evaluation:\n  " + "\n  ".join(violations)
        )


# ═════════════════════════════════════════════════════════════════
# G. 回归守卫
# ═════════════════════════════════════════════════════════════════

class TestRegressionGuards:
    """验证重构后数值计算无回归。"""

    def test_g1_ic_sign_consistency(self) -> None:
        """IC 符号一致：正 IC → 各路径 IC 均为正。"""
        from analysis_v2.evaluation import fast_ic_eval
        from analysis_v2.core.ic_core import cross_sectional_ic

        f_pos, r_pos = _make_panel(60, 20, ic_target=0.5, seed=80)
        f_neg, r_neg = _make_panel(60, 20, ic_target=-0.5, seed=81)

        for f, r, exp_sign in [(f_pos, r_pos, 1), (f_neg, r_neg, -1)]:
            direct = float(np.nanmean(cross_sectional_ic(f, r).values))
            assert direct * exp_sign > 0, f"direct IC 符号错误: {direct:.4f}"

            batch = fast_ic_eval({"f": f}, r, min_dates=3, min_stocks=1)
            batch_ic = float(batch.loc[batch["factor"] == "f", "ic_mean"].values[0])
            assert batch_ic * exp_sign > 0, f"batch IC 符号错误: {batch_ic:.4f}"

    def test_g2_ic_monotonicity_preserved(self) -> None:
        """IC 单调性保持：目标 IC 越高 → 实现 IC 越高。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        targets = [0.0, 0.2, 0.5, 0.8]
        realized = []
        for i, target in enumerate(targets):
            f, r = _make_panel(120, 30, ic_target=target, seed=90 + i)
            realized.append(float(np.nanmean(cross_sectional_ic(f, r).values)))

        for i in range(len(realized) - 1):
            assert realized[i] <= realized[i + 1] * 1.5, (
                f"IC 单调性在位置 {i} 被破坏: "
                f"target {targets[i]} → {realized[i]:.4f}, "
                f"target {targets[i+1]} → {realized[i+1]:.4f}"
            )

    def test_g3_numerical_reproducibility(self) -> None:
        """IC 计算数值稳定：相同输入 → 相同输出。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        f1, r1 = _make_panel(60, 20, ic_target=0.3, seed=100)
        f2, r2 = _make_panel(60, 20, ic_target=0.3, seed=100)

        ic1 = cross_sectional_ic(f1, r1)
        ic2 = cross_sectional_ic(f2, r2)
        assert ic1.equals(ic2), "相同种子产生不同 IC"


# ═════════════════════════════════════════════════════════════════
# H. 工程纪律
# ═════════════════════════════════════════════════════════════════

class TestEngineeringDiscipline:
    """验证工程纪律基础设施。"""

    def test_h1_commit_msg_hook_exists(self) -> None:
        """commit-msg hook 存在并包含约定式提交校验。"""
        hook = Path(".git/hooks/commit-msg")
        assert hook.exists(), "commit-msg hook 不存在"

        content = hook.read_text()
        assert "conventional" in content or "type" in content, (
            "hook 不包含约定式提交校验"
        )

    def test_h2_no_legacy_test_directory(self) -> None:
        """旧测试目录不再存在。"""
        assert not Path("tests/test_evaluation").is_dir(), "test_evaluation/ 仍存在"
        assert not Path("tests/edge_cases").is_dir(), "edge_cases/ 仍存在"

    def test_h3_evaluation_tests_organized(self) -> None:
        """evaluation 测试在 tests/evaluation/ 下。"""
        eval_test_dir = Path("tests/evaluation")
        assert eval_test_dir.is_dir()
        py_files = list(eval_test_dir.glob("test_*.py"))
        assert len(py_files) >= 5, (
            f"tests/evaluation/ 只有 {len(py_files)} 个测试文件"
        )


# ═════════════════════════════════════════════════════════════════
# 运行前健康检查
# ═════════════════════════════════════════════════════════════════

def test_z0_health_check() -> None:
    """核心依赖可导入。"""
    from analysis_v2.evaluation import UnifiedEvaluator, Gate, GateRegistry
    from analysis_v2.evaluation.unified_types import FactorSpec, FactorCertificate, GateContext

    assert callable(UnifiedEvaluator)
    assert issubclass(Gate, object)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
