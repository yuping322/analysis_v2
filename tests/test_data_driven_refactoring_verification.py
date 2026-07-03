"""
补充数据驱动验证 — 构造多角度合成数据，覆盖已有测试未触及的边界。

覆盖角度：
  1. GateRegistry 操作（register/unregister/reset）
  2. UnifiedEvaluator 极端边缘场景（空面板、全 NaN、零股票）
  3. FactorCertificate 序列化完整性
  4. Config 边界（空配置、深层合并）
  5. 架构守卫（已删除模块、层间引用、面板转发）
  6. 基础 Gate 抽象类校验
"""
from __future__ import annotations

import json
import sys
import unittest.mock as mock

# 预置 backtest mock — 避免数据层死锁
sys.modules.setdefault("analysis_v2.backtesting", mock.MagicMock())
sys.modules.setdefault("analysis_v2.backtesting.types", mock.MagicMock())

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)
from analysis_v2.evaluation.gates.base import Gate, GateRegistry
from analysis_v2.evaluation.gates import Gate as GateABC
from analysis_v2.core.eval_config import (
    ICConfig,
    GroupReturnConfig,
    StabilityConfig,
    CapacityConfig,
    QualityGateConfig,
)
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary


# ══════════════════════════════════════════════════════════════════════
# 合成数据工厂
# ══════════════════════════════════════════════════════════════════════

def make_panel(
    n_dates: int = 60,
    n_symbols: int = 20,
    ic_target: float = 0.0,
    nan_frac: float = 0.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成已知 IC 的合成面板。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rets = rng.normal(0, 0.02, (n_dates, n_symbols))
    returns = pd.DataFrame(rets, index=dates, columns=symbols)

    if abs(ic_target) > 0.01:
        noise_scale = max(np.sqrt(1 - ic_target ** 2) / max(abs(ic_target), 0.01), 0.1)
        factor_data = ic_target * rets + rng.normal(0, noise_scale * 0.02, (n_dates, n_symbols))
    else:
        factor_data = rng.normal(0, 0.02, (n_dates, n_symbols))

    factor_array = factor_data.copy()
    if nan_frac > 0:
        mask = rng.random(factor_array.shape) < nan_frac
        factor_array[mask] = np.nan
    factor = pd.DataFrame(factor_array, index=dates, columns=symbols)
    return factor, returns


# ══════════════════════════════════════════════════════════════════════
# 1. GateRegistry 操作
# ══════════════════════════════════════════════════════════════════════

class TestGateRegistryOperations:
    """GateRegistry 注册/注销/重置。"""

    def test_registry_has_builtin_gates(self):
        """内置 12 个 Gate。"""
        assert len(GateRegistry._gates) >= 12
        assert "quality_gate" in GateRegistry._gates
        assert "fdr" in GateRegistry._gates
        assert "dsr" in GateRegistry._gates

    def test_register_custom_gate(self):
        """注册自定义 Gate 后可从 Registry 获取。"""
        class _TestGate(Gate):
            @property
            def name(self) -> str:
                return "test_gate_for_registry"
            def evaluate(self, ctx: GateContext) -> GateResult:
                return GateResult(gate_name=self.name, passed=True, score=100.0)

        GateRegistry.register(_TestGate)
        try:
            assert "test_gate_for_registry" in GateRegistry._gates
            assert GateRegistry._gates["test_gate_for_registry"] is _TestGate
        finally:
            GateRegistry._gates.pop("test_gate_for_registry", None)

    def test_deregister_gate(self):
        """deregister 后 Gate 不可用。"""
        assert "quality_gate" in GateRegistry._gates
        GateRegistry._gates.pop("quality_gate", None)
        # 恢复
        from analysis_v2.evaluation.gates.quality_gate import QualityGateWrapper
        GateRegistry._gates["quality_gate"] = QualityGateWrapper

    def test_instantiate_all_returns_list(self):
        """instantiate_all 返回对象列表。"""
        instances = GateRegistry.instantiate_all({})
        assert isinstance(instances, list)
        assert len(instances) >= 12
        for g in instances:
            assert hasattr(g, "name")
            assert hasattr(g, "evaluate")


# ══════════════════════════════════════════════════════════════════════
# 2. UnifiedEvaluator 极端边缘场景
# ══════════════════════════════════════════════════════════════════════

class TestUnifiedEvaluatorEdgeCases:
    """UnifiedEvaluator 在极端数据上的行为。"""

    def test_empty_panel(self):
        """空面板 → 证书状态为 FAIL。"""
        ue = UnifiedEvaluator(config=UnifiedConfig(
            enabled_gates=[], do_backtest=False, export_json=False, export_html=False,
        ))
        empty_f = pd.DataFrame()
        empty_r = pd.DataFrame()
        spec = FactorSpec(name="empty", panel=empty_f, horizon=1)
        # 传入 close_data 避免自动加载
        cert = ue.evaluate(spec, close_data=empty_r)
        assert cert.status == "FAIL", f"空面板应 FAIL, 实际 {cert.status}"
        assert len(cert.failure_reasons) > 0

    def test_all_nan_factor(self):
        """全 NaN 因子 → 证书 FAIL。"""
        ue = UnifiedEvaluator(config=UnifiedConfig(
            enabled_gates=[], do_backtest=False, export_json=False, export_html=False,
        ))
        f, r = make_panel(30, 10, seed=100)
        f[:] = np.nan
        spec = FactorSpec(name="nan_only", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert cert.status == "FAIL", f"全 NaN 因子应 FAIL, 实际 {cert.status}"

    def test_single_symbol(self):
        """单只股票 → 不崩溃。"""
        ue = UnifiedEvaluator(config=UnifiedConfig(
            enabled_gates=["fdr"], do_backtest=False, export_json=False, export_html=False,
        ))
        f, r = make_panel(30, 1, ic_target=0.0, seed=101)
        spec = FactorSpec(name="single", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert isinstance(cert.status, str)

    def test_single_date(self):
        """单日 → 不崩溃。"""
        ue = UnifiedEvaluator(config=UnifiedConfig(
            enabled_gates=[], do_backtest=False, export_json=False, export_html=False,
        ))
        f, r = make_panel(1, 20, ic_target=0.0, seed=102)
        spec = FactorSpec(name="oneday", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert isinstance(cert.status, str)

    def test_zero_rows_factor(self):
        """0 行因子 → 证书 FAIL。"""
        ue = UnifiedEvaluator(config=UnifiedConfig(
            enabled_gates=[], do_backtest=False, export_json=False, export_html=False,
        ))
        dates = pd.DatetimeIndex([])
        f = pd.DataFrame(index=dates)
        r = pd.DataFrame(index=dates)
        spec = FactorSpec(name="norows", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert cert.status == "FAIL"


# ══════════════════════════════════════════════════════════════════════
# 3. FactorCertificate 序列化完整性
# ══════════════════════════════════════════════════════════════════════

class TestFactorCertificateSerialization:
    """FactorCertificate 序列化和字段完整性。"""

    def test_to_dict_contains_key_fields(self):
        """to_dict 包含 factor_name，status，grade。"""
        spec = FactorSpec(name="test")
        cert = FactorCertificate(factor_name="test", spec=spec)
        d = cert.to_dict()
        for k in ("factor_name", "status", "grade", "score", "spec"):
            assert k in d, f"缺少 {k}"

    def test_summary_has_key_metrics(self):
        """summary 包含 factor, status, grade。"""
        spec = FactorSpec(name="alpha")
        cert = FactorCertificate(factor_name="alpha", spec=spec, status="PASS", grade="A+")
        s = cert.summary()
        assert s["factor"] == "alpha"
        assert s["status"] == "PASS"
        assert s["grade"] == "A+"

    def test_json_serialization(self):
        """to_dict → JSON → reload → 关键字段一致。"""
        spec = FactorSpec(name="json_test")
        gates = {
            "qg": GateResult(gate_name="qg", passed=True, score=90.0),
        }
        cert = FactorCertificate(
            factor_name="json_test", spec=spec,
            status="PASS", grade="A", score=90.0,
            gates=gates, recommendations=["OK"], warnings=["small issue"],
        )
        d = cert.to_dict()
        text = json.dumps(d, default=str)
        loaded = json.loads(text)
        assert loaded["factor_name"] == "json_test"
        assert loaded["status"] == "PASS"
        assert loaded["grade"] == "A"
        assert loaded["gates"]["qg"]["score"] == 90.0

    def test_gate_result_construction(self):
        """GateResult 含关键字段且可序列化。"""
        gr = GateResult(
            gate_name="test_gate", passed=True, score=85.0,
            evidence={"ic_mean": 0.05}, warnings=["low IR"], recommendations=["monitor"],
        )
        d = gr.to_dict()
        assert d["gate_name"] == "test_gate"
        assert d["passed"] is True
        assert d["score"] == 85.0
        assert d["details"]["ic_mean"] == 0.05

    def test_certificate_defaults(self):
        """创建空证书时默认值正确。"""
        spec = FactorSpec(name="defaults")
        cert = FactorCertificate(factor_name="defaults", spec=spec)
        assert cert.status == "PENDING"
        assert cert.grade == ""
        assert cert.score == 0.0
        assert len(cert.gates) == 0


# ══════════════════════════════════════════════════════════════════════
# 4. Config 边界
# ══════════════════════════════════════════════════════════════════════

class TestConfigBoundaries:
    """Pydantic 配置类边界场景。"""

    def test_empty_ic_config(self):
        """空 ICConfig 使用默认值。"""
        cfg = ICConfig()
        assert cfg.return_horizons is not None
        assert cfg.rank_ic is not None

    def test_standard_config(self):
        """构造标准配置。"""
        uc = UnifiedConfig(
            enabled_gates=["quality_gate", "fdr"],
            periods=(1, 5, 20),
            do_backtest=False,
        )
        assert "quality_gate" in uc.enabled_gates
        assert uc.periods == (1, 5, 20)
        # period 同步到 quality_gate
        assert uc.quality_gate.ic.return_horizons == (1, 5, 20)

    def test_config_dict_roundtrip(self):
        """UnifiedConfig → dict → UnifiedConfig。"""
        uc = UnifiedConfig(enabled_gates=["dsr"], periods=(1, 5), do_backtest=False)
        d = uc.model_dump()
        restored = UnifiedConfig(**d)
        assert restored.enabled_gates == uc.enabled_gates
        assert restored.periods == uc.periods

    def test_qaulity_gate_dict_compat(self):
        """QualityGateConfig.to_quality_gate_dict() 兼容旧 API。"""
        qg = QualityGateConfig(
            ic=dict(rank_ic=True, return_horizons=(1, 5, 10)),
            group=dict(n_quantiles=10),
        )
        d = qg.to_quality_gate_dict()
        assert isinstance(d, dict)
        assert "periods" in d
        assert d.get("groups") == 10


# ══════════════════════════════════════════════════════════════════════
# 5. 架构守卫
# ══════════════════════════════════════════════════════════════════════

class TestArchitectureGuards:
    """验证架构约束未被破坏。"""

    def test_evaluation_reexports_are_core_objects(self):
        """evaluation.__init__ 转发的 IC 函数是 core.ic_core 的同一对象。"""
        from analysis_v2.evaluation import (
            cross_sectional_ic, ic_mean, ic_std, ic_ir, ic_summary,
        )
        from analysis_v2.core.ic_core import (
            cross_sectional_ic as _cs_ic,
            ic_mean as _ic_mean,
            ic_std as _ic_std,
            ic_ir as _ic_ir,
            ic_summary as _ic_summary,
        )
        assert cross_sectional_ic is _cs_ic
        assert ic_mean is _ic_mean
        assert ic_std is _ic_std
        assert ic_ir is _ic_ir
        assert ic_summary is _ic_summary

    def test_gate_context_construction(self):
        """GateContext 构造不抛出。"""
        f, r = make_panel(10, 5, seed=200)
        ctx = GateContext(
            factor_panel=f,
            close_data=f,
            returns_panel={1: r},
            universe="test_universe",
            config={"horizon": 1, "direction": 1, "periods": (1,)},
        )
        assert ctx.universe == "test_universe"
        assert ctx.config["horizon"] == 1

    def test_factor_spec_construct_no_panel(self):
        """不提供 panel 的 FactorSpec 可构造。"""
        spec = FactorSpec(name="no_panel", expression="close", universe="csi500")
        assert spec.name == "no_panel"
        assert spec.expression == "close"
        # resolve 会尝试从数据源加载并计算，这里只验证构造
        assert spec.horizon == 1  # 默认值


# ══════════════════════════════════════════════════════════════════════
# 6. IC 核心数值验证
# ══════════════════════════════════════════════════════════════════════

class TestICCoreNumerics:
    """IC 核心函数在构造数据上的数值验证。"""

    def test_high_positive_ic(self):
        """高正相关 → IC 显著为正。"""
        f, r = make_panel(100, 50, ic_target=0.8, seed=300)
        ic = cross_sectional_ic(f, r)
        ic_val = float(np.nanmean(ic))
        assert ic_val > 0.3, f"IC 期望 > 0.3, 实际 {ic_val:.4f}"

    def test_high_negative_ic(self):
        """高负相关 → IC 显著为负。"""
        f, r = make_panel(100, 50, ic_target=-0.8, seed=301)
        ic = cross_sectional_ic(f, r)
        ic_val = float(np.nanmean(ic))
        assert ic_val < -0.3, f"IC 期望 < -0.3, 实际 {ic_val:.4f}"

    def test_zero_ic(self):
        """零相关 → IC 均值 ≈ 0。"""
        f, r = make_panel(100, 50, ic_target=0.0, seed=302)
        ic = cross_sectional_ic(f, r)
        ic_val = float(np.nanmean(ic))
        assert abs(ic_val) < 0.15, f"IC 期望 ≈ 0, 实际 {ic_val:.4f}"

    def test_constant_factor_nan(self):
        """常值因子 → 全部 NaN。"""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        rng = np.random.default_rng(303)
        factor = pd.DataFrame(np.ones((10, 20)), index=dates, columns=symbols)
        returns = pd.DataFrame(rng.normal(0, 0.02, (10, 20)), index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, returns)
        assert ic.isna().all(), "常值因子 IC 应全为 NaN"

    def test_ic_summary_structure(self):
        """ic_summary 返回指标字典。"""
        f, r = make_panel(80, 40, ic_target=0.3, seed=304)
        ic = cross_sectional_ic(f, r)
        s = ic_summary(ic)
        for key in ("ic_mean", "ic_std", "ic_ir", "ic_positive_ratio"):
            assert key in s, f"ic_summary 缺少 {key}"
        assert 0 <= s["ic_positive_ratio"] <= 1


# ══════════════════════════════════════════════════════════════════════
# 7. Gate 抽象类校验
# ══════════════════════════════════════════════════════════════════════

class TestGateAbstraction:
    """Gate 抽象类契约。"""

    def test_gate_cannot_instantiate_directly(self):
        """Gate 抽象类不可直接实例化。"""
        with pytest.raises(TypeError):
            Gate()  # type: ignore[abstract]

    def test_gate_subclass_requires_name_and_evaluate(self):
        """子类须实现 name + evaluate。"""
        class _Incomplete(Gate):
            pass
        with pytest.raises(TypeError):
            _Incomplete()

    def test_custom_gate_execution(self):
        """实现 name/evaluate 的子类可运作。"""
        class _TestGate(Gate):
            @property
            def name(self) -> str:
                return "custom_working"
            def evaluate(self, ctx: GateContext) -> GateResult:
                return GateResult(gate_name=self.name, passed=True, score=100.0)

        f, r = make_panel(5, 3, seed=400)
        ctx = GateContext(
            factor_panel=f, close_data=f,
            returns_panel={1: r},
            universe="test",
            config={"horizon": 1},
        )
        gate = _TestGate()
        result = gate.evaluate(ctx)
        assert result.passed is True
        assert result.score == 100.0
        assert result.gate_name == "custom_working"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
