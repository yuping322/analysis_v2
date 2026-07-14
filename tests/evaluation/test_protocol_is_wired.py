"""架构不变式 #1 — 阈值只有一个来源: protocol/v1.yaml。

区别于 tests/test_protocol_freeze.py（锁 yaml 里的数值不被改动）：
本文件锁的是"yaml 的值真的被用来构造运行时对象"——协议冻结但零消费的
配置，冻结了也没有意义（这正是升级前的实际状态，见
docs/design/eval-pipeline-coherence-design.md A1/A2）。

改协议 v1.yaml 里被本文件覆盖到的字段 = 这里的测试值同时也要改，
这本身就是"接线"仍然成立的证据；如果只改了别处的默认值而没同步协议，
这里会挂。
"""

from __future__ import annotations

import pytest

from analysis_v2.evaluation.protocol import load_protocol
from analysis_v2.evaluation.unified_types import UnifiedConfig

# 注意：不要在这里 `from analysis_v2.backtesting.walk_forward import ...`。
# 好几个测试文件（test_factor_report.py 等）用
# sys.modules.setdefault("analysis_v2.backtesting", MagicMock()) 隔离重依赖，
# 这个 mock 在整个 pytest 会话里持续存在——按文件名排序，那些文件会先于本
# 文件被收集，等本文件加载时 analysis_v2.backtesting 早就被替换成 MagicMock
# 了，这里再 import 只会让"收集期"直接报错（比运行期报错更坏，会中断整个
# 会话）。真正的防御在 tests/evaluation/conftest.py（该目录下最先加载）。


@pytest.fixture(scope="module")
def protocol():
    return load_protocol()


class TestUnifiedConfigFromProtocol:
    def test_oos_walk_forward_days_match_protocol_months(self, protocol):
        cfg = UnifiedConfig.from_protocol()
        wf = protocol["window"]["walk_forward"]
        oos_cfg = cfg.gate_configs["oos"]
        assert oos_cfg["train_days"] == wf["train_months"] * 21
        assert oos_cfg["test_days"] == wf["test_months"] * 21
        assert oos_cfg["embargo_days"] == wf["embargo_months"] * 21

    def test_dsr_threshold_matches_protocol(self, protocol):
        cfg = UnifiedConfig.from_protocol()
        assert cfg.gate_configs["dsr"]["threshold"] == pytest.approx(
            protocol["statistical_tests"]["overfitting"]["dsr_threshold"]
        )

    def test_fdr_alpha_matches_protocol(self, protocol):
        cfg = UnifiedConfig.from_protocol()
        assert cfg.gate_configs["fdr"]["alpha"] == pytest.approx(
            protocol["statistical_tests"]["fdr"]["max_q"]
        )
        assert cfg.gate_configs["fdr"]["correction_method"] == "benjamini_yekutieli"

    def test_neutralized_ic_matches_protocol(self, protocol):
        cfg = UnifiedConfig.from_protocol()
        nic = cfg.gate_configs["neutralized_ic"]
        st = protocol["statistical_tests"]["neutralized_ic"]
        assert nic["min_ic"] == pytest.approx(st["min_ic"])
        assert nic["factors"] == st["factors"]

    def test_cost_matches_protocol(self, protocol):
        cfg = UnifiedConfig.from_protocol()
        assert cfg.gate_configs["cost"]["commission"] == pytest.approx(
            protocol["cost"]["commission"]
        )
        assert cfg.gate_configs["cost"]["stamp_tax"] == pytest.approx(
            protocol["cost"]["stamp_tax"]
        )


class TestGateDefaultsMatchProtocol:
    """各 Gate 模块级默认值本身也从协议派生（不是手写字面量），
    保证零参数直接构造 Gate（脚本/测试里常见）也和协议一致。
    """

    def test_dsr_gate_module_default(self, protocol):
        from analysis_v2.evaluation.gates.dsr_gate import DSR_THRESHOLD

        assert DSR_THRESHOLD == pytest.approx(
            protocol["statistical_tests"]["overfitting"]["dsr_threshold"]
        )


class TestUnifiedEvaluatorDefaultConstruction:
    """UnifiedEvaluator() 默认构造（config=None）必须真正走协议路径，
    而不是某个和协议无关的硬编码 UnifiedConfig()。
    """

    def test_default_construction_uses_protocol(self):
        from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator

        evaluator = UnifiedEvaluator()
        assert evaluator.config.protocol_version == "v1"
        assert evaluator.config.gate_configs.get("dsr", {}).get("threshold") is not None

    def test_oos_gate_receives_protocol_days(self, protocol):
        from analysis_v2.evaluation.gates.oos_gate import OOSGateWrapper

        wf = protocol["window"]["walk_forward"]
        gate = OOSGateWrapper(
            train_days=wf["train_months"] * 21,
            test_days=wf["test_months"] * 21,
            embargo_days=wf["embargo_months"] * 21,
        )
        built = gate._build_walk_forward_config(horizon=1)
        assert built.n_train == wf["train_months"] * 21
        assert built.n_test == wf["test_months"] * 21
        assert built.embargo == wf["embargo_months"] * 21
