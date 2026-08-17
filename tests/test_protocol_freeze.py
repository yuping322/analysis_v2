"""EvalProtocol v1.0 冻结测试 — 改参数 = 挂。

协议文件: analysis_v2/evaluation/protocol/v1.yaml
锁定规则：
  - 所有数值由单元测试锁定
  - 改参数 = 改测试 = 强制 bump 协议版本号并留痕
"""

from __future__ import annotations

from pathlib import Path

import yaml
import pytest

PROTOCOL_PATH = (
    Path(__file__).resolve().parent.parent
    / "analysis_v2"
    / "evaluation"
    / "protocol"
    / "v1.yaml"
)


@pytest.fixture(scope="module")
def protocol() -> dict:
    with open(PROTOCOL_PATH) as f:
        return yaml.safe_load(f)


class TestProtocolPool:
    def test_pool_name(self, protocol: dict):
        assert protocol["pool"]["name"] == "ZZ800"
        assert protocol["pool"]["pit_history"] is True

    def test_pool_sources(self, protocol: dict):
        assert protocol["pool"]["source"] == "index_components"

    def test_pool_filters(self, protocol: dict):
        flt = protocol["pool"]["filters"]
        assert flt["min_trading_days"] == 120
        assert flt["exclude_st"] is True
        assert flt["exclude_suspension"] is True
        assert flt["exclude_limit"] is True


class TestProtocolWindow:
    def test_total_start(self, protocol: dict):
        assert protocol["window"]["total_start"] == "2015-01-01"

    def test_validation_method(self, protocol: dict):
        assert protocol["window"]["validation"] == "walk_forward"

    def test_walk_forward_params(self, protocol: dict):
        wf = protocol["window"]["walk_forward"]
        assert wf["train_months"] >= 36
        assert wf["test_months"] == 6
        assert wf["step_months"] == 6
        assert wf["embargo_months"] == 1

    def test_segment_report(self, protocol: dict):
        assert protocol["window"]["segment_report"] is True
        assert protocol["window"]["single_year_alpha_threshold"] <= 0.5


class TestProtocolCost:
    def test_commission_stamp(self, protocol: dict):
        cost = protocol["cost"]
        assert cost["commission"] == 0.00025
        assert cost["stamp_tax"] == 0.0005

    def test_slippage_tiers(self, protocol: dict):
        tiers = protocol["cost"]["slippage_tiers"]
        assert len(tiers) == 3
        assert tiers[0]["rate"] == 0.0010
        assert tiers[1]["rate"] == 0.0020
        assert tiers[2]["rate"] == 0.0035


class TestProtocolBenchmark:
    def test_benchmark_index(self, protocol: dict):
        assert protocol["benchmark"]["index"] == "H00906"

    def test_excess_return(self, protocol: dict):
        assert "post_fee" in protocol["benchmark"]["excess_return"]

    def test_prohibitions(self, protocol: dict):
        assert "equal_weight_component" in protocol["benchmark"]["prohibitions"]
        assert "custom_benchmark" in protocol["benchmark"]["prohibitions"]


class TestProtocolStats:
    def test_rank_ic(self, protocol: dict):
        ic = protocol["statistical_tests"]["rank_ic"]
        assert ic["method"] == "spearman"
        assert ic["min_abs_t"] >= 3.0

    def test_neutralized_ic(self, protocol: dict):
        nic = protocol["statistical_tests"]["neutralized_ic"]
        assert "log_market_cap" in nic["factors"]
        assert "sw_industry_l1" in nic["factors"]
        assert nic["min_ic"] > 0.0

    def test_fdr(self, protocol: dict):
        fdr = protocol["statistical_tests"]["fdr"]
        assert fdr["method"] == "BHY"
        assert fdr["max_q"] <= 0.05

    def test_overfitting(self, protocol: dict):
        of = protocol["statistical_tests"]["overfitting"]
        assert of["dsr_threshold"] >= 0.0
        assert of["dsr_n_source"] == "ledger"

    def test_long_only(self, protocol: dict):
        assert protocol["statistical_tests"]["long_only"] is True


class TestProtocolCertificate:
    def test_certificate_levels(self, protocol: dict):
        levels = protocol["certificate"]["levels"]
        assert "PASS" in levels
        assert "WEAK" in levels
        assert "FAIL" in levels

    def test_show_baseline(self, protocol: dict):
        assert protocol["certificate"]["show_baseline"] is True
