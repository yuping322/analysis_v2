"""WeightComposeSpec.parse — string-form parsing tests (M0-c2 §spec 一并落地)."""

from __future__ import annotations

import pytest

from analysis_v2.strategies.config import (
    VALID_WEIGHT_COMPOSE_OPS,
    StrategyMeta,
    WeightComposeSpec,
)


class TestParse:
    def test_empty_string_defaults_to_equal(self) -> None:
        assert WeightComposeSpec.parse("") == WeightComposeSpec(op="equal")

    def test_none_defaults_to_equal(self) -> None:
        assert WeightComposeSpec.parse(None) == WeightComposeSpec(op="equal")

    @pytest.mark.parametrize(
        "name",
        [
            "equal",
            "ic_weighted",
            "ir_weighted",
            "rolling_ic",
            "risk_parity",
            "inverse_vol",
        ],
    )
    def test_known_ops_without_params(self, name: str) -> None:
        spec = WeightComposeSpec.parse(name)
        assert spec.op == name
        assert spec.window == 60
        assert spec.min_periods == 20
        assert spec.clip_ic == 0.05

    def test_rolling_ic_with_d_suffix(self) -> None:
        spec = WeightComposeSpec.parse("rolling_ic:60d")
        assert spec.op == "rolling_ic"
        assert spec.window == 60

    def test_rolling_ic_with_D_suffix(self) -> None:
        spec = WeightComposeSpec.parse("rolling_ic:60D")
        assert spec.op == "rolling_ic"
        assert spec.window == 60

    def test_rolling_ic_without_suffix(self) -> None:
        spec = WeightComposeSpec.parse("rolling_ic:120")
        assert spec.op == "rolling_ic"
        assert spec.window == 120

    def test_unknown_op_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown weight_compose op"):
            WeightComposeSpec.parse("nonsense")

    def test_unknown_op_with_colon_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown weight_compose op"):
            WeightComposeSpec.parse("nonsense:60d")

    def test_invalid_param_raises(self) -> None:
        with pytest.raises(ValueError, match="无法解析 weight_compose"):
            WeightComposeSpec.parse("rolling_ic:notanumber")


class TestValidOps:
    def test_valid_ops_match_parser_known_set(self) -> None:
        # Parser-accepted names must align with VALID_WEIGHT_COMPOSE_OPS
        for op in VALID_WEIGHT_COMPOSE_OPS:
            spec = WeightComposeSpec.parse(op)
            assert spec.op == op


class TestIntegrationWithStrategyMeta:
    def test_default_meta_has_equal_compose(self) -> None:
        meta = StrategyMeta(name="t")
        assert meta.weight_compose.op == "equal"

    def test_explicit_string_form_via_parse_only(self) -> None:
        spec = WeightComposeSpec.parse("rolling_ic:60d")
        meta = StrategyMeta(name="t", weight_compose=spec)
        assert meta.weight_compose.op == "rolling_ic"
        assert meta.weight_compose.window == 60

    def test_invalid_standardize_raises(self) -> None:
        with pytest.raises(ValueError, match="standardize must be"):
            StrategyMeta(name="t", standardize="bogus")

    def test_invalid_cross_section_weighting_raises(self) -> None:
        with pytest.raises(ValueError, match="cross_section_weighting must be"):
            StrategyMeta(name="t", cross_section_weighting="bogus")

    def test_top_k_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="top_k"):
            StrategyMeta(name="t", top_k=0)
        with pytest.raises(ValueError, match="top_k"):
            StrategyMeta(name="t", top_k=2000)

    def test_rebalance_days_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="rebalance_days"):
            StrategyMeta(name="t", rebalance_days=0)
        with pytest.raises(ValueError, match="rebalance_days"):
            StrategyMeta(name="t", rebalance_days=300)

    def test_min_factors_required_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="min_factors_required"):
            StrategyMeta(name="t", min_factors_required=0)

    def test_both_directional_and_weights_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot both be non-empty"):
            StrategyMeta(
                name="t",
                weights={"a": 1.0},
                directional_weights={"b": 1.0},
            )

    def test_factors_needed_default_uses_directional(self) -> None:
        meta = StrategyMeta(name="t", directional_weights={"x": 1.0, "y": -1.0})
        assert meta.factors_needed == ["x", "y"]

    def test_factors_needed_default_falls_back_to_weights(self) -> None:
        meta = StrategyMeta(name="t", weights={"a": 1.0})
        assert meta.factors_needed == ["a"]
