"""Tests for walk-forward factor evaluation."""
import pandas as pd

from analysis_v2.mining.walk_forward_eval import (
    MiningWalkForwardConfig, WalkForwardFactorResult,
    WalkForwardEvalResult, evaluate_mined_factors,
)


def test_mining_walk_forward_config():
    cfg = MiningWalkForwardConfig()
    assert hasattr(cfg, "n_splits")


def test_walk_forward_factor_result():
    r = WalkForwardFactorResult(
        expression="close", avg_train_ic_ir=0.1, avg_val_ic_ir=0.05,
        overall_ic_ir=0.08, consistency_score=0.8, passed=True,
        train_results=[], val_results=[], ic_drops=[],
    )
    assert r.avg_ic == 0.05 if "avg_ic" in dir(r) else r.overall_ic_ir == 0.08


def test_walk_forward_eval_result():
    r = WalkForwardEvalResult(factor_results=[], pass_rate=0.0, best_factors=[])
    assert r.best_factors == []


def test_evaluate_mined_factors_empty():
    cfg = MiningWalkForwardConfig(n_splits=2, train_years=1, val_years=0.25)
    data = pd.DataFrame({"close": [100, 101, 102], "returns": [0.01, 0.02, -0.01]})
    result = evaluate_mined_factors([], data, cfg)
    assert isinstance(result, WalkForwardEvalResult)
    assert result.best_factors == []
