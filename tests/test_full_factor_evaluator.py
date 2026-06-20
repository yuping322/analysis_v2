from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.backtesting.factor_strategy import FactorStrategyConfig, run_factor_strategy_backtest
from analysis_v2.evaluation.candidate import FactorCandidate
from analysis_v2.evaluation.full_evaluator import FullEvaluationConfig, FullFactorEvaluator


def _sample_panels(n_days: int = 420, n_names: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    cols = [f"s{i:03d}" for i in range(n_names)]
    signal = pd.DataFrame(rng.normal(size=(n_days, n_names)), index=idx, columns=cols)
    next_ret = signal.rank(axis=1, pct=True).sub(0.5).mul(0.004) + pd.DataFrame(
        rng.normal(scale=0.01, size=(n_days, n_names)), index=idx, columns=cols
    )
    close = 100 * (1 + next_ret.shift(1).fillna(0)).cumprod()
    return signal, close


def test_factor_strategy_backtest_smoke() -> None:
    factor, close = _sample_panels()
    result = run_factor_strategy_backtest(
        close,
        factor,
        config=FactorStrategyConfig(top_k=10, rebalance="weekly", min_names=10),
    )
    assert result.result.equity_curve
    assert "avg_turnover" in result.diagnostics


def test_full_factor_evaluator_returns_certificate() -> None:
    factor, close = _sample_panels()
    evaluator = FullFactorEvaluator(
        FullEvaluationConfig(
            periods=(1, 5),
            top_k=10,
            min_coverage=0.1,
            min_oos_windows=1,
            min_oos_sharpe=-10.0,
            max_decay=1.0,
            min_direction_consistency=0.0,
        )
    )
    cert = evaluator.evaluate_candidate(
        FactorCandidate(factor_id="f1", name="sample", horizon=1),
        {"sample": factor},
        close,
    )
    assert cert.factor_id == "f1"
    assert cert.status in {"pass", "watch", "fail"}
    assert "ic_mean" in cert.ic or cert.failure_reasons
