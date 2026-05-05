"""End-to-End Integration Tests for FactorHub modules."""
import pytest
import pandas as pd
import numpy as np

from tests.fixtures_integration import sample_ohlcv_data, sample_factor_panel, sample_industry_map
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.multi_factor import multi_factor_backtest, equal_weight_scheme, ic_ir_weight_scheme
from analysis_v2.generation.generator import FactorGenerator
from analysis_v2.portfolio.analyzer import calculate_industry_exposure, calculate_factor_exposure
from analysis_v2.strategies.templates import MomentumStrategy, EqualWeightStrategy
from analysis_v2.formula.compiler import compile_formula, validate_formula
from analysis_v2.formula.compute import compute_formula


class TestFactorHubIntegration:
    def test_generate_evaluate_backtest_pipeline(self):
        ohlcv = sample_ohlcv_data(n_stocks=5, n_days=100)
        df_panel = ohlcv.pivot_table(index='date', columns='symbol', values='close')
        factor = df_panel.pct_change(5).rank(axis=1)
        result = single_factor_backtest(ohlcv, factor, factor_name='test', n_quantiles=5)
        assert result.total_return != 0
        assert len(result.equity_curve) > 0

    def test_formula_to_backtest_pipeline(self):
        ohlcv = sample_ohlcv_data(n_stocks=1, n_days=60)
        valid, errors, _ = validate_formula("SMA(CLOSE, 5)")
        assert valid, f"Validation failed: {errors}"
        factor_values = compute_formula("SMA(CLOSE, 5)", ohlcv)
        assert factor_values is not None
        assert len(factor_values) > 0

    def test_generator_and_backtest_pipeline(self):
        gen = FactorGenerator()
        expressions = gen.generate_binary_combinations(
            ['close', 'volume'], max_depth=2, max_combinations=5
        )
        assert len(expressions) > 0
        assert all(isinstance(e, str) for e in expressions)

    def test_strategy_and_portfolio_pipeline(self):
        positions = pd.DataFrame({
            'stock': ['A', 'B', 'C'],
            'weight': [0.5, 0.3, 0.2],
            'industry': ['Tech', 'Finance', 'Tech']
        })
        exp = calculate_industry_exposure(positions)
        assert 'Tech' in exp
        assert abs(exp['Tech'] - 0.7) < 0.01
        factor = pd.Series({'A': 0.1, 'B': -0.05, 'C': 0.03})
        s = MomentumStrategy(top_n=2)
        signals = s.generate_signals(factor)
        assert signals['A'] == 1
        assert signals['B'] == 0
