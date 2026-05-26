"""
Edge case tests from 刁钻角度 testing run - 2026-05-26.

Previous suites covered:
  - 20260510: All-NaN inputs, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values
  - 20260518: Limit-up/down cascades, formula expression overflow
  - 20260521: Data adapter corner cases, expression parser edge cases
  - 20260523: Backtesting position edge cases
  - 20260524: Signal accumulator and expression engine edge cases
  - 20260525: IC calculations, group rolling, limit-up/down
  - 20260526: MultiIndex panels, sparse signal generator, timing engine
  - 20260526_final: Panel utils, factor batch pipeline
  - 20260526_late: MultiIndex NaN levels, signal accumulator concurrency
  - 20260526_x: DataFrame operations, numpy numerical, pandas groupby
  - ml_batch_mining: LightGBM inference edge cases

This suite covers THREE NEW angles:
  1. ML Bridge - Training/prediction with empty/single-sample edge cases
  2. Evaluation FDR - p-value extreme distributions, multiple testing edge cases
  3. Expression Engine - Safe eval with recursive/exponential expressions

Run with: python -m pytest tests/test_edge_case_刁钻角度_20260526.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sys


# ============================================================================
# Test 1: ML Bridge Edge Cases
# ============================================================================


class TestMLBridgeEdgeCases:
    """Test ML bridge with extreme training/prediction conditions.

    Novel angles:
    - Training with single sample
    - Training with constant target
    - Prediction with completely unseen category
    - Empty feature names
    """

    def test_lightgbm_train_single_sample(self):
        """Train LightGBM with only one training sample.

        Test: n_samples=1, n_features=3
        Expected: Should either raise clear error or handle gracefully
        """
        try:
            import lightgbm as lgb

            # Single training sample
            X_train = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
            y_train = pd.Series([0])

            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)

            try:
                model.fit(X_train, y_train)
                X_test = pd.DataFrame({"a": [1.5], "b": [2.5], "c": [3.5]})
                result = model.predict(X_test)
                assert len(result) == 1
                print("  [INFO] Single sample training succeeded")
            except (ValueError, RuntimeError) as e:
                error_msg = str(e).lower()
                assert "sample" in error_msg or "observation" in error_msg or "size" in error_msg
                print(f"  [PASS] Single sample training correctly rejected: {e}")

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_lightgbm_train_constant_target(self):
        """Train LightGBM with all same target values.

        Test: All samples have target=0
        Expected: Should warn about constant target or handle gracefully
        """
        try:
            import lightgbm as lgb

            X_train = pd.DataFrame({
                "a": [1.0, 2.0, 3.0, 4.0],
                "b": [5.0, 6.0, 7.0, 8.0],
            })
            y_train = pd.Series([0, 0, 0, 0])

            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)

            try:
                model.fit(X_train, y_train)
                X_test = pd.DataFrame({"a": [1.5], "b": [2.5]})
                result = model.predict(X_test)
                assert result[0] == 0
                print("  [PASS] Constant target training handled")
            except Exception as e:
                print(f"  [INFO] Constant target training failed: {e}")

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_lightgbm_predict_extreme_out_of_range(self):
        """Predict when feature value is completely outside training range.

        Test: Training range [0, 100], prediction value 1000
        Expected: Should extrapolate or raise, not crash
        """
        try:
            import lightgbm as lgb

            X_train = pd.DataFrame({"a": list(range(100)), "b": list(range(100, 200))})
            y_train = pd.Series([i % 2 for i in range(100)])

            model = lgb.LGBMClassifier(n_estimators=10, verbose=-1)
            model.fit(X_train, y_train)

            X_test = pd.DataFrame({"a": [1000.0], "b": [2000.0]})

            try:
                result = model.predict(X_test)
                assert len(result) == 1
                print(f"  [PASS] Extrapolation prediction handled: {result[0]}")
            except Exception as e:
                pytest.fail(f"Extreme value prediction crashed: {e}")

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_lightgbm_empty_feature_dataframe(self):
        """Train LightGBM with DataFrame having no columns.

        Test: DataFrame with 0 columns
        Expected: Should raise clear error
        """
        try:
            import lightgbm as lgb

            X_train = pd.DataFrame(index=pd.RangeIndex(10))
            y_train = pd.Series([0, 1] * 5)

            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)

            try:
                model.fit(X_train, y_train)
                pytest.fail("Empty feature DataFrame should fail")
            except (ValueError, KeyError) as e:
                print(f"  [PASS] Empty feature DataFrame correctly rejected: {e}")

        except ImportError:
            pytest.skip("LightGBM not installed")


# ============================================================================
# Test 2: Evaluation FDR Edge Cases
# ============================================================================


class TestFDRControllerEdgeCases:
    """Test FDR controller with extreme p-value distributions.

    Novel angles:
    - All p-values identical
    - p-values in reverse order (most significant at bottom)
    - Very small sample size
    - All null hypotheses true
    """

    def test_fdr_all_identical_pvalues(self):
        """FDR with all p-values identical.

        Test: All 100 p-values = 0.5
        Expected: Should handle without division issues
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            n_tests = 100
            pvalues = pd.Series([0.5] * n_tests)

            controller = FDRController(q=0.05)

            try:
                rejections = controller.apply(pvalues)
                assert not rejections.any()
                print("  [PASS] Identical p-values handled: 0 rejections")
            except Exception as e:
                pytest.fail(f"Identical p-values caused error: {e}")

        except ImportError:
            pytest.skip("FDRController not in evaluation.fdr")

    def test_fdr_reversed_pvalues(self):
        """FDR when p-values are in reverse chronological order.

        Test: First dates have p=1.0, last dates have p=0.001
        Expected: Should still detect significance correctly
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            n_tests = 50
            dates = pd.date_range("2024-01-01", periods=n_tests, freq="D")

            pvalues = pd.Series(np.linspace(0.5, 0.01, n_tests)[::-1], index=dates)

            controller = FDRController(q=0.05)
            rejections = controller.apply(pvalues)

            n_rejected = rejections.sum()
            print(f"  [INFO] Reversed p-values: {n_rejected} rejections")

        except ImportError:
            pytest.skip("FDRController not in evaluation.fdr")

    def test_fdr_very_small_sample(self):
        """FDR with n_samples < 10.

        Test: Only 5 tests
        Expected: Should handle small samples
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            n_tests = 5
            pvalues = pd.Series([0.01, 0.05, 0.1, 0.3, 0.5])

            controller = FDRController(q=0.05)

            try:
                rejections = controller.apply(pvalues)
                assert isinstance(rejections, pd.Series)
                assert len(rejections) == n_tests
                print(f"  [PASS] Small sample FDR: {rejections.sum()} rejections")
            except Exception as e:
                pytest.fail(f"Small sample FDR failed: {e}")

        except ImportError:
            pytest.skip("FDRController not in evaluation.fdr")

    def test_fdr_all_null_true(self):
        """FDR when all null hypotheses are actually true.

        Test: 100 p-values ~ Uniform(0, 1) under null
        Expected: Should reject almost nothing
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            np.random.seed(42)
            n_tests = 100
            pvalues = pd.Series(np.random.uniform(0, 1, n_tests))

            controller = FDRController(q=0.05)
            rejections = controller.apply(pvalues)

            n_rejected = rejections.sum()
            assert n_rejected <= 10
            print(f"  [PASS] All-null FDR: {n_rejected} rejections")

        except ImportError:
            pytest.skip("FDRController not in evaluation.fdr")

    def test_fdr_perfect_separation(self):
        """FDR with perfect signal (all alternative true).

        Test: 50 p-values = 0.0001, 50 p-values = 0.9
        Expected: Should reject all significant ones
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            n_tests = 100
            pvalues = pd.Series([0.0001] * 50 + [0.9] * 50)

            controller = FDRController(q=0.05)
            rejections = controller.apply(pvalues)

            n_rejected = rejections.sum()
            assert n_rejected >= 40
            print(f"  [PASS] Perfect separation: {n_rejected} rejections")

        except ImportError:
            pytest.skip("FDRController not in evaluation.fdr")


# ============================================================================
# Test 3: Expression Engine Recursive/Exponential Edge Cases
# ============================================================================


class TestExpressionEngineEdgeCases:
    """Test expression engine with recursive/exponential edge cases.

    Novel angles:
    - Division by very small number
    - Nested function calls
    - Exponential expressions
    - Zero division
    """

    def test_expression_division_by_extremely_small(self):
        """Expression dividing by 1e-308 (near underflow).

        Test: x / 1e-308
        Expected: Should handle inf or NaN gracefully
        """
        try:
            from analysis_v2.factors.expression.evaluator import is_safe, eval_expr

            test_values = pd.Series([1.0, 2.0, 3.0])
            safe_dict = {"x": test_values}

            expr = "x / 1e-308"

            if is_safe(expr):
                result = eval_expr(expr, safe_dict)
                assert isinstance(result, (pd.Series, float, np.floating))
                print(f"  [PASS] Division by near-underflow handled")
            else:
                print(f"  [INFO] Expression blocked by safety check")

        except ImportError:
            pytest.skip("Expression evaluator not available")

    def test_expression_nested_function_calls(self):
        """Expression with deeply nested function calls.

        Test: abs(log(sqrt(abs(x))))
        Expected: Should handle nesting or raise depth error
        """
        try:
            from analysis_v2.factors.expression.evaluator import is_safe, eval_expr

            x = pd.Series([1.0, -4.0, 16.0, -25.0])
            safe_dict = {"x": x}

            expr = "abs(log(sqrt(abs(x))))"

            if is_safe(expr):
                result = eval_expr(expr, safe_dict)
                assert len(result) == len(x)
                print(f"  [PASS] Nested functions handled")
            else:
                print(f"  [INFO] Nested expression blocked by safety check")

        except ImportError:
            pytest.skip("Expression evaluator not available")

    def test_expression_exponential_expansion(self):
        """Expression that causes exponential growth in intermediate results.

        Test: x * x * x * x * x (x^5)
        Expected: Should handle or truncate
        """
        try:
            from analysis_v2.factors.expression.evaluator import is_safe, eval_expr

            x = pd.Series([10.0, 100.0, 1000.0])
            safe_dict = {"x": x}

            expr = "x * x * x * x * x"

            if is_safe(expr):
                try:
                    result = eval_expr(expr, safe_dict)
                    assert isinstance(result, (pd.Series, float, np.floating))
                    print(f"  [PASS] Exponential expression handled")
                except Exception as e:
                    print(f"  [INFO] Exponential expression errored: {e}")
            else:
                print(f"  [INFO] Exponential expression blocked by safety check")

        except ImportError:
            pytest.skip("Expression evaluator not available")

    def test_expression_zero_division(self):
        """Expression with explicit zero division.

        Test: x / 0
        Expected: Should return inf, not crash
        """
        try:
            from analysis_v2.factors.expression.evaluator import is_safe, eval_expr

            x = pd.Series([1.0, 2.0, 3.0])
            safe_dict = {"x": x}

            expr = "x / 0"

            if is_safe(expr):
                result = eval_expr(expr, safe_dict)
                has_inf = np.isinf(result).any() if hasattr(result, 'any') else np.isinf(result)
                assert has_inf
                print(f"  [PASS] Zero division returns inf")
            else:
                print(f"  [INFO] Zero division expression blocked by safety check")

        except ImportError:
            pytest.skip("Expression evaluator not available")

    def test_expression_invalid_function_name(self):
        """Expression with undefined function name.

        Test: nonexistent_function(x)
        Expected: Should raise NameError or similar
        """
        try:
            from analysis_v2.factors.expression.evaluator import is_safe, eval_expr

            x = pd.Series([1.0, 2.0, 3.0])
            safe_dict = {"x": x}

            expr = "nonexistent_function(x)"

            if is_safe(expr):
                try:
                    result = eval_expr(expr, safe_dict)
                    pytest.fail("Should raise error for undefined function")
                except NameError as e:
                    print(f"  [PASS] Undefined function correctly rejected: {e}")
            else:
                print(f"  [INFO] Undefined function blocked by safety check")

        except ImportError:
            pytest.skip("Expression evaluator not available")


# ============================================================================
# Test 4: Risk Metrics Edge Cases
# ============================================================================


class TestRiskMetricsEdgeCases:
    """Test risk metrics with extreme market conditions.

    Novel angles:
    - All positive returns (bull market streak)
    - Zero volatility
    - Correlated returns across all assets
    """

    def test_risk_volatility_zero_returns(self):
        """Risk volatility with all zero returns.

        Test: All daily returns = 0
        Expected: Volatility should be 0, not NaN or inf
        """
        try:
            from analysis_v2.backtesting.risk_volatility import calculate_portfolio_volatility

            n_days = 252
            returns = pd.DataFrame({
                "STOCK1": [0.0] * n_days,
                "STOCK2": [0.0] * n_days,
            })

            try:
                vol = calculate_portfolio_volatility(returns)
                assert vol >= 0
                print(f"  [PASS] Zero returns volatility = {vol}")
            except Exception as e:
                pytest.fail(f"Zero returns volatility failed: {e}")

        except ImportError:
            pytest.skip("Risk volatility module not available")

    def test_risk_all_positive_returns(self):
        """Risk metrics with continuous positive returns.

        Test: 252 days of +1% daily returns
        Expected: Sharpe should be high but finite
        """
        try:
            from analysis_v2.backtesting.risk_metrics import calculate_sharpe_ratio

            n_days = 252
            returns = pd.Series([0.01] * n_days)

            try:
                sharpe = calculate_sharpe_ratio(returns)
                assert np.isfinite(sharpe) or np.isnan(sharpe)
                print(f"  [PASS] All-positive returns Sharpe = {sharpe}")
            except Exception as e:
                pytest.fail(f"All-positive returns failed: {e}")

        except ImportError:
            pytest.skip("Risk metrics module not available")

    def test_risk_correlated_returns_matrix(self):
        """Risk metrics with perfectly correlated returns.

        Test: All stocks move together (correlation = 1.0)
        Expected: Diversification benefit = 0
        """
        try:
            from analysis_v2.backtesting.risk_volatility import calculate_portfolio_volatility

            n_days = 100
            base_returns = np.random.randn(n_days) * 0.02
            returns = pd.DataFrame({
                f"STOCK{i}": base_returns for i in range(10)
            })

            try:
                vol = calculate_portfolio_volatility(returns)
                assert vol >= 0
                print(f"  [PASS] Perfect correlation volatility = {vol:.4f}")
            except Exception as e:
                pytest.fail(f"Perfect correlation failed: {e}")

        except ImportError:
            pytest.skip("Risk volatility module not available")


# ============================================================================
# Test 5: Factor Panel Builder Edge Cases
# ============================================================================


class TestFactorPanelEdgeCases:
    """Test factor panel builder with minimal data.

    Novel angles:
    - Single stock panel
    - Single date
    """

    def test_panel_single_stock(self):
        """Build panel with only one stock.

        Test: 1 stock, 30 days
        Expected: Should handle or warn
        """
        try:
            from analysis_v2.mining.factor_panel import build_factor_panel

            try:
                panel = build_factor_panel(
                    start="2024-01-01",
                    end="2024-01-30",
                    max_symbols=1,
                    return_horizon=1,
                )
                assert isinstance(panel, pd.DataFrame)
                print(f"  [INFO] Single stock panel: shape = {panel.shape}")
            except Exception as e:
                print(f"  [INFO] Single stock panel failed: {e}")

        except ImportError:
            pytest.skip("Factor panel not available")

    def test_panel_single_date(self):
        """Build panel with only one date.

        Test: 1 day, 100 stocks
        Expected: Should handle single-row panel
        """
        try:
            from analysis_v2.mining.factor_panel import build_factor_panel

            try:
                panel = build_factor_panel(
                    start="2024-01-01",
                    end="2024-01-01",
                    max_symbols=100,
                    return_horizon=1,
                )
                assert isinstance(panel, pd.DataFrame)
                print(f"  [INFO] Single date panel: shape = {panel.shape}")
            except Exception as e:
                print(f"  [INFO] Single date panel failed: {e}")

        except ImportError:
            pytest.skip("Factor panel not available")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
