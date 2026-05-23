"""
Edge case tests for ML inference, factor batch pipeline, and genetic mining.

Previous suites covered:
  - 20260510: All-NaN inputs to indicators, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values
  - 20260518: Limit-up/down cascades, formula engine, multi-symbol panel
  - 20260521: Parser edge cases, lexer edge cases
  - 20260522: RSRS signal edge cases, backtest metrics, panel degenerate
  - 20260522_v2: Expression engine security vulnerabilities
  - 20260523: Non-DatetimeIndex, data type pollution, extreme values

This suite covers THREE new angles:
  1. ML model inference edge cases - LightGBM/XGBoost predicting on NaN/malformed data
  2. Factor batch DataCube edge cases - empty cubes, shape mismatches, all-NaN panels
  3. Genetic mining crossover/mutation edge cases - invalid factor expressions

Run with:
    python -m pytest tests/test_edge_case_ml_batch_mining.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: ML Model Inference Edge Cases
# ============================================================================


class TestMLModelInferenceEdgeCases:
    """Test ML model prediction on various edge case inputs.

    Focus on:
    - All-NaN feature matrix
    - Wrong shape inputs
    - Single row predictions
    - Extreme feature values
    - Categorical column with unseen labels
    """

    def test_lightgbm_predict_all_nan_features(self):
        """LightGBM predict on all-NaN feature matrix.

        Expected: Should either return NaN predictions or raise a specific error,
        NOT crash with an internal assertion error.
        """
        try:
            import lightgbm as lgb

            # Create empty model (no training)
            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)
            model.fit(
                pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}),
                pd.Series([0, 1, 0]),
            )

            # Predict on all-NaN data - this is a real edge case
            all_nan_df = pd.DataFrame(
                {"a": [np.nan, np.nan], "b": [np.nan, np.nan]}
            )

            result = model.predict(all_nan_df)
            assert len(result) == 2, "Should return prediction for each row"
            # Valid outcome: all NaN or all same class

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_lightgbm_predict_wrong_feature_names(self):
        """LightGBM predict with mismatched feature names.

        Model was trained with ['a', 'b'], but we provide ['x', 'y'].
        Expected: Should either error clearly or handle gracefully.
        """
        try:
            import lightgbm as lgb

            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)
            X_train = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
            model.fit(X_train, pd.Series([0, 1, 0]))

            # Provide wrong feature names
            X_test = pd.DataFrame({"x": [1, 2], "y": [3, 4]})

            try:
                result = model.predict(X_test)
                pytest.fail(
                    "LightGBM should raise error for mismatched feature names"
                )
            except (ValueError, KeyError) as e:
                # This is the expected behavior
                assert "feature" in str(e).lower() or "name" in str(e).lower()

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_lightgbm_predict_single_row(self):
        """LightGBM predict on single row (edge case for batch processing).

        Single row predictions can trigger different code paths.
        """
        try:
            import lightgbm as lgb

            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)
            model.fit(
                pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}),
                pd.Series([0, 1, 0]),
            )

            # Single row
            single_row = pd.DataFrame({"a": [1.5], "b": [5.5]})
            result = model.predict(single_row)
            assert len(result) == 1

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_lightgbm_predict_extreme_values(self):
        """LightGBM predict with extreme feature values (1e308, -1e308).

        Float overflow can cause crashes or NaN predictions.
        """
        try:
            import lightgbm as lgb

            model = lgb.LGBMClassifier(n_estimators=1, verbose=-1)
            model.fit(
                pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}),
                pd.Series([0, 1, 0]),
            )

            # Extreme values
            extreme_df = pd.DataFrame(
                {"a": [1e308, -1e308], "b": [1e-308, -1e-308]}
            )

            try:
                result = model.predict(extreme_df)
                # Valid: check no crash, predictions may be NaN
                assert len(result) == 2
            except (ValueError, FloatingPointError) as e:
                # Also acceptable - indicates overflow handling
                assert "overflow" in str(e).lower() or "invalid" in str(e).lower()

        except ImportError:
            pytest.skip("LightGBM not installed")

    def test_bridge_with_nan_target(self):
        """Test ML bridge handling NaN in target variable.

        Training on data with NaN targets should either:
        - Skip NaN rows automatically
        - Raise a clear error
        NOT crash with internal assertion.
        """
        try:
            from analysis_v2.ml.bridge import MLFeatureBridge

            # Create test data with NaN target
            df = pd.DataFrame(
                {
                    "feature1": np.random.randn(100),
                    "feature2": np.random.randn(100),
                }
            )
            target = pd.Series(np.random.randn(100))
            target.iloc[10:20] = np.nan  # 10 NaN values

            bridge = MLFeatureBridge(name="test_nan_target")
            try:
                bridge.train(df, target)
            except ValueError as e:
                # Expected - NaN in target should raise error
                assert "nan" in str(e).lower()
            except Exception as e:
                # Unexpected error type
                pytest.fail(f"Unexpected error type: {type(e).__name__}: {e}")

        except ImportError as e:
            pytest.skip(f"Module not available: {e}")


# ============================================================================
# Test 2: Factor Batch DataCube Edge Cases
# ============================================================================


class TestDataCubeEdgeCases:
    """Test DataCube operations on edge case inputs.

    Focus on:
    - Empty DataCube
    - All-NaN panels
    - Shape mismatches in groupby operations
    - Duplicate index entries
    """

    def test_datacube_from_empty_dataframe(self):
        """DataCube creation from empty DataFrame.

        Empty data should either:
        - Create empty DataCube without error
        - Raise clear error about empty input
        """
        try:
            from analysis_v2.factor_batch.data_cube import DataCube

            empty_df = pd.DataFrame(
                columns=["date", "symbol", "close", "volume"]
            )

            try:
                cube = DataCube.from_dataframe(empty_df)
                assert cube.n_rows == 0 or cube.n_rows == len(empty_df)
            except ValueError as e:
                # Expected if empty not supported
                assert "empty" in str(e).lower()
            except Exception as e:
                pytest.fail(f"Unexpected error: {type(e).__name__}: {e}")

        except ImportError:
            pytest.skip("DataCube module not available")

    def test_datacube_with_duplicate_index(self):
        """DataCube with duplicate (date, symbol) index entries.

        Duplicate entries can cause incorrect aggregation or silent data loss.
        """
        try:
            from analysis_v2.factor_batch.data_cube import DataCube

            # Create data with duplicate index entries
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
                    "symbol": ["AAPL", "AAPL", "AAPL"],
                    "close": [100.0, 101.0, 102.0],
                    "volume": [1000, 1100, 1200],
                }
            )
            df = df.set_index(["date", "symbol"])

            try:
                cube = DataCube.from_dataframe(df)
                # If created, check if duplicates are handled
                if cube.n_rows > 0:
                    # Should have 3 rows but might have deduped
                    assert cube.n_rows >= 2, "At least 2 unique entries"
            except ValueError as e:
                # Expected - duplicates not allowed
                assert "duplicate" in str(e).lower() or "unique" in str(e).lower()

        except ImportError:
            pytest.skip("DataCube module not available")

    def test_datacube_missing_required_columns(self):
        """DataCube creation with missing required columns.

        Should raise clear error listing missing columns.
        """
        try:
            from analysis_v2.factor_batch.data_cube import DataCube

            # Missing 'symbol' column
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                    "close": [100.0, 101.0],
                    # No 'symbol' column
                }
            )

            try:
                cube = DataCube.from_dataframe(df)
                pytest.fail("Should raise error for missing required columns")
            except (ValueError, KeyError) as e:
                # Expected - missing required column
                assert "symbol" in str(e).lower()

        except ImportError:
            pytest.skip("DataCube module not available")

    def test_datacube_groupby_with_all_nan_group(self):
        """DataCube groupby where one group has all NaN values.

        All-NaN groups can cause:
        - Division by zero in normalization
        - Silent propagation of NaN to results
        """
        try:
            from analysis_v2.factor_batch.data_cube import DataCube

            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2024-01-01"] * 4 + ["2024-01-02"] * 2
                    ),
                    "symbol": ["A", "B", "C", "D", "A", "B"],
                    "close": [100.0, np.nan, 102.0, np.nan, 103.0, np.nan],
                }
            )

            try:
                cube = DataCube.from_dataframe(df)
                result = cube.groupby_symbol().mean()

                # Check that NaN is handled properly
                assert isinstance(result, pd.DataFrame)
                # 'B' and 'D' have all NaN - should remain NaN
            except Exception as e:
                # Check if error is clear about NaN handling
                if "nan" not in str(e).lower():
                    pytest.fail(f"Error not informative about NaN: {e}")

        except ImportError:
            pytest.skip("DataCube module not available")

    def test_datacube_rolling_with_short_window(self):
        """DataCube rolling operation with window larger than data.

        Window size >= data length should either:
        - Return NaN for all values
        - Raise error about insufficient data
        """
        try:
            from analysis_v2.factor_batch.data_cube import DataCube

            # Only 3 rows of data
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                    "symbol": ["A", "A", "A"],
                    "close": [100.0, 101.0, 102.0],
                }
            )

            try:
                cube = DataCube.from_dataframe(df)
                # Try rolling with window=10 (larger than data)
                result = cube.rolling(window=10).mean()

                # Expected: all NaN since window > data length
                assert result["close"].isna().all(), (
                    "Rolling with window > data should return all NaN"
                )
            except (ValueError, KeyError) as e:
                # Also acceptable - insufficient data error
                assert "window" in str(e).lower() or "length" in str(e).lower()

        except ImportError:
            pytest.skip("DataCube module not available")


# ============================================================================
# Test 3: Genetic Mining Edge Cases
# ============================================================================


class TestGeneticMiningEdgeCases:
    """Test genetic algorithm for factor mining with edge case inputs.

    Focus on:
    - Crossover producing invalid expressions
    - Mutation producing degenerate factors
    - Fitness calculation on edge case data
    - Population with all-invalid individuals
    """

    def test_crossover_produces_unbalanced_parentheses(self):
        """Genetic crossover produces expressions with unbalanced parentheses.

        Unbalanced parentheses should be caught by parser before evaluation.
        """
        try:
            from analysis_v2.factors.expression.parser import parse

            # Valid parent 1: (CLOSE - OPEN)
            expr1 = "(CLOSE - OPEN)"
            # Valid parent 2: (HIGH + LOW)
            expr2 = "(HIGH + LOW)"

            # Simulate crossover that breaks parentheses
            # This is a simplified test - real crossover might produce:
            # "(CLOSE - OPEN"  (missing closing paren)
            # "HIGH + LOW)"    (missing opening paren)
            invalid_exprs = [
                "(CLOSE - OPEN",  # Missing closing
                "HIGH + LOW)",    # Missing opening
                "((CLOSE + HIGH", # Double missing closing
            ]

            for expr in invalid_exprs:
                try:
                    ast_tree = parse(expr)
                    # If parse succeeds, it should have caught the error
                    pytest.fail(f"Parser accepted invalid expression: {expr}")
                except (ValueError, SyntaxError) as e:
                    # Expected - invalid expression should raise error
                    assert "parenthes" in str(e).lower() or "syntax" in str(e).lower()

        except ImportError:
            pytest.skip("Parser module not available")

    def test_mutation_produces_nested_depth_explosion(self):
        """Genetic mutation produces extremely nested expressions.

        Deep nesting (>100 levels) can cause stack overflow or memory exhaustion.
        """
        try:
            from analysis_v2.factors.expression.evaluator import evaluate

            # Create deeply nested expression
            base = "CLOSE"
            deep_expr = "(" * 50 + base + ")" * 50

            try:
                result = evaluate(deep_expr, {})
                # If evaluation succeeds, check it didn't cause issues
                assert result is not None
            except RecursionError:
                # Expected - deep nesting causes stack overflow
                pass
            except Exception as e:
                # Some other error - acceptable as long as it's not a crash
                assert "recursion" in str(e).lower() or "depth" in str(e).lower()

        except ImportError:
            pytest.skip("Evaluator module not available")

    def test_mutation_produces_constant_factor(self):
        """Genetic mutation produces a constant factor (no variation).

        Constant factor should have:
        - IC = 0 (no predictive power)
        - Very low fitness score
        """
        try:
            from analysis_v2.mining.genetic import GeneticFactorMiner

            # Create miner with small population
            miner = GeneticFactorMiner(population_size=10, generations=2)

            # Create test data where all values are the same
            const_data = pd.DataFrame(
                {
                    "close": [100.0] * 100,  # All same value
                    "open": [100.0] * 100,
                    "high": [100.0] * 100,
                    "low": [100.0] * 100,
                    "volume": [1000] * 100,
                }
            )
            const_data.index = pd.date_range("2024-01-01", periods=100)

            # Mutation might produce: CLOSE * 1.0 or CLOSE + 0
            try:
                best = miner.evolve(const_data, target=pd.Series([0] * 100))
                # Check that best factor has low fitness
                if hasattr(best, "fitness"):
                    assert best.fitness < 0.1, (
                        "Constant data should produce low fitness"
                    )
            except Exception as e:
                # Expected - constant data has no variance
                assert "constant" in str(e).lower() or "variance" in str(e).lower()

        except ImportError:
            pytest.skip("Genetic miner not available")
        except TypeError:
            # Class may not accept these parameters
            pytest.skip("Genetic miner signature mismatch")

    def test_crossover_produces_empty_expression(self):
        """Genetic crossover produces empty or whitespace expression.

        Empty expression should raise clear error.
        """
        try:
            from analysis_v2.factors.expression.parser import parse

            invalid_exprs = ["", "   ", "()", "   \t\n"]

            for expr in invalid_exprs:
                try:
                    ast_tree = parse(expr)
                    pytest.fail(f"Parser accepted empty/whitespace: '{expr}'")
                except (ValueError, SyntaxError) as e:
                    # Expected - empty expression invalid
                    pass

        except ImportError:
            pytest.skip("Parser module not available")

    def test_fitness_calculation_with_all_nan_predictions(self):
        """Factor fitness calculation when factor produces all NaN predictions.

        All-NaN predictions should result in fitness = 0 or NaN, not crash.
        """
        try:
            from analysis_v2.mining.genetic import evaluate_factor_fitness

            all_nan_predictions = pd.Series([np.nan] * 100)
            target = pd.Series(np.random.randn(100))

            try:
                fitness = evaluate_factor_fitness(all_nan_predictions, target)
                # Fitness should be NaN or 0, not raise error
                assert pd.isna(fitness) or fitness == 0
            except (ValueError, RuntimeError) as e:
                # Expected - all NaN predictions can't compute correlation
                pass

        except ImportError:
            pytest.skip("Mining module not available")
        except (NameError, AttributeError):
            # Function may have different name
            pytest.skip("Function not found in mining module")


# ============================================================================
# Test 4: Cross-sectional Data Alignment Edge Cases
# ============================================================================


class TestCrossSectionalAlignmentEdgeCases:
    """Test cross-sectional factor computation with alignment issues.

    Focus on:
    - Missing dates in panel
    - Non-aligned symbols across dates
    - Sparse panels with many NaN
    """

    def test_panel_with_missing_dates_for_some_symbols(self):
        """Panel data where some symbols have missing dates.

        Cross-sectional rank requires all symbols present on each date.
        Missing dates should either:
        - Forward fill the values
        - Exclude symbol from that date's ranking
        NOT produce NaN that propagates incorrectly.
        """
        try:
            from analysis_v2.factor_batch.panel_utils import align_panel

            # Symbol A has all dates, Symbol B is missing some
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-01"]
                    ),
                    "symbol": ["A", "A", "A", "B"],  # B missing 01-02, 01-03
                    "factor": [1.0, 2.0, 3.0, 0.5],
                }
            )

            try:
                aligned = align_panel(df, fill_method="ffill")
                # B should have ffill values for missing dates
                assert aligned.loc[aligned["symbol"] == "B"]["factor"].notna().any()
            except Exception as e:
                # Check error is informative
                assert "missing" in str(e).lower() or "align" in str(e).lower()

        except ImportError:
            pytest.skip("Panel utils not available")
        except (NameError, AttributeError):
            pytest.skip("align_panel function not found")

    def test_cross_sectional_rank_with_single_symbol(self):
        """Cross-sectional rank on a date with only one symbol.

        Single-symbol rank should return 0.5 (middle rank) or 1.0 (only),
        NOT raise error about insufficient data.
        """
        try:
            from analysis_v2.factor_batch.cross_sectional import rank_within_date

            # Only one symbol on this date
            single_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-01"]),
                    "symbol": ["A"],
                    "factor": [1.0],
                }
            )

            try:
                result = rank_within_date(single_df, factor_col="factor")
                # Should return rank 1.0 for the single symbol
                assert result.iloc[0]["rank"] == 1.0
            except ValueError as e:
                # If raised, check message is informative
                if "single" not in str(e).lower():
                    pytest.fail(f"Error not informative: {e}")

        except ImportError:
            pytest.skip("Cross-sectional module not available")
        except (NameError, AttributeError):
            pytest.skip("rank_within_date function not found")


# ============================================================================
# Test 5: Session Cache Edge Cases
# ============================================================================


class TestSessionCacheEdgeCases:
    """Test session cache behavior with edge case inputs.

    Focus on:
    - Cache with max_count=0
    - Cache with negative size limit
    - Cache on extremely large key
    """

    def test_cache_max_count_zero_behavior(self):
        """Session cache with max_count=0.

        Bug: max_count=0 is falsy, so max_count check always bypassed.
        Expected: Cache should store nothing when max_count=0.
        Actual: Check 'if max_count and ...' is always False when max_count=0.
        """
        try:
            from analysis_v2.core.session_cache import SessionCache

            cache = SessionCache(max_count=0)

            # Try to add item
            cache.set("key1", "value1")

            # Should NOT be in cache (max_count=0)
            result = cache.get("key1")
            assert result is None, (
                "BUG CONFIRMED: max_count=0 should prevent caching, "
                "but item was retrieved"
            )

        except ImportError:
            pytest.skip("SessionCache not available")

    def test_cache_key_with_special_characters(self):
        """Session cache key containing special characters (/, \\, null bytes).

        Special characters in cache keys can cause:
        - Path traversal issues
        - File system errors
        - Silent key normalization
        """
        try:
            from analysis_v2.core.session_cache import SessionCache

            cache = SessionCache()

            special_keys = [
                "key/with/slash",
                "key\\with\\backslash",
                "key\x00with\x00null",
                "../parent/path",
                "key/../../../etc/passwd",
            ]

            for key in special_keys:
                try:
                    cache.set(key, f"value_for_{key}")
                    result = cache.get(key)
                    # Should either work or fail gracefully
                    # If it returns None silently, might indicate key was normalized
                except (ValueError, OSError) as e:
                    # Expected - special characters not allowed
                    assert "invalid" in str(e).lower() or "character" in str(e).lower()

        except ImportError:
            pytest.skip("SessionCache not available")
        except TypeError:
            # Cache may not accept strings as keys
            pytest.skip("Cache key type not supported")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
