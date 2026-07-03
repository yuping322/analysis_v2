

# ============================================================================
# Module 5b: composite/evaluation.py — fast_ic_eval_single & run_enumeration
# ============================================================================

class TestFastICEvalSingle:
    """Tests for evaluation/statistics/composite/evaluation.py:fast_ic_eval_single."""

    def test_basic_eval_returns_dict(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import fast_ic_eval_single
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols)
        result = fast_ic_eval_single(panel, returns, name_str="test")
        assert isinstance(result, dict)
        assert result["combination"] == "test"
        assert "ic_mean" in result
        assert "score" in result
        assert 0 <= result["score"] <= 100

    def test_insufficient_dates_returns_none(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import fast_ic_eval_single
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(rng.normal(0, 1, (5, 80)), index=dates, columns=symbols)
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (5, 80)), index=dates, columns=symbols)
        result = fast_ic_eval_single(panel, returns, min_dates=20)
        assert result is None

    def test_insufficient_stocks_returns_none(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import fast_ic_eval_single
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = ["a", "b"]
        panel = pd.DataFrame(rng.normal(0, 1, (100, 2)), index=dates, columns=symbols)
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (100, 2)), index=dates, columns=symbols)
        result = fast_ic_eval_single(panel, returns, min_stocks=30)
        assert result is None

    def test_all_nan_panel_returns_none(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import fast_ic_eval_single
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(np.nan, index=dates, columns=symbols)
        returns = pd.DataFrame(0.001, index=dates, columns=symbols)
        result = fast_ic_eval_single(panel, returns)
        assert result is None

    def test_constant_factor_eval(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import fast_ic_eval_single
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(1.0, index=dates, columns=symbols)
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols)
        result = fast_ic_eval_single(panel, returns)
        assert result is None


class TestRunEnumeration:
    """Tests for evaluation/statistics/composite/evaluation.py:run_enumeration."""

    def test_basic_enumeration_returns_dataframe(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import run_enumeration
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        zs = {}
        for name in ["A", "B", "C"]:
            zs[name] = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        weights = {n: {"ew": 1.0, "icir": 1.0, "ir": 1.0} for n in zs}
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols)
        result = run_enumeration(
            selected_factors=["A", "B"],
            zscore_panels=zs,
            weights=weights,
            returns=returns,
            min_k=2,
            max_k=2,
            n_workers=1,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "combination" in result.columns
        assert "score" in result.columns
        assert result["score"].max() <= 100

    def test_enumeration_empty_factors_returns_empty(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import run_enumeration
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols)
        result = run_enumeration(
            selected_factors=[],
            zscore_panels={},
            weights={},
            returns=returns,
            min_k=2,
            max_k=4,
            n_workers=1,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_enumeration_k_range_produces_multiple_rows(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import run_enumeration
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        zs = {}
        for name in ["X", "Y"]:
            zs[name] = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        weights = {n: {"ew": 1.0, "icir": 0.5, "ir": 0.8} for n in zs}
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols)
        result = run_enumeration(
            selected_factors=["X", "Y"],
            zscore_panels=zs,
            weights=weights,
            returns=returns,
            min_k=1,
            max_k=2,
            n_workers=1,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 3


# ============================================================================
# Module 5c: composite/builder.py — build_composite
# ============================================================================

class TestBuildComposite:
    """Tests for evaluation/statistics/composite/builder.py:build_composite."""

    def test_build_composite_two_factors(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        symbols = [f"s{i:04d}" for i in range(10)]
        zs = {
            "A": pd.DataFrame(rng.normal(0, 1, (50, 10)), index=dates, columns=symbols),
            "B": pd.DataFrame(rng.normal(0, 1, (50, 10)), index=dates, columns=symbols),
        }
        weights = {
            "A": {"ew": 1.0, "icir": 0.6},
            "B": {"ew": 1.0, "icir": 0.4},
        }
        result = build_composite(["A", "B"], "ew", zs, weights)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (50, 10)
        assert result.notna().any().any()

    def test_build_composite_three_factors_icir_weights(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        symbols = [f"s{i:04d}" for i in range(10)]
        zs = {
            "X": pd.DataFrame(rng.normal(0, 1, (30, 10)), index=dates, columns=symbols),
            "Y": pd.DataFrame(rng.normal(0, 1, (30, 10)), index=dates, columns=symbols),
            "Z": pd.DataFrame(rng.normal(0, 1, (30, 10)), index=dates, columns=symbols),
        }
        weights = {n: {"ew": 1.0, "icir": v} for n, v in zip("XYZ", [0.5, 0.3, 0.2])}
        result = build_composite(["X", "Y", "Z"], "icir", zs, weights)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (30, 10)
        assert result.std().std() > 0

    def test_build_composite_single_factor(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = ["a", "b", "c"]
        zs = {"S": pd.DataFrame(rng.normal(0, 1, (20, 3)), index=dates, columns=symbols)}
        weights = {"S": {"ew": 1.0}}
        result = build_composite(["S"], "ew", zs, weights)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (20, 3)
        pd.testing.assert_frame_equal(result, zs["S"])

    def test_build_composite_missing_weight_raises(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a", "b"]
        zs = {"A": pd.DataFrame(rng.normal(0, 1, (10, 2)), index=dates, columns=symbols)}
        with pytest.raises(KeyError):
            build_composite(["A"], "missing_scheme", zs, {"A": {"ew": 1.0}})
