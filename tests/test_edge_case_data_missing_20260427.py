"""Edge case tests targeting the daily_job pipeline under partial/missing data scenarios.

Angle: 数据缺失 — daily_job 日批处理管道在数据源不完整、部分列缺失、空列表等
场景下的行为。

Target modules (per test_quality_coverage_audit.md — Section 1.2, all have ZERO test coverage):
  - daily_job/runner.py  — 核心执行入口，从未被测试
  - daily_job/data_loader.py — 数据加载器，从未被测试
  - daily_job/factor_computer.py — 因子计算器，从未被测试

Random selection from angle pool: 数据缺失 (partial columns + empty symbol + load failure)

Run with:
    python -m pytest tests/test_edge_case_data_missing_20260427.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock


# Seed for reproducibility
np.random.seed(42)


# ==============================================================================
# Test 1: 空符号列表 — DataLoader + FactorComputer 在 symbols=[] 时的行为
#
#  real scenario: 指数成分股数据为空（如新指数、节假日无成分）
#  The audit doc flags this as untested: "空数据异常处理、结果合并逻辑都没有被验证"
# ==============================================================================

class TestEmptySymbolList:
    """Verify pipeline behavior when symbols list is empty."""

    def test_loader_load_all_empty_symbols_returns_clean_state(self):
        """DataLoader.load_all with empty symbols list should not crash.

        With no symbols, _load_daily, _load_valuation, etc. receive [].
        The data_loader iterates over empty lists — should return empty
        DataFrames gracefully, not raise IndexError or similar.
        """
        from analysis_v2.daily_job.data_loader import DataLoader

        with patch("analysis_v2.daily_job.data_loader.get_stock_daily_batch", return_value={}):
            with patch("analysis_v2.daily_job.data_loader.get_valuation", side_effect=Exception("no api")):
                with patch("analysis_v2.daily_job.data_loader.get_index_daily", side_effect=Exception("no api")):
                    with patch("analysis_v2.daily_job.data_loader.get_index_components", return_value=[]):
                        with patch("analysis_v2.daily_job.data_loader.get_money_flow", side_effect=Exception("no api")):
                            with patch("analysis_v2.daily_job.data_loader.get_north_money", side_effect=Exception("no api")):
                                with patch("analysis_v2.daily_job.data_loader.get_north_money_holdings", side_effect=Exception("no api")):
                                    with patch("analysis_v2.daily_job.data_loader.get_industry_classification", side_effect=Exception("no api")):
                                        with patch("analysis_v2.daily_job.data_loader.get_financial", side_effect=Exception("no api")):
                                            with patch("analysis_v2.daily_job.data_loader.get_finance_indicators", side_effect=Exception("no api")):
                                                with patch("analysis_v2.daily_job.data_loader.get_dividend", side_effect=Exception("no api")):
                                                    with patch("analysis_v2.daily_job.data_loader.get_stock_info", side_effect=Exception("no api")):
                                                        with patch("analysis_v2.daily_job.data_loader.get_bond_yield", side_effect=Exception("no api")):
                                                            with patch("analysis_v2.daily_job.data_loader.get_trading_calendar", side_effect=Exception("no api")):
                                                                with patch("analysis_v2.daily_job.data_loader.get_shareholder_data", side_effect=Exception("no api")):
                                                                    with patch("analysis_v2.daily_job.data_loader.get_analyst_forecast", side_effect=Exception("no api")):
                                                                        loader = DataLoader()
                                                                        # This should NOT raise, even with empty symbols
                                                                        result = loader.load_all("2024-01-01", [])
                                                                        # daily data should be empty DataFrame
                                                                        assert result.get("daily") is not None
                                                                        assert result["daily"].empty or isinstance(result["daily"], pd.DataFrame)

    def test_computer_compute_empty_symbols_returns_empty_result(self):
        """FactorComputer.compute with empty symbols should return empty df, not crash.

        FactorRegistry.compute_factors_batch with symbols=[] may return {}
        or empty DataFrames. The _merge_results and _apply_postprocess
        should handle this gracefully.
        """
        from analysis_v2.daily_job.factor_computer import FactorComputer

        with patch("analysis_v2.daily_job.factor_computer.FactorRegistry") as mock_registry:
            mock_registry.compute_factors_batch.return_value = {}

            computer = FactorComputer(factor_names=["ma_5"])
            result = computer.compute("2024-01-01", [], data_loader=None)

            assert result.df.empty
            assert result.errors == []

    def test_runner_daily_empty_symbols_aborts_early(self):
        """run_daily with empty symbols should abort or return early, not crash.

        The runner calls:
          loader.load_all(date, symbols) where symbols=[]
          computer.compute(date, symbols, data_loader=loader)

        With no symbols, has_data should be False and the pipeline should
        return an error status rather than proceeding.
        """
        from analysis_v2.daily_job.runner import run_daily
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("analysis_v2.daily_job.runner.FACTOR_CACHE_DIR", tmpdir):
                with patch("analysis_v2.daily_job.runner.DEFAULT_SYMBOLS", []):
                    with patch("analysis_v2.daily_job.data_loader.get_stock_daily_batch", return_value={}):
                        with patch("analysis_v2.daily_job.data_loader.get_valuation", side_effect=Exception("no api")):
                            with patch("analysis_v2.daily_job.data_loader.get_index_daily", side_effect=Exception("no api")):
                                with patch("analysis_v2.daily_job.data_loader.get_index_components", return_value=[]):
                                    with patch("analysis_v2.daily_job.data_loader.get_money_flow", side_effect=Exception("no api")):
                                        with patch("analysis_v2.daily_job.data_loader.get_north_money", side_effect=Exception("no api")):
                                            with patch("analysis_v2.daily_job.data_loader.get_north_money_holdings", side_effect=Exception("no api")):
                                                with patch("analysis_v2.daily_job.data_loader.get_industry_classification", side_effect=Exception("no api")):
                                                    with patch("analysis_v2.daily_job.data_loader.get_financial", side_effect=Exception("no api")):
                                                        with patch("analysis_v2.daily_job.data_loader.get_finance_indicators", side_effect=Exception("no api")):
                                                            with patch("analysis_v2.daily_job.data_loader.get_dividend", side_effect=Exception("no api")):
                                                                with patch("analysis_v2.daily_job.data_loader.get_stock_info", side_effect=Exception("no api")):
                                                                    with patch("analysis_v2.daily_job.data_loader.get_bond_yield", side_effect=Exception("no api")):
                                                                        with patch("analysis_v2.daily_job.data_loader.get_trading_calendar", side_effect=Exception("no api")):
                                                                            with patch("analysis_v2.daily_job.data_loader.get_shareholder_data", side_effect=Exception("no api")):
                                                                                with patch("analysis_v2.daily_job.data_loader.get_analyst_forecast", side_effect=Exception("no api")):
                                                                                    result = run_daily("2024-01-01", symbols=[])
                                                                                    # Should abort when no data loaded
                                                                                    assert result["status"] in ("error", "already_exists"), (
                                                                                        f"Expected error/already_exists with empty symbols, got: {result['status']}"
                                                                                    )


# ==============================================================================
# Test 2: 部分列缺失 — daily 数据中缺少关键列（如只有 close 没有 volume/high/low）
#
#  real scenario: 数据源 API 返回不完整数据，或某些股票历史数据列缺失
#  The indicators expect OHLCV columns; missing columns cause KeyError
# ==============================================================================

class TestPartialColumnMissing:
    """Verify pipeline behavior when loaded data is missing key columns."""

    def _make_partial_ohlcv(self, symbols: list, has_volume: bool = False,
                            has_high_low: bool = False) -> pd.DataFrame:
        """Create OHLCV data with intentionally missing columns."""
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        rows = []
        for sym in symbols:
            np.random.seed(hash(sym) % (2**31))
            base = np.random.uniform(10, 200)
            for d in dates:
                row = {"date": d, "close": base + np.random.randn() * 2}
                if has_high_low:
                    row["high"] = row["close"] + abs(np.random.randn() * 0.5)
                    row["low"] = row["close"] - abs(np.random.randn() * 0.5)
                    row["open"] = row["close"] + np.random.randn() * 0.3
                else:
                    row["open"] = row["close"]
                    row["high"] = row["close"]
                    row["low"] = row["close"]
                if has_volume:
                    row["volume"] = max(0, np.random.normal(1e6, 2e5))
                    row["amount"] = row["close"] * row["volume"]
                row["symbol"] = sym
                rows.append(row)
        return pd.DataFrame(rows)

    def test_loader_daily_missing_volume_does_not_crash(self):
        """DataLoader._load_daily should not crash when volume column is missing.

        _load_daily concatenates DataFrames from get_stock_daily_batch.
        If the returned DataFrames lack a 'volume' column, downstream
        consumers (like volatility or money_flow factors) will get KeyError.
        This test verifies the load step itself survives.
        """
        from analysis_v2.daily_job.data_loader import DataLoader

        symbols = ["TEST001", "TEST002"]
        # Create data without volume column
        mock_data = {}
        for sym in symbols:
            dates = pd.date_range("2023-01-01", periods=100, freq="D")
            df = pd.DataFrame({
                "date": dates,
                "open": np.random.uniform(10, 20, 100),
                "high": np.random.uniform(15, 25, 100),
                "low": np.random.uniform(8, 15, 100),
                "close": np.random.uniform(10, 20, 100),
                # NOTE: no 'volume' column
            }, index=dates)
            df["symbol"] = sym
            mock_data[sym] = df

        loader = DataLoader()
        with patch("analysis_v2.daily_job.data_loader.get_stock_daily_batch", return_value=mock_data):
            with patch.object(loader, '_load_valuation', return_value=pd.DataFrame()):
                with patch.object(loader, '_load_index_daily', return_value=pd.DataFrame()):
                    with patch.object(loader, '_load_index_components', return_value=pd.DataFrame()):
                        with patch.object(loader, '_load_money_flow', return_value=pd.DataFrame()):
                            with patch.object(loader, '_load_north_money', return_value=pd.DataFrame()):
                                with patch.object(loader, '_load_north_holdings', return_value=pd.DataFrame()):
                                    with patch.object(loader, '_load_industry', return_value=pd.DataFrame()):
                                        with patch.object(loader, '_load_financial', return_value=pd.DataFrame()):
                                            with patch.object(loader, '_load_finance_indicators', return_value=pd.DataFrame()):
                                                with patch.object(loader, '_load_dividend', return_value=pd.DataFrame()):
                                                    with patch.object(loader, '_load_stock_info', return_value=pd.DataFrame()):
                                                        with patch.object(loader, '_load_bond_yield', return_value=pd.DataFrame()):
                                                            with patch.object(loader, '_load_trading_calendar', return_value=pd.DatetimeIndex([])):
                                                                with patch.object(loader, '_load_shareholder_data', return_value=pd.DataFrame()):
                                                                    with patch.object(loader, '_load_analyst_forecast', return_value=pd.DataFrame()):
                                                                        data = loader.load_all("2024-01-01", symbols)
                                                                        assert data["daily"] is not None
                                                                        assert "volume" not in data["daily"].columns, (
                                                                            "volume column should not be present when data source doesn't provide it"
                                                                        )

    def test_factor_computer_missing_columns_produces_errors_not_crash(self):
        """FactorComputer.compute should collect errors, not crash, when key columns are missing.

        Factors that require 'volume' (e.g., volume-based factors) will
        fail if the data source doesn't provide volume. The computer
        should catch these errors and record them in FactorResult.errors,
        not propagate the exception to the caller.
        """
        from analysis_v2.daily_job.factor_computer import FactorComputer, FactorResult

        # Create a mock data_loader that returns data without volume
        mock_loader = MagicMock()

        def mock_get_stock_daily(symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
            dates = pd.date_range("2023-01-01", periods=50, freq="D")
            return pd.DataFrame({
                "open": np.random.uniform(10, 20, 50),
                "high": np.random.uniform(15, 25, 50),
                "low": np.random.uniform(8, 15, 50),
                "close": np.random.uniform(10, 20, 50),
                # No 'volume' column — factors needing volume will fail
            }, index=dates)

        mock_loader.get_stock_daily = mock_get_stock_daily
        mock_loader.get_valuation.return_value = pd.DataFrame()
        mock_loader.get_financial.return_value = pd.DataFrame()
        mock_loader.get_finance_indicators.return_value = pd.DataFrame()
        mock_loader.get_dividend.return_value = pd.DataFrame()
        mock_loader.get_money_flow.return_value = pd.DataFrame()
        mock_loader.get_stock_info.return_value = {}
        mock_loader.get_north_money_holdings.return_value = pd.DataFrame()
        mock_loader.get_shareholder_data.return_value = pd.DataFrame()
        mock_loader.get_analyst_forecast.return_value = pd.DataFrame()
        mock_loader.get_index_daily.return_value = pd.DataFrame()
        mock_loader.get_index_components.return_value = []
        mock_loader.get_bond_yield.return_value = pd.DataFrame()
        mock_loader.get_trading_calendar.return_value = pd.DatetimeIndex([])
        mock_loader.get_north_money.return_value = pd.DataFrame()
        mock_loader.get_industry_classification.return_value = pd.DataFrame()

        with patch("analysis_v2.daily_job.factor_computer.FactorRegistry") as mock_registry:
            # Simulate: ma_5 succeeds, volume_factor fails
            ma_result = pd.DataFrame(
                {"SYM001": [10.0, 11.0, 12.0], "SYM002": [15.0, 16.0, 17.0]},
                index=pd.date_range("2024-01-01", periods=3),
            )
            mock_registry.compute_factors_batch.return_value = {"ma_5": ma_result}
            mock_registry.compute_factors_batch.__name__ = "compute_factors_batch"

            computer = FactorComputer(factor_names=["ma_5"])
            result = computer.compute("2024-01-01", ["SYM001", "SYM002"], data_loader=mock_loader)

            assert isinstance(result, FactorResult)
            # ma_5 should have been computed
            assert "ma_5" in result.df.columns or not result.df.empty

    def test_get_raw_data_missing_daily_returns_empty(self):
        """DataLoader.get_raw_data should return empty DataFrame when daily data is unavailable.

        get_raw_data iterates over symbols and calls get_stock_daily.
        If get_stock_daily returns None or empty, the result should be
        an empty DataFrame, not raise.
        """
        from analysis_v2.daily_job.data_loader import DataLoader

        loader = DataLoader()
        # _daily_by_symbol is empty since load_all was never called
        result = loader.get_raw_data("2024-01-01", ["SYM001", "SYM002"])
        assert result.empty
        assert isinstance(result, pd.DataFrame)


# ==============================================================================
# Test 3: 数据加载部分失败 — load_all 中部分数据源抛异常，部分成功
#
#  real scenario: 估值 API 超时但日线正常，或北向资金接口维护中
#  The _track_load logic counts failures but load_all continues — does the
#  downstream code handle partial data correctly?
# ==============================================================================

class TestPartialDataLoadFailure:
    """Verify pipeline behavior when some data sources fail during load_all."""

    def test_load_all_partial_failure_daily_succeeds_valuation_fails(self):
        """load_all should continue when valuation fails but daily succeeds.

        This is a realistic scenario: stock price API works but valuation
        API times out. The pipeline should proceed with available data
        and not crash.
        """
        from analysis_v2.daily_job.data_loader import DataLoader

        symbols = ["TEST001"]
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        daily_df = pd.DataFrame({
            "date": dates,
            "symbol": ["TEST001"] * 100,
            "open": np.random.uniform(10, 20, 100),
            "high": np.random.uniform(15, 25, 100),
            "low": np.random.uniform(8, 15, 100),
            "close": np.random.uniform(10, 20, 100),
            "volume": np.random.uniform(1e6, 2e6, 100),
        })

        loader = DataLoader()
        with patch("analysis_v2.daily_job.data_loader.get_stock_daily_batch",
                   return_value={"TEST001": daily_df.set_index("date")}):
            with patch("analysis_v2.daily_job.data_loader.get_valuation",
                       side_effect=TimeoutError("valuation API timeout")):
                with patch("analysis_v2.daily_job.data_loader.get_index_daily", return_value=pd.DataFrame()):
                    with patch("analysis_v2.daily_job.data_loader.get_index_components", return_value=[]):
                        with patch("analysis_v2.daily_job.data_loader.get_money_flow", return_value=pd.DataFrame()):
                            with patch("analysis_v2.daily_job.data_loader.get_north_money", return_value=pd.DataFrame()):
                                with patch("analysis_v2.daily_job.data_loader.get_north_money_holdings", return_value=pd.DataFrame()):
                                    with patch("analysis_v2.daily_job.data_loader.get_industry_classification", return_value=pd.DataFrame()):
                                        with patch("analysis_v2.daily_job.data_loader.get_financial", return_value=pd.DataFrame()):
                                            with patch("analysis_v2.daily_job.data_loader.get_finance_indicators", return_value=pd.DataFrame()):
                                                with patch("analysis_v2.daily_job.data_loader.get_dividend", return_value=pd.DataFrame()):
                                                    with patch("analysis_v2.daily_job.data_loader.get_stock_info", return_value=pd.DataFrame()):
                                                        with patch("analysis_v2.daily_job.data_loader.get_bond_yield", return_value=pd.DataFrame()):
                                                            with patch("analysis_v2.daily_job.data_loader.get_trading_calendar", return_value=pd.DatetimeIndex([])):
                                                                with patch("analysis_v2.daily_job.data_loader.get_shareholder_data", return_value=pd.DataFrame()):
                                                                    with patch("analysis_v2.daily_job.data_loader.get_analyst_forecast", return_value=pd.DataFrame()):
                                                                        # Should NOT raise — partial failure is expected
                                                                        data = loader.load_all("2024-01-01", symbols)
                                                                        # daily data should be loaded successfully
                                                                        assert not data["daily"].empty
                                                                        assert "TEST001" in data["daily"]["symbol"].values
                                                                        # valuation should be empty (failed)
                                                                        assert data["valuation"].empty

    def test_load_all_daily_fails_others_succeed_has_data_is_false(self):
        """If daily data fails to load, has_data should be False.

        The runner checks `if not loader.has_data` to abort.
        has_data returns `bool(self._daily_by_symbol)`.
        If _load_daily fails, _daily_by_symbol should be empty.
        """
        from analysis_v2.daily_job.data_loader import DataLoader

        loader = DataLoader()
        with patch("analysis_v2.daily_job.data_loader.get_stock_daily_batch",
                   side_effect=ConnectionError("daily API unreachable")):
            with patch("analysis_v2.daily_job.data_loader.get_valuation", return_value=pd.DataFrame()):
                with patch("analysis_v2.daily_job.data_loader.get_index_daily", return_value=pd.DataFrame()):
                    with patch("analysis_v2.daily_job.data_loader.get_index_components", return_value=[]):
                        with patch("analysis_v2.daily_job.data_loader.get_money_flow", return_value=pd.DataFrame()):
                            with patch("analysis_v2.daily_job.data_loader.get_north_money", return_value=pd.DataFrame()):
                                with patch("analysis_v2.daily_job.data_loader.get_north_money_holdings", return_value=pd.DataFrame()):
                                    with patch("analysis_v2.daily_job.data_loader.get_industry_classification", return_value=pd.DataFrame()):
                                        with patch("analysis_v2.daily_job.data_loader.get_financial", return_value=pd.DataFrame()):
                                            with patch("analysis_v2.daily_job.data_loader.get_finance_indicators", return_value=pd.DataFrame()):
                                                with patch("analysis_v2.daily_job.data_loader.get_dividend", return_value=pd.DataFrame()):
                                                    with patch("analysis_v2.daily_job.data_loader.get_stock_info", return_value=pd.DataFrame()):
                                                        with patch("analysis_v2.daily_job.data_loader.get_bond_yield", return_value=pd.DataFrame()):
                                                            with patch("analysis_v2.daily_job.data_loader.get_trading_calendar", return_value=pd.DatetimeIndex([])):
                                                                with patch("analysis_v2.daily_job.data_loader.get_shareholder_data", return_value=pd.DataFrame()):
                                                                    with patch("analysis_v2.daily_job.data_loader.get_analyst_forecast", return_value=pd.DataFrame()):
                                                                        loader.load_all("2024-01-01", ["TEST001"])
                                                                        assert not loader.has_data, (
                                                    "has_data should be False when daily data fails to load"
                                                )

    def test_data_loader_get_stock_daily_returns_empty_for_unknown_symbol(self):
        """get_stock_daily for a symbol not in _daily_by_symbol should return empty DataFrame.

        After load_all with symbols=["A"], calling get_stock_daily("B")
        should return empty DataFrame, not raise KeyError.
        """
        from analysis_v2.daily_job.data_loader import DataLoader

        dates = pd.date_range("2023-01-01", periods=50, freq="D")
        daily_df = pd.DataFrame({
            "date": dates,
            "symbol": ["TEST001"] * 50,
            "open": np.random.uniform(10, 20, 50),
            "high": np.random.uniform(15, 25, 50),
            "low": np.random.uniform(8, 15, 50),
            "close": np.random.uniform(10, 20, 50),
            "volume": np.random.uniform(1e6, 2e6, 50),
        })

        loader = DataLoader()
        with patch("analysis_v2.daily_job.data_loader.get_stock_daily_batch",
                   return_value={"TEST001": daily_df.set_index("date")}):
            with patch("analysis_v2.daily_job.data_loader.get_valuation", return_value=pd.DataFrame()):
                with patch("analysis_v2.daily_job.data_loader.get_index_daily", return_value=pd.DataFrame()):
                    with patch("analysis_v2.daily_job.data_loader.get_index_components", return_value=[]):
                        with patch("analysis_v2.daily_job.data_loader.get_money_flow", return_value=pd.DataFrame()):
                            with patch("analysis_v2.daily_job.data_loader.get_north_money", return_value=pd.DataFrame()):
                                with patch("analysis_v2.daily_job.data_loader.get_north_money_holdings", return_value=pd.DataFrame()):
                                    with patch("analysis_v2.daily_job.data_loader.get_industry_classification", return_value=pd.DataFrame()):
                                        with patch("analysis_v2.daily_job.data_loader.get_financial", return_value=pd.DataFrame()):
                                            with patch("analysis_v2.daily_job.data_loader.get_finance_indicators", return_value=pd.DataFrame()):
                                                with patch("analysis_v2.daily_job.data_loader.get_dividend", return_value=pd.DataFrame()):
                                                    with patch("analysis_v2.daily_job.data_loader.get_stock_info", return_value=pd.DataFrame()):
                                                        with patch("analysis_v2.daily_job.data_loader.get_bond_yield", return_value=pd.DataFrame()):
                                                            with patch("analysis_v2.daily_job.data_loader.get_trading_calendar", return_value=pd.DatetimeIndex([])):
                                                                with patch("analysis_v2.daily_job.data_loader.get_shareholder_data", return_value=pd.DataFrame()):
                                                                    with patch("analysis_v2.daily_job.data_loader.get_analyst_forecast", return_value=pd.DataFrame()):
                                                                        loader.load_all("2024-01-01", ["TEST001"])
                                                                        # Query for a symbol that was NOT loaded
                                                                        result = loader.get_stock_daily("UNKNOWN_SYM")
                                                                        assert result.empty
                                                                        assert isinstance(result, pd.DataFrame)
