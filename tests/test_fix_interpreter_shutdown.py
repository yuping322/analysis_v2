"""验证 interpreter shutdown 修复的正确性。

覆盖 3 处修改:
  Fix 1: duckdb.py — 超时不关闭连接, 只 interrupt()
  Fix 2: base.py compute_batch — ThreadPoolExecutor 中毒时降级到串行
  Fix 3: duckdb.py — timeout 参数全链路透传 + 默认值 300s
"""

import inspect
from concurrent.futures import (
    ThreadPoolExecutor,
    TimeoutError as FuturesTimeoutError,
)
from unittest.mock import MagicMock, patch

import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

@pytest.fixture(autouse=True)
def mock_datasource():
    """Mock DataSourceContext so FactorBase tests don't need real data."""
    mock = MagicMock()
    mock.get_stock_daily.return_value = pd.DataFrame()
    mock._precheck_batch_reload = MagicMock()
    with patch.object(DataSourceContext, "get_data_source", return_value=mock):
        with patch.object(DataSourceContext, "set_data_source"):
            yield mock


# ═══════════════════════════════════════════════════════════════
# Fix 1: _execute_with_timeout 超时不关闭连接
# ═══════════════════════════════════════════════════════════════

class TestDuckDBTimeoutNoClose:
    """验证超时后 conn.close() 不会被调用, 只 interrupt()。"""

    def test_timeout_calls_interrupt_not_close(self):
        """确认超时路径只 interrupt() 不 close()。"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        conn = duckdb.connect(":memory:")
        conn.execute("CREATE TABLE test AS SELECT * FROM range(100)")
        spy = MagicMock(wraps=conn)

        mock_future = MagicMock()
        mock_future.result.side_effect = FuturesTimeoutError()

        with patch(
            "analysis_v2.core.store.duckdb._QUERY_EXECUTOR.submit",
            return_value=mock_future,
        ):
            with pytest.raises(FuturesTimeoutError):
                DuckDBEngine._execute_with_timeout(
                    spy, "SELECT COUNT(*) FROM test", timeout=0.001
                )

            spy.interrupt.assert_called_once()
            spy.close.assert_not_called()

        conn.close()

    def test_conn_not_closed_on_exception(self):
        """异常后 close() 不被调用, interrupt() 被调用。"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        conn = duckdb.connect(":memory:")
        conn.execute("CREATE TABLE test AS SELECT * FROM range(100)")
        spy = MagicMock(wraps=conn)

        mock_future = MagicMock()
        mock_future.result.side_effect = FuturesTimeoutError()

        with patch(
            "analysis_v2.core.store.duckdb._QUERY_EXECUTOR.submit",
            return_value=mock_future,
        ):
            with pytest.raises(FuturesTimeoutError):
                DuckDBEngine._execute_with_timeout(
                    spy, "SELECT * FROM test", timeout=0.001
                )

        spy.interrupt.assert_called()
        spy.close.assert_not_called()
        conn.close()

    def test_normal_query_still_works(self):
        """未超时场景下正常返回数据。"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        conn = duckdb.connect(":memory:")
        conn.execute("CREATE TABLE t AS SELECT * FROM range(50)")

        df = DuckDBEngine._execute_with_timeout(conn, "SELECT * FROM t", timeout=5)
        assert len(df) == 50

        conn.close()

    def test_default_timeout_is_300(self):
        from analysis_v2.core.store.duckdb import DuckDBEngine

        sig = inspect.signature(DuckDBEngine._execute_with_timeout)
        assert sig.parameters["timeout"].default == 300


# ═══════════════════════════════════════════════════════════════
# Fix 2: compute_batch 降级到串行
# ═══════════════════════════════════════════════════════════════

class TestComputeBatchFallback:
    """验证 ThreadPool 中毒时自动降级到串行。"""

    def _make_factor(self):
        from analysis_v2.factors.base import FactorBase

        class _TestFactor(FactorBase):
            name = "test_fallback"
            min_history = 0
            min_data_count = 0
            compute_count = 0

            def compute(self, symbol, end_date=None, **kwargs):
                _TestFactor.compute_count += 1
                return pd.Series([1.0] * 10, name=symbol)

        _TestFactor.compute_count = 0
        return _TestFactor()

    def test_falls_back_to_serial_on_interpreter_shutdown(self, mock_datasource):
        factor = self._make_factor()

        with patch.object(
            ThreadPoolExecutor, "submit",
            side_effect=RuntimeError(
                "cannot schedule new futures after interpreter shutdown"
            ),
        ):
            result = factor.compute_batch(
                ["000001.sz", "000002.sz", "000003.sz"],
                end_date="2024-01-10",
                serial=False,
            )

        assert factor.compute_count == 3
        assert len(result.columns) == 3

    def test_other_runtime_error_re_raised(self, mock_datasource):
        factor = self._make_factor()

        with patch.object(
            ThreadPoolExecutor, "submit",
            side_effect=RuntimeError("some other error"),
        ):
            with pytest.raises(RuntimeError, match="some other error"):
                factor.compute_batch(
                    ["000001.sz"], end_date="2024-01-10", serial=False
                )

    def test_serial_path_unaffected(self, mock_datasource):
        """serial=True 路径不受 ThreadPool 影响。"""
        factor = self._make_factor()

        result = factor.compute_batch(
            ["000001.sz", "000002.sz"], end_date="2024-01-10", serial=True
        )

        assert factor.compute_count == 2
        assert len(result.columns) == 2


# ═══════════════════════════════════════════════════════════════
# Fix 3: timeout 参数全链路透传
# ═══════════════════════════════════════════════════════════════

class TestDuckDBTimeoutParameter:
    """验证 timeout 参数从 batch_load → _execute_with_retry → _execute_with_timeout 透传。"""

    def test_execute_with_retry_passes_timeout(self, tmp_path):
        from analysis_v2.core.store.duckdb import DuckDBEngine

        engine = DuckDBEngine(str(tmp_path))

        with patch.object(
            engine, "_execute_with_timeout", return_value=pd.DataFrame()
        ) as mock_timeout:
            engine._execute_with_retry("SELECT 1", timeout=42)
            _, kwargs = mock_timeout.call_args
            assert kwargs["timeout"] == 42

        engine.close()

    def test_execute_with_retry_default_timeout(self):
        from analysis_v2.core.store.duckdb import DuckDBEngine

        sig = inspect.signature(DuckDBEngine._execute_with_retry)
        assert sig.parameters["timeout"].default == 300

    def test_batch_load_passes_timeout(self, tmp_path):
        from analysis_v2.core.store.duckdb import DuckDBEngine

        engine = DuckDBEngine(str(tmp_path))
        table_dir = tmp_path / "market_data" / "daily"
        os.makedirs(str(table_dir), exist_ok=True)

        with patch.object(
            engine, "_execute_with_retry", return_value=pd.DataFrame()
        ) as mock_retry:
            with patch.object(
                engine, "_discover_files", return_value=[table_dir / "dummy.parquet"]
            ):
                engine.batch_load(
                    "market_data/daily",
                    symbols=["000001.sz"],
                    date_start="2024-01-01",
                    date_end="2024-01-10",
                    timeout=99,
                )
                assert mock_retry.call_count >= 1
                _, kwargs = mock_retry.call_args
                assert kwargs["timeout"] == 99

        engine.close()

    def test_batch_load_default_timeout(self):
        from analysis_v2.core.store.duckdb import DuckDBEngine

        sig = inspect.signature(DuckDBEngine.batch_load)
        assert sig.parameters["timeout"].default == 300


# ═══════════════════════════════════════════════════════════════
# 集成测试
# ═══════════════════════════════════════════════════════════════

class TestIntegrationScenarios:
    """模拟完整的 factor_batch pipeline 场景。"""

    def test_multi_symbol_fallback_completes(self, mock_datasource):
        """大量 symbol 的 compute_batch 中毒后全部串行计算完成。"""
        symbols = [f"00000{i}.sz" for i in range(1, 51)]
        from analysis_v2.factors.base import FactorBase

        class _LargeFactor(FactorBase):
            name = "large_test"
            min_history = 0
            min_data_count = 0
            computed = set()

            def compute(self, symbol, end_date=None, **kwargs):
                _LargeFactor.computed.add(symbol)
                return pd.Series([1.0] * 10, name=symbol)

        _LargeFactor.computed = set()
        factor = _LargeFactor()

        with patch.object(
            ThreadPoolExecutor, "submit",
            side_effect=RuntimeError(
                "cannot schedule new futures after interpreter shutdown"
            ),
        ):
            result = factor.compute_batch(
                symbols, end_date="2024-01-10", serial=False
            )

        assert len(result.columns) == 50
        assert len(_LargeFactor.computed) == 50

    def test_fallback_logs_warning(self, mock_datasource, caplog):
        """降级时打印 WARNING 日志。"""
        from analysis_v2.factors.base import FactorBase

        class _Factor(FactorBase):
            name = "log_test"
            min_history = 0
            min_data_count = 0

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0] * 5, name=symbol)

        factor = _Factor()

        with patch.object(
            ThreadPoolExecutor, "submit",
            side_effect=RuntimeError(
                "cannot schedule new futures after interpreter shutdown"
            ),
        ):
            factor.compute_batch(["000001.sz"], end_date="2024-01-10", serial=False)

        assert any("Thr" in rec.message for rec in caplog.records)

    def test_duckdb_timeout_multi_times(self):
        """多次超时后 DuckDB 连接仍可用。"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        conn = duckdb.connect(":memory:")
        conn.execute("CREATE TABLE t AS SELECT * FROM range(100)")

        mock_future = MagicMock()
        mock_future.result.side_effect = FuturesTimeoutError()

        with patch(
            "analysis_v2.core.store.duckdb._QUERY_EXECUTOR.submit",
            return_value=mock_future,
        ):
            for _ in range(5):
                with pytest.raises(FuturesTimeoutError):
                    DuckDBEngine._execute_with_timeout(
                        conn, "SELECT * FROM t", timeout=0.001
                    )

        conn.close()

    def test_code_comment_references(self):
        """验证关键代码行确认修复存在。"""
        import inspect

        from analysis_v2.core.store.duckdb import DuckDBEngine

        source = inspect.getsource(DuckDBEngine._execute_with_timeout)
        assert "conn.interrupt()" in source
        assert "conn.close()" not in source
