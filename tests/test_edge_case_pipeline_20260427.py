"""
Edge Case Tests: daily_job 管道级端到端病理输入

测试角度: 日批处理管道 (daily_job/runner.py + FactorComputer + DataLoader) 在极端病理
输入下的行为。

根据 docs/test_quality_coverage_audit.md 的审计结果:
- daily_job/ 目录下的 3 个核心模块 (runner.py, data_loader.py, factor_computer.py)
  **零测试覆盖**
- runner.py 是整个系统的日批执行入口，没有任何集成测试
- DataLoader.load_all 对空 symbol 列表、None、非字符串列表等行为未验证
- FactorComputer 对空因子列表、空日期、不合法日期的行为未验证
- runner 的 early-return 路径 (缓存命中、无数据、无因子) 从未被测试

本测试刻意从"让代码失败"的角度编写，构造病理输入来暴露管道脆弱性。

运行方式:
    python -m pytest tests/test_edge_case_pipeline_20260427.py -v --timeout=120
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest


# ── Mock heavy dependencies BEFORE any analysis_v2 imports ─────────

for _mod in [
    "akshare", "talib", "talib.abstract", "talib.stream",
    "numba", "duckdb", "requests",
]:
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = []
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

sys.path.insert(0, '/sessions/keen-vigilant-mccarthy/mnt/analysis_v2')


# =============================================================================
# Test 1: DataLoader.load_all with empty/None/invalid symbol lists
# =============================================================================

class TestDataLoaderPathologicalSymbolLists:
    """Verify DataLoader.load_all behavior with pathological symbol lists."""

    @pytest.fixture(autouse=True)
    def _mock_config(self):
        with patch('analysis_v2.core.config.FACTOR_CACHE_DIR', '/tmp/test_edge_case_pipeline_cache'):
            with patch('analysis_v2.core.config.LOOKBACK_DAYS', 50):
                yield

    def test_empty_symbol_list(self):
        """BUG: DataLoader.load_all with empty symbol list may produce unexpected behavior."""
        from analysis_v2.daily_job.data_loader import DataLoader

        loader = DataLoader()
        result = loader.load_all('2025-04-01', [])

        assert result is not None
        assert loader.has_data == False, \
            "Loader reports has_data=True with empty symbol list — potential false positive"

    def test_symbol_list_with_none(self):
        """BUG: DataLoader.load_all with [None] in symbol list."""
        from analysis_v2.daily_job.data_loader import DataLoader

        loader = DataLoader()
        result = loader.load_all('2025-04-01', [None])
        assert result is not None

    def test_symbol_list_with_integer(self):
        """BUG: DataLoader.load_all with integer in symbol list (type pollution)."""
        from analysis_v2.daily_job.data_loader import DataLoader

        loader = DataLoader()
        result = loader.load_all('2025-04-01', [123, 456])
        assert result is not None

    def test_symbol_list_with_empty_string(self):
        """BUG: DataLoader.load_all with empty string symbol."""
        from analysis_v2.daily_job.data_loader import DataLoader

        loader = DataLoader()
        result = loader.load_all('2025-04-01', [''])
        assert result is not None


# =============================================================================
# Test 2: FactorComputer.compute with pathological inputs
# =============================================================================

class TestFactorComputerPathologicalInputs:
    """Verify FactorComputer.compute behavior with pathological inputs."""

    @pytest.fixture(autouse=True)
    def _mock_config(self):
        with patch('analysis_v2.core.config.FACTOR_CACHE_DIR', '/tmp/test_edge_case_pipeline_cache'):
            with patch('analysis_v2.core.config.LOOKBACK_DAYS', 50):
                yield

    def test_empty_factor_list(self):
        """BUG: FactorComputer with empty factor list — should return empty result, not crash."""
        from analysis_v2.daily_job.factor_computer import FactorComputer

        fc = FactorComputer(factor_names=[])
        mock_loader = MagicMock()
        mock_loader.has_data = True

        result = fc.compute('2025-04-01', ['000001.SZ'], data_loader=mock_loader)
        assert result is not None
        assert result.df.empty, "Empty factor list should produce empty result"

    def test_duplicate_symbols(self):
        """BUG: FactorComputer with duplicate symbols — should deduplicate or handle gracefully."""
        from analysis_v2.daily_job.factor_computer import FactorComputer

        fc = FactorComputer(factor_names=[])
        mock_loader = MagicMock()
        mock_loader.has_data = True

        result = fc.compute(
            '2025-04-01',
            ['000001.SZ', '000001.SZ', '000001.SZ'],
            data_loader=mock_loader,
        )
        assert result is not None
        if 'symbol' in result.df.columns and not result.df.empty:
            unique_symbols = result.df['symbol'].nunique()
            assert unique_symbols <= 1, \
                f"Deduplication failed: got {unique_symbols} unique symbols from triplicate input"


# =============================================================================
# Test 3: run_daily with invalid date formats
# =============================================================================

class TestRunDailyPathologicalDates:
    """Verify run_daily behavior with pathological date inputs."""

    @pytest.fixture(autouse=True)
    def _mock_config(self):
        with patch('analysis_v2.core.config.FACTOR_CACHE_DIR', '/tmp/test_edge_case_pipeline_cache'):
            with patch('analysis_v2.core.config.LOOKBACK_DAYS', 50):
                yield

    def test_invalid_date_format_slash(self):
        """BUG: run_daily with '2025/04/31' format — should validate and reject, not crash."""
        from analysis_v2.daily_job.runner import run_daily

        try:
            result = run_daily('2025/04/31', symbols=['000001.SZ'])
            if isinstance(result, dict):
                assert result.get('status') == 'error', \
                    f"Invalid date format should return error status, got: {result.get('status')}"
        except ValueError:
            pass
        except Exception as e:
            pytest.fail(
                f"run_daily crashed with {type(e).__name__} on invalid date format: {e}\n"
                "This is a bug — should validate date format at entry point"
            )

    def test_invalid_date_text(self):
        """BUG: run_daily with 'yesterday' as date."""
        from analysis_v2.daily_job.runner import run_daily

        try:
            result = run_daily('yesterday', symbols=['000001.SZ'])
            if isinstance(result, dict):
                assert result.get('status') == 'error', \
                    f"Text date should return error status, got: {result.get('status')}"
        except ValueError:
            pass
        except Exception as e:
            pytest.fail(
                f"run_daily crashed with {type(e).__name__} on text date 'yesterday': {e}"
            )

    def test_future_date(self):
        """BUG: run_daily with a future date — should not silently succeed or crash."""
        from analysis_v2.daily_job.runner import run_daily

        future = '2099-12-31'
        try:
            result = run_daily(future, symbols=['000001.SZ'])
            if isinstance(result, dict) and result.get('status') != 'error':
                df = result.get('df')
                if df is not None and isinstance(df, pd.DataFrame):
                    assert df.empty, \
                        f"Future date {future} returned non-empty result — potential data bug"
        except Exception as e:
            if 'no data' in str(e).lower() or 'empty' in str(e).lower():
                pass
            else:
                pytest.fail(
                    f"run_daily crashed unexpectedly with {type(e).__name__} on future date: {e}"
                )
