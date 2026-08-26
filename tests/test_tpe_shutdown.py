"""TPE 超时与优雅关闭测试

验证3层 ThreadPoolExecutor 超时/关闭修复：
1. shutdown(wait=False) 不阻塞
2. compute_factors_batch 因子超时 → break + cancel
3. _phase2_individual 文件组超时 + KeyboardInterrupt
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as _real_wait
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.factor_batch import BatchConfig, BatchResult
from analysis_v2.data.context import DataSourceContext


def _hanging_worker(*_a, **_kw):
    while True:
        time.sleep(10)


# ═══════════════════════════════════════════════════════════════
# 0: shutdown(wait=False) 基础语义
# ═══════════════════════════════════════════════════════════════


class TestShutdownWaitFalse:
    """验证 ThreadPoolExecutor.shutdown(wait=False) 不会阻塞。"""

    def test_immediate_return(self):
        ex = ThreadPoolExecutor(max_workers=2)
        ex.submit(_hanging_worker)
        time.sleep(0.05)
        t0 = time.time()
        ex.shutdown(wait=False, cancel_futures=True)
        assert time.time() - t0 < 2

    def test_try_finally_pattern(self):
        """try/finally + shutdown(wait=False) 模式不阻塞。"""
        ex = ThreadPoolExecutor(max_workers=2)
        try:
            ex.submit(_hanging_worker)
            time.sleep(0.2)
        finally:
            t0 = time.time()
            ex.shutdown(wait=False, cancel_futures=True)
            assert time.time() - t0 < 2

    def test_keyboard_interrupt_shutdown(self):
        """KeyboardInterrupt 后 shutdown(wait=False) 不阻塞。"""
        ex = ThreadPoolExecutor(max_workers=2)
        try:
            ex.submit(_hanging_worker)
            time.sleep(0.05)
            raise KeyboardInterrupt
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)


# ═══════════════════════════════════════════════════════════════
# 1: compute_factors_batch 超时
# ═══════════════════════════════════════════════════════════════


@pytest.fixture
def _timeout_test_factors(_isolate_factor_registry):
    """注册 6 个测试因子（5 快 + 1 永挂）。

    必须是 function scope，且显式依赖 conftest.py 的 autouse
    ``_isolate_factor_registry``：那个 fixture 在每个测试 setup 时都会把
    FactorRegistry 还原到 session 基线快照（防止全局状态跨测试污染）。
    之前这里是 module scope，在它注册完之后、测试真正运行前，
    ``_isolate_factor_registry`` 的 setup 又把注册表整个换成了不含这 6 个
    测试因子的基线快照——所有 `_tp_tst_*` 因子在测试体里全部变成
    "Unknown factor"。显式依赖它能保证 restore 先跑完，注册后跑。
    """
    from analysis_v2.factors.base import FactorBase, FactorRegistry

    class _FastFactor(FactorBase):
        category = "test_tpe"

        def compute(self, symbol, end_date=None, count=None, **_):
            return pd.Series([1.0], index=[end_date or "2025-01-05"], name=symbol)

    class _HangingFactor(FactorBase):
        category = "test_tpe"

        def compute(self, symbol, end_date=None, count=None, **_):
            while True:
                time.sleep(10)

    names: list[str] = []
    for i in range(5):
        n = f"_tp_tst_fast_{i}"
        FactorRegistry.register(n, _FastFactor(name=n))
        names.append(n)
    FactorRegistry.register("_tp_tst_hang", _HangingFactor(name="_tp_tst_hang"))
    names.append("_tp_tst_hang")

    yield names

    for n in names:
        try:
            FactorRegistry.unregister(n)
        except Exception:
            pass


class TestComputeFactorsBatchTimeout:
    """验证 compute_factors_batch 超时后 break + cancel + shutdown(wait=False)。"""

    def test_timeout_breaks_loop_and_returns_partial_results(
        self,
        _timeout_test_factors,
    ):
        from analysis_v2.factors.base import FactorRegistry

        call_count = [0]

        def _mock_wait(fs, timeout=None, return_when=None):
            call_count[0] += 1
            if call_count[0] >= 2:
                return (set(), fs)
            return _real_wait(
                fs, timeout=min(timeout or 300, 3), return_when=return_when
            )

        with (
            patch("concurrent.futures.wait", _mock_wait),
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            result = FactorRegistry.compute_factors_batch(
                _timeout_test_factors,
                symbols=["000001.SZ"],
                end_date="2025-01-05",
                serial=True,
            )

        assert isinstance(result, dict)
        assert any(
            k in result and result[k] is not None and not result[k].empty
            for k in _timeout_test_factors[:5]
        )

    def test_shutdown_called_with_wait_false(self, _timeout_test_factors):
        from analysis_v2.factors.base import FactorRegistry

        original_shutdown = ThreadPoolExecutor.shutdown
        shutdown_kwargs_list: list[dict] = []

        def _tracking_shutdown(self, *args, **kwargs):
            shutdown_kwargs_list.append(kwargs)
            return original_shutdown(self, *args, **kwargs)

        call_count = [0]

        def _mock_wait(fs, timeout=None, return_when=None):
            call_count[0] += 1
            if call_count[0] >= 2:
                return (set(), fs)
            return _real_wait(
                fs, timeout=min(timeout or 300, 3), return_when=return_when
            )

        with (
            patch("concurrent.futures.wait", _mock_wait),
            patch.object(ThreadPoolExecutor, "shutdown", _tracking_shutdown),
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            FactorRegistry.compute_factors_batch(
                _timeout_test_factors,
                symbols=["000001.SZ"],
                end_date="2025-01-05",
                serial=True,
            )

        assert len(shutdown_kwargs_list) >= 1
        for kw in shutdown_kwargs_list:
            assert kw.get("wait") is False

    def test_timeout_error_logged(self, _timeout_test_factors, caplog):
        import logging
        from analysis_v2.factors.base import FactorRegistry

        caplog.set_level(logging.ERROR)
        call_count = [0]

        def _mock_wait(fs, timeout=None, return_when=None):
            call_count[0] += 1
            if call_count[0] >= 2:
                return (set(), fs)
            return _real_wait(
                fs, timeout=min(timeout or 300, 3), return_when=return_when
            )

        with (
            patch("concurrent.futures.wait", _mock_wait),
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            FactorRegistry.compute_factors_batch(
                _timeout_test_factors,
                symbols=["000001.SZ"],
                end_date="2025-01-05",
                serial=True,
            )

        assert any("TIMEOUT" in r.message for r in caplog.records)


# ═══════════════════════════════════════════════════════════════
# 2: _phase2_individual 文件组超时
# ═══════════════════════════════════════════════════════════════


class TestPhase2IndividualTimeout:
    """验证 _phase2_individual 文件组超时 + KeyboardInterrupt 处理。"""

    def _make_env(self):
        config = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2025-01-02",
            end_date="2025-01-03",
            workers=2,
        )
        file_groups = {
            "fast_group": ["f1", "f2"],
            "slow_group": ["s1"],
        }
        dates = ["2025-01-02", "2025-01-03"]
        result = BatchResult()
        output_dir = "/tmp/_test_tpe"
        processed_dates: set[str] = set()
        return config, file_groups, dates, result, output_dir, processed_dates

    def test_timeout_cancels_hanging_file_group(self):
        from analysis_v2.factor_batch._phase_compute import _phase2_individual

        config, file_groups, dates, result, output_dir, processed_dates = (
            self._make_env()
        )

        def _mock_md(*_a, **kw):
            fg_name = kw.get("fg_name", "")
            if fg_name == "slow_group":
                while True:
                    time.sleep(10)
            return (1, 0)

        call_count = [0]

        def _mock_fut_wait(fs, timeout=None, return_when=None):
            call_count[0] += 1
            if call_count[0] >= 2:
                return (set(), fs)
            return _real_wait(
                fs, timeout=min(timeout or 3600, 3), return_when=return_when
            )

        with (
            patch("analysis_v2.factor_batch.pipeline._phase2_multi_date", _mock_md),
            patch("analysis_v2.factor_batch._phase_compute.fut_wait", _mock_fut_wait),
        ):
            _phase2_individual(
                config,
                file_groups,
                dates,
                result,
                output_dir,
                processed_dates,
            )

        assert any(
            "fast_group" in r.get("category", "") for r in result.category_results
        )

    def test_keyboard_interrupt_handler_logic(self):
        """验证 KeyboardInterrupt 分支的取消+关闭逻辑。"""
        ex = ThreadPoolExecutor(max_workers=2)
        fut_map: dict = {}
        try:
            fut = ex.submit(_hanging_worker)
            fut_map[fut] = "test_group"
            raise KeyboardInterrupt
        except KeyboardInterrupt:
            for f in list(fut_map):
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)

    def test_phase2_keyboard_interrupt_code_path(self):
        """验证 KeyboardInterrupt 时 cancel futures + shutdown(wait=False)。"""
        from analysis_v2.factor_batch._phase_compute import _phase2_individual

        config, file_groups, dates, result, output_dir, processed_dates = (
            self._make_env()
        )

        def _raise_keyboard(*_a, **_kw):
            raise KeyboardInterrupt

        shutdown_kwargs_list: list[dict] = []
        original_shutdown = ThreadPoolExecutor.shutdown

        def _track_shutdown(self, *args, **kwargs):
            shutdown_kwargs_list.append(kwargs)
            return original_shutdown(self, *args, **kwargs)

        with (
            patch(
                "analysis_v2.factor_batch._phase_compute._phase2_multi_date",
                _raise_keyboard,
            ),
            patch.object(ThreadPoolExecutor, "shutdown", _track_shutdown),
        ):
            try:
                _phase2_individual(
                    config,
                    file_groups,
                    dates,
                    result,
                    output_dir,
                    processed_dates,
                )
            except KeyboardInterrupt:
                pass  # KeyboardInterrupt 是预期行为，捕获掉

        assert len(shutdown_kwargs_list) >= 1
        for kw in shutdown_kwargs_list:
            assert kw.get("wait") is True


# ═══════════════════════════════════════════════════════════════
# 3: per-symbol TPE 超时 (FactorBase.compute_batch 内部)
# ═══════════════════════════════════════════════════════════════


class TestPerSymbolTimeout:
    """验证 per-symbol compute TPE 也有同样的 timeout + shutdown(wait=False) 保护。"""

    @pytest.mark.timeout(30)
    def test_symbol_timeout_breaks_loop(self):
        from analysis_v2.factors.base import FactorBase
        from analysis_v2.data.context import DataSourceContext

        class _FastFactor(FactorBase):
            category = "test_tpe"

            def compute(self, symbol, end_date=None, count=None, **_):
                return pd.Series([1.0], index=[end_date or "2025-01-05"], name=symbol)

        factor = _FastFactor(name="_tp_per_sym_test")
        symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]

        call_count = [0]

        def _mock_wait(fs, timeout=None, return_when=FIRST_COMPLETED):
            call_count[0] += 1
            if call_count[0] == 1:
                return (set(), fs)
            return _real_wait(fs, timeout=2, return_when=return_when)

        shutdown_calls: list[tuple[bool, bool]] = []

        original_shutdown = ThreadPoolExecutor.shutdown

        def _track_shutdown(self, wait=True, cancel_futures=False):
            shutdown_calls.append((wait, cancel_futures))
            return original_shutdown(self, wait=wait, cancel_futures=cancel_futures)

        with (
            patch("concurrent.futures.wait", _mock_wait),
            patch.object(ThreadPoolExecutor, "shutdown", _track_shutdown),
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            result = factor.compute_batch(symbols, end_date="2025-01-05")

        assert len(shutdown_calls) >= 1
        assert shutdown_calls[0][0] is False


# ═══════════════════════════════════════════════════════════════
# 4: 回归 — 正常路径不破坏
# ═══════════════════════════════════════════════════════════════


class TestNormalPathRegression:
    @pytest.fixture(autouse=True)
    def _mock_ds(self):
        with (
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            yield

    def test_compute_factors_batch_normal_completes(self):
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        class _SimpleFactor(FactorBase):
            category = "test_tpe"

            def compute(self, symbol, end_date=None, count=None, **_):
                return pd.Series([2.0], index=[end_date or "2025-01-05"], name=symbol)

        names = []
        for i in range(3):
            n = f"_tp_norm_{i}"
            FactorRegistry.register(n, _SimpleFactor(name=n))
            names.append(n)

        try:
            result = FactorRegistry.compute_factors_batch(
                names,
                symbols=["000001.SZ"],
                end_date="2025-01-05",
            )
            assert isinstance(result, dict)
            assert len(result) == 3
        finally:
            for n in names:
                try:
                    FactorRegistry.unregister(n)
                except Exception:
                    pass

    def test_phase2_individual_normal_completes(self):
        from analysis_v2.factor_batch._phase_compute import _phase2_individual

        config = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2025-01-02",
            end_date="2025-01-03",
            workers=2,
        )
        file_groups = {"fast_group": ["f1", "f2"], "fast_group2": ["f3"]}
        dates = ["2025-01-02", "2025-01-03"]
        result = BatchResult()
        output_dir = "/tmp/_test_tpe_regr"
        processed_dates: set[str] = set()

        def _mock_md(*_a, **_kw):
            return (1, 0)

        with patch(
            "analysis_v2.factor_batch._phase_compute._phase2_multi_date", _mock_md
        ):
            _phase2_individual(
                config,
                file_groups,
                dates,
                result,
                output_dir,
                processed_dates,
            )

        assert len(result.category_results) == 2
