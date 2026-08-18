"""Tests for _report_cmds fixes: deferred output dir, pool dir deferral, skip/fail count."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest


def _make_panel(n_dates=20, n_symbols=10, prefix="S", seed=42):
    """Helper: create random normal panel with DatetimeIndex."""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"{prefix}{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(
        np.random.randn(n_dates, n_symbols), index=dates, columns=symbols
    )


# ═══════════════════════════════════════════════════════════════════
# _compute_output_dir / _resolve_output_dir
# ═══════════════════════════════════════════════════════════════════


class TestComputeAndResolveOutputDir:
    """验证 #1: _compute_output_dir 不创建目录, _resolve_output_dir 创建目录。"""

    def test_compute_output_dir_does_not_create(self):
        from analysis_v2.cli_commands.factor._report_cmds import _compute_output_dir

        path = _compute_output_dir()
        assert not path.exists()

    def test_resolve_output_dir_creates(self):
        from analysis_v2.cli_commands.factor._report_cmds import _resolve_output_dir

        path = _resolve_output_dir()
        assert path.exists()
        path.rmdir()


# ═══════════════════════════════════════════════════════════════════
# _run_factors skip / fail counting
# ═══════════════════════════════════════════════════════════════════


class TestRunFactorsSkipCount:
    """验证 #3: _run_factors 的 skipped_count 统计。"""

    def _run(self, factor_data, close_panel, *, output_dir, **kw):
        from analysis_v2.cli_commands.factor._report_cmds import _run_factors

        return _run_factors(
            all_factor_data=factor_data,
            close_panel=close_panel,
            output_dir=output_dir,
            n_quantiles=kw.get("n_quantiles", 5),
            run_backtest=kw.get("run_backtest", False),
            run_trace=kw.get("run_trace", False),
            end=kw.get("end", "2024-12-31"),
            pool_name=kw.get("pool_name", None),
        )

    def test_skip_empty_dict(self, tmp_path, caplog):
        """空 dict → 0 skipped (无事可跳过)."""
        caplog.set_level(logging.WARNING)
        result = self._run({}, pd.DataFrame(), output_dir=tmp_path)
        assert result == []
        assert "skipped" not in caplog.text

    def test_skip_empty_dataframe(self, tmp_path, caplog):
        """空 DataFrame → 1 skipped."""
        caplog.set_level(logging.WARNING)
        result = self._run({"f1": pd.DataFrame()}, pd.DataFrame(), output_dir=tmp_path)
        assert result == []
        assert "1 factor(s) skipped" in caplog.text

    def test_skip_few_dates(self, tmp_path, caplog):
        """< 10 dates → 1 skipped."""
        caplog.set_level(logging.WARNING)
        factor = _make_panel(n_dates=5, n_symbols=10, seed=1)
        close = _make_panel(n_dates=5, n_symbols=10, seed=2)
        result = self._run({"f1": factor}, close, output_dir=tmp_path)
        assert result == []
        assert "1 factor(s) skipped" in caplog.text

    def test_skip_few_stocks(self, tmp_path, caplog):
        """< 5 stocks → 1 skipped."""
        caplog.set_level(logging.WARNING)
        factor = _make_panel(n_dates=20, n_symbols=3, seed=1)
        close = _make_panel(n_dates=20, n_symbols=3, seed=2)
        result = self._run({"f1": factor}, close, output_dir=tmp_path)
        assert result == []
        assert "1 factor(s) skipped" in caplog.text

    def test_skip_alignment_failure(self, tmp_path, caplog):
        """factor 和 close 无重叠列 → align_panels 失败 → 1 skipped."""
        caplog.set_level(logging.WARNING)
        factor = _make_panel(n_dates=20, n_symbols=10, prefix="F", seed=1)
        close = _make_panel(n_dates=20, n_symbols=10, prefix="S", seed=2)
        result = self._run({"f1": factor}, close, output_dir=tmp_path)
        assert result == []
        assert "1 factor(s) skipped" in caplog.text

    def test_multiple_skips_counted(self, tmp_path, caplog):
        """多个跳过因子应累加计数."""
        caplog.set_level(logging.WARNING)
        result = self._run(
            {"f1": pd.DataFrame(), "f2": pd.DataFrame()},
            pd.DataFrame(),
            output_dir=tmp_path,
        )
        assert result == []
        assert "2 factor(s) skipped" in caplog.text

    def test_mixed_skip_and_success(self, tmp_path, caplog):
        """混合: 一个跳过, 一个成功（无skip日志）."""
        caplog.set_level(logging.WARNING)
        # Good factor: 足够数据且列与 close 对齐
        symbols = [f"S{i:04d}" for i in range(10)]
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        np.random.seed(42)
        good = pd.DataFrame(np.random.randn(20, 10), index=dates, columns=symbols)
        close = pd.DataFrame(np.random.randn(20, 10), index=dates, columns=symbols)
        bad = pd.DataFrame()

        result = self._run({"good": good, "bad": bad}, close, output_dir=tmp_path)

        assert "1 factor(s) skipped" in caplog.text
        assert len(result) == 1
        assert result[0]["pool"] == "all"
        assert result[0]["factor_name"] == "good"


class TestRunFactorsFailCount:
    """验证 #3: _run_factors 的 failed_count 统计。"""

    def _run(self, factor_data, close_panel, *, output_dir, **kw):
        from analysis_v2.cli_commands.factor._report_cmds import _run_factors

        return _run_factors(
            all_factor_data=factor_data,
            close_panel=close_panel,
            output_dir=output_dir,
            n_quantiles=kw.get("n_quantiles", 5),
            run_backtest=kw.get("run_backtest", False),
            run_trace=kw.get("run_trace", False),
            end=kw.get("end", "2024-12-31"),
            pool_name=kw.get("pool_name", None),
        )

    def test_failure_during_eval(self, tmp_path, caplog, monkeypatch):
        """让 FactorReport.run 抛异常 → 1 failed."""
        caplog.set_level(logging.ERROR)

        import analysis_v2.evaluation.reporting.factor_report as fr_mod

        def failing_run(self, **kw):
            msg = "mock failure"
            raise RuntimeError(msg)

        monkeypatch.setattr(fr_mod.FactorReport, "run", failing_run)

        factor = _make_panel(n_dates=20, n_symbols=10, seed=1)
        close = _make_panel(n_dates=20, n_symbols=10, seed=2)

        result = self._run({"f1": factor}, close, output_dir=tmp_path)

        assert result == []
        assert "1 factor(s) failed" in caplog.text


# ═══════════════════════════════════════════════════════════════════
# _run_with_pools 目录延迟创建
# ═══════════════════════════════════════════════════════════════════


class TestRunWithPoolsDirCreation:
    """验证 #2: pool_dir.mkdir 只有在股票数>=10后才执行。"""

    def _cmds(self):
        import sys

        from analysis_v2.cli_commands.factor._report_cmds import _run_with_pools

        return sys.modules["analysis_v2.cli_commands.factor._report_cmds"]

    def test_pool_skipped_no_dir(self, tmp_path, monkeypatch):
        """不足10只股票 → pool子目录不创建."""
        _cmds = self._cmds()
        from analysis_v2.cli_commands.factor._report_cmds import _run_with_pools

        monkeypatch.setattr(
            _cmds, "get_stock_pool", lambda _name, _date: ["000001.SZ", "000002.SZ"]
        )
        factor = _make_panel(n_dates=20, n_symbols=10, seed=1)
        close = _make_panel(n_dates=20, n_symbols=10, seed=2)

        _run_with_pools(
            all_factor_data={"f1": factor},
            close_panel=close,
            pool_names=["TEST_POOL"],
            output_dir=tmp_path,
            n_quantiles=5,
            run_backtest=False,
            run_trace=False,
            end="2024-12-31",
        )
        assert not (tmp_path / "test_pool").exists()

    def test_pool_valid_creates_dir(self, tmp_path, monkeypatch):
        """足够股票 → pool子目录创建."""
        _cmds = self._cmds()
        from analysis_v2.cli_commands.factor._report_cmds import _run_with_pools

        n = 10
        pool_symbols = [f"S{i:04d}" for i in range(n)]
        monkeypatch.setattr(_cmds, "get_stock_pool", lambda _name, _date: pool_symbols)
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        np.random.seed(42)
        close = pd.DataFrame(np.random.randn(20, n), index=dates, columns=pool_symbols)

        # factor data 与 close 列对齐
        np.random.seed(1)
        factor = pd.DataFrame(np.random.randn(20, n), index=dates, columns=pool_symbols)

        _run_with_pools(
            all_factor_data={"f1": factor},
            close_panel=close,
            pool_names=["TEST_POOL"],
            output_dir=tmp_path,
            n_quantiles=5,
            run_backtest=False,
            run_trace=False,
            end="2024-12-31",
        )
        pool_dir = tmp_path / "test_pool"
        assert pool_dir.exists()

    def test_partial_skip_partial_create(self, tmp_path, monkeypatch):
        """多个pool: 不足的跳过、足够的创建."""
        _cmds = self._cmds()
        from analysis_v2.cli_commands.factor._report_cmds import _run_with_pools

        def mock_pool(name, _date):
            if name == "BIG":
                return [f"S{i:04d}" for i in range(10)]
            return ["000001.SZ"]

        monkeypatch.setattr(_cmds, "get_stock_pool", mock_pool)
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        np.random.seed(42)
        symbols = [f"S{i:04d}" for i in range(10)]
        close = pd.DataFrame(np.random.randn(20, 10), index=dates, columns=symbols)
        np.random.seed(1)
        factor = pd.DataFrame(np.random.randn(20, 10), index=dates, columns=symbols)

        _run_with_pools(
            all_factor_data={"f1": factor},
            close_panel=close,
            pool_names=["SMALL", "BIG"],
            output_dir=tmp_path,
            n_quantiles=5,
            run_backtest=False,
            run_trace=False,
            end="2024-12-31",
        )
        assert not (tmp_path / "small").exists()
        assert (tmp_path / "big").exists()
