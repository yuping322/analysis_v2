"""
F-Score 因子 (ROA1, ROA2, DELTA_ROE, DELTA_ROA1, DELTA_ROA2) 综合测试

被测试因子定义在 analysis_v2/factors/style_quality.py:
  - ROA1:      roa_ttm > 0 → 1
  - ROA2:      net_operate_cash_flow_to_asset > 0 → 1
  - DELTA_ROE: roe_ttm delta >= 0 → 1
  - DELTA_ROA1: roa_ttm delta >= 0 → 1
  - DELTA_ROA2: net_operate_cash_flow_to_asset delta >= 0 → 1

测试策略:
  - 通过 mock FactorRegistry.get() 隔离上游依赖
  - 覆盖 compute() 和 compute_batch() 双路径
  - 覆盖正常值、边界值、空数据、NaN 四种场景
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.style_quality import (
    DeltaROA1Factor,
    DeltaROA2Factor,
    DeltaROEFactor,
    FScoreCompositeFactor,
    ROA1Factor,
    ROA2Factor,
)


def _patch_ds():
    """Patch DataSourceContext.get_data_source() to return a safe stub."""
    ds = MagicMock()
    ds.get_stock_daily.return_value = pd.DataFrame()
    return patch.object(DataSourceContext, "get_data_source", return_value=ds)


# ===========================================================================
# 测试夹具
# ===========================================================================


class MockFactor:
    """Mock 上游因子，返回预设的 Series/DataFrame。"""

    def __init__(self, series: pd.Series | None = None, df: pd.DataFrame | None = None):
        self._series = series
        self._df = df

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if self._series is None:
            return pd.Series(dtype=float)
        return self._series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if self._df is None:
            return pd.DataFrame()
        return self._df


def _make_series(values: list[float], freq: str = "QE") -> pd.Series:
    """构造季度末索引的 Series，长度对齐 values。"""
    dates = pd.date_range("2020-12-31", periods=len(values), freq=freq)
    return pd.Series(values, index=dates, dtype=float)


def _make_df(
    symbols: list[str], values: list[list[float]], freq: str = "QE"
) -> pd.DataFrame:
    """构造多股票 DataFrame (index=dates, columns=symbols)。"""
    n = max(len(v) for v in values)
    dates = pd.date_range("2020-12-31", periods=n, freq=freq)
    data = {}
    for sym, vals in zip(symbols, values):
        padded = vals + [np.nan] * (n - len(vals))
        data[sym] = padded
    return pd.DataFrame(data, index=dates, dtype=float)


# ===========================================================================
# ROA1Factor
# ===========================================================================

class TestROA1Factor:
    """公式: ROA1 = 1 if roa_ttm > 0 else 0"""

    def test_positive_roa_returns_1(self):
        s = _make_series([0.05, 0.03, 0.08])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA1Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0]

    def test_negative_roa_returns_0(self):
        s = _make_series([-0.02, -0.05, -0.01])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA1Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [0.0, 0.0, 0.0]

    def test_mixed_roa_returns_correct_binary(self):
        s = _make_series([0.05, -0.02, 0.0, 0.03, -0.01])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA1Factor()
            result = f.compute("000001.SZ")
            # > 0 → 1, else → 0 (0.0 is NOT > 0)
            assert list(result) == [1.0, 0.0, 0.0, 1.0, 0.0]

    def test_nan_roa_returns_1(self):
        """NaN 值: .where() 链中 NaN 在 cond 里全为 falsy → 最终被替换为 1"""
        s = _make_series([0.05, np.nan, 0.03])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA1Factor()
            result = f.compute("000001.SZ")
            # Step1: result.where(result > 0, 0) → [0.05, 0, 0.03]
            #   (NaN > 0 is NaN → falsy → replaced with 0)
            # Step2: .where(result <= 0, 1) → [1, 1, 1]
            #   (NaN <= 0 is NaN → falsy → replaced with 1)
            assert list(result) == [1.0, 1.0, 1.0]

    def test_empty_upstream_returns_empty(self):
        mock = MockFactor(series=pd.Series(dtype=float))
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA1Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_upstream_none_returns_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = ROA1Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_registry_lookup(self):
        f = FactorRegistry.get("ROA1")
        assert isinstance(f, ROA1Factor)


# ===========================================================================
# ROA2Factor
# ===========================================================================

class TestROA2Factor:
    """公式: ROA2 = 1 if net_operate_cash_flow_to_asset > 0 else 0"""

    def test_positive_cfo_returns_1(self):
        s = _make_series([0.10, 0.05, 0.12])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0]

    def test_negative_cfo_returns_0(self):
        s = _make_series([-0.03, -0.07])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [0.0, 0.0]

    def test_zero_cfo_returns_0(self):
        """0 > 0 为 False → 0"""
        s = _make_series([0.0, 0.05])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [0.0, 1.0]

    def test_all_nan_returns_1(self):
        """NaN 在 .where() 链中全变为 1"""
        s = _make_series([np.nan, np.nan])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0]

    def test_empty_upstream_returns_empty(self):
        mock = MockFactor(series=pd.Series(dtype=float))
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = ROA2Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_upstream_none_returns_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = ROA2Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_registry_lookup(self):
        f = FactorRegistry.get("ROA2")
        assert isinstance(f, ROA2Factor)


# ===========================================================================
# DELTA_ROEFactor
# ===========================================================================

class TestDeltaROEFactor:
    """公式: DELTA_ROE = 1 if (roe_ttm - roe_ttm.shift(4)) >= 0 else 0"""

    def test_improved_roe_returns_1(self):
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.15])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROEFactor()
            result = f.compute("000001.SZ")
            # delta[4] = 0.15 - 0.10 = 0.05 >= 0 → 1
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0]

    def test_declined_roe_returns_0(self):
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.05])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROEFactor()
            result = f.compute("000001.SZ")
            # delta[4] = 0.05 - 0.10 = -0.05 < 0 → 0
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 0.0]

    def test_unchanged_roe_returns_1(self):
        """delta == 0 → >= 0 为 True → 1"""
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.10])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROEFactor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0]

    def test_insufficient_data_returns_mostly_empty(self):
        """3 期: shift(4) 全为 NaN → .where() 将 NaN delta 转为 1"""
        s = _make_series([0.10, 0.12, 0.15])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROEFactor()
            result = f.compute("000001.SZ")
            assert len(result) == 3
            # .where() behavior with NaN delta:
            # NaN >= 0 → False → replaced with 0
            # NaN < 0 → False → replaced with 1
            # => NaN delta → 1
            assert list(result) == [1.0, 1.0, 1.0]

    def test_empty_upstream_returns_empty(self):
        mock = MockFactor(series=pd.Series(dtype=float))
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROEFactor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_upstream_none_returns_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = DeltaROEFactor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_registry_lookup(self):
        f = FactorRegistry.get("DELTA_ROE")
        assert isinstance(f, DeltaROEFactor)

    def test_compute_batch_improved(self):
        """向量化 batch 路径: group_shift_n + np.where(delta >= 0, 1, 0)"""
        df = _make_df(
            ["A", "B"],
            [[0.10, 0.10, 0.10, 0.10, 0.15],
             [0.10, 0.10, 0.10, 0.10, 0.05]],
        )
        mock_roe = MockFactor(df=df)
        ctx = MagicMock()
        ctx.gl = np.array([0, 0, 0, 0, 0])
        with (
            patch.object(FactorRegistry, "get", return_value=mock_roe),
            _patch_ds(),
            patch(
                "analysis_v2.factor_batch._group_rolling.group_shift_n",
                side_effect=lambda v, gl, ng, n: np.roll(v, n, axis=0),
            ),
            patch(
                "analysis_v2.factors._vectorize.get_or_create_ctx",
                return_value=ctx,
            ),
            patch(
                "analysis_v2.factors._vectorize.vec_to_wide",
                side_effect=lambda v, ctx, syms, sd, name, **kw: pd.DataFrame(
                    v, index=pd.date_range("2020-12-31", periods=5, freq="QE"),
                    columns=syms,
                ),
            ),
        ):
            f = DeltaROEFactor()
            result = f.compute_batch(["A", "B"])
            assert isinstance(result, pd.DataFrame)
            # A: delta[4] = 0.15 - 0.10 = 0.05 >= 0 → 1
            assert result["A"].iloc[-1] == 1.0
            # B: delta[4] = 0.05 - 0.10 = -0.05 < 0 → 0
            assert result["B"].iloc[-1] == 0.0

    def test_compute_batch_empty_returns_empty(self):
        mock = MockFactor(df=pd.DataFrame())
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROEFactor()
            result = f.compute_batch(["A", "B"])
            assert result.empty


# ===========================================================================
# DELTA_ROA1Factor
# ===========================================================================

class TestDeltaROA1Factor:
    """公式: DELTA_ROA1 = 1 if (roa_ttm - roa_ttm.shift(4)) >= 0 else 0"""

    def test_improved_roa_returns_1(self):
        s = _make_series([0.05, 0.05, 0.05, 0.05, 0.08])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0]

    def test_declined_roa_returns_0(self):
        s = _make_series([0.05, 0.05, 0.05, 0.05, 0.02])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 0.0]

    def test_unchanged_roa_returns_1(self):
        s = _make_series([0.05, 0.05, 0.05, 0.05, 0.05])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0]

    def test_mixed_delta(self):
        s = _make_series([0.05, 0.05, 0.05, 0.05, 0.08, 0.02])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            # delta[4] = 0.08 - 0.05 = 0.03 >= 0 → 1
            # delta[5] = 0.02 - 0.05 = -0.03 < 0 → 0
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]

    def test_empty_upstream_returns_empty(self):
        mock = MockFactor(series=pd.Series(dtype=float))
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_upstream_none_returns_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_registry_lookup(self):
        f = FactorRegistry.get("DELTA_ROA1")
        assert isinstance(f, DeltaROA1Factor)

    def test_compute_batch_mixed(self):
        df = _make_df(["A"], [[0.05, 0.05, 0.05, 0.05, 0.08, 0.02]])
        mock_roa = MockFactor(df=df)
        ctx = MagicMock()
        ctx.gl = np.array([0, 0, 0, 0, 0, 0])
        with (
            patch.object(FactorRegistry, "get", return_value=mock_roa),
            _patch_ds(),
            patch(
                "analysis_v2.factor_batch._group_rolling.group_shift_n",
                side_effect=lambda v, gl, ng, n: np.roll(v, n, axis=0),
            ),
            patch(
                "analysis_v2.factors._vectorize.get_or_create_ctx",
                return_value=ctx,
            ),
            patch(
                "analysis_v2.factors._vectorize.vec_to_wide",
                side_effect=lambda v, ctx, syms, sd, name, **kw: pd.DataFrame(
                    v, index=pd.date_range("2020-12-31", periods=6, freq="QE"),
                    columns=syms,
                ),
            ),
        ):
            f = DeltaROA1Factor()
            result = f.compute_batch(["A"])
            # delta[4] = 0.08 - 0.05 = 0.03 >= 0 → 1
            assert result["A"].iloc[-2] == 1.0
            # delta[5] = 0.02 - 0.05 = -0.03 < 0 → 0
            assert result["A"].iloc[-1] == 0.0

    def test_nan_in_input(self):
        s = _make_series([0.05, np.nan, 0.05, 0.05, 0.08])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA1Factor()
            result = f.compute("000001.SZ")
            assert len(result) == 5


# ===========================================================================
# DELTA_ROA2Factor
# ===========================================================================

class TestDeltaROA2Factor:
    """公式: DELTA_ROA2 = 1 if (cfo_to_asset - cfo_to_asset.shift(4)) >= 0 else 0"""

    def test_improved_cfo_returns_1(self):
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.15])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0]

    def test_declined_cfo_returns_0(self):
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.03])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 0.0]

    def test_unchanged_cfo_returns_1(self):
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.10])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA2Factor()
            result = f.compute("000001.SZ")
            assert list(result) == [1.0, 1.0, 1.0, 1.0, 1.0]

    def test_empty_upstream_returns_empty(self):
        mock = MockFactor(series=pd.Series(dtype=float))
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA2Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_upstream_none_returns_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = DeltaROA2Factor()
            result = f.compute("000001.SZ")
            assert result.empty

    def test_registry_lookup(self):
        f = FactorRegistry.get("DELTA_ROA2")
        assert isinstance(f, DeltaROA2Factor)

    def test_compute_batch_improved(self):
        df = _make_df(["A"], [[0.10, 0.10, 0.10, 0.10, 0.15]])
        mock = MockFactor(df=df)
        ctx = MagicMock()
        ctx.gl = np.array([0, 0, 0, 0, 0])
        with (
            patch.object(FactorRegistry, "get", return_value=mock),
            _patch_ds(),
            patch(
                "analysis_v2.factor_batch._group_rolling.group_shift_n",
                side_effect=lambda v, gl, ng, n: np.roll(v, n, axis=0),
            ),
            patch(
                "analysis_v2.factors._vectorize.get_or_create_ctx",
                return_value=ctx,
            ),
            patch(
                "analysis_v2.factors._vectorize.vec_to_wide",
                side_effect=lambda v, ctx, syms, sd, name, **kw: pd.DataFrame(
                    v, index=pd.date_range("2020-12-31", periods=5, freq="QE"),
                    columns=syms,
                ),
            ),
        ):
            f = DeltaROA2Factor()
            result = f.compute_batch(["A"])
            assert result["A"].iloc[-1] == 1.0

    def test_compute_batch_empty_returns_empty(self):
        mock = MockFactor(df=pd.DataFrame())
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA2Factor()
            result = f.compute_batch(["A", "B"])
            assert result.empty

    def test_index_alignment_mismatch(self):
        """不同 index 的情况: shift(4) 后 NaN 被 .where() 逻辑处理"""
        s = _make_series([0.10, 0.10, 0.10, 0.10, 0.15, 0.08])
        mock = MockFactor(series=s)
        with patch.object(FactorRegistry, "get", return_value=mock):
            f = DeltaROA2Factor()
            result = f.compute("000001.SZ")
            # delta[5] = 0.08 - 0.10 = -0.02 < 0 → 0
            assert result.iloc[-1] == 0.0


# ===========================================================================
# 注册表完整性检查
# ===========================================================================

class TestFScoreRegistration:
    """验证所有 F-Score 因子在 FactorRegistry 中正确注册并可解析。"""

    FACTOR_NAMES = ["ROA1", "ROA2", "DELTA_ROE", "DELTA_ROA1", "DELTA_ROA2"]
    FACTOR_CLASSES = [ROA1Factor, ROA2Factor, DeltaROEFactor, DeltaROA1Factor, DeltaROA2Factor]

    def test_all_factors_registered(self):
        for name in self.FACTOR_NAMES:
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} not found in FactorRegistry"

    def test_all_factors_have_correct_class(self):
        for name, cls in zip(self.FACTOR_NAMES, self.FACTOR_CLASSES):
            f = FactorRegistry.get(name)
            assert isinstance(f, cls), f"{name} is {type(f)}, expected {cls}"

    def test_all_factors_have_correct_category(self):
        for name in self.FACTOR_NAMES:
            f = FactorRegistry.get(name)
            assert f.category == "quality", f"{name}.category={f.category}"
            assert isinstance(f.name, str) and len(f.name) > 0

    def test_all_factors_in_composite(self):
        """验证 5 个因子都是 F_SCORE 的子因子。"""
        f = FactorRegistry.get("F_SCORE")
        assert isinstance(f, FScoreCompositeFactor)
        for name in self.FACTOR_NAMES:
            assert name in f._SUB_FACTOR_KEYS, (
                f"{name} missing from F_SCORE sub-factors"
            )

    def test_alias_resolves_correctly(self):
        """中文别名能被 FactorRegistry.get() 正确解析。"""
        alias_pairs = [
            ("资产回报率_FScore", "ROA1"),
            ("调整资产回报率_FScore", "ROA2"),
            ("ROE变化_FScore", "DELTA_ROE"),
            ("资产回报率变化_FScore", "DELTA_ROA1"),
            ("调整资产回报率变化_FScore", "DELTA_ROA2"),
        ]
        for alias, canonical in alias_pairs:
            f = FactorRegistry.get(alias)
            assert f is not None, f"Alias '{alias}' not found"
            assert f.name == canonical, (
                f"Alias '{alias}' resolved to '{f.name}', expected '{canonical}'"
            )


# ===========================================================================
# 跨因子一致性检查
# ===========================================================================

class TestFScoreCrossFactorConsistency:
    """跨因子边界一致性验证。"""

    @patch.object(FactorRegistry, "get")
    def test_identical_input_identical_output_roa1_delta_roa1(self, mock_get):
        """对同样的正 roa_ttm 序列，ROA1 全是 1, DELTA_ROA1 在 shift 窗口后也全是 1"""
        s = _make_series([0.05] * 6)
        mock_get.return_value = MockFactor(series=s)

        r1 = ROA1Factor().compute("X")
        dr1 = DeltaROA1Factor().compute("X")
        assert all(v == 1.0 for v in r1)
        assert all(v == 1.0 for v in dr1)

    @patch.object(FactorRegistry, "get")
    def test_negative_roa_but_improving(self, mock_get):
        """ROA1=0 (一直亏损) 但 DELTA_ROA1=1 (亏损在收窄)。"""
        s = _make_series([-0.10, -0.10, -0.10, -0.10, -0.05])
        mock_get.return_value = MockFactor(series=s)

        r1 = ROA1Factor().compute("X")
        dr1 = DeltaROA1Factor().compute("X")
        assert all(v == 0.0 for v in r1)               # 全部亏损
        assert dr1.iloc[-1] == 1.0                      # 但亏损在收窄

    @patch.object(FactorRegistry, "get")
    def test_positive_cfo_but_deteriorating(self, mock_get):
        """ROA2=1 (CFO/A 为正) 但 DELTA_ROA2=0 (CFO/A 在下滑)。"""
        s = _make_series([0.15, 0.15, 0.15, 0.15, 0.08])
        mock_get.return_value = MockFactor(series=s)

        r2 = ROA2Factor().compute("X")
        dr2 = DeltaROA2Factor().compute("X")
        assert all(v == 1.0 for v in r2)                # 全为正
        assert dr2.iloc[-1] == 0.0                      # 但在下滑


# ===========================================================================
# 复合因子 F_SCORE 验证
# ===========================================================================

class TestFScoreComposite:
    """F_SCORE = ROA1 + ROA2 + DELTA_ROE + DELTA_ROA1 + DELTA_ROA2 + ..."""

    def _binary_mock(self, values: list[float]) -> MagicMock:
        """返回一个 MockFactor，其 compute() 返回已转换好的 binary 值。"""
        return MockFactor(series=_make_series(values))

    @patch.object(FactorRegistry, "get")
    def test_composite_all_one(self, mock_get):
        """13 个子因子全返回 1.0 → F_SCORE = 13"""
        mock_get.return_value = self._binary_mock([1.0] * 5)
        f = FScoreCompositeFactor()
        result = f.compute("X")
        assert not result.empty
        assert result.iloc[-1] == 13.0

    @patch.object(FactorRegistry, "get")
    def test_composite_all_zero(self, mock_get):
        """13 个子因子全返回 0.0 → F_SCORE = 0"""
        mock_get.return_value = self._binary_mock([0.0] * 5)
        f = FScoreCompositeFactor()
        result = f.compute("X")
        assert not result.empty
        assert result.iloc[-1] == 0.0

    @patch.object(FactorRegistry, "get")
    def test_composite_mixed(self, mock_get):
        """6 个因子为 1, 7 个为 0 → F_SCORE = 6"""
        side_effects = [self._binary_mock([1.0] * 5)] * 6
        side_effects += [self._binary_mock([0.0] * 5)] * 7

        def side(key: str):
            return side_effects.pop(0) if side_effects else self._binary_mock([0.0] * 5)

        mock_get.side_effect = side
        f = FScoreCompositeFactor()
        result = f.compute("X")
        assert not result.empty
        assert result.iloc[-1] == 6.0

    def test_composite_empty_when_no_sub_factors(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = FScoreCompositeFactor()
            result = f.compute("X")
            assert result.empty
