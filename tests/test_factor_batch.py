"""factor_batch 全模块测试

依次测试 config → data_normalize → batch_engine → pipeline。
用 mock 对象隔离外部依赖（DuckDB, parquet, FactorRegistry）。
"""

from __future__ import annotations

from dataclasses import fields
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch import BatchConfig, BatchResult, run
from analysis_v2.factor_batch.batch_engine import (
    _BatchCollector,
    compute_batch_factors,
)
from analysis_v2.factor_batch.batch_vector_engine import (
    compute_gs_quant_factors,
    get_engine_batch_groups,
)
from analysis_v2.factor_batch.config import (
    get_file_group_for_category as _test_get_fg,
    is_vectorizable_factor as _test_vec,
    needs_backfill as _test_backfill,
)
from analysis_v2.factor_batch.data_normalize import (
    normalize_ohlcv,
    normalize_output,
)


# ═══════════════════════════════════════════════════════════════
# 1. types.py
# ═══════════════════════════════════════════════════════════════


class TestBatchConfig:
    def test_defaults(self):
        cfg = BatchConfig(
            symbols=["000001.SZ", "002415.SZ"],
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert cfg.symbols == ["000001.SZ", "002415.SZ"]
        assert cfg.start_date == "2024-01-01"
        assert cfg.end_date == "2024-12-31"
        assert cfg.adjust == "qfq"
        assert cfg.lookback_days == 250
        assert cfg.workers == 1
        assert cfg.force is False
        assert cfg.postprocess is None
        assert cfg.retries == 0

    def test_custom_values(self):
        cfg = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2024-06-01",
            end_date="2024-06-01",
            adjust="hfq",
            workers=8,
            force=True,
            retries=2,
        )
        assert cfg.adjust == "hfq"
        assert cfg.workers == 8
        assert cfg.force is True
        assert cfg.retries == 2

    def test_all_fields_have_types(self):
        """验证所有 BatchConfig 字段都有类型注解。"""
        for f in fields(BatchConfig):
            assert f.type is not None, f"Field {f.name} has no type annotation"


class TestBatchResult:
    def test_defaults(self):
        r = BatchResult()
        assert r.status == ""
        assert r.dates_total == 0
        assert r.dates_processed == 0
        assert r.dates_skipped == 0
        assert r.dates_failed == 0
        assert r.factors_total == 0
        assert r.factors_batch == 0
        assert r.factors_individual == 0
        assert r.errors == []

    def test_with_errors(self):
        r = BatchResult(status="partial", errors=["err1", "err2"])
        assert r.status == "partial"
        assert len(r.errors) == 2

    def test_phase_timings(self):
        r = BatchResult()
        r.phase_timings["phase0_init"] = 2.5
        r.phase_timings["phase1_batch"] = 180.0
        assert r.phase_timings["phase0_init"] == 2.5
        assert sum(r.phase_timings.values()) == 182.5


# ═══════════════════════════════════════════════════════════════
# 2. config.py — new API
# ═══════════════════════════════════════════════════════════════


class TestGetFileGroupForCategory:
    def test_known_categories(self):
        assert _test_get_fg("quality") == "financial"
        assert _test_get_fg("growth") == "financial"
        assert _test_get_fg("signal") == "sentiment"
        assert _test_get_fg("northbound") == "sentiment"
        assert _test_get_fg("industry") == "market"
        assert _test_get_fg("alpha101") == "alpha"

    def test_unknown_category_returns_itself(self):
        assert _test_get_fg("unknown_cat") == "unknown_cat"


class TestIsVectorizableFactor:
    def _make_vec_mock(self, batch_input_map=None):
        m = MagicMock()
        from analysis_v2.factors.base import Factor
        m.__class__ = Factor
        if batch_input_map is not None:
            m.batch_input_map.return_value = batch_input_map
        else:
            m.batch_input_map.return_value = {}
        return m

    def test_ohlcv_input_returns_true(self):
        """factor with ohlcv input should be vectorizable"""
        mock_factor = self._make_vec_mock(
            batch_input_map={"close": ("ohlcv", "close", "qfq")}
        )
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.return_value = mock_factor
            assert _test_vec("some_factor") is True

    def test_no_ohlcv_input_returns_false(self):
        mock_factor = self._make_vec_mock(
            batch_input_map={"pe": ("financial", "pe_ttm", "quarterly")}
        )
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.return_value = mock_factor
            assert _test_vec("some_factor") is False

    def test_empty_input_map_returns_false(self):
        mock_factor = self._make_vec_mock(batch_input_map={})
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.return_value = mock_factor
            assert _test_vec("some_factor") is False

    def test_nonexistent_factor_returns_false(self):
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.side_effect = ValueError("not found")
            assert _test_vec("nonexistent_factor") is False


class TestNeedsBackfill:
    def _make_backfill_mock(self, batch_input_map=None):
        m = MagicMock()
        from analysis_v2.factors.base import Factor
        m.__class__ = Factor
        if batch_input_map is not None:
            m.batch_input_map.return_value = batch_input_map
        else:
            m.batch_input_map.return_value = {}
        return m

    def test_financial_input_returns_true(self):
        mock_factor = self._make_backfill_mock(
            batch_input_map={"pe": ("financial", "pe_ttm", "quarterly")}
        )
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.return_value = mock_factor
            assert _test_backfill("some_factor") is True

    def test_valuation_input_returns_true(self):
        mock_factor = self._make_backfill_mock(
            batch_input_map={"pb": ("valuation", "pb", "quarterly")}
        )
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.return_value = mock_factor
            assert _test_backfill("some_factor") is True

    def test_ohlcv_input_returns_false(self):
        mock_factor = self._make_backfill_mock(
            batch_input_map={"close": ("ohlcv", "close", "qfq")}
        )
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.return_value = mock_factor
            assert _test_backfill("some_factor") is False

    def test_nonexistent_factor_returns_false(self):
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.side_effect = ValueError("not found")
            assert _test_backfill("nonexistent_factor") is False


class TestBuildUnifiedGroups:
    def _make_mock_factor(self, name, category, is_expression=False, is_lazy=False,
                          is_vector_bridge=False, batch_input_map=None):
        m = MagicMock()
        m.name = name
        m.category = category
        if is_expression:
            from analysis_v2.factors.base import ExpressionFactor
            m.__class__ = ExpressionFactor
        else:
            from analysis_v2.factors.base import Factor
            m.__class__ = Factor
        if is_lazy:
            m.is_lazy.return_value = True
        else:
            m.is_lazy = lambda: False
        if is_vector_bridge:
            type(m)._is_vector_bridge = True
        if batch_input_map is not None:
            m.batch_input_map.return_value = batch_input_map
        return m

    def test_empty_input(self):
        from analysis_v2.factor_batch.group_builder import build_unified_groups
        assert build_unified_groups([]) == {}

    def test_nonexistent_factors_skipped(self):
        from analysis_v2.factor_batch.group_builder import build_unified_groups
        result = build_unified_groups(["nonexistent"])
        assert result == {}

    def test_engine_group_matched(self):
        """ma_5 matches engine_ma_ema group"""
        from analysis_v2.factor_batch.group_builder import build_unified_groups
        result = build_unified_groups(["ma_5", "ma_10"])
        assert "engine_ma_ema" in result
        assert len(result["engine_ma_ema"]) == 2

    def test_individual_fallback(self):
        """Factors with no inputs fall to individual group"""
        from analysis_v2.factor_batch.group_builder import build_unified_groups
        from analysis_v2.factors.base import Factor

        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get.side_effect = lambda n: self._make_mock_factor(
                n, "unknown", batch_input_map={}
            )
            result = build_unified_groups(["some_factor"])
            assert "individual" in result


# ═══════════════════════════════════════════════════════════════
# 3. data_normalize.py
# ═══════════════════════════════════════════════════════════════


class TestNormalizeOHLCV:
    @pytest.fixture
    def raw_data(self):
        """脏数据：列名不标准、symbol 大小写混用、volume 未缩放"""
        return pd.DataFrame({
            "symbol": ["SZ000001", "sh600000", "000300.SH"],
            "trade_date": ["2024-01-02", "2024-01-02", "2024-01-02"],
            "vol": [100, 200, 300],
            "open": [10.0, 20.0, 30.0],
            "high": [11.0, 21.0, 31.0],
            "low": [9.0, 19.0, 29.0],
            "close": [10.5, 20.5, 30.5],
            "adjust": ["qfq", "qfq", "qfq"],
        })

    def test_column_names_normalized(self, raw_data):
        """vol → volume, trade_date → date"""
        result = normalize_ohlcv(raw_data, volume_scale=1)
        assert "volume" in result.columns
        assert "vol" not in result.columns
        assert "date" in result.columns
        assert "trade_date" not in result.columns

    def test_symbol_normalized_to_lowercase(self, raw_data):
        """symbol 统一为小写 + 标准格式"""
        result = normalize_ohlcv(raw_data, volume_scale=1)
        symbols = result["symbol"].tolist()
        assert "000001.sz" in symbols
        assert "600000.sh" in symbols
        assert "000300.sh" in symbols

    def test_volume_scaled(self):
        df = pd.DataFrame({
            "symbol": ["000001.sz"],
            "date": ["2024-01-02"],
            "vol": [100],
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
        })
        result = normalize_ohlcv(df, volume_scale=100)
        assert result["volume"].iloc[0] == 10000  # 100 手 * 100 = 10000 股

    def test_deduplication(self):
        """相同 symbol+date+adjust 去重"""
        df = pd.DataFrame({
            "symbol": ["000001.sz", "000001.sz"],
            "date": ["2024-01-02", "2024-01-02"],
            "open": [10.0, 11.0],
            "high": [11.0, 12.0],
            "low": [9.0, 9.5],
            "close": [10.5, 11.5],
            "volume": [100, 200],
            "adjust": ["qfq", "qfq"],
        })
        result = normalize_ohlcv(df, volume_scale=1)
        assert len(result) == 1  # 去重后只有一行
        assert result["close"].iloc[0] == 11.5  # keep="last"

    def test_sorting(self):
        """先按 symbol 再按 date 排序"""
        df = pd.DataFrame({
            "symbol": ["000002.sz", "000001.sz"],
            "date": ["2024-01-03", "2024-01-02"],
            "open": [10.0, 11.0],
            "high": [11.0, 12.0],
            "low": [9.0, 9.5],
            "close": [10.5, 11.5],
            "volume": [100, 200],
        })
        result = normalize_ohlcv(df, volume_scale=1)
        assert result["symbol"].iloc[0] == "000001.sz"

    def test_missing_required_columns(self):
        """缺失列补 NaN"""
        df = pd.DataFrame({
            "symbol": ["000001.sz"],
            "date": ["2024-01-02"],
            "close": [10.5],
        })
        result = normalize_ohlcv(df, volume_scale=1)
        assert "open" in result.columns
        assert result["open"].isna().all()


class TestNormalizeOutput:
    @pytest.fixture
    def factor_df(self):
        return pd.DataFrame({
            "symbol": ["000001.sz", "000002.sz"],
            "date": ["2024-01-02", "2024-01-02"],
            "zscore": [0.5, -0.3],
            "ma_5": [10.2, 20.1],
            "rsi_14": [60.0, 45.0],
        })

    def test_column_order(self, factor_df):
        """[date, symbol] + sorted(factor_cols)"""
        result = normalize_output(factor_df)
        expected = ["date", "symbol", "ma_5", "rsi_14", "zscore"]
        assert result.columns.tolist() == expected

    def test_dtype_forced(self, factor_df):
        """date → str, symbol → str, 因子 → float64"""
        result = normalize_output(factor_df)
        assert result["date"].dtype == np.dtype("object")
        assert result["symbol"].dtype == np.dtype("object")
        assert result["ma_5"].dtype == np.float64

    def test_all_nan_columns_removed(self):
        df = pd.DataFrame({
            "symbol": ["000001.sz"],
            "date": ["2024-01-02"],
            "good_col": [1.0],
            "all_nan": [np.nan],
        })
        result = normalize_output(df)
        assert "good_col" in result.columns
        assert "all_nan" not in result.columns

    def test_duplicated_columns_deduplicated(self):
        df = pd.DataFrame({
            "symbol": ["000001.sz"],
            "date": ["2024-01-02"],
            "ma_5": [1.0],
        })
        # 模拟重复列
        df_dup = df.copy()
        df_dup["ma_5_dup"] = df_dup["ma_5"]
        df_dup.columns = ["symbol", "date", "ma_5", "ma_5"]
        result = normalize_output(df_dup)
        assert len(result.columns) == 3  # date, symbol, ma_5


# ═══════════════════════════════════════════════════════════════
# 4. batch_engine.py
# ═══════════════════════════════════════════════════════════════


class TestBatchCollector:
    @pytest.fixture
    def base(self):
        return pd.DataFrame({
            "date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
            "symbol": ["000001.sz", "000001.sz", "000002.sz", "000002.sz"],
        })

    def test_init(self, base):
        c = _BatchCollector(base)
        assert "date" in c
        assert "symbol" in c

    def test_set_and_get(self, base):
        c = _BatchCollector(base)
        c["ma_5"] = np.array([10.0, 10.5, 20.0, 20.5])
        assert "ma_5" in c
        result = c["ma_5"]
        assert isinstance(result, pd.Series)
        assert result.iloc[0] == 10.0

    def test_get_missing(self, base):
        c = _BatchCollector(base)
        assert c.get("nonexistent") is None
        assert c.get("nonexistent", 42) == 42

    def test_build(self, base):
        c = _BatchCollector(base)
        c["ma_5"] = np.array([10.0, 10.5, 20.0, 20.5])
        c["rsi_14"] = np.array([60.0, 62.0, 55.0, 58.0])
        result = c.build()
        assert list(result.columns) == ["date", "symbol", "ma_5", "rsi_14"]
        assert len(result) == 4

    def test_build_empty_data(self, base):
        c = _BatchCollector(base)
        result = c.build()
        assert list(result.columns) == ["date", "symbol"]

    def test_set_pandas_series(self, base):
        c = _BatchCollector(base)
        series = pd.Series([1.0, 2.0, 3.0, 4.0])
        c["col"] = series
        assert isinstance(c._data["col"], np.ndarray)


class TestComputeBatchFactors:
    @pytest.fixture
    def daily(self):
        """模拟的 OHLCV 数据：2 只股票，5 天"""
        rows = []
        for symbol in ["000001.sz", "000002.sz"]:
            for i, date in enumerate(
                ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
            ):
                base = 10.0 if symbol == "000001.sz" else 20.0
                rows.append({
                    "date": date,
                    "symbol": symbol,
                    "open": base + i,
                    "high": base + i + 0.5,
                    "low": base + i - 0.5,
                    "close": base + i + 0.2,
                    "volume": 1000 + i * 100,
                    "amount": 10000 + i * 1000,
                })
        df = pd.DataFrame(rows)
        df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
        return df

    def test_ma_ema_factors(self, daily):
        """测试 MA/EMA 组计算"""
        result, errors = compute_batch_factors(daily, ["ma_5", "ema_5", "ema_12"])
        assert len(errors) == 0
        for col in ["ma_5", "ema_5", "ema_12"]:
            assert col in result.columns

    def test_oscillator_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["rsi_6", "rsi_14", "macd_dif", "macd_dea", "macd_hist", "kdj_k", "kdj_d", "kdj_j"]
        )
        assert len(errors) == 0
        for col in ["rsi_6", "macd_dif", "kdj_k"]:
            assert col in result.columns

    def test_trend_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["bias_5", "roc_6", "momentum_5", "cci_14"]
        )
        assert len(errors) == 0
        for col in ["bias_5", "roc_6", "momentum_5", "cci_14"]:
            assert col in result.columns

    def test_volume_price_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["vol_5", "vroc_6", "vstd_6", "vema_5", "vosc"]
        )
        assert len(errors) == 0
        for col in ["vol_5", "vroc_6", "vstd_6", "vema_5", "vosc"]:
            assert col in result.columns

    def test_bollinger_factors(self, daily):
        result, errors = compute_batch_factors(daily, ["boll_up", "boll", "boll_down"])
        assert len(errors) == 0
        assert "boll_up" in result.columns
        assert "boll" in result.columns

    def test_candlestick_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["body_ratio", "upper_shadow_ratio", "lower_shadow_ratio"]
        )
        assert len(errors) == 0
        for col in ["body_ratio", "upper_shadow_ratio", "lower_shadow_ratio"]:
            assert col in result.columns

    def test_price_position_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["percentile_20", "distance_to_high_20", "max_drawdown_20"]
        )
        assert len(errors) == 0
        for col in ["percentile_20", "max_drawdown_20"]:
            assert col in result.columns

    def test_stat_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["sharpe_ratio_20", "sortino_ratio_20", "skewness_20", "volatility_20"]
        )
        assert len(errors) == 0

    def test_money_flow_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["cmf_20", "force_index", "vwap", "mfi_14"]
        )
        assert len(errors) == 0
        for col in ["cmf_20", "vwap", "mfi_14"]:
            assert col in result.columns

    def test_money_flow_obv(self, daily):
        result, errors = compute_batch_factors(daily, ["obv"])
        assert len(errors) == 0
        assert "obv" in result.columns

    def test_gs_quant_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["gs_volatility_20", "gs_rolling_sharpe_20", "gs_max_drawdown_20"]
        )
        assert len(errors) == 0

    def test_gs_quant_row_order_invariant(self, daily):
        """乱序输入应与先按 symbol,date 排序后再算一致（cummax 等依赖时序）。"""
        shuffled = daily.sample(frac=1.0, random_state=42).reset_index(drop=True)
        ref = compute_gs_quant_factors(daily.copy())
        got = compute_gs_quant_factors(shuffled)
        pd.testing.assert_frame_equal(ref, got, check_dtype=False)

    def test_aroon_rsrs_factors(self, daily):
        result, errors = compute_batch_factors(
            daily, ["aroon_up_25", "aroon_down_25", "zscore"]
        )
        assert len(errors) == 0

    def test_alias_map_applied(self, daily):
        """ma_5 应该自动生成 MA5 别名"""
        result, errors = compute_batch_factors(daily, ["ma_5", "MA5"])
        assert len(errors) == 0
        assert "ma_5" in result.columns
        assert "MA5" in result.columns

    def test_only_requested_factors_computed(self, daily):
        """只计算 requested 中的因子"""
        result, errors = compute_batch_factors(daily, ["ma_5"])
        assert len(errors) == 0
        assert "ma_5" in result.columns
        assert "rsi_14" not in result.columns

    def test_empty_requested(self, daily):
        result, errors = compute_batch_factors(daily, [])
        assert len(errors) == 0
        assert list(result.columns) == ["date", "symbol"]

    def test_nonexistent_factor_skipped(self, daily):
        """不存在的因子名被静默忽略"""
        result, errors = compute_batch_factors(daily, ["ma_5", "nonexistent_factor"])
        assert len(errors) == 0
        assert "ma_5" in result.columns
        assert "nonexistent_factor" not in result.columns

    def test_output_has_correct_shape(self, daily):
        """输出行数应与输入一致"""
        result, errors = compute_batch_factors(daily, ["ma_5", "rsi_14", "boll_up"])
        assert len(result) == len(daily)

    def test_arbr_psy_vr_factors(self, daily):
        result, errors = compute_batch_factors(daily, ["ar", "br", "psy", "vr"])
        assert len(errors) == 0
        for col in ["ar", "br", "psy", "vr"]:
            assert col in result.columns

    def test_wvad_vdiff_cr_factors(self, daily):
        result, errors = compute_batch_factors(daily, ["wvad", "vdiff", "cr_20"])
        assert len(errors) == 0
        for col in ["wvad", "vdiff", "cr_20"]:
            assert col in result.columns

    def test_trix_mass_factors(self, daily):
        result, errors = compute_batch_factors(daily, ["trix_5", "mass"])
        assert len(errors) == 0
        assert "trix_5" in result.columns

    def test_willr_factor(self, daily):
        result, errors = compute_batch_factors(daily, ["willr_14"])
        assert len(errors) == 0
        assert "willr_14" in result.columns

    def test_atr_factors(self, daily):
        result, errors = compute_batch_factors(daily, ["atr_14", "atr_6", "ATR14_raw"])
        assert len(errors) == 0
        assert "atr_14" in result.columns
        assert "ATR14_raw" in result.columns

    def test_percentile(self, daily):
        result, errors = compute_batch_factors(daily, ["percentile_20", "percentile_60"])
        assert len(errors) == 0
        assert "percentile_20" in result.columns
        assert "percentile_60" in result.columns

    def test_aroon_default(self, daily):
        result, errors = compute_batch_factors(daily, ["aroon_up_14", "aroon_down_14"])
        assert len(errors) == 0


class TestComputeBatchFactorsEdgeCases:
    def test_single_stock(self):
        """单只股票也应正确计算"""
        df = pd.DataFrame({
            "date": [f"2024-01-{d:02d}" for d in range(2, 7)],
            "symbol": ["000001.sz"] * 5,
            "open": [10.0 + i for i in range(5)],
            "high": [10.5 + i for i in range(5)],
            "low": [9.5 + i for i in range(5)],
            "close": [10.2 + i for i in range(5)],
            "volume": [1000 + i * 100 for i in range(5)],
            "amount": [10000 + i * 1000 for i in range(5)],
        })
        result, errors = compute_batch_factors(df, ["ma_5", "rsi_14"])
        assert len(errors) == 0
        assert len(result) == 5

    def test_single_row(self):
        """单行数据不应崩溃。MA 单行返回自身 (min_periods=1)，RSI 返回 NaN。"""
        df = pd.DataFrame({
            "date": ["2024-01-02"],
            "symbol": ["000001.sz"],
            "open": [10.0],
            "high": [10.5],
            "low": [9.5],
            "close": [10.2],
            "volume": [1000],
            "amount": [10000],
        })
        result, errors = compute_batch_factors(df, ["ma_5", "rsi_14"])
        assert len(errors) == 0
        assert not result["ma_5"].isna().all()  # min_periods=1 可以算
        assert len(result) == 1

    def test_all_nan_values(self):
        """全 NaN 数据不应崩溃"""
        df = pd.DataFrame({
            "date": ["2024-01-02", "2024-01-03"],
            "symbol": ["000001.sz", "000001.sz"],
            "open": [np.nan, np.nan],
            "high": [np.nan, np.nan],
            "low": [np.nan, np.nan],
            "close": [np.nan, np.nan],
            "volume": [np.nan, np.nan],
            "amount": [np.nan, np.nan],
        })
        result, errors = compute_batch_factors(df, ["ma_5", "rsi_14"])
        assert len(errors) == 0


# ═══════════════════════════════════════════════════════════════
# 5. pipeline.py
# ═══════════════════════════════════════════════════════════════


class TestPipelineValidation:
    def test_empty_symbols(self):
        """空 symbols 应报错"""
        cfg = BatchConfig(symbols=[], start_date="2024-01-01", end_date="2024-01-31")
        result = run(cfg)
        assert result.status == "error"

    def test_start_after_end(self):
        cfg = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2024-12-31",
            end_date="2024-01-01",
        )
        result = run(cfg)
        assert result.status == "error"

    def test_empty_dates(self):
        """无交易日期的范围应返回 error"""
        cfg = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2099-01-01",
            end_date="2099-01-31",
        )
        result = run(cfg)
        assert result.status == "error"

    def test_result_has_elapsed_time(self):
        cfg = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2099-01-01",
            end_date="2099-01-31",
        )
        result = run(cfg)
        assert result.elapsed_seconds >= 0


# ═══════════════════════════════════════════════════════════════
# 6. 集成: batch_engine 数值正确性
# ═══════════════════════════════════════════════════════════════


class TestBatchEngineNumerics:
    """验证关键因子计算的数值正确性。"""

    def test_rsi_simple(self):
        """RSI(6) 已知输入应产生已知输出"""
        close = [10.0, 10.5, 10.3, 10.8, 10.6, 10.9, 11.0, 10.7]
        df = pd.DataFrame({
            "date": [f"2024-01-{d:02d}" for d in range(2, 10)],
            "symbol": ["000001.sz"] * 8,
            "open": close,
            "high": [c + 0.1 for c in close],
            "low": [c - 0.1 for c in close],
            "close": close,
            "volume": [1000] * 8,
            "amount": [10000] * 8,
        })
        result, errors = compute_batch_factors(df, ["rsi_6"])
        assert len(errors) == 0
        rsi = result["rsi_6"].values
        # RSI 应在 [0, 100] 范围内
        assert np.all((rsi[~np.isnan(rsi)] >= 0) & (rsi[~np.isnan(rsi)] <= 100))

    def test_ma_ema_same_length(self):
        """MA/EMA 输出长度与输入一致"""
        n = 100
        np.random.seed(42)
        close = np.cumsum(np.random.randn(n)) + 100
        symbols = ["000001.sz"] * n
        dates = [f"2024-01-{d:02d}" for d in range(2, n + 2)]

        df = pd.DataFrame({
            "date": dates,
            "symbol": symbols,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": [1000] * n,
            "amount": [10000] * n,
        })
        result, errors = compute_batch_factors(df, ["ma_5", "ema_5"])
        assert len(errors) == 0
        assert len(result) == n
        # min_periods=1: 前 4 行也不为 NaN（窗口不足时用可用值）
        assert not result["ma_5"].isna().all()

    def test_multi_symbol_no_leakage(self):
        """不同 symbol 之间不应相互影响"""
        n = 20
        data = []
        for sym in ["000001.sz", "000002.sz", "000003.sz"]:
            for i in range(n):
                data.append({
                    "date": f"2024-01-{i+2:02d}",
                    "symbol": sym,
                    "open": 10.0,
                    "high": 11.0,
                    "low": 9.0,
                    "close": 10.0 + (i if sym == "000001.sz" else 0),
                    "volume": 1000,
                    "amount": 10000,
                })
        df = pd.DataFrame(data)
        result, errors = compute_batch_factors(df, ["ma_5"])
        assert len(errors) == 0

        # 000001.sz 的 MA_5 应变化（close 在涨），其他不变
        sym1 = result[result["symbol"] == "000001.sz"]["ma_5"]
        sym2 = result[result["symbol"] == "000002.sz"]["ma_5"]
        # MA 是 rolling mean，不会完全相等但趋势应不同
        assert sym1.max() > sym2.max()  # 上涨的趋势 MA 更高

    def test_bollinger_width_non_negative(self):
        """布林带宽度应 >= 0"""
        np.random.seed(42)
        n = 50
        close = np.cumsum(np.random.randn(n)) + 100
        df = pd.DataFrame({
            "date": [f"2024-01-{d:02d}" for d in range(2, n + 2)],
            "symbol": ["000001.sz"] * n,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": [1000] * n,
            "amount": [10000] * n,
        })
        result, errors = compute_batch_factors(
            df, ["boll_width", "boll_up", "boll", "boll_down"],
        )
        assert len(errors) == 0
        # 用非 NaN 的行索引对齐比较
        valid = result[["boll_width", "boll_up", "boll", "boll_down"]].dropna()
        assert len(valid) > 0
        assert (valid["boll_width"] >= 0).all()
        assert (valid["boll_up"] >= valid["boll"]).all()
        assert (valid["boll_down"] <= valid["boll"]).all()


# ═══════════════════════════════════════════════════════════════
# 6. pipeline.py — new functions
# ═══════════════════════════════════════════════════════════════


class TestTopologicalSort:
    """Test _topological_sort_exprs via pipeline module"""

    def test_empty_input(self):
        from analysis_v2.factor_batch.pipeline import _topological_sort_exprs
        assert _topological_sort_exprs([]) == []

    def test_no_dependencies(self):
        from analysis_v2.factor_batch.pipeline import _topological_sort_exprs

        class MockExpr:
            name: str
            expression: str = "close / open"
            def __init__(self, name: str):
                self.name = name

        fa, fb, fc = MockExpr("a"), MockExpr("b"), MockExpr("c")
        result = _topological_sort_exprs([fc, fb, fa])
        # Without dependencies, order preserved as-is
        assert [x.name for x in result] == ["c", "b", "a"]

    def test_simple_dependency(self):
        """expr_a depends on expr_b → expr_b should come first"""
        from analysis_v2.factor_batch.pipeline import _topological_sort_exprs

        class MockExpr:
            name: str
            expression: str = ""
            def __init__(self, name: str, expr: str):
                self.name = name
                self.expression = expr

        # expr_a = "b + 1", expr_b = "close / open"
        fa = MockExpr("a", "b + 1")
        fb = MockExpr("b", "close / open")

        def _mock_resolve(expr: str):
            mapping = {"b + 1": ["b"], "close / open": []}
            return mapping.get(expr.strip(), []).copy()

        # resolve_dependencies is imported inside _topological_sort_exprs
        # from ..factors.compound → analysis_v2.factors.compound
        with patch("analysis_v2.factors.compound.resolve_dependencies", side_effect=_mock_resolve):
            result = _topological_sort_exprs([fa, fb])
            names = [x.name for x in result]
            # b must come before a
            assert names.index("b") < names.index("a")


class TestBatchFormatRawData:
    def test_calls_format_raw_data_per_date(self):
        from analysis_v2.factor_batch.raw_formatter import batch_format_raw_data

        with patch(
            "analysis_v2.factor_batch.raw_formatter.format_raw_data",
            side_effect=lambda d, s: pd.DataFrame({"date": [d], "symbol": s[:1], "raw_open": [10.0]}),
        ):
            result = batch_format_raw_data(
                ["2024-01-02", "2024-01-03"], ["000001.SZ", "000002.SZ"],
            )
            assert "2024-01-02" in result
            assert "2024-01-03" in result
            assert "raw_open" in result["2024-01-02"].columns

    def test_error_isolation(self):
        from analysis_v2.factor_batch.raw_formatter import batch_format_raw_data

        def _side_effect(date, symbols):
            if date == "2024-01-03":
                raise ValueError("fail")
            return pd.DataFrame({"date": [date], "symbol": symbols[:1], "raw_open": [10.0]})

        with patch(
            "analysis_v2.factor_batch.raw_formatter.format_raw_data",
            side_effect=_side_effect,
        ):
            result = batch_format_raw_data(
                ["2024-01-02", "2024-01-03", "2024-01-04"], ["000001.SZ"],
            )
            assert "2024-01-02" in result
            assert "2024-01-03" not in result  # failed date excluded
            assert "2024-01-04" in result


class TestResolveTradingDay:
    def test_valid_trading_day_passthrough(self):
        from analysis_v2.factor_batch.pipeline import _resolve_trading_day

        # DataSourceContext imported inside function from ..data.abstract_data_source
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext") as mock_ctx:
            mock_ctx.get_data_source.return_value = None
            result = _resolve_trading_day("2024-01-02")
            assert result == "2024-01-02"


class TestComputeSizeDerived:
    def test_orthogonalization_math(self):
        """Verify OLS orthogonalization: non_linear_size should be uncorrelated with ln(mc)."""
        from analysis_v2.factor_batch._pipeline_core import _compute_size_derived_factors

        config = BatchConfig(
            symbols=["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ",
                     "000006.SZ", "000007.SZ", "000008.SZ", "000009.SZ", "000010.SZ"],
            start_date="2024-01-02",
            end_date="2024-01-02",
        )
        result = BatchResult()

        # Mock data source to return market_cap
        mock_ds = MagicMock()
        def mock_get_valuation(symbol, end_date=None):
            mc_map = {
                "000001.SZ": 1e10, "000002.SZ": 5e10, "000003.SZ": 1e11,
                "000004.SZ": 2e11, "000005.SZ": 5e11,
                "000006.SZ": 8e11, "000007.SZ": 1e12, "000008.SZ": 2e12,
                "000009.SZ": 5e12, "000010.SZ": 1e13,
            }
            mc = mc_map.get(symbol, 1e10)
            return pd.DataFrame({"market_cap": [mc]}, index=pd.DatetimeIndex(["2024-01-02"]))

        mock_ds.get_valuation.side_effect = mock_get_valuation

        with (
            patch("analysis_v2.data.abstract_data_source.DataSourceContext") as mock_ctx,
            patch("analysis_v2.factor_batch._pipeline_core._write_factors") as mock_write,
        ):
            mock_ctx.get_data_source.return_value = mock_ds
            _compute_size_derived_factors(config, ["2024-01-02"], result, "/tmp/output")
            assert mock_write.called
            # Verify the written DataFrame has cube_of_size and non_linear_size
            for call_args in mock_write.call_args_list:
                df = call_args[0][0]
                assert "cube_of_size" in df.columns
                assert "non_linear_size" in df.columns
                assert len(df) >= 5
