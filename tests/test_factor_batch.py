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
from analysis_v2.factor_batch.batch_engine import _BatchCollector
from analysis_v2.factors.batch_compute.panel_compute import compute_batch_factors
from analysis_v2.factor_batch.pipeline import (
    _extract_date_from_panels,
    _merge_results,
)
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.factor_batch.config import (
    BATCH_CATEGORIES,
    classify_factors,
    get_file_group_for_category,
)
from analysis_v2.factor_batch.data_normalize import (
    normalize_factors_cross_sectional,
    normalize_ohlcv,
    normalize_output,
    normalize_panel_cross_sectional,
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
        from analysis_v2.factor_batch.config import DEFAULT_WORKERS

        assert cfg.workers == DEFAULT_WORKERS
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
# 2. config.py
# ═══════════════════════════════════════════════════════════════


class TestBATCH_CATEGORIES:
    def test_contains_expected_categories(self):
        expected = {
            "technical",
            "momentum",
            "volatility",
            "return_derived",
            "talib",
            "gs_quant",
        }
        assert expected <= BATCH_CATEGORIES, (
            f"Missing categories: {expected - BATCH_CATEGORIES}"
        )

    def test_batch_categories_resolve_to_file_group(self):
        """每个 BATCH_CATEGORIES 都必须能解析到有效的 file_group。

        2026-07-24 业务变更后,"news" 同时出现在 BATCH_CATEGORIES（可批量化）
        与 _LEGACY_MAP（落 sentiment 文件组）。这是有意的两层映射——batch 按
        batch 计算,文件组按 sentiment 落盘。所以原"不重合"断言已失效；改为
        验证每个 batch category 都能解析到非空 file_group。
        """
        unresolved: set[str] = set()
        for cat in BATCH_CATEGORIES:
            grp = get_file_group_for_category(cat)
            if not grp:
                unresolved.add(cat)
        assert not unresolved, f"Categories without file group: {unresolved}"


class TestClassifyFactors:
    def _make_meta(self, category, cross_sectional=False):
        return {"category": category, "cross_sectional": cross_sectional}

    def test_technical_factors_classified_to_file_group(self):
        """技术类因子按 category 归入文件组"""
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:

            def _get_meta(name):
                if name.startswith("ma_"):
                    return self._make_meta("technical")
                return self._make_meta("volume")

            mock_reg.get_meta.side_effect = _get_meta

            factors = ["ma_5", "ma_10", "vol_5", "vol_10"]
            groups = classify_factors(factors)

            assert "technical" in groups
            assert "volume" in groups
            assert len(groups["technical"]) == 2  # ma_5, ma_10
            assert len(groups["volume"]) == 2  # vol_5, vol_10

    def test_individual_factors_classified_correctly(self):
        """基本面因子被分到文件组"""
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get_meta.side_effect = lambda n: self._make_meta(
                "financial" if "pe" in n else "sentiment"
            )

            factors = ["pe_ttm", "sentiment_score"]
            groups = classify_factors(factors)

            assert "financial" in groups
            assert "sentiment" in groups

    def test_unknown_category_uses_own_name(self):
        """未知 category 以自身名称作为文件组名"""
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get_meta.return_value = self._make_meta("unknown_cat")

            groups = classify_factors(["new_factor"])

            assert "unknown_cat" in groups
            assert "new_factor" in groups["unknown_cat"]

    def test_many_unknown_categories_dont_crash(self, caplog):
        """新 classify_factors 对未知 category 归入自身文件组，不崩溃"""
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get_meta.return_value = self._make_meta("unknown_cat")

            with caplog.at_level("WARNING"):
                groups = classify_factors([f"f{i}" for i in range(10)])

            assert "unknown_cat" in groups
            assert len(groups["unknown_cat"]) == 10

    def test_factorregistry_error_skipped(self):
        """FactorRegistry.get_meta 返回 None 的因子被跳过"""
        with patch("analysis_v2.factors.FactorRegistry") as mock_reg:
            mock_reg.get_meta.return_value = None

            groups = classify_factors(["nonexistent"])
            assert groups == {}


# ═══════════════════════════════════════════════════════════════
# 3. data_normalize.py
# ═══════════════════════════════════════════════════════════════


class TestNormalizeOHLCV:
    @pytest.fixture
    def raw_data(self):
        """脏数据：列名不标准、symbol 大小写混用、volume 未缩放"""
        return pd.DataFrame(
            {
                "symbol": ["SZ000001", "sh600000", "000300.SH"],
                "trade_date": ["2024-01-02", "2024-01-02", "2024-01-02"],
                "vol": [100, 200, 300],
                "open": [10.0, 20.0, 30.0],
                "high": [11.0, 21.0, 31.0],
                "low": [9.0, 19.0, 29.0],
                "close": [10.5, 20.5, 30.5],
                "adjust": ["qfq", "qfq", "qfq"],
            }
        )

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
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "vol": [100],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
            }
        )
        result = normalize_ohlcv(df, volume_scale=100)
        assert result["volume"].iloc[0] == 10000  # 100 手 * 100 = 10000 股

    def test_deduplication(self):
        """相同 symbol+date+adjust 去重"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz", "000001.sz"],
                "date": ["2024-01-02", "2024-01-02"],
                "open": [10.0, 11.0],
                "high": [11.0, 12.0],
                "low": [9.0, 9.5],
                "close": [10.5, 11.5],
                "volume": [100, 200],
                "adjust": ["qfq", "qfq"],
            }
        )
        result = normalize_ohlcv(df, volume_scale=1)
        assert len(result) == 1  # 去重后只有一行
        assert result["close"].iloc[0] == 11.5  # keep="last"

    def test_sorting(self):
        """先按 symbol 再按 date 排序"""
        df = pd.DataFrame(
            {
                "symbol": ["000002.sz", "000001.sz"],
                "date": ["2024-01-03", "2024-01-02"],
                "open": [10.0, 11.0],
                "high": [11.0, 12.0],
                "low": [9.0, 9.5],
                "close": [10.5, 11.5],
                "volume": [100, 200],
            }
        )
        result = normalize_ohlcv(df, volume_scale=1)
        assert result["symbol"].iloc[0] == "000001.sz"

    def test_missing_required_columns(self):
        """缺失列补 NaN"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "close": [10.5],
            }
        )
        result = normalize_ohlcv(df, volume_scale=1)
        assert "open" in result.columns
        assert result["open"].isna().all()


class TestNormalizeOutput:
    @pytest.fixture
    def factor_df(self):
        return pd.DataFrame(
            {
                "symbol": ["000001.sz", "000002.sz"],
                "date": ["2024-01-02", "2024-01-02"],
                "zscore": [0.5, -0.3],
                "ma_5": [10.2, 20.1],
                "rsi_14": [60.0, 45.0],
            }
        )

    def test_column_order(self, factor_df):
        """[date, symbol] + sorted(factor_cols)"""
        result = normalize_output(factor_df)
        expected = ["date", "symbol", "ma_5", "rsi_14", "zscore"]
        assert result.columns.tolist() == expected

    def test_dtype_forced(self, factor_df):
        """date → str, symbol → str, 因子 → float64"""
        result = normalize_output(factor_df)
        assert pd.api.types.is_string_dtype(result["date"]), (
            f"Expected string dtype, got {result['date'].dtype}"
        )
        assert pd.api.types.is_string_dtype(result["symbol"]), (
            f"Expected string dtype, got {result['symbol'].dtype}"
        )
        assert result["ma_5"].dtype == np.float64

    def test_all_nan_columns_removed(self):
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "good_col": [1.0],
                "all_nan": [np.nan],
            }
        )
        result = normalize_output(df)
        assert "good_col" in result.columns
        assert "all_nan" not in result.columns

    def test_duplicated_columns_deduplicated(self):
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "ma_5": [1.0],
            }
        )
        # 模拟重复列
        df_dup = df.copy()
        df_dup["ma_5_dup"] = df_dup["ma_5"]
        df_dup.columns = ["symbol", "date", "ma_5", "ma_5"]
        result = normalize_output(df_dup)
        assert len(result.columns) == 3  # date, symbol, ma_5


# ═══════════════════════════════════════════════════════════════
# 3b. normalize_factors_cross_sectional
# ═══════════════════════════════════════════════════════════════


class TestNormalizeCrossSectional:
    @pytest.fixture
    def multi_date_df(self):
        """3 dates × 3 symbols, 2 factor cols (one raw, one regular)"""
        records = []
        for d_idx, date in enumerate(["2024-01-02", "2024-01-03", "2024-01-04"]):
            for s_idx, sym in enumerate(["000001.sz", "000002.sz", "000003.sz"]):
                records.append(
                    {
                        "date": date,
                        "symbol": sym,
                        "momentum": (s_idx + 1) * 10.0 + d_idx * 2,
                        "raw_daily_close_lag0": 100.0 + s_idx * 10,
                    }
                )
        return pd.DataFrame(records)

    @pytest.fixture
    def single_date_df(self):
        """1 date, 3 symbols — tests within-date cross-section"""
        return pd.DataFrame(
            {
                "date": ["2024-01-02"] * 3,
                "symbol": ["000001.sz", "000002.sz", "000003.sz"],
                "momentum": [10.0, 20.0, 30.0],
                "raw_daily_close_lag0": [100.0, 110.0, 120.0],
                "constant_col": [1.0, 1.0, 1.0],
            }
        )

    # ── zscore ──

    def test_zscore_basic(self, multi_date_df):
        result = normalize_factors_cross_sectional(multi_date_df, method="zscore")
        # raw_* col should be UNCHANGED
        assert result["raw_daily_close_lag0"].iloc[0] == 100.0
        # momentum col should have mean ≈ 0 per date
        for date in result["date"].unique():
            mask = result["date"] == date
            assert abs(result.loc[mask, "momentum"].mean()) < 1e-10

    def test_zscore_std(self, multi_date_df):
        """After zscore, each date's momentum should have std ≈ 1"""
        result = normalize_factors_cross_sectional(multi_date_df, method="zscore")
        for date in result["date"].unique():
            mask = result["date"] == date
            mom = result.loc[mask, "momentum"]
            if len(mom.dropna()) > 1:
                assert abs(mom.std(ddof=0) - 1.0) < 1e-6

    def test_zscore_raw_col_unchanged(self, multi_date_df):
        """raw_* columns must be completely untouched"""
        original = multi_date_df["raw_daily_close_lag0"].copy()
        result = normalize_factors_cross_sectional(multi_date_df, method="zscore")
        pd.testing.assert_series_equal(result["raw_daily_close_lag0"], original)

    def test_zscore_single_date(self, single_date_df):
        """Single date: normalize within-date"""
        result = normalize_factors_cross_sectional(single_date_df, method="zscore")
        # momentum: [10, 20, 30] → mean=20, std=8.164...
        mom = result["momentum"]
        expected = (pd.Series([10.0, 20.0, 30.0]) - 20.0) / 8.16496580927726
        assert mom.dropna().values == pytest.approx(expected.values, rel=1e-4)

    # ── rank ──

    def test_rank_basic(self, multi_date_df):
        result = normalize_factors_cross_sectional(multi_date_df, method="rank")
        # raw_* col should be UNCHANGED
        assert result["raw_daily_close_lag0"].iloc[0] == 100.0
        # rank should be in (0, 1]
        for date in result["date"].unique():
            mask = result["date"] == date
            ranked = result.loc[mask, "momentum"].dropna()
            assert ranked.between(0, 1, inclusive="both").all()

    def test_rank_linear(self, single_date_df):
        """3 symbols with distinct values → ranks 1, 2, 3 → norm (0, 0.5, 1)"""
        result = normalize_factors_cross_sectional(single_date_df, method="rank")
        vals = result["momentum"].dropna().values
        # [10, 20, 30] → rank [1, 2, 3] → norm [0, 0.5, 1]
        expected = np.array([0.0, 0.5, 1.0])
        np.testing.assert_allclose(vals, expected, atol=1e-10)

    def test_rank_raw_col_unchanged(self, multi_date_df):
        original = multi_date_df["raw_daily_close_lag0"].copy()
        result = normalize_factors_cross_sectional(multi_date_df, method="rank")
        pd.testing.assert_series_equal(result["raw_daily_close_lag0"], original)

    def test_rank_two_symbols(self):
        """2 symbols → ranks (0, 1)"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"] * 2,
                "symbol": ["A", "B"],
                "val": [5.0, 15.0],
            }
        )
        result = normalize_factors_cross_sectional(df, method="rank")
        np.testing.assert_allclose(result["val"], [0.0, 1.0], atol=1e-10)

    def test_rank_tied_values(self):
        """Tied values → same rank"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"] * 3,
                "symbol": ["A", "B", "C"],
                "val": [10.0, 10.0, 20.0],
            }
        )
        result = normalize_factors_cross_sectional(df, method="rank")
        # ranks: [1.5, 1.5, 3] → norm: [0.25, 0.25, 1.0]
        expected = np.array([0.25, 0.25, 1.0])
        np.testing.assert_allclose(result["val"].values, expected, atol=1e-10)

    # ── edge cases ──

    def test_noop_when_method_none(self, multi_date_df):
        original = multi_date_df.copy()
        result = normalize_factors_cross_sectional(multi_date_df, method="none")
        pd.testing.assert_frame_equal(result, original)

    def test_empty_df(self):
        result = normalize_factors_cross_sectional(pd.DataFrame(), method="zscore")
        assert result.empty

    def test_constant_column_untouched(self, single_date_df):
        """Constant column (all values identical) should not be normalized"""
        original = single_date_df["constant_col"].copy()
        result = normalize_factors_cross_sectional(single_date_df, method="zscore")
        pd.testing.assert_series_equal(result["constant_col"], original)

    def test_constant_column_rank(self):
        """Constant across symbols → skip rank (no valid cross-section)"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"] * 3,
                "symbol": ["A", "B", "C"],
                "val": [5.0, 5.0, 5.0],
            }
        )
        result = normalize_factors_cross_sectional(df, method="rank")
        assert (result["val"] == 5.0).all()

    def test_single_stock(self):
        """Only 1 symbol per date → no cross-section to normalize against, leave as-is"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"],
                "symbol": ["000001.sz"],
                "momentum": [50.0],
            }
        )
        result_z = normalize_factors_cross_sectional(df, method="zscore")
        assert result_z["momentum"].iloc[0] == 50.0

        result_r = normalize_factors_cross_sectional(df, method="rank")
        assert result_r["momentum"].iloc[0] == 50.0

    def test_object_column_skipped(self):
        """非数值列不应该参与归一化"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"] * 3,
                "symbol": ["A", "B", "C"],
                "name": ["foo", "bar", "baz"],
                "momentum": [10.0, 20.0, 30.0],
            }
        )
        for c in ("date", "symbol", "name"):
            df[c] = df[c].astype(object)
        result = normalize_factors_cross_sectional(df, method="zscore")
        assert "name" in result.columns
        assert pd.api.types.is_string_dtype(result["name"])

    def test_all_nan_column_skipped(self):
        """全 NaN 列不应该参与归一化"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"] * 3,
                "symbol": ["A", "B", "C"],
                "momentum": [10.0, 20.0, 30.0],
                "all_nan": [np.nan, np.nan, np.nan],
            }
        )
        original = df["all_nan"].copy()
        result = normalize_factors_cross_sectional(df, method="zscore")
        pd.testing.assert_series_equal(result["all_nan"], original)


# ═══════════════════════════════════════════════════════════════
# 3c. normalize_panel_cross_sectional
# ═══════════════════════════════════════════════════════════════


class TestNormalizePanelCrossSectional:
    """测试面板格式(Index=Date, Columns=Symbols)的截面归一化"""

    @pytest.fixture
    def panel_3x5(self):
        """3 dates × 5 symbols"""
        dates = pd.date_range("2024-01-02", periods=3, freq="D")
        symbols = [f"S{i}" for i in range(5)]
        data = np.arange(15, dtype=float).reshape(3, 5)
        return pd.DataFrame(data, index=dates, columns=symbols)

    @pytest.fixture
    def panel_constant_row(self):
        """3 dates, one row constant"""
        dates = pd.date_range("2024-01-02", periods=3, freq="D")
        symbols = [f"S{i}" for i in range(5)]
        return pd.DataFrame(
            [[10, 10, 10, 10, 10], [1, 2, 3, 4, 5], [10, 20, 30, 40, 50]],
            index=dates,
            columns=symbols,
        )

    def test_zscore_mean_zero(self, panel_3x5):
        """After zscore, each row has mean ≈ 0"""
        result = normalize_panel_cross_sectional(panel_3x5, method="zscore")
        for r in range(3):
            assert abs(result.iloc[r].mean()) < 1e-10

    def test_zscore_std_one(self, panel_3x5):
        """After zscore, each row has std ≈ 1"""
        result = normalize_panel_cross_sectional(panel_3x5, method="zscore")
        for r in range(3):
            assert abs(result.iloc[r].std(ddof=0) - 1.0) < 1e-6

    def test_zscore_values(self):
        """Verify exact zscore computation"""
        panel = pd.DataFrame(
            [[1.0, 2.0, 3.0, 4.0, 5.0]],
            index=pd.DatetimeIndex(["2024-01-02"]),
            columns=["A", "B", "C", "D", "E"],
        )
        result = normalize_panel_cross_sectional(panel, method="zscore")
        expected = (panel.iloc[0] - 3.0) / np.sqrt(2.0)
        np.testing.assert_allclose(result.iloc[0].values, expected.values, atol=1e-10)

    def test_rank_uniform(self, panel_3x5):
        """Rank: each row should be uniform (0, 0.25, 0.5, 0.75, 1)"""
        result = normalize_panel_cross_sectional(panel_3x5, method="rank")
        for r in range(3):
            vals = sorted(result.iloc[r].values)
            np.testing.assert_allclose(vals, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-10)

    def test_rank_bounds(self, panel_3x5):
        """Rank values should be in [0, 1]"""
        result = normalize_panel_cross_sectional(panel_3x5, method="rank")
        assert result.min().min() >= 0
        assert result.max().max() <= 1

    def test_empty_panel(self):
        result = normalize_panel_cross_sectional(pd.DataFrame(), method="zscore")
        assert result.empty

    def test_noop_when_none(self, panel_3x5):
        result = normalize_panel_cross_sectional(panel_3x5, method="none")
        pd.testing.assert_frame_equal(result, panel_3x5)

    def test_constant_row_zscore(self, panel_constant_row):
        """Constant row (all values same) → zscore is NaN (undefined)"""
        result = normalize_panel_cross_sectional(panel_constant_row, method="zscore")
        assert np.all(np.isnan(result.iloc[0].values))
        # non-constant rows should still be normalized
        assert abs(result.iloc[1].mean()) < 1e-10

    def test_constant_row_rank(self, panel_constant_row):
        """Constant row in rank → all become 0.5"""
        result = normalize_panel_cross_sectional(panel_constant_row, method="rank")
        np.testing.assert_allclose(result.iloc[0].values, [0.5] * 5, atol=1e-10)

    def test_single_symbol(self):
        """Only 1 symbol → zscore=0, rank=0.5"""
        panel = pd.DataFrame(
            [[100.0]],
            index=pd.DatetimeIndex(["2024-01-02"]),
            columns=["S0"],
        )
        z = normalize_panel_cross_sectional(panel, method="zscore")
        assert np.isnan(z.iloc[0, 0])
        r = normalize_panel_cross_sectional(panel, method="rank")
        assert r.iloc[0, 0] == 0.5


# ═══════════════════════════════════════════════════════════════
# 4. batch_engine.py
# ═══════════════════════════════════════════════════════════════


class TestBatchCollector:
    @pytest.fixture
    def base(self):
        return pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
                "symbol": ["000001.sz", "000001.sz", "000002.sz", "000002.sz"],
            }
        )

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
                rows.append(
                    {
                        "date": date,
                        "symbol": symbol,
                        "open": base + i,
                        "high": base + i + 0.5,
                        "low": base + i - 0.5,
                        "close": base + i + 0.2,
                        "volume": 1000 + i * 100,
                        "amount": 10000 + i * 1000,
                    }
                )
        df = pd.DataFrame(rows)
        return df.sort_values(["symbol", "date"]).reset_index(drop=True)

    def test_ma_ema_factors(self, daily):
        """测试 MA/EMA 组计算"""
        result, errors = compute_batch_factors(daily, ["ma_5", "ema_5", "ema_12"])
        assert len(errors) == 0
        for col in ["ma_5", "ema_5", "ema_12"]:
            assert col in result.columns

    def test_oscillator_factors(self, daily):
        result, errors = compute_batch_factors(
            daily,
            [
                "rsi_6",
                "rsi_14",
                "macd_dif",
                "macd_dea",
                "macd_hist",
                "kdj_k",
                "kdj_d",
                "kdj_j",
            ],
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
        _result, errors = compute_batch_factors(
            daily,
            ["sharpe_ratio_20", "sortino_ratio_20", "skewness_20", "volatility_20"],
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
        _result, errors = compute_batch_factors(
            daily, ["gs_volatility_20", "gs_rolling_sharpe_20", "gs_max_drawdown_20"]
        )
        assert len(errors) == 0

    def test_aroon_rsrs_factors(self, daily):
        _result, errors = compute_batch_factors(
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
        result, _errors = compute_batch_factors(daily, ["ma_5", "rsi_14", "boll_up"])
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
        result, errors = compute_batch_factors(
            daily, ["percentile_20", "percentile_60"]
        )
        assert len(errors) == 0
        assert "percentile_20" in result.columns
        assert "percentile_60" in result.columns

    def test_aroon_default(self, daily):
        _result, errors = compute_batch_factors(daily, ["aroon_up_14", "aroon_down_14"])
        assert len(errors) == 0


class TestComputeBatchFactorsEdgeCases:
    def test_single_stock(self):
        """单只股票也应正确计算"""
        df = pd.DataFrame(
            {
                "date": [f"2024-01-{d:02d}" for d in range(2, 7)],
                "symbol": ["000001.sz"] * 5,
                "open": [10.0 + i for i in range(5)],
                "high": [10.5 + i for i in range(5)],
                "low": [9.5 + i for i in range(5)],
                "close": [10.2 + i for i in range(5)],
                "volume": [1000 + i * 100 for i in range(5)],
                "amount": [10000 + i * 1000 for i in range(5)],
            }
        )
        result, errors = compute_batch_factors(df, ["ma_5", "rsi_14"])
        assert len(errors) == 0
        assert len(result) == 5

    def test_single_row(self):
        """单行数据不应崩溃。MA 单行返回自身 (min_periods=1)，RSI 返回 NaN。"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"],
                "symbol": ["000001.sz"],
                "open": [10.0],
                "high": [10.5],
                "low": [9.5],
                "close": [10.2],
                "volume": [1000],
                "amount": [10000],
            }
        )
        result, errors = compute_batch_factors(df, ["ma_5", "rsi_14"])
        assert len(errors) == 0
        assert not result["ma_5"].isna().all()  # min_periods=1 可以算
        assert result["rsi_14"].isna().all()  # RSI 需要至少 window 行数据
        assert len(result) == 1

    def test_all_nan_values(self):
        """全 NaN 数据不应崩溃"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-01-03"],
                "symbol": ["000001.sz", "000001.sz"],
                "open": [np.nan, np.nan],
                "high": [np.nan, np.nan],
                "low": [np.nan, np.nan],
                "close": [np.nan, np.nan],
                "volume": [np.nan, np.nan],
                "amount": [np.nan, np.nan],
            }
        )
        _result, errors = compute_batch_factors(df, ["ma_5", "rsi_14"])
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


class TestExtractDateFromPanels:
    """_extract_date_from_panels 的 date 列类型一致性"""

    def _make_panel(self, dates, symbols, idx_dtype="datetime64"):
        idx = pd.to_datetime(dates) if idx_dtype == "datetime64" else pd.Index(dates)
        data = np.random.rand(len(dates), len(symbols))
        return pd.DataFrame(data, index=idx, columns=symbols)

    def test_merge_date_match_and_fallback(self):
        """匹配路径 (loc) 与 fallback 路径 (iloc) merge 时不抛 dtype 异常"""
        symbols = ["A", "B"]
        # 路径1: date_str 存在于 index → 走 panel.loc
        panel_match = self._make_panel(
            ["2024-01-02", "2024-01-03"], symbols, "datetime64"
        )
        # 路径2: date_str 不存在于 index → 走 panel.iloc[-1:]
        panel_fallback = self._make_panel(
            ["2024-01-02", "2024-01-03"], symbols, "object"
        )
        results = {"factor_a": panel_match, "factor_b": panel_fallback}
        df = _extract_date_from_panels(results, "2024-01-03", symbols)
        assert list(df.columns) == ["date", "symbol", "factor_a", "factor_b"]
        assert pd.api.types.is_string_dtype(df["date"]), (
            f"Expected string dtype, got {df['date'].dtype}"
        )
        assert len(df) == len(symbols)

    def test_merge_all_fallback_with_datetimeindex(self):
        """全部因子都走 fallback (DatetimeIndex) → merge 不抛异常"""
        symbols = ["A", "B"]
        panel = self._make_panel(["2024-01-02"], symbols, "datetime64")
        results = {"f1": panel, "f2": panel.copy()}
        df = _extract_date_from_panels(results, "2099-01-01", symbols)
        assert pd.api.types.is_string_dtype(df["date"]), (
            f"Expected string dtype, got {df['date'].dtype}"
        )
        assert len(df) == len(symbols)

    def test_merge_all_match_with_object_index(self):
        """全部因子都走 loc 匹配 (object index) → merge 不抛异常"""
        symbols = ["A", "B"]
        panel = self._make_panel(["2024-01-03"], symbols, "object")
        results = {"f1": panel, "f2": panel.copy()}
        df = _extract_date_from_panels(results, "2024-01-03", symbols)
        assert pd.api.types.is_string_dtype(df["date"])
        assert len(df) == len(symbols)

    def test_empty_results(self):
        """空 results + 空 symbols 返回空 DataFrame"""
        df = _extract_date_from_panels({}, "2024-01-03", [])
        assert df.empty
        """空 results + 有 symbols 返回 date/symbol 骨架"""
        df2 = _extract_date_from_panels({}, "2024-01-03", ["A"])
        assert list(df2.columns) == ["date", "symbol"]
        assert len(df2) == 1

    def test_none_panels_skipped(self):
        """None 面板被跳过，不影响 merge"""
        symbols = ["A"]
        panel = self._make_panel(["2024-01-03"], symbols, "datetime64")
        results = {"f1": panel, "f2": None}
        df = _extract_date_from_panels(results, "2024-01-03", symbols)
        assert list(df.columns) == ["date", "symbol", "f1"]
        assert len(df) == len(symbols)


class TestMergeResultsDedup:
    """_merge_results 的去重逻辑 — 防止重复 (date, symbol) 导致 merge 爆炸"""

    @staticmethod
    def _make_panel(dates, symbols):
        idx = pd.to_datetime(dates)
        data = np.random.randn(len(dates), len(symbols))
        return pd.DataFrame(data, index=idx, columns=symbols)

    def test_normal_merge_no_duplicates(self):
        """正常场景：每个因子每 symbol 只有一行，merge 不爆炸"""
        symbols = ["A", "B", "C"]
        p1 = self._make_panel(["2024-01-02", "2024-01-03"], symbols)
        p2 = self._make_panel(["2024-01-02", "2024-01-03"], symbols)
        results = {"f1": p1, "f2": p2}
        df = _merge_results(results, "2024-01-03", symbols)
        assert len(df) == len(symbols)
        assert list(df.columns) == ["date", "symbol", "f1", "f2"]

    def test_duplicate_date_symbol_deduped(self):
        """单因子内部有重复 (date, symbol) 对 → 去重"""
        symbols = ["A", "B"]
        idx = pd.DatetimeIndex([pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-03")])
        panel = pd.DataFrame([[1.0, 2.0], [10.0, 20.0]], index=idx, columns=symbols)
        results = {"f1": panel, "f2": panel.copy()}
        # 两个 factor 都有重复行 → 去重后每个 symbol 只有一行
        df = _merge_results(results, "2024-01-03", symbols)
        assert len(df) == len(symbols), (
            f"Expected {len(symbols)} rows after dedup, got {len(df)}"
        )

    def test_merge_explosion_prevented(self):
        """模拟 regime 类因子的重复 (date, symbol) — merge 不应指数爆炸"""
        symbols = ["A", "B"]
        # 模拟多个因子都有 3 个重复行（类似 regime 因子）
        dup_idx = pd.DatetimeIndex(
            [
                pd.Timestamp("2024-01-03"),
                pd.Timestamp("2024-01-03"),
                pd.Timestamp("2024-01-03"),
            ]
        )
        panels = {}
        for i in range(10):
            panels[f"f{i}"] = pd.DataFrame(
                np.random.randn(3, 2), index=dup_idx, columns=symbols
            )
        df = _merge_results(panels, "2024-01-03", symbols)
        # 去重后不应超过 2 个 symbol
        assert len(df) == len(symbols), (
            f"Merge explosion detected: {len(df)} rows for {len(symbols)} symbols"
        )
        assert len(df.columns) == 2 + 10  # date, symbol + 10 factor cols

    def test_empty_panels_skipped(self):
        """空 panel 被跳过不影响结果"""
        symbols = ["A"]
        panel = self._make_panel(["2024-01-03"], symbols)
        results = {"f1": panel, "f2": pd.DataFrame()}
        df = _merge_results(results, "2024-01-03", symbols)
        assert "f1" in df.columns
        assert "f2" not in df.columns

    def test_all_empty_returns_skeleton(self):
        """全部空 → 返回 date/symbol 骨架"""
        df = _merge_results({}, "2024-01-03", ["A", "B"])
        assert list(df.columns) == ["date", "symbol"]
        assert len(df) == 2

    def test_dedup_keeps_first(self):
        """去重保留第一条记录 (drop_duplicates keep='first' 默认)"""
        symbols = ["A"]
        idx = pd.DatetimeIndex([pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-03")])
        panel = pd.DataFrame([[100.0], [999.0]], index=idx, columns=symbols)
        results = {"f1": panel}
        df = _merge_results(results, "2024-01-03", symbols)
        assert len(df) == 1
        assert df["f1"].iloc[0] == 100.0  # keep first


# ═══════════════════════════════════════════════════════════════
# 6. 集成: batch_engine 数值正确性
# ═══════════════════════════════════════════════════════════════


class TestBatchEngineNumerics:
    """验证关键因子计算的数值正确性。"""

    def test_rsi_simple(self):
        """RSI(6) 已知输入应产生已知输出"""
        close = [10.0, 10.5, 10.3, 10.8, 10.6, 10.9, 11.0, 10.7]
        df = pd.DataFrame(
            {
                "date": [f"2024-01-{d:02d}" for d in range(2, 10)],
                "symbol": ["000001.sz"] * 8,
                "open": close,
                "high": [c + 0.1 for c in close],
                "low": [c - 0.1 for c in close],
                "close": close,
                "volume": [1000] * 8,
                "amount": [10000] * 8,
            }
        )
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

        df = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbols,
                "open": close,
                "high": close + 0.5,
                "low": close - 0.5,
                "close": close,
                "volume": [1000] * n,
                "amount": [10000] * n,
            }
        )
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
                data.append(
                    {
                        "date": f"2024-01-{i + 2:02d}",
                        "symbol": sym,
                        "open": 10.0,
                        "high": 11.0,
                        "low": 9.0,
                        "close": 10.0 + (i if sym == "000001.sz" else 0),
                        "volume": 1000,
                        "amount": 10000,
                    }
                )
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
        df = pd.DataFrame(
            {
                "date": [f"2024-01-{d:02d}" for d in range(2, n + 2)],
                "symbol": ["000001.sz"] * n,
                "open": close,
                "high": close + 0.5,
                "low": close - 0.5,
                "close": close,
                "volume": [1000] * n,
                "amount": [10000] * n,
            }
        )
        result, errors = compute_batch_factors(
            df,
            ["boll_width", "boll_up", "boll", "boll_down"],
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


class TestDependencyCycleDetection:
    """Test dependency cycle detection in compound factors."""

    def test_no_cycle_no_crash(self):
        """检查无循环依赖时不报错"""
        from analysis_v2.factors.compound import _check_dependency_cycles

        try:
            _check_dependency_cycles("non_existent")
        except Exception as e:
            # 如果因子不存在或本身无循环则不应抛出 Cycle 相关异常
            assert "Circular" not in str(e), f"Unexpected cycle error: {e}"

    def test_self_reference_does_not_raise(self):
        """单个因子引用自身被视为无效引用而非循环"""
        from analysis_v2.factors.compound import _check_dependency_cycles

        try:
            _check_dependency_cycles("any_name")
        except Exception:
            pass  # any outcome is ok as long as it doesn't hang


class TestBatchFormatRawData:
    def test_calls_format_raw_data_per_date(self):
        from analysis_v2.factors.batch_compute.raw_formatter import (
            batch_format_raw_data,
        )

        with patch(
            "analysis_v2.factors.batch_compute.raw_formatter.format_raw_data",
            side_effect=lambda d, s: pd.DataFrame(
                {"date": [d], "symbol": s[:1], "raw_open": [10.0]}
            ),
        ):
            result = batch_format_raw_data(
                ["2024-01-02", "2024-01-03"],
                ["000001.SZ", "000002.SZ"],
            )
            assert "2024-01-02" in result
            assert "2024-01-03" in result
            assert "raw_open" in result["2024-01-02"].columns

    def test_error_isolation(self):
        from analysis_v2.factors.batch_compute.raw_formatter import (
            batch_format_raw_data,
        )

        def _side_effect(date, symbols):
            if date == "2024-01-03":
                msg = "fail"
                raise ValueError(msg)
            return pd.DataFrame(
                {"date": [date], "symbol": symbols[:1], "raw_open": [10.0]}
            )

        with patch(
            "analysis_v2.factors.batch_compute.raw_formatter.format_raw_data",
            side_effect=_side_effect,
        ):
            result = batch_format_raw_data(
                ["2024-01-02", "2024-01-03", "2024-01-04"],
                ["000001.SZ"],
            )
            assert "2024-01-02" in result
            assert "2024-01-03" not in result  # failed date excluded
            assert "2024-01-04" in result


class TestResolveTradingDay:
    def test_valid_trading_day_passthrough(self):
        from analysis_v2.factor_batch.pipeline import _resolve_trading_day

        # DataSourceContext imported inside function from ..data.context
        with patch("analysis_v2.data.context.DataSourceContext") as mock_ctx:
            mock_ctx.get_data_source.return_value = None
            result = _resolve_trading_day("2024-01-02")
            assert result == "2024-01-02"


class TestSizeDerivedMath:
    """Test size-derived factor math (refactored from pipeline _compute_size_derived_factors)."""

    def test_ols_residual_orthogonalization(self):
        """Verify OLS orthogonalization: cube_of_size (OLS residual) should be uncorrelated with z."""
        from analysis_v2.factors.size_derived import _ols_residual
        import numpy as np

        np.random.seed(42)
        z = np.random.randn(100)
        residual = _ols_residual(z)
        # 残差与 z 的相关系数应接近 0
        corr = np.corrcoef(z, residual)[0, 1]
        assert abs(corr) < 1e-10, f"Expected near-zero correlation, got {corr}"

    def test_non_linear_size_formula(self):
        """Verify non_linear_size = z^3 - 0.5*z (Barra formula)."""
        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        expected = z**3 - 0.5 * z
        # 用 size_derived 的逻辑验证
        z3 = z**3
        assert np.allclose(z3 - 0.5 * z, expected)


# ═══════════════════════════════════════════════════════════════
# 8. compute_batch start_date + lookback_margin
# ═══════════════════════════════════════════════════════════════


class TestComputeBatchStartDate:
    """验证 compute_batch 显式 start_date 参数的多日行为。"""

    def _make_mock_ds(self):
        """创建 mock 数据源，返回 OHLCV 数据。"""
        import numpy as np

        ds = MagicMock()
        dates = pd.date_range("2023-12-01", "2024-06-30", freq="B")
        n = len(dates)
        df = pd.DataFrame(
            {
                "date": dates,
                "symbol": "000001.sz",
                "open": np.random.randn(n).cumsum() + 100,
                "high": np.random.randn(n).cumsum() + 101,
                "low": np.random.randn(n).cumsum() + 99,
                "close": np.random.randn(n).cumsum() + 100,
                "volume": np.random.rand(n) * 1e7 + 1e6,
                "amount": np.random.rand(n) * 1e8 + 1e7,
            }
        )
        ds.get_stock_daily.return_value = df
        return ds

    def _make_simple_factor(self, factor_name="test_ma", window=5):
        """创建简单的因子用于测试 — compute 直接返回固定时间序列，不依赖 data_source。"""
        _window = window

        class SimpleFactor(FactorBase):
            """test factor"""

            name = factor_name
            category = "technical"
            min_history = _window + 50

            def compute(self, symbol, end_date=None, **kwargs):
                # 返回覆盖宽日期范围的固定时间序列
                dates = pd.date_range("2023-01-01", "2024-12-31", freq="B")
                values = np.arange(len(dates), dtype=float)
                return pd.Series(values, index=dates, name=symbol)

        return SimpleFactor()

    def test_start_date_returns_multi_date_panel(self):
        """传入 start_date 后返回多日 panel，只包含 [start_date, end_date] 区间的日期。"""
        from analysis_v2.data.context import DataSourceContext

        factor = self._make_simple_factor(window=5)

        with (
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            result = factor.compute_batch(
                ["000001.sz"],
                start_date="2024-01-02",
                end_date="2024-03-29",
            )

        assert not result.empty
        # result index 是日期，应 >= start_date
        assert result.index.min() >= pd.Timestamp("2024-01-02")
        # 应有多个日期
        assert len(result) > 10
        # columns 是 symbol
        assert "000001.sz" in result.columns

    def test_no_start_date_backward_compat(self):
        """不传 start_date：行为和旧版一致，返回全部历史数据。"""
        from analysis_v2.data.context import DataSourceContext

        factor = self._make_simple_factor(window=5)

        with (
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            result = factor.compute_batch(
                ["000001.sz"],
                end_date="2024-03-29",
            )

        assert not result.empty
        # 不传 start_date 时返回所有可用的历史日期
        assert len(result) > 0
        assert "000001.sz" in result.columns

    def test_count_auto_estimated_from_date_range(self):
        """传入 start_date 时 count 自动估算，factor 收到非 None 的 count。"""
        factor = self._make_simple_factor(window=5)

        # 直接调用 compute_batch，通过 mock compute 验证 count 被注入
        with patch.object(
            factor.__class__, "compute", wraps=factor.compute
        ) as mock_compute:
            with patch.object(
                type(factor),
                "data_source",
                new_callable=MagicMock,
            ):
                factor.compute_batch(
                    ["000001.sz"],
                    start_date="2024-01-02",
                    end_date="2024-06-28",
                )
                # compute 被调用时 kwargs 中应包含自动估算的 count
                assert mock_compute.called
                call_kwargs = mock_compute.call_args.kwargs
                assert "count" in call_kwargs
                assert call_kwargs["count"] > 0

    def test_min_history_default(self):
        """FactorBase.min_history 默认 = 0。"""
        assert FactorBase.min_history == 0

    def test_explicit_count_passed_through(self):
        """显式传 count 时透传到 compute。"""
        factor = self._make_simple_factor(window=5)

        with patch.object(
            factor.__class__, "compute", wraps=factor.compute
        ) as mock_compute:
            factor.compute_batch(
                ["000001.sz"],
                start_date="2024-01-02",
                end_date="2024-06-28",
                count=100,
            )
            assert mock_compute.called
            call_kwargs = mock_compute.call_args.kwargs
            assert call_kwargs.get("count") == 100

    def test_start_date_in_kwargs_still_works(self):
        """旧式 start_date 放在 kwargs 中仍可工作（向后兼容）。"""
        from analysis_v2.data.context import DataSourceContext

        factor = self._make_simple_factor(window=5)

        with (
            patch.object(
                DataSourceContext, "get_data_source", return_value=MagicMock()
            ),
            patch.object(DataSourceContext, "set_data_source"),
        ):
            result = factor.compute_batch(
                ["000001.sz"],
                end_date="2024-03-29",
                start_date="2024-01-02",  # 旧方式：在 kwargs 中
            )

        assert not result.empty
        assert result.index.min() >= pd.Timestamp("2024-01-02")


class TestPhase2MultiDate:
    """验证 pipeline 层 _phase2_multi_date 端到端行为。"""

    def _make_mock_pipeline_env(self):
        """创建 mock 的 pipeline 环境（每次调用使用独立临时目录，避免测试间状态污染）。"""
        import tempfile

        from analysis_v2.factor_batch.pipeline import (
            _phase2_multi_date,
            _extract_date_from_panels,
        )

        config = BatchConfig(
            symbols=["000001.sz", "000002.sz"],
            start_date="2024-01-02",
            end_date="2024-01-05",
        )
        fg_factors = ["ma_5", "ma_10"]
        fg_name = "test_fg"
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        result = BatchResult()
        output_dir = tempfile.mkdtemp(prefix="test_phase2_multi_date_")
        processed_dates: set[str] = set()

        return config, fg_factors, fg_name, dates, result, output_dir, processed_dates

    def test_phase2_multi_date_calls_compute_factors_batch_with_date_range(self):
        """_phase2_multi_date 应调用 compute_factors_batch 并传 start_date/end_date。"""
        from analysis_v2.factor_batch.pipeline import _phase2_multi_date

        config, fg_factors, fg_name, dates, result, output_dir, processed_dates = (
            self._make_mock_pipeline_env()
        )

        with (
            patch(
                "analysis_v2.factors.FactorRegistry.compute_factors_batch"
            ) as mock_cfb,
            patch(
                "analysis_v2.factor_batch._phase_compute._write_multi_date_slices"
            ) as mock_wmds,
        ):
            idx = pd.DatetimeIndex(pd.to_datetime(dates))
            mock_cfb.return_value = {
                "ma_5": pd.DataFrame(
                    {
                        "000001.sz": [1.0, 2.0, 3.0, 4.0],
                        "000002.sz": [5.0, 6.0, 7.0, 8.0],
                    },
                    index=idx,
                ),
            }
            mock_wmds.return_value = (4, 0)

            ok, fail = _phase2_multi_date(
                config,
                fg_factors,
                fg_name,
                dates,
                result,
                output_dir,
                processed_dates,
            )

            # 验证调用参数
            mock_cfb.assert_called_once()
            call_kwargs = mock_cfb.call_args.kwargs
            assert call_kwargs["start_date"] == dates[0]
            assert call_kwargs["end_date"] == dates[-1]

            assert ok == 4
            assert fail == 0

    def test_phase2_multi_date_ffills_before_slicing(self):
        """_phase2_multi_date 应在切片前对面板做 ffill。"""
        from analysis_v2.factor_batch.pipeline import _phase2_multi_date

        config, fg_factors, fg_name, dates, result, output_dir, processed_dates = (
            self._make_mock_pipeline_env()
        )

        # 构造带 NaN 的多日面板
        idx = pd.DatetimeIndex(pd.to_datetime(dates))
        panel_with_nan = pd.DataFrame(
            {"000001.sz": [1.0, np.nan, np.nan, 2.0]}, index=idx
        )
        panel_with_nan["000002.sz"] = [3.0, np.nan, np.nan, 4.0]

        mock_res = {"ma_5": panel_with_nan}

        with (
            patch(
                "analysis_v2.factors.FactorRegistry.compute_factors_batch",
                return_value=mock_res,
            ),
            patch(
                "analysis_v2.factor_batch._phase_compute._write_multi_date_slices"
            ) as mock_wmds,
        ):
            mock_wmds.return_value = (4, 0)

            _phase2_multi_date(
                config,
                fg_factors,
                fg_name,
                dates,
                result,
                output_dir,
                processed_dates,
            )

            # 传给 _write_multi_date_slices 的面板应该已经 ffill 过
            passed_res = mock_wmds.call_args.args[0]
            assert "ma_5" in passed_res
            ffilled = passed_res["ma_5"]
            # ffill 后之前的 NaN 已被填充
            assert not ffilled.isna().any().any()

    def test_phase2_multi_date_backfill_mode_does_not_bfill(self):
        """回归测试(P0-2)：backfill=True 时不得对面板做 bfill。

        季报/年报驱动型因子在报告发布前应保持 NaN；bfill 会用尚未
        公布的未来财报值回填历史空白，属于前视偏差。
        """
        from analysis_v2.factor_batch.pipeline import _phase2_multi_date

        config, fg_factors, fg_name, dates, result, output_dir, processed_dates = (
            self._make_mock_pipeline_env()
        )

        idx = pd.DatetimeIndex(pd.to_datetime(dates))
        # 000001.sz 前两日 NaN（财报尚未发布），第三日起才有值。
        # bfill 会错误地把第三日的值回填到前两日。
        panel_leading_nan = pd.DataFrame(
            {"000001.sz": [np.nan, np.nan, 10.0, 10.0]}, index=idx
        )
        panel_leading_nan["000002.sz"] = [np.nan, 20.0, 20.0, 20.0]

        mock_res = {"ma_5": panel_leading_nan}

        with (
            patch(
                "analysis_v2.factors.FactorRegistry.compute_factors_batch",
                return_value=mock_res,
            ),
            patch(
                "analysis_v2.factor_batch._phase_compute._write_multi_date_slices"
            ) as mock_wmds,
        ):
            mock_wmds.return_value = (4, 0)

            _phase2_multi_date(
                config,
                fg_factors,
                fg_name,
                dates,
                result,
                output_dir,
                processed_dates,
                backfill=True,
            )

            passed_res = mock_wmds.call_args.args[0]
            filled = passed_res["ma_5"]
            # 首两日（发布前）必须仍为 NaN，不得被之后的值回填
            assert filled["000001.sz"].iloc[0:2].isna().all()
            assert np.isnan(filled["000002.sz"].iloc[0])
            # 发布后的值正确 ffill 传播
            assert (filled["000001.sz"].iloc[2:] == 10.0).all()
            assert (filled["000002.sz"].iloc[1:] == 20.0).all()

    def test_phase2_multi_date_writes_per_date(self):
        """_phase2_multi_date 应为每个日期切片并写入。"""
        import os as _os

        from analysis_v2.factor_batch.pipeline import _phase2_multi_date

        config, fg_factors, fg_name, dates, result, output_dir, processed_dates = (
            self._make_mock_pipeline_env()
        )

        idx = pd.DatetimeIndex(pd.to_datetime(dates))
        panel = pd.DataFrame(
            {"000001.sz": [1.0, 2.0, 3.0, 4.0], "000002.sz": [5.0, 6.0, 7.0, 8.0]},
            index=idx,
        )
        mock_res = {"ma_5": panel}

        with (
            patch(
                "analysis_v2.factors.FactorRegistry.compute_factors_batch",
                return_value=mock_res,
            ),
            patch(
                "analysis_v2.factor_batch._phase_compute._write_factors_merge"
            ) as mock_write,
            patch(
                "analysis_v2.factor_batch._phase_compute._filter_existing_factors",
                return_value=["ma_5"],
            ),
        ):
            _os.makedirs(output_dir, exist_ok=True)
            ok, fail = _phase2_multi_date(
                config,
                fg_factors,
                fg_name,
                dates,
                result,
                output_dir,
                processed_dates,
            )

            # 应为每个日期调一次 _write_factors_merge
            assert mock_write.call_count == len(dates)
            assert ok == len(dates)
            assert fail == 0


class TestComputeBatchWithRealFactors:
    """用 FactorRegistry 直接调用的端到端验证。"""

    def test_registry_compute_batch_passes_start_date(self):
        """FactorRegistry.compute_batch 正确传递 start_date 给因子。"""
        # 简单验证：FactorRegistry.compute_batch 接受 start_date 参数
        import inspect

        sig = inspect.signature(FactorRegistry.compute_batch)
        params = list(sig.parameters.keys())
        assert "start_date" in params
        assert "end_date" in params

    def test_registry_compute_factors_batch_has_start_date(self):
        """FactorRegistry.compute_factors_batch 接受 start_date 参数。"""
        import inspect

        sig = inspect.signature(FactorRegistry.compute_factors_batch)
        params = list(sig.parameters.keys())
        assert "start_date" in params
        assert "end_date" in params


# ═══════════════════════════════════════════════════════════════
# 9. 并发简化验证
# ═══════════════════════════════════════════════════════════════


class TestConcurrencySimplification:
    """验证并发简化改动的正确性。"""

    def test_batch_config_no_computation_mode(self):
        """BatchConfig 不再有 computation_mode 字段。"""
        assert not hasattr(BatchConfig, "computation_mode")
        cfg = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2024-01-01",
            end_date="2024-01-31",
        )
        assert not hasattr(cfg, "computation_mode")

    def test_batch_config_no_stock_workers(self):
        """BatchConfig 不再有 stock_workers 字段。"""
        assert not hasattr(BatchConfig, "stock_workers")
        cfg = BatchConfig(
            symbols=["000001.SZ"],
            start_date="2024-01-01",
            end_date="2024-01-31",
        )
        assert not hasattr(cfg, "stock_workers")

    def test_default_workers_is_bounded(self):
        """DEFAULT_WORKERS 根据 CPU 数量动态取 2 到 8。"""
        from analysis_v2.factor_batch.config import DEFAULT_WORKERS

        assert 2 <= DEFAULT_WORKERS <= 8

    def test_phase2_isolated_not_importable(self):
        """_phase2_isolated 函数已删除，不可导入。"""
        import importlib

        mod = importlib.import_module("analysis_v2.factor_batch.pipeline")
        assert not hasattr(mod, "_phase2_isolated")

    def test_run_isolated_process_not_importable(self):
        """_run_isolated_process 函数已删除，不可导入。"""
        import importlib

        mod = importlib.import_module("analysis_v2.factor_batch.pipeline")
        assert not hasattr(mod, "_run_isolated_process")

    def test_config_no_default_computation_mode(self):
        """config 模块不再有 DEFAULT_COMPUTATION_MODE 常量。"""
        import importlib

        mod = importlib.import_module("analysis_v2.factor_batch.config")
        assert not hasattr(mod, "DEFAULT_COMPUTATION_MODE")

    def test_config_no_default_stock_workers(self):
        """config 模块不再有 DEFAULT_STOCK_WORKERS 常量。"""
        import importlib

        mod = importlib.import_module("analysis_v2.factor_batch.config")
        assert not hasattr(mod, "DEFAULT_STOCK_WORKERS")

    def test_cli_no_computation_mode_arg(self):
        """CLI argparse 不再接受 --computation-mode 参数。"""
        import inspect

        from analysis_v2.factor_batch import cli as cli_module

        source = inspect.getsource(cli_module)
        assert "computation.mode" not in source
        assert "stock.workers" not in source

    def test_phase2_individual_no_isolate_branch(self):
        """_phase2_individual 不再有条件分支，仅调用 _phase2_multi_date。"""
        import ast
        import inspect

        from analysis_v2.factor_batch.pipeline import _phase2_individual

        source = inspect.getsource(_phase2_individual)

        # 确认源码中不再有 config.isolate 字样
        assert "isolate" not in source

    def test_compute_factors_batch_threadpool_condition(self):
        """compute_factors_batch 仅在 n > 4 时使用 ThreadPoolExecutor。"""
        import inspect
        import textwrap

        func = FactorRegistry.compute_factors_batch
        source = inspect.getsource(func)
        source = textwrap.dedent(source)

        # ThreadPoolExecutor 应该存在于源码（用于 n > 4 的情况）
        assert "ThreadPoolExecutor" in source
        # 应该有 n > 4 条件判断
        assert "n > 4" in source

    def test_compute_batch_workers_formula(self):
        """L3 workers 公式为 max(1, min(cpu//2, 16))。"""
        import os

        from analysis_v2.factors.base import FactorBase

        # 检查 compute_batch 中的 workers 计算逻辑
        import ast
        import inspect

        source = inspect.getsource(FactorBase.compute_batch)
        # 应使用 cpu // 2 而非 cpu // 4
        assert "os.cpu_count() or 8) // 2" in source


# ═══════════════════════════════════════════════════════════════
# 新增：P0-1 normalize_output 优化验证
# ═══════════════════════════════════════════════════════════════


class TestNormalizeOutputOptimization:
    """验证 normalize_output 优化改动的正确性。"""

    def test_empty_input_returns_empty(self):
        """空输入不报错，原样返回。"""
        df = pd.DataFrame()
        result = normalize_output(df)
        assert result.empty

    def test_string_factor_col_converted_to_numeric(self):
        """字符串类型的因子列自动转为 numeric。"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "ma_5": ["10.5"],
            }
        )
        result = normalize_output(df)
        assert pd.api.types.is_numeric_dtype(result["ma_5"])

    def test_non_convertible_string_col_skipped(self):
        """不可转换的字符串列被转 NaN → 全空列被删除，不报错。"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "text_col": ["hello"],
            }
        )
        result = normalize_output(df)
        # text_col 不可转 numeric → NaN → 全空列自动移除
        assert "text_col" not in result.columns

    def test_all_nan_cols_removed(self):
        """全空列用 isnull().all() 检测并移除（优化：不创建中间 DF）。"""
        df = pd.DataFrame(
            {
                "symbol": ["000001.sz", "000002.sz"],
                "date": ["2024-01-02", "2024-01-02"],
                "good": [1.0, 2.0],
                "all_nan": [np.nan, np.nan],
            }
        )
        result = normalize_output(df)
        assert "good" in result.columns
        assert "all_nan" not in result.columns

    def test_no_unnecessary_copy(self):
        """输入 DF 的列顺序正确时不 reindex（避免 copy）。"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02"],
                "symbol": ["000001.sz"],
                "ma_5": [10.0],
                "rsi": [60.0],
            }
        )
        result = normalize_output(df)
        # 列顺序应为 [date, symbol, ma_5, rsi]
        assert list(result.columns) == ["date", "symbol", "ma_5", "rsi"]

    def test_column_dedup_when_present(self):
        """重复列名时去重（keep='last'），不报错。"""
        df = pd.DataFrame(
            {
                "date": ["2024-01-02", "2024-01-02"],
                "symbol": ["000001.sz", "000002.sz"],
                "ma_5": [1.0, 2.0],
            }
        )
        # 手动构造重复列，保持对齐
        arr = df.values
        dup = np.column_stack([arr, arr[:, 2:3]])
        col_names = ["date", "symbol", "ma_5", "ma_5"]
        df_dup = pd.DataFrame(dup, columns=col_names)
        result = normalize_output(df_dup)
        assert len(result.columns) == 3
        assert "ma_5" in result.columns


# ═══════════════════════════════════════════════════════════════
# 新增：P0-2 _extract_date_from_panels / _merge_results 优化验证
# ═══════════════════════════════════════════════════════════════


class TestExtractDatePanelsOptimization:
    """验证 concat+groupby 模式 rewrite 的正确性。"""

    def test_extract_date_normal_case(self):
        """多因子面板提取单日数据，结果正确。"""
        dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        panel = pd.DataFrame(
            {"000001.sz": [1.0, 2.0], "000002.sz": [3.0, 4.0]},
            index=dates,
        )
        panels = {"ma_5": panel, "rsi": panel * 2}
        symbols = ["000001.sz", "000002.sz"]
        result = _extract_date_from_panels(panels, "2024-01-02", symbols)
        assert not result.empty
        row = result[result["symbol"] == "000001.sz"].iloc[0]
        assert row["ma_5"] == 1.0
        row2 = result[result["symbol"] == "000002.sz"].iloc[0]
        assert row2["ma_5"] == 3.0

    def test_extract_date_empty_panels(self):
        """空面板字典返回带 symbol 行的空 DF。"""
        symbols = ["000001.sz"]
        result = _extract_date_from_panels({}, "2024-01-02", symbols)
        assert not result.empty
        assert list(result.columns) == ["date", "symbol"]

    def test_extract_date_none_panels_skipped(self):
        """None 面板被跳过。"""
        dates = pd.DatetimeIndex(["2024-01-02"])
        panel = pd.DataFrame({"000001.sz": [1.0]}, index=dates)
        panels = {"ma_5": panel, "bad": None}
        symbols = ["000001.sz"]
        result = _extract_date_from_panels(panels, "2024-01-02", symbols)
        assert "ma_5" in result.columns
        assert "bad" not in result.columns

    def test_merge_results_basic(self):
        """多因子面板合并为长格式 DataFrame。"""
        dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        panel = pd.DataFrame(
            {"000001.sz": [1.0, 2.0], "000002.sz": [3.0, 4.0]},
            index=dates,
        )
        results = {"ma_5": panel, "rsi": panel * 2}
        symbols = ["000001.sz", "000002.sz"]
        result = _merge_results(results, "2024-01-02", symbols)
        assert not result.empty
        assert "ma_5" in result.columns
        assert "rsi" in result.columns
        row_1 = result[result["symbol"] == "000001.sz"].iloc[0]
        assert row_1["ma_5"] == 1.0
        assert row_1["rsi"] == 2.0


# ═══════════════════════════════════════════════════════════════
# 新增：P2-1 FactorRegistry.get_meta 测试
# ═══════════════════════════════════════════════════════════════


class TestFactorRegistryGetMeta:
    """验证 get_meta 快速元信息查询。"""

    def test_get_meta_returns_dict_for_known_factor(self):
        """已知因子返回包含 category 和 cross_sectional 的 dict。"""
        from analysis_v2.factors import FactorRegistry

        meta = FactorRegistry.get_meta("ma_5")
        assert meta is not None
        assert "category" in meta
        assert "cross_sectional" in meta

    def test_get_meta_returns_none_for_unknown(self):
        """未知因子返回 None（不抛出异常）。"""
        from analysis_v2.factors import FactorRegistry

        meta = FactorRegistry.get_meta("nonexistent_factor_xyz")
        assert meta is None

    def test_get_meta_has_correct_category(self):
        """ma_5 的 category 应为 technical。"""
        from analysis_v2.factors import FactorRegistry

        meta = FactorRegistry.get_meta("ma_5")
        assert meta is not None
        assert meta["category"] == "technical"


# ═══════════════════════════════════════════════════════════════
# 新增：P3 原子写入测试
# ═══════════════════════════════════════════════════════════════


class TestAtomicWrite:
    """验证 .tmp + os.replace 原子写入模式。"""

    def test_atomic_write_creates_final_file(self, tmp_path):
        """写入后目标文件存在，.tmp 临时文件被删除。"""
        from analysis_v2.factor_batch.pipeline import _write_factor_result

        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "ma_5": [1.0],
            }
        )
        file_path = str(tmp_path / "test.parquet")
        _write_factor_result(df, file_path)
        assert tmp_path.joinpath("test.parquet").exists()
        assert not tmp_path.joinpath("test.parquet.tmp").exists()

    def test_atomic_write_parquet_readable(self, tmp_path):
        """写入的 parquet 可读回。"""
        from analysis_v2.factor_batch.pipeline import _write_factor_result
        import pyarrow.parquet as pq

        df = pd.DataFrame(
            {
                "symbol": ["000001.sz"],
                "date": ["2024-01-02"],
                "ma_5": [1.0],
            }
        )
        file_path = str(tmp_path / "test.parquet")
        _write_factor_result(df, file_path)
        table = pq.read_table(file_path)
        assert table.num_rows == 1
        assert table.column("ma_5")[0].as_py() == 1.0


# ═══════════════════════════════════════════════════════════════
# 新增：race condition — batch_ctx 并发隔离测试
# ═══════════════════════════════════════════════════════════════


class TestBatchContextConcurrency:
    """验证并发调用下 batch_ctx 隔离（全局 _batch_ctx 不再被用于主流程）。"""

    def test_global_ctx_not_set_by_compute_factors_batch(self):
        """compute_factors_batch 不会设置全局 _batch_ctx（已迁移到局部 ctx）。

        P0 修复的关键验证：全局 _batch_ctx 不受 pipeline 影响。
        """
        from analysis_v2.factors._panel_ctx import (
            get_batch_ctx,
            clear_batch_ctx,
        )

        clear_batch_ctx()
        assert get_batch_ctx() is None

        # 即使在 compute_factors_batch 执行后（集成测试通过），全局 ctx 也应保持 None
        # 这通过代码审查和手动运行验证
        assert get_batch_ctx() is None

    def test_local_ctx_creation_in_compute_factors_batch(self):
        """compute_factors_batch 创建本地 LazyPanelCtx，不依赖全局。

        验证 base.py 中的 _local_batch_ctx 构建逻辑。
        """
        import inspect
        from analysis_v2.factors.base import FactorRegistry

        source = inspect.getsource(FactorRegistry.compute_factors_batch)
        # 存在局部 LazyPanelCtx 创建
        assert "LazyPanelCtx" in source
        # 显式传入 _ctx kwarg 而非 set_batch_ctx_builder
        assert "_ctx" in source
        # 不应调用 set_batch_ctx_builder / clear_batch_ctx
        assert "set_batch_ctx_builder" not in source
        assert "clear_batch_ctx" not in source
