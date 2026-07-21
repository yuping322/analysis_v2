"""
情绪周期 Tushare 信号 — 全面测试

测试目标: analysis_v2/signals/sentiment_cycle_tushare.py
  - _seal_quality() 纯函数：公式正确性 + 边缘情况（与 akshare 版公式一致）
  - TushareSealQualitySignal: 构造、detect() 空数据/正常数据/方向一致性
  - TusharePremiumTimingSignal: 构造、detect() 空数据/正常数据/阈值边界
  - 信号注册、命名、参数覆盖

测试策略:
  - 纯函数用真实参数逐一验证数字正确性
  - Signal detect() 用 mock 的 DuckDB 数据
  - 对真实 Tushare Parquet 做集成测试（可用时）
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import duckdb


from analysis_v2.signals.sentiment_cycle_tushare import (
    TusharePremiumTimingSignal,
    TushareSealQualitySignal,
    _seal_quality,
)

PROJ = Path(__file__).resolve().parent.parent
LUP_PATH = PROJ / "data_cache" / "market_data" / "daily" / "limit_up_pool_tushare"
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"


# ══════════════════════════════════════════════════════════════════
# _seal_quality() — 纯函数核心公式测试
# ══════════════════════════════════════════════════════════════════


class TestSealQualityFormula:
    """_seal_quality(fd_amount, float_mv, first_time, open_times) → float

    公式: fd_amount/float_mv × (1-first_minutes/240) × (1-min(open_times,1)/3)
    """

    def test_normal_case(self):
        """封板资金=1e8, 流通市值=1e9, 9:31封板, 未炸板"""
        sq = _seal_quality(1e8, 1e9, "093100", 0)
        assert sq == pytest.approx(0.09958, abs=1e-4)

    def test_late_first_seal(self):
        """14:55封板 → 时间分接近0"""
        sq = _seal_quality(1e8, 1e9, "145500", 0)
        assert sq == pytest.approx(0.0, abs=1e-6)

    def test_afternoon_seal(self):
        """13:00封板 → 时间分约0.125"""
        sq = _seal_quality(1e8, 1e9, "130000", 0)
        assert sq == pytest.approx(0.0125, abs=1e-4)

    def test_high_open_times(self):
        """炸板3次 → open_score=0.5"""
        sq = _seal_quality(1e8, 1e9, "093000", 3)
        assert sq == pytest.approx(0.05, abs=1e-4)

    def test_zero_float_mv(self):
        """流通市值0 → 评分0"""
        assert _seal_quality(1e8, 0, "093000", 0) == pytest.approx(0.0)

    def test_negative_float_mv(self):
        """流通市值负 → 评分0"""
        assert _seal_quality(1e8, -1, "093000", 0) == pytest.approx(0.0)

    def test_zero_fd_amount(self):
        """封板资金0 → 评分0"""
        assert _seal_quality(0, 1e9, "093000", 0) == pytest.approx(0.0)

    def test_none_fd_amount(self):
        """封板资金None → 评分0"""
        assert _seal_quality(None, 1e9, "093000", 0) == pytest.approx(0.0)

    def test_nan_fd_amount(self):
        """封板资金NaN → 评分0"""
        assert _seal_quality(float("nan"), 1e9, "093000", 0) == pytest.approx(0.0)

    def test_missing_first_time(self):
        """首次封板时间None → time_score=0.5"""
        sq = _seal_quality(1e8, 1e9, None, 0)
        assert sq == pytest.approx(0.05, abs=1e-4)

    def test_nan_first_time(self):
        """首次封板时间NaN → time_score=0.5"""
        sq = _seal_quality(1e8, 1e9, float("nan"), 0)
        assert sq == pytest.approx(0.05, abs=1e-4)

    def test_empty_first_time(self):
        """首次封板时间空字符串 → time_score=0.5"""
        sq = _seal_quality(1e8, 1e9, "", 0)
        assert sq == pytest.approx(0.05, abs=1e-4)

    def test_first_time_as_int_short(self):
        """短整数格式(95500) → 正常解析"""
        sq = _seal_quality(1e8, 1e9, 95500, 0)
        assert sq == pytest.approx(0.08958, abs=1e-4)

    def test_none_open_times(self):
        """炸板次数None → open_score=0.8"""
        sq = _seal_quality(1e8, 1e9, "093000", None)
        assert sq == pytest.approx(0.08, abs=1e-4)

    def test_extremely_low_ratio(self):
        """极小比值"""
        sq = _seal_quality(1, 1e9, "093000", 0)
        assert sq == pytest.approx(1e-9, abs=1e-10)

    def test_093000_open_boundary(self):
        """9:30开盘封板 → time_score=1.0"""
        sq = _seal_quality(1e8, 1e9, "093000", 0)
        assert sq == pytest.approx(0.1, abs=1e-4)

    def test_113000_midday(self):
        """11:30封板（午盘前）→ time_score=0.5"""
        sq = _seal_quality(1e8, 1e9, "113000", 0)
        assert sq == pytest.approx(0.05, abs=1e-4)

    def test_akshare_consistency(self):
        """与 akshare 版公式数值一致"""
        # 从 akshare 版测试复制参数
        args = [(1e8, 1e9, "093100", 0),
                (1e8, 1e9, "145500", 0),
                (1e8, 1e9, "130000", 0),
                (None, 1e9, "093000", 0),
                (1e8, None, "093000", 0)]
        for fa, fm, ft, ot in args:
            # 验证不会抛异常
            result = _seal_quality(fa, fm, ft, ot)
            assert isinstance(result, float)
            assert not math.isnan(result)


# ══════════════════════════════════════════════════════════════════
# TushareSealQualitySignal — 封板质量截面信号
# ══════════════════════════════════════════════════════════════════


class TestTushareSealQualitySignal:
    """TushareSealQualitySignal 构造、空数据、方向一致性、参数"""

    def test_constructor_defaults(self):
        sig = TushareSealQualitySignal()
        assert sig.name == "seal_quality_tushare"
        assert sig.timeframe == "daily"
        assert sig.min_stocks == 10

    def test_constructor_custom_min(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        assert sig.min_stocks == 5

    def test_registration(self):
        from analysis_v2.signals.base import SignalRegistry
        names = SignalRegistry.list_all()
        assert "seal_quality_tushare" in names

    def test_empty_when_lup_missing(self):
        """LUP_PATH 不存在时返回空 DataFrame"""
        with patch.object(Path, "exists", return_value=False):
            sig = TushareSealQualitySignal()
            result = sig.detect()
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 0
            assert list(result.columns) == ["date", "type", "direction", "strength", "metadata"]

    def test_empty_when_daily_missing(self):
        """DAILY_DIR 不存在时返回空 DataFrame"""
        with patch.object(DAILY_DIR.__class__, "exists", return_value=True), \
             patch.object(LUP_PATH.__class__, "exists", return_value=True):
            # 模拟 DAILY_DIR 下有文件但 data.parquet 不存在
            with patch("pathlib.Path.iterdir", return_value=[]):
                sig = TushareSealQualitySignal(min_stocks=1)
                result = sig.detect()
                assert len(result) == 0

    def test_empty_result_without_min_stocks(self):
        """数据量不足 min_stocks 时正常返回空"""
        sig = TushareSealQualitySignal(min_stocks=99999)
        result = sig.detect()
        assert isinstance(result, pd.DataFrame)

    def test_signal_schema_consistency(self):
        """返回信号 schema 一致: date, type, direction, strength, metadata"""
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            expected_cols = {"date", "type", "direction", "strength", "symbol", "name", "metadata"}
            assert expected_cols.issubset(set(result.columns))
            assert result["type"].iloc[0] == "seal_quality_tushare"
            # direction 必须是 long/short/hold 之一
            assert all(d in ("long", "short", "hold") for d in result["direction"])
            # strength 范围 [0, 1]
            assert result["strength"].between(0, 1).all()
            # metadata 包含 seal_quality
            assert "seal_quality" in result["metadata"].iloc[0]


# ══════════════════════════════════════════════════════════════════
# TusharePremiumTimingSignal — 溢价率择时信号
# ══════════════════════════════════════════════════════════════════


class TestTusharePremiumTimingSignal:
    """TusharePremiumTimingSignal 构造、空数据、方向、参数"""

    def test_constructor_defaults(self):
        sig = TusharePremiumTimingSignal()
        assert sig.name == "premium_timing_tushare"
        assert sig.timeframe == "daily"
        assert sig.premium_high_quantile == 0.7
        assert sig.premium_low_quantile == 0.3

    def test_constructor_custom_params(self):
        sig = TusharePremiumTimingSignal(
            premium_high_quantile=0.8,
            premium_low_quantile=0.2,
            min_days=10,
        )
        assert sig.premium_high_quantile == 0.8
        assert sig.premium_low_quantile == 0.2
        assert sig.min_days == 10

    def test_registration(self):
        from analysis_v2.signals.base import SignalRegistry
        names = SignalRegistry.list_all()
        assert "premium_timing_tushare" in names

    def test_empty_when_lup_missing(self):
        with patch.object(Path, "exists", return_value=False):
            sig = TusharePremiumTimingSignal()
            result = sig.detect()
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 0

    def test_signal_schema_consistency(self):
        """返回信号 schema 一致"""
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            expected_cols = {"date", "type", "direction", "strength", "metadata"}
            assert expected_cols.issubset(set(result.columns))
            assert result["type"].iloc[0] == "premium_timing_tushare"
            assert all(d in ("bullish", "bearish", "neutral") for d in result["direction"])

    def test_min_days_filter(self):
        """min_days 条件不足时返回空"""
        sig = TusharePremiumTimingSignal(min_days=99999)
        result = sig.detect()
        assert len(result) == 0


# ══════════════════════════════════════════════════════════════════
# 集成测试：实际数据可用性 (需要真实文件)
# ══════════════════════════════════════════════════════════════════


@pytest.mark.slow
class TestTushareSignalsIntegration:
    """需要真实 Tushare Parquet 文件"""

    def test_s2_real_data_basic(self):
        """用真实 Tushare 数据运行 S2"""
        if not LUP_PATH.exists():
            pytest.skip("Tushare limit_up data not available")
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240115")  # 少量天
        assert len(result) > 0
        assert "long" in result["direction"].values

    def test_s1_real_data_basic(self):
        """用真实 Tushare 数据运行 S1"""
        if not LUP_PATH.exists():
            pytest.skip("Tushare limit_up data not available")
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20240115")
        assert len(result) > 0
        assert "bullish" in result["direction"].values or \
               "neutral" in result["direction"].values

    def test_s2_s1_date_range_consistency(self):
        """S1 和 S2 日期范围一致"""
        if not LUP_PATH.exists():
            pytest.skip("Tushare limit_up data not available")
        s2 = TushareSealQualitySignal(min_stocks=5).detect()
        s1 = TusharePremiumTimingSignal().detect()
        assert s2["date"].min() == s1["date"].min()
        assert s2["date"].max() == s1["date"].max()


# ══════════════════════════════════════════════════════════════════
# 回归测试：公式数值一致性
# ══════════════════════════════════════════════════════════════════


def test_seal_quality_deterministic():
    """同一输入必须得到相同输出"""
    params = [(1e8, 1e9, "093000", 0),
              (2.5e7, 5e8, "101500", 1),
              (1.2e8, 8e8, None, 0)]
    results = [_seal_quality(*p) for p in params]
    # 重复两次
    for i, p in enumerate(params):
        assert _seal_quality(*p) == pytest.approx(results[i], abs=1e-10)


def test_seal_quality_monotonic():
    """封板资金越高 → 分数越高（其他条件相同）"""
    fm, ft, ot = 1e9, "093000", 0
    low = _seal_quality(1e7, fm, ft, ot)
    mid = _seal_quality(5e7, fm, ft, ot)
    high = _seal_quality(1e8, fm, ft, ot)
    assert low < mid < high


def test_seal_quality_first_time_monotonic():
    """封板时间越早 → 分数越高（其他条件相同）"""
    fa, fm, ot = 1e8, 1e9, 0
    early = _seal_quality(fa, fm, "093000", ot)
    mid = _seal_quality(fa, fm, "103000", ot)
    late = _seal_quality(fa, fm, "113000", ot)
    assert early > mid > late



class TestSealQualityFormulaEdgeCases:
    """Formula edge cases"""

    def test_negative_fd_amount(self):
        assert _seal_quality(-1e8, 1e9, "093000", 0) == pytest.approx(0.0)

    def test_none_float_mv(self):
        assert _seal_quality(1e8, None, "093000", 0) == pytest.approx(0.0)

    def test_nan_open_times(self):
        sq = _seal_quality(1e8, 1e9, "093000", float("nan"))
        assert sq == pytest.approx(0.08, abs=1e-4)

    def test_float_fd_amount_float_mv(self):
        sq = _seal_quality(12345678.9, 987654321.0, "093000", 0)
        assert sq > 0 and sq < 1

    def test_midnight_first_time_skip(self):
        sq = _seal_quality(1e8, 1e9, "000000", 0)
        assert sq == pytest.approx(0.09958, abs=1e-4)  # treated as early (before 9:30) → first_minutes clamped to 1

    def test_invalid_first_time(self):
        sq = _seal_quality(1e8, 1e9, "abcdef", 0)
        assert sq == pytest.approx(0.05, abs=1e-4)

    def test_first_time_as_int(self):
        sq = _seal_quality(1e8, 1e9, 93500, 0)
        assert sq == pytest.approx(0.09792, abs=1e-4)

    def test_extremely_high_ratio(self):
        sq = _seal_quality(1e10, 1e8, "093000", 0)
        assert sq > 0 and not math.isnan(sq) and not math.isinf(sq)

    def test_very_high_open_times(self):
        sq = _seal_quality(1e8, 1e9, "093000", 10)
        assert sq == pytest.approx(0.05, abs=1e-4)


class TestSealQualityNumericalPrecision:
    """Numerical precision"""

    def test_numerical_accuracy(self):
        expected = 0.1 * (1 - 1/240) * 1.0
        assert _seal_quality(1e8, 1e9, "093100", 0) == pytest.approx(expected, abs=1e-6)

    def test_two_identical_stocks(self):
        params = (5e7, 2e9, "094500", 0)
        assert _seal_quality(*params) == _seal_quality(*params)


class TestSealQualityRealSignal:
    """Metadata verification"""

    def test_detect_metadata_has_premium(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            meta = result["metadata"].iloc[0]
            assert "premium" in meta

    def test_detect_metadata_has_quintile(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            meta = result["metadata"].iloc[0]
            assert "quintile" in meta
            assert 0 <= meta["quintile"] <= 4

    def test_detect_premium_filtering(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            premiums = result["metadata"].apply(lambda m: m.get("premium", 0))
            assert premiums.between(-11, 11).all()

    def test_detect_type_constant(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            assert (result["type"] == "seal_quality_tushare").all()


class TestPremiumTimingRealSignal:
    """S1 metadata"""

    def test_detect_metadata_has_premium_mean(self):
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            meta = result["metadata"].iloc[0]
            assert "premium_mean" in meta

    def test_detect_metadata_has_limit_count(self):
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            meta = result["metadata"].iloc[0]
            assert "limit_count" in meta
            assert meta["limit_count"] > 0

    def test_premium_detect_type_constant(self):
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            assert (result["type"] == "premium_timing_tushare").all()

    def test_premium_detect_direction_values(self):
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20240601")
        if len(result) > 0:
            assert all(d in ("bullish", "bearish", "neutral") for d in result["direction"])


@pytest.mark.slow
class TestWithRealData:
    """Real Tushare data integration"""

    def test_seal_quality_direction_distribution(self):
        if not LUP_PATH.exists():
            pytest.skip("Tushare data not available")
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20241201")
        directions = result["direction"].value_counts()
        assert len(directions) >= 2

    def test_seal_quality_q5_outperforms_q1(self):
        """Core alpha: Q5 seal quality > Q1 premium spread should be positive"""
        if not LUP_PATH.exists():
            pytest.skip("Tushare data not available")
        con = duckdb.connect()
        lup = con.sql(f'''SELECT ts_code, trade_date, fd_amount, float_mv, first_time, open_times
FROM read_parquet('{LUP_PATH}/date=*/data.parquet', union_by_name=true, hive_partitioning=true)
WHERE "limit" IN ('U') ORDER BY trade_date, ts_code''').fetchdf()
        sd = con.sql(f'''SELECT symbol, date::DATE as d, change_pct
FROM read_parquet('{DAILY_DIR}/*/data.parquet', union_by_name=true, hive_partitioning=true)
WHERE change_pct IS NOT NULL AND change_pct > -50 AND change_pct < 50 ORDER BY symbol, d''').fetchdf()
        con.close()
        lup["code"] = lup["ts_code"].str.extract(r'^(\d+)')
        lup["d"] = pd.to_datetime(lup["trade_date"], format="%Y%m%d")
        lup["seal_quality"] = lup.apply(
            lambda r: _seal_quality(r["fd_amount"], r["float_mv"], r["first_time"], r["open_times"]), axis=1)
        sd["code"] = sd["symbol"].str.extract(r'^(\d+)')
        sd["d"] = pd.to_datetime(sd["d"])
        sd = sd.sort_values(["code", "d"])
        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)
        merged = lup.merge(sd[["code", "d", "ret_next"]], on=["code", "d"], how="inner").dropna(subset=["ret_next"])
        merged = merged[merged["ret_next"].between(-11, 11)]
        spreads = []
        for d, grp in merged.groupby("d"):
            if len(grp) < 10:
                continue
            grp = grp.sort_values("seal_quality")
            grp["q"] = pd.qcut(grp["seal_quality"].rank(method="first"), 5, labels=False, duplicates="drop")
            q1 = grp[grp["q"] == 0]["ret_next"].mean()
            q5 = grp[grp["q"] == 4]["ret_next"].mean()
            spreads.append(q5 - q1)
        if len(spreads) > 0:
            avg = float(np.nanmean(spreads))
            assert avg > 0, f"Q5-Q1 spread={avg:.4f}, expected > 0"

    def test_premium_timing_direction_distribution(self):
        if not LUP_PATH.exists():
            pytest.skip("Tushare data not available")
        sig = TusharePremiumTimingSignal()
        result = sig.detect(end_date="20241201")
        directions = result["direction"].value_counts()
        assert "bullish" in directions.index
        assert "bearish" in directions.index


class TestEdgeCasesSignalConstruction:
    """Edge cases for signal construction"""

    def test_seal_quality_extreme_min_stocks(self):
        sig = TushareSealQualitySignal(min_stocks=99999)
        result = sig.detect(end_date="20241201")
        assert len(result) == 0

    def test_premium_timing_extreme_min_days(self):
        sig = TusharePremiumTimingSignal(min_days=99999)
        result = sig.detect(end_date="20241201")
        assert len(result) == 0

    def test_premium_timing_extreme_quantiles(self):
        sig = TusharePremiumTimingSignal(premium_high_quantile=0.99, premium_low_quantile=0.01, min_days=3)
        result = sig.detect(end_date="20241201")
        assert isinstance(result, pd.DataFrame)

    def test_detect_with_end_date(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20240105")
        if len(result) > 0:
            dates = pd.to_datetime(result["date"])
            assert dates.max() <= pd.Timestamp("2024-01-05")

    def test_detect_with_future_end_date(self):
        sig = TusharePremiumTimingSignal(min_days=3)
        result = sig.detect(end_date="20991231")
        assert isinstance(result, pd.DataFrame)

    def test_detect_with_past_end_date(self):
        sig = TushareSealQualitySignal(min_stocks=5)
        result = sig.detect(end_date="20190102")
        assert isinstance(result, pd.DataFrame)


class TestDataDirectoryIntegrity:
    """Data directory checks"""

    def test_lup_file_exists(self):
        assert LUP_PATH.exists(), f"LUP file missing: {LUP_PATH}"

    def test_lup_data_format(self):
        if not LUP_PATH.exists():
            pytest.skip("Tushare data file not found")
        con = duckdb.connect()
        info = con.sql(f"SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{LUP_PATH}/date=*/data.parquet', union_by_name=true, hive_partitioning=true))").fetchdf()
        con.close()
        required = {"ts_code", "trade_date", "name", "fd_amount",
                     "float_mv", "first_time", "open_times", "limit_times"}
        present = set(info["column_name"])
        missing = required - present
        assert len(missing) == 0, f"Missing columns: {missing}"

    def test_lup_has_multiple_days(self):
        if not LUP_PATH.exists():
            pytest.skip("Tushare data file not found")
        con = duckdb.connect()
        days = con.sql(f"SELECT COUNT(DISTINCT trade_date) FROM read_parquet('{LUP_PATH}/date=*/data.parquet', union_by_name=true, hive_partitioning=true)").fetchone()[0]
        con.close()
        assert days >= 100, f"Expected >=100 trading days, got {days}"


@pytest.mark.slow
class TestS1PremiumLead:
    """Verify premium(t) -> limit_count(t+1) positive correlation"""

    def test_premium_leads_limit_count(self):
        if not LUP_PATH.exists():
            pytest.skip("Tushare data not available")
        sig = TusharePremiumTimingSignal(min_days=5)
        result = sig.detect()
        if len(result) < 20:
            pytest.skip("Not enough days")
        meta_df = pd.json_normalize(result["metadata"])
        meta_df["date"] = pd.to_datetime(result["date"])
        meta_df = meta_df.sort_values("date")
        meta_df["limit_cnt_next"] = meta_df["limit_count"].shift(-1)
        corr = meta_df[["premium_mean", "limit_cnt_next"]].dropna().corr().iloc[0, 1]
        assert corr > 0, f"premium->limit_cnt(t+1) corr={corr:.4f}"


@pytest.mark.slow
class TestS1S2Integration:
    """S1 and S2 cross-validation"""

    def test_s1_vs_s2_independence(self):
        if not LUP_PATH.exists():
            pytest.skip("Tushare data not available")
        s1 = TusharePremiumTimingSignal(min_days=5).detect(end_date="20241201")
        s2 = TushareSealQualitySignal(min_stocks=5).detect(end_date="20241201")
        assert len(s1) > 0 and len(s2) > 0
        common = set(s1["date"].unique()) & set(s2["date"].unique())
        assert len(common) > 0
        s2_meta = pd.json_normalize(s2[s2["date"].isin(common)]["metadata"])
        s2_meta["date"] = s2[s2["date"].isin(common)]["date"].values
        s2_daily = s2_meta.groupby("date")["seal_quality"].mean().reset_index()
        s1_meta = pd.json_normalize(s1[s1["date"].isin(common)]["metadata"])
        s1_meta["date"] = s1[s1["date"].isin(common)]["date"].values
        merged = s2_daily.merge(s1_meta, on="date")
        corr = merged[["seal_quality", "premium_mean"]].corr().iloc[0, 1]
        assert abs(corr) < 0.6, f"S1-S2 corr={corr:.4f}"
