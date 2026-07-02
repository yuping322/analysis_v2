"""
刁钻角度边界条件测试用例 - 第二批次

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度（第二批）：
1. 复杂波动率估计器的除零场景（Parkinson, Garman-Klass, Rogers-Satchell）
2. KDJ/WR 指标的 denominator=0 场景
3. cross_up/cross_down 信号函数的 NaN 传播场景

新增测试函数：
- parkinson_volatility, garman_klass_volatility, rogers_satchell_volatility
- parkinson_vol, garman_klass_vol
- kdj, wr
- cross_up, cross_down
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数：创建测试数据
# ─────────────────────────────────────────────────────────────────────────────


def _make_ohlcv(
    n: int,
    start_price: float = 100.0,
    volatility: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准 OHLCV DataFrame 用于测试。"""
    np.random.seed(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    returns = np.random.normal(0, volatility, n)
    close = pd.Series(start_price * (1 + returns).cumprod(), index=dates)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.abs(np.random.normal(1_000_000, 100_000, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: 复杂波动率估计器的除零场景
# ─────────────────────────────────────────────────────────────────────────────


class TestVolatilityEstimatorEdgeCases:
    """
    测试复杂波动率估计器在极端边界条件下的行为。

    这些函数使用 high/low 和 open/close 比值，当 high == low 时
    hl_ratio = high / low = inf，导致 log(hl_ratio) = inf。
    """

    def test_parkinson_volatility_high_equals_low(self):
        """
        测试 Parkinson 波动率在 high == low 时的行为。

        边界条件：high == low → hl_ratio = inf → log(inf) = inf
        预期行为：应返回 NaN 或 0，而非 inf 或报错
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        # high == low == close，全为恒定价格
        price = 100.0
        df = pd.DataFrame(
            {
                "high": [price] * 30,
                "low": [price] * 30,
                "close": [price] * 30,
            },
            index=dates,
        )

        from analysis_v2.indicators import parkinson_volatility

        result = parkinson_volatility(df["high"], df["low"], window=20)

        # 应该返回有效值（0或NaN），而非 inf
        assert not np.isinf(result.dropna()).any(), (
            "Parkinson 波动率在 high==low 时不应产生 inf"
        )
        # 恒定价格波动率应为0
        assert result.iloc[-1] == 0.0 or np.isnan(result.iloc[-1]), (
            f"恒定价格波动率应为0或NaN，实际: {result.iloc[-1]}"
        )

    def test_parkinson_vol_high_equals_low(self):
        """
        测试 parkinson_vol 在 high == low 时的行为。
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        high = pd.Series([price] * 30, index=dates)
        low = pd.Series([price] * 30, index=dates)

        from analysis_v2.indicators import parkinson_vol

        result = parkinson_vol(high, low, window=20)

        # 应该返回有效值
        assert not np.isinf(result.dropna()).any(), (
            "parkinson_vol 在 high==low 时不应产生 inf"
        )

    def test_garman_klass_volatility_high_equals_low(self):
        """
        测试 Garman-Klass 波动率在 high == low 时的行为。

        边界条件：high == low → hl_ratio = inf
        预期行为：应返回 NaN 或 0
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        df = pd.DataFrame(
            {
                "open": [price] * 30,
                "high": [price] * 30,
                "low": [price] * 30,
                "close": [price] * 30,
            },
            index=dates,
        )

        from analysis_v2.indicators import garman_klass_volatility

        result = garman_klass_volatility(
            df["open"], df["high"], df["low"], df["close"], window=20
        )

        # 应该返回有效值，而非 inf
        assert not np.isinf(result.dropna()).any(), (
            "Garman-Klass 波动率在 high==low 时不应产生 inf"
        )

    def test_garman_klass_vol_high_equals_low(self):
        """
        测试 garman_klass_vol 在 high == low 时的行为。
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        open_ = pd.Series([price] * 30, index=dates)
        high = pd.Series([price] * 30, index=dates)
        low = pd.Series([price] * 30, index=dates)
        close = pd.Series([price] * 30, index=dates)

        from analysis_v2.indicators import garman_klass_vol

        result = garman_klass_vol(open_, high, low, close, window=20)

        # 应该返回有效值
        assert not np.isinf(result.dropna()).any(), (
            "garman_klass_vol 在 high==low 时不应产生 inf"
        )

    def test_rogers_satchell_volatility_high_equals_low(self):
        """
        测试 Rogers-Satchell 波动率在 high == low 时的行为。

        边界条件：high == low → h/c = inf, h/o = inf
        预期行为：应返回 NaN 或 0
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        df = pd.DataFrame(
            {
                "open": [price] * 30,
                "high": [price] * 30,
                "low": [price] * 30,
                "close": [price] * 30,
            },
            index=dates,
        )

        from analysis_v2.indicators import rogers_satchell_volatility

        result = rogers_satchell_volatility(
            df["open"], df["high"], df["low"], df["close"], window=20
        )

        # 应该返回有效值，而非 inf
        assert not np.isinf(result.dropna()).any(), (
            "Rogers-Satchell 波动率在 high==low 时不应产生 inf"
        )

    def test_garman_klass_volatility_open_equals_close(self):
        """
        测试 Garman-Klass 波动率在 open == close 时的行为。

        边界条件：open == close → co_ratio = 1 → log(1) = 0
        预期行为：应正常计算
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        np.random.seed(42)
        base = 100.0
        # open 和 close 相等
        close_vals = [base * (1 + np.random.normal(0, 0.02)) for _ in range(30)]
        df = pd.DataFrame(
            {
                "open": close_vals,  # open = close
                "high": [v * 1.02 for v in close_vals],
                "low": [v * 0.98 for v in close_vals],
                "close": close_vals,
            },
            index=dates,
        )

        from analysis_v2.indicators import garman_klass_volatility

        result = garman_klass_volatility(
            df["open"], df["high"], df["low"], df["close"], window=20
        )

        # 应该返回有效值
        assert not np.isinf(result.dropna()).any(), (
            "Garman-Klass 波动率在 open==close 时不应产生 inf"
        )
        assert result.notna().any(), "应至少有一个有效值"

    def test_parkinson_volatility_zero_window(self):
        """
        测试 Parkinson 波动率在极小窗口时的行为。

        边界条件：window = 1
        预期行为：应返回有效值或 NaN
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "high": [100 * (1 + abs(np.random.normal(0, 0.01))) for _ in range(10)],
                "low": [100 * (1 - abs(np.random.normal(0, 0.01))) for _ in range(10)],
            },
            index=dates,
        )

        from analysis_v2.indicators import parkinson_volatility

        result = parkinson_volatility(df["high"], df["low"], window=1)

        # 应该返回结果，不应报错
        assert len(result) == len(df), "结果长度应与输入一致"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: KDJ/WR 指标的 denominator=0 场景
# ─────────────────────────────────────────────────────────────────────────────


class TestKDJWRDenominatorEdgeCases:
    """
    测试 KDJ 和 Williams %R 在 high == low 时的行为。

    KDJ: RSV = (close - low_n) / (high_n - low_n) * 100
    当 high_n == low_n 时，分母为 0

    WR: WR = (high_n - close) / (high_n - low_n) * -100
    当 high_n == low_n 时，分母为 0
    """

    def test_kdj_high_equals_low_all_bars(self):
        """
        测试 KDJ 在所有 K 线 high == low 时的行为。

        边界条件：high == low → high_n - low_n = 0
        预期行为：RSV 应返回 50（分母为0的特殊处理），而非 inf
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        high = pd.Series([price] * 30, index=dates)
        low = pd.Series([price] * 30, index=dates)
        close = pd.Series([price] * 30, index=dates)

        from analysis_v2.indicators import kdj

        k, d, j = kdj(high, low, close, n=9, m1=3, m2=3)

        # KDJ 应返回有效值
        assert not np.isinf(k.dropna()).any(), "K 不应产生 inf"
        assert not np.isinf(d.dropna()).any(), "D 不应产生 inf"
        assert not np.isinf(j.dropna()).any(), "J 不应产生 inf"
        # 高位区域应有有效值（RSN=0时返回50，即K=D=50，J=50）
        assert k.notna().any(), "应至少有一个有效的 K 值"

    def test_kdj_high_equals_low_partial(self):
        """
        测试 KDJ 在部分 K 线 high == low 时的行为。

        边界条件：部分 high == low
        预期行为：非零分母时期应正常计算
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        np.random.seed(42)

        # 前10根 K 线 high == low，后20根正常
        high_vals = [100.0] * 10 + [105 + i * 0.5 for i in range(20)]
        low_vals = [100.0] * 10 + [95 + i * 0.3 for i in range(20)]
        close_vals = [100.0 + i * 0.2 for i in range(30)]

        high = pd.Series(high_vals, index=dates)
        low = pd.Series(low_vals, index=dates)
        close = pd.Series(close_vals, index=dates)

        from analysis_v2.indicators import kdj

        k, d, j = kdj(high, low, close, n=9, m1=3, m2=3)

        # 应该返回有效值
        assert not np.isinf(k.dropna()).any(), "K 不应产生 inf"
        # 有效值应在 NaN 之后
        valid_k = k.dropna()
        assert len(valid_k) > 0, "应有有效 K 值"

    def test_wr_high_equals_low_all_bars(self):
        """
        测试 Williams %R 在所有 K 线 high == low 时的行为。

        边界条件：high == low → high_n - low_n = 0
        预期行为：应返回 NaN，而非 inf 或报错
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        price = 100.0
        high = pd.Series([price] * 30, index=dates)
        low = pd.Series([price] * 30, index=dates)
        close = pd.Series([price] * 30, index=dates)

        from analysis_v2.indicators import wr

        result = wr(high, low, close, window=14)

        # WR 应返回 NaN 而非 inf
        assert not np.isinf(result.dropna()).any(), "WR 不应产生 inf"
        # 前14个应该是 NaN（窗口不足），后面的也应该处理得当
        assert result.iloc[:13].isna().all(), "前13个 WR 值应为 NaN"

    def test_wr_high_equals_low_partial(self):
        """
        测试 Williams %R 在部分 K 线 high == low 时的行为。

        边界条件：部分 high == low
        预期行为：非零分母时期应正常计算
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")

        # 前10根 K 线 high == low，后20根正常
        high_vals = [100.0] * 10 + [105 + i * 0.5 for i in range(20)]
        low_vals = [100.0] * 10 + [95 + i * 0.3 for i in range(20)]
        close_vals = [100.0 + i * 0.2 for i in range(30)]

        high = pd.Series(high_vals, index=dates)
        low = pd.Series(low_vals, index=dates)
        close = pd.Series(close_vals, index=dates)

        from analysis_v2.indicators import wr

        result = wr(high, low, close, window=14)

        # 应该返回有效值
        assert not np.isinf(result.dropna()).any(), "WR 不应产生 inf"
        # 有效值应在 NaN 之后
        valid_wr = result.dropna()
        assert len(valid_wr) > 0, "应有有效 WR 值"

    def test_kdj_single_n_bar(self):
        """
        测试 KDJ 在 n=1 时的行为。

        边界条件：n=1 意味着每一天的 high/low/close 都参与计算
        预期行为：应正常计算
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        np.random.seed(42)
        high = pd.Series([100 + abs(np.random.normal(0, 2)) for _ in range(30)], index=dates)
        low = pd.Series([100 - abs(np.random.normal(0, 2)) for _ in range(30)], index=dates)
        close = pd.Series([100 + np.random.normal(0, 1) for _ in range(30)], index=dates)

        from analysis_v2.indicators import kdj

        k, d, j = kdj(high, low, close, n=1, m1=3, m2=3)

        # n=1 时，K 应该反映当天的 RSV
        assert len(k) == len(close), "K 长度应与输入一致"
        # K 值应该在 0-100 范围内（RSV 公式决定）
        assert k.dropna().between(0, 100).all(), "K 值应在 0-100 范围内"

    def test_wr_empty_input(self):
        """
        测试 Williams %R 在空输入时的行为。
        """
        from analysis_v2.indicators import wr

        empty_high = pd.Series([], dtype=float)
        empty_low = pd.Series([], dtype=float)
        empty_close = pd.Series([], dtype=float)

        result = wr(empty_high, empty_low, empty_close, window=14)

        assert result.empty, "空输入应返回空 Series"

    def test_kdj_empty_input(self):
        """
        测试 KDJ 在空输入时的行为。
        """
        from analysis_v2.indicators import kdj

        empty_high = pd.Series([], dtype=float)
        empty_low = pd.Series([], dtype=float)
        empty_close = pd.Series([], dtype=float)

        k, d, j = kdj(empty_high, empty_low, empty_close, n=9, m1=3, m2=3)

        assert k.empty and d.empty and j.empty, "空输入应返回空 Series"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: cross_up/cross_down 信号函数的 NaN 传播场景
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossSignalNaNPropagation:
    """
    测试 cross_up 和 cross_down 在 NaN 值存在时的行为。

    cross_up 实现：(series1 > series2) & (series1.shift(1) <= series2.shift(1))
    当 series 中有 NaN 时，shift 会传播 NaN，可能导致信号错误。
    """

    def test_cross_up_with_nan_in_series1(self):
        """
        测试 cross_up 在 series1 含 NaN 时的行为。

        边界条件：series1 中间有 NaN
        预期行为：NaN 位置不应产生错误的 True 信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([10.0, 11.0, np.nan, 13.0, 14.0, 15.0, 14.0, 13.0, 12.0, 11.0], index=dates)
        series2 = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=dates)

        from analysis_v2.indicators import cross_up

        result = cross_up(series1, series2)

        # NaN 位置不应产生 True 信号
        assert not result.iloc[2], "NaN 位置不应产生上穿信号"
        # 整体应有合理的 True/False 分布
        assert result.dtype == bool, "结果应为布尔类型"

    def test_cross_down_with_nan_in_series2(self):
        """
        测试 cross_down 在 series2 含 NaN 时的行为。

        边界条件：series2 中间有 NaN
        预期行为：NaN 位置不应产生错误的 True 信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=dates)
        series2 = pd.Series([10.0, 10.0, 10.0, np.nan, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=dates)

        from analysis_v2.indicators import cross_down

        result = cross_down(series1, series2)

        # NaN 位置不应产生 True 信号
        assert not result.iloc[3], "NaN 位置不应产生下穿信号"

    def test_cross_up_consecutive_nan(self):
        """
        测试 cross_up 在连续 NaN 时的行为。

        边界条件：series1 有连续 NaN
        预期行为：连续 NaN 期间不应产生信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([10.0, np.nan, np.nan, np.nan, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0], index=dates)
        series2 = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=dates)

        from analysis_v2.indicators import cross_up

        result = cross_up(series1, series2)

        # 连续 NaN 位置不应产生 True 信号
        assert not result.iloc[1:4].any(), "连续 NaN 期间不应产生信号"
        # NaN 之后的上穿应该正常
        assert result.iloc[5], "第6个位置应有上穿信号（14 > 10）"

    def test_cross_down_both_series_nan(self):
        """
        测试 cross_down 在两 series 都有 NaN 时的行为。

        边界条件：两个 series 都有 NaN
        预期行为：NaN 位置不应产生信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([15.0, np.nan, 13.0, 12.0, 11.0, np.nan, 9.0, 8.0, 7.0, 6.0], index=dates)
        series2 = pd.Series([10.0, 10.0, np.nan, 10.0, 10.0, 10.0, np.nan, 10.0, 10.0, 10.0], index=dates)

        from analysis_v2.indicators import cross_down

        result = cross_down(series1, series2)

        # NaN 位置不应产生 True 信号
        assert not result.iloc[1], "NaN 位置不应产生信号"
        assert not result.iloc[5], "NaN 位置不应产生信号"

    def test_cross_up_first_element_nan(self):
        """
        测试 cross_up 在首个元素为 NaN 时的行为。

        边界条件：series1 首元素为 NaN
        预期行为：首元素不应产生信号（需要 shift(1)）
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([np.nan, 11.0, 12.0, 13.0, 14.0, 15.0, 14.0, 13.0, 12.0, 11.0], index=dates)
        series2 = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=dates)

        from analysis_v2.indicators import cross_up

        result = cross_up(series1, series2)

        # 第一个位置不应产生信号（shift 后为 NaN）
        assert not result.iloc[0], "首个位置不应产生上穿信号"

    def test_cross_down_last_element_nan(self):
        """
        测试 cross_down 在末尾元素为 NaN 时的行为。

        边界条件：series1 末尾元素为 NaN
        预期行为：末尾 NaN 不应影响前面的信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, np.nan], index=dates)
        series2 = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=dates)

        from analysis_v2.indicators import cross_down

        result = cross_down(series1, series2)

        # 最后一个位置为 NaN，不应产生信号
        assert not result.iloc[9], "末尾 NaN 不应产生信号"
        # 应该检测到下穿
        assert result.iloc[5], "第6个位置应有下穿信号（10 < 11）"

    def test_cross_up_identical_series(self):
        """
        测试 cross_up 在两 series 完全相同时的行为。

        边界条件：series1 == series2 全程
        预期行为：不应产生任何信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([10.0] * 10, index=dates)
        series2 = pd.Series([10.0] * 10, index=dates)

        from analysis_v2.indicators import cross_up

        result = cross_up(series1, series2)

        # 完全相同不应产生上穿
        assert not result.any(), "完全相同的两 series 不应产生上穿信号"

    def test_cross_down_identical_series(self):
        """
        测试 cross_down 在两 series 完全相同时的行为。

        边界条件：series1 == series2 全程
        预期行为：不应产生任何信号
        """
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        series1 = pd.Series([10.0] * 10, index=dates)
        series2 = pd.Series([10.0] * 10, index=dates)

        from analysis_v2.indicators import cross_down

        result = cross_down(series1, series2)

        # 完全相同不应产生下穿
        assert not result.any(), "完全相同的两 series 不应产生下穿信号"

    def test_cross_up_empty_series(self):
        """
        测试 cross_up 在空 series 时的行为。
        """
        from analysis_v2.indicators import cross_up

        empty1 = pd.Series([], dtype=float)
        empty2 = pd.Series([], dtype=float)

        result = cross_up(empty1, empty2)

        assert result.empty, "空输入应返回空 Series"

    def test_cross_down_empty_series(self):
        """
       测试 cross_down 在空 series 时的行为。
        """
        from analysis_v2.indicators import cross_down

        empty1 = pd.Series([], dtype=float)
        empty2 = pd.Series([], dtype=float)

        result = cross_down(empty1, empty2)

        assert result.empty, "空输入应返回空 Series"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度4: MFI (Money Flow Index) 的边界场景
# ─────────────────────────────────────────────────────────────────────────────


class TestMFIEdgeCases:
    """测试资金流量指标 MFI 的边界条件。"""

    def test_mfi_all_nan_input(self):
        """
        测试 MFI 在全 NaN 输入时的行为。
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        high = pd.Series([np.nan] * 30, index=dates)
        low = pd.Series([np.nan] * 30, index=dates)
        close = pd.Series([np.nan] * 30, index=dates)
        volume = pd.Series([np.nan] * 30, index=dates)

        from analysis_v2.indicators import mfi

        result = mfi(high, low, close, volume, window=14)

        assert result.isna().all(), "全 NaN 输入应返回全 NaN"

    def test_mfi_zero_volume(self):
        """
        测试 MFI 在成交量全为0时的行为。

        边界条件：volume = 0
        预期行为：应返回 NaN，而非 inf 或报错
        """
        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        high = pd.Series([100.0 + i for i in range(30)], index=dates)
        low = pd.Series([99.0 + i for i in range(30)], index=dates)
        close = pd.Series([99.5 + i for i in range(30)], index=dates)
        volume = pd.Series([0.0] * 30, index=dates)

        from analysis_v2.indicators import mfi

        result = mfi(high, low, close, volume, window=14)

        # volume=0 时 MFI 应返回 NaN
        assert not np.isinf(result.dropna()).any(), "MFI 在 volume=0 时不应产生 inf"


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
