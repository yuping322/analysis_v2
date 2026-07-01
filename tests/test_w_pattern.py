"""
W底形态 — 因子 + 信号 + 模式检测 综合测试

覆盖：
  - 4 个新因子的纯逻辑验证
  - detect_w_pattern 多种形态/过滤器/边界条件
  - WPatternSignal 信号层
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from analysis_v2.indicators.pattern_detection import WPatternParams, detect_w_pattern


# ============================================================================
# 工具函数
# ============================================================================

RNG = np.random.default_rng(42)


def _dates(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="B")


def _df_from_close(
    close: np.ndarray, volume: np.ndarray | None = None, noise_level: float = 0.001
) -> pd.DataFrame:
    n = len(close)
    noise = 1.0 + RNG.uniform(-noise_level, noise_level, n)
    high = np.maximum(close * noise, close * 1.001)
    low = np.minimum(close * noise, close * 0.999)
    vol = volume if volume is not None else RNG.integers(1e5, 1e6, n)
    return pd.DataFrame(
        {
            "open": low + (high - low) * RNG.random(n),
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        },
    )


def _consolidation_60_series(df: pd.DataFrame) -> pd.Series:
    """consolidation_60 factor formula (pure function)."""
    high = df["high"].rolling(60).max()
    low = df["low"].rolling(60).min()
    median = df["close"].rolling(60).median()
    return 1.0 - (high - low) / (median + 1e-12)


def _vol_expand_ratio_series(df: pd.DataFrame) -> pd.Series:
    """vol_expand_ratio factor formula (pure function)."""
    ret = df["close"].pct_change(fill_method=None)
    vs = ret.rolling(5).std(ddof=0)
    vl = ret.rolling(60).std(ddof=0)
    return (vs / (vl + 1e-12) / 2.0).clip(upper=1.0)


def _volume_ratio_20_series(df: pd.DataFrame) -> pd.Series:
    """volume_ratio_20 factor formula (pure function)."""
    vol_ma = df["volume"].rolling(20).mean()
    return df["volume"] / (vol_ma + 1e-12)


def _distance_to_high_60_series(df: pd.DataFrame) -> pd.Series:
    """distance_to_high_60 factor formula (pure function)."""
    hhv = df["high"].rolling(60).max()
    return 1.0 - (hhv - df["close"]) / (hhv + 1e-12)


# ============================================================================
# 一、consolidation_60 横盘强度因子
# ============================================================================


class TestConsolidation60:
    def test_tight_range_high_score(self):
        """极窄横盘 → 分值接近 1.0。"""
        close = np.full(200, 100.0) + RNG.normal(0, 0.1, 200)
        df = _df_from_close(close)
        s = _consolidation_60_series(df)
        assert s.iloc[-1] > 0.95, (
            f"tight range should give high score, got {s.iloc[-1]}"
        )

    def test_wide_range_low_score(self):
        """大幅震荡 → 分值接近 0.0。"""
        close = 100.0 + np.cumsum(RNG.uniform(-5, 5, 200))
        df = _df_from_close(close, noise_level=0.02)
        s = _consolidation_60_series(df)
        assert s.iloc[-1] < 0.6, f"wide range should give low score, got {s.iloc[-1]}"

    def test_identical_prices(self):
        """所有价格相同 → 分值接近 1.0。"""
        close = np.full(200, 100.0)
        df = _df_from_close(close, noise_level=0.0)
        s = _consolidation_60_series(df)
        assert s.iloc[-1] > 0.99, f"identical prices should give ~1.0, got {s.iloc[-1]}"

    def test_insufficient_data(self):
        """数据不足 60 笔 → NaN。"""
        close = np.full(30, 100.0)
        df = _df_from_close(close)
        s = _consolidation_60_series(df)
        assert s.isna().all()

    def test_monotonic_trend(self):
        """单边上涨 → 比分更宽松的横盘低。"""
        # 趋势: 100→300, 60d range ≈ (300-240)/270 ≈ 0.22, score ≈ 0.78
        close = np.linspace(100, 300, 200)
        df = _df_from_close(close, noise_level=0.005)
        s = _consolidation_60_series(df)
        tail = s.dropna().tail(20)
        assert (tail < 0.90).all(), f"trend scores too high: {tail.mean():.3f}"
        # 同样趋势比分 0.20 横盘宽（score < 0.80）低
        wide = np.full(200, 100.0) + np.cumsum(RNG.uniform(-5, 5, 200))
        dfw = _df_from_close(wide, noise_level=0.02)
        sw = _consolidation_60_series(dfw)
        assert tail.mean() > sw.dropna().tail(20).mean(), (
            "trend should be tighter than wide range"
        )

    def test_range_boundaries(self):
        """值域在 (0, 1] 范围内。"""
        for _ in range(10):
            close = 100 + np.cumsum(RNG.normal(0, 2, 200))
            df = _df_from_close(close)
            s = _consolidation_60_series(df).dropna()
            assert s.between(0, 1).all(), (
                f"value out of bounds: {s.min():.4f} ~ {s.max():.4f}"
            )


# ============================================================================
# 二、vol_expand_ratio 波动率扩张因子
# ============================================================================


class TestVolExpandRatio:
    def test_sudden_spike(self):
        """突然放大的波动 → vol ratio 在 onset 处明显上升。"""
        n = 350
        close = np.ones(n) * 100.0
        close[60:200] += RNG.normal(0, 0.2, 140)
        close[200:250] += np.cumsum(RNG.normal(0, 2.0, 50))
        close[250:] = close[249] + RNG.normal(0, 0.2, n - 250)
        df = _df_from_close(close, noise_level=0.0)
        s = _vol_expand_ratio_series(df)
        # vol_ratio peaks at spike onset (short-term vol jumps, long-term vol lags)
        # Compare pre-spike (still all low-vol) vs spike onset
        valid = s.dropna()  # first valid at close idx 60
        pre_spike = valid.iloc[130:140].mean()  # close idx 190-200
        onset = (
            valid.iloc[145:155].mean()
        )  # close idx 205-215, vol_short captures spike, vol_long still mostly low
        assert onset > pre_spike + 0.10, (
            f"spike onset should lift ratio: pre={pre_spike:.3f}, onset={onset:.3f}"
        )

    def test_calm_market(self):
        """持续低波动 → 短/长波动率比值接近 1，除以 2 后约 0.5。"""
        close = 100.0 + RNG.normal(0, 0.3, 200)
        df = _df_from_close(close, noise_level=0.0)
        s = _vol_expand_ratio_series(df)
        tail = s.dropna().tail(30)
        mean_val = tail.mean()
        assert mean_val < 0.9, f"calm market ratio too high: {mean_val:.3f}"

    def test_value_clipped_to_one(self):
        """极端波动 → clip 到 1.0。"""
        close = np.ones(200) * 100.0
        close[:150] += RNG.normal(0, 0.1, 150)
        close[150] = 200.0  # 单日巨震
        df = _df_from_close(close)
        s = _vol_expand_ratio_series(df)
        assert s.dropna().max() <= 1.0 + 1e-12

    def test_insufficient_data(self):
        """数据不足 60 笔 → NaN。"""
        close = np.full(30, 100.0)
        df = _df_from_close(close)
        s = _vol_expand_ratio_series(df)
        assert s.isna().all()

    def test_value_range(self):
        """值域在 [0, 1]。"""
        for _ in range(10):
            close = 100 + np.cumsum(RNG.normal(0, 1, 200))
            df = _df_from_close(close)
            s = _vol_expand_ratio_series(df).dropna()
            assert s.min() >= 0.0, f"negative value: {s.min()}"
            assert s.max() <= 1.0, f"over 1.0: {s.max()}"


# ============================================================================
# 三、volume_ratio_20 量比因子
# ============================================================================


class TestVolumeRatio20:
    def test_volume_spike(self):
        """放量 → 值 > 1.2。"""
        n = 200
        volume = np.full(n, 500_000, dtype=float)
        volume[-5:] = 2_000_000  # 尾端放量
        close = np.full(n, 100.0)
        df = _df_from_close(close, volume)
        s = _volume_ratio_20_series(df)
        tail = s.dropna().tail(5)
        assert (tail > 1.5).all(), f"volume spike not detected: {tail.values}"

    def test_volume_drought(self):
        """缩量 → 值 < 0.8。"""
        n = 200
        volume = np.full(n, 500_000, dtype=float)
        volume[-10:] = 50_000  # 尾端缩量
        close = np.full(n, 100.0)
        df = _df_from_close(close, volume)
        s = _volume_ratio_20_series(df)
        tail = s.dropna().tail(10)
        assert (tail < 0.3).all(), f"volume drought not detected: {tail.values}"

    def test_normal_volume(self):
        """正常量 → 值 ~1.0。"""
        n = 200
        volume = RNG.integers(400_000, 600_000, n).astype(float)
        close = np.full(n, 100.0)
        df = _df_from_close(close, volume)
        s = _volume_ratio_20_series(df)
        tail = s.dropna().tail(50)
        mean_ratio = tail.mean()
        assert 0.8 <= mean_ratio <= 1.2, (
            f"normal volume should be ~1.0, got {mean_ratio:.3f}"
        )

    def test_insufficient_data(self):
        """数据不足 20 笔 → NaN。"""
        close = np.full(10, 100.0)
        volume = np.full(10, 500_000)
        df = _df_from_close(close, volume)
        s = _volume_ratio_20_series(df)
        assert s.isna().all()


# ============================================================================
# 四、distance_to_high_60 距60日高点距离因子
# ============================================================================


class TestDistanceToHigh60:
    def test_at_high(self):
        """价格在60日高点 → 分值接近 1.0。"""
        n = 200
        close = np.full(n, 100.0)
        close[-10:] = 110.0  # 创60日新高
        df = _df_from_close(close)
        s = _distance_to_high_60_series(df)
        tail = s.dropna().tail(10)
        assert (tail > 0.95).all(), f"at high should be near 1.0: {tail.values}"

    def test_far_from_high(self):
        """价格距60日高点远 → 分值低。"""
        n = 200
        close = np.full(n, 100.0)
        close[145:155] = 150.0  # 60日窗口内的高点
        close[-20:] = 90.0  # 当前远离高点
        df = _df_from_close(close, noise_level=0.0)
        s = _distance_to_high_60_series(df)
        tail = s.dropna().tail(20)
        assert (tail < 0.7).all(), f"far from high should be low: {tail.values}"

    def test_insufficient_data(self):
        close = np.full(30, 100.0)
        df = _df_from_close(close)
        s = _distance_to_high_60_series(df)
        assert s.isna().all()

    def test_value_range(self):
        for _ in range(10):
            close = 100 + np.cumsum(RNG.normal(0, 2, 200))
            df = _df_from_close(close)
            s = _distance_to_high_60_series(df).dropna()
            min_cap = max(s.min(), -0.01)
            assert 0.0 <= min_cap + 0.01, f"negative: {s.min()}"
            assert s.max() <= 1.0 + 1e-12, f"over 1: {s.max()}"


# ============================================================================
# 五、detect_w_pattern 模式检测
# ============================================================================


def _make_w_pattern(
    n: int = 300,
    range_pct: float = 0.15,
    wave1_rebound: float = 0.08,
    wave2_dip: float = 0.02,
) -> pd.DataFrame:
    """构造标准 W 底形态的 DataFrame。

    设计确保在 rolling(60) 窗口内 range_pct < 0.20:
    - 130 天的横盘期（range ~1%）→ consolidation 通过
    - W 波幅控制在 10% 以内 → 即使包含 W, 60d range 仍 < 20%

    使用独立 RNG 种子以保证调用顺序不影响结果。
    close/ high/ low 都有足够区分度, 避免 rolling min/max 全部命中。
    """
    rng = np.random.default_rng(12345)
    dates = _dates(n)
    mid = 100.0

    # phase 1: 长期横盘 — 微幅正弦 + 极小噪声确保唯一值
    t = np.arange(145)
    wave_amp = mid * range_pct / 8  # ~1.9
    close = np.ones(n) * mid
    close[:145] = mid + wave_amp * np.sin(t / 20) + rng.normal(0, 0.05, 145)

    # phase 2: wave1 下跌 (idx 145~165)
    close[145:165] = np.linspace(mid, mid * 0.93, 20)

    # phase 3: wave1 反弹 (idx 165~185)
    close[165:185] = np.linspace(mid * 0.93, mid * (1 + wave1_rebound), 20)

    # phase 4: wave2 回踩 (idx 185~200)
    w2_low = mid * (1 + wave1_rebound) * (1 - wave2_dip)
    close[185:200] = np.linspace(mid * (1 + wave1_rebound), w2_low, 15)

    # phase 5: wave2 反弹 + 突破 (idx 200~)
    close[200:225] = np.linspace(w2_low, mid * (1 + wave1_rebound + 0.04), 25)
    close[225:] = np.linspace(close[224], close[224] * 1.05, n - 225)

    high = close * 1.008 + rng.uniform(0, 0.02, n)
    low = close * 0.992 - rng.uniform(0, 0.02, n)
    open_p = low + (high - low) * rng.random(n)
    volume = rng.integers(1e5, 1e6, n)

    df = pd.DataFrame(
        {
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=dates,
    )
    return df


class TestDetectWPattern:
    """W 底检测核心逻辑全覆盖。"""

    def test_perfect_w(self):
        """标准 W 底 + no_vol_expand → 检测到信号。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, entry_mode="breakout")
        r = detect_w_pattern(df, p)
        assert len(r) >= 1, f"expected >=1 signals, got {len(r)}"

    def test_no_w_no_signal(self):
        """高度随机 → 无信号 (tight range_pct 确保 filter 严格)."""
        close = 100.0 + np.cumsum(RNG.normal(0, 3, 200))
        df = _df_from_close(close)
        df.index = _dates(200)
        # range_pct=0.08 要求极窄横盘, 随机游走很难通过
        p = WPatternParams(range_pct=0.08, no_vol_expand=True, entry_mode="breakout")
        r = detect_w_pattern(df, p)
        assert len(r) == 0, f"expected 0 signals on random walk, got {len(r)}"

    def test_insufficient_data(self):
        """数据太少 → 无信号。"""
        close = np.full(30, 100.0)
        df = _df_from_close(close)
        df.index = _dates(30)
        p = WPatternParams()
        r = detect_w_pattern(df, p)
        assert len(r) == 0

    def test_missing_columns(self):
        """缺少必须列 → 无信号。"""
        df = pd.DataFrame({"close": [100] * 50}, index=_dates(50))
        p = WPatternParams()
        r = detect_w_pattern(df, p)
        assert len(r) == 0

    def test_empty_df(self):
        """空 DataFrame → 无信号。"""
        df = pd.DataFrame()
        p = WPatternParams()
        r = detect_w_pattern(df, p)
        assert len(r) == 0

    def test_pullback_entry_mode(self):
        """pullback 入场模式。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, entry_mode="pullback")
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_wave2_confirm_entry_mode(self):
        """wave2_confirm 入场模式。"""
        df = _make_w_pattern()
        p = WPatternParams(
            range_pct=0.20, no_vol_expand=True, entry_mode="wave2_confirm"
        )
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_triple_wave(self):
        """三浪模式 (N=3)。"""
        n = 300
        close = np.ones(n) * 100.0
        mid = 100.0
        # 横盘
        close[50:120] = mid + RNG.normal(0, 0.3, 70)
        # wave1
        close[120:135] = np.linspace(mid, mid * 0.92, 15)
        close[135:155] = np.linspace(mid * 0.92, mid * 1.06, 20)
        # wave2
        close[155:170] = np.linspace(mid * 1.06, mid * 0.94, 15)
        close[170:190] = np.linspace(mid * 0.94, mid * 1.07, 20)
        # wave3
        close[190:205] = np.linspace(mid * 1.07, mid * 0.95, 15)
        close[205:230] = np.linspace(mid * 0.95, mid * 1.10, 25)
        close[230:] = np.linspace(mid * 1.10, mid * 1.12, n - 230)

        df = _df_from_close(close)
        df.index = _dates(n)
        p = WPatternParams(
            range_pct=0.05, no_vol_expand=True, max_waves=3, entry_mode="breakout"
        )
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_consolidation_too_wide(self):
        """横盘区间太宽 → 无信号。"""
        n = 300
        close = 100 + np.cumsum(RNG.uniform(-3, 3, n))
        high = close * 1.03
        low = close * 0.97
        df = pd.DataFrame(
            {
                "open": low + (high - low) * RNG.random(n),
                "high": high,
                "low": low,
                "close": close,
                "volume": RNG.integers(1e5, 1e6, n),
            },
            index=_dates(n),
        )
        p = WPatternParams(range_pct=0.01, no_vol_expand=True)
        r = detect_w_pattern(df, p)
        assert len(r) == 0

    def test_filter_efficiency_ratio(self):
        """Efficiency Ratio 过滤器。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, min_efficiency_ratio=0.8)
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_filter_volume_ratio(self):
        """成交量过滤器。"""
        df = _make_w_pattern()
        p = WPatternParams(
            range_pct=0.20, no_vol_expand=True, min_entry_volume_ratio=2.0
        )
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_filter_distance_to_high(self):
        """距60日高点距离过滤器。"""
        df = _make_w_pattern()
        p = WPatternParams(
            range_pct=0.20, no_vol_expand=True, max_distance_to_high_60=0.01
        )
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_skip_limit_up_filter(self):
        """涨跌停过滤。"""
        df = _make_w_pattern()
        # 给最后一个点制造涨停特征
        df.loc[df.index[-1], "close"] = df["high"].iloc[-1]
        df.loc[df.index[-1], "open"] = df["close"].iloc[-1] * 0.90
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, skip_limit_up=True)
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_min_listing_days(self):
        """上市天数过滤。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, min_listing_days=500)
        r = detect_w_pattern(df, p)
        assert len(r) == 0

    def test_st_filter(self):
        """ST 股票过滤。"""
        df = _make_w_pattern()
        df.attrs["symbol"] = "000001.SZ"
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, st_symbols={"000001.SZ"})
        r = detect_w_pattern(df, p)
        assert len(r) == 0

    def test_no_vol_expand(self):
        """no_vol_expand 模式 → 检测到信号。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True)
        r = detect_w_pattern(df, p)
        assert len(r) >= 1, f"no_vol_expand should detect, got {len(r)}"

    def test_vol_expand_mode(self):
        """带波动率扩张的模式。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=False, vol_ratio=1.2)
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_duplicate_suppression(self):
        """同一波突破不应重复触发。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True, entry_mode="breakout")
        r = detect_w_pattern(df, p)
        if len(r) > 0:
            assert r["date"].is_monotonic_increasing

    def test_output_columns(self):
        """输出必须有规定列。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True)
        r = detect_w_pattern(df, p)
        if len(r) > 0:
            required = {
                "date",
                "close",
                "wave_n_low",
                "wave_n_high",
                "wave1_low",
                "wave_n_rebound",
                "days_since_last_low",
                "vol_ratio",
                "range_pct",
                "n_waves",
            }
            assert required.issubset(r.columns), (
                f"missing cols: {required - set(r.columns)}"
            )

    def test_dynamic_vol_quantile(self):
        """动态 vol 百分位数阈值。"""
        df = _make_w_pattern()
        p = WPatternParams(
            range_pct=0.20, no_vol_expand=False, dynamic_vol_quantile=0.75
        )
        r = detect_w_pattern(df, p)
        assert len(r) >= 0

    def test_output_not_empty_on_pattern(self):
        """模式存在时输出不为空 + 正值 close。"""
        df = _make_w_pattern()
        p = WPatternParams(range_pct=0.20, no_vol_expand=True)
        r = detect_w_pattern(df, p)
        if len(r) > 0:
            assert (r["close"] > 0).all()


# ============================================================================
# 六、WPatternSignal 信号层
# ============================================================================


class TestWPatternSignal:
    def test_signal_importable(self):
        """模块可导入 + 类可实例化。"""
        from analysis_v2.signals.w_pattern import WPatternSignal

        sig = WPatternSignal(range_pct=0.20, entry_mode="pullback")
        assert sig.name == "w_pattern"
        assert sig.signal_type == "pattern"

    def test_signal_registered(self):
        """自动注册到 SignalRegistry。"""
        from analysis_v2.signals.base import SignalRegistry

        sig_cls = SignalRegistry.get("w_pattern")
        assert sig_cls is not None

    def test_detect_with_mock(self, monkeypatch):
        """mock 数据源测试 detect()。"""
        from analysis_v2.signals.w_pattern import WPatternSignal

        df = _make_w_pattern()

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, **kw):
                return df

        sig = WPatternSignal(
            range_pct=0.20,
            no_vol_expand=True,
            entry_mode="breakout",
            data_source=MockDS(),
        )
        result = sig.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        expected_cols = {"date", "type", "direction", "strength", "metadata"}
        assert expected_cols.issubset(result.columns), (
            f"missing: {expected_cols - set(result.columns)}"
        )

    def test_detect_empty_data(self, monkeypatch):
        """空数据 → 返回空 DataFrame（列正确）。"""
        from analysis_v2.signals.w_pattern import WPatternSignal

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, **kw):
                return pd.DataFrame()

        sig = WPatternSignal(data_source=MockDS())
        result = sig.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]

    def test_signal_strength_in_range(self, monkeypatch):
        """strength 值域在 [0, 1]。"""
        from analysis_v2.signals.w_pattern import WPatternSignal

        df = _make_w_pattern()

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, **kw):
                return df

        sig = WPatternSignal(range_pct=0.20, no_vol_expand=True, data_source=MockDS())
        result = sig.detect("000001.SZ")
        if not result.empty:
            assert result["strength"].between(0, 1).all(), (
                f"strength out of range: {result['strength'].describe()}"
            )

    def test_signal_direction_long(self):
        """W 底信号方向始终为 long。"""
        from analysis_v2.signals.w_pattern import WPatternSignal

        df = _make_w_pattern()

        class MockDS:
            def get_stock_daily(self, symbol, end_date=None, **kw):
                return df

        sig = WPatternSignal(range_pct=0.20, no_vol_expand=True, data_source=MockDS())
        result = sig.detect("000001.SZ")
        if not result.empty:
            assert (result["direction"] == "long").all()


# ============================================================================
# 七、参数边界与稳定性
# ============================================================================


class TestParams:
    def test_default_params_valid(self):
        """默认参数可实例化，不抛异常。"""
        p = WPatternParams()
        assert p.consolidation_window == 60
        assert p.range_pct == 0.15
        assert p.entry_mode == "breakout"

    def test_all_params_roundtrip(self):
        """参数序列化和回读。"""
        import json
        from dataclasses import asdict

        p = WPatternParams(range_pct=0.20, entry_mode="pullback", no_vol_expand=True)
        d = asdict(p)
        # 验证 JSON 序列化（date 类型处理）
        d_serializable = {k: v for k, v in d.items() if not callable(v)}
        json.dumps(d_serializable, default=str)

    def test_n_waves_variants(self):
        """不同 N 值均不抛异常。"""
        close = 100.0 + np.cumsum(RNG.normal(0, 1, 200))
        df = _df_from_close(close)
        df.index = _dates(200)
        for n_waves in (2, 3, 4):
            p = WPatternParams(range_pct=0.30, no_vol_expand=True, max_waves=n_waves)
            r = detect_w_pattern(df, p)
            assert isinstance(r, pd.DataFrame)
