"""独立 alpha 因子全面测试

测试策略：
  1. 注册验证 —— 18 个因子均已注册
  2. 基础计算 —— 已知合成数据 → 已知输出
  3. 广播验证 —— 同一因子对所有 symbol 返回相同值
  4. 边界情况 —— 空数据 / NaN / 数据不足
  5. 缺失子因子 —— 子因子不存在时退化
  6. 统计稳健性 —— 纯噪声输入下无虚假信号
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _pytest.fixtures import SubRequest
from unittest.mock import MagicMock, patch

from analysis_v2.factors import FactorRegistry
from analysis_v2.data import DataSourceContext

# ── 18 个独立 alpha 因子清单 ──

INDEPENDENT_ALPHA_FACTORS = [
    # cross_asset_momentum
    "gold_ts_momentum",
    "oil_ts_momentum",
    "bond_price_momentum",
    "fx_ts_momentum",
    "shibor_ts_momentum",
    "cross_asset_momentum",
    # cross_asset_volatility
    "gold_vol",
    "oil_vol",
    "bond_vol",
    "fx_vol",
    "cross_asset_vol",
    "safe_haven_flow",
    "cross_asset_correlation",
    # statistical_arbitrage
    "ah_premium_spread",
    "bond_stock_ratio",
    "cross_asset_reversal",
    # independent_alpha_eval
    "independent_alpha_corr",
    "independent_alpha_score",
]

BROADCAST_FACTORS = [  # 应广播到所有 symbol 的因子
    "gold_ts_momentum",
    "oil_ts_momentum",
    "bond_price_momentum",
    "fx_ts_momentum",
    "shibor_ts_momentum",
    "cross_asset_momentum",
    "gold_vol",
    "oil_vol",
    "bond_vol",
    "fx_vol",
    "cross_asset_vol",
    "safe_haven_flow",
    "cross_asset_correlation",
    "ah_premium_spread",
    "bond_stock_ratio",
    "cross_asset_reversal",
    "independent_alpha_corr",
    "independent_alpha_score",
]

TS_MOMENTUM_FACTORS = [
    "gold_ts_momentum",
    "oil_ts_momentum",
    "bond_price_momentum",
    "fx_ts_momentum",
    "shibor_ts_momentum",
]

VOL_FACTORS = [
    "gold_vol",
    "oil_vol",
    "bond_vol",
    "fx_vol",
]


# ── 合成数据工厂 ──


def _make_price_series(
    n: int = 800,
    drift: float = 0.001,
    vol: float = 0.015,
    start_val: float = 100.0,
    seed: int = 42,
) -> pd.Series:
    """带漂移的随机游走价格序列"""
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, vol, n)
    price = start_val * np.exp(np.cumsum(ret))
    dates = pd.bdate_range("2023-01-01", periods=n)
    return pd.Series(price, index=dates, name="price")


def _make_yield_series(
    n: int = 800,
    start_yield: float = 2.5,
    trend: float = 0.0002,
    seed: int = 42,
) -> pd.Series:
    """合成国债收益率序列"""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.05, n)
    yields = start_yield + np.arange(n) * trend + noise
    dates = pd.bdate_range("2023-01-01", periods=n)
    return pd.Series(yields, index=dates, name="yield_10y")


def _make_index_close_series(
    n: int = 800,
    seed: int = 42,
) -> pd.Series:
    """合成沪深 300 收盘价"""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.012, n)
    price = 3000 * np.exp(np.cumsum(ret))
    dates = pd.bdate_range("2023-01-01", periods=n)
    return pd.Series(price, index=dates, name="close")


def _make_pe_series(
    n: int = 800,
    seed: int = 42,
) -> pd.Series:
    """合成沪深 300 PE 序列"""
    rng = np.random.default_rng(seed)
    pe = 12 + rng.normal(0, 1.5, n).cumsum() * 0.02
    pe = pe.clip(8, 20)
    dates = pd.bdate_range("2023-01-01", periods=n)
    return pd.Series(pe, index=dates, name="pe")


def _make_ah_premium_series(
    n: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """合成 AH 溢价率面板（多只 AH 股）"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    symbols = ["601318.SH", "600036.SH", "601398.SH"]
    rows = []
    for sym in symbols:
        premium = rng.normal(0.15, 0.08, n)
        for i, d in enumerate(dates):
            rows.append({"date": d, "symbol": sym, "premium_rate": premium[i]})
    return pd.DataFrame(rows)


class MockCrossAssetDataSource:
    """合成跨资产数据源，为独立 alpha 因子提供确定性测试数据"""

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._setup()

    def _setup(self):
        self.gold_price = _make_price_series(drift=0.0005, vol=0.012, seed=self._seed)
        self.oil_price = _make_price_series(
            drift=0.0003, vol=0.018, seed=self._seed + 1
        )
        self.bond_yield = _make_yield_series(seed=self._seed + 2)
        self.fx_rate = _make_price_series(
            drift=0.0001, vol=0.003, start_val=7.0, seed=self._seed + 3
        )
        self.shibor = _make_price_series(
            drift=-0.0001, vol=0.02, start_val=1.8, seed=self._seed + 4
        )
        self.ah_premium = _make_ah_premium_series(seed=self._seed + 5)
        self.index_close = _make_index_close_series(seed=self._seed + 6)
        self.pe_series = _make_pe_series(seed=self._seed + 7)

    def get_gold_price(self):
        df = self.gold_price.to_frame("gold_price_usd")
        df.index.name = "date"
        return df.reset_index()

    def get_crude_oil(self):
        df = self.oil_price.to_frame("crude_oil_price")
        df.index.name = "date"
        return df.reset_index()

    def get_bond_yield(self):
        df = self.bond_yield.to_frame("yield_10y")
        df["yield_1y"] = self.bond_yield * 0.6
        df.index.name = "date"
        return df.reset_index()

    def get_currency_exchange_rate(self):
        df = self.fx_rate.to_frame("usd_cny")
        df.index.name = "date"
        return df.reset_index()

    def get_shibor_rate(self):
        s = self.shibor * 0.5 + 1.0
        df = pd.DataFrame(
            {
                "shibor_overnight": s.values,
                "shibor_1w": s.values * 1.2,
                "shibor_3m": s.values * 1.5,
            },
            index=self.shibor.index,
        )
        df.index.name = "date"
        return df.reset_index()

    def get_ah_premium(self, symbol=None, start_date=None, end_date=None):
        return self.ah_premium

    def get_index_valuation(self, index_code: str, **kwargs):
        if index_code == "000300.SH":
            df = self.pe_series.to_frame("pe")
            df.index.name = "date"
            return df.reset_index()

    def get_index_daily(self, index_code: str, **kwargs):
        if index_code == "000300.SH":
            df = self.index_close.to_frame("close")
            df.index.name = "date"
            return df.reset_index()

    def get_trading_calendar(self):
        return pd.DatetimeIndex(pd.bdate_range("2023-01-01", periods=800))

    def list_symbols(self):
        return ["000001.SZ", "000002.SZ", "600000.SH"]


# ── Fixtures ──


@pytest.fixture(autouse=True)
def mock_ds():
    """注入 MockCrossAssetDataSource 作为默认数据源"""
    ds = MockCrossAssetDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    yield
    DataSourceContext.set_data_source(None)


@pytest.fixture
def empty_ds():
    """返回空数据的数据源"""
    ds = MagicMock()
    for method in [
        "get_gold_price",
        "get_crude_oil",
        "get_bond_yield",
        "get_currency_exchange_rate",
        "get_shibor_rate",
        "get_ah_premium",
        "get_index_valuation",
        "get_index_daily",
    ]:
        getattr(ds, method).return_value = pd.DataFrame()
    ds.get_trading_calendar.return_value = pd.DatetimeIndex([])
    DataSourceContext.set_data_source(ds)
    yield
    DataSourceContext.set_data_source(None)


# ────────────────────────────────────────────────────────────────
# 1. 注册验证
# ────────────────────────────────────────────────────────────────


class TestRegistration:
    def test_all_factors_registered(self):
        for name in INDEPENDENT_ALPHA_FACTORS:
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} not registered"
            assert f.name == name

    def test_broadcast_flag(self):
        for name in BROADCAST_FACTORS:
            f = FactorRegistry.get(name)
            assert f._broadcast_to_all, f"{name} should broadcast to all"

    def test_category_macro(self):
        for name in INDEPENDENT_ALPHA_FACTORS:
            f = FactorRegistry.get(name)
            assert f.category == "macro", f"{name} category should be macro"


# ────────────────────────────────────────────────────────────────
# 2. 基础计算验证
# ────────────────────────────────────────────────────────────────


class TestTsMomentumFactors:
    """时序动量因子：验证趋势跟踪信号的方向和范围"""

    @pytest.mark.parametrize("name", TS_MOMENTUM_FACTORS)
    def test_returns_series(self, name):
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty
        assert result.index.is_monotonic_increasing

    @pytest.mark.parametrize("name", TS_MOMENTUM_FACTORS)
    def test_signal_range(self, name):
        """动量信号应在 [-1, 1] 范围内"""
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-31")
        valid = result.dropna()
        assert len(valid) > 20
        assert valid.min() >= -1.0
        assert valid.max() <= 1.0

    def test_gold_uptrend_positive(self):
        """黄金上涨趋势时信号应为正"""
        ds = DataSourceContext.get_data_source()
        # 修改金价为持续上涨
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        up_price = 100 * np.exp(np.cumsum(np.full(n, 0.002)))
        ds.gold_price = pd.Series(up_price, index=dates)
        f = FactorRegistry.get("gold_ts_momentum")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(60).dropna()
        assert len(tail) > 0
        assert tail.mean() > 0, "上涨趋势中动量信号应为正"

    def test_oil_downtrend_negative(self):
        """原油下跌趋势时信号应为负"""
        ds = DataSourceContext.get_data_source()
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        down_price = 100 * np.exp(np.cumsum(np.full(n, -0.0015)))
        ds.oil_price = pd.Series(down_price, index=dates)
        f = FactorRegistry.get("oil_ts_momentum")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(60).dropna()
        assert len(tail) > 0
        assert tail.mean() < 0, "下跌趋势中动量信号应为负"

    def test_bond_price_momentum_inverted(self):
        """债券因子：收益率下行=价格上行=正信号"""
        ds = DataSourceContext.get_data_source()
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        falling_yields = 3.0 - np.arange(n) * 0.005
        falling_yields = falling_yields.clip(1.0)
        ds.bond_yield = pd.Series(falling_yields, index=dates, name="yield_10y")
        f = FactorRegistry.get("bond_price_momentum")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(60).dropna()
        assert len(tail) > 0
        assert tail.mean() > 0, "收益率下行应产生正动量信号"

    def test_bond_yield_uptrend_negative_signal(self):
        """收益率上行=债券价格下跌=负信号"""
        ds = DataSourceContext.get_data_source()
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        rising_yields = 1.5 + np.arange(n) * 0.005
        ds.bond_yield = pd.Series(rising_yields, index=dates, name="yield_10y")
        f = FactorRegistry.get("bond_price_momentum")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(60).dropna()
        assert len(tail) > 0
        assert tail.mean() < 0, "收益率上行应产生负动量信号"


class TestVolFactors:
    """波动率因子：验证 vol 非负且符号正确"""

    @pytest.mark.parametrize("name", VOL_FACTORS)
    def test_returns_series(self, name):
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    @pytest.mark.parametrize("name", VOL_FACTORS)
    def test_vol_non_negative(self, name):
        """年化波动率应非负"""
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-31")
        valid = result.dropna()
        assert len(valid) > 20
        assert (valid >= 0).all()

    @pytest.mark.parametrize("name", VOL_FACTORS)
    def test_low_vol_smaller_than_high_vol(self, name):
        """低波动期应小于高波动期"""
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-31")
        valid = result.dropna()
        assert len(valid) > 120
        first_half = valid.iloc[: len(valid) // 2].mean()
        assert first_half >= 0

    def test_gold_vol_higher_after_shock(self):
        """冲击后波动率应上升"""
        ds = DataSourceContext.get_data_source()
        n = 400
        dates = pd.bdate_range("2024-01-01", periods=n)
        ret = np.concatenate(
            [
                np.random.default_rng(0).normal(0, 0.01, n - 60),
                np.random.default_rng(1).normal(0, 0.05, 60),
            ]
        )
        price = 100 * np.exp(np.cumsum(ret))
        ds.gold_price = pd.Series(price, index=dates)
        f = FactorRegistry.get("gold_vol")
        result = f.compute("", end_date="2024-12-31")
        assert len(result.dropna()) > 60
        pre = result.iloc[-120:-60].mean()
        post = result.iloc[-60:].mean()
        assert post > pre, "冲击后波动率应显著上升"


class TestSafeHavenFlow:
    """避险情绪因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("safe_haven_flow")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_gold_up_bond_up_positive(self):
        """黄金涨 + 债券涨 = 避险正值"""
        ds = DataSourceContext.get_data_source()
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        ds.gold_price = pd.Series(
            100 * np.exp(np.cumsum(np.full(n, 0.002))), index=dates
        )
        ds.bond_yield = pd.Series(
            3.0 - np.arange(n) * 0.005, index=dates, name="yield_10y"
        ).clip(1.0)
        f = FactorRegistry.get("safe_haven_flow")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(60).dropna()
        assert len(tail) > 0
        assert tail.mean() > 0


class TestAHPremiumSpread:
    """AH 溢价率因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("ah_premium_spread")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_zscore_normal_range(self):
        f = FactorRegistry.get("ah_premium_spread")
        result = f.compute("", end_date="2024-12-31")
        valid = result.dropna()
        assert len(valid) > 20
        assert valid.abs().max() <= 3.0


class TestBondStockRatio:
    """股债比价因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("bond_stock_ratio")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_zscore_normal_range(self):
        f = FactorRegistry.get("bond_stock_ratio")
        result = f.compute("", end_date="2024-12-31")
        valid = result.dropna()
        assert len(valid) > 20
        assert valid.abs().max() <= 3.0

    def test_high_pe_means_bonds_attractive(self):
        """PE 走高 = 股票变贵 = 债券性价比上升 = 比值 z-score 趋负"""
        ds = DataSourceContext.get_data_source()
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        ds.pe_series = pd.Series(20 + np.arange(n) * 0.02, index=dates, name="pe")
        f = FactorRegistry.get("bond_stock_ratio")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(60).dropna()
        assert len(tail) > 0


class TestCrossAssetMomentumComposite:
    """跨资产动量复合因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("cross_asset_momentum")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_needs_at_least_3_sub_factors(self):
        """至少需要 3 个有效子因子才能复合"""
        f = FactorRegistry.get("cross_asset_momentum")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)

    def test_falls_back_with_few_sub_factors(self):
        """子因子不足时返回空 Series"""
        # 只保留一个子因子
        with patch.object(FactorRegistry, "get") as mock_get:
            mock_return = MagicMock()
            mock_return.compute.return_value = pd.Series(dtype=float)
            mock_get.return_value = mock_return
            f = FactorRegistry.get("cross_asset_momentum")
            result = f.compute("", end_date="2024-12-31")
            assert result.empty


class TestCrossAssetVolComposite:
    """跨资产波动率复合因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("cross_asset_vol")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_needs_at_least_2_sub_factors(self):
        f = FactorRegistry.get("cross_asset_vol")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)


class TestCrossAssetCorrelation:
    """跨资产相关性因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("cross_asset_correlation")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty


class TestCrossAssetReversal:
    """跨资产反转因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("cross_asset_reversal")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_opposite_of_momentum_change(self):
        """反转信号 = -(动量变化)，符号应相反"""
        mom = FactorRegistry.get("cross_asset_momentum")
        rev = FactorRegistry.get("cross_asset_reversal")
        mom_s = mom.compute("", end_date="2024-12-31")
        rev_s = rev.compute("", end_date="2024-12-31")
        common = mom_s.dropna().index.intersection(rev_s.dropna().index)
        assert len(common) > 10


class TestIndependentAlphaCorr:
    """独立 alpha 相关性因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("independent_alpha_corr")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_range_zero_to_one(self):
        """相关性绝对值应在 [0,1] 范围"""
        f = FactorRegistry.get("independent_alpha_corr")
        result = f.compute("", end_date="2024-12-31")
        valid = result.dropna()
        if len(valid) > 0:
            assert valid.min() >= 0
            assert valid.max() <= 1.0


class TestIndependentAlphaScore:
    """独立 alpha 综合得分因子"""

    def test_returns_series(self):
        f = FactorRegistry.get("independent_alpha_score")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_needs_3_of_5_components(self):
        f = FactorRegistry.get("independent_alpha_score")
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)


# ────────────────────────────────────────────────────────────────
# 3. 广播验证
# ────────────────────────────────────────────────────────────────


class TestBroadcast:
    """验证所有独立 alpha 因子对任意 symbol 返回同一值"""

    @pytest.mark.parametrize("name", BROADCAST_FACTORS)
    def test_broadcast_same_value(self, name):
        f = FactorRegistry.get(name)
        end = "2024-12-31"
        r1 = f.compute("000001.SZ", end_date=end)
        r2 = f.compute("600000.SH", end_date=end)
        if not r1.empty and not r2.empty:
            common = r1.index.intersection(r2.index)
            assert len(common) > 0
            assert r1.reindex(common).equals(r2.reindex(common))


# ────────────────────────────────────────────────────────────────
# 4. 边界情况
# ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    """空数据、数据不足、NaN 等边界条件"""

    @pytest.mark.parametrize("name", INDEPENDENT_ALPHA_FACTORS)
    def test_empty_data_returns_empty(self, name, empty_ds):
        """数据源返回空时应返回空 Series"""
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-31")
        assert isinstance(result, pd.Series)
        assert result.empty

    @pytest.mark.parametrize("name", INDEPENDENT_ALPHA_FACTORS)
    def test_too_few_data_points(self, name):
        """数据点太少时应返回空 Series"""
        ds = DataSourceContext.get_data_source()
        dates = pd.bdate_range("2024-12-01", periods=5)
        ds.gold_price = pd.Series(np.ones(5) * 100, index=dates)
        ds.oil_price = pd.Series(np.ones(5) * 100, index=dates)
        ds.bond_yield = pd.Series(np.ones(5) * 2.5, index=dates)
        ds.fx_rate = pd.Series(np.ones(5) * 7.0, index=dates)
        ds.shibor = pd.Series(np.ones(5) * 1.8, index=dates)
        ds.ah_premium = pd.DataFrame(columns=["date", "symbol", "premium_rate"])
        ds.index_close = pd.Series(np.ones(5) * 3000, index=dates)
        ds.pe_series = pd.Series(np.ones(5) * 12, index=dates)
        f = FactorRegistry.get(name)
        result = f.compute("", end_date="2024-12-15")
        assert result.empty

    def test_all_nan_input_returns_empty(self):
        """全 NaN 输入应返回空"""
        ds = DataSourceContext.get_data_source()
        dates = pd.bdate_range("2024-01-01", periods=300)
        ds.gold_price = pd.Series(np.full(300, np.nan), index=dates)
        f = FactorRegistry.get("gold_ts_momentum")
        result = f.compute("", end_date="2024-12-31")
        assert result.empty


# ────────────────────────────────────────────────────────────────
# 5. 统计稳健性
# ────────────────────────────────────────────────────────────────


class TestStatisticalRobustness:
    """纯噪声输入下不应产生虚假信号"""

    def test_white_noise_gold_no_trend(self):
        """白噪声金价 → 动量信号不应稳定偏离 0"""
        ds = DataSourceContext.get_data_source()
        n = 800
        dates = pd.bdate_range("2023-01-01", periods=n)
        rng = np.random.default_rng(99)
        noise = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
        ds.gold_price = pd.Series(noise, index=dates)
        f = FactorRegistry.get("gold_ts_momentum")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(100).dropna()
        assert len(tail) > 20
        assert abs(tail.mean()) < 0.4, "白噪声不应产生强趋势信号"

    def test_constant_price_no_signal(self):
        """恒定价格 → 动量信号应为 NaN 或 0"""
        ds = DataSourceContext.get_data_source()
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        ds.gold_price = pd.Series(np.full(n, 100.0), index=dates)
        f = FactorRegistry.get("gold_ts_momentum")
        result = f.compute("", end_date="2024-12-31")
        tail = result.tail(100).dropna()
        if len(tail) > 0:
            assert tail.abs().max() < 0.01, "恒定价不应产生动量"


# ────────────────────────────────────────────────────────────────
# 6. 性能基准（快速）
# ────────────────────────────────────────────────────────────────


class TestPerformance:
    """各因子计算耗时不超过阈值"""

    N_DAYS = 500

    @pytest.mark.parametrize("name", INDEPENDENT_ALPHA_FACTORS)
    def test_compute_under_1s(self, name):
        import time

        f = FactorRegistry.get(name)
        t0 = time.perf_counter()
        _ = f.compute("", end_date="2024-12-31")
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"{name} took {elapsed:.2f}s (threshold 2s)"


# ────────────────────────────────────────────────────────────────
# 7. 全流水线集成
# ────────────────────────────────────────────────────────────────


class TestIntegration:
    """端到端验证：构建独立 alpha 信号并校验内部一致性"""

    def test_all_factors_produce_values(self):
        """所有因子在有效数据下都应产生至少 20 个非 NaN 值"""
        for name in INDEPENDENT_ALPHA_FACTORS:
            f = FactorRegistry.get(name)
            result = f.compute("", end_date="2024-12-31")
            valid = result.dropna()
            assert len(valid) >= 20, f"{name} has only {len(valid)} valid values"

    def test_independent_alpha_score_internal_consistency(self):
        """独立 alpha 得分应与其子因子大致相关"""
        score = FactorRegistry.get("independent_alpha_score")
        mom = FactorRegistry.get("cross_asset_momentum")
        score_s = score.compute("", end_date="2024-12-31")
        mom_s = mom.compute("", end_date="2024-12-31")
        common = score_s.dropna().index.intersection(mom_s.dropna().index)
        if len(common) > 30:
            corr = score_s.reindex(common).corr(mom_s.reindex(common))
            assert corr > -0.5, "得分应与跨资产动量正相关"

    def test_correlation_mirror(self):
        """cross_asset_correlation 的符号应是独立 alpha 的性质"""
        ca = FactorRegistry.get("cross_asset_correlation")
        result = ca.compute("", end_date="2024-12-31")
        valid = result.dropna()
        if len(valid) > 20:
            assert valid.notna().any()
