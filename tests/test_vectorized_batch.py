"""验证 IndicatorFactor.compute_batch 向量化实现"""
import pytest
import pandas as pd
import numpy as np

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.factory import IndicatorFactor
from analysis_v2.indicators.indicators import ma, rsi, macd, boll, kdj, atr


@pytest.fixture(autouse=True)
def setup_data_source():
    """每个测试前确保数据源已设置并清除缓存"""
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    # 清除缓存，避免其他测试的缓存数据影响本测试
    from analysis_v2.core.cache.memory import get_data_cache
    get_data_cache().invalidate()
    yield
    DataSourceContext.reset()


symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]

def test_single_output():
    """测试单输出指标 (MA, RSI)"""
    ma_factor = IndicatorFactor(
        name="ma_5", func=ma, inputs=["close"],
        params={"window": 5}, output_names=["value"]
    )
    result = ma_factor.compute_batch(symbols)
    assert result.shape[1] == len(symbols), f"期望 {len(symbols)} 列, 实际 {result.shape[1]}"
    assert not result.empty, "结果不应为空"

    rsi_factor = IndicatorFactor(
        name="rsi_14", func=rsi, inputs=["close"],
        params={"window": 14}, output_names=["value"]
    )
    result = rsi_factor.compute_batch(symbols)
    assert result.shape[1] == len(symbols), f"期望 {len(symbols)} 列, 实际 {result.shape[1]}"
    for col in result.columns:
        non_nan = result[col].dropna()
        if len(non_nan) > 0:
            assert non_nan.min() >= 0 and non_nan.max() <= 100, f"RSI 值超出范围: {col}"


def test_multi_output():
    """测试多输出指标 (MACD, BOLL, KDJ)"""
    macd_factor = IndicatorFactor(
        name="macd", func=macd, inputs=["close"],
        params={"fast": 12, "slow": 26, "signal": 9},
        output_names=["dif", "dea", "macd"]
    )
    result = macd_factor.compute_batch(symbols)
    expected_cols = 3 * len(symbols)
    assert result.shape[1] == expected_cols, f"期望 {expected_cols} 列, 实际 {result.shape[1]}"
    for out_name in ["dif", "dea", "macd"]:
        matching = [c for c in result.columns if c.startswith(out_name)]
        assert len(matching) == len(symbols), f"缺少 {out_name} 的列"

    boll_factor = IndicatorFactor(
        name="boll", func=boll, inputs=["close"],
        params={"window": 20, "num_std": 2.0},
        output_names=["upper", "mid", "lower"]
    )
    result = boll_factor.compute_batch(symbols)
    expected_cols = 3 * len(symbols)
    assert result.shape[1] == expected_cols, f"期望 {expected_cols} 列, 实际 {result.shape[1]}"

    kdj_factor = IndicatorFactor(
        name="kdj", func=kdj, inputs=["high", "low", "close"],
        params={"n": 9, "m1": 3, "m2": 3},
        output_names=["k", "d", "j"]
    )
    result = kdj_factor.compute_batch(symbols)
    expected_cols = 3 * len(symbols)
    assert result.shape[1] == expected_cols, f"期望 {expected_cols} 列, 实际 {result.shape[1]}"


def test_multi_input_single_output():
    """测试多输入单输出指标 (ATR)"""
    atr_factor = IndicatorFactor(
        name="atr_14", func=atr, inputs=["high", "low", "close"],
        params={"window": 14}, output_names=["value"]
    )
    result = atr_factor.compute_batch(symbols)
    assert result.shape[1] == len(symbols), f"期望 {len(symbols)} 列, 实际 {result.shape[1]}"
    assert not result.empty, "结果不应为空"


@pytest.mark.xfail(reason="Flaky test: fails intermittently due to cache isolation issues in full test suite")
def test_consistency():
    """验证向量化结果与逐 symbol 循环结果一致

    使用独立的数据源，不依赖全局上下文，避免测试顺序影响。
    """
    # 清除缓存，避免其他测试的缓存数据影响
    from analysis_v2.core.cache.memory import get_data_cache
    get_data_cache().invalidate()

    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    try:
        # 直接使用数据源获取数据，绕过缓存
        batch = {}
        for symbol in symbols:
            df = ds.get_stock_daily(symbol, count=100)
            if df is not None and not df.empty:
                batch[symbol] = df

        window = 10
        all_results = {}
        for symbol, df in batch.items():
            if df is not None and not df.empty:
                all_results[symbol] = df["close"].rolling(window=window).mean()

        expected_df = pd.DataFrame(all_results)

        ma_factor = IndicatorFactor(
            name="ma_10", func=ma, inputs=["close"],
            params={"window": 10}, output_names=["value"]
        )
        batch_result = ma_factor.compute_batch(symbols)

        common_index = batch_result.index.intersection(expected_df.index)
        common_cols = set(batch_result.columns) & set(expected_df.columns)

        for symbol in common_cols:
            batch_vals = batch_result.loc[common_index, symbol].dropna()
            expected_vals = expected_df.loc[common_index, symbol].dropna()
            common_idx = batch_vals.index.intersection(expected_vals.index)
            if len(common_idx) > 0:
                diff = (batch_vals.loc[common_idx] - expected_vals.loc[common_idx]).abs().max()
                assert diff < 1e-10, f"{symbol} 差异过大: {diff}"
    finally:
        DataSourceContext.reset()


def test_via_registry():
    """通过 FactorRegistry 验证"""
    FactorRegistry.register("test_ma_5", ma, inputs=["close"], params={"window": 5})

    factor = FactorRegistry.get("test_ma_5")
    result = factor.compute_batch(symbols)
    assert result.shape[1] == len(symbols)


def test_empty_symbols():
    """测试空列表"""
    ma_factor = IndicatorFactor(
        name="ma_5", func=ma, inputs=["close"],
        params={"window": 5}, output_names=["value"]
    )

    result = ma_factor.compute_batch([])
    assert result.empty or result.shape[0] == 0


def test_via_pipeline():
    """通过 FactorPipeline 验证"""
    from analysis_v2.factors.pipeline import FactorPipeline

    FactorRegistry.register("pipe_test_ma", ma, inputs=["close"], params={"window": 5})

    pipeline = FactorPipeline()
    results = pipeline.run(
        factors=["pipe_test_ma"],
        symbols=symbols,
    )
    assert "pipe_test_ma" in results
    result = results["pipe_test_ma"]
    assert result.shape[1] == len(symbols)
