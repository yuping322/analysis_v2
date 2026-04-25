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
    """每个测试前确保数据源已设置"""
    ds = MockDataSource()
    DataSourceContext.set_data_source(ds)
    yield
    DataSourceContext.reset()


symbols = ["000001.SZ", "000002.SZ", "000003.SZ"]

def test_single_output():
    """测试单输出指标 (MA, RSI)"""
    print("=" * 60)
    print("测试单输出指标 (MA, RSI)")
    print("=" * 60)

    ma_factor = IndicatorFactor(
        name="ma_5", func=ma, inputs=["close"],
        params={"window": 5}, output_names=["value"]
    )
    result = ma_factor.compute_batch(symbols)
    print(f"\nMA_5 结果形状: {result.shape}")
    print(f"  列 (symbols): {list(result.columns)}")
    print(f"  索引类型: {type(result.index)}")
    assert result.shape[1] == len(symbols), f"期望 {len(symbols)} 列, 实际 {result.shape[1]}"
    assert not result.empty, "结果不应为空"
    print("  MA_5: PASS")

    rsi_factor = IndicatorFactor(
        name="rsi_14", func=rsi, inputs=["close"],
        params={"window": 14}, output_names=["value"]
    )
    result = rsi_factor.compute_batch(symbols)
    print(f"\nRSI_14 结果形状: {result.shape}")
    print(f"  列 (symbols): {list(result.columns)}")
    assert result.shape[1] == len(symbols), f"期望 {len(symbols)} 列, 实际 {result.shape[1]}"
    for col in result.columns:
        non_nan = result[col].dropna()
        if len(non_nan) > 0:
            assert non_nan.min() >= 0 and non_nan.max() <= 100, f"RSI 值超出范围: {col}"
    print("  RSI_14: PASS")


def test_multi_output():
    """测试多输出指标 (MACD, BOLL, KDJ)"""
    print("\n" + "=" * 60)
    print("测试多输出指标 (MACD, BOLL, KDJ)")
    print("=" * 60)

    macd_factor = IndicatorFactor(
        name="macd", func=macd, inputs=["close"],
        params={"fast": 12, "slow": 26, "signal": 9},
        output_names=["dif", "dea", "macd"]
    )
    result = macd_factor.compute_batch(symbols)
    print(f"\nMACD 结果形状: {result.shape}")
    print(f"  列: {list(result.columns)}")
    expected_cols = 3 * len(symbols)
    assert result.shape[1] == expected_cols, f"期望 {expected_cols} 列, 实际 {result.shape[1]}"
    for out_name in ["dif", "dea", "macd"]:
        matching = [c for c in result.columns if c.startswith(out_name)]
        assert len(matching) == len(symbols), f"缺少 {out_name} 的列"
    print("  MACD: PASS")

    boll_factor = IndicatorFactor(
        name="boll", func=boll, inputs=["close"],
        params={"window": 20, "num_std": 2.0},
        output_names=["upper", "mid", "lower"]
    )
    result = boll_factor.compute_batch(symbols)
    print(f"\nBOLL 结果形状: {result.shape}")
    print(f"  列: {list(result.columns)}")
    expected_cols = 3 * len(symbols)
    assert result.shape[1] == expected_cols, f"期望 {expected_cols} 列, 实际 {result.shape[1]}"
    print("  BOLL: PASS")

    kdj_factor = IndicatorFactor(
        name="kdj", func=kdj, inputs=["high", "low", "close"],
        params={"n": 9, "m1": 3, "m2": 3},
        output_names=["k", "d", "j"]
    )
    result = kdj_factor.compute_batch(symbols)
    print(f"\nKDJ 结果形状: {result.shape}")
    print(f"  列: {list(result.columns)}")
    expected_cols = 3 * len(symbols)
    assert result.shape[1] == expected_cols, f"期望 {expected_cols} 列, 实际 {result.shape[1]}"
    print("  KDJ: PASS")


def test_multi_input_single_output():
    """测试多输入单输出指标 (ATR)"""
    print("\n" + "=" * 60)
    print("测试多输入单输出指标 (ATR)")
    print("=" * 60)

    atr_factor = IndicatorFactor(
        name="atr_14", func=atr, inputs=["high", "low", "close"],
        params={"window": 14}, output_names=["value"]
    )
    result = atr_factor.compute_batch(symbols)
    print(f"\nATR_14 结果形状: {result.shape}")
    print(f"  列 (symbols): {list(result.columns)}")
    assert result.shape[1] == len(symbols), f"期望 {len(symbols)} 列, 实际 {result.shape[1]}"
    assert not result.empty, "结果不应为空"
    print("  ATR_14: PASS")


def test_consistency():
    """验证向量化结果与逐 symbol 循环结果一致

    使用相同的数据源分别计算，避免 RNG 状态干扰。
    """
    print("\n" + "=" * 60)
    print("验证向量化结果与逐 symbol 循环结果一致")
    print("=" * 60)

    # 先用 batch 获取原始数据
    ds = DataSourceContext.get_data_source()
    batch = ds.get_stock_daily_batch(symbols, count=100)

    # 用原始数据手动计算 MA
    window = 10
    all_results = {}
    for symbol, df in batch.items():
        if df is not None and not df.empty:
            all_results[symbol] = df["close"].rolling(window=window).mean()

    expected_df = pd.DataFrame(all_results)

    # 向量化计算
    ma_factor = IndicatorFactor(
        name="ma_10", func=ma, inputs=["close"],
        params={"window": 10}, output_names=["value"]
    )
    batch_result = ma_factor.compute_batch(symbols)

    # 对齐比较
    common_index = batch_result.index.intersection(expected_df.index)
    common_cols = set(batch_result.columns) & set(expected_df.columns)

    for symbol in common_cols:
        batch_vals = batch_result.loc[common_index, symbol].dropna()
        expected_vals = expected_df.loc[common_index, symbol].dropna()
        common_idx = batch_vals.index.intersection(expected_vals.index)
        if len(common_idx) > 0:
            diff = (batch_vals.loc[common_idx] - expected_vals.loc[common_idx]).abs().max()
            assert diff < 1e-10, f"{symbol} 差异过大: {diff}"
            print(f"  {symbol}: 最大差异 = {diff:.2e} PASS")

    print("  一致性验证: PASS")


def test_via_registry():
    """通过 FactorRegistry 验证"""
    print("\n" + "=" * 60)
    print("通过 FactorRegistry 验证")
    print("=" * 60)

    FactorRegistry.register("test_ma_5", ma, inputs=["close"], params={"window": 5})

    factor = FactorRegistry.get("test_ma_5")
    result = factor.compute_batch(symbols)
    print(f"\ntest_ma_5 结果形状: {result.shape}")
    print(f"  列: {list(result.columns)}")
    assert result.shape[1] == len(symbols)
    print("  FactorRegistry 集成: PASS")


def test_empty_symbols():
    """测试空列表"""
    print("\n" + "=" * 60)
    print("测试边界情况")
    print("=" * 60)

    ma_factor = IndicatorFactor(
        name="ma_5", func=ma, inputs=["close"],
        params={"window": 5}, output_names=["value"]
    )

    result = ma_factor.compute_batch([])
    assert result.empty or result.shape[0] == 0
    print("  空 symbols 列表: PASS")


def test_via_pipeline():
    """通过 FactorPipeline 验证"""
    print("\n" + "=" * 60)
    print("通过 FactorPipeline 验证")
    print("=" * 60)

    from analysis_v2.factors.pipeline import FactorPipeline

    FactorRegistry.register("pipe_test_ma", ma, inputs=["close"], params={"window": 5})

    pipeline = FactorPipeline()
    results = pipeline.run(
        factors=["pipe_test_ma"],
        symbols=symbols,
    )
    assert "pipe_test_ma" in results
    result = results["pipe_test_ma"]
    print(f"\npipe_test_ma 结果形状: {result.shape}")
    print(f"  列: {list(result.columns)}")
    assert result.shape[1] == len(symbols)
    print("  FactorPipeline 集成: PASS")


if __name__ == "__main__":
    test_single_output()
    test_multi_output()
    test_multi_input_single_output()
    test_consistency()
    test_via_registry()
    test_empty_symbols()
    test_via_pipeline()

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
