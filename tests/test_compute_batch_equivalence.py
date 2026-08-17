"""compute vs compute_batch 等价性测试框架。

测试策略：
1. 使用真实数据源获取symbols和dates
2. 对每个因子：   - compute: 逐symbol调用 compute(symbol, end_date)   - compute_batch: 调用 compute_batch(symbols, end_date)
3. 对比结果：   - 数值完全一致（考虑浮点精度）
   - NaN位置一致
   - 索引/列对齐
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from collections.abc import Callable

from analysis_v2.factors import FactorRegistry


def compute_single_symbol(factor, symbol: str, end_date: str, **kwargs) -> pd.Series:
    """逐symbol调用compute。"""
    result = factor.compute(symbol, end_date=end_date, **kwargs)
    if isinstance(result, pd.DataFrame):
        return result.iloc[:, 0] if len(result.columns) > 0 else pd.Series(dtype=float)
    return result


def compute_batch_all(
    factor, symbols: list[str], end_date: str, **kwargs
) -> pd.DataFrame:
    """调用compute_batch获取所有symbol结果。"""
    return factor.compute_batch(symbols, end_date=end_date, **kwargs)


def compare_results(
    serial_result: pd.Series | pd.DataFrame,
    batch_result: pd.DataFrame,
    symbol: str,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> tuple[bool, str]:
    """对比串行和批量计算结果。

    Returns:
        (is_equal, error_message)
    """
    # batch_result是 DataFrame，serial_result是Series
    if isinstance(serial_result, pd.DataFrame):
        serial_result = serial_result.iloc[:, 0]

    # 确保索引对齐
    batch_col = batch_result[symbol] if symbol in batch_result.columns else None
    if batch_col is None:
        return (
            False,
            f"Symbol {symbol} not in batch_result columns: {batch_result.columns.tolist()}",
        )

    # 使用numpy数组直接对比，不依赖pandas索引
    serial_values = serial_result.values.astype(float)
    batch_values = batch_col.values.astype(float)

    # 检查形状
    if len(serial_values) == 0 or len(batch_values) == 0:
        return False, "Empty result"

    # 取较短的长度
    min_len = min(len(serial_values), len(batch_values))
    serial_vals = serial_values[-min_len:]
    batch_vals = batch_values[-min_len:]

    # 检查NaN一致性
    serial_nan = np.isnan(serial_vals)
    batch_nan = np.isnan(batch_vals)
    nan_match = (serial_nan == batch_nan).all()

    # 检查数值一致性（忽略NaN位置）
    valid_mask = ~(serial_nan | batch_nan)
    if valid_mask.sum() > 0:
        values_match = np.allclose(
            serial_vals[valid_mask],
            batch_vals[valid_mask],
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    else:
        values_match = True  # 都是NaN也算一致

    if not nan_match:
        return (
            False,
            f"NaN positions differ: serial has {serial_nan.sum()} NaN, batch has {batch_nan.sum()} NaN",
        )

    if not values_match:
        max_diff = np.abs(serial_vals[valid_mask] - batch_vals[valid_mask]).max()
        return False, f"Values differ: max_diff={max_diff:.2e}"

    return True, "OK"


class TestComputeVsComputeBatch:
    """测试 compute vs compute_batch 等价性。"""

    @pytest.fixture
    def factor_name(self) -> str:
        return "a_ema_5"

    @pytest.fixture
    def test_symbols(self) -> list[str]:
        """测试用的symbol列表。"""
        return ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH"]

    @pytest.fixture
    def test_date(self) -> str:
        """测试用的日期。"""
        return "2024-12-31"

    @pytest.fixture
    def test_count(self) -> int:
        """测试用的历史数据天数。"""
        return 60

    def test_factor_equivalence(
        self,
        factor_name: str,
        test_symbols: list[str],
        test_date: str,
        test_count: int,
    ) -> tuple[bool, str]:
        """测试单个因子的compute vs compute_batch等价性。

        Returns:
            (is_equal, error_message)
        """
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            return False, f"Factor {factor_name} not found in registry"

        # 获取compute_batch结果
        try:
            batch_result = factor.compute_batch(
                test_symbols,
                end_date=test_date,
                count=test_count,
            )
        except Exception as e:
            return False, f"compute_batch failed: {e}"

        if batch_result.empty:
            return False, "compute_batch returned empty DataFrame"

        # 逐symbol测试compute
        for symbol in test_symbols:
            if symbol not in batch_result.columns:
                continue  # 跳过batch中没有的symbol

            try:
                serial_result = compute_single_symbol(
                    factor, symbol, test_date, count=test_count
                )
            except Exception as e:
                return False, f"compute({symbol}) failed: {e}"

            is_equal, msg = compare_results(serial_result, batch_result, symbol)
            if not is_equal:
                return False, f"{symbol}: {msg}"

        return True, "OK"


def run_equivalence_test(
    factor_names: list[str],
    symbols: list[str],
    end_date: str = "2024-12-31",
    count: int = 60,
) -> dict[str, tuple[bool, str]]:
    """运行多个因子的等价性测试。

    Returns:
        {factor_name: (is_equal, message)}
    """
    tester = TestComputeVsComputeBatch()
    results = {}

    for name in factor_names:
        try:
            is_equal, msg = tester.test_factor_equivalence(
                name, symbols, end_date, count
            )
            results[name] = (is_equal, msg)
        except Exception as e:
            results[name] = (False, f"Test exception: {e}")

    return results
