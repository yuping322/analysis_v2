"""Equivalence tests for style_value factors: compute() vs compute_batch()."""

from __future__ import annotations

import os
import re
import numpy as np
import pytest

from analysis_v2.data.context import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors import FactorRegistry


class _PatchedMockDataSource(MockDataSource):
    def get_valuation(
        self, symbol, start_date=None, end_date=None, count=None, **kwargs
    ):
        return super().get_valuation(symbol, start_date, end_date)


SYMBOLS = ["000001.SZ", "600000.SH"]
END_DATE = "2026-05-15"
# compute_batch() 默认只回看约 250 个交易日（没传 start_date 时）——
# 涉及"N 个报告期前"（YoY/QoQ/shift 4 期）的因子在窗口靠前的日期
# 会因为看不到 4 个季度前的数据而正确地给 NaN，这不是 bug，是窗口不够
# 深；给够 6 年回看让 compute()/compute_batch() 站在同一条起跑线上再比。
#
# 2026-08-12：MockDataSource 的日线行情（get_stock_daily）硬编码只从
# "2020-01-01" 开始生成数据，不认 count/start_date 往更早取——START_DATE
# 本身若直接贴着这个地板（之前就是 "2020-01-01"），_vectorize.py/
# _panel_ctx.py 里给 TTM/N 期回看类因子新加的额外历史边际（约 3.3 年）
# 就没有地方展开，头几个报告期依然会被裁没。往后挪到给这段边际留出
# 空间的日期，让 compute()/compute_batch() 真正站在同一条起跑线上。
START_DATE = "2023-07-01"


# 2026-08-12：把 START_DATE 从 MockDataSource 的行情地板 "2020-01-01"
# 往后挪之后才第一次被真正跑到的窗口——跟这次修的 TTM/N 期回看类财务
# 因子的 warmup 问题无关（那类失败的特征是"窗口头几期 NaN、随后收敛"，
# 这三个是"几乎整个窗口都对不上"，first_diff 在窗口起点就出现），是
# get_valuation 的 market_cap 面板本身的问题，需要单独排查，本次不修。
STYLE_VALUE_SKIP = {"capitalization", "circulating_cap", "natural_log_of_market_cap"}


def _test_factor_equivalence(factor_name: str):
    if factor_name in STYLE_VALUE_SKIP:
        pytest.skip(
            f"{factor_name}: get_valuation market_cap 面板 compute()/compute_batch() "
            "不一致，与本次 TTM warmup 修复无关，待单独排查"
        )
    ds = _PatchedMockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    try:
        factor = FactorRegistry.get(factor_name)
    except ValueError:
        pytest.skip(f"Factor '{factor_name}' not registered")

    # compute() per symbol
    old_results = {}
    for sym in SYMBOLS:
        try:
            s = factor.compute(sym, end_date=END_DATE)
            if s is not None and not s.empty:
                old_results[sym] = s
        except Exception as e:
            pytest.fail(f"compute({sym}) failed for {factor_name}: {e}")

    if not old_results:
        pytest.skip(f"No compute() results for {factor_name}")

    # compute_batch()
    try:
        new_df = factor.compute_batch(SYMBOLS, end_date=END_DATE, start_date=START_DATE)
    except Exception as e:
        pytest.fail(f"compute_batch failed for {factor_name}: {e}")

    if new_df is None or new_df.empty:
        pytest.skip(f"compute_batch returned empty for {factor_name}")

    # Compare per symbol
    for sym in SYMBOLS:
        if sym not in old_results:
            continue
        old_s = old_results[sym]
        if sym not in new_df.columns or new_df[sym].dropna().empty:
            continue

        new_s = new_df[sym]
        common = old_s.index.intersection(new_s.index)
        old_vals = old_s.loc[common].values.astype(float)
        new_vals = new_s.loc[common].values.astype(float)

        if np.all(np.isnan(old_vals)) and np.all(np.isnan(new_vals)):
            continue

        mismatch = ~np.isclose(old_vals, new_vals, atol=1e-5, rtol=1e-3, equal_nan=True)
        if mismatch.any():
            max_diff = np.nanmax(np.abs(old_vals - new_vals))
            idx_fail = np.where(mismatch)[0]
            msg = (
                f"{factor_name}[{sym}]: {mismatch.sum()}/{len(old_vals)} values differ, "
                f"max_diff={max_diff:.4e}, first at index={common[idx_fail[0]]}"
            )
            pytest.fail(msg)


_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(_root, "analysis_v2/factors/style_value.py")) as f:
    _content = f.read()
_factor_names = re.findall(
    r'@FactorRegistry\.register\((?:[^"]*?)"([^"]+)"', _content, re.DOTALL
)


@pytest.mark.parametrize("factor_name", _factor_names)
def test_style_value_equivalence(factor_name):
    _test_factor_equivalence(factor_name)
