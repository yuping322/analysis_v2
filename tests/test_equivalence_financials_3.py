"""Equivalence tests for financials factors (batch 3/4): compute() vs compute_batch()."""

from __future__ import annotations

import os
import re
import numpy as np
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors import FactorRegistry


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


def _financials_package_text() -> str:
    """Concatenate analysis_v2/factors/financials/*.py in stable sorted order.

    analysis_v2/factors/financials.py (legacy monolithic module) is shadowed
    by the analysis_v2/factors/financials/ package of the same name -- Python
    resolves imports to the package, so the .py file was dead code and has
    been removed. This reads the live package instead.
    """
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg_dir = os.path.join(_root, "analysis_v2/factors/financials")
    parts = []
    for fname in sorted(os.listdir(pkg_dir)):
        if fname.endswith(".py"):
            with open(os.path.join(pkg_dir, fname)) as fh:
                parts.append(fh.read())
    return "\n".join(parts)


_extracted = []
text = _financials_package_text()
# handle multi-line: @FactorRegistry.register(\n    "name", ...)
text = text.replace("\n", " ")
for m in re.finditer(r'@FactorRegistry\.register\(\s*"([^"]+)"', text):
    _extracted.append(m.group(1))
_factor_names = _extracted[56:84]


def _test_equivalence(factor_name: str):
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    try:
        factor = FactorRegistry.get(factor_name)
    except ValueError:
        pytest.skip(f"not registered: {factor_name}")

    old = {}
    for sym in SYMBOLS:
        s = factor.compute(sym, end_date=END_DATE)
        if s is not None and not s.empty:
            old[sym] = s

    if not old:
        pytest.skip(f"no compute results: {factor_name}")

    try:
        new = factor.compute_batch(SYMBOLS, end_date=END_DATE, start_date=START_DATE)
    except Exception as e:
        pytest.fail(f"compute_batch failed: {factor_name}: {e}")

    if new is None or new.empty:
        pytest.skip(f"batch empty: {factor_name}")

    for sym in SYMBOLS:
        if sym not in old:
            continue
        os = old[sym]
        if sym not in new.columns or new[sym].dropna().empty:
            continue

        ns = new[sym]
        common = os.index.intersection(ns.index)
        ov = os.loc[common].values.astype(float)
        nv = ns.loc[common].values.astype(float)

        if np.all(np.isnan(ov)) and np.all(np.isnan(nv)):
            continue

        mm = ~np.isclose(ov, nv, atol=1e-5, rtol=1e-3, equal_nan=True)
        if mm.any():
            md = np.nanmax(np.abs(ov - nv))
            fi = np.where(mm)[0]
            pytest.fail(
                f"{factor_name}[{sym}]: {mm.sum()}/{len(ov)} differ, "
                f"max_diff={md:.4e}, first at index={common[fi[0]]}"
            )


@pytest.mark.parametrize("factor_name", _factor_names)
def test_financials_3_equivalence(factor_name):
    _test_equivalence(factor_name)
