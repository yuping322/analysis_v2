"""
IC 内核不变量契约测试（P0.1）

背景：analysis_v2 中至少有 2 套独立的截面 IC 实现——
  - analysis_v2.core.ic_core.cross_sectional_ic  （scipy.stats.spearmanr 逐日循环，慢速权威实现）
  - analysis_v2.core.fast_ic._vectorized_rank_ic  （numpy 向量化秩相关，快速路径）

fast_ic.py 的模块级 docstring 与 _vectorized_rank_ic 的函数 docstring 都声称：
    "Numerically equivalent to ic_core.cross_sectional_ic(factor, returns,
    method='rank', min_stocks=min_stocks) ... same rank-average tie-breaking,
    same NaN/min_stocks handling"

但在本测试新增之前，全仓没有任何测试对这句话做数值验证。本文件的目的只有一个：
把这句声明变成可执行的、可回归的事实——而不是假设它为真。

若本文件全部通过：两套实现在随机数据 / 大量并列值(ties) / 稀疏 NaN /
min_stocks 边界四类场景下数值一致（容差 1e-9），后续可以放心地把
fast_ic 当作 ic_core 的性能等价替代来合并/复用。

若本文件出现失败：说明当前生产代码中，同一因子在不同评估入口
（凡是走 fast_ic 的路径 vs 凡是走 ic_core 的路径）会产出不同的 IC 值，
这是一个需要立即定位、且在修复前不能合并任何实现的正确性问题，
不属于本次"精简"范畴。

注：仓库内暂无 data_cache 真实数据（本环境为全新 clone，未跑过
`analysis-v2 data sync`），因此本测试使用确定性合成面板，不依赖磁盘数据。
这只覆盖"两个 IC 数学内核是否等价"，不覆盖 EvaluationEngine /
quick_eval / screen_factors / UnifiedEvaluator 四条 CLI/API 路径的
端到端一致性——那需要一份可复现的 data_cache 固定样本，超出本次可验证范围
（见方案文档 P0.1 的范围说明）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.core.fast_ic import _vectorized_rank_ic

TOL = 1e-9


def _assert_series_close(a: pd.Series, b: pd.Series, tol: float = TOL) -> None:
    """两个逐日 IC 序列在共同索引上必须几乎相等；NaN 位置也必须一致。"""
    common = a.index.union(b.index)
    a = a.reindex(common)
    b = b.reindex(common)

    a_nan = a.isna()
    b_nan = b.isna()
    assert (a_nan == b_nan).all(), (
        f"NaN 位置不一致:\n"
        f"仅 ic_core 为 NaN 的日期: {list(a.index[a_nan & ~b_nan])}\n"
        f"仅 fast_ic 为 NaN 的日期: {list(a.index[~a_nan & b_nan])}"
    )

    diff = (a - b).abs()
    max_diff = diff.max(skipna=True)
    if pd.notna(max_diff):
        assert max_diff < tol, (
            f"IC 数值差超过容差 {tol}: max_diff={max_diff}\n"
            f"最大差异出现在: {diff.idxmax()}"
        )


def _make_panel(rng: np.random.Generator, n_dates: int, n_symbols: int) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]
    return pd.DataFrame(
        rng.standard_normal((n_dates, n_symbols)), index=dates, columns=symbols
    )


class TestICKernelInvariant:
    """ic_core.cross_sectional_ic vs fast_ic._vectorized_rank_ic 数值等价性"""

    def test_random_dense_panel(self):
        """稠密随机面板：无 NaN、无并列值，最基础的一致性场景。"""
        rng = np.random.default_rng(20260728)
        factor = _make_panel(rng, n_dates=60, n_symbols=80)
        returns = _make_panel(rng, n_dates=60, n_symbols=80)

        ic_slow = cross_sectional_ic(
            factor.copy(), returns.copy(), method="rank", min_stocks=5
        )
        ic_fast = _vectorized_rank_ic(factor.copy(), returns.copy(), min_stocks=5)

        _assert_series_close(ic_slow, ic_fast)

    def test_heavy_ties(self):
        """因子值大量并列（如离散评分因子 0/1/2/3）：验证 rank-average tie-breaking 是否一致。

        这是两套实现最容易分叉的场景——scipy.spearmanr 与手写 rank(axis=1)
        对并列值的秩平均处理，理论上应该一致，但从未被验证过。
        """
        rng = np.random.default_rng(1)
        n_dates, n_symbols = 40, 60
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
        symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]

        # 因子只取 5 个离散档位 -> 每天必然出现大量并列
        factor = pd.DataFrame(
            rng.integers(0, 5, size=(n_dates, n_symbols)).astype(float),
            index=dates,
            columns=symbols,
        )
        returns = _make_panel(rng, n_dates, n_symbols)
        returns.index = dates
        returns.columns = symbols

        ic_slow = cross_sectional_ic(
            factor.copy(), returns.copy(), method="rank", min_stocks=5
        )
        ic_fast = _vectorized_rank_ic(factor.copy(), returns.copy(), min_stocks=5)

        _assert_series_close(ic_slow, ic_fast)

    def test_sparse_nan(self):
        """随机撒 NaN（因子缺失 + 收益缺失），验证两边对齐后的有效样本集是否一致。"""
        rng = np.random.default_rng(7)
        factor = _make_panel(rng, n_dates=50, n_symbols=70)
        returns = _make_panel(rng, n_dates=50, n_symbols=70)

        factor_mask = rng.random(factor.shape) < 0.3
        returns_mask = rng.random(returns.shape) < 0.3
        factor = factor.mask(factor_mask)
        returns = returns.mask(returns_mask)

        ic_slow = cross_sectional_ic(
            factor.copy(), returns.copy(), method="rank", min_stocks=5
        )
        ic_fast = _vectorized_rank_ic(factor.copy(), returns.copy(), min_stocks=5)

        _assert_series_close(ic_slow, ic_fast)

    def test_min_stocks_boundary(self):
        """每天有效样本数正好在 min_stocks 边界上下浮动，验证两边的截断阈值判断是否一致。"""
        rng = np.random.default_rng(42)
        n_dates, n_symbols, min_stocks = 30, 12, 5
        factor = _make_panel(rng, n_dates, n_symbols)
        returns = _make_panel(rng, n_dates, n_symbols)

        # 让每天的有效股票数在 min_stocks 附近抖动（有的天低于阈值、有的天刚好等于阈值）
        for i, date in enumerate(factor.index):
            valid_count = 3 + (i % 6)  # 3..8，横跨 min_stocks=5 这条线
            drop_n = n_symbols - valid_count
            if drop_n > 0:
                drop_cols = factor.columns[
                    rng.choice(n_symbols, size=drop_n, replace=False)
                ]
                factor.loc[date, drop_cols] = np.nan

        ic_slow = cross_sectional_ic(
            factor.copy(), returns.copy(), method="rank", min_stocks=min_stocks
        )
        ic_fast = _vectorized_rank_ic(
            factor.copy(), returns.copy(), min_stocks=min_stocks
        )

        _assert_series_close(ic_slow, ic_fast)

    def test_constant_factor_or_returns_yields_nan_both_sides(self):
        """某天因子或收益全为常数（std=0）：两边都应输出 NaN，而不是 0 或报错。"""
        rng = np.random.default_rng(99)
        n_dates, n_symbols = 10, 20
        factor = _make_panel(rng, n_dates, n_symbols)
        returns = _make_panel(rng, n_dates, n_symbols)

        # 第 3 天因子全部相同
        factor.iloc[3, :] = 1.0
        # 第 6 天收益全部相同
        returns.iloc[6, :] = 0.5

        ic_slow = cross_sectional_ic(
            factor.copy(), returns.copy(), method="rank", min_stocks=5
        )
        ic_fast = _vectorized_rank_ic(factor.copy(), returns.copy(), min_stocks=5)

        assert pd.isna(ic_slow.iloc[3])
        assert pd.isna(ic_fast.iloc[3])
        assert pd.isna(ic_slow.iloc[6])
        assert pd.isna(ic_fast.iloc[6])
        _assert_series_close(ic_slow, ic_fast)

    def test_ic_mean_and_std_summary_agree(self):
        """下游真正消费的是 ic_mean/ic_std 等汇总统计量，逐日序列一致自然推出汇总量一致，
        但仍显式断言一次，防止未来有人只改了汇总函数而不改逐日序列。"""
        from analysis_v2.core.ic_core import ic_mean, ic_std

        rng = np.random.default_rng(2026)
        factor = _make_panel(rng, n_dates=100, n_symbols=100)
        returns = _make_panel(rng, n_dates=100, n_symbols=100)

        ic_slow = cross_sectional_ic(
            factor.copy(), returns.copy(), method="rank", min_stocks=5
        )
        ic_fast = _vectorized_rank_ic(factor.copy(), returns.copy(), min_stocks=5)

        assert ic_mean(ic_slow) == pytest.approx(ic_mean(ic_fast), abs=TOL)
        assert ic_std(ic_slow) == pytest.approx(ic_std(ic_fast), abs=TOL)
