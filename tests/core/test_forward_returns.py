"""
前向收益构造不变量契约测试（P0.2）

背景：仓库内至少 3 处独立构造"前向收益率面板"：
  - core.panel.build_returns_panel(close, periods)
        单步：r = close.shift(-p) / close - 1   （T 到 T+p 的一次性收益）
  - api.__init__.evaluate_factors 内联
        1 步：close_panel.pct_change(fill_method=None).shift(-1)
  - core.factor_cache.FactorCache.daily_returns
        直接读 stock_daily.change_pct 列 / 100（不依赖 close 面板）

本测试只验证前两者——都能从同一个 close 面板出发计算，具备可比性。
第三者（daily_returns）依赖磁盘 parquet 数据（stock_daily 表），本环境无
data_cache，不在本次可验证范围内（见方案文档 P0.2 范围说明）。

已知结论（需本测试钉住，而非停留在推断）：
  - p=1 时，build_returns_panel(close, periods=[1])[1] 应与
    close.pct_change(fill_method=None).shift(-1) 逐元素相等——
    因为 close.shift(-1)/close - 1 代数恒等于 pct_change(1).shift(-1)。
  - p>1 时二者不可比——api 路径没有 p>1 的实现，
    core.panel.build_returns_panel 是目前唯一支持多期前向收益的构造器。
    本文件对此仅做「多期结果自身的正确性」断言（与手工期望值比对），
    不去比较一个不存在的东西。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.panel import build_returns_panel


def _make_close_panel(
    rng: np.random.Generator, n_dates: int, n_symbols: int
) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]
    # 正价格序列（模拟收盘价的随机游走），避免除零/负价
    log_returns = rng.normal(0, 0.02, size=(n_dates, n_symbols))
    prices = 10.0 * np.exp(np.cumsum(log_returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=symbols)


class TestForwardReturnsSingleStepEquivalence:
    """core.panel.build_returns_panel 与 api 内联 pct_change 写法在 p=1 时的等价性"""

    def test_p1_equals_pct_change_shift_minus_1(self):
        rng = np.random.default_rng(20260728)
        close = _make_close_panel(rng, n_dates=40, n_symbols=15)

        # core/panel.py 的实现
        via_build_returns_panel = build_returns_panel(close.copy(), periods=[1])[1]

        # api/__init__.py:531 的内联写法
        via_api_inline = (
            close.copy().pct_change(fill_method=None).shift(-1).dropna(how="all")
        )

        common_idx = via_build_returns_panel.index.intersection(via_api_inline.index)
        assert len(common_idx) > 0, "两种实现在 p=1 场景下应有共同的有效日期"

        a = via_build_returns_panel.loc[common_idx]
        b = via_api_inline.loc[common_idx]
        diff = (a - b).abs().max().max()
        assert pd.isna(diff) or diff < 1e-9, (
            f"p=1 时 build_returns_panel 与 api 内联 pct_change/shift 应恒等，"
            f"实测最大差异 = {diff}"
        )

    def test_p1_matches_hand_computed_reference(self):
        """独立于两套实现之外，用最朴素的逐元素公式再算一遍，三方交叉验证。"""
        rng = np.random.default_rng(1)
        close = _make_close_panel(rng, n_dates=10, n_symbols=4)

        via_build_returns_panel = build_returns_panel(close.copy(), periods=[1])[1]

        # 手工参考实现：r[t] = close[t+1] / close[t] - 1
        hand = pd.DataFrame(index=close.index[:-1], columns=close.columns, dtype=float)
        for i in range(len(close) - 1):
            hand.iloc[i] = close.iloc[i + 1].to_numpy() / close.iloc[i].to_numpy() - 1

        common_idx = via_build_returns_panel.index.intersection(hand.index)
        assert len(common_idx) == len(hand.index), (
            "build_returns_panel 不应丢失有效日期"
        )
        diff = (
            (via_build_returns_panel.loc[common_idx] - hand.loc[common_idx])
            .abs()
            .max()
            .max()
        )
        assert diff < 1e-9


class TestForwardReturnsMultiPeriodSanity:
    """p>1 场景：仅验证 build_returns_panel 自身内部一致性（无 api 对照实现可比）"""

    def test_multi_period_matches_hand_computed_reference(self):
        rng = np.random.default_rng(2)
        close = _make_close_panel(rng, n_dates=30, n_symbols=6)
        periods = [1, 5, 10]

        result = build_returns_panel(close.copy(), periods=periods)

        for p in periods:
            hand = pd.DataFrame(
                index=close.index[: len(close) - p], columns=close.columns, dtype=float
            )
            for i in range(len(close) - p):
                hand.iloc[i] = (
                    close.iloc[i + p].to_numpy() / close.iloc[i].to_numpy() - 1
                )
            common_idx = result[p].index.intersection(hand.index)
            assert len(common_idx) == len(hand.index), f"period={p} 丢失了有效日期"
            diff = (result[p].loc[common_idx] - hand.loc[common_idx]).abs().max().max()
            assert diff < 1e-9, f"period={p} 与手工参考不一致，max diff={diff}"

    def test_single_step_vs_naive_compounding_diverge_for_p_gt_1(self):
        """
        文档化一个已知的语义陷阱，防止未来有人「优化」出这个 bug：

        若有人先用 daily_returns（1 日单步收益）算出 r1，再天真地写
        r1.shift(-p) 或 (1+r1).rolling(p).apply(prod) 去凑 p 日前向收益，
        这与 build_returns_panel 的 close.shift(-p)/close - 1 (单步直接构造)
        在数学上是等价的复利公式——但如果中间任何一步用了错误的对齐
        （例如 shift 方向反了，或者用 sum 而非 cumprod 做复利），
        结果就会静默偏离。这里显式证明"正确复利"与"单步构造"两条路径
        应该相等，而"简单加总"这条路径不相等，作为回归锚点。
        """
        rng = np.random.default_rng(3)
        close = _make_close_panel(rng, n_dates=20, n_symbols=5)
        p = 5

        via_build_returns_panel = build_returns_panel(close.copy(), periods=[p])[p]

        daily_ret = close.pct_change(fill_method=None)
        # 正确复利: (1+r1)*(1+r2)*...*(1+rp) - 1，通过 rolling window 从 t+1..t+p 累积
        compounded = (1 + daily_ret).rolling(window=p).apply(np.prod, raw=True) - 1
        compounded_aligned = compounded.shift(-p)  # 对齐到 t（决策日）

        common_idx = via_build_returns_panel.index.intersection(
            compounded_aligned.dropna(how="all").index
        )
        assert len(common_idx) > 0
        diff = (
            (
                via_build_returns_panel.loc[common_idx]
                - compounded_aligned.loc[common_idx]
            )
            .abs()
            .max()
            .max()
        )
        assert diff < 1e-6, (
            f"正确复利与单步构造在 p={p} 时应等价，实测差异={diff}——"
            "说明 build_returns_panel 或复利公式其中一处有 bug"
        )

        # 错误做法：简单线性加总（既不是单步构造也不是正确复利）
        naive_sum = daily_ret.rolling(window=p).sum().shift(-p)
        naive_diff = (
            (via_build_returns_panel.loc[common_idx] - naive_sum.loc[common_idx])
            .abs()
            .max()
            .max()
        )
        assert naive_diff > 1e-6, (
            "预期简单线性加总与正确前向收益不同（用于对比锚点）；"
            "若此断言失败，说明测试数据的波动率过低导致复利效应可忽略，"
            "应提高 rng 波动率而非删除本测试"
        )
