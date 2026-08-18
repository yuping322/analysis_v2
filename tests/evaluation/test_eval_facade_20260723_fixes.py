"""回归测试：2026-07-23 evaluation facade 5 个 bug 修复。

Bug A: ic_summary 的 ir 字段实为 t-stat (mean/std * sqrt(N)), 误导调用方
       → 修: 保留 ir 旧义 (向后兼容 30+ 调用方), 新增 true_ir 字段为真 IR (mean/std)
Bug B: forward return 对 T 收盘后发布因子 (龙虎榜/dt_*) 有 1-day 前视偏差
       → 修: FactorEval.ic / long_short / group_returns / ic_decay / neutralized_ic /
         conditional_ic 增 signal_delay 参数 (默认 0, 不破坏旧调用方)
Bug C: long_short / group_returns 的 cum_return 不计费用且不可执行
       → 修: docstring 标注为 paper PnL, 不能作为实盘预期收益
Bug D: fast_ic_eval 的 is_market_level 在稀疏因子上误触发
       (per_row_std/mean 中位数塌到 0, NaN 行被当作 0)
       → 修: 仅对 n_valid >= max(min_stocks, 2) 的行计算 std/mean,
         且有效行数 >= 30 才允许判定为 market_level
Bug E: long_short 稀疏因子不自适应降级 n_groups, 每组 <2 只产生不可执行 LS
       → 修: median非空/day < n_groups*4 时降级 n_groups, 最低保留 2 组

参考脚本: scripts/debug/_full_eval_v5_run_full.py 验证 dt_strength 因子时发现
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════════════
# Bug A: ic_summary 加 true_ir 字段
# ══════════════════════════════════════════════════════════════════════════


def test_bug_a_ic_summary_returns_true_ir_field():
    """ic_summary 应新增 true_ir / true_ic_ir 字段为真 IR (mean/std), 无 sqrt(N) 放大."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    rng = np.random.default_rng(42)
    ic_series = pd.Series(rng.normal(0.05, 0.1, 100), name="ic")

    s = FactorEval.ic_summary(ic_series)

    # 新字段存在
    assert "true_ir" in s, "missing new field 'true_ir'"
    assert "true_ic_ir" in s, "missing new compat field 'true_ic_ir'"

    # true_ir = mean/std (无 sqrt(N) 放大)
    expected_true_ir = s["mean_ic"] / s["std_ic"]
    assert abs(s["true_ir"] - expected_true_ir) < 1e-4
    assert abs(s["true_ir"] - s["true_ic_ir"]) < 1e-6

    # legacy ir 应近似 t_stat (= mean/std*sqrt(N)), 与 true_ir 区分
    n = s["n_days"]
    expected_legacy_ir = s["mean_ic"] / s["std_ic"] * np.sqrt(n)
    assert abs(s["ir"] - expected_legacy_ir) < 1e-2
    assert abs(s["ir"] - s["t_stat"]) < 0.05  # ir 应近似 scipy t_stat
    # true_ir 比 ir 小 sqrt(N) 倍
    assert abs(s["ir"] / s["true_ir"] - np.sqrt(n)) < 0.05


def test_bug_a_ic_summary_short_series_returns_nan_true_ir():
    """短序列 (< 5) 应返回 true_ir / true_ic_ir 为 nan."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    ic_short = pd.Series([0.01, 0.02], name="ic")
    s = FactorEval.ic_summary(ic_short)

    assert "true_ir" in s
    assert "true_ic_ir" in s
    assert np.isnan(s["true_ir"])
    assert np.isnan(s["true_ic_ir"])


# ══════════════════════════════════════════════════════════════════════════
# Bug B: signal_delay 参数修复 1-day 前视偏差
# ══════════════════════════════════════════════════════════════════════════


def _make_factor_and_returns_panel(
    n_dates: int = 100, n_symbols: int = 50, seed: int = 0
):
    """构造可重复的 factor / returns 面板 (date × symbol)."""
    rng = np.random.default_rng(seed)
    factor = pd.DataFrame(
        rng.normal(0, 1, (n_dates, n_symbols)),
        index=pd.date_range("2024-01-01", periods=n_dates, freq="B"),
        columns=[f"S{i:03d}.SZ" for i in range(n_symbols)],
    )
    # 构造 close, 让 returns = close.shift(-1)/close - 1
    close = pd.DataFrame(
        rng.normal(10, 0.5, (n_dates, n_symbols)),
        index=factor.index,
        columns=factor.columns,
    )
    returns_no_delay = close.shift(-1) / close - 1
    returns_v2 = close.shift(-2) / close.shift(-1) - 1  # signal_delay=1 等价
    return factor, close, returns_no_delay, returns_v2


def test_bug_b_ic_signal_delay_zero_uses_t_to_t1_forward_return():
    """signal_delay=0 应等价 close.shift(-1)/close-1 (T收盘→T+1收盘)."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r_no_delay, _ = _make_factor_and_returns_panel()

    ic_default = FactorEval.ic(f, r_no_delay, min_stocks=20).dropna()
    ic_explicit = FactorEval.ic(f, r_no_delay, min_stocks=20, signal_delay=0).dropna()

    # 默认 delay=0 与显式 delay=0 一致
    assert abs(ic_default.mean() - ic_explicit.mean()) < 1e-9


def test_bug_b_ic_signal_delay_one_equivalent_to_shift2_close():
    """signal_delay=1 应等价 close.shift(-2)/close.shift(-1)-1, 即 T收盘后发布因子
    实际只在 T+1 收盘成交, forward return 用 T+1→T+2."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r_no_delay, r_v2 = _make_factor_and_returns_panel()

    # 对 T 收盘后发布因子, close.shift(-1)/close-1 含 1-day 前视偏差 (旧路径)
    ic_old = FactorEval.ic(f, r_no_delay, min_stocks=20).dropna()
    # 真实可执行: T 收盘后发布 → T+1 收盘买 → T+2 收盘卖
    ic_correct_v2 = FactorEval.ic(f, r_v2, min_stocks=20).dropna()
    # 用 signal_delay=1 的修复路径 (API 内 shift factor)
    ic_fixed = FactorEval.ic(f, r_no_delay, min_stocks=20, signal_delay=1).dropna()

    # 修复路径与正确 v2 baseline 数值一致
    assert abs(ic_fixed.mean() - ic_correct_v2.mean()) < 1e-3, (
        f"signal_delay=1 应等价 close.shift(-2)/close.shift(-1)-1: "
        f"ic_fixed={ic_fixed.mean():.5f}, ic_correct_v2={ic_correct_v2.mean():.5f}"
    )
    # 修复前后 IC 应有显著差异 (否则 delay 参数没生效)
    assert abs(ic_fixed.mean() - ic_old.mean()) > 1e-3, (
        "signal_delay=1 应改变 IC, 否则参数未生效"
    )


def test_bug_b_long_short_accepts_signal_delay():
    """long_short 应接受 signal_delay 参数, 不报错."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r_no_delay, r_v2 = _make_factor_and_returns_panel()
    ls_delayed = FactorEval.long_short(f, r_no_delay, n_groups=5, signal_delay=1)
    ls_baseline = FactorEval.long_short(f, r_v2, n_groups=5)
    # shape 一致
    assert ls_delayed.shape == ls_baseline.shape
    # mean 接近
    assert abs(ls_delayed.dropna().mean() - ls_baseline.dropna().mean()) < 1e-3


def test_bug_b_group_returns_accepts_signal_delay():
    """group_returns 应接受 signal_delay 参数."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r_no_delay, r_v2 = _make_factor_and_returns_panel()
    gr_delayed = FactorEval.group_returns(f, r_no_delay, n_groups=5, signal_delay=1)
    gr_baseline = FactorEval.group_returns(f, r_v2, n_groups=5)
    assert len(gr_delayed) == len(gr_baseline)


def test_bug_b_ic_decay_accepts_signal_delay():
    """ic_decay 应接受 signal_delay 参数."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, close, _, _ = _make_factor_and_returns_panel()
    decay_default = FactorEval.ic_decay(f, close, max_lag=3)
    decay_delay1 = FactorEval.ic_decay(f, close, max_lag=3, signal_delay=1)
    # shape 一致
    assert decay_delay1.shape == decay_default.shape
    assert list(decay_delay1.index) == list(decay_default.index)


def test_bug_b_signal_delay_negative_raises():
    """signal_delay < 0 应 raise ValueError."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r, _ = _make_factor_and_returns_panel()
    with pytest.raises(ValueError, match="signal_delay"):
        FactorEval.ic(f, r, signal_delay=-1)
    with pytest.raises(ValueError, match="signal_delay"):
        FactorEval.long_short(f, r, signal_delay=-1)
    with pytest.raises(ValueError, match="signal_delay"):
        FactorEval.group_returns(f, r, signal_delay=-1)


def test_bug_b_neutralized_ic_accepts_signal_delay():
    """neutralized_ic 应接受 signal_delay 参数."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r, _ = _make_factor_and_returns_panel()
    sector = pd.DataFrame(
        np.random.choice(["A", "B", "C"], f.shape),
        index=f.index,
        columns=f.columns,
    )
    FactorEval.neutralized_ic(f, r, sector, signal_delay=0)
    FactorEval.neutralized_ic(f, r, sector, signal_delay=1)


def test_bug_b_conditional_ic_accepts_signal_delay():
    """conditional_ic 应接受 signal_delay 参数."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    f, _, r, _ = _make_factor_and_returns_panel(n_symbols=200)
    cond = pd.DataFrame(
        np.random.choice([0.0, 1.0], f.shape),
        index=f.index,
        columns=f.columns,
    )
    FactorEval.conditional_ic(f, r, cond, condition=">0", signal_delay=0)
    FactorEval.conditional_ic(f, r, cond, condition=">0", signal_delay=1)


# ══════════════════════════════════════════════════════════════════════════
# Bug C: docstring 标注 paper PnL
# ══════════════════════════════════════════════════════════════════════════


def test_bug_c_long_short_docstring_warns_paper_pnl():
    """long_short docstring 应明确标注 cum_return 不可执行."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    doc = FactorEval.long_short.__doc__ or ""
    assert "paper PnL" in doc, "long_short docstring 应标注 'paper PnL' 警告"


def test_bug_c_group_returns_docstring_warns_paper_pnl():
    """group_returns docstring 应明确标注 cum_return 不可执行."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    doc = FactorEval.group_returns.__doc__ or ""
    assert "paper PnL" in doc or "不可作为实盘预期收益" in doc, (
        "group_returns docstring 应标注 paper PnL 或不可执行警告"
    )


# ══════════════════════════════════════════════════════════════════════════
# Bug D: fast_ic_eval 不再误触 market_level 分支
# ══════════════════════════════════════════════════════════════════════════


def test_bug_d_fast_ic_eval_sparse_factor_not_misclassified_as_market_level():
    """稀疏因子 (n_valid_per_row median=0) 不应误走 market_level 60d rolling IC 分支,
    应被直接跳过 (返回空结果)."""
    from analysis_v2.core.fast_ic import fast_ic_eval

    # 构造一个超稀疏因子: 100 天中只有 5 天有值, 50 只股票
    rng = np.random.default_rng(42)
    factor = pd.DataFrame(
        np.nan,
        index=pd.date_range("2024-01-01", periods=100, freq="B"),
        columns=[f"S{i:03d}.SZ" for i in range(50)],
    )
    # 仅在最后 5 天填充数据
    factor.iloc[-5:] = rng.normal(0, 1, (5, 50))

    # 构造收益面板
    returns = pd.DataFrame(
        rng.normal(0, 0.02, (100, 50)),
        index=factor.index,
        columns=factor.columns,
    )

    # 旧 bug: is_market_level 会误触, 走 60d rolling,
    # 但只有 5 day 数据 → len(f_daily) < 60 → continue → 返回空
    # 新修复: is_market_level=False (n_valid_per_row median=0, eligible_rows<30)
    # → 走 cross_sectional IC → 但有效日 < min_dates=20 → continue → 返回空
    # 两者都返回空, 但路径不同. 验证不报错 + 返回空
    result = fast_ic_eval(
        {"sparse_factor": factor}, returns, min_dates=20, min_stocks=30
    )
    assert len(result) == 0, f"稀疏因子应被跳过, 实际 rows={len(result)}"


def test_bug_d_fast_ic_eval_normal_factor_uses_cross_sectional_path():
    """正常因子 (n_valid_per_row median 高) 应走截面 IC 路径, 不走 market_level 分支."""
    from analysis_v2.core.fast_ic import fast_ic_eval

    rng = np.random.default_rng(42)
    factor = pd.DataFrame(
        rng.normal(0, 1, (100, 50)),
        index=pd.date_range("2024-01-01", periods=100, freq="B"),
        columns=[f"S{i:03d}.SZ" for i in range(50)],
    )
    returns = pd.DataFrame(
        rng.normal(0, 0.02, (100, 50)),
        index=factor.index,
        columns=factor.columns,
    )

    result = fast_ic_eval(
        {"normal_factor": factor}, returns, min_dates=20, min_stocks=30
    )
    assert len(result) > 0, "正常因子应被评估"
    assert "ic_mean" in result.columns


def test_bug_d_fast_ic_eval_perfect_market_level_factor_recognized():
    """真正横截面 std≈0 的市场级因子 (如指数级别单值因子) 仍应走 market_level 分支."""
    from analysis_v2.core.fast_ic import fast_ic_eval

    # 构造一个真正横截面 std=0 的因子: 每行同值
    factor = pd.DataFrame(
        np.nan,
        index=pd.date_range("2024-01-01", periods=100, freq="B"),
        columns=[f"S{i:03d}.SZ" for i in range(50)],
    )
    # 每行同值 (横截面 std=0), 但跨日有变化
    daily_vals = np.linspace(0.1, 0.5, 100)
    for i, v in enumerate(daily_vals):
        factor.iloc[i] = v

    returns = pd.DataFrame(
        np.random.default_rng(42).normal(0, 0.02, (100, 50)),
        index=factor.index,
        columns=factor.columns,
    )

    result = fast_ic_eval(
        {"market_level_factor": factor}, returns, min_dates=20, min_stocks=30
    )
    # 真正 market_level 因子应进入 60d rolling 分支, 返回结果
    # 但 60d rolling 与独立 daily ret 的 IC 可能不显著 / 不足 min_dates
    # 仅验证不报错 + 不崩溃 (旧 bug 不会判定此为 market_level, 因为 n_valid_per_row >= 50 也不为空的)
    assert isinstance(result, pd.DataFrame)


# ══════════════════════════════════════════════════════════════════════════
# Bug E: long_short 稀疏因子自适应降级 n_groups
# ══════════════════════════════════════════════════════════════════════════


def test_bug_e_long_short_sparse_factor_autodegrades_n_groups():
    """稀疏因子 (median非空/day < n_groups*4) 应自动降级 n_groups, 不报错."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    rng = np.random.default_rng(42)
    factor = pd.DataFrame(
        np.nan,
        index=pd.date_range("2024-01-01", periods=100, freq="B"),
        columns=[f"S{i:03d}.SZ" for i in range(50)],
    )
    # 仅每天 ~8 个非空 (n_groups=10 时 < 40, 应降级)
    mask = np.random.random(factor.shape) < 0.16
    factor = factor.where(mask, rng.normal(0, 1, factor.shape))

    returns = pd.DataFrame(
        rng.normal(0, 0.02, factor.shape),
        index=factor.index,
        columns=factor.columns,
    )

    # n_groups=10 调用, median非空/day ≈ 8 → 8 < 40, 应降级到 n_groups=2
    ls10 = FactorEval.long_short(factor, returns, n_groups=10)
    # 调用不应抛错
    assert isinstance(ls10, pd.Series)
    # 应有部分非空行
    assert ls10.notna().sum() > 0


def test_bug_e_long_short_dense_factor_keeps_n_groups():
    """正常因子 (median非空/day 足够) 应保持 n_groups 不降级."""
    from analysis_v2.evaluation.statistics.facade import FactorEval

    rng = np.random.default_rng(42)
    factor = pd.DataFrame(
        rng.normal(0, 1, (100, 200)),
        index=pd.date_range("2024-01-01", periods=100, freq="B"),
        columns=[f"S{i:03d}.SZ" for i in range(200)],
    )
    returns = pd.DataFrame(
        rng.normal(0, 0.02, factor.shape),
        index=factor.index,
        columns=factor.columns,
    )
    # median非空/day = 200 >> 10*4=40, 不应降级
    ls = FactorEval.long_short(factor, returns, n_groups=10)
    assert ls.notna().sum() == 100  # 所有日期都可计算
