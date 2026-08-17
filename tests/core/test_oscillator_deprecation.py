"""Watch tests: 28+ oscillator 因子必须全标 deprecated。

防止:
  - 有人新增 oscillator 类时忘记加 status="deprecated"
  - 有人改 FactorRegistry 加载流程时把 sweep 钩子搞掉
  - 有人把 deprecated 改回 active (会破坏 daily batch skip 逻辑)

对应 docs/research/factor_backtest_diagnostic_20260730.md 的 168 次 0/168 正 Sharpe 结论。
"""

from __future__ import annotations

import importlib.util

import pytest

from analysis_v2.core.oscillator_set import (
    OSCILLATOR_FACTOR_NAMES,
    is_oscillator,
)
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.oscillator_sweep import (
    assert_all_oscillators_deprecated,
    mark_oscillators_deprecated,
)



# OSCILLATOR_FACTOR_NAMES 里的 MFI14 / WILLR14 / CCI5 由 `factors/technical_talib.py`
# 在 TA-Lib 可用时**动态注册**。TA-Lib 是可选 extra（pyproject: talib），CI 装的是
# `pip install -e .[dev]`、默认 `uv sync` 也不装，这三个名字就不在 registry 里，
# 下面四条"清单必须与 registry 对齐"的断言必然失败——那是环境缺可选依赖，不是
# sweep 钩子坏了。同文件另外三条不碰 registry 的用例不受影响，照常运行。
requires_talib = pytest.mark.skipif(
    importlib.util.find_spec("talib") is None,
    reason="MFI14/WILLR14/CCI5 由 TA-Lib 动态注册（extra: talib）",
)


def test_oscillator_names_count_at_least_28():
    """原诊断报告说 28 个, 我们列出 34 个 (含 talib 动态 + 子指标), 至少 28。"""
    assert len(OSCILLATOR_FACTOR_NAMES) >= 28, (
        f"OSCILLATOR_FACTOR_NAMES 应该 >= 28, 实际 {len(OSCILLATOR_FACTOR_NAMES)}"
    )


def test_is_oscillator_helper():
    assert is_oscillator("bbic") is True
    assert is_oscillator("cci_88") is True
    assert is_oscillator("pb_ratio") is False
    assert is_oscillator("champion_set_factor") is False


@requires_talib
def test_all_oscillators_in_registry():
    """OSCILLATOR_FACTOR_NAMES 里每个名字必须在 FactorRegistry 里 (否则下游 batch 找不到)。"""
    FactorRegistry._ensure_loaded()
    factors_dict = FactorRegistry._FactorRegistry__factors
    missing = [n for n in OSCILLATOR_FACTOR_NAMES if n not in factors_dict]
    assert not missing, f"OSCILLATOR_FACTOR_NAMES 中 {missing} 不在 registry"


@requires_talib
def test_all_oscillators_deprecated_via_sweep():
    """关键 invariant: sweep 后所有 oscillator 必须 status="deprecated"。"""
    not_deprecated, not_in_registry = assert_all_oscillators_deprecated()
    assert not_in_registry == [], (
        f"OSCILLATOR_FACTOR_NAMES 中以下不在 registry: {not_in_registry}"
    )
    assert not_deprecated == [], (
        f"以下 oscillator 因子未被标 deprecated (sweep 漏了): {not_deprecated}"
    )


@requires_talib
def test_mark_oscillators_deprecated_is_idempotent():
    """二次调用应返回 marked=0, already_deprecated=总数。"""
    mark_oscillators_deprecated()
    result = mark_oscillators_deprecated()
    assert result["marked"] == 0
    assert result["already_deprecated"] >= 28
    assert result["missing"] == 0


@requires_talib
def test_list_factors_default_excludes_oscillators():
    """B5 修复后默认 list 不应包含 oscillator (status default 仍是 None 但 deprecated 仍返回).
    注: 当前 default 仍是 None (B5 还没改), 显式 status='deprecated' 才过滤。
    """
    FactorRegistry._ensure_loaded()
    deprecated_list = FactorRegistry.list_factors(status="deprecated")
    # oscillator 必须是 deprecated 列表的子集
    in_deprecated = [n for n in OSCILLATOR_FACTOR_NAMES if n in deprecated_list]
    assert len(in_deprecated) == len(OSCILLATOR_FACTOR_NAMES), (
        f"deprecated 列表缺 oscillator: {set(OSCILLATOR_FACTOR_NAMES) - set(in_deprecated)}"
    )


def test_oscillator_names_have_no_duplicates():
    """OSCILLATOR_FACTOR_NAMES 内部无重复 (防止 _ensure_loaded 二次 sweep 干扰)。"""
    assert len(OSCILLATOR_FACTOR_NAMES) == len(set(OSCILLATOR_FACTOR_NAMES)), (
        f"OSCILLATOR_FACTOR_NAMES 有重复: {[n for n in OSCILLATOR_FACTOR_NAMES if OSCILLATOR_FACTOR_NAMES.count(n) > 1]}"
    )
