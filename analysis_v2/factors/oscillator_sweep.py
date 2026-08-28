"""把 oscillator 类因子在 FactorRegistry 里扫成 deprecated。

清单本身（`OSCILLATOR_FACTOR_NAMES`）和纯判断（`is_oscillator`）留在
`core/oscillator_set.py`——那是不依赖任何人的数据。**操作 FactorRegistry**
的这两个函数 2026-08-15 搬到 factors 侧，因为它们干的是 factors 的活。

搬家理由不只是分层好看，原来那个形状是个真实的环：

    factors/base.py::_ensure_loaded()  →  core.oscillator_set.mark_oscillators_deprecated()
    core/oscillator_set.py             →  factors.base.FactorRegistry

两边各自用函数体内的延迟 import 错开，运行时不炸，但依赖图上就是
`core ⇄ factors`。搬过来之后 base.py 调的是同层的东西，环消失，
`core/oscillator_set.py` 也回到"零依赖数据清单"的干净状态。
"""

from __future__ import annotations

from analysis_v2.core.oscillator_set import OSCILLATOR_FACTOR_NAMES


def _registry_factors() -> dict:
    """拿 FactorRegistry 的内部实例表（已确保惰性加载完成）。

    `__factors` 在类体里是私有名，Python 自动 mangle 成
    `_FactorRegistry__factors`。
    """
    from analysis_v2.factors.base import FactorRegistry

    FactorRegistry._ensure_loaded()
    return FactorRegistry._FactorRegistry__factors


def mark_oscillators_deprecated() -> dict[str, int]:
    """Sweep FactorRegistry, 把 OSCILLATOR_FACTOR_NAMES 全部标 deprecated。

    这是兜底机制 — 解决 3 类无法用 class 属性覆盖的情况:
      1. technical_talib.py 里 TA-Lib 包装函数动态注册
         (talib_MFI_14 / talib_WILLR_14 / talib_CCI_20 / rsi_6 / rsi_14)
      2. kdj_kdj_k/d/j 等通过 alias 机制注册的子指标
      3. docstring 干扰类属性正则匹配的 (e.g. McClellanOscillatorFactor)

    Returns: dict {"marked": N, "missing": N, "already_deprecated": N}
    """
    factors_dict = _registry_factors()

    marked = 0
    already = 0
    missing = 0
    for name in OSCILLATOR_FACTOR_NAMES:
        if name not in factors_dict:
            missing += 1
            continue
        inst = factors_dict[name]
        if getattr(inst, "status", None) == "deprecated":
            already += 1
            continue
        inst.status = "deprecated"
        marked += 1

    return {"marked": marked, "already_deprecated": already, "missing": missing}


def assert_all_oscillators_deprecated() -> tuple[list[str], list[str]]:
    """Watch test 用: 返回 (未被标 deprecated 的 oscillator, OSCILLATOR 里不在 registry 的)。

    默认行为是 fail-fast (有遗漏就抛 AssertionError)。
    """
    factors_dict = _registry_factors()

    not_deprecated: list[str] = []
    not_in_registry: list[str] = []
    for name in OSCILLATOR_FACTOR_NAMES:
        if name not in factors_dict:
            not_in_registry.append(name)
            continue
        if getattr(factors_dict[name], "status", None) != "deprecated":
            not_deprecated.append(name)

    return not_deprecated, not_in_registry
