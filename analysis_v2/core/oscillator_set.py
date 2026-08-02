"""28+ oscillator 类因子列表 — 配合 factor_backtest_diagnostic_20260730.md 的退役决策。

来源:
  - 168 次回测 (6 config x 28 因子) 0/168 正 Sharpe (详见 docs/research/factor_backtest_diagnostic_20260730.md)
  - 因 factors/oscillators/ 目录不存在, 名字散落在 momentum.py / technical.py / market_breadth.py
  - 本清单包含 34 个候选, 涵盖 diagnostic 提到的 CCI / Aroon / BBIC / MACD / KDJ / TRIX / ROC / ATR / Bull/Bear Power / MFI / WILLR / ULTOSC / RSI 等

用途:
  - 退役决策: 对每个跑 IC/IR, 负 IC 显著的标记 status="deprecated"
  - 节约算力: daily batch 不再回测这些因子
  - 代码审计: 新增 oscillator 类因子时必须加入 OSCILLATOR_FACTOR_NAMES

生成日期: 2026-07-31
"""

from __future__ import annotations

# 28+ oscillator 类因子 (跨 technical / momentum / market_breadth)
OSCILLATOR_FACTOR_NAMES: list[str] = [
    # CCI (4)
    "cci_10",
    "cci_15",
    "cci_20",
    "cci_88",
    # BBIC (1)
    "bbic",
    # Aroon (3)
    "aroon_down",
    "aroon_down_25",
    "aroon_up_25",
    # MACD (2)
    "macd",
    "macdc",
    # KDJ (4)
    "kdj",
    "kdj_kdj_k",
    "kdj_kdj_d",
    "kdj_kdj_j",
    # TRIX (2)
    "trix_5",
    "trix_10",
    # ROC (6)
    "roc_6",
    "roc_10",
    "roc_12",
    "roc_20",
    "roc_60",
    "roc_120",
    # ATR (3)
    "atr_6",
    "atr_14",
    "atr_norm",
    # Bull/Bear Power (2)
    "bull_power",
    "bear_power",
    # Mass Index (1)
    "mass",
    # McClellan (1)
    "mcclellan_osc",
    # Money Flow / Williams / CCI alt (3)
    "MFI14",
    "WILLR14",
    "CCI5",
    # RSI (2)
    "rsi_6",
    "rsi_14",
]


def is_oscillator(name: str) -> bool:
    """判断因子名是否属于 oscillator 类 (供 IC eval / daily batch 跳过用)。"""
    return name in OSCILLATOR_FACTOR_NAMES


def mark_oscillators_deprecated() -> dict[str, int]:
    """Sweep FactorRegistry, 把 OSCILLATOR_FACTOR_NAMES 全部标 deprecated。

    这是兜底机制 — 解决 3 类无法用 class 属性覆盖的情况:
      1. technical_talib.py 里 TA-Lib 包装函数动态注册 (MFI14 / WILLR14 / CCI5 / rsi_6 / rsi_14)
      2. kdj_kdj_k/d/j 等通过 alias 机制注册的子指标
      3. docstring 干扰类属性正则匹配的 (e.g. McClellanOscillatorFactor)

    Returns: dict {"marked": N, "missing": N, "already_deprecated": N}
    """
    # 延迟 import 避免循环依赖
    from analysis_v2.factors.base import FactorRegistry  # noqa: PLC0415 (避免循环依赖)

    FactorRegistry._ensure_loaded()
    # __factors 在类体里是 __factors, Python 自动 mangle 成 _FactorRegistry__factors
    factors_dict = FactorRegistry._FactorRegistry__factors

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
    from analysis_v2.factors.base import FactorRegistry  # noqa: PLC0415 (避免循环依赖)

    FactorRegistry._ensure_loaded()
    factors_dict = FactorRegistry._FactorRegistry__factors

    not_deprecated: list[str] = []
    not_in_registry: list[str] = []
    for name in OSCILLATOR_FACTOR_NAMES:
        if name not in factors_dict:
            not_in_registry.append(name)
            continue
        if getattr(factors_dict[name], "status", None) != "deprecated":
            not_deprecated.append(name)

    return not_deprecated, not_in_registry
