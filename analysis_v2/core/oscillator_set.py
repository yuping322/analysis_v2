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
    "talib_MFI_14",
    "talib_WILLR_14",
    "talib_CCI_20",
    # RSI (2)
    "rsi_6",
    "rsi_14",
]


_OSCILLATOR_KEYS = frozenset(name.lower() for name in OSCILLATOR_FACTOR_NAMES)


def is_oscillator(name: str) -> bool:
    """判断因子名是否属于 oscillator 类 (供 IC eval / daily batch 跳过用)。"""
    return name.lower() in _OSCILLATOR_KEYS


# `mark_oscillators_deprecated()` / `assert_all_oscillators_deprecated()`
# 2026-08-15 搬到 `factors/oscillator_sweep.py`。它们要读写 FactorRegistry 里的
# 因子实例，而本模块位于 Layer 0——原先两边各用延迟 import 错开，运行时不炸，
# 依赖图上却是实打实的 `core ⇄ factors` 环。搬走后本模块回到零依赖数据清单。
