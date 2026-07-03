"""
信号 → 截面因子桥接（向后兼容存根）

实际实现在 analysis_v2/signals/signal_factors.py。
此处为向后兼容而保留，新代码请从 analysis_v2.signals.signal_factors 导入。
"""

from analysis_v2.signals.signal_factors import *  # noqa: F403
from analysis_v2.signals.signal_factors import (  # noqa: F401
    _SIGNAL_FACTOR_DEFS,
    SignalStrengthFactor,
    _register_all,
)
