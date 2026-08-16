"""跨层探测器注入点 —— 让 L1 的因子用上 L2 的信号，而不反向 import。

背景（2026-08-15）：`factors/synergy_factor.py` 的主题共振因子要统计
"篮子里有多少只股票触发了突破信号"，实现在 `signals/breakthrough.py`
的 `BreakoutSignal`。factors 在 Layer 1、signals 在 Layer 2，直接 import
就是反向依赖；原先写成函数体内 `try: from ..signals.breakthrough import
BreakoutSignal / except: return 0`，运行时不炸，但静态依赖照样成立。

反转控制：本模块（Layer 0）定义"突破检测器长什么样"这个**契约**，
`signals` 侧在被 import 时把自己的实现注册进来，`factors` 侧只认注册表。
依赖方向变成 signals → core ← factors，两边都朝下。

注意注册时机：注册发生在 `analysis_v2.signals` 被 import 时
（`signals/__init__.py` 会 import `breakthrough`）。没有人 import signals
时注册表为空，取不到检测器——此时共振因子返回 0，与改造前 except 分支
的行为一致，不是新增的失败模式。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from analysis_v2.core.registry import Registry

if TYPE_CHECKING:
    import pandas as pd

BREAKOUT = "breakout"


@runtime_checkable
class DetectorLike(Protocol):
    """`detect(symbol, end_date) -> DataFrame`，含 `direction` 列。

    `signals/base.py::SignalBase` 的子类天然满足，无需改动它们。

    命名跟 `core/types.py::DataSourceLike` 一致，刻意**不叫** `SignalDetector`：
    那个名字已经被 `signals/base.py::SignalDetector`（一个真实的探测器容器类，
    还从包根导出）占了，同名会把"协议"和"实现"搅在一起。
    """

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame: ...


class SignalDetectorRegistry(Registry):
    """信号探测器**工厂**注册表：名字 → 可调用对象，调用后得到探测器实例。

    存工厂而不是实例，是因为探测器带参数（`BreakoutSignal(lookback_days=...,
    volume_mult=...)`），调用方要自己决定这些参数。
    """

    _items: dict = {}  # noqa: RUF012 — 见 Registry：每个子类需要独立的 dict
