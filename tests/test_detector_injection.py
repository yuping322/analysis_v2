"""L1 因子经注入点用上 L2 信号，且窗口参数真的透传。

背景（2026-08-15）：`factors/synergy_factor.py` 的主题共振因子要统计
"篮子里有多少只股票触发了突破信号"。原实现是函数体内
`try: from ..signals.breakthrough import BreakoutSignal / except: return 0`
——factors 在 Layer 1、signals 在 Layer 2，这是反向依赖；延迟 import 只是
让运行时不炸，静态依赖照样成立（tach 照报）。

改成经 `core/detectors.py::SignalDetectorRegistry` 注入后，顺带暴露并修掉了
一个被 except 吞掉的真 bug：

    BreakoutSignal(lookback_days=20, volume_mult=1.5)   # 原代码
    TypeError: __init__() got an unexpected keyword argument 'lookback_days'

`BreakoutSignal.__init__` 的签名是 `(window=20, data_source=None)`，那两个
关键字属于**另一个类** `VolumeBreakoutSignal`。构造必然抛 TypeError，被外层
`except Exception: return 0` 吞掉——也就是说 `theme_resonance_5d` /
`theme_resonance_20d` 两个因子长期恒为 0。既有测试没抓到，是因为它把
`_count_breakouts_in_basket` 整个 monkeypatch 掉了。

另外原代码把窗口写死成 20，传进来的 `lookback_days` 根本没用，5d 和 20d
两个因子因此**本该不同却完全一样**。现在按因子自己的窗口构造探测器。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.detectors import BREAKOUT, DetectorLike, SignalDetectorRegistry
from analysis_v2.factors import synergy_factor


@pytest.fixture
def _restore_registry():
    """注册表是进程级的，用完必须还原，否则污染同进程其它测试。"""
    original = SignalDetectorRegistry.get(BREAKOUT)
    yield
    if original is None:
        SignalDetectorRegistry.clear()
    else:
        SignalDetectorRegistry.register(BREAKOUT, original)


class _FakeDetector:
    """记录构造参数，并按 symbol 决定方向。"""

    constructed_with: dict = {}

    def __init__(self, window: int = 20):
        type(self).constructed_with["window"] = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        direction = "buy" if symbol in ("A", "C") else "sell"
        return pd.DataFrame([{"direction": direction}])


def test_real_breakout_signal_satisfies_the_protocol():
    """真实实现必须满足契约——否则注入点是摆设。"""
    import analysis_v2.signals  # noqa: F401 — import 即注册

    factory = SignalDetectorRegistry.get(BREAKOUT)
    assert factory is not None, "import analysis_v2.signals 后应完成注册"
    assert isinstance(factory(window=5), DetectorLike)


def test_breakout_signal_accepts_the_kwargs_we_pass(_restore_registry):
    """回归上面那个 TypeError：用因子实际会传的参数构造真实类。"""
    from analysis_v2.signals.breakthrough import BreakoutSignal

    signal = BreakoutSignal(window=5)
    assert signal.window == 5

    with pytest.raises(TypeError):
        # 原代码传的就是这两个（它们属于 VolumeBreakoutSignal），
        # 确认这不是"以后可能坏"，是当时确定会炸。
        BreakoutSignal(lookback_days=20, volume_mult=1.5)


def test_counts_breakouts_via_injected_detector(_restore_registry):
    _FakeDetector.constructed_with = {}
    SignalDetectorRegistry.register(BREAKOUT, _FakeDetector)

    n = synergy_factor._count_breakouts_in_basket(["A", "B", "C"], "2025-01-10", 5)

    assert n == 2, f"A/C 触发 buy、B 没有，应得 2，实际 {n}"


def test_window_is_threaded_through(_restore_registry):
    """5d 和 20d 两个因子必须真的用不同窗口——原代码写死 20。"""
    _FakeDetector.constructed_with = {}
    SignalDetectorRegistry.register(BREAKOUT, _FakeDetector)

    synergy_factor._count_breakouts_in_basket(["A", "B", "C"], "2025-01-10", 5)
    assert _FakeDetector.constructed_with["window"] == 5

    synergy_factor._count_breakouts_in_basket(["A", "B", "C"], "2025-01-10", 20)
    assert _FakeDetector.constructed_with["window"] == 20


def test_missing_registration_returns_zero(_restore_registry):
    """没人 import signals 时退回 0——与改造前 except 分支同语义。"""
    SignalDetectorRegistry.clear()

    assert synergy_factor._count_breakouts_in_basket(["A", "B", "C"], None, 5) == 0


def test_factors_does_not_import_signals_statically():
    """本次改造的目的本身：synergy_factor 不得再静态依赖 signals。"""
    import ast
    import pathlib

    src = pathlib.Path(synergy_factor.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    offenders = []
    for node in ast.walk(tree):
        # 函数体内的延迟 import 一样会被 ast.walk 扫到——这正是关键
        if isinstance(node, ast.ImportFrom) and node.module:
            if "signals" in node.module.split("."):
                offenders.append(f"{node.lineno}: {node.module}")
        elif isinstance(node, ast.ImportFrom) and node.level and node.module is None:
            continue

    assert not offenders, (
        "factors 不得 import signals（L1 → L2 反向依赖）。"
        "注意**延迟 import 不算绕过**，静态依赖照样成立：\n  "
        + "\n  ".join(offenders)
    )
