"""`analysis_v2.api` 必须自己完成跨层装配，不能要求外部消费方补 import。

背景（2026-08-15 分层重构 → 2026-08-17 修复）：

`f5e926d` 把两处注册责任改成了"被 import 时才发生"：

- `signals/__init__.py`  → 注册 25 个 `signal_*` 桥接因子进 FactorRegistry
- `backtesting/__init__.py` → 注册 BacktestRunner / BacktestConfig /
  purged_walk_forward_backtest 进 `core/backtest_hooks`

两处的 commit message 都断言"正常链路（CLI / api / 回测）都在它们之上，不受
影响"。实测不成立——`import analysis_v2.api` 之后 `analysis_v2.signals` 和
`analysis_v2.backtesting` 都不在 `sys.modules` 里，于是：

    >>> import analysis_v2.api
    >>> FactorRegistry.get("signal_ma_cross")
    ValueError: Unknown factor: signal_ma_cross。... 请先 `import analysis_v2.signals`

而 ADR-0006 规定 `analysis_v2/api/` 是外部消费方（qsearch）**唯一**允许 import
的模块。那条报错等于要求外部消费方违反 ADR-0006 才能拿到因子。

本文件把"门面自带装配"钉成断言。注意它必须在**子进程**里跑：同一个 pytest
进程里别的测试早就 import 过 signals/backtesting 了，在主进程里断言
`sys.modules` 恒真，测不出任何东西。
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

_TIMEOUT = 300


def _run(code: str) -> str:
    """在干净子进程里跑 code，返回 stdout；非 0 退出码直接失败。"""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT,
        check=False,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"子进程退出码 {proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout.strip()


def test_importing_api_registers_signal_factors():
    """只 import 门面就能拿到 signal_* 因子——不需要额外 import analysis_v2.signals。"""
    out = _run(
        """
        import analysis_v2.api  # noqa: F401
        from analysis_v2.factors.base import FactorRegistry

        names = FactorRegistry.list_factors()
        signal_names = [n for n in names if n.startswith("signal_")]
        # 能真的取出来，而不只是名字在列表里
        FactorRegistry.get("signal_ma_cross")
        print(len(signal_names))
        """
    )
    assert int(out) >= 25, (
        f"只 import analysis_v2.api 时只看到 {out} 个 signal_* 因子。"
        "门面没有装配 analysis_v2.signals——外部消费方（ADR-0006 只允许它们 "
        "import api）会拿不到这批因子。"
    )


def test_importing_api_registers_backtest_hooks():
    """只 import 门面就能拿到回测能力——evaluation/reporting 跑回测不该 RuntimeError。"""
    out = _run(
        """
        import analysis_v2.api  # noqa: F401
        from analysis_v2.core import backtest_hooks

        runner = backtest_hooks.require(backtest_hooks.RUNNER)
        config = backtest_hooks.require(backtest_hooks.CONFIG)
        backtest_hooks.require(backtest_hooks.PURGED_WALK_FORWARD)
        print(f"{runner.__name__},{config.__name__}")
        """
    )
    assert out == "BacktestRunner,BacktestConfig", out
