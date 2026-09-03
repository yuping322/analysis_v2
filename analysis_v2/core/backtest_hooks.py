"""回测能力的跨层注入点 —— 让 L1 的评估报告跑回测，而不反向 import L2。

背景（2026-08-15）：`evaluation/reporting/` 的三个模块要跑回测拿曲线：

    factor_report.py    BacktestConfig（默认配置）、BacktestRunner（跑回测）
    unified.py          BacktestConfig、BacktestRunner
    oos_certificate.py  purged_walk_forward_backtest（跑 OOS walk-forward）

evaluation 在 Layer 1、backtesting 在 Layer 2，直接 import 就是反向依赖。
原先全写成函数体内的延迟 import，运行时不炸，静态依赖照样成立（tach 判违规）。

为什么是注入而不是搬家：`BacktestRunner` / `purged_walk_forward_backtest`
是**执行核心**，按 CLAUDE.md 硬规则第 4 条与 ADR-0005，回测数学只能有一处
实现，它们必须留在 backtesting。所以只能由 evaluation 这边改成"要一个回测
能力"，具体实现由 backtesting 在被 import 时注册进来。

注册时机：`backtesting/__init__.py` 被 import 时。跑评估报告的调用方
（cli_commands / api / strategies）都在 backtesting 之上，正常链路必然已经
加载。真拿不到时 `require()` 抛的是一条能直接照做的提示，不是 KeyError。
"""

from __future__ import annotations

from typing import Any

from analysis_v2.core.registry import Registry

#: `BacktestRunner` 类本身（调用方自己 `Runner(config=...)` 实例化）
RUNNER = "runner"
#: `BacktestConfig` 数据类本身
CONFIG = "config"
#: `purged_walk_forward_backtest` 函数
PURGED_WALK_FORWARD = "purged_walk_forward"
#: `run_factor_strategy_backtest` 函数（top_k/rebalance/成本精确路径，
#: 区别于 RUNNER 背后的 quantile 简化路径，见 factor_strategy.py）
STRATEGY_RUNNER = "strategy_runner"
#: `FactorStrategyConfig` 数据类本身
STRATEGY_CONFIG = "strategy_config"


class BacktestHookRegistry(Registry):
    """回测能力注册表：名字 → 类/函数本身（不是实例）。

    存类而不是实例，因为 Runner 要按调用方的 config 现场构造。
    """

    _items: dict = {}  # noqa: RUF012 — 见 Registry：每个子类需要独立的 dict


def require(name: str) -> Any:
    """取一个已注册的回测能力，没有就抛可操作的错误。

    比 `BacktestHookRegistry.get(name)` 返回 None 强的地方在于：调用方全是
    "现在就要跑回测"的路径，拿不到就没法继续，与其让 None 在下游炸成
    `TypeError: 'NoneType' object is not callable`，不如在这里说清楚。
    """
    hook = BacktestHookRegistry.get(name)
    if hook is None:
        msg = (
            f"回测能力 '{name}' 尚未注册。它由 analysis_v2.backtesting 在被 import "
            f"时注册，请先 `import analysis_v2.backtesting` 后重试"
            f"（evaluation 在 Layer 1、backtesting 在 Layer 2，前者不能直接 "
            f"import 后者，故走此注入点）。"
        )
        raise RuntimeError(msg)
    return hook
