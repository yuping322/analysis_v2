"""CLI domain modules — each exposes a `register(subparsers)` function.

9 domains organized by 4-layer architecture:
- data:     Layer 0 · 数据管理
- factor:   Layer 1 · 因子计算/清单/导入
- eval:     Layer 3 · 因子评估/认证/审计
- mine:     Layer 3 · ML 训练/冠军因子同步
- backtest: Layer 2 · 回测/组合/风控
- timing:   Layer 2 · 择时引擎/信号
- market:   Layer 3 · 市场状态/评分/新闻
- viz:      Layer 3 · 可视化
- beta:     Layer 2 · ETF Beta 轮动策略
- cheatsheet: Agent 快速参考——现成设施查询
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

DOMAINS: list[_LazyDomain] = []

_PACKAGE = __package__


class _LazyDomain:
    """Defers importlib.import_module until register() is called."""

    def __init__(self, module_path: str) -> None:
        self._mod_path = module_path
        self._mod = None

    def register(self, subparsers) -> None:
        if self._mod is None:
            self._mod = importlib.import_module(self._mod_path)
        self._mod.register(subparsers)


_DOMAIN_SPECS: list[tuple[str, str]] = [
    ("data",     f"{_PACKAGE}.data"),
    ("factor",   f"{_PACKAGE}.factor"),
    ("eval",     f"{_PACKAGE}.eval_cmds"),
    ("mine",     f"{_PACKAGE}.mine"),
    ("backtest", f"{_PACKAGE}.backtest"),
    ("timing",   f"{_PACKAGE}.timing"),
    ("signal",   f"{_PACKAGE}.signal"),
    ("market",   f"{_PACKAGE}.market"),
    ("viz",      f"{_PACKAGE}.viz"),
    ("theme",    f"{_PACKAGE}.theme"),
    ("attribution", f"{_PACKAGE}.attribution"),
    ("research", f"{_PACKAGE}.research_cmds"),
    ("assess-run", f"{_PACKAGE}.assess_run"),
    ("beta",     f"{_PACKAGE}.beta"),
    ("cheatsheet", f"{_PACKAGE}.cheatsheet"),
    ("api",      f"{_PACKAGE}.api"),
    ("doctor",   f"{_PACKAGE}.doctor"),
    ("task",     f"{_PACKAGE}.task"),
    ("dim",      f"{_PACKAGE}.dim_cmds"),
    ("etf",      f"{_PACKAGE}.etf"),
    ("strategy", f"{_PACKAGE}.strategy_commands"),
    ("fusion",   f"{_PACKAGE}.fusion"),
    ("score",    f"{_PACKAGE}.score"),
]

for _name, _path in _DOMAIN_SPECS:
    DOMAINS.append(_LazyDomain(_path))


__all__ = [
    "DOMAINS",
]
