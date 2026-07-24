"""CLI domain modules — each exposes a `register(subparsers)` function.

域清单是 _DOMAIN_SPECS（下方），本 docstring 不重复列举、不写死数量，
避免与实际注册的域再度漂移（历史上曾出现 docstring 写 7/9 个域、
实际已有 23 个的漂移，见 docs/design/cli_capability_alignment_20260715.md）。
新增/移除域只需改 _DOMAIN_SPECS 一处。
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
    ("ml",       f"{_PACKAGE}.ml"),
    ("news",     f"{_PACKAGE}.news"),  # 2026-07-24: 注册 cli_commands/news.py（discover-concepts / sector-rank / concept-heat / collect-raw / afterhours-scan）
]

for _name, _path in _DOMAIN_SPECS:
    DOMAINS.append(_LazyDomain(_path))


__all__ = [
    "DOMAINS",
]
