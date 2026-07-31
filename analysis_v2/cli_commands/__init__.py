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
    ("data", f"{_PACKAGE}.data"),
    ("factor", f"{_PACKAGE}.factor"),
    ("eval", f"{_PACKAGE}.eval_cmds"),
    ("mine", f"{_PACKAGE}.mine"),
    ("backtest", f"{_PACKAGE}.backtest"),
    ("timing", f"{_PACKAGE}.timing"),
    ("signal", f"{_PACKAGE}.signal"),
    ("market", f"{_PACKAGE}.market"),
    ("viz", f"{_PACKAGE}.viz"),
    ("theme", f"{_PACKAGE}.theme"),
    ("attribution", f"{_PACKAGE}.attribution"),
    ("research", f"{_PACKAGE}.research_cmds"),
    ("assess-run", f"{_PACKAGE}.assess_run"),
    ("beta", f"{_PACKAGE}.beta"),
    ("cheatsheet", f"{_PACKAGE}.cheatsheet"),
    ("api", f"{_PACKAGE}.api"),
    ("doctor", f"{_PACKAGE}.doctor"),
    ("task", f"{_PACKAGE}.task"),
    ("dim", f"{_PACKAGE}.dim_cmds"),
    ("etf", f"{_PACKAGE}.etf"),
    ("strategy", f"{_PACKAGE}.strategy_commands"),
    ("fusion", f"{_PACKAGE}.fusion"),
    ("score", f"{_PACKAGE}.score"),
    ("ml", f"{_PACKAGE}.ml"),
    (
        "news",
        f"{_PACKAGE}.news",
    ),  # 2026-07-24: 注册 cli_commands/news.py（discover-concepts / sector-rank / concept-heat / collect-raw / afterhours-scan）
    (
        "report",
        f"{_PACKAGE}.report_commands",
    ),  # 2026-07-30: 接通 report 域（market / weekly / compare），原 cli_commands/report_commands.py 已存在但未接线
    (
        "notify",
        f"{_PACKAGE}.notify",
    ),  # 2026-07-30: 接通 notify 域（slack / feishu / dingtalk webhook + log 兜底，5 module 已存在但 CLI 未接线）
    # 2026-07-28 P0.5 死代码清理（见 docs/research/code_config_doc_boundary_20260728.md §6）：
    # 以下 3 个模块此前写了 register() 但从未接线，全库零 import 路径。
    (
        "pipeline",
        f"{_PACKAGE}.pipeline_cli",
    ),  # 后台任务查询（status/logs/list/cancel/wait）；run 编排子命令已删除，见模块 docstring
    (
        "trace",
        f"{_PACKAGE}.backtest_trace",
    ),  # 回测决策追踪：分析某次回测某个调仓日的选股决策
    ("schema", f"{_PACKAGE}.schema_cmds"),  # schema 数据字典 / 质量分析报告生成
    (
        "dt",
        f"{_PACKAGE}.signal_dt",
    ),  # 龙虎榜事件预测 / 回测 / regime alpha（与 signal 域概念不重叠）
]

for _name, _path in _DOMAIN_SPECS:
    DOMAINS.append(_LazyDomain(_path))


__all__ = [
    "DOMAINS",
]
