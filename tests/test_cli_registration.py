"""Regression test: CLI 10 domains and critical leaf commands are reachable.

Run via: pytest tests/test_cli_registration.py -v
"""

from __future__ import annotations

import argparse

import pytest

from analysis_v2.cli_commands import DOMAINS


def _collect_leaf_commands(
    parser: argparse.ArgumentParser, path: str = ""
) -> list[str]:
    """Recursively collect all leaf command paths that have a handler."""
    leaves: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for choice_name, subparser in action.choices.items():
                child_path = f"{path} {choice_name}" if path else choice_name
                leaves.extend(_collect_leaf_commands(subparser, child_path))
    handler = parser.get_default("handler")
    if handler is not None and path:
        leaves.append(path)
    return leaves


def test_14_domains() -> None:
    """There must be exactly 31 top-level domains.

    2026-07-28 P0.5 死代码清理新增 4 个（pipeline/trace/schema/dt，见
    docs/research/code_config_doc_boundary_20260728.md §6）：之前写了
    register() 但从未接进 _DOMAIN_SPECS，全库零 import 路径。

    2026-07-30 又接通 2 个（report / notify，见 cli_commands/__init__.py
    的 _DOMAIN_SPECS 注释）：模块早就存在，只是没接线。这个快照当时没跟着
    改，从那以后一直红——CI 那时跑不到 pytest（ruff 先失败短路），没人看见。
    2026-08-17 补上。
    """
    assert len(DOMAINS) == 31, f"Expected 31 domains, got {len(DOMAINS)}"


@pytest.mark.slow
def test_all_domains_register() -> None:
    """All 12 domains must register without error."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    for d in DOMAINS:
        d.register(sub)
    registered = set()
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            registered.update(a.choices.keys())
    expected = {
        "api", "assess-run", "attribution", "backtest", "beta", "cheatsheet",
        "data", "dim", "doctor", "etf", "eval", "factor", "fusion", "market",
        "mine", "ml", "research", "score", "signal", "strategy", "task",
        "theme", "timing", "viz", "news",
        # 2026-07-28 P0.5 死代码清理新增，见 test_14_domains 注释：
        "pipeline", "trace", "schema", "dt",
        # 2026-07-30 接通，见 test_14_domains 注释：
        "report", "notify",
    }
    assert registered == expected, f"Domain mismatch: {registered} != {expected}"


@pytest.mark.slow
def test_critical_commands_exist() -> None:
    """Critical leaf commands must have handlers."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    for d in DOMAINS:
        d.register(sub)
    leaves = _collect_leaf_commands(parser)

    critical = [
        "data sync",
        "data meta",
        "factor list",
        "factor info",
        "factor expr",
        "eval run",
        "eval tear-sheet",
        "eval dedup",
        "mine ml",
        "mine sync",
        "backtest run",
        "timing scan",
        "timing signal list",
        "market state report",
        "market state run",
        "market score portfolio",
        "market score etf",
        "market score fund",
        "market score crowding",
        "market assess",
        "market dims",
        "market news sector-rank",
        "market news discover-concepts",
        "market news concept-heat",
        "viz chart",
    ]
    missing = [cmd for cmd in critical if cmd not in leaves]
    if missing:
        pytest.fail(f"Missing critical commands: {missing}")


@pytest.mark.slow
def test_market_aggregator_has_five_subcommands() -> None:
    """The 'market' domain aggregates all registered sub-commands."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    for d in DOMAINS:
        d.register(sub)
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction) and "market" in a.choices:
            market_p = a.choices["market"]
            sub_actions = set()
            for sa in market_p._actions:
                if isinstance(sa, argparse._SubParsersAction):
                    sub_actions.update(sa.choices.keys())
            break
    # 注意上面那个 `expected = {...}` 原本缩在 for 循环体里（缩进错位），
    # 恰好落在 `break` 之后，实际从未在 break 路径上执行到，靠的是循环
    # 结束后残留的名字——这里提出来放平。
    expected = {
        "state", "assess", "assess-run", "dims", "news", "score", "sentiment",
        # 2026-08-17：这批子命令一直存在，快照没收录。
        "preset",
        "sentiment-collect", "sentiment-real", "sentiment-run", "sentiment-s1",
        "sentiment-s2", "sentiment-tushare", "sentiment-verify",
    }
    assert sub_actions == expected, (
        f"Market sub-commands mismatch: {sub_actions} != {expected}"
    )


def test_old_modules_not_implicitly_loaded() -> None:
    """Old modules must not be implicitly loaded on import (pool only; research/signal are now expected)."""
    import sys
    old = ["analysis_v2.cli_commands.pool"]
    loaded = [m for m in old if m in sys.modules]
    if loaded:
        pytest.fail(f"Old modules implicitly loaded: {loaded}")


def test_all_simplified() -> None:
    """__all__ must only contain DOMAINS."""
    from analysis_v2.cli_commands import __all__
    assert __all__ == ["DOMAINS"], f"Unexpected __all__: {__all__}"
