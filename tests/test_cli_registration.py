"""Regression test: CLI 8 domains and critical leaf commands are reachable.

This test ensures the registration mechanism works — it was broken before
(lazy attrs never loaded), causing ~29 commands to be permanently unreachable.
Run via: pytest tests/test_cli_registration.py -v
"""

from __future__ import annotations

import argparse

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


def test_8_domains() -> None:
    """There must be exactly 8 top-level domains."""
    assert len(DOMAINS) == 8, f"Expected 8 domains, got {len(DOMAINS)}"


def test_all_domains_register() -> None:
    """All 8 domains must register without error."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    for d in DOMAINS:
        d.register(sub)
    registered = set()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            registered.update(action.choices.keys())
    assert registered == {
        "data", "factor", "eval", "mine", "backtest", "timing", "market", "viz"
    }, f"Domain mismatch: {registered}"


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
        "data pool",
        "factor list",
        "factor info",
        "factor expr",
        "eval tear-sheet",
        "eval dedup",
        "mine run",
        "mine ga list",
        "mine lab list",
        "backtest run",
        "timing scan",
        "timing signal list",
        "market state report",
        "market score portfolio",
        "market assess",
        "market dims",
        "market news sector-rank",
        "viz chart",
    ]
    for cmd in critical:
        assert cmd in leaves, f"Missing critical command: {cmd}"
