"""每一条 CLI 命令都必须在 docs/reference/cli_command_map.md 里有归属。

`tests/test_docs_task_commands.py` 防的是"文档引用了不存在的命令"；
本测试防的是反方向——**新增了命令却没人知道该在什么时候用**。

历史上这个方向已经烂过：cli_commands/__init__.py 的 docstring 写 7/9 个域、
实际已有 23 个（见 docs/design/cli_capability_alignment_20260715.md）；
pipeline_cli / trace / schema / dt 四个模块写了 register() 但从未接线，
全库零 import 路径，直到 2026-07-28 才被发现。

覆盖表里的归属只有五类：三个场景的某一步（S1.x / S2.x / S3.x）、
别名（ALIAS）、开发自检（DEV）。新增命令时挑一类填进表，否则本测试红灯。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

MAP_DOC = (
    Path(__file__).resolve().parent.parent / "docs" / "reference" / "cli_command_map.md"
)

_ROW = re.compile(r"^\|\s*`analysis-v2 ([a-z0-9][a-z0-9 -]*?)`\s*\|", re.MULTILINE)


def _leaf_commands() -> set[str]:
    """走真实 argparse 树，收集所有叶子命令路径。"""
    from analysis_v2.cli_commands import DOMAINS

    parser = argparse.ArgumentParser(prog="analysis-v2")
    sub = parser.add_subparsers(dest="domain")
    for mod in DOMAINS:
        mod.register(sub)

    out: set[str] = set()

    def walk(p: argparse.ArgumentParser, prefix: list[str], depth: int = 0) -> None:
        if depth > 4:
            return
        for action in p._actions:
            if not isinstance(action, argparse._SubParsersAction):
                continue
            for name, child in action.choices.items():
                path = [*prefix, name]
                has_sub = any(
                    isinstance(a, argparse._SubParsersAction) for a in child._actions
                )
                if has_sub:
                    walk(child, path, depth + 1)
                else:
                    out.add(" ".join(path))

    walk(parser, [])
    return out


def _mapped_commands() -> set[str]:
    return {m.group(1).strip() for m in _ROW.finditer(MAP_DOC.read_text("utf-8"))}


def test_map_doc_exists() -> None:
    """防止本测试因为文档被删而静默变成空跑。"""
    assert MAP_DOC.exists(), f"{MAP_DOC} 不存在"
    assert len(_mapped_commands()) >= 100


def test_every_command_has_a_scenario() -> None:
    """新增 CLI 命令必须在同一个提交里登记到覆盖表。"""
    missing = sorted(_leaf_commands() - _mapped_commands())
    assert not missing, (
        "以下命令没有在 docs/reference/cli_command_map.md 登记，"
        "用户不知道它们该在什么时候用：\n  "
        + "\n  ".join(missing)
        + "\n\n给每条命令挑一个归属：三个场景的某一步 / ALIAS / DEV。"
    )


def test_map_has_no_dead_commands() -> None:
    """删除/改名 CLI 命令必须在同一个提交里改覆盖表。"""
    dead = sorted(_mapped_commands() - _leaf_commands())
    assert not dead, (
        "覆盖表引用了不存在的命令（改名或已退役）：\n  "
        + "\n  ".join(dead)
        + "\n\n改 CLI 命令名时要在同一个提交里改 docs/reference/cli_command_map.md。"
    )
