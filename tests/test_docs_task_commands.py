"""docs/tasks/*.md 里的 analysis-v2 命令必须真实存在。

任务手册腐烂的根因是没有测试盯着：CLI 改了子命令名、退役了某个域，
文档不会自己报错，于是 `research ga-explore`（GA 已退役）、`research ml`
（已搬到 mine ml）、`research report`（域从未注册）这类命令能带着"活跃"
状态一直活到下一次人工审查。

本测试从手册的 bash 代码块里抽出 `analysis-v2 <domain> <sub> ...`，
对照真实 argparse 命令树断言 domain / 子命令存在。

只校验**子命令路径**，不校验参数——参数校验需要构造完整命令行，
误报率高于收益。参数写错仍需靠 `--help`（手册里已声明 --help 是唯一真相源）。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

TASKS_DIR = Path(__file__).resolve().parent.parent / "docs" / "tasks"

# 手册里作为「反例」写出来的命令：明确标注为不存在，正是本测试要防的东西。
# 出现在这些行里的命令跳过校验。
_COUNTEREXAMPLE_MARKERS = ("✗", "不存在", "旧版", "**不是**", "没有")

_BASH_BLOCK = re.compile(r"```bash\n(.*?)```", re.DOTALL)
_CMD = re.compile(r"\banalysis-v2\s+((?:[a-z0-9][a-z0-9-]*\s*){1,3})")


def _build_parser() -> argparse.ArgumentParser:
    """构造与 cli.py 相同的 parser（不执行任何命令）。"""
    from analysis_v2.cli_commands import DOMAINS

    parser = argparse.ArgumentParser(prog="analysis-v2")
    sub = parser.add_subparsers(dest="domain")
    for mod in DOMAINS:
        mod.register(sub)
    return parser


def _subparser_map(
    parser: argparse.ArgumentParser,
) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def _resolve(parser: argparse.ArgumentParser, tokens: list[str]) -> tuple[bool, str]:
    """沿子命令树逐级下探。返回 (是否合法, 失败说明)。"""
    current = parser
    walked: list[str] = []
    for tok in tokens:
        choices = _subparser_map(current)
        if not choices:
            # 已到叶子命令，后面的 token 是位置参数（如 `data sync daily`）
            return True, ""
        if tok not in choices:
            return False, (
                f"`analysis-v2 {' '.join([*walked, tok])}` 不存在；"
                f"{'该层' if walked else '顶层域'}可选：{sorted(choices)}"
            )
        walked.append(tok)
        current = choices[tok]
    return True, ""


def _extract_commands(md: Path) -> list[tuple[int, list[str]]]:
    """抽出 (行号, token 列表)。"""
    text = md.read_text(encoding="utf-8")
    out: list[tuple[int, list[str]]] = []
    for block in _BASH_BLOCK.finditer(text):
        base_line = text[: block.start()].count("\n") + 2
        for offset, line in enumerate(block.group(1).splitlines()):
            stripped = line.strip()
            if stripped.startswith("#") or any(
                m in line for m in _COUNTEREXAMPLE_MARKERS
            ):
                continue
            m = _CMD.search(line)
            if m:
                out.append((base_line + offset, m.group(1).split()))
    return out


def _task_files() -> list[Path]:
    return sorted(TASKS_DIR.glob("*.md"))


def test_tasks_dir_has_playbooks() -> None:
    """防止本测试因为目录空了而静默变成空跑。"""
    files = _task_files()
    assert len(files) >= 5, f"docs/tasks 只剩 {len(files)} 个文件，检查是否被误删"
    assert (TASKS_DIR / "README.md").exists()
    assert (TASKS_DIR / "_common.md").exists()


@pytest.mark.parametrize("md", _task_files(), ids=lambda p: p.name)
def test_task_doc_commands_exist(md: Path) -> None:
    parser = _build_parser()
    failures: list[str] = []
    for lineno, tokens in _extract_commands(md):
        ok, why = _resolve(parser, tokens)
        if not ok:
            failures.append(f"  {md.name}:{lineno}  {why}")
    assert not failures, (
        f"\n{md.name} 引用了不存在的 CLI 命令：\n"
        + "\n".join(failures)
        + "\n\n改 CLI 命令名时要在同一个提交里改手册。"
        "\n若命令确实已退役，把手册移出 docs/tasks/（见 docs/tasks/README.md §目录规约）。"
    )
