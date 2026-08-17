"""RunContext.write_manifest regression tests.

覆盖三个 Bug 修复：
- Bug C1: result.json 永远停在 p1_done → set_result 应该可重复调用覆盖
- Bug C2: manifest.outputs 永远只列 4 件套 → 应优先用 result_data['outputs']
- Bug C3: write_manifest 的 extras 多次调用时被吞 → 应缓存合并
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis_v2.core.run_context import run_scope


def test_manifest_default_outputs_when_no_set_result(tmp_path: Path) -> None:
    """没有 set_result 时，manifest.outputs 回退到默认 4 件套。"""
    cat = tmp_path / "out"
    with run_scope("test", "test", cat) as ctx:
        pass
    p = cat / ctx.run_id / "manifest.json"
    mj = json.loads(p.read_text())
    assert mj["outputs"] == ["report.md", "report.html", "result.json", "manifest.json"]


def test_manifest_uses_result_outputs_when_set(tmp_path: Path) -> None:
    """Bug C2: set_result 设了 outputs list，manifest 应该用同一份 list。"""
    cat = tmp_path / "out"
    custom = ["report.md", "a.csv", "b.html", "result.json", "manifest.json"]
    with run_scope("test", "test", cat) as ctx:
        ctx.set_result({"stage": "all_done", "outputs": custom})
    p = cat / ctx.run_id / "manifest.json"
    mj = json.loads(p.read_text())
    assert mj["outputs"] == custom


def test_manifest_extras_persist_across_repeated_writes(tmp_path: Path) -> None:
    """Bug C3: 多次 write_manifest 应合并 extras 不丢失。"""
    cat = tmp_path / "out"
    with run_scope("test", "test", cat) as ctx:
        ctx.set_result({"stage": "done", "outputs": ["a.csv"]})
        ctx.write_manifest(cat, exit_code=0, elapsed=1.0, extras={"foo": "bar"})
        ctx.write_manifest(cat, exit_code=0, elapsed=1.0, extras={"baz": "qux"})
    p = cat / ctx.run_id / "manifest.json"
    mj = json.loads(p.read_text())
    assert mj.get("foo") == "bar", "first extras was lost"
    assert mj.get("baz") == "qux", "second extras was lost"


def test_manifest_extras_does_not_override_outputs(tmp_path: Path) -> None:
    """extras 不能覆盖 outputs 字段（防止冲突）。"""
    cat = tmp_path / "out"
    with run_scope("test", "test", cat) as ctx:
        ctx.set_result({"stage": "done", "outputs": ["a.csv"]})
        ctx.write_manifest(
            cat, exit_code=0, elapsed=1.0, extras={"outputs": ["BAD.csv"]}
        )
    p = cat / ctx.run_id / "manifest.json"
    mj = json.loads(p.read_text())
    assert mj["outputs"] == ["a.csv"], "extras was allowed to clobber outputs"


def test_set_result_can_be_called_multiple_times_stage_progression(
    tmp_path: Path,
) -> None:
    """Bug 1: set_result 应该可被多次调用，最后一次生效。"""
    cat = tmp_path / "out"
    with run_scope("test", "test", cat) as ctx:
        ctx.set_result({"stage": "p1_done"})
        ctx.set_result({"stage": "p3_done"})
        ctx.set_result({"stage": "all_done", "outputs": ["report.md"]})
    p = cat / ctx.run_id / "result.json"
    rj = json.loads(p.read_text())
    assert rj["stage"] == "all_done"
