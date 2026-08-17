"""scripts/ 治理守护 — 冻结 eval_*/assess_* 一次性评估脚本的数量。

docs/design/eval-pipeline-coherence-design.md Phase 4.4: scripts/ 下已有
27 个 eval_*.py/assess_*.py 一次性评估脚本（各自为政、互不记账、互不可比），
CLAUDE.md 的 scripts 治理规范要求"评估类脚本优先考虑合入 CLI"。

这条测试不评判存量脚本（迁移/清理是另一个任务），只冻结数量作为
基线——新增 eval_*/assess_* 脚本会让这条测试挂，逼一次决策：
是合入 `analysis-v2 evaluation`/`analysis-v2 eval` CLI，还是放
scripts/debug/（用完即删，不提交）。

数量下降（脚本被迁移/清理）时請更新 _BASELINE 使其等于新数量——
这条测试冻结的是"不再净增"，不是这个具体数字本身。
"""

from __future__ import annotations

import pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"

# 2026-07-14 实测基线，见上方 docstring。
_BASELINE = 53


def _current_eval_scripts() -> list[pathlib.Path]:
    if not _SCRIPTS_DIR.exists():
        return []
    return sorted(
        p
        for p in _SCRIPTS_DIR.rglob("*.py")
        if p.name.startswith("eval_") or p.name.startswith("assess_")
    )


def test_eval_script_count_does_not_grow():
    current = _current_eval_scripts()
    assert len(current) <= _BASELINE, (
        f"scripts/ 下 eval_*/assess_* 脚本从 {_BASELINE} 增至 {len(current)}。"
        f"新的一次性评估脚本请先检查 `analysis-v2 evaluation` / `analysis-v2 eval` "
        f"能否覆盖（CLAUDE.md 脚本开发规范 #1）；确需独立脚本时放 scripts/debug/ "
        f"并在完成后删除，不要提交到 scripts/ 根目录。\n"
        f"新增脚本: {sorted({p.name for p in current})}"
    )
