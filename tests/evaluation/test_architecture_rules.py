"""Evaluation 模块架构守门测试 — 违反分层规则即 CI 失败。

规则来源: docs/refactor/evaluation_consolidation_plan.md
"""

from __future__ import annotations

import ast
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[2] / "analysis_v2" / "evaluation"

# 规则 1: statistics/ 与 gates/ 禁止依赖上层（reporting / backtesting / mining / ml）
FORBIDDEN_PREFIXES = (
    "analysis_v2.evaluation.reporting",
    "analysis_v2.backtesting",
    "analysis_v2.mining",
    "analysis_v2.ml",
)

# 已知例外（函数级 lazy import，见 evaluation_reorganization.md「设计决策」）
WHITELIST = {
    "gates/oos_gate.py",
    "statistics/fast_batch_evaluator.py",
}


def _iter_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name


def test_layer1_no_upward_imports():
    violations = []
    for sub in ("statistics", "gates"):
        sub_dir = EVAL_ROOT / sub
        if not sub_dir.exists():
            continue
        for f in sub_dir.rglob("*.py"):
            rel = f.relative_to(EVAL_ROOT).as_posix()
            if rel in WHITELIST:
                continue
            for mod in _iter_imports(f):
                if mod.startswith(FORBIDDEN_PREFIXES):
                    violations.append(f"{rel}: {mod}")
    assert not violations, "Layer 1 (statistics/gates) 禁止依赖上层:\n" + "\n".join(
        violations
    )


# 规则 2: evaluation/ 根目录模块冻结名单。新增顶层 .py 文件需显式加入白名单并说明理由。
ALLOWED_ROOT_MODULES = {
    "__init__",
    "_compat",
    "_constants",
    "_utils",
    "unified_types",
    # 以下为阶段 3 待迁出项，迁出一个删一行:
    "panel_utils",
    "conditional_ic",
    "rolling_ic",
    "event_study",
    "cost_adjustment",
    "curated_factors",
    "quarterly_reeval",
    "pool_filters",
    # L2 业务组件，暂留根目录：归位到 statistics/ 或新 L2 子包待排期
    # （见 docs/design/evaluation_layering_design_20260807.md 第 4/6 步）。
    "link_health",  # 三层链路健康度诊断，跨 data/factor/strategy，非纯计算
    "neutralization",  # 级联中性化 Pipeline，内含 L1 计算，拆分待排期
}


def test_no_new_root_modules():
    actual = {f.stem for f in EVAL_ROOT.glob("*.py")}
    unexpected = actual - ALLOWED_ROOT_MODULES
    assert not unexpected, (
        f"evaluation/ 根目录新增了未登记的模块: {unexpected}。"
        "请归入 statistics/gates/reporting/pipeline 子包，"
        "或在 ALLOWED_ROOT_MODULES 中登记理由。"
    )


# 规则 3: 公开 API 上限，逼着新导出走子包路径而不是塞进包根 __init__。
def test_public_api_cap():
    import analysis_v2.evaluation as ev

    assert len(ev.__all__) <= 20, (
        f"evaluation.__all__ 有 {len(ev.__all__)} 项，超过上限 20。"
        "新导出请走子包路径（statistics/gates/reporting），"
        "不要继续往包根 __init__.py 塞。"
    )
