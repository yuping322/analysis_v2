"""FactorPlanner — DAG 计算计划器，识别共享中间结果自动合并。

Usage:
    planner = FactorPlanner(requested_factors)
    plan = planner.plan()
    results = planner.execute(panel)  # -> wide DataFrame
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque

logger = logging.getLogger(__name__)


class FactorPlanner:
    """拓扑排序因子依赖，识别共享计算步骤。

    共享 key 由 (算子名, 参数字典) 唯一标识。
    例如 ma_5, ma_10 共用 close，但不同 window → 不同 key。
    """

    def __init__(self, requested: list[str]):
        self.requested = requested
        self._steps: list[Step] = []
        self._step_map: dict[str, Step] = {}  # shared_key -> Step

    def plan(self) -> list[Step]:
        """返回拓扑排序的执行计划（共享步骤只出现一次）。"""
        steps: list[Step] = []
        seen: set[str] = set()
        deps_added: set[str] = set()

        for name in self.requested:
            _collect_steps(name, steps, seen, deps_added)

        # 拓扑排序：被依赖的 step 在依赖者之前
        adj: dict[str, list[str]] = defaultdict(list)
        step_by_name: dict[str, Step] = {}
        for s in steps:
            step_by_name[s.name] = s
            for dep in s.depends_on:
                adj[dep].append(s.name)

        in_degree: dict[str, int] = {s.name: len(s.depends_on) for s in steps}
        queue = deque(name for name, deg in in_degree.items() if deg == 0)
        ordered: list[Step] = []
        while queue:
            cur = queue.popleft()
            ordered.append(step_by_name[cur])
            for neighbor in adj.get(cur, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(ordered) != len(steps):
            missing = set(s.name for s in steps) - set(s.name for s in ordered)
            logger.warning("FactorPlanner: %d unreachable steps: %s", len(missing), missing)

        self._ordered = ordered
        return ordered

    def execute(self, panel) -> dict[str, ...]:
        """按计划在 panel 上执行，共享步骤只算一次。"""
        cache: dict[str, ...] = {}
        for step in self._ordered:
            inputs = {k: cache.get(v) for k, v in step.depends_on.items()}
            result = step.fn(panel, **inputs, **step.params)
            cache[step.name] = result
        return {name: cache.get(name) for name in self.requested}


class Step:
    """单个计算步骤。"""

    def __init__(
        self,
        name: str,
        fn,
        depends_on: dict[str, str] | None = None,
        params: dict | None = None,
    ):
        self.name = name
        self.fn = fn
        self.depends_on = depends_on or {}
        self.params = params or {}

    def __repr__(self):
        return f"Step({self.name}, deps={list(self.depends_on.keys())})"


# 算子注册表：算子名 → (计算函数, 共享 key 参数)
_OPERATOR_REGISTRY: dict[str, tuple] = {}


def register_op(name: str, fn, key_params: list[str] | None = None):
    _OPERATOR_REGISTRY[name] = (fn, key_params or [])


def _collect_steps(
    name: str,
    steps: list[Step],
    seen: set[str],
    deps_added: set[str],
):
    """递归收集因子依赖的所有步骤（DFS）。"""
    if name in seen:
        return
    seen.add(name)

    from ..factors.base import FactorRegistry

    try:
        fac = FactorRegistry.get(name)
    except Exception:
        steps.append(Step(name, _null_fn, params={"col": name}))
        return

    inputs = getattr(fac, "inputs", {}) or {}
    batch_map = getattr(fac, "batch_input_map", lambda: {})()
    input_sources = {**batch_map, **inputs}

    # 如果是表达式因子，解析表达式中的算子
    expr = getattr(fac, "expression", None)
    if expr:
        _parse_expression_steps(expr, name, steps, seen, deps_added)
        return

    # 普通的 input-based 因子
    step_deps: dict[str, str] = {}
    for input_name, source_info in input_sources.items():
        if isinstance(source_info, (list, tuple)) and len(source_info) >= 2:
            field = source_info[1] if isinstance(source_info[1], str) else str(source_info[1])
        else:
            field = input_name
        dep_name = f"raw_{field}"
        if dep_name not in deps_added:
            deps_added.add(dep_name)
            steps.append(Step(dep_name, _load_raw, params={"field": field}))
        step_deps[input_name] = dep_name

    steps.append(Step(name, _compute_factor, depends_on=step_deps, params={"factor_name": name}))


def _parse_expression_steps(
    expr: str,
    result_name: str,
    steps: list[Step],
    seen: set[str],
    deps_added: set[str],
):
    """从表达式 AST 提取共享算子步骤。"""
    import ast

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        steps.append(Step(result_name, _null_fn, params={"col": result_name}))
        return

    columns_used: set[str] = set()
    operators_used: list[tuple[str, tuple]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in ("nan", "inf"):
                columns_used.add(node.id.lower())
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = tuple(
                arg.id.lower() if isinstance(arg, ast.Name) else None
                for arg in node.args
            )
            operators_used.append((node.func.id.lower(), args))

    # 注册原始数据依赖
    for col in columns_used:
        dep_name = f"raw_{col}"
        if dep_name not in deps_added:
            deps_added.add(dep_name)
            steps.append(Step(dep_name, _load_raw, params={"field": col}))

    # 注册算子步骤（共享 key = 算子名 + 参数签名）
    op_deps: dict[str, str] = {}
    for op_name, op_args in operators_used:
        shared_key = f"{op_name}({','.join(str(a) for a in op_args if a is not None)})"
        if shared_key not in deps_added:
            deps_added.add(shared_key)
            arg_deps = {str(i): f"raw_{a}" for i, a in enumerate(op_args) if a in columns_used}
            steps.append(Step(shared_key, _null_fn, depends_on=arg_deps, params={"op": op_name, "args": op_args}))
        op_deps[op_name] = shared_key

    steps.append(Step(result_name, _null_fn, depends_on=op_deps, params={"expr": expr}))


def _null_fn(panel, **kwargs):
    """占位函数 — 实际由 ExprEvaluator 或自定义函数接管。"""
    return None


def _load_raw(panel, field: str):
    """从 panel 加载原始字段。"""
    if panel is None:
        return None
    return panel.get(field) if isinstance(panel, dict) else getattr(panel, field, None)


def _compute_factor(panel, **kwargs):
    """实际由 ExprEvaluator 或 batch_engine 接管。"""
    return None
