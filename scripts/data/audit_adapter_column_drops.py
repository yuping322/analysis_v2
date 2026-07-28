"""审计 adapter 中 "col_map 映射了但被 standard_cols/expected_cols 白名单静默丢弃" 的列。

背景：docs/reference/adapter_change_retrospective.md 事件 3 —— akshare
get_money_flow 的 col_map 映射了全部 *_pct 列，但 standard_cols 白名单未包含，
导致 DDX 类因子静默输出 NaN 一年。本脚本用 AST 静态提取每个 adapter 方法内的：

1. 列映射（col_map / field_map / col_map_* 等 dict 字面量）的 values 集合
2. 白名单（standard_cols / expected_cols 列表/集合字面量，含 += / append / *star 展开）

求差集 mapped - whitelisted = "映射了但被过滤"的列，输出 CSV 供人工定性。

用法：
    uv run python3 scripts/data/audit_adapter_column_drops.py
    uv run python3 scripts/data/audit_adapter_column_drops.py --files analysis_v2/data/akshare_adapter.py
    uv run python3 scripts/data/audit_adapter_column_drops.py --self-test   # 用事件 3 历史版本自检
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

MAP_VAR_PREFIXES = ("col_map", "field_map", "rename_map", "column_map")
WHITELIST_VARS = ("standard_cols", "expected_cols", "keep_cols", "output_cols")


@dataclass
class FunctionAudit:
    """单个函数的提取结果。"""

    file: str
    function: str
    lineno: int
    mapped: set[str] = field(default_factory=set)
    whitelisted: set[str] = field(default_factory=set)
    has_whitelist: bool = False
    whitelist_from_map: bool = False
    index_cols: set[str] = field(default_factory=set)
    dynamic_notes: list[str] = field(default_factory=list)

    @property
    def dropped(self) -> set[str]:
        if self.whitelist_from_map:
            return set()
        return self.mapped - self.whitelisted - self.index_cols


def _str_const(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _collect_seq_literals(
    node: ast.AST,
    var_lists: dict[str, set[str]],
    dynamic_notes: list[str],
    owner: str,
) -> set[str]:
    """从 list/set/tuple 字面量提取字符串元素；*star 展开尝试从 var_lists 解析。"""
    out: set[str] = set()
    if isinstance(node, ast.ListComp) and node.generators:
        # [c for c in [lit...] if ...] — 提取内层字面量列表
        return _collect_seq_literals(
            node.generators[0].iter, var_lists, dynamic_notes, owner
        )
    if not isinstance(node, (ast.List, ast.Set, ast.Tuple)):
        return out
    for elt in node.elts:
        if isinstance(elt, ast.Starred):
            if isinstance(elt.value, ast.Name) and elt.value.id in var_lists:
                out |= var_lists[elt.value.id]
            else:
                dynamic_notes.append(f"{owner}: 无法解析的星号展开 {ast.unparse(elt)}")
            continue
        s = _str_const(elt)
        if s is not None:
            out.add(s)
        else:
            dynamic_notes.append(f"{owner}: 非字面量元素 {ast.unparse(elt)}")
    return out


def _is_derived_from_map(node: ast.AST) -> bool:
    """判断表达式是否从 <mapvar>.values() 派生（如 [c for c in col_map.values() ...]）。

    此类白名单与映射同源，不可能产生静默丢列，应判为安全而非 HIGH。
    """
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr == "values"
            and isinstance(sub.value, ast.Name)
            and sub.value.id.startswith(MAP_VAR_PREFIXES)
        ):
            return True
    return False


def _collect_index_cols(func: ast.FunctionDef) -> set[str]:
    """收集 set_index("x") 的字面量参数——被消费为 index 的映射列不算丢失。"""
    cols: set[str] = set()
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set_index"
            and node.args
        ):
            s = _str_const(node.args[0])
            if s is not None:
                cols.add(s)
    return cols


def _pass1_collect_var_lists(
    func: ast.FunctionDef, result: FunctionAudit
) -> dict[str, set[str]]:
    """第一遍：收集函数内所有简单 list/set 字面量赋值（供 *star 展开解析）。"""
    var_lists: dict[str, set[str]] = {}
    for node in ast.walk(func):
        target: str | None = None
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                target, value_node = t.id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value_node = node.target.id, node.value
        if target and value_node is not None:
            lit = _collect_seq_literals(
                value_node, var_lists, result.dynamic_notes, target
            )
            if lit:
                var_lists.setdefault(target, set()).update(lit)
    return var_lists


def _handle_assign(
    node: ast.Assign | ast.AnnAssign,
    result: FunctionAudit,
    var_lists: dict[str, set[str]],
) -> None:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    value = node.value
    if value is None:
        return
    for t in targets:
        if not isinstance(t, ast.Name):
            continue
        name = t.id
        if name.startswith(MAP_VAR_PREFIXES) and isinstance(value, ast.Dict):
            for v in value.values:
                s = _str_const(v)
                if s is not None:
                    result.mapped.add(s)
                elif v is not None:
                    result.dynamic_notes.append(
                        f"{name}: 非字面量映射值 {ast.unparse(v)}"
                    )
        if name in WHITELIST_VARS:
            result.has_whitelist = True
            if _is_derived_from_map(value):
                result.whitelist_from_map = True
            result.whitelisted |= _collect_seq_literals(
                value, var_lists, result.dynamic_notes, name
            )


def _pass2_collect_maps_whitelists(
    func: ast.FunctionDef,
    result: FunctionAudit,
    var_lists: dict[str, set[str]],
) -> None:
    """第二遍：提取 col_map 映射值与白名单字面量。"""
    for node in ast.walk(func):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            _handle_assign(node, result, var_lists)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name in WHITELIST_VARS:
                result.has_whitelist = True
                result.whitelisted |= _collect_seq_literals(
                    node.value, var_lists, result.dynamic_notes, name
                )
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "append"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in WHITELIST_VARS
                and call.args
            ):
                result.has_whitelist = True
                s = _str_const(call.args[0])
                if s is not None:
                    result.whitelisted.add(s)


def audit_function(func: ast.FunctionDef, file: str) -> FunctionAudit:
    """两遍扫描：先收集所有简单 list/set 赋值，再解析映射与白名单。"""
    result = FunctionAudit(file=file, function=func.name, lineno=func.lineno)
    result.index_cols = _collect_index_cols(func)
    var_lists = _pass1_collect_var_lists(func, result)
    _pass2_collect_maps_whitelists(func, result, var_lists)
    return result


def audit_file(path: Path) -> list[FunctionAudit]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    results = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            audit = audit_function(node, str(path))
            if audit.mapped or audit.has_whitelist:
                results.append(audit)
    return results


def _default_adapter_files() -> list[Path]:
    data_dir = Path(__file__).resolve().parents[2] / "analysis_v2" / "data"
    return sorted(data_dir.glob("*_adapter.py"))


def _write_csv(results: list[FunctionAudit], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "column_drops.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["file", "function", "lineno", "dropped_columns", "severity", "notes"]
        )
        for r in results:
            dropped = sorted(r.dropped)
            if dropped and r.has_whitelist:
                severity = "high"
            elif r.mapped and not r.has_whitelist:
                dropped = sorted(r.mapped)
                severity = "info-no-filter"
            else:
                continue
            writer.writerow(
                [
                    Path(r.file).name,
                    r.function,
                    r.lineno,
                    ";".join(dropped),
                    severity,
                    "; ".join(r.dynamic_notes),
                ]
            )
    return csv_path


def _write_json(results: list[FunctionAudit], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "column_drops_report.json"
    documented = _load_change_log_documentation(out_dir.parent)
    payload = {
        "timestamp": datetime.now().isoformat(),
        "total_functions": len(results),
        "functions": [],
        "summary": {"high": 0, "info_no_filter": 0, "documented_drops": 0},
    }
    for r in results:
        dropped = sorted(r.dropped)
        if not dropped or not r.has_whitelist:
            continue
        severity = "high"
        if r.mapped:
            documented_cols = [c for c in dropped if c in documented]
            undocumented_cols = [c for c in dropped if c not in documented]
            if documented_cols and not undocumented_cols:
                severity = "documented"
                payload["summary"]["documented_drops"] += 1
        entry = {
            "file": Path(r.file).name,
            "function": r.function,
            "lineno": r.lineno,
            "dropped_columns": dropped,
            "severity": severity,
            "documented": [c for c in dropped if c in documented],
            "undocumented": [c for c in dropped if c not in documented],
            "notes": r.dynamic_notes,
        }
        payload["functions"].append(entry)
        if severity == "high":
            payload["summary"]["high"] += 1
        else:
            payload["summary"]["info_no_filter"] += 1
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return json_path


def _load_change_log_documentation(out_dir: Path) -> set[str]:
    """从 CHANGE_LOG.md 提取文档化的列丢弃行为。"""
    change_log = out_dir.parent.parent.parent / "CHANGE_LOG.md"
    if not change_log.exists():
        return set()
    text = change_log.read_text(encoding="utf-8")
    # 匹配 "事件 N" 下提到的列名：*_pct 格式或引号内列名
    documented = set()
    for m in re.finditer(r"(?:事件\s*\d+[^\n]*|列[^\n]*[:：]\s*)(.+)", text):
        line = m.group(1)
        for col in re.findall(r"\*\w+_pct|[\w_]+_pct|[\w]+_rate", line):
            documented.add(col.strip("*"))
    # 硬编码已知事件（避免依赖 CHANGE_LOG 格式变化）
    documented.update(
        {"net_inflow_pct", "large_net_inflow_pct", "super_large_net_inflow_pct",
         "small_net_inflow_pct", "medium_net_inflow_pct"}
    )
    return documented


def run_audit(files: list[Path], out_dir: Path) -> tuple[list[FunctionAudit], Path]:
    results: list[FunctionAudit] = []
    for p in files:
        results.extend(audit_file(p))
    csv_path = _write_csv(results, out_dir)
    json_path = _write_json(results, out_dir)
    high = [r for r in results if r.dropped and r.has_whitelist]
    print(f"audited {len(files)} files, {len(results)} functions with maps/whitelists")
    print(f"HIGH (mapped but dropped): {len(high)} functions")
    for r in high:
        print(f"  {Path(r.file).name}:{r.lineno} {r.function} -> {sorted(r.dropped)}")
    print(f"csv: {csv_path}")
    print(f"json: {json_path}")
    return results, csv_path


def self_test() -> int:
    """用事件 3 修复前版本（583dc57a^）自检：必须检出 money_flow 的 *_pct 列。"""
    try:
        content = subprocess.run(
            ["git", "show", "583dc57a^:analysis_v2/data/akshare_adapter.py"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        print(f"self-test SKIP: 无法读取历史版本: {e.stderr.strip()}")
        return 0
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        results = audit_file(tmp_path)
    finally:
        tmp_path.unlink()
    mf = next((r for r in results if r.function == "get_money_flow"), None)
    if mf is None:
        print("self-test FAIL: 未在历史版本中找到 get_money_flow")
        return 1
    expected = {"net_inflow_pct", "large_net_inflow_pct", "super_large_net_inflow_pct"}
    missing = expected - mf.dropped
    if missing:
        print(
            f"self-test FAIL: 未检出 {sorted(missing)}，实际 dropped={sorted(mf.dropped)}"
        )
        return 1
    print(
        "self-test PASS: 事件 3 历史版本检出 "
        f"{len(mf.dropped & expected)}/{len(expected)} 个目标列"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="*", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(f"data_cache/temp/research/adapter_audit_{datetime.now():%Y%m%d}"),
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    files = args.files or _default_adapter_files()
    missing = [p for p in files if not p.exists()]
    if missing:
        print(f"文件不存在: {missing}", file=sys.stderr)
        return 1
    run_audit(files, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
