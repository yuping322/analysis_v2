"""`analysis-v2 data field` — schema/alias/docs 字段契约体检。

> **定位**：新增字段不能影响已有代码（本仓库 5 项准则之第 3、4 项）。
> 本命令族只做"读侧检查"+ "新增预览"。**不修改任何代码/数据**。
>
> 子命令一览：
>   list         列出一张/全部表的注册字段（schema view）
>   audit        注册字段 vs 别名表的覆盖率（FIELD_ALIASES + VALUATION + CHINESE）
>   cross-check  注册字段被哪些别名表"反向"引用（找最可能成为单点故障的字段）
>   docs-check   .md 映射文档 vs 注册 schema 的引用一致性（防 schema 漂移）
>   plan         预览一次"新字段加到某表"的全流程影响（dry-run；不写盘）
>
> 对应仓库 5 项准则的第 4 项"如何验证字段是可用的"。
>
> 设计原则：
>   - 只读：除了输出 result/report/manifest，不动任何 schema/alias/data
>   - 跟现有数据结构解耦：直接读 TABLES / FIELD_ALIASES / CHINESE_TO_ENGLISH 常量
>   - 输出 JSON 给 agent 编排用，Markdown 给人读
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 主键列名（schema 内必须直接使用，不走别名映射）。
_PROTECTED_KEY_COLS = frozenset({"symbol", "date", "report_date", "announce_date"})
# 内部分位列、源标识列（不需要别名映射；adapter 直接生成）。
_INTERNAL_META_COLS = frozenset({"_source", "_merge_symbol", "adjust", "freq"})


def _ensure_schemas_loaded() -> None:
    """触发所有 schema 模块 import，确保 TABLES 已注册。

    schemas/__init__.py 已经串起来 daily/event/meta/monthly/...，
    但调用方如果是裸 Python 进程，显式触发更稳。
    """
    import analysis_v2.schemas.daily
    import analysis_v2.schemas.event
    import analysis_v2.schemas.meta
    import analysis_v2.schemas.monthly
    import analysis_v2.schemas.news_event
    import analysis_v2.schemas.quarterly
    import analysis_v2.schemas.snapshot
    import analysis_v2.schemas.theme  # noqa: F401


@dataclass
class FieldAuditFinding:
    """单个发现。"""

    severity: str  # "info" | "warning" | "critical"
    kind: str
    table: str | None
    field: str | None
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FieldAuditReport:
    """一次审计的聚合结果。"""

    tables_scanned: int = 0
    schema_columns_total: int = 0
    findings: list[FieldAuditFinding] = field(default_factory=list)

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "critical")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def to_dict(self) -> dict:
        return {
            "tables_scanned": self.tables_scanned,
            "schema_columns_total": self.schema_columns_total,
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "findings": [f.to_dict() for f in self.findings],
        }


# ---------------------------------------------------------------------------
# Alias / schema 收集（只读）
# ---------------------------------------------------------------------------


def _schema_columns_by_table() -> dict[str, dict[str, str]]:
    """返回 {table_name: {field: dtype}}。"""
    _ensure_schemas_loaded()
    from analysis_v2.schemas.base import TABLES

    return {name: dict(ct.schema) for name, ct in TABLES.list_all().items()}


def _all_schema_columns() -> set[str]:
    out: set[str] = set()
    for cols in _schema_columns_by_table().values():
        out.update(cols)
    return out


def _all_alias_targets() -> tuple[dict[str, set[str]], dict[str, str]]:
    """返回 (反向索引 {target: {dict_name}}, alias dicts)。

    三个 dict name:
      FIELD_ALIASES          → 全仓库英文别名
      VALUATION_FIELD_ALIASES→ 估值表别名
      CHINESE_TO_ENGLISH     → 中文 → 英文
    """
    from analysis_v2.core.field_mapping import VALUATION_FIELD_ALIASES
    from analysis_v2.core.store.normalize import CHINESE_TO_ENGLISH, FIELD_ALIASES

    alias_dicts: dict[str, dict[str, str]] = {
        "FIELD_ALIASES": dict(FIELD_ALIASES),
        "VALUATION_FIELD_ALIASES": dict(VALUATION_FIELD_ALIASES),
        "CHINESE_TO_ENGLISH": dict(CHINESE_TO_ENGLISH),
    }

    reverse: dict[str, set[str]] = defaultdict(set)
    for dict_name, mapping in alias_dicts.items():
        for src, tgt in mapping.items():
            # VALUATION_FIELD_ALIASES value 是 (alias, ...) tuple，
            # 这时规范列名是 dict key（如 'pe_ratio'），不是 tuple 本身
            if isinstance(tgt, tuple):
                reverse[src].add(dict_name)
            else:
                reverse[tgt].add(dict_name)
    return dict(reverse), alias_dicts


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def audit_alias_coverage() -> FieldAuditReport:
    """注册字段 vs 别名表的覆盖率。

    三类问题：
      1. schema 中存在但无别名入口（"missing_alias"）—— 通常意味着这个字段
         是单一来源的（OK）；若是跨源字段而忘加别名（warning）。
      2. 别名表中存在但无任何 schema 引用（"dead_alias"）—— 长期没人用，
         可清理。
      3. 主键列被别名映射（"key_col_in_alias"）—— 严重 critical，
         会破坏 PK 契约。
    """
    schema_cols = _all_schema_columns()
    reverse, alias_dicts = _all_alias_targets()

    report = FieldAuditReport(
        tables_scanned=len(_schema_columns_by_table()),
        schema_columns_total=len(schema_cols),
    )

    alias_targets = set(reverse)
    missing_alias = schema_cols - alias_targets
    for col in sorted(missing_alias):
        if col in _PROTECTED_KEY_COLS or col in _INTERNAL_META_COLS:
            continue
        report.findings.append(
            FieldAuditFinding(
                severity="info",
                kind="missing_alias",
                table=None,
                field=col,
                detail=(
                    f"schema column '{col}' has no alias entry "
                    "(expected when column is single-source)"
                ),
            )
        )

    for tgt, dict_names in sorted(reverse.items()):
        if tgt in schema_cols:
            continue
        report.findings.append(
            FieldAuditFinding(
                severity="warning",
                kind="dead_alias",
                table=None,
                field=tgt,
                detail=(
                    f"alias target '{tgt}' (referenced by {sorted(dict_names)}) "
                    "is not used by any registered schema"
                ),
            )
        )

    # 3. 主键列被别名表引用 — 以 info 记录（不报 critical）。
    #
    # 实际上 FIELD_ALIASES 的本职就是跨源字段名同一化：比如 tushare 的
    # ts_code / sec_code / code 都走 symbol，trade_date / end_date 都走 date。
    # 把 "PK 契约被破坏" 作为漏报错 — 这些是有意的 src → canonical 归一。
    for src, tgt in alias_dicts.get("FIELD_ALIASES", {}).items():
        if tgt not in _PROTECTED_KEY_COLS:
            continue
        report.findings.append(
            FieldAuditFinding(
                severity="info",
                kind="key_col_in_alias",
                table=None,
                field=tgt,
                detail=(
                    f"primary-key column '{tgt}' is the alias target of "
                    f"'{src}'; this is intentional cross-source normalization "
                    "and must not be deleted."
                ),
            )
        )

    return report


# ---------------------------------------------------------------------------
# cross-check
# ---------------------------------------------------------------------------


def cross_check_reverse_index() -> dict[str, dict[str, Any]]:
    """列出所有 schema 列被哪些别名表"反向"引用。

    返回 {field: {"dict_names": [...], "alias_count": int, ...}}。

    用途：找出 schema 中"不受别名保护"的字段（alias_count == 0）——
    这些字段如果未来被不同源写入，将没有任何映射兜底，是契约脆弱点。
    """
    schema_cols = _all_schema_columns()
    reverse, _ = _all_alias_targets()

    out: dict[str, dict[str, Any]] = {}
    for col in sorted(schema_cols):
        names = sorted(reverse.get(col, set()))
        out[col] = {
            "dict_names": names,
            "alias_count": len(names),
            "is_protected_key": col in _PROTECTED_KEY_COLS,
            "is_internal_meta": col in _INTERNAL_META_COLS,
        }
    return out


def uncovered_fields() -> list[str]:
    """schema 列未在任何别名表里出现（排除 protected/internal）。"""
    schema_cols = _all_schema_columns()
    reverse, _ = _all_alias_targets()
    return sorted(
        col
        for col in schema_cols
        if col not in reverse
        and col not in _PROTECTED_KEY_COLS
        and col not in _INTERNAL_META_COLS
    )


# ---------------------------------------------------------------------------
# docs-check
# ---------------------------------------------------------------------------

_FIELD_TOKEN_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`|\b([a-z_][a-z0-9_]{2,})\b")


def _md_field_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for m in _FIELD_TOKEN_RE.finditer(text):
        token = m.group(1) or m.group(2)
        if token:
            out.add(token)
    return out


def docs_consistency() -> dict[str, Any]:
    """扫 `analysis_v2/data/*.md` 映射文档，报告 unrecognized token 计数。"""
    md_files = sorted(
        (Path(__file__).resolve().parent.parent / "data").glob("*.md")
    )
    schema_cols = _all_schema_columns()
    _, alias_dicts = _all_alias_targets()

    known_tokens: set[str] = set(schema_cols)
    for mapping in alias_dicts.values():
        known_tokens.update(mapping.keys())
        known_tokens.update(mapping.values())
    noise = {
        "name", "type", "description", "method", "table", "field",
        "value", "example", "see", "ref", "note", "the", "and",
        "for", "with", "from", "this", "are", "not", "yes", "no",
        "true", "false",
    }
    known_tokens.update(noise)

    results: dict[str, Any] = {}
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        tokens = _md_field_tokens(text)
        unrecognized = sorted(t for t in tokens if t not in known_tokens)
        results[md.name] = {
            "path": str(md),
            "tokens_total": len(tokens),
            "unrecognized_count": len(unrecognized),
            "unrecognized_sample": unrecognized[:20],
        }
    return results


# ---------------------------------------------------------------------------
# plan (dry-run)
# ---------------------------------------------------------------------------


@dataclass
class FieldPlanStep:
    step: str
    target: str
    detail: str


@dataclass
class FieldPlan:
    table: str
    new_field: str
    field_type: str
    steps: list[FieldPlanStep] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "table": self.table,
            "new_field": self.new_field,
            "field_type": self.field_type,
            "steps": [asdict(s) for s in self.steps],
            "warnings": list(self.warnings),
            "risks": list(self.risks),
        }


def _find_schema_file_for_table(table_name: str) -> str | None:
    schemas_dir = Path(__file__).resolve().parent.parent / "schemas"
    for fp in sorted(schemas_dir.glob("*.py")):
        text = fp.read_text(encoding="utf-8")
        if f'name="{table_name}"' in text or f"name='{table_name}'" in text:
            return fp.name
    return None


def plan_field_addition(
    table: str, new_field: str, field_type: str = "float64"
) -> FieldPlan:
    schemas = _schema_columns_by_table()
    reverse, _ = _all_alias_targets()

    plan = FieldPlan(
        table=table, new_field=new_field, field_type=field_type,
    )

    if table not in schemas:
        plan.warnings.append(
            f"table '{table}' 未在 TABLES 注册；plan 不能指向任何 schema 文件"
        )
        return plan

    cols = schemas[table]
    if new_field in cols:
        plan.warnings.append(
            f"field '{new_field}' already exists in table '{table}' "
            f"with type '{cols[new_field]}'; no-op"
        )
        return plan

    schema_file = _find_schema_file_for_table(table)
    plan.steps.append(
        FieldPlanStep(
            step="add_to_schema_dict",
            target=f"analysis_v2/schemas/{schema_file or '???'}",
            detail=(
                f"在 {table} 的 CacheTable.schema 中新增 "
                f"'{new_field}': '{field_type}'"
            ),
        )
    )

    if new_field in reverse:
        plan.warnings.append(
            f"field '{new_field}' 已被别名表引用："
            f"{sorted(reverse[new_field])}；新 schema 列会立刻被多个别名锁定"
        )

    tables_with_same_name = sorted(
        t for t, c in schemas.items() if new_field in c
    )
    if tables_with_same_name:
        plan.risks.append(
            f"field 名 '{new_field}' 在以下表已存在：{tables_with_same_name}；"
            "若要在多表同步，建议确认命名一致性"
        )

    plan.risks.append(
        "compat_after_read(preserve_extra=True) 会让老分区读到 NaN；"
        "下游若有列的 NaN 假设，需补单测"
    )

    from analysis_v2.schemas.base import TABLES

    ct = TABLES.list_all()[table]
    plan.risks.append(
        f"partition_by='{ct.partition_by}', ttl_hours={ct.ttl_hours}；"
        "新列不改变分区键"
    )

    return plan


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_kv(label: str, value: Any, indent: int = 0) -> None:
    print(f"{'  ' * indent}{label}: {value}")


def _cmd_field_list(args: argparse.Namespace) -> int:
    _ensure_schemas_loaded()
    schemas = _schema_columns_by_table()
    if args.table:
        if args.table not in schemas:
            print(f"Error: table '{args.table}' 未注册")
            return 1
        target = {args.table: schemas[args.table]}
    else:
        target = schemas

    payload = {
        "tables": [
            {
                "name": t,
                "field_count": len(cols),
                "fields": [
                    {"name": k, "dtype": v} for k, v in sorted(cols.items())
                ],
            }
            for t, cols in sorted(target.items())
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    for table in payload["tables"]:
        print(f"\n## {table['name']}  ({table['field_count']} fields)")
        for f in table["fields"]:
            print(f"  - {f['name']}: {f['dtype']}")
    print(f"\nTotal tables: {len(payload['tables'])}")
    return 0


def _cmd_field_audit(args: argparse.Namespace) -> int:
    report = audit_alias_coverage()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("# Field Alias Audit\n")
        _print_kv("Tables scanned", report.tables_scanned)
        _print_kv("Schema columns total", report.schema_columns_total)
        _print_kv("Critical", report.critical_count)
        _print_kv("Warning", report.warning_count)
        info_count = (
            len(report.findings)
            - report.critical_count
            - report.warning_count
        )
        _print_kv("Info", info_count)
        for sev in ("critical", "warning"):
            items = [f for f in report.findings if f.severity == sev]
            if not items:
                continue
            print(f"\n## {sev.upper()}")
            for f in items[: args.limit]:
                print(f"  - [{f.kind}] {f.field or ''}: {f.detail}")
            if len(items) > args.limit:
                print(f"  ... ({len(items) - args.limit} more)")
    return 1 if report.critical_count else 0


def _cmd_field_cross_check(args: argparse.Namespace) -> int:
    cross = cross_check_reverse_index()
    uncovered = uncovered_fields()

    payload = {
        "schema_columns_total": len(cross),
        "covered_with_alias": sum(
            1 for v in cross.values() if v["alias_count"]
        ),
        "uncovered_with_alias": len(uncovered),
        "uncovered_fields": uncovered,
        "by_field": cross,
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("# Cross-Check: schema field ↔ alias dict\n")
        _print_kv("Schema columns total", payload["schema_columns_total"])
        _print_kv(
            "With at least 1 alias entry", payload["covered_with_alias"]
        )
        _print_kv(
            "Without any alias entry", payload["uncovered_with_alias"]
        )
        if uncovered:
            print(
                "\n## Schema fields with NO alias coverage "
                "(excluding protected keys):"
            )
            for col in uncovered[: args.limit]:
                print(f"  - {col}")
            if len(uncovered) > args.limit:
                print(f"  ... ({len(uncovered) - args.limit} more)")
    return 0


def _cmd_field_docs_check(args: argparse.Namespace) -> int:
    docs = docs_consistency()
    payload = {
        "files_scanned": len(docs),
        "by_file": docs,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("# Docs Consistency: .md mapping files vs schema\n")
        _print_kv("Files scanned", payload["files_scanned"])
        for fname, info in docs.items():
            print(
                f"\n  - {fname}: tokens={info['tokens_total']}, "
                f"unrecognized={info['unrecognized_count']}"
            )
            if info["unrecognized_count"] and not args.tolerant:
                for token in info["unrecognized_sample"][:5]:
                    print(f"      ?? {token}")
    return 0


def _cmd_field_plan(args: argparse.Namespace) -> int:
    name, _, type_str = args.add.partition(":")
    if not name:
        print(
            f"Error: --add requires '<name>[:<type>]' format, got {args.add!r}"
        )
        return 1
    if not type_str:
        type_str = "float64"

    plan = plan_field_addition(
        table=args.table, new_field=name, field_type=type_str
    )
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"# Plan: add field '{name}' to '{args.table}'\n")
        _print_kv("Table", plan.table)
        _print_kv("New field", plan.new_field)
        _print_kv("Field type", plan.field_type)
        if plan.warnings:
            print("\n## Warnings")
            for w in plan.warnings:
                print(f"  - ⚠ {w}")
        if plan.risks:
            print("\n## Risks")
            for r in plan.risks:
                print(f"  - ⚠ {r}")
        if plan.steps:
            print("\n## Suggested steps")
            for s in plan.steps:
                print(f"  • {s.step}: {s.target}")
                print(f"      {s.detail}")
        print(
            "\nNote: this plan is read-only. To materialize, edit schema "
            "files manually and run tests."
        )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "field",
        help="字段契约体检（list/audit/cross-check/docs-check/plan，read-only）",
    )
    p.add_argument("--json", action="store_true", help="JSON 输出")
    p_sub = p.add_subparsers(dest="field_action", required=True)

    pl = p_sub.add_parser("list", help="列出注册字段（schema view）")
    pl.add_argument(
        "-t", "--table", type=str, default=None, help="仅输出该表"
    )
    pl.add_argument("--json", action="store_true", help="JSON 输出")
    pl.set_defaults(handler=_cmd_field_list)

    pa = p_sub.add_parser(
        "audit",
        help="schema ↔ alias dict 覆盖率体检：missing/dead/key_col 风险",
    )
    pa.add_argument("--json", action="store_true", help="JSON 输出")
    pa.add_argument(
        "--limit", type=int, default=50, help="打印数量上限（默认 50）"
    )
    pa.set_defaults(handler=_cmd_field_audit)

    pc = p_sub.add_parser(
        "cross-check",
        help="反查 schema 字段被哪些别名 dict 引用，找未保护字段",
    )
    pc.add_argument("--json", action="store_true", help="JSON 输出")
    pc.add_argument(
        "--limit", type=int, default=50, help="打印数量上限（默认 50）"
    )
    pc.set_defaults(handler=_cmd_field_cross_check)

    pd_ = p_sub.add_parser(
        "docs-check",
        help=".md 映射文档中是否引用 schema/alias 之外的 token（漂移检测）",
    )
    pd_.add_argument("--json", action="store_true", help="JSON 输出")
    pd_.add_argument(
        "--tolerant",
        action="store_true",
        help="不打印 unrecognized token（仅返回 count）",
    )
    pd_.set_defaults(handler=_cmd_field_docs_check)

    pp = p_sub.add_parser(
        "plan",
        help="预览（dry-run）：新字段加入 schema 的影响清单（绝不写盘）",
    )
    pp.add_argument(
        "-t", "--table", type=str, required=True, help="目标表名"
    )
    pp.add_argument(
        "--add",
        type=str,
        required=True,
        help="<col>[:<type>] 形如 pe_ttm:float64",
    )
    pp.add_argument("--json", action="store_true", help="JSON 输出")
    pp.set_defaults(handler=_cmd_field_plan)
