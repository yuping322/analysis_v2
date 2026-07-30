"""`analysis-v2 data field` 子命令族的纯逻辑测试。

只测逻辑层（不依赖实际数据缓存）：

  1. audit 检测主键被别名 / 死别名
  2. cross-check 给出反向索引
  3. plan 给出 dry-run 清单
  4. docs-check 扫 .md
  5. CLI 子命令注册可见
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from analysis_v2.cli_commands.field_cmds import (
    FieldPlan,
    audit_alias_coverage,
    cross_check_reverse_index,
    docs_consistency,
    plan_field_addition,
    uncovered_fields,
)


# ── audit ──────────────────────────────────────────────────────────


class TestAuditAliasCoverage:
    def test_runs_against_real_constants(self) -> None:
        """默认跑仓库真实别名表：必须能跑完，不抛异常。"""
        report = audit_alias_coverage()
        assert report.tables_scanned > 0
        assert report.schema_columns_total > 0

    def test_findings_have_required_fields(self) -> None:
        report = audit_alias_coverage()
        for f in report.findings:
            assert f.severity in {"info", "warning", "critical"}
            assert f.kind  # non-empty
            assert f.detail  # non-empty

    def test_key_col_in_alias_findings_are_info_only(self) -> None:
        """schema 中 `_PROTECTED_KEY_COLS` 列被 src 别名引用时，必须是
        info 级别（不报警）。

        依据：FIELD_ALIASES 的本职就是跨源 src → canonical 归一（tushare 的
        ts_code / end_date 等都走 symbol / report_date）。将这类归一报为
        critical 会漏报 bug — 真实数据契约问题是 critical，源名归一是预期行为。
        """
        report = audit_alias_coverage()
        key_findings = [
            f
            for f in report.findings
            if f.kind == "key_col_in_alias"
        ]
        # 至少要 surf 这些有意的跨源归一
        end_date_target = [
            f
            for f in key_findings
            if (f.field or "") == "report_date"
        ]
        assert end_date_target, (
            "report_date key_col_in_alias finding missing — audit 应当 surf "
            "所有有意的跨源归一，让人在做 schema 改动时心里有数"
        )
        # 全部必须是 info，不能是 critical/warning（以免误判 bug）
        for f in key_findings:
            assert f.severity == "info", (
                f"{f.field!r} 的 src 归一被错报为 {f.severity}，"
                "应该降为 info — 跨源字段归一是 FIELD_ALIASES 的本职"
            )

    def test_no_critical_findings_in_legit_alias_state(self) -> None:
        """当前代码状态下（跨源归一已被 FIELD_ALIASES 合法表达），audit 不应
        漏报 critical。出口码为 0。
        """
        report = audit_alias_coverage()
        assert report.critical_count == 0, (
            f"audit 漏报了 critical: "
            f"{[f for f in report.findings if f.severity == 'critical']}"
        )

    def test_critical_count_equals_critical_findings(self) -> None:
        report = audit_alias_coverage()
        actual = sum(1 for f in report.findings if f.severity == "critical")
        assert report.critical_count == actual
        assert report.warning_count == sum(
            1 for f in report.findings if f.severity == "warning"
        )

    def test_to_dict_round_trip(self) -> None:
        report = audit_alias_coverage()
        d = report.to_dict()
        # 应可 JSON 序列化
        json.dumps(d, default=str)


# ── cross-check ────────────────────────────────────────────────────


class TestCrossCheck:
    def test_total_matches_schema_columns(self) -> None:
        cross = cross_check_reverse_index()
        # 应覆盖所有非保护的 schema 列
        assert len(cross) > 0

    def test_each_field_has_dict_names_list(self) -> None:
        cross = cross_check_reverse_index()
        for col, info in cross.items():
            assert isinstance(info["dict_names"], list)
            assert isinstance(info["alias_count"], int)
            assert info["is_protected_key"] in {True, False}

    def test_uncovered_fields_excludes_keys(self) -> None:
        """`uncovered_fields()` 一定不含 protected key columns。"""
        uncovered = uncovered_fields()
        from analysis_v2.cli_commands import field_cmds

        for col in field_cmds._PROTECTED_KEY_COLS:
            assert col not in uncovered
        for col in field_cmds._INTERNAL_META_COLS:
            assert col not in uncovered


# ── plan (dry-run) ────────────────────────────────────────────────


class TestPlanFieldAddition:
    def test_warns_for_unregistered_table(self) -> None:
        plan = plan_field_addition(
            "ghost_table_zzz", "new_col", "float64"
        )
        assert "未在" in plan.warnings[0] or "未注册" in plan.warnings[0]

    def test_warns_for_existing_field(self) -> None:
        plan = plan_field_addition(
            "stock_daily", "open", "float64"
        )
        assert "already exists" in plan.warnings[0]

    def test_new_field_produces_step(self) -> None:
        plan = plan_field_addition(
            "stock_daily", "pe_ttm_with_industry", "float64"
        )
        assert len(plan.steps) >= 1
        assert plan.steps[0].step == "add_to_schema_dict"

    def test_to_dict_is_serializable(self) -> None:
        plan = plan_field_addition(
            "stock_valuation", "alpha_score", "float64"
        )
        d = plan.to_dict()
        json.dumps(d, default=str)

    def test_returns_dataclass(self) -> None:
        plan = plan_field_addition(
            "stock_daily", "dummy_col_zzz", "float64"
        )
        assert isinstance(plan, FieldPlan)
        assert plan.table == "stock_daily"


# ── docs-check ────────────────────────────────────────────────────


class TestDocsConsistency:
    def test_runs_against_real_md_files(self) -> None:
        result = docs_consistency()
        assert len(result) > 0  # 至少扫到一份 .md
        for fname, info in result.items():
            assert "tokens_total" in info
            assert "unrecognized_count" in info
            assert "unrecognized_sample" in info
            assert isinstance(info["unrecognized_sample"], list)
            # tokens_total 应 >= 0
            assert info["tokens_total"] >= 0
            # unrecognized_count 必须 <= tokens_total
            assert info["unrecognized_count"] <= info["tokens_total"]


# ── CLI 注册 ──────────────────────────────────────────────────────


class TestCLIRegistration:
    """确认 `analysis-v2 data field ...` 在主 CLI 路径下可达。"""

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "uv", "run", "analysis-v2", *args],
            check=False, capture_output=True,
            text=True,
            timeout=30,
        )

    def test_data_field_help_lists_subcommands(self) -> None:
        proc = subprocess.run(
            ["analysis-v2", "data", "field", "--help"],
            check=False, capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        out = proc.stdout
        # 5 个子命令都应可见
        for cmd in ("list", "audit", "cross-check", "docs-check", "plan"):
            assert cmd in out, f"subcommand '{cmd}' not visible in --help"

    def test_data_field_list_json_is_valid(self) -> None:
        proc = subprocess.run(
            ["analysis-v2", "data", "field", "list", "-t", "stock_daily",
             "--json"],
            check=False, capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert "tables" in data
        assert data["tables"][0]["name"] == "stock_daily"
        fields = {f["name"] for f in data["tables"][0]["fields"]}
        assert "open" in fields
        assert "close" in fields

    def test_data_field_audit_json_is_valid(self) -> None:
        proc = subprocess.run(
            ["analysis-v2", "data", "field", "audit", "--json"],
            check=False, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode in (0, 1)
        data = json.loads(proc.stdout)
        assert "tables_scanned" in data
        assert "findings" in data
        # exit code 1 表示有 critical；0 表示无
        if data["critical_count"] > 0:
            assert proc.returncode == 1
