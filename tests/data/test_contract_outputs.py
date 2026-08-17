"""适配器输出契约测试。

验证 audit_adapter_column_drops.py 生成的 column_drops_report.json
中不存在未文档化的 HIGH 严重度列丢弃，以及 money_flow 等已知修复
不在回归列表中。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

AUDIT_DIR = Path("data_cache/temp/research")


def _latest_report() -> dict:
    dirs = sorted(AUDIT_DIR.glob("adapter_audit_*"))
    if not dirs:
        pytest.skip("无 audit 报告，跳过契约测试")
    latest = dirs[-1] / "column_drops_report.json"
    if not latest.exists():
        pytest.skip("无 column_drops_report.json，跳过契约测试")
    return json.loads(latest.read_text(encoding="utf-8"))


class TestAuditReportStructure:
    def test_report_has_required_keys(self) -> None:
        report = _latest_report()
        assert "timestamp" in report
        assert "functions" in report
        assert "summary" in report
        assert "high" in report["summary"]

    def test_functions_have_required_fields(self) -> None:
        report = _latest_report()
        for fn in report["functions"]:
            for key in ("file", "function", "lineno", "dropped_columns", "severity"):
                assert key in fn, f"{fn.get('function', '?')} 缺少 {key}"

    def test_money_flow_not_high_severity(self) -> None:
        """事件 3 修复后 money_flow 不得再出现在 HIGH 列表中。"""
        report = _latest_report()
        money_flow_high = [
            fn
            for fn in report["functions"]
            if fn["file"] == "akshare_adapter.py"
            and fn["function"] == "get_money_flow"
            and fn["severity"] == "high"
        ]
        assert money_flow_high == [], f"money_flow 仍为 HIGH: {money_flow_high}"

    def test_high_functions_have_undocumented_or_documentation(self) -> None:
        """HIGH severity 函数必须标注 documented/undocumented 分类。"""
        report = _latest_report()
        for fn in report["functions"]:
            if fn["severity"] == "high":
                assert "documented" in fn
                assert "undocumented" in fn

    def test_no_undocumented_high_without_exemption(self) -> None:
        """已知豁免表（get_ah_premium 的 a_name/h_name/h_symbol）允许 HIGH，
        其余 undocumented HIGH 须在 CHANGE_LOG.md 有文档。"""
        report = _latest_report()
        exempt_functions = {("eastmoney_adapter.py", "get_ah_premium")}
        undocumented_high = [
            (fn["file"], fn["function"], fn["dropped_columns"])
            for fn in report["functions"]
            if fn["severity"] == "high"
            and not fn["documented"]
            and (fn["file"], fn["function"]) not in exempt_functions
        ]
        assert undocumented_high == []
