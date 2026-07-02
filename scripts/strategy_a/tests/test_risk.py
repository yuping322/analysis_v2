"""Test risk management documentation — references docs/ 目录."""

from __future__ import annotations

from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
DOCS_DIR = project_root / "scripts/strategy_a/docs"


class TestRiskFramework:
    """Verify risk framework is documented and complete."""

    def _risk_path(self) -> Path:
        return DOCS_DIR / "风控规则.md"

    def test_risk_md_exists(self):
        assert self._risk_path().exists(), "风控规则.md not found"

    def test_risk_md_has_stop_loss(self):
        content = self._risk_path().read_text()
        assert "止损" in content
        assert "-7" in content or "止损线" in content

    def test_risk_md_has_position_limit(self):
        content = self._risk_path().read_text()
        assert "持仓" in content or "仓位" in content
        assert "30" in content  # top 30 stocks

    def test_risk_md_has_failure_protocol(self):
        content = self._risk_path().read_text()
        assert "失效" in content


class TestConclusions:
    """Verify conclusions are complete and accurate."""

    def _conclusions_path(self) -> Path:
        path = DOCS_DIR / "结论.md"
        if not path.exists():
            path = DOCS_DIR / ".." / "真实数据结论.md"
        return path

    def test_conclusions_md_exists(self):
        assert self._conclusions_path().exists()

    def test_conclusions_has_strategy_section(self):
        content = self._conclusions_path().read_text()
        assert "策略" in content
        assert "S8_GrowthDefense" in content

    def test_conclusions_has_cross_period(self):
        content = self._conclusions_path().read_text()
        assert "2024" in content
        assert "2025" in content
        assert "2026" in content
