"""Test risk management logic."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))


class TestRiskFramework:
    """Verify risk framework is documented and complete."""

    def test_risk_md_exists(self):
        """Risk framework markdown must exist."""
        path = Path("scripts/strategy_a/RISK.md")
        assert path.exists(), "RISK.md not found"

    def test_risk_md_has_stop_loss(self):
        """Risk framework must define stop-loss rules."""
        path = Path("scripts/strategy_a/RISK.md")
        content = path.read_text()
        assert "止损" in content or "stop" in content.lower()
        assert "-7" in content or "止损线" in content

    def test_risk_md_has_position_limit(self):
        """Risk framework must define position limits."""
        path = Path("scripts/strategy_a/RISK.md")
        content = path.read_text()
        assert "持仓" in content or "仓位" in content
        assert "30" in content  # top 30 stocks

    def test_risk_md_has_failure_protocol(self):
        """Risk framework must define factor failure response."""
        path = Path("scripts/strategy_a/RISK.md")
        content = path.read_text()
        assert "失效" in content or "pause" in content.lower()


class TestConclusions:
    """Verify conclusions are complete and accurate."""

    def test_conclusions_md_exists(self):
        path = Path("scripts/strategy_a/CONCLUSIONS.md")
        assert path.exists()

    def test_conclusions_has_17_dimensions(self):
        path = Path("scripts/strategy_a/CONCLUSIONS.md")
        content = path.read_text()
        assert "17" in content

    def test_conclusions_has_strategy_section(self):
        path = Path("scripts/strategy_a/CONCLUSIONS.md")
        content = path.read_text()
        assert "策略" in content
        assert "Strategy A" in content or "策略 A" in content

    def test_conclusions_has_cross_period(self):
        path = Path("scripts/strategy_a/CONCLUSIONS.md")
        content = path.read_text()
        assert "2024" in content
        assert "2025" in content
        assert "2026" in content
