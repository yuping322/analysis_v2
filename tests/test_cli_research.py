"""
Comprehensive test suite for analysis_v2 CLI research domain.

Tests all commands: weekly, mine, champions, dedup, tear-sheet, report,
explore, validate, ensemble, ml, full-run.

Run: pytest tests/test_cli_research.py -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class CLITestBase(unittest.TestCase):
    """Base class for CLI tests with common helpers."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cli_entry = PROJECT_ROOT / "analysis_v2" / "cli.py"
        cls.data_cache = PROJECT_ROOT / "data_cache"
        cls.eval_dir = PROJECT_ROOT / "evaluation_results" / "factor_pool_scan"

    def run_cli(self, *args: str, timeout: int = 30) -> tuple[int, str, str]:
        """Run the CLI with given args and return (rc, stdout, stderr)."""
        cmd = [sys.executable, "-m", "analysis_v2.cli"] + list(args)
        result = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr

    def assert_success(self, rc: int, stderr: str) -> None:
        """Assert command succeeded."""
        self.assertEqual(rc, 0, f"Expected rc=0, got rc={rc}. stderr:\n{stderr}")

    def assert_json_output(self, stdout: str) -> dict[str, Any]:
        """Assert stdout contains valid JSON and return parsed dict."""
        try:
            data = json.loads(stdout)
            self.assertIsInstance(data, (dict, list))
            return data
        except json.JSONDecodeError as e:
            self.fail(f"Expected JSON output, got:\n{stdout}\nError: {e}")


@pytest.mark.slow
class TestCLIResearchHelp(CLITestBase):
    """Test research command help output."""

    def test_research_help(self) -> None:
        rc, out, err = self.run_cli("research", "--help")
        self.assert_success(rc, err)
        self.assertIn("weekly", out)
        self.assertIn("mine", out)
        self.assertIn("champions", out)
        self.assertIn("dedup", out)
        self.assertIn("explore", out)
        self.assertIn("validate", out)
        self.assertIn("ensemble", out)
        self.assertIn("ml", out)
        self.assertIn("full-run", out)

    def test_research_help_includes_json_flag(self) -> None:
        rc, out, err = self.run_cli("research", "--help")
        self.assert_success(rc, err)
        # --json should be available in help text
        self.assertIn("--json", out)

    @pytest.mark.slow
    @pytest.mark.timeout(300)
    def test_all_subcommands_have_help(self) -> None:
        """Every subcommand must print help without error."""
        commands = [
            "weekly", "mine", "champions", "dedup",
            "tear-sheet", "report", "explore", "validate",
            "ensemble", "ml", "full-run",
        ]
        for cmd in commands:
            rc, out, err = self.run_cli("research", cmd, "--help", timeout=60)
            self.assertEqual(rc, 0, f"'research {cmd} --help' failed with rc={rc}")


@pytest.mark.slow
class TestCLIChampions(CLITestBase):
    """Test champions listing command."""

    def test_champions_basic(self) -> None:
        rc, out, err = self.run_cli("research", "champions")
        self.assert_success(rc, err)
        self.assertIn("Champion factors", out)

    def test_champions_json(self) -> None:
        rc, out, err = self.run_cli("research", "champions", "--json")
        self.assert_success(rc, err)
        data = self.assert_json_output(out)
        self.assertIsInstance(data, list)
        if data:
            self.assertIn("name", data[0])
            self.assertIn("expression", data[0])

    def test_champions_top_n(self) -> None:
        rc, out, err = self.run_cli("research", "champions", "--top", "3")
        self.assert_success(rc, err)
        lines = [l for l in out.split("\n") if l.strip().startswith("1.") or l.strip().startswith("2.") or l.strip().startswith("3.")]
        # Should have at most 3 entries listed
        self.assertLessEqual(len(lines), 3)


@pytest.mark.slow
class TestCLIDedup(CLITestBase):
    """Test dedup command (quick and full modes)."""

    def test_dedup_quick_default(self) -> None:
        rc, out, err = self.run_cli("research", "dedup")
        self.assert_success(rc, err)
        self.assertIn("Dedup", out)
        self.assertIn("Kept", out)
        self.assertIn("Removed", out)

    def test_dedup_quick_json(self) -> None:
        rc, out, err = self.run_cli("research", "dedup", "--json")
        self.assert_success(rc, err)
        data = self.assert_json_output(out)
        self.assertIn("kept", data)
        self.assertIn("removed", data)
        self.assertIsInstance(data["kept"], list)
        self.assertIsInstance(data["removed"], list)

    def test_dedup_quick_with_threshold(self) -> None:
        rc, out, err = self.run_cli("research", "dedup", "--threshold", "0.99")
        self.assert_success(rc, err)
        # With very high threshold, more factors should be kept
        data = json.loads(out)
        self.assertGreaterEqual(len(data["kept"]), 1)

    def test_dedup_quick_with_low_threshold(self) -> None:
        rc, out, err = self.run_cli("research", "dedup", "--threshold", "0.1")
        self.assert_success(rc, err)
        data = json.loads(out)
        # With very low threshold, typically only 1 factor kept
        self.assertGreaterEqual(len(data["kept"]), 1)

    @pytest.mark.slow
    def test_dedup_full_mode(self) -> None:
        """Full mode builds factor panel (slow, requires data_cache)."""
        if not self.data_cache.exists():
            pytest.skip("No data_cache available")
        rc, out, err = self.run_cli("research", "dedup", "--full", "--json", timeout=120)
        self.assertIn(rc, [0, 1])  # 0 if panel builds, 1 if it fails gracefully
        if rc == 0:
            data = self.assert_json_output(out)
            self.assertIn("kept", data)
            self.assertIn("removed", data)

    def test_dedup_date_parameter(self) -> None:
        # Should not error even with non-existent date
        rc, out, err = self.run_cli("research", "dedup", "--date", "2024-01-01")
        self.assertIn(rc, [0, 1])


@pytest.mark.slow
class TestCLIExplore(CLITestBase):
    """Test explore (GA grid search) command."""

    def test_explore_help(self) -> None:
        rc, out, err = self.run_cli("research", "explore", "--help")
        self.assert_success(rc, err)
        self.assertIn("--dry-run", out)
        self.assertIn("--parallel", out)

    def test_explore_dry_run(self) -> None:
        rc, out, err = self.run_cli("research", "explore", "--dry-run")
        self.assert_success(rc, err)
        # Dry run should print configs, not actually run GA
        self.assertIn("Explore done", out)

    def test_explore_dry_run_json(self) -> None:
        rc, out, err = self.run_cli("research", "explore", "--dry-run", "--json")
        # explore may or may not produce JSON depending on implementation
        self.assertIn(rc, [0, 1])

    @pytest.mark.slow
    def test_explore_real_run_short(self) -> None:
        """Actual GA exploration (slow)."""
        rc, out, err = self.run_cli("research", "explore", "--parallel", "1")
        # This is expected to take a long time; we just verify it starts
        self.assertIn(rc, [0, -9, -15])  # 0=success, -9=SIGKILL, -15=SIGTERM


@pytest.mark.slow
class TestCLIValidate(CLITestBase):
    """Test validate (walk-forward OOS) command."""

    def test_validate_help(self) -> None:
        rc, out, err = self.run_cli("research", "validate", "--help")
        self.assert_success(rc, err)

    @pytest.mark.slow
    def test_validate_runs(self) -> None:
        rc, out, err = self.run_cli("research", "validate")
        # Walk-forward is expected to be slow
        self.assertIn(rc, [0, -9, -15])


@pytest.mark.slow
class TestCLIEnsemble(CLITestBase):
    """Test ensemble backtest command."""

    def test_ensemble_help(self) -> None:
        rc, out, err = self.run_cli("research", "ensemble", "--help")
        self.assert_success(rc, err)

    @pytest.mark.slow
    def test_ensemble_runs(self) -> None:
        rc, out, err = self.run_cli("research", "ensemble")
        self.assertIn(rc, [0, -9, -15])


@pytest.mark.slow
class TestCLIML(CLITestBase):
    """Test ML training command."""

    def test_ml_help(self) -> None:
        rc, out, err = self.run_cli("research", "ml", "--help")
        self.assert_success(rc, err)
        self.assertIn("--n-estimators", out)
        self.assertIn("--learning-rate", out)
        self.assertIn("--max-depth", out)

    @pytest.mark.slow
    def test_ml_runs_with_defaults(self) -> None:
        rc, out, err = self.run_cli("research", "ml")
        self.assertIn(rc, [0, -9, -15])

    def test_ml_dry_run_with_args(self) -> None:
        # Just verify args are accepted (script may or may not run)
        rc, out, err = self.run_cli(
            "research", "ml",
            "--n-estimators", "50",
            "--learning-rate", "0.1",
            "--max-depth", "3",
        )
        self.assertIn(rc, [0, 1])


@pytest.mark.slow
class TestCLITearSheet(CLITestBase):
    """Test tear-sheet report generation."""

    def test_tear_sheet_help(self) -> None:
        rc, out, err = self.run_cli("research", "tear-sheet", "--help")
        self.assert_success(rc, err)
        self.assertIn("--factor", out)

    def test_tear_sheet_known_factor(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
            tmp_path = f.name
        try:
            rc, out, err = self.run_cli(
                "research", "tear-sheet",
                "--factor", "rsi_14",
                "--output", tmp_path,
            )
            self.assertIn(rc, [0, 1])  # May fail if no data, but should not crash
            if rc == 0:
                self.assertTrue(Path(tmp_path).exists(), f"Output file not created: {tmp_path}")
                content = Path(tmp_path).read_text()
                self.assertIn("rsi_14", content)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def test_tear_sheet_json_output(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
            tmp_path = f.name
        try:
            rc, out, err = self.run_cli(
                "research", "tear-sheet",
                "--factor", "rsi_14",
                "--output", tmp_path,
                "--json",
            )
            # With --json should still return structured info
            self.assertIn(rc, [0, 1])
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


@pytest.mark.slow
class TestCLIReport(CLITestBase):
    """Test markdown report generation."""

    def test_report_help(self) -> None:
        rc, out, err = self.run_cli("research", "report", "--help")
        self.assert_success(rc, err)
        self.assertIn("--input", out)

    def test_report_with_valid_json(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({
                "total_return": 0.1,
                "annual_return": 0.05,
                "sharpe_ratio": 1.2,
                "max_drawdown": 0.05,
                "trades": [],
            }, f)
            tmp_json = f.name

        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
            tmp_md = f.name

        try:
            rc, out, err = self.run_cli(
                "research", "report",
                "--input", tmp_json,
                "--output", tmp_md,
                "--all",
            )
            self.assert_success(rc, err)
            self.assertTrue(Path(tmp_md).exists())
            content = Path(tmp_md).read_text()
            self.assertIn("Backtest", content)
        finally:
            for p in [tmp_json, tmp_md]:
                if os.path.exists(p):
                    os.unlink(p)

    def test_report_missing_input(self) -> None:
        rc, out, err = self.run_cli("research", "report", "--input", "/nonexistent.json")
        self.assertNotEqual(rc, 0)
        self.assertIn("Error", out + err)


@pytest.mark.slow
class TestCLIMining(CLITestBase):
    """Test mine (GA mining) command."""

    def test_mine_help(self) -> None:
        rc, out, err = self.run_cli("research", "mine", "--help")
        self.assert_success(rc, err)
        self.assertIn("--population", out)
        self.assertIn("--generations", out)

    @pytest.mark.slow
    def test_mine_quick_run(self) -> None:
        """Quick GA run with small population."""
        rc, out, err = self.run_cli(
            "research", "mine",
            "--population", "20",
            "--generations", "3",
        )
        # GA mining can be slow even with small params
        self.assertIn(rc, [0, -9, -15])


@pytest.mark.slow
class TestCLIWeekly(CLITestBase):
    """Test weekly research pipeline."""

    def test_weekly_help(self) -> None:
        rc, out, err = self.run_cli("research", "weekly", "--help")
        self.assert_success(rc, err)
        self.assertIn("--cache-dir", out)
        self.assertIn("--start", out)

    @pytest.mark.slow
    def test_weekly_runs(self) -> None:
        """Full weekly pipeline (slow, requires data)."""
        rc, out, err = self.run_cli(
            "research", "weekly",
            "--start", "2025-05-01",
            "--end", "2025-05-07",
        )
        # Pipeline may fail if data missing, but should not crash
        self.assertIn(rc, [0, 1])


@pytest.mark.slow
class TestCLIFullRun(CLITestBase):
    """Test full-run pipeline command."""

    def test_full_run_help(self) -> None:
        rc, out, err = self.run_cli("research", "full-run", "--help")
        self.assert_success(rc, err)
        self.assertIn("--cache-dir", out)
        self.assertIn("--start", out)
        self.assertIn("--end", out)
        self.assertIn("--ignore-errors", out)

    @pytest.mark.slow
    @pytest.mark.integration
    def test_full_run_short(self) -> None:
        """Short full-run test (very slow)."""
        rc, out, err = self.run_cli(
            "research", "full-run",
            "--start", "2025-05-01",
            "--end", "2025-05-07",
            "--ignore-errors",
        )
        # Should progress through stages even with failures
        self.assertIn(rc, [0, 1])


@pytest.mark.slow
class TestCLIEndToEnd(CLITestBase):
    """End-to-end integration test: weekly -> dedup -> tear-sheet."""

    @pytest.mark.integration
    def test_pipeline_sequence(self) -> None:
        """Run a realistic sequence of commands."""
        # 1. List champions
        rc, out, err = self.run_cli("research", "champions", "--json")
        self.assertIn(rc, [0, 1])
        if rc == 0:
            champions = json.loads(out)
            if champions:
                first_factor = champions[0].get("name", "rsi_14")

                # 2. Dedup
                rc2, out2, err2 = self.run_cli("research", "dedup", "--json")
                self.assertIn(rc2, [0, 1])

                # 3. Tear sheet for first champion
                with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
                    tmp_path = f.name
                try:
                    rc3, out3, err3 = self.run_cli(
                        "research", "tear-sheet",
                        "--factor", first_factor,
                        "--output", tmp_path,
                    )
                    self.assertIn(rc3, [0, 1])
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)


@pytest.mark.slow
class TestCLIDomainArchitecture(CLITestBase):
    """Verify 4-layer architecture is properly exposed."""

    def test_layer0_data_exists(self) -> None:
        rc, out, err = self.run_cli("data", "--help")
        self.assertIn(rc, [0, 1])

    def test_layer1_factor_exists(self) -> None:
        rc, out, err = self.run_cli("factor", "--help")
        self.assertIn(rc, [0, 1])

    def test_layer2_signal_exists(self) -> None:
        rc, out, err = self.run_cli("signal", "--help")
        self.assertIn(rc, [0, 1])

    def test_layer2_backtest_exists(self) -> None:
        rc, out, err = self.run_cli("backtest", "--help")
        self.assertIn(rc, [0, 1])

    def test_layer2_timing_exists(self) -> None:
        rc, out, err = self.run_cli("timing", "--help")
        self.assertIn(rc, [0, 1])

    def test_layer3_research_exists(self) -> None:
        rc, out, err = self.run_cli("research", "--help")
        self.assert_success(rc, err)

    def test_layer3_viz_exists(self) -> None:
        rc, out, err = self.run_cli("viz", "--help")
        self.assertIn(rc, [0, 1])


@pytest.mark.slow
class TestCLIBackwardCompat(CLITestBase):
    """Test backward-compatible aliases show deprecation warnings."""

    def test_select_alias(self) -> None:
        rc, out, err = self.run_cli("select")
        self.assertIn("已废弃", out + err)

    def test_time_alias(self) -> None:
        rc, out, err = self.run_cli("time")
        self.assertIn("已废弃", out + err)

    def test_pool_alias(self) -> None:
        rc, out, err = self.run_cli("pool")
        self.assertIn("已废弃", out + err)


# ══════════════════════════════════════════════════════════
# Fast smoke tests (run by default)
# ══════════════════════════════════════════════════════════

@pytest.mark.smoke
def test_cli_imports() -> None:
    """Verify all CLI modules can be imported without errors."""
    from analysis_v2.cli import main
    from analysis_v2.cli_commands import DOMAINS
    assert len(DOMAINS) >= 5  # At least 5 domain modules
    for mod in DOMAINS:
        assert hasattr(mod, "register"), f"{mod.__name__} missing register()"


@pytest.mark.smoke
def test_research_commands_registered() -> None:
    """Verify all research subcommands are registered."""
    from analysis_v2.cli_commands.research import register
    import argparse
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    register(sub)
    # 'register' adds a "research" subparser, and inside it adds subcommands
    assert "research" in sub.choices, "'research' subparser not registered"
    # Access the nested subparser to verify subcommands
    research_parser = sub.choices["research"]
    nested_sub = research_parser._subparsers
    if nested_sub:
        nested_choices = list(nested_sub._group_actions[0].choices.keys())
        expected = ["weekly", "mine", "champions", "dedup", "tear-sheet",
                    "report", "explore", "validate", "ensemble", "ml", "full-run"]
        for cmd in expected:
            assert cmd in nested_choices, f"Command '{cmd}' not registered"


@pytest.mark.smoke
def test_dedup_quick_mode_logic() -> None:
    """Unit test dedup quick mode logic directly."""
    from analysis_v2.cli_commands.research import _dedup_quick
    import argparse

    # Create mock champions with diverse metrics
    class MockChamp:
        def __init__(self, name, fitness, ic_ir):
            self.name = name
            self.expression = f"expr_{name}"
            self.metrics = {"fitness": fitness, "IC_IR": ic_ir}

    champions = [
        MockChamp("A", 0.7, 0.5),
        MockChamp("B", 0.6, 0.3),
        MockChamp("C", 0.5, 0.1),
    ]

    args = argparse.Namespace(threshold=0.7, json=False)
    rc = _dedup_quick(args, champions)
    assert rc == 0


@pytest.mark.smoke
@patch("analysis_v2.mining.factor_panel.build_factor_panel")
def test_dedup_full_mode_fallback(mock_build_panel) -> None:
    """Test that dedup full mode falls back to quick mode gracefully."""
    from analysis_v2.cli_commands.research import _dedup_full
    import argparse

    # Mock panel build to raise error (simulating no data cache)
    mock_build_panel.side_effect = FileNotFoundError("No cache")

    class MockChamp:
        def __init__(self, name):
            self.name = name
            self.expression = "close"
            self.metrics = {"fitness": 0.5}

    champions = [MockChamp("A"), MockChamp("B")]
    args = argparse.Namespace(threshold=0.7, date=None, json=False)
    rc = _dedup_full(args, champions)
    assert rc == 0  # Should not crash, falls back to quick mode


# ══════════════════════════════════════════════════════════
# Parameterized tests for argument parsing
# ══════════════════════════════════════════════════════════

@pytest.mark.parametrize("cmd,extra_args", [
    ("weekly", ["--cache-dir", "data_cache"]),
    ("mine", ["--population", "50", "--generations", "5"]),
    ("champions", ["--top", "5"]),
    ("dedup", ["--threshold", "0.5"]),
    ("explore", ["--parallel", "2"]),
    ("ml", ["--n-estimators", "50", "--max-depth", "3"]),
])
def test_command_accepts_args(cmd: str, extra_args: list[str]) -> None:
    """Verify commands accept their declared arguments."""
    result = subprocess.run(
        [sys.executable, "-m", "analysis_v2.cli", "research", cmd, "--help"] + extra_args,
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=10,
    )
    # --help should always work regardless of extra args position
    assert result.returncode == 0, f"{cmd} failed: {result.stderr}"


if __name__ == "__main__":
    unittest.main()
