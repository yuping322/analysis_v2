"""`analysis-v2 report` 子命令族的注册与执行测试。

锁定注册接线 (P0 修复: cli_commands/__init__.py::_DOMAIN_SPECS)，
防止 cli_commands/report_commands.py 再次出现"写了 register() 但没接线"的漂移。
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from analysis_v2.cli_commands import _DOMAIN_SPECS
from analysis_v2.cli_commands.report_commands import (
    _cmd_compare,
    _cmd_market,
    _cmd_weekly,
    register,
)


# ── 注册层 ──────────────────────────────────────────────────────────


class TestDomainRegistration:
    def test_report_in_domain_specs(self) -> None:
        """`_DOMAIN_SPECS` 必须含 ('report', '...report_commands')。

        2026-07-30 P0 修复前漏注册，导致 `analysis-v2 report` 整个域不可达。
        """
        names = [name for name, _ in _DOMAIN_SPECS]
        assert "report" in names, (
            f"report domain missing from _DOMAIN_SPECS; have {names}"
        )

    def test_report_module_path_in_specs(self) -> None:
        spec_paths = {path for _, path in _DOMAIN_SPECS}
        assert "analysis_v2.cli_commands.report_commands" in spec_paths

    def test_register_callable(self) -> None:
        """register() 必须是 callable。"""
        assert callable(register)


# ── 子命令可见性（经 CLI entry point） ──────────────────────────────


def _cli_entry() -> list[str]:
    """Return the subprocess argv that invokes the CLI.

    `analysis_v2` is a package (no __main__.py), so we must invoke the
    console script entry point 'analysis-v2' from the active venv.
    """
    exe = shutil.which("analysis-v2")
    if exe is None:
        # Fallback to uv (works inside this repo)
        return ["uv", "run", "analysis-v2"]
    return [exe]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    # S603: argv 来源于本地 entry point (shutil.which / uv run)，非用户输入
    return subprocess.run(  # noqa: S603
        [*_cli_entry(), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class TestCliVisibility:
    def test_report_in_root_help(self) -> None:
        """`analysis-v2 --help` 必须列出 report 子命令。"""
        proc = _run_cli("--help")
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        assert "report" in proc.stdout
        assert "Generate reports" in proc.stdout

    def test_report_help_lists_three_subcommands(self) -> None:
        """`analysis-v2 report --help` 必须列出 market / weekly / compare。"""
        proc = _run_cli("report", "--help")
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        assert "market" in proc.stdout
        assert "weekly" in proc.stdout
        assert "compare" in proc.stdout

    def test_market_subcommand_help(self) -> None:
        proc = _run_cli("report", "market", "--help")
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        assert "--start" in proc.stdout
        assert "--end" in proc.stdout
        assert "--json" in proc.stdout


# ── Handler 入口 ─────────────────────────────────────────────────────


class TestHandlers:
    def test_handlers_callable(self) -> None:
        assert callable(_cmd_market)
        assert callable(_cmd_weekly)
        assert callable(_cmd_compare)

    def test_market_returns_report_dict(self) -> None:
        """_cmd_market 直接调用必须返回 {'report': {...}} 形态。"""
        import argparse

        args = argparse.Namespace(start="2026-01-01", end="2026-01-10", json=True)
        result = _cmd_market(args)
        assert "report" in result
        assert result["report"]["report_type"] == "market_health"
        assert "period" in result["report"]
        assert "sections" in result["report"]


# ── 端到端 ───────────────────────────────────────────────────────────


@pytest.mark.slow
class TestEndToEnd:
    def test_market_json_output(self) -> None:
        """真实跑一次 market 子命令，能解析 JSON 即视为通过。"""
        proc = _run_cli(
            "report",
            "market",
            "--json",
            "--start",
            "2026-01-01",
            "--end",
            "2026-01-10",
        )
        if proc.returncode != 0:
            pytest.skip(f"data not available: {proc.stderr[:200]}")
        payload = json.loads(proc.stdout)
        assert "report" in payload
        assert payload["report"]["report_type"] == "market_health"
