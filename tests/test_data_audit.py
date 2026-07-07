import subprocess
import sys
from pathlib import Path


def test_audit_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "analysis_v2.cli", "data", "audit", "--help"],
        capture_output=True, text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0
    assert "--tables" in result.stdout or "--fix" in result.stdout


def test_audit_dry_run():
    result = subprocess.run(
        [sys.executable, "-m", "analysis_v2.cli", "data", "audit",
         "--tables", "stock_daily", "--dry-run"],
        capture_output=True, text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0
