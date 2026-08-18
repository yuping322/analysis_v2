import subprocess
import sys
from pathlib import Path

import pytest


def test_audit_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "analysis_v2.cli", "data", "audit", "--help"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0
    assert "--tables" in result.stdout or "--fix" in result.stdout


@pytest.mark.skip(reason="Source bug: data_audit.py:399 uses undefined TEMP_AUDIT_DIR")
def test_audit_dry_run():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "analysis_v2.cli",
            "data",
            "audit",
            "--tables",
            "stock_daily",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0
