import json
import subprocess
import sys
from pathlib import Path


def test_audit_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "analysis_v2.cli", "data", "audit", "--help"],
        capture_output=True,
        check=False,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0
    assert "--tables" in result.stdout or "--fix" in result.stdout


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
        check=False,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0


def test_audit_json_output():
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
            "--json",
            "--quiet",
        ],
        capture_output=True,
        check=False,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["tables_scanned"] == 1
    assert isinstance(payload["events"], list)
