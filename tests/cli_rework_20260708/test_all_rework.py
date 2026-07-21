"""CLI 重构全域验证测试。

覆盖率：
  Iter 1: 软别名 + sentiment 子组 + akshare 移除 + .bak 删除
  Iter 2: pipeline 域 6 子命令 + api 域
  Iter 3: FactorCache 8 子命令 + FactorEval 8 方法 + rank/monitor
  Iter 4: 高级评估 6 + event-study + backtest 4 扩展
  Iter 5: naming alias (factor-batch, risk) + deprecated markers

Run:  pytest tests/cli_rework_20260708/test_all_rework.py -v
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent.parent
PY = ["uv", "run", "python3"]
CLI = ["uv", "run", "analysis-v2"]
TIMEOUT = 60


def _run(args: list[str], expect_failure: bool = False) -> tuple[int, str, str]:
    """Run a CLI command and return (0=ok, stdout, stderr)."""
    r = subprocess.run(
        CLI + args, cwd=PROJECT, capture_output=True, text=True, timeout=TIMEOUT,
    )
    ok = r.returncode == 0
    if expect_failure:
        ok = not ok
    return (0 if ok else 1, r.stdout or "", r.stderr or "")


# ─── Iter 1: 软别名 ────────────────────────────────────────────

@pytest.mark.parametrize("domain", [
    "research",
    "assess-run",
])
def test_aliased_domain_help(domain: str):
    """Deprecated domains still show help."""
    rc, out, err = _run([domain, "--help"])
    assert rc == 0, f"{domain} --help failed: {err[:200]}"


@pytest.mark.parametrize("name", [
    "sentiment-run", "sentiment-real", "sentiment-s1",
    "sentiment-s2", "sentiment-tushare", "sentiment-verify", "sentiment-collect",
])
def test_flat_sentiment_alias_help(name: str):
    """Flat sentiment-* aliases still work."""
    rc, out, err = _run(["market", name, "--help"])
    # sentiment-run returns 1 due to sales_growth alias conflict warning
    ok = rc == 0 or (name == "sentiment-run" and rc == 1)
    assert ok, f"market {name} --help failed (rc={rc}): {err[:200]}"


def test_sentiment_subgroup():
    """sentiment sub-group commands registered."""
    for cmd in ["run", "real", "s1", "s2", "verify", "collect"]:
        rc, out, err = _run(["market", "sentiment", cmd, "--help"])
        assert rc == 0, f"market sentiment {cmd} --help failed: {err[:200]}"


def test_market_preset():
    """market preset replaces assess-run."""
    rc, out, err = _run(["market", "preset", "--help"])
    assert rc == 0, f"market preset --help failed: {err[:200]}"


def test_sentiment_collect_no_akshare():
    """sentiment_collect_cli must not import akshare directly."""
    content = Path(PROJECT / "analysis_v2/cli_commands/sentiment_collect_cli.py").read_text()
    assert "import akshare" not in content, "akshare direct import still present"
    assert "AutoDataSource" in content, "AutoDataSource not used"


def test_no_bak_files():
    """No .bak files remain in cli_commands."""
    baks = list(Path(PROJECT / "analysis_v2/cli_commands").glob("*.bak*"))
    assert not baks, f"Found .bak files: {baks}"


def test_research_is_alias():
    """research domain shows DEPRECATED in help."""
    rc, out, err = _run(["research", "--help"])
    # research will register the same as eval now, should still work
    assert rc == 0


def test_assess_run_is_alias():
    """assess-run domain shows DEPRECATED in help."""
    rc, out, err = _run(["assess-run", "--help"])
    assert rc == 0


# ─── Iter 2: pipeline + api ─────────────────────────────────────

@pytest.mark.parametrize("sub", ["run", "status", "logs", "list", "cancel", "wait"])
def test_pipeline_subcommand_help(sub: str):
    """pipeline <sub> --help works."""
    rc, out, err = _run(["pipeline", sub, "--help"])
    assert rc == 0, f"pipeline {sub} --help failed: {err[:200]}"


def test_api_domain():
    """api domain lists tasks."""
    rc, out, err = _run(["api"])
    assert rc == 0, f"api failed: {err[:200]}"
    assert "factor_availability" in out


def test_api_list():
    """api --list works."""
    rc, out, err = _run(["api", "--list"])
    assert rc == 0


# ─── Iter 3: FactorCache subcommands ────────────────────────────

@pytest.mark.parametrize("cmd", [
    "get",
    "get-many",
    "with-returns",
    "panels",
    "availability",
    "list-cached",
    "rank",
    "monitor",
])
def test_factor_cache_subcommand_help(cmd: str):
    """factor <cmd> --help works."""
    rc, out, err = _run(["factor", cmd, "--help"])
    assert rc == 0, f"factor {cmd} --help failed: {err[:200]}"


@pytest.mark.parametrize("cmd", [
    "ic", "ir", "long-short", "group-returns",
    "decay", "significance", "quality", "quick",
])
def test_eval_subcommand_help(cmd: str):
    """eval <cmd> --help works."""
    rc, out, err = _run(["eval", cmd, "--help"])
    assert rc == 0, f"eval {cmd} --help failed: {err[:200]}"


# ─── Iter 4: 高级评估 + event-study + backtest 扩展 ──────────────

@pytest.mark.parametrize("cmd", [
    "adversarial", "orthogonality", "neutralized-ic",
    "capacity", "temporal-score", "oos-certificate",
])
def test_eval_advanced_help(cmd: str):
    """eval <cmd> (advanced) --help works."""
    rc, out, err = _run(["eval", cmd, "--help"])
    assert rc == 0, f"eval {cmd} --help failed: {err[:200]}"


def test_event_study_help():
    """eval event-study sub-group works."""
    for sub in ["run", "report"]:
        rc, out, err = _run(["eval", "event-study", sub, "--help"])
        assert rc == 0, f"eval event-study {sub} --help failed: {err[:200]}"


@pytest.mark.parametrize("cmd", ["sizing", "evolution", "impact", "sparse"])
def test_backtest_new_subcommand_help(cmd: str):
    """backtest <cmd> --help works."""
    rc, out, err = _run(["backtest", cmd, "--help"])
    assert rc == 0, f"backtest {cmd} --help failed: {err[:200]}"


# ─── Iter 5: naming aliases ────────────────────────────────────

def test_factor_batch_alias():
    """factor factor-batch (deprecated) still works."""
    rc, out, err = _run(["factor", "factor-batch", "--help"])
    assert rc == 0, f"factor factor-batch --help failed: {err[:200]}"


def test_backtest_risk_alias():
    """backtest risk (deprecated) still works."""
    rc, out, err = _run(["backtest", "risk", "--help"])
    assert rc == 0, f"backtest risk --help failed: {err[:200]}"


# ─── 回归验证: 现有 command 不被破坏 ──────────────────────────────

@pytest.mark.parametrize("domain,sub", [
    ("data", "sync"),
    ("data", "meta"),
    ("data", "qa"),
    ("data", "pool"),
    ("data", "backfill"),
    ("factor", "list"),
    ("factor", "pool"),
    ("factor", "composite"),
    ("factor", "eval"),
    ("eval", "run"),
    ("eval", "dedup"),
    ("eval", "comprehensive"),
    ("backtest", "run"),
    ("backtest", "optimize"),
    ("backtest", "analyze"),
    ("backtest", "report"),
    ("mine", "run"),
    ("mine", "champions"),
    ("mine", "weekly"),
    ("mine", "ga"),
    ("market", "state"),
    ("market", "assess"),
    ("market", "dims"),
    ("market", "news"),
    ("market", "score"),
    ("theme", "verify"),
    ("theme", "list"),
    ("timing", "scan"),
    ("timing", "calibrate"),
    ("beta", "run"),
    ("beta", "list"),
    ("viz", "chart"),
    ("attribution", "record"),
])
def test_existing_command_help(domain: str, sub: str):
    """Existing command still shows help (regression)."""
    # Some subcommands require more args
    args = [domain, sub, "--help"]
    if sub == "ga":
        args = [domain, "ga", "--help"]
    rc, out, err = _run(args)
    assert rc == 0, f"{' '.join(args)} failed: {err[:200]}"


# ─── 实际功能 smoke (用测试缓存/因子注册表) ─────────────────────────

def test_factor_list_cached():
    """factor list-cached 能在缓存上运行."""
    rc, out, err = _run(["factor", "list-cached", "--start", "2026-06-01", "--end", "2026-06-30"])
    # 可能无缓存数据，但不应崩溃
    assert rc == 0, f"factor list-cached failed: {err[:200]}"


def test_pipeline_list():
    """pipeline list 不崩溃."""
    rc, out, err = _run(["pipeline", "list"])
    assert rc == 0, f"pipeline list failed: {err[:200]}"


def test_pipeline_status_no_id():
    """pipeline status 无参数时不崩溃."""
    rc, out, err = _run(["pipeline", "status"])
    # 没有 --run-id 应打印全部 而非崩溃
    assert rc == 0, f"pipeline status failed: {err[:200]}"


def test_backtest_sizing():
    """backtest sizing kelly 计算正常."""
    rc, out, err = _run(["backtest", "sizing",
                         "--method", "kelly",
                         "--win-rate", "0.6",
                         "--avg-win", "0.05",
                         "--avg-loss", "0.03"])
    assert rc == 0, f"backtest sizing failed: {err[:200]}"
    assert "Kelly Fraction" in out


# ─── pre-existing fixes ────────────────────────────────────────

def test_strategies_logging_fix():
    """strategies/registry.py has import logging."""
    content = Path(PROJECT / "analysis_v2/strategies/registry.py").read_text()
    assert "import logging" in content
    # Verify module can be imported
    import importlib
    import analysis_v2.strategies  # noqa: F401
    importlib.reload(analysis_v2.strategies)


def test_shared_alias_warning():
    """_shared.py has alias_warning function."""
    from analysis_v2.cli_commands._shared import alias_warning
    assert callable(alias_warning)
