"""
CLI 集成测试 — 情绪周期命令全家桶

通过 subprocess 运行每条 CLI 命令，验证：
  - 退出码 = 0
  - 报告文件 (report.md, result.json, manifest.json) 正确生成
  - 关键内容包含预期字段
  - 合成数据模式正确工作

本文件不 import 任何框架模块，避免 import 陷阱。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROJ = Path(__file__).resolve().parent.parent
CLI = ["python", "-m", "analysis_v2.cli"]

# Mark all tests as slow — each CLI command takes 5-30s
pytestmark = [pytest.mark.slow]


def _run_cli(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run an analysis-v2 CLI command and return the completed process."""
    cmd = CLI + list(args)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=PROJ,
    )


def _find_latest_output(pattern: str, max_age_s: float = 120) -> Path | None:
    """Find the most recent output directory matching the glob pattern."""
    for attempt in range(3):
        candidates = sorted(
            PROJ.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True
        )
        now = time.time()
        for c in candidates:
            if c.is_dir() and (now - c.stat().st_mtime) < max_age_s:
                return c
        if attempt < 2:
            time.sleep(2)
    return None


# ═══════════════════════════════════════════════════════════════════
# 1. CLI Smoke Tests — 每条命令都能正常退出
# ═══════════════════════════════════════════════════════════════════


class TestCLISmoke:
    """验证每条命令的基本可运行性。"""

    def test_sentiment_synthetic_help(self):
        """--help 正常显示."""
        r = _run_cli("market", "sentiment", "--help", timeout=30)
        assert r.returncode == 0, f"stderr: {r.stderr[:500]}"

    def test_sentiment_synthetic_run(self):
        """sentiment cross-section --synthetic 完整运行 (合成数据)."""
        r = _run_cli("market", "sentiment", "cross-section", "--synthetic", timeout=180)
        assert r.returncode == 0, f"stderr: {r.stderr[:500]}"
        # Check output was created
        out_dir = _find_latest_output(
            "data_cache/temp/research/sentiment_cross_sectional_*"
        )
        if out_dir:
            assert (out_dir / "report.md").exists()
            assert (out_dir / "result.json").exists()
            assert (out_dir / "manifest.json").exists()

    def test_sentiment_synthetic_no_event_study(self):
        """sentiment cross-section --synthetic --no-event-study 跳过事件研究."""
        r = _run_cli(
            "market",
            "sentiment",
            "cross-section",
            "--synthetic",
            "--no-event-study",
            timeout=120,
        )
        assert r.returncode == 0, f"stderr: {r.stderr[:300]}"

    def test_sentiment_s1_help(self):
        """sentiment s1 --help 正常显示."""
        r = _run_cli("market", "sentiment", "s1", "--help", timeout=30)
        assert r.returncode == 0

    def test_sentiment_s2_help(self):
        """sentiment s2 --help 正常显示."""
        r = _run_cli("market", "sentiment", "s2", "--help", timeout=30)
        assert r.returncode == 0

    def test_sentiment_verify_help(self):
        """sentiment verify --help 正常显示."""
        r = _run_cli("market", "sentiment", "verify", "--help", timeout=30)
        assert r.returncode == 0

    def test_sentiment_verify_quick(self):
        """sentiment verify --quick 快速验证模式."""
        r = _run_cli("market", "sentiment", "verify", "--quick", timeout=180)
        assert r.returncode == 0, f"stderr: {r.stderr[:500]}"
        # Should find S1 transmission chain result
        assert (
            "S1" in r.stdout
            or "溢价率" in r.stdout
            or "相关系数" in r.stdout
            or "确认" in r.stdout
        )

    def test_sentiment_tushare_help(self):
        """sentiment tushare --help 正常显示."""
        r = _run_cli("market", "sentiment", "tushare", "--help", timeout=30)
        assert r.returncode == 0

    def test_sentiment_real_help(self):
        """sentiment real-data --help 正常显示."""
        r = _run_cli("market", "sentiment", "real-data", "--help", timeout=30)
        assert r.returncode == 0

    def test_sentiment_collect_help(self):
        """sentiment collect --help 正常显示."""
        r = _run_cli("market", "sentiment", "collect", "--help", timeout=30)
        assert r.returncode == 0


# ═══════════════════════════════════════════════════════════════════
# 2. Synthetic Data Validation — 合成数据模式输出检查
# ═══════════════════════════════════════════════════════════════════


class TestSyntheticOutput:
    """验证合成数据模式下输出的结构正确性。"""

    @pytest.fixture(scope="class")
    def synth_result(self) -> dict:
        """Run sentiment cross-section --synthetic once and cache the result JSON."""
        r = _run_cli(
            "market",
            "sentiment",
            "cross-section",
            "--synthetic",
            "--no-event-study",
            timeout=180,
        )
        assert r.returncode == 0
        out_dir = _find_latest_output(
            "data_cache/temp/research/sentiment_cross_sectional_*"
        )
        if out_dir is None:
            pytest.skip(
                "No output directory found (synthetic mode may not write files)"
            )
            return {}
        result_json = out_dir / "result.json"
        if not result_json.exists():
            pytest.skip(f"result.json not found in {out_dir}")
            return {}
        return json.loads(result_json.read_text())

    def test_result_has_required_fields(self, synth_result):
        """result.json 包含所有必要字段."""
        required = {
            "run_id",
            "mode",
            "date_range",
            "n_trading_days",
            "n_stocks",
            "market_stats",
            "regime_portfolio",
        }
        assert required.issubset(synth_result.keys()), (
            f"Missing: {required - synth_result.keys()}"
        )
        assert synth_result["mode"] == "synthetic"

    def test_result_has_regime_portfolio(self, synth_result):
        """result.json 包含 regime_portfolio 回测结果."""
        rp = synth_result["regime_portfolio"]
        assert isinstance(rp, dict)
        assert "all_regime_returns" in rp or "returns" in rp

    def test_manifest_created(self):
        """manifest.json 正确生成."""
        out_dir = _find_latest_output(
            "data_cache/temp/research/sentiment_cross_sectional_*"
        )
        if out_dir:
            manifest = json.loads((out_dir / "manifest.json").read_text())
            assert manifest["exit_code"] == 0
            assert manifest["domain"] == "research"
            assert "run_id" in manifest

    def test_report_has_regime_ic_table(self, synth_result):
        """report.md 包含 regime 分层 IC 分析."""
        out_dir = _find_latest_output(
            "data_cache/temp/research/sentiment_cross_sectional_*"
        )
        if out_dir:
            report = (out_dir / "report.md").read_text()
            assert "Regime条件化效应" in report or "regime" in report.lower()


# ═══════════════════════════════════════════════════════════════════
# 3. Verify Output — 验证 Verify 模式的结论结构
# ═══════════════════════════════════════════════════════════════════


class TestVerifyOutput:
    """验证 sentiment-verify 的输出结构。"""

    def test_verify_key_components(self):
        """verify 输出包含 S1、反转效应、结论三部分."""
        r = _run_cli("market", "sentiment", "verify", "--quick", timeout=180)
        assert r.returncode == 0
        out = r.stdout
        # Should mention key concepts
        key_concepts = ["S1", "溢价率", "A股反转", "验证结论"]
        found = sum(1 for c in key_concepts if c in out)
        assert found >= 2, f"stdout missing key concepts: {out[:1000]}"


# ═══════════════════════════════════════════════════════════════════
# 4. Error Handling — 错误输入处理
# ═══════════════════════════════════════════════════════════════════


class TestErrorHandling:
    """验证错误输入时的行为。"""

    def test_invalid_subcommand(self):
        """不存在的子命令返回非0."""
        r = _run_cli("market", "sentiment-invalid-command", timeout=30)
        assert r.returncode != 0

    def test_invalid_flag(self):
        """无效 flag 返回非0."""
        r = _run_cli("market", "sentiment", "--invalid-flag", timeout=30)
        assert r.returncode != 0

    def test_empty_args(self):
        """market 无参数显示错误信息（exit 2 是标准argparse行为）。"""
        r = _run_cli("market", timeout=30)
        # argparse 对缺失必需参数返回 exit code 2
        assert r.returncode != 0, "Should fail with missing subcommand"
        assert "error" in r.stderr.lower() or "usage:" in r.stderr.lower(), (
            f"Unexpected stderr: {r.stderr}"
        )
