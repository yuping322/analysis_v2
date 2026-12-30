"""Tests for the announcement_pit launchd infrastructure.

Mirror of tests/scripts/test_consensus_snapshot_launchd.py + healthcheck.
Verifies:
  1. 3 plist XML 合法 + Label / Hour / Minute / Weekday 字段正确
  2. 3 plist 与 news_sentiment / consensus_snapshot 不抢时间窗口
  3. run_announcement_pit_collect.sh 存在 + 可执行 + zsh -n 通过
  4. setup-launchd.sh install/verify 同时管 3 个 plist (不只一个)
"""

from __future__ import annotations

import runpy
import plistlib
import shutil
import subprocess
from pathlib import Path
from tests.optional_deps import requires_zsh

REPO_ROOT = Path(__file__).resolve().parents[2]
DIR = REPO_ROOT / "scripts" / "announcement_pit"
SETUP_SH = DIR / "setup-launchd.sh"
RUN_SH = DIR / "run_announcement_pit_collect.sh"

# 3 个 plist 与期望 schedule
EXPECTED = [
    ("com.example.analysis_v2.announcement-pit-0830", 8, 30),
    ("com.example.analysis_v2.announcement-pit-1100", 11, 0),
    ("com.example.analysis_v2.announcement-pit-2200", 22, 0),
]
# 错峰：news_sentiment 16:30 / consensus_snapshot collect 16:35 / healthcheck 17:00
# announcement_pit 三档全在 16:30 之前，避开所有冲突。
BUSY_HOURS = {16, 17}  # 16:xx-17:xx 被现有 cron 占据


def test_plist_files_exist():
    for label, _, _ in EXPECTED:
        p = DIR / f"{label}.plist"
        assert p.exists(), f"missing plist: {p}"


def test_plists_are_valid_xml():
    for label, _, _ in EXPECTED:
        p = DIR / f"{label}.plist"
        with p.open("rb") as f:
            data = plistlib.load(f)
        assert data["Label"] == label


def test_plist_label_and_schedule():
    for label, hour, minute in EXPECTED:
        p = DIR / f"{label}.plist"
        with p.open("rb") as f:
            data = plistlib.load(f)
        assert data["Label"] == label
        intervals = data["StartCalendarInterval"]
        assert isinstance(intervals, list) and len(intervals) >= 1
        for interval in intervals:
            assert interval["Weekday"] in (1, 2, 3, 4, 5)
            assert interval["Hour"] == hour
            assert interval["Minute"] == minute


def test_plist_runs_collect_script():
    for label, _, _ in EXPECTED:
        p = DIR / f"{label}.plist"
        renderer = REPO_ROOT / "scripts" / "launchd" / "render_plist.py"
        render = runpy.run_path(str(renderer))["render"]
        data = plistlib.loads(render(p, REPO_ROOT))
        assert Path(data["StandardOutPath"]).parent == REPO_ROOT / "logs"
        assert Path(data["StandardErrorPath"]).parent == REPO_ROOT / "logs"
        args = data["ProgramArguments"]
        # ["/bin/zsh", ".../run_announcement_pit_collect.sh", ...]
        assert args[0] == "/bin/zsh"
        assert str(args[1]).endswith("run_announcement_pit_collect.sh")
        assert args[1] == str(RUN_SH)


def test_collect_script_exists_and_executable():
    assert RUN_SH.exists(), f"missing script: {RUN_SH}"
    assert RUN_SH.stat().st_mode & 0o100, f"{RUN_SH} not executable"


@requires_zsh
def test_collect_script_zsh_syntax_ok():
    """`zsh -n` checks syntax without running; mirrors consensus_snapshots tests."""
    # macOS ships zsh as /bin/zsh; on Linux CI use shutil.which.
    zsh = shutil.which("zsh") or "/bin/zsh"
    result = subprocess.run(
        [zsh, "-n", str(RUN_SH)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"zsh syntax error: {result.stderr}"


def test_collect_script_no_phase_arg():
    """Phase removed: collector already records first_seen_at timestamp."""
    text = RUN_SH.read_text()
    assert "--phase" not in text, (
        "shell script removed --phase (collector does not accept it); "
        "first_seen_at/started_at already encode timestamp"
    )


def test_no_plist_collides_with_news_sentiment_or_consensus():
    """3 档必须避开 news_sentiment (16:30) / consensus_snapshot (16:35 + 17:00)."""
    for label, hour, minute in EXPECTED:
        assert hour not in BUSY_HOURS, (
            f"{label} fires at {hour}:{minute:02d}, collides with "
            f"news_sentiment 16:30 / consensus_snapshot 16:35+17:00"
        )


def test_setup_launchd_handles_all_three_plists():
    text = SETUP_SH.read_text()
    for label, _, _ in EXPECTED:
        assert label in text, f"setup-launchd.sh missing reference to {label}"
    assert "PLIST_FILES" in text


@requires_zsh
def test_setup_launchd_zsh_syntax_ok():
    zsh = shutil.which("zsh") or "/bin/zsh"
    result = subprocess.run(
        [zsh, "-n", str(SETUP_SH)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"zsh syntax error: {result.stderr}"


def test_setup_launchd_usage_lists_three_commands():
    text = SETUP_SH.read_text()
    for cmd in ("install", "verify", "remove", "logs"):
        assert cmd in text, f"setup-launchd.sh missing command: {cmd}"
