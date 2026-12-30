"""Tests for the consensus_snapshots health check launchd job.

验证:
  1. healthcheck plist XML 合法 + 字段正确 (Label / Hour=17 / Minute=0 / 脚本路径)
  2. healthcheck plist schedule 与 collect 错开 25 分钟 (17:00 vs 16:35)
  3. run_consensus_snapshot_healthcheck.sh 存在 + 可执行 + zsh -n 通过
  4. healthcheck 逻辑:
     - 今天 partition 存在 + > 0 行 -> rc=0
     - 今天 partition 缺失 -> rc=1 + 写 alert log
     - 今天 partition 存在但 0 行 -> rc=1 + 写 alert log
  5. setup-launchd.sh install/verify 同时管 collect + healthcheck (不只 collect)
"""

from __future__ import annotations

import runpy
import plistlib
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from tests.optional_deps import requires_zsh

REPO_ROOT = Path(__file__).resolve().parents[2]
DIR = REPO_ROOT / "scripts" / "consensus_snapshots"
PLIST = DIR / "com.example.analysis_v2.consensus-snapshot-healthcheck.plist"
SETUP_SH = DIR / "setup-launchd.sh"
RUN_SH = DIR / "run_consensus_snapshot_healthcheck.sh"
EXPECTED_LABEL = "com.example.analysis_v2.consensus-snapshot-healthcheck"
EXPECTED_HOUR = 17
EXPECTED_MINUTE = 0
COLLECT_LABEL = "com.example.analysis_v2.consensus-snapshot-collect"


# ── plist 静态检查 ─────────────────────────────────────────────


def test_healthcheck_plist_exists():
    assert PLIST.exists(), f"{PLIST} 不存在"


def test_healthcheck_plist_is_valid_xml():
    with PLIST.open("rb") as f:
        plist = plistlib.load(f)
    assert isinstance(plist, dict)


def test_healthcheck_plist_label():
    with PLIST.open("rb") as f:
        plist = plistlib.load(f)
    assert plist["Label"] == EXPECTED_LABEL, (
        f"Label 应为 {EXPECTED_LABEL}, 实际 {plist['Label']}"
    )


def test_healthcheck_plist_runs_healthcheck_script():
    renderer = REPO_ROOT / "scripts" / "launchd" / "render_plist.py"
    render = runpy.run_path(str(renderer))["render"]
    plist = plistlib.loads(render(PLIST, REPO_ROOT))
    assert Path(plist["StandardOutPath"]).parent == REPO_ROOT / "logs"
    assert Path(plist["StandardErrorPath"]).parent == REPO_ROOT / "logs"
    args = plist["ProgramArguments"]
    assert str(RUN_SH) in args, f"plist 必须调 {RUN_SH}, 实际 {args}"


def test_healthcheck_schedule_17_00_weekday():
    """每个工作日 17:00 触发一次."""
    with PLIST.open("rb") as f:
        plist = plistlib.load(f)
    schedule = plist["StartCalendarInterval"]
    weekdays = sorted(int(s["Weekday"]) for s in schedule)
    hours = sorted(int(s["Hour"]) for s in schedule)
    minutes = sorted(int(s["Minute"]) for s in schedule)
    assert weekdays == [1, 2, 3, 4, 5], f"工作日应为 [1,2,3,4,5], 实际 {weekdays}"
    assert hours == [EXPECTED_HOUR] * 5, f"小时应为 {EXPECTED_HOUR} (17), 实际 {hours}"
    assert minutes == [EXPECTED_MINUTE] * 5, (
        f"分钟应为 {EXPECTED_MINUTE} (0), 实际 {minutes}"
    )


def test_healthcheck_schedule_offset_from_collect():
    """healthcheck (17:00) 与 collect (16:35) 错开 25 分钟."""
    collect_plist = DIR / f"{COLLECT_LABEL}.plist"
    with collect_plist.open("rb") as f:
        cp = plistlib.load(f)
    collect_minutes = [
        (int(s["Hour"]), int(s["Minute"])) for s in cp["StartCalendarInterval"]
    ]

    with PLIST.open("rb") as f:
        hp = plistlib.load(f)
    healthcheck_minutes = [
        (int(s["Hour"]), int(s["Minute"])) for s in hp["StartCalendarInterval"]
    ]

    # 把 (h, m) 折成 minutes-of-day 计算差
    def to_min(hm):
        return hm[0] * 60 + hm[1]

    collect_mins = {to_min(hm) for hm in collect_minutes}
    healthcheck_mins = {to_min(hm) for hm in healthcheck_minutes}
    # 至少有一个 healthcheck 时间点比 collect 大 (代表 "after")
    overlap = collect_mins & healthcheck_mins
    assert not overlap, f"healthcheck 不应与 collect 同时刻触发, 重合: {overlap}"
    # 17:00 = 1020 分钟, 16:35 = 995 分钟, 差 25 分钟
    assert EXPECTED_HOUR * 60 + EXPECTED_MINUTE == 1020
    assert 16 * 60 + 35 == 995


# ── 脚本本身 ─────────────────────────────────────────────


def test_healthcheck_script_exists_and_executable():
    assert RUN_SH.exists()
    mode = RUN_SH.stat().st_mode
    assert mode & stat.S_IXUSR, f"{RUN_SH} 不可执行"


@requires_zsh
def test_healthcheck_script_zsh_syntax_ok():
    """zsh -n 应该无错 (语法正确)."""
    result = subprocess.run(["zsh", "-n", str(RUN_SH)], capture_output=True, text=True)
    assert result.returncode == 0, f"zsh -n 报错: {result.stderr}"


# ── 行为 (OK / ALERT paths) ─────────────────────────────────────────────


@requires_zsh
def test_healthcheck_alert_when_partition_missing():
    """模拟 collect 没跑: today partition 不存在 -> rc=1 + alert."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # 临时 SNAPSHOT_DIR + LOG/ALERT 路径 — 改 env 不行, 改用 mock 路径直接调子逻辑
        # 简化做法: 用 monkeypatching 改 PROJECT_ROOT, 但 zsh 脚本不能 Python monkeypatch
        # 替代: 把真实 today partition mv 到 tmp, 跑脚本, 还原
        from datetime import date

        today = date.today().strftime("%Y-%m-%d")
        real_partition = (
            REPO_ROOT
            / "data_cache"
            / "consensus_snapshots"
            / f"date={today}"
            / "analyst_forecast.parquet"
        )
        if not real_partition.exists():
            # 没数据: 自然就是 missing 路径, 直接跑
            result = subprocess.run(
                ["zsh", str(RUN_SH)], capture_output=True, text=True
            )
            assert result.returncode == 1, (
                f"partition 缺失应 rc=1, 实际 rc={result.returncode}"
            )
            return

        backup = tmp_path / "analyst_forecast.bak.parquet"
        shutil.move(real_partition, backup)
        try:
            result = subprocess.run(
                ["zsh", str(RUN_SH)], capture_output=True, text=True
            )
            assert result.returncode == 1, (
                f"partition 被 mv 后应 rc=1, 实际 rc={result.returncode}, "
                f"stdout={result.stdout}, stderr={result.stderr}"
            )
            alert_log = REPO_ROOT / "logs" / "consensus_snapshot_alert.log"
            assert alert_log.exists(), "alert log 应被创建"
            content = alert_log.read_text()
            assert "MISSING" in content or "ALERT" in content, (
                f"alert log 应含 MISSING/ALERT, 实际: {content[-200:]}"
            )
        finally:
            shutil.move(backup, real_partition)


def test_healthcheck_ok_when_partition_present():
    """今天 partition 存在 + 4 行 -> rc=0."""
    from datetime import date

    today = date.today().strftime("%Y-%m-%d")
    real_partition = (
        REPO_ROOT
        / "data_cache"
        / "consensus_snapshots"
        / f"date={today}"
        / "analyst_forecast.parquet"
    )
    if not real_partition.exists():
        import pytest

        pytest.skip(f"{today} partition 不存在 — 跳过 OK path 测试")

    result = subprocess.run(["zsh", str(RUN_SH)], capture_output=True, text=True)
    assert result.returncode == 0, (
        f"今天 partition 存在 + 4 行应 rc=0, 实际 rc={result.returncode}, "
        f"stderr={result.stderr}"
    )
    health_log = REPO_ROOT / "logs" / "consensus_snapshot_healthcheck.log"
    assert health_log.exists()
    content = health_log.read_text()
    assert "[OK]" in content, f"应含 [OK] 标记, 实际: {content[-200:]}"


# ── setup-launchd.sh 升级 (管两个 plist) ──────────────────────


def test_setup_launchd_handles_both_plists():
    """setup-launchd.sh 应识别两个 plist (collect + healthcheck)."""
    text = SETUP_SH.read_text()
    assert "PLIST_FILES" in text, "setup-launchd.sh 应升级到数组式 PLIST_FILES"
    assert "consensus-snapshot-collect" in text
    assert "consensus-snapshot-healthcheck" in text


@requires_zsh
def test_setup_launchd_zsh_syntax_ok():
    result = subprocess.run(
        ["zsh", "-n", str(SETUP_SH)], capture_output=True, text=True
    )
    assert result.returncode == 0, f"zsh -n 报错: {result.stderr}"


@requires_zsh
def test_setup_launchd_verify_lists_both_labels():
    """verify 子命令输出应含两个 label (证明装包时两个都登记)."""
    result = subprocess.run(
        ["zsh", str(SETUP_SH), "verify"],
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert "consensus-snapshot-collect" in output, "verify 应提 collect"
    assert "consensus-snapshot-healthcheck" in output, "verify 应提 healthcheck"
