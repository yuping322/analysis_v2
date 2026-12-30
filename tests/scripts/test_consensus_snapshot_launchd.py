"""Tests for the consensus_snapshots launchd wiring (D3).

验证:
  1. plist XML 合法 + 字段正确 (Label / Hour / Minute / 脚本路径)
  2. setup-launchd.sh install/verify/remove/logs 子命令存在 (zsh -n 通过)
  3. run_consensus_snapshot_collect.sh 存在 + 可执行
  4. plist schedule 与 news_sentiment 错开 5 分钟 (16:35 vs 16:30)
"""

from __future__ import annotations

import plistlib
import stat
import subprocess
import runpy
from pathlib import Path
from tests.optional_deps import requires_zsh

REPO_ROOT = Path(__file__).resolve().parents[2]
DIR = REPO_ROOT / "scripts" / "consensus_snapshots"
PLIST = DIR / "com.example.analysis_v2.consensus-snapshot-collect.plist"
SETUP_SH = DIR / "setup-launchd.sh"
RUN_SH = DIR / "run_consensus_snapshot_collect.sh"
EXPECTED_LABEL = "com.example.analysis_v2.consensus-snapshot-collect"
EXPECTED_HOUR = 16
EXPECTED_MINUTE = 35


def test_files_exist():
    assert PLIST.exists(), f"missing {PLIST}"
    assert SETUP_SH.exists(), f"missing {SETUP_SH}"
    assert RUN_SH.exists(), f"missing {RUN_SH}"


def test_run_script_is_executable():
    mode = RUN_SH.stat().st_mode
    assert mode & stat.S_IXUSR, f"run script not executable: {RUN_SH}"


def test_setup_sh_is_executable():
    mode = SETUP_SH.stat().st_mode
    assert mode & stat.S_IXUSR, f"setup script not executable: {SETUP_SH}"


def test_plist_parses_and_has_expected_label():
    with PLIST.open("rb") as f:
        cfg = plistlib.load(f)
    assert cfg["Label"] == EXPECTED_LABEL, f"plist Label = {cfg['Label']!r}"


def test_plist_schedule_is_workdays_at_1635():
    with PLIST.open("rb") as f:
        cfg = plistlib.load(f)
    intervals = cfg["StartCalendarInterval"]
    assert isinstance(intervals, list), f"intervals type = {type(intervals).__name__}"
    n = len(intervals)
    assert n == 5, f"expected 5 weekday entries, got {n}"
    weekdays = sorted(int(x["Weekday"]) for x in intervals)
    assert weekdays == [1, 2, 3, 4, 5], f"weekdays = {weekdays}"
    for itv in intervals:
        assert int(itv["Hour"]) == EXPECTED_HOUR
        assert int(itv["Minute"]) == EXPECTED_MINUTE


def test_plist_runs_consensus_run_script():
    with PLIST.open("rb") as f:
        cfg = plistlib.load(f)
    args = cfg["ProgramArguments"]
    assert args[0] == "/bin/zsh", f"expected /bin/zsh, got {args[0]!r}"
    assert args[1].endswith(
        "/scripts/consensus_snapshots/run_consensus_snapshot_collect.sh"
    ), f"ProgramArguments[1] = {args[1]!r}"


def test_plist_staggered_from_news_sentiment():
    """16:35 必须晚于 news_sentiment 的 16:30, 避免 akshare 同时打。"""
    news_plist = (
        REPO_ROOT
        / "scripts"
        / "news_sentiment"
        / "com.example.analysis_v2.news-sentiment-collect.plist"
    )
    with news_plist.open("rb") as f:
        news_cfg = plistlib.load(f)
    news_minute = int(news_cfg["StartCalendarInterval"][0]["Minute"])
    with PLIST.open("rb") as f:
        cons_cfg = plistlib.load(f)
    cons_minute = int(cons_cfg["StartCalendarInterval"][0]["Minute"])
    assert cons_minute > news_minute, (
        f"consensus minute={cons_minute} must be > news minute={news_minute}"
    )


def test_setup_sh_has_all_subcommands():
    """setup-launchd.sh 必须支持 install/verify/remove/logs 四个子命令。"""
    src = SETUP_SH.read_text(encoding="utf-8")
    for sub in ("install", "verify", "remove", "logs"):
        assert f"do_{sub}()" in src, f"setup-launchd.sh missing do_{sub}()"


@requires_zsh
def test_setup_sh_parses():
    """zsh -n 语法检查 (只解析不执行, 不会动 plist)。"""
    # setup-launchd.sh is repo-controlled, not user input; using absolute path
    # to satisfy S607 and explicit check=False to satisfy S603.
    result = subprocess.run(  # noqa: S603
        ["/bin/zsh", "-n", str(SETUP_SH)],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, f"setup-launchd.sh syntax error: {result.stderr}"


def test_run_sh_calls_cron_consensus_snapshots():
    src = RUN_SH.read_text(encoding="utf-8")
    assert "cron_consensus_snapshots.py" in src, (
        "run script must invoke scripts/research_eval/cron_consensus_snapshots.py"
    )


def test_setup_sh_uses_launchctl_print_not_list_grep():
    """macOS launchctl list 会截断 > 52 字符的 label, verify 必须用 launchctl print。

    本 label = com.example.analysis_v2.consensus-snapshot-collect = 53 字符,
    launchctl list 输出截断到 com.example.analysis_v2.consensus-snapshot-c,
    所以 grep -q "${LABEL}" 永远 no match, verify 假阴性。
    """
    src = SETUP_SH.read_text(encoding="utf-8")
    assert "launchctl print" in src, (
        "setup-launchd.sh verify must use launchctl print (not launchctl list | grep), "
        "macOS launchctl list 截断 > 52 字符 label"
    )
    # 反向断言: verify 不应再用 list | grep 判 loaded
    assert 'grep -q "${LABEL}"' not in src, (
        "verify 不能用 launchctl list | grep -q ${LABEL} 判 loaded (会被截断)"
    )


def test_setup_sh_project_root_is_two_levels_up():
    """SCRIPT_DIR = scripts/consensus_snapshots -> :h:h 退两级得到 analysis_v2 root。

    之前 bug: 用 h:h:h 退三级得到 /Users/fengzhi/Downloads/git2 (少了 /analysis_v2),
    导致 LOG_DIR = $PROJECT_ROOT/logs = /git2/logs/, 与 plist 期望的 /git2/analysis_v2/logs/ 不一致。
    """
    src = SETUP_SH.read_text(encoding="utf-8")
    # 必须出现 :h:h 但不能出现 :h:h:h
    assert "${SCRIPT_DIR:h:h}" in src, (
        "PROJECT_ROOT 应取 ${SCRIPT_DIR:h:h} (2 级), 不是 :h:h:h (3 级)"
    )
    assert "${SCRIPT_DIR:h:h:h}" not in src, (
        "PROJECT_ROOT 用了 :h:h:h (3 级), 会退到 /git2 而非 /git2/analysis_v2"
    )


def test_setup_sh_log_dir_matches_plist_standard_out_path():
    """plist 的 StandardOutPath = $PROJECT_ROOT/logs/<name>.out, LOG_DIR 必须一致。

    防止 setup 脚本创建 $PROJECT_ROOT/logs 而 plist 写到 $PROJECT_ROOT/analysis_v2/logs/
    这类漂移 (之前 bug)。
    """
    # 取 plist 里的 StandardOutPath
    renderer = REPO_ROOT / "scripts" / "launchd" / "render_plist.py"
    render = runpy.run_path(str(renderer))["render"]
    cfg = plistlib.loads(render(PLIST, REPO_ROOT))
    assert cfg["ProgramArguments"][1] == str(RUN_SH)
    out_path = Path(cfg["StandardOutPath"])
    expected_log_dir = out_path.parent  # .../analysis_v2/logs
    # setup 脚本里 LOG_DIR 变量定义必须指向同一目录
    src = SETUP_SH.read_text(encoding="utf-8")
    # 简单语法: PROJECT_ROOT 应等于 expected_log_dir.parent
    expected_project_root = expected_log_dir.parent
    assert expected_project_root == REPO_ROOT, (
        f"plist StandardOutPath 不在 analysis_v2/logs 下: {out_path}"
    )
    # setup 脚本里 hardcoded LOG_DIR / 拼接方式不能脱离 PROJECT_ROOT
    assert "LOG_DIR=" in src, "setup-launchd.sh 缺 LOG_DIR 定义"


def test_setup_sh_color_prints_do_not_use_raw_flag():
    """zsh `print -r -- "..."` 是 raw 模式 (不解析 \\033), 颜色会打印字面 \\033。

    必须用 `print -- "..."` (无 -r) 才能让 ESC 被解析为 ANSI 颜色码。
    """
    src = SETUP_SH.read_text(encoding="utf-8")
    # 找所有 _red/_green/_yellow 函数体
    bad_lines = []
    for fn in ("_red", "_green", "_yellow"):
        marker = f"{fn}()"
        idx = src.find(marker)
        if idx < 0:
            continue
        # 取该函数体的第一行 (在 { ... } 之间)
        brace = src.find("{", idx)
        end = src.find("}", brace)
        body = src[brace:end]
        if "print -r" in body:
            bad_lines.append(f"{fn}() 用 print -r (raw), 颜色失效")
    assert not bad_lines, (
        f"setup-launchd.sh 颜色函数 bug: {bad_lines}; zsh print -r 不解析 \\033"
    )
