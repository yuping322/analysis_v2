"""`data sync` 的输入校验——非法参数必须报错，不能静默"成功"。

实测背景：`--start 2026-08-12 --end 2026-08-10`（结束早于开始）此前会一路
跑完并打印 `Sync complete: 1 ok, 0 fail`、退出码 0。用户以为同步成功了，
实际那个区间是空的、一行都不会写。这是本仓库反复出现的静默成功。
"""

from __future__ import annotations

import argparse

import pytest

from analysis_v2.cli_commands.data import _cmd_sync_internal


def _args(**kw) -> argparse.Namespace:
    base = {
        "plan": "daily",
        "tables": "bond_yield",
        "symbols": None,
        "start": None,
        "end": None,
        "workers": None,
        "dry_run": False,
        "background": False,
        "timeout": 7200,
        "force": False,
        "source": "akshare",
    }
    base.update(kw)
    return argparse.Namespace(**base)


def test_end_before_start_is_rejected(capsys):
    rc = _cmd_sync_internal(_args(start="2026-08-12", end="2026-08-10"))

    assert rc == 1, "非法区间必须以非零退出码结束"
    out = capsys.readouterr().out
    assert "晚于" in out
    assert "2026-08-12" in out, "报错要带上实际的 start"
    assert "2026-08-10" in out, "报错要带上实际的 end"


def test_same_start_and_end_is_allowed(capsys):
    """单日同步是合法用法，不能被上面的校验误伤（用 dry-run 不联网）。"""
    rc = _cmd_sync_internal(_args(start="2026-08-10", end="2026-08-10", dry_run=True))

    assert rc == 0
    assert "晚于" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("start", "end"), [(None, "2026-08-10"), ("2026-08-10", None), (None, None)]
)
def test_missing_bound_skips_the_check(start, end, capsys):
    """只给一端或都不给时，交给下游按 SyncSpec 推导，这里不该拦。"""
    rc = _cmd_sync_internal(_args(start=start, end=end, dry_run=True))

    assert rc == 0
    assert "晚于" not in capsys.readouterr().out
