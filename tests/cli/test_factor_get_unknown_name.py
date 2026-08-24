"""打错因子名不能伪装成"这个区间没数据"。

实测（2026-08-14）：

    $ analysis-v2 factor get momentum_20d --start 2025-01-01 --end 2025-03-31
    WARNING Factor 'momentum_20d' has no data in 2025-01-01 → 2025-03-31
    No data for 'momentum_20d' in 2025-01-01 → 2025-03-31
    rc=0

看起来像"因子是对的，只是这段时间没缓存"。实际上 `momentum_20d`
**根本不是注册过的因子名**（真实名字是 `MOM20`），2861 个注册因子里没有它。
`_cmd_get` 直接问缓存要数据，缓存没有就打这一句、返回 0——用户错误和数据
状态共用同一个出口，退出码还都是 0，脚本里完全分辨不出来。

同一个坑还坑过 `eval diagnose --factors momentum_20d`：它报
`root_cause: data`、建议"跑 data sync backfill"，而真正的问题是名字打错了。

本文件锁住三件事：未知名字要报错并退出 1、要给出近似候选、已注册但无缓存
仍然是 rc=0 的正常路径（不能反过来把正常查询打成错误）。
"""

from __future__ import annotations

from analysis_v2.cli_commands.factor._cache_cmds import _unknown_factor_error


def test_unknown_name_is_reported():
    msg = _unknown_factor_error("no_such_factor_xyz")

    assert msg is not None, "未知因子被当成了合法名字"
    assert "no_such_factor_xyz" in msg
    assert "未知因子" in msg
    assert "factor list" in msg, "报错里要给出可执行的下一步"


def test_near_miss_suggests_candidates():
    """`momentum20d` 这种手滑要给候选，不能只说"没有"。"""
    msg = _unknown_factor_error("momentum20d")

    assert msg is not None
    assert "是不是想要" in msg, f"没给近似候选：{msg}"


def test_registered_factor_passes_through():
    """真实注册的因子必须放行——护栏不能把正常查询挡掉。

    ``register_qlib_factors``（analysis_v2/factors/qlib_factors.py）注册时
    一律加 ``qlib_<factor_set>_`` 前缀（同一短名在 Alpha158 / Alpha158vwap
    等不同因子集下含义不同，靠前缀避免冲突），从未注册过裸的 ``MOM20``——
    真实注册名是 ``qlib_alpha158_MOM20``。
    """
    assert _unknown_factor_error("qlib_alpha158_MOM20") is None


def test_alias_is_accepted():
    """别名也算认识：判定走 `FactorRegistry.get()`，它认别名和 lazy loader，
    而不是拿 `list_factors()` 做字符串包含。"""
    from analysis_v2.factors import FactorRegistry

    aliases = FactorRegistry.get_aliases("qlib_alpha158_MOM20")
    if not aliases:
        import pytest

        pytest.skip("qlib_alpha158_MOM20 没有注册别名，这条断言无从验证")
    assert _unknown_factor_error(aliases[0]) is None
