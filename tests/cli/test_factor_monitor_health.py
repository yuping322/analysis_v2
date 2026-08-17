"""`factor monitor` 不能对着一份坏缓存说 "look healthy"。

实测（2026-08-14，仓库里当时那份 `data_cache/factors/`）：

    $ analysis-v2 factor monitor --start 2025-01-01 --end 2025-06-17
    All 25 cached factors look healthy
    rc=0

而那份缓存的真实状态是：每个因子 **4/1992 只有值**（覆盖率 0.2%），且取值在
120 个交易日里基本冻结（`ema_*` 系列相邻日完全不变的比例 100%）。

原因是分母取错了。`FactorCache.get()` 返回的是 date × symbol 透视面板，
全 NaN 的 symbol 根本进不了面板——所以 `panel.isna().sum() / panel.size`
算出来是 **0.0**，检查永远通过。诚实的分母是缓存文件里的 symbol universe
（`FactorCache.symbol_universe()`，本次一并加的）。

另外原来完全没有"值随时间变不变"这一项，而冻结恰恰是陈旧缓存/计算没真跑的
典型征兆——纯 NaN 比例检查一条都发现不了。

本文件不读 data_cache，全部用构造面板。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.cli_commands.factor._cache_cmds import panel_health_issues

_DATES = pd.to_datetime([f"2025-01-{d:02d}" for d in range(1, 11)])


def _healthy_panel(n_symbols: int = 100) -> pd.DataFrame:
    """覆盖全 universe、逐日变化的正常面板。"""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.normal(size=(len(_DATES), n_symbols)),
        index=_DATES,
        columns=[f"{i:06d}.SZ" for i in range(n_symbols)],
    )


def test_healthy_panel_has_no_issues():
    """正常面板必须放行——护栏不能反过来把好数据判成坏的。"""
    assert panel_health_issues("f", _healthy_panel(100), 100) == []


def test_tiny_symbol_coverage_is_caught():
    """事故现场那种 4/1992：面板本身很"密"，但覆盖率 0.2%。"""
    panel = _healthy_panel(4)

    issues = panel_health_issues("mom20", panel, 1992)

    assert issues, "0.2% 覆盖率被判成健康了"
    assert "4/1992" in issues[0]
    assert "0.2%" in issues[0]


def test_coverage_uses_universe_not_panel_width():
    """同一个面板，universe 变大就该报——证明分母真的取自 universe。"""
    panel = _healthy_panel(4)

    assert panel_health_issues("f", panel, 4) == [], "universe=4 时它就是全覆盖"
    assert panel_health_issues("f", panel, 1992), "universe=1992 时必须报"


def test_frozen_values_are_caught():
    """取值在所有日期完全不变 —— 覆盖率和 NaN 都完美，只有时序检查能抓到。"""
    row = np.arange(100, dtype=float)
    panel = pd.DataFrame(
        np.tile(row, (len(_DATES), 1)),
        index=_DATES,
        columns=[f"{i:06d}.SZ" for i in range(100)],
    )

    # 先确认它骗得过前两项检查
    assert panel.shape[1] == 100
    assert panel.notna().all().all(), "构造的面板不该有 NaN"

    issues = panel_health_issues("ema_20", panel, 100)

    assert issues, "100% 冻结的面板被判成健康了"
    assert "取值完全不变" in issues[0]


def test_empty_panel_is_caught():
    assert panel_health_issues("f", pd.DataFrame(), 100) == ["  f: empty panel"]


def test_all_nan_panel_is_caught():
    """列都在、值全 NaN：覆盖率过关，靠 NaN 比例抓。"""
    panel = pd.DataFrame(
        np.nan, index=_DATES, columns=[f"{i:06d}.SZ" for i in range(100)]
    )

    issues = panel_health_issues("f", panel, 100)

    assert issues
    assert "NaN" in issues[0]


def test_symbol_universe_counts_all_nan_symbols(tmp_path):
    """`symbol_universe` 必须把全 NaN 的 symbol 也算进去——它就是为了当分母。"""
    from analysis_v2.core import FactorCache

    # FactorCache(cache_dir=X) 到磁盘上是 X/factors/<年>/<日期>/
    d = tmp_path / "factors" / "2025" / "2025-01-02"
    d.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ", "000003.SZ"],
            "date": ["2025-01-02"] * 3,
            "f1": [1.0, np.nan, np.nan],  # 只有 1 只有值
        }
    ).to_parquet(d / "factors_technical.parquet")

    universe = FactorCache(cache_dir=str(tmp_path)).symbol_universe(
        "2025-01-01", "2025-01-31"
    )

    assert universe == {"000001.SZ", "000002.SZ", "000003.SZ"}, (
        f"全 NaN 的 symbol 被漏掉了，分母又会偏小：{universe}"
    )


def test_no_cached_factors_is_not_reported_as_healthy(tmp_path, monkeypatch, capsys):
    """一个因子都没检查过 ≠ 健康。

    原来空集会打印 `All 0 cached factors look healthy` 并 return 0——空集上的
    全称命题恒真，输出和退出码跟"检查过了都没问题"完全一样。

    真实触发路径（2026-08-14）：小样本批算被 small-universe guard 重定向成
    `_partial_*.parquet`，而 `list_available()` 只认正式的 `factors_*.parquet`，
    于是刚算完 243 个交易日 × 66 个因子，monitor 说 "All 0 ... healthy"。
    """
    import argparse

    from analysis_v2.cli_commands.factor import _cache_cmds

    cache_root = tmp_path / "factors"
    (cache_root / "2025" / "2025-06-16").mkdir(parents=True)
    # 只有 _partial_，没有正式文件——正是 guard 重定向后的样子
    (
        cache_root / "2025" / "2025-06-16" / "_partial_factors_technical_1.parquet"
    ).write_bytes(b"")

    monkeypatch.setattr(_cache_cmds, "FACTOR_CACHE_DIR", str(cache_root), raising=False)
    monkeypatch.setattr(
        "analysis_v2.core.config.FACTOR_CACHE_DIR", str(cache_root), raising=False
    )

    class _EmptyCache:
        def list_available(self, *_a, **_kw):
            return []

        def symbol_universe(self, *_a, **_kw):
            return set()

    monkeypatch.setattr(
        _cache_cmds, "_get_cache", lambda s, e: (_EmptyCache(), s or "x", e or "y")
    )

    rc = _cache_cmds._cmd_monitor(
        argparse.Namespace(start="2025-01-01", end="2025-12-31")
    )

    out = capsys.readouterr().out
    assert rc == 1, "什么都没检查却返回了成功"
    assert "healthy" not in out.lower(), f"空集仍被说成健康：{out}"
    assert "无可检查" in out
    assert "_partial_" in out, "没提示 partial 文件的存在，用户会以为真的没数据"
