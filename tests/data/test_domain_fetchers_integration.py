"""TushareSource/AKShareSinaSource 的 fetch() 到各域 _tushare_*.py /
_akshare_*.py 里 FETCHERS 字典的分发集成——离线，不需要凭证。

P4 salvage 时发现 5 个 agent 各自的域文件都写好了 FETCHERS 字典，但没有
一个把它们接进 `TushareSource.fetch()` / `AKShareSinaSource.fetch()`
（各域测试只单独调 FETCHERS 里的函数，从没走过真正的入口）。这里锁定
两件事：1）合并后的 _DOMAIN_FETCHERS 覆盖所有域文件声明的表；2）fetch()
对一张只存在于域 FETCHERS、不在 market 分支里的表，确实会路由过去，
不是回落到"不支持表"的 ValueError。

见 docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
"""

from __future__ import annotations

import pytest

from analysis_v2.data.sources.akshare import AKShareSinaSource
from analysis_v2.data.sources.akshare import _DOMAIN_FETCHERS as AK_DOMAIN_FETCHERS
from analysis_v2.data.sources.tushare import TushareSource
from analysis_v2.data.sources.tushare import _DOMAIN_FETCHERS as TS_DOMAIN_FETCHERS


def test_tushare_domain_fetchers_nonempty_and_covers_known_table():
    assert len(TS_DOMAIN_FETCHERS) >= 60
    assert "ah_premium" not in TS_DOMAIN_FETCHERS  # 未实现，见 P4 执行记录
    assert "dividend" in TS_DOMAIN_FETCHERS
    assert "concept_list" in TS_DOMAIN_FETCHERS


def test_akshare_domain_fetchers_nonempty_and_covers_known_table():
    assert len(AK_DOMAIN_FETCHERS) >= 30
    assert "dividend" in AK_DOMAIN_FETCHERS
    assert "dragon_tiger" in AK_DOMAIN_FETCHERS


def test_tushare_fetch_routes_domain_table_to_correct_fetcher(monkeypatch):
    """一张不在 market 分支里、只存在于域 FETCHERS 的表，fetch() 必须真的
    路由过去，不是掉进"不支持表"的 ValueError。"""
    calls = []

    def _fake_fetcher(source, pro, start, end, symbols, adjust):
        calls.append((source, pro, start, end, symbols, adjust))
        import pandas as pd

        return pd.DataFrame({"symbol": ["000001.SZ"]})

    monkeypatch.setitem(TS_DOMAIN_FETCHERS, "concept_list", _fake_fetcher)
    src = TushareSource(token="fake-token")  # noqa: S106
    monkeypatch.setattr(src, "_ensure_pro", lambda: "fake-pro")

    out = src.fetch("concept_list", "2026-08-01", "2026-08-03", ["000001.SZ"])

    assert len(calls) == 1
    assert calls[0] == (
        src,
        "fake-pro",
        "2026-08-01",
        "2026-08-03",
        ["000001.SZ"],
        None,
    )
    assert list(out["symbol"]) == ["000001.SZ"]


def test_akshare_fetch_routes_domain_table_to_correct_fetcher(monkeypatch):
    calls = []

    def _fake_fetcher(source, start, end, symbols, adjust):
        calls.append((source, start, end, symbols, adjust))
        import pandas as pd

        return pd.DataFrame({"symbol": ["000001.SZ"]})

    monkeypatch.setitem(AK_DOMAIN_FETCHERS, "dividend", _fake_fetcher)
    src = AKShareSinaSource()

    out = src.fetch("dividend", "2026-08-01", "2026-08-03", ["000001.SZ"])

    assert len(calls) == 1
    assert calls[0] == (src, "2026-08-01", "2026-08-03", ["000001.SZ"], None)
    assert list(out["symbol"]) == ["000001.SZ"]


def test_tushare_fetch_still_raises_for_truly_unsupported_table(monkeypatch):
    src = TushareSource(token="fake-token")  # noqa: S106
    monkeypatch.setattr(src, "_ensure_pro", lambda: "fake-pro")
    with pytest.raises(ValueError, match="不支持表"):
        src.fetch("this_table_does_not_exist_anywhere", None, None, None)


def test_akshare_fetch_still_raises_for_truly_unsupported_table():
    src = AKShareSinaSource()
    with pytest.raises(ValueError, match="不支持表"):
        src.fetch("this_table_does_not_exist_anywhere", None, None, None)
