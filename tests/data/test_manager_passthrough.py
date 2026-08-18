"""回归：`manager` 必须真正透传到需要它的 fetcher。

32 个 fetcher 的签名里写了 `manager`，但 `DownloadSource.fetch()` 协议里
一直没有这个参数，engine.py 也没传——于是它们永远收到默认值 None。
后果最明显的是 `concept_member`：它在 symbols 为空时本该从已落盘的
`concept_list` 读出概念代码再逐个请求成分股，拿不到 manager 就直接返回
空表，`data sync` 每次静默写 0 行。

这里不联网：用假 pro / 假 manager 断言参数确实传到了底。
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

from analysis_v2.data.sources import _accepts_manager
from analysis_v2.data.sources.akshare import _DOMAIN_FETCHERS as AK_FETCHERS
from analysis_v2.data.sources.akshare import AKShareSinaSource
from analysis_v2.data.sources.tushare import _DOMAIN_FETCHERS as TS_FETCHERS
from analysis_v2.data.sources.tushare import TushareSource


class _FakeManager:
    """只提供 concept_member 需要的 read('concept_list')。"""

    def __init__(self) -> None:
        self.reads: list[str] = []

    def read(self, table: str, **_kw):
        self.reads.append(table)
        if table == "concept_list":
            return pd.DataFrame({"concept_code": ["885800", "885801"]})
        return pd.DataFrame()


class _FakePro:
    def __init__(self) -> None:
        self.member_calls: list[str] = []

    def ths_member(self, **kwargs):
        code = kwargs.get("ts_code", "")
        self.member_calls.append(code)
        return pd.DataFrame(
            {"ts_code": [code], "con_code": ["000001.SZ"], "in_date": ["20240101"]}
        )


def test_fetch_protocol_accepts_manager():
    """协议本身必须带 manager，否则 engine 传参会 TypeError。"""
    from analysis_v2.data_download.source import DownloadSource

    assert "manager" in inspect.signature(DownloadSource.fetch).parameters
    for cls in (TushareSource, AKShareSinaSource):
        assert "manager" in inspect.signature(cls.fetch).parameters, cls.__name__


def test_engine_passes_manager_to_source(monkeypatch):
    """engine.py 必须把 manager 传给 source.fetch()。"""
    from analysis_v2.data_download import engine

    seen = {}

    class _Src:
        name = "fake"

        def fetch(self, table, start, end, symbols, adjust=None, manager=None):
            seen["manager"] = manager
            return pd.DataFrame({"a": [1]})

    class _TD:
        name = "t"
        source = "remote"

    class _Ctx:
        start = end = None
        symbols = None

    sentinel = object()
    engine.fetch_table(_TD(), _Src(), sentinel, _Ctx())
    assert seen["manager"] is sentinel, "engine 没有把 manager 传给 source.fetch()"


def test_engine_still_works_with_pre_manager_sources():
    """向后兼容：manager 是后加的可选参数，签名里没有它的老 Source
    （含大量测试假 Source）必须照旧工作，不能被硬塞 kwarg 打成 TypeError。"""
    from analysis_v2.data_download import engine

    called = {}

    class _OldSrc:
        name = "old"

        def fetch(self, table, start, end, symbols, adjust=None):
            called["ok"] = True
            return pd.DataFrame({"a": [1]})

    class _TD:
        name = "t"
        source = "remote"

    class _Ctx:
        start = end = None
        symbols = None

    out = engine.fetch_table(_TD(), _OldSrc(), object(), _Ctx())
    assert called.get("ok") is True
    assert len(out) == 1


def test_concept_member_uses_manager_to_resolve_concept_codes():
    """核心回归：symbols 为空时，靠 manager 从 concept_list 解析出概念代码。"""
    src = TushareSource(token="fake")  # noqa: S106
    pro = _FakePro()
    mgr = _FakeManager()
    fetcher = TS_FETCHERS["concept_member"]

    df = fetcher(src, pro, None, None, None, None, manager=mgr)

    assert "concept_list" in mgr.reads, "没有回读 concept_list"
    assert pro.member_calls == ["885800", "885801"], (
        f"没有按 concept_list 的代码逐个请求成分股，实际 {pro.member_calls}"
    )
    assert not df.empty


def test_concept_member_without_manager_is_empty():
    """对照组：拿不到 manager 就是空表——这正是修复前 data sync 的处境。"""
    src = TushareSource(token="fake")  # noqa: S106
    pro = _FakePro()
    df = TS_FETCHERS["concept_member"](src, pro, None, None, None, None, manager=None)
    assert df.empty
    assert pro.member_calls == []


@pytest.mark.parametrize(
    ("label", "registry"), [("tushare", TS_FETCHERS), ("akshare", AK_FETCHERS)]
)
def test_accepts_manager_matches_signatures(label, registry):
    """_accepts_manager 的判断必须与真实签名一致，否则会漏传或错传。"""
    for name, fn in registry.items():
        expected = "manager" in inspect.signature(fn).parameters
        assert _accepts_manager(fn) is expected, f"{label}:{name}"
