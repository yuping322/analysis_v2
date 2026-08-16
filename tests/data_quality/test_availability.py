"""`availability.check_sources` 特征测试（PR-2，锁行为，不联网）。

背景：此前 `source_check.check_availability` 自己扫
`analysis_v2.data.{name}_adapter`，完全不知道 `_new_stack_shim.py` 的
存在，旧栈 adapter 退役后会把实际可用的 akshare/tushare 误报成不可用。
这里的测试锁住新实现的两条模式（is_available 探活 / 真实 fetch 测试）
分别对应 source_check 和 scoring_rules.score_availability 原来的调用形状。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data_quality.availability import check_sources
from analysis_v2.data_quality.sources import FetchResult


class _FakeSource:
    def __init__(self, *, available: bool = True):
        self._available = available

    def is_available(self) -> bool:
        return self._available


def test_is_available_mode_reports_real_availability(monkeypatch):
    """回归用例：修的就是这个——shim 能发现的源必须被正确探活，不能误报。"""

    def _fake_create_source(name: str):
        if name == "akshare":
            return _FakeSource(available=True)
        msg = f"Unknown source '{name}'"
        raise ValueError(msg)

    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.create_source", _fake_create_source
    )
    result = check_sources(["akshare", "mootdx"], fetch_test=False)

    assert result["akshare"].available is True
    assert result["akshare"].error is None
    assert result["mootdx"].available is False
    assert "mootdx" in result["mootdx"].error


def test_is_available_mode_handles_is_available_returning_false(monkeypatch):
    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.create_source",
        lambda _name: _FakeSource(available=False),
    )
    result = check_sources(["tushare"], fetch_test=False)
    assert result["tushare"].available is False
    assert result["tushare"].error is None  # 探活成功但返回不可用，不是异常


def test_fetch_test_mode_reports_pass_when_data_returned(monkeypatch):
    def _fake_fetch(sources, method, symbol, **kwargs):
        df = pd.DataFrame({"close": [1.0]})
        return {sources[0]: FetchResult(sources[0], df)}

    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.fetch_from_sources", _fake_fetch
    )
    result = check_sources(["akshare"], fetch_test=True)
    assert result["akshare"].available is True
    assert result["akshare"].fetch_pass is True


def test_fetch_test_mode_reports_fail_when_empty(monkeypatch):
    def _fake_fetch(sources, method, symbol, **kwargs):
        return {sources[0]: FetchResult(sources[0], pd.DataFrame(), "Empty result")}

    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.fetch_from_sources", _fake_fetch
    )
    result = check_sources(["akshare"], fetch_test=True)
    assert result["akshare"].available is False
    assert result["akshare"].fetch_pass is False


def test_sources_none_falls_back_to_available_sources(monkeypatch):
    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.available_sources",
        lambda: ["only_source"],
    )
    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.create_source",
        lambda _name: _FakeSource(available=True),
    )
    result = check_sources(fetch_test=False)
    assert set(result) == {"only_source"}


def test_results_are_sorted_by_name(monkeypatch):
    monkeypatch.setattr(
        "analysis_v2.data_quality.sources.create_source",
        lambda _name: _FakeSource(available=True),
    )
    result = check_sources(["zebra", "alpha", "mango"], fetch_test=False)
    assert list(result.keys()) == ["alpha", "mango", "zebra"]


def test_explicit_source_list_is_exhaustive_even_on_error(monkeypatch):
    """每个传入的 source 都必须出现在结果里，即便探测本身抛异常。"""

    def _boom(_name: str):
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr("analysis_v2.data_quality.sources.create_source", _boom)
    result = check_sources(["akshare", "tushare"], fetch_test=False)
    assert set(result) == {"akshare", "tushare"}
    assert all(s.available is False for s in result.values())
