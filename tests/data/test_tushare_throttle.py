"""TushareSource 的请求节流（回归：新引擎迁移时丢失了旧栈的主动节流）。

旧栈 data_download/fetcher.py 有进程级跨线程的最小请求间隔
（_RATE_INTERVAL=0.25s + threading.Lock），P6-B1 删掉该文件时没有迁移，
新引擎 data_download/production.py 只剩"失败后退避重试"，没有任何主动
节流；而它默认按 SyncSpec.workers（多张表是 4）并发，撞 Tushare
"每分钟最多访问该接口 500 次"只是时间问题。

不联网：直接对 _ThrottledPro 代理和 _rate_limit 做计时断言。
"""

from __future__ import annotations

import threading
import time

import analysis_v2.data.sources.tushare as ts_mod
from analysis_v2.data.sources.tushare import _ThrottledPro


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[float] = []
        self.http_url = "orig"

    def daily_basic(self, **kwargs):
        self.calls.append(time.monotonic())
        return kwargs

    not_callable = 42


def _set_interval(monkeypatch, value: float) -> None:
    monkeypatch.setattr(ts_mod, "_RATE_INTERVAL", value)
    monkeypatch.setattr(ts_mod, "_rate_last", 0.0)


def test_consecutive_calls_are_spaced_by_interval(monkeypatch):
    _set_interval(monkeypatch, 0.05)
    rec = _Recorder()
    pro = _ThrottledPro(rec)

    for _ in range(4):
        pro.daily_basic(trade_date="20260803")

    assert len(rec.calls) == 4
    gaps = [b - a for a, b in zip(rec.calls, rec.calls[1:], strict=False)]
    assert all(g >= 0.04 for g in gaps), f"相邻调用间隔小于节流阈值: {gaps}"


def test_throttle_is_shared_across_threads(monkeypatch):
    """节流必须是进程级的：多 worker 并发时总速率仍受限（旧栈同语义）。"""
    _set_interval(monkeypatch, 0.05)
    rec = _Recorder()
    pro = _ThrottledPro(rec)

    def _work():
        pro.daily_basic(trade_date="20260803")

    threads = [threading.Thread(target=_work) for _ in range(4)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - start

    assert len(rec.calls) == 4
    # 4 次调用、间隔 0.05s → 至少 3 个间隔 ≈ 0.15s；并发也不能绕过
    assert elapsed >= 0.12, f"跨线程未共享节流，4 次调用只用了 {elapsed:.3f}s"


def test_zero_interval_disables_throttle(monkeypatch):
    _set_interval(monkeypatch, 0.0)
    rec = _Recorder()
    pro = _ThrottledPro(rec)
    start = time.monotonic()
    for _ in range(10):
        pro.daily_basic(trade_date="20260803")
    assert time.monotonic() - start < 0.05
    assert len(rec.calls) == 10


def test_proxy_is_transparent_for_attrs_and_return_values(monkeypatch):
    _set_interval(monkeypatch, 0.0)
    rec = _Recorder()
    pro = _ThrottledPro(rec)

    # 非 callable 属性直接透传
    assert pro.not_callable == 42
    # 返回值原样透传
    assert pro.daily_basic(trade_date="20260803") == {"trade_date": "20260803"}
    # 属性写入落到被包对象上（_ensure_pro 里要设 _DataApi__http_url）
    pro.http_url = "changed"
    assert rec.http_url == "changed"


def test_ensure_pro_wraps_with_throttle(monkeypatch):
    """_ensure_pro 必须返回节流代理，否则修复形同虚设。"""
    rec = _Recorder()

    class _FakeTs:
        @staticmethod
        def set_token(_):
            pass

        @staticmethod
        def pro_api(timeout=None):  # noqa: ARG004 - 必须接受这个 kwarg
            return rec

    monkeypatch.setitem(__import__("sys").modules, "tushare", _FakeTs)
    src = ts_mod.TushareSource(token="fake")  # noqa: S106
    pro = src._ensure_pro()
    assert isinstance(pro, _ThrottledPro)
