"""P0 回归：event_live 的落盘缓存不能被因子并发计算污染，写盘本身要原子。

历史缺陷：
1. `factors/defense_panel_base.py` 的两处 `_fetch_event(..., write_cache=True)`
   会在因子批量计算过程中把事件数据落盘。多个 `factor factor-batch` /
   `factor pool` 进程并发跑，会各自对同一个 `date=<d>/data.parquet` 目标
   触发写入——`_write_to_cache` 用的是裸 `df.to_parquet`，没有原子性、
   没有锁，互相踩踏。
2. `_write_to_cache` 本身即便是单进程 opt-in 调用（`write_cache=True`
   的合法用法）也应该走原子写，不能在写到一半时崩溃/中断留下半成品文件。

修复：
1. `defense_panel_base.py` 两处调用改为 `write_cache=False`——因子计算
   只用内存中的返回值，不依赖这份缓存落盘。
2. `_write_to_cache` 改用 `write_atomic_parquet`（tmp + os.replace）。
"""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pandas as pd
import pytest


class TestDefensePanelBaseDoesNotWriteCache:
    def test_fetch_event_rows_uses_write_cache_false(self):
        """静态断言：源码里 write_cache=True 不应再出现在因子计算路径上。"""
        from analysis_v2.factors import defense_panel_base

        src = inspect.getsource(defense_panel_base)
        assert "write_cache=True" not in src, (
            "defense_panel_base.py 不应再有 write_cache=True——"
            "因子计算并发跑会把 event_live 的裸写路径踩踏坏"
        )

    def test_fetch_event_rows_actually_calls_with_write_cache_false(self):
        """行为断言：mock _fetch_event，捕获实际传入的 write_cache 值。"""
        from analysis_v2.factors.defense_panel_base import _fetch_event_rows

        calls: list[bool] = []

        def _fake_fetch(table, *, date=None, write_cache=False, **kw):
            calls.append(write_cache)
            return pd.DataFrame()

        with patch(
            "analysis_v2.factors.defense_panel_base._fetch_event",
            side_effect=_fake_fetch,
        ):
            _fetch_event_rows(
                "cache_dir", "block_trade", "2026-07-06", "2026-07-08", ["symbol"]
            )

        assert calls, "expected _fetch_event to be called"
        assert all(c is False for c in calls), (
            f"expected all write_cache=False, got {calls}"
        )

    def test_load_industry_close_panel_uses_write_cache_false(self):
        from analysis_v2.factors.defense_panel_base import load_industry_close_panel

        calls: list[bool] = []

        def _fake_fetch(table, *, date=None, write_cache=False, **kw):
            calls.append(write_cache)
            return pd.DataFrame()

        with patch(
            "analysis_v2.factors.defense_panel_base._fetch_event",
            side_effect=_fake_fetch,
        ):
            load_industry_close_panel("cache_dir", "2026-07-06", "2026-07-08")

        assert calls, "expected _fetch_event to be called"
        assert all(c is False for c in calls), (
            f"expected all write_cache=False, got {calls}"
        )


class TestEventLiveWriteToCacheIsAtomic:
    def test_write_uses_atomic_parquet(self, tmp_path, monkeypatch):
        """_write_to_cache 必须经过 write_atomic_parquet，而不是裸 to_parquet。"""
        from analysis_v2.data import event_live

        monkeypatch.setattr(event_live, "MARKET_DATA_DIR", tmp_path / "market_data")
        monkeypatch.setattr(event_live, "STORAGE_LAYOUT", "hive")

        called = {}

        def _spy_write_atomic_parquet(data, target_path, **kw):
            called["target"] = target_path
            called["rows"] = len(data)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            data.to_parquet(target_path, index=False)
            return target_path

        with patch(
            "analysis_v2.core.store.parquet.write_atomic_parquet",
            side_effect=_spy_write_atomic_parquet,
        ):
            df = pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})
            event_live._write_to_cache("limit_up_pool", "2026-07-10", df)

        assert called, "write_atomic_parquet was not called"
        assert called["target"] == (
            tmp_path
            / "market_data"
            / "daily"
            / "limit_up_pool"
            / "date=2026-07-10"
            / "data.parquet"
        )
        assert called["rows"] == 1

    def test_no_bare_to_parquet_in_source(self):
        """静态断言：_write_to_cache 函数体不应再直接调用 DataFrame.to_parquet
        （只检查函数体语句，不检查 docstring 里提及旧写法的说明文字）。"""
        import ast

        from analysis_v2.data import event_live

        src = inspect.getsource(event_live._write_to_cache)
        tree = ast.parse(src)
        func = tree.body[0]
        has_docstring = ast.get_docstring(func) is not None
        statements = func.body[1:] if has_docstring else func.body
        code = "\n".join(ast.get_source_segment(src, stmt) or "" for stmt in statements)
        assert "df.to_parquet(" not in code
        assert "write_atomic_parquet(" in code
