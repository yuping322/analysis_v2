"""回归：按 symbol 分批下载时，后续批次不得被增量跳过逻辑整个吃掉。

真实事故：全市场几千只股票要分批下载（也用于断点续传、补历史缺口）。
`should_skip` / `incremental_range` 默认的完整性判据是"这个分区下有没有
任意文件"，第 1 批写完分区就非空了，第 2 批往后全部被判定为"已完成"而
跳过——每批都打印"写入 0 行"、退出码还是 0，实际数据从来没拉过。

指定了 symbols 时，判据必须是"这些 symbol 在不在这个分区里"。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data import build_view
from analysis_v2.data_download import FetchContext
from analysis_v2.data_download.production import download_and_write_managed
from analysis_v2.schemas import _load_all_table_defs

_TD = {t.name: t for t in _load_all_table_defs()}["stock_daily"]
_START, _END = "2026-08-03", "2026-08-04"


class _BatchSource:
    """只返回被请求到的 symbol，模拟真实源的分批行为。"""

    name = "fake"

    def __init__(self) -> None:
        self.requested: list[list[str]] = []

    def fetch(self, table, start, end, symbols, adjust=None, manager=None):
        self.requested.append(list(symbols or []))
        rows = [
            {
                "symbol": s,
                "date": d,
                "open": 1.0,
                "high": 1.0,
                "low": 1.0,
                "close": 1.0,
                "volume": 1.0,
                "amount": 1.0,
                "adjust": "none",
            }
            for s in (symbols or [])
            for d in pd.date_range(start, end)
        ]
        return pd.DataFrame(rows)


def test_sequential_symbol_batches_all_get_written(tmp_path):
    view = build_view([_TD], base_dir=tmp_path)
    src = _BatchSource()
    batches = [["000001.SZ"], ["600000.SH"], ["000002.SZ"]]

    for batch in batches:
        download_and_write_managed(
            _TD,
            src,
            view.manager,
            FetchContext(start=_START, end=_END, symbols=batch),
        )

    back = view.manager.read("stock_daily")
    got = set(back["symbol"].unique())
    assert got == {"000001.SZ", "600000.SH", "000002.SZ"}, (
        f"分批下载丢数据，只落盘了 {sorted(got)}"
    )
    assert len(src.requested) == 3, (
        f"后续批次被跳过，源只被请求了 {len(src.requested)} 次：{src.requested}"
    )


def test_rerunning_same_batch_is_still_skipped(tmp_path):
    """增量能力不能因为这个修复失效：同一批重跑仍应跳过，不重复请求。"""
    view = build_view([_TD], base_dir=tmp_path)
    src = _BatchSource()
    ctx = FetchContext(start=_START, end=_END, symbols=["000001.SZ"])

    download_and_write_managed(_TD, src, view.manager, ctx)
    first = len(src.requested)
    download_and_write_managed(_TD, src, view.manager, ctx)

    assert len(src.requested) == first, "同一批重跑不应再次请求源"


def test_partially_overlapping_batch_refetches(tmp_path):
    """批次里只要有一个 symbol 还没落盘，就必须重新拉，不能因部分命中而跳过。"""
    view = build_view([_TD], base_dir=tmp_path)
    src = _BatchSource()

    download_and_write_managed(
        _TD,
        src,
        view.manager,
        FetchContext(start=_START, end=_END, symbols=["000001.SZ"]),
    )
    download_and_write_managed(
        _TD,
        src,
        view.manager,
        FetchContext(start=_START, end=_END, symbols=["000001.SZ", "600000.SH"]),
    )

    back = view.manager.read("stock_daily")
    assert set(back["symbol"].unique()) == {"000001.SZ", "600000.SH"}
