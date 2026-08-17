"""domains/<domain>.py 的 fetch_<table> 覆盖分发 + 多次写同一分区的累加语义。

这两条都是用真实数据验证 market 域的 fetch_stock_daily（三种复权）时抓到的
真实 bug，不是纸面设计：
1. engine.download_and_write 一开始没有任何机制去调用 domains/ 里的自定义
   fetch_<table>，只是设计文档里画了图——没有真实表逼一下，这个空实现不会
   暴露。
2. writer.write_table 最初用 manager.write()（整分区覆盖），同一分区被
   fetch_stock_daily 调用 3 次（none/qfq/hfq）后只剩最后一次的数据——
   两种复权类型互相覆盖，读回来只有 1 行不是 3 行。

见 docs/plans/data_v2_migration_plan_20260803.md P2 执行记录。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data_download import FetchContext, download_and_write
from analysis_v2.core.store.writer import write_table
from analysis_v2.data import DomainMixin, build_view
from analysis_v2.schemas.base import SyncSpec, TableDef

MULTI_VARIANT_TABLE = TableDef(
    name="dummy_multi_variant",
    schema={
        "symbol": "string",
        "date": "date",
        "variant": "string",
        "value": "float64",
    },
    primary_key=["symbol", "date", "variant"],
    partition_by="date",
    sync=(SyncSpec(plan="daily", stage=1),),
    source="remote",
    custom_storage=False,
)


class _FakeSource:
    name = "fake"
    calls: list[str | None]

    def __init__(self) -> None:
        self.calls = []

    def fetch(self, table, start, end, symbols, adjust=None):
        self.calls.append(adjust)
        return pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "date": [start],
                "variant": [adjust or "none"],
                "value": [1.0],
            }
        )


class _MultiVariantDomain(DomainMixin):
    """模拟 stock_daily 的三种复权：一张表要按多个维度分别取数、分别写。"""

    @staticmethod
    def fetch_dummy_multi_variant(source, manager, ctx) -> int:
        total = 0
        for variant in ("none", "qfq", "hfq"):
            raw = source.fetch(
                "dummy_multi_variant", ctx.start, ctx.end, ctx.symbols, adjust=variant
            )
            total += write_table(manager, MULTI_VARIANT_TABLE, raw)
        return total


def test_domain_fetch_override_is_dispatched(tmp_path):
    view = build_view([MULTI_VARIANT_TABLE], base_dir=tmp_path)
    source = _FakeSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    download_and_write(
        MULTI_VARIANT_TABLE, source, view.manager, ctx, domains=[_MultiVariantDomain]
    )

    assert source.calls == ["none", "qfq", "hfq"]


def test_multiple_writes_to_same_partition_accumulate_not_overwrite(tmp_path):
    """回归测试：writer.write_table 必须 upsert，不能整分区覆盖。"""
    view = build_view([MULTI_VARIANT_TABLE], base_dir=tmp_path)
    source = _FakeSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    download_and_write(
        MULTI_VARIANT_TABLE, source, view.manager, ctx, domains=[_MultiVariantDomain]
    )

    got = view.get_dummy_multi_variant(start_date="2026-08-03", end_date="2026-08-03")
    assert set(got["variant"]) == {"none", "qfq", "hfq"}, (
        f"三个变体应该都在，实际只剩 {sorted(got['variant'])}——"
        "说明后写的分区又把前面的覆盖掉了"
    )


def test_no_domain_override_falls_back_to_default_orchestration(tmp_path):
    """没有 fetch_<table> 覆盖的表走单次 fetch+write，不受 domains 参数影响。"""
    view = build_view([MULTI_VARIANT_TABLE], base_dir=tmp_path)
    source = _FakeSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    download_and_write(MULTI_VARIANT_TABLE, source, view.manager, ctx, domains=[])

    assert source.calls == [None]
