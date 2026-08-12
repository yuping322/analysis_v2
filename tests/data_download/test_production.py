"""production.py（增量跳过 + 并发分批 + 瞬态错误重试）的离线测试。

见 docs/plans/data_v2_migration_plan_20260803.md P4 "补齐生产能力" 执行
记录——旧 fetcher.py 里这四样能力（增量跳过/交易日历/并发/重试）迁移过来
的第一批，只搬了增量跳过 + 并发 + 重试三样；交易日历因为
data_download_v2 不认识表名，改成调用方可选传入 trading_days，不在这里
读某张具体日历表。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data_download import FetchContext, download_and_write_managed
from analysis_v2.data import DomainMixin, build_view
from analysis_v2.schemas.base import SyncSpec, TableDef

TABLE = TableDef(
    name="dummy_managed_target",
    schema={"symbol": "string", "date": "date", "close": "float64"},
    primary_key=["symbol", "date"],
    partition_by="date",
    sync=(SyncSpec(plan="daily", stage=1),),
    source="remote",
    custom_storage=False,
)


class _CountingSource:
    name = "fake"

    def __init__(self, fail_times: int = 0, *, empty: bool = False) -> None:
        self.calls: list[tuple] = []
        self._fail_times = fail_times
        self._empty = empty

    def fetch(self, table, start, end, symbols, adjust=None):
        self.calls.append((start, end, tuple(symbols) if symbols else None))
        if self._fail_times > 0:
            self._fail_times -= 1
            msg = "simulated transient failure"
            raise ConnectionError(msg)
        if self._empty:
            return pd.DataFrame(columns=["symbol", "date", "close"])
        return pd.DataFrame(
            {
                "symbol": list(symbols) if symbols else ["000001.SZ"],
                "date": [start] * (len(symbols) if symbols else 1),
                "close": [1.0] * (len(symbols) if symbols else 1),
            }
        )


def test_skips_when_partition_already_complete(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    n1 = download_and_write_managed(TABLE, source, view.manager, ctx)
    assert n1 == 1
    assert len(source.calls) == 1

    n2 = download_and_write_managed(TABLE, source, view.manager, ctx)
    assert n2 == 0
    assert len(source.calls) == 1, "第二次应该被增量跳过，不应该再调用 source.fetch"


def test_force_bypasses_incremental_skip(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    download_and_write_managed(TABLE, source, view.manager, ctx)
    n2 = download_and_write_managed(TABLE, source, view.manager, ctx, force=True)
    assert n2 == 1
    assert len(source.calls) == 2, "force=True 应该无视已有数据强制重拉"


def test_retries_transient_error_and_succeeds(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource(fail_times=2)
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    n = download_and_write_managed(TABLE, source, view.manager, ctx, max_retries=2)
    assert n == 1
    assert len(source.calls) == 3, "失败 2 次后第 3 次成功，应该有 3 次调用"


def test_gives_up_after_exhausting_retries(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource(fail_times=5)
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    with pytest.raises(ConnectionError):
        download_and_write_managed(TABLE, source, view.manager, ctx, max_retries=2)
    assert len(source.calls) == 3, "重试 2 次 = 总共 3 次尝试，耗尽后应该往上抛"


def test_non_retryable_error_gives_up_immediately(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)

    class _BadSource:
        name = "fake"
        calls = 0

        def fetch(self, table, start, end, symbols, adjust=None):
            self.calls += 1
            msg = "bad schema"
            raise KeyError(msg)

    source = _BadSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    with pytest.raises(KeyError):
        download_and_write_managed(TABLE, source, view.manager, ctx, max_retries=3)
    assert source.calls == 1, "KeyError 不是瞬态错误，不该重试"


def test_environment_error_gives_up_immediately(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)

    class _IpBlockedSource:
        name = "fake"
        calls = 0

        def fetch(self, table, start, end, symbols, adjust=None):
            self.calls += 1
            msg = "您的IP数量超限，最大数量为5个！"
            raise RuntimeError(msg)

    source = _IpBlockedSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    with pytest.raises(RuntimeError):
        download_and_write_managed(TABLE, source, view.manager, ctx, max_retries=3)
    assert source.calls == 1, "IP 超限是环境错误，重试没有意义，不该重试"


def test_batches_symbols_across_threads(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    symbols = [f"{i:06d}.SZ" for i in range(10)]
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=symbols)

    n = download_and_write_managed(
        TABLE, source, view.manager, ctx, max_workers=4, batch_size=3
    )
    assert n == 10
    assert len(source.calls) == 4, "10 个 symbol / batch_size=3 应该拆成 4 批"
    all_symbols = {s for call in source.calls for s in (call[2] or ())}
    assert all_symbols == set(symbols)


def test_empty_batch_not_counted_as_success(tmp_path):
    """2026-08-11 回归：并发分批时，某一批 fetch 到空 DataFrame（不抛异常，
    write_table 对空输入返回 0）不应该被计入 total——之前的实现在
    `future.result()` 之后无条件 `total += len(batch)`，会把"这批全部没
    数据"误报成"成功写入 len(batch) 行"。真实事故：index_components 一个
    17 symbol 的批次全部返回空 DataFrame，日志却打印"写入行数: 17"。"""
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource(empty=True)
    symbols = [f"{i:06d}.SZ" for i in range(6)]
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=symbols)

    n = download_and_write_managed(
        TABLE, source, view.manager, ctx, max_workers=3, batch_size=2
    )
    assert n == 0, "所有批次都拉到空数据，total 不应该被虚报成非零"
    assert len(source.calls) == 3, "6 个 symbol / batch_size=2 应该拆成 3 批"


def test_mixed_empty_and_nonempty_batches_only_count_nonempty(tmp_path):
    """混合场景：部分批次有数据、部分批次拉空——只有真正写出数据的批次
    才计入 total，空批次不应该虚报。"""
    view = build_view([TABLE], base_dir=tmp_path)

    class _MixedSource:
        name = "fake"

        def __init__(self):
            self.calls = []

        def fetch(self, table, start, end, symbols, adjust=None):
            self.calls.append(tuple(symbols))
            if "999999.SZ" in symbols:
                return pd.DataFrame(columns=["symbol", "date", "close"])
            return pd.DataFrame(
                {
                    "symbol": list(symbols),
                    "date": [start] * len(symbols),
                    "close": [1.0] * len(symbols),
                }
            )

    source = _MixedSource()
    symbols = ["000001.SZ", "999999.SZ"]
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=symbols)

    n = download_and_write_managed(
        TABLE, source, view.manager, ctx, max_workers=2, batch_size=1
    )
    assert n == 1, "只有非空的那一批应该计入 total，空批次不该虚报"
    got = view.get_dummy_managed_target(start_date="2026-08-03", end_date="2026-08-03")
    assert list(got["symbol"]) == ["000001.SZ"]


def test_partial_batch_failure_does_not_lose_successful_batches(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)

    class _FlakySource:
        name = "fake"

        def __init__(self):
            self.calls = []

        def fetch(self, table, start, end, symbols, adjust=None):
            self.calls.append(tuple(symbols))
            if "999999.SZ" in symbols:
                msg = "connection reset"
                raise ConnectionError(msg)
            return pd.DataFrame(
                {
                    "symbol": list(symbols),
                    "date": [start] * len(symbols),
                    "close": [1.0] * len(symbols),
                }
            )

    source = _FlakySource()
    symbols = ["000001.SZ", "999999.SZ"]
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=symbols)

    n = download_and_write_managed(
        TABLE, source, view.manager, ctx, max_workers=2, batch_size=1, max_retries=0
    )
    assert n == 1, "一批失败不该抹掉另一批已经成功写入的数据"
    got = view.get_dummy_managed_target(start_date="2026-08-03", end_date="2026-08-03")
    assert list(got["symbol"]) == ["000001.SZ"]


def test_incremental_range_narrows_to_gap_only(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    ctx1 = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])
    download_and_write_managed(TABLE, source, view.manager, ctx1)

    ctx2 = FetchContext(start="2026-08-03", end="2026-08-05", symbols=["000001.SZ"])
    download_and_write_managed(TABLE, source, view.manager, ctx2)

    assert source.calls[-1][0] == "2026-08-04", (
        f"08-03 已有数据，范围请求应该被裁剪成从 08-04 开始，实际 start={source.calls[-1][0]!r}"
    )


def test_domains_override_still_dispatches_through_managed_wrapper(tmp_path):
    """domains 覆盖（fetch_<table>）在 managed 包装层之下依然生效，不是
    只有裸 download_and_write 才认。"""
    calls = []

    class _OverrideDomain(DomainMixin):
        @staticmethod
        def fetch_dummy_managed_target(source, manager, ctx) -> int:  # noqa: ARG004
            calls.append(ctx)
            return 42

    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    n = download_and_write_managed(
        TABLE, source, view.manager, ctx, domains=[_OverrideDomain]
    )
    assert n == 42
    assert len(calls) == 1
    assert not source.calls, "有 domain 覆盖时不应该走默认的 source.fetch"


def test_default_should_skip_is_blind_to_multi_variant_domain_overrides(tmp_path):
    """锁定"不传 `is_complete` 时"的默认行为——一个分区要求多个维度都
    齐全才算完整（例如某张行情表的多种复权维度共享一个 date 分区），但
    domain 覆盖第一次只成功写了其中一个维度就抛异常时，`should_skip`
    看到分区已存在就会在第二次调用时误判为"已完整"而跳过。P6-A1
    （2026-08-07）加了 `is_complete` 可插拔完整性判断修复这个问题（见
    下面 `test_is_complete_fixes_multi_variant_blind_spot`），但默认
    行为（不传 `is_complete`）必须保持不变——不能因为加了新参数就悄悄
    改变没传这个参数时的既有语义，其余 92 张只有一次 fetch+write 的表
    不应该受影响。"""

    class _MultiVariantDomain(DomainMixin):
        call_count = 0

        @staticmethod
        def fetch_dummy_managed_target(source, manager, ctx) -> int:
            from analysis_v2.data_download.writer import write_table

            _MultiVariantDomain.call_count += 1
            total = 0
            for variant in ("a", "b"):
                raw = source.fetch(
                    "dummy_managed_target",
                    ctx.start,
                    ctx.end,
                    ctx.symbols,
                    adjust=variant,
                )
                total += write_table(manager, TABLE, raw)
                if variant == "a" and _MultiVariantDomain.call_count == 1:
                    # 模拟第一个维度写完之后、第二个维度还没写就失败
                    # （比如配额打满）——分区里已经有 "a" 这一份数据了。
                    msg = "simulated failure after first variant"
                    raise ConnectionError(msg)
            return total

    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    with pytest.raises(ConnectionError):
        download_and_write_managed(
            TABLE,
            source,
            view.manager,
            ctx,
            domains=[_MultiVariantDomain],
            max_retries=0,
        )

    # 第一次调用后分区已经"存在"（"a" 那份数据已经落盘），should_skip 因此
    # 会在第二次调用时判定为"已完整"直接跳过——即便 "b" 这个维度实际上
    # 还缺，也不会再被补上。这正是文件头注释里说的"接了会丢数据缺口"。
    n2 = download_and_write_managed(
        TABLE, source, view.manager, ctx, domains=[_MultiVariantDomain]
    )
    assert n2 == 0
    assert _MultiVariantDomain.call_count == 1, (
        "should_skip 应该在第二次调用时就跳过了，不该再进 domain 覆盖——"
        "这正是默认行为本身（不传 is_complete 时），不是这个测试期望的"
        "正确行为"
    )


def test_is_complete_fixes_multi_variant_blind_spot(tmp_path):
    """跟上面的默认行为测试用完全相同的"第一个维度写完就失败"场景，唯一
    区别是显式传 `is_complete`——验证传了之后分区不会被误判为完整，
    第二次调用会真的补上缺的那个维度，不是只锁定"这是已知限制"，而是
    锁定"传了 is_complete 之后这个限制被解除"。"""

    written_variants: dict[str, set[str]] = {}

    class _MultiVariantDomain(DomainMixin):
        call_count = 0

        @staticmethod
        def fetch_dummy_managed_target(source, manager, ctx) -> int:
            from analysis_v2.data_download.writer import write_table

            _MultiVariantDomain.call_count += 1
            total = 0
            for variant in ("a", "b"):
                if variant in written_variants.get(ctx.end, set()):
                    continue  # 这个日期这个维度已经写过了，不重复写
                raw = source.fetch(
                    "dummy_managed_target",
                    ctx.start,
                    ctx.end,
                    ctx.symbols,
                    adjust=variant,
                )
                total += write_table(manager, TABLE, raw)
                written_variants.setdefault(ctx.end, set()).add(variant)
                if variant == "a" and _MultiVariantDomain.call_count == 1:
                    # 模拟第一个维度写完之后、第二个维度还没写就失败。
                    msg = "simulated failure after first variant"
                    raise ConnectionError(msg)
            return total

    def _is_complete(manager, td, date) -> bool:
        return written_variants.get(date, set()) == {"a", "b"}

    view = build_view([TABLE], base_dir=tmp_path)
    source = _CountingSource()
    ctx = FetchContext(start="2026-08-03", end="2026-08-03", symbols=["000001.SZ"])

    with pytest.raises(ConnectionError):
        download_and_write_managed(
            TABLE,
            source,
            view.manager,
            ctx,
            domains=[_MultiVariantDomain],
            max_retries=0,
            is_complete=_is_complete,
        )

    # 分区物理上已经有 "a" 那份数据，但 is_complete 知道 "b" 还没写——
    # should_skip 不应该在这里判定为完整而跳过。
    n2 = download_and_write_managed(
        TABLE,
        source,
        view.manager,
        ctx,
        domains=[_MultiVariantDomain],
        is_complete=_is_complete,
    )
    assert n2 > 0, "is_complete 应该让第二次调用真正补上缺的 'b' 维度，不是跳过"
    assert _MultiVariantDomain.call_count == 2, (
        "should_skip 不该在第二次调用时跳过——is_complete 知道分区还缺 'b'"
    )
    assert written_variants["2026-08-03"] == {"a", "b"}, "两个维度最终都应该被写入"
