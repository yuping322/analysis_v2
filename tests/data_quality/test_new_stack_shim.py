"""新栈 Source → data_quality 旧 adapter 形状的适配层。

回归背景：旧栈 `data/*_adapter.py` 全部退役后，`sources.py` 的源发现只扫
那个目录，`available_sources()` 只剩 newsnow 一个（还不是行情源）。多源交叉
对拍需要至少 2 个独立源，于是 compare/trust/validation 整体失效——退出码
和报告都看不出问题，只是"可用源不足"。见 `_new_stack_shim.py` 模块 docstring。

全部用假 Source，不联网。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data_quality._new_stack_shim import (
    _method_to_table,
    _SourceAdapter,
    build_new_stack_sources,
)


class _FakeSource:
    """记录 fetch() 收到的参数，返回一行可辨认的数据。"""

    def __init__(self, *, probe_raises: Exception | None = None) -> None:
        self.calls: list[tuple] = []
        self._probe_raises = probe_raises

    def validate_token(self) -> None:
        if self._probe_raises is not None:
            raise self._probe_raises

    def fetch(self, table, start, end, symbols, adjust=None):
        self.calls.append((table, start, end, symbols, adjust))
        return pd.DataFrame({"table": [table]})


def test_method_table_map_derives_from_schemas():
    """映射来自 schemas 的 provider_method 声明，不是这一层手写的表。"""
    m = _method_to_table()
    assert m.get("get_stock_daily") == "stock_daily", (
        "get_stock_daily 应该映射到 stock_daily 表——若失败说明 schemas 契约层的 "
        "provider_method 声明变了，或者映射方向反了"
    )
    # QA 对拍配置（comparator.py::ComparisonConfig）用到的方法都要能解析出表
    for method in (
        "get_valuation",
        "get_finance_indicators",
        "get_money_flow",
        "get_index_daily",
    ):
        assert method in m, f"{method} 没有任何表声明它为 provider_method"


def test_legacy_call_shape_dispatches_to_fetch():
    """`get_stock_daily(symbol, start_date=, end_date=)` → `fetch(table, ...)`。"""
    fake = _FakeSource()
    got = _SourceAdapter("fake", fake).get_stock_daily(
        "000001.SZ", start_date="2026-08-03", end_date="2026-08-08", adjust="qfq"
    )
    assert fake.calls == [
        ("stock_daily", "2026-08-03", "2026-08-08", ["000001.SZ"], "qfq")
    ]
    assert got["table"].tolist() == ["stock_daily"]


def test_count_kwarg_is_tolerated():
    """QA 调用点普遍同时传 start/end 和 count；新栈只认日期区间。

    多传的 count 必须被吃掉而不是 TypeError——否则 spot_check/validation 的
    每一次调用都会变成"内部错误"。
    """
    fake = _FakeSource()
    _SourceAdapter("fake", fake).get_stock_daily(
        "000001.SZ", start_date="2026-08-03", end_date="2026-08-08", count=3
    )
    assert len(fake.calls) == 1


def test_unknown_method_raises_not_implemented():
    """没有表声明的方法要报 NotImplementedError，不是 AttributeError。

    `fetch_from_sources` 把 NotImplementedError 记成 "Not implemented"（该源
    不支持这张表，正常结果），把其他异常记成内部错误。分类错了会让"这个源
    没有这张表"看起来像 bug。
    """
    adapter = _SourceAdapter("fake", _FakeSource())
    with pytest.raises(NotImplementedError):
        adapter.get_definitely_not_a_real_table()


def test_non_get_attribute_still_raises_attribute_error():
    """只代理 get_* ——否则 hasattr(adapter, 任何名字) 都为真，
    `fetch_from_sources` 的 `getattr(ds, method, None) is None` 分支就废了。"""
    adapter = _SourceAdapter("fake", _FakeSource())
    with pytest.raises(AttributeError):
        _ = adapter.some_random_attribute


def test_is_available_reflects_token_probe():
    assert _SourceAdapter("ok", _FakeSource()).is_available() is True
    bad = _FakeSource(probe_raises=Exception("您的token不对，请确认。"))
    assert _SourceAdapter("bad", bad).is_available() is False, (
        "token 探针失败必须报不可用——否则对拍会拿一个必然返回空的源当作有效源，"
        "产出一份看起来正常、实际什么都没比的报告"
    )


def test_source_without_probe_is_available():
    """没有 validate_token 的源（如 akshare，无 token 概念）默认可用。"""

    class _NoProbe:
        def fetch(self, *a, **k):
            return pd.DataFrame()

    assert _SourceAdapter("akshare", _NoProbe()).is_available() is True


def test_build_new_stack_sources_exposes_two_independent_sources():
    """交叉对拍的前提：至少 2 个独立源。构造器必须是惰性的（不在这里连网）。"""
    built = build_new_stack_sources()
    assert set(built) == {"akshare", "tushare"}
    assert all(callable(v) for v in built.values())


def test_available_sources_includes_new_stack():
    """接线的最终效果：`available_sources()` 重新看得到行情源。"""
    from analysis_v2.data_quality.sources import available_sources

    got = set(available_sources())
    assert {"akshare", "tushare"} <= got, (
        f"多源交叉对拍需要至少 2 个行情源，available_sources() 返回 {sorted(got)}"
    )


# ---------------------------------------------------------------------------
# "只剩 1 个源出数" 必须报无法比对，不能报 100% 一致
# ---------------------------------------------------------------------------


def _daily(dates, closes):
    return pd.DataFrame(
        {
            "date": dates,
            "close": closes,
            "open": closes,
            "high": closes,
            "low": closes,
            "volume": [1.0] * len(dates),
        }
    )


def test_single_source_is_not_comparable():
    """一次比对都没跑成时 `comparable` 为 False、`pass_rate` 为 NaN。

    回归：此前 `compare_sources` 在源不足 2 个时直接返回空 summary，而
    `pass_rate` 把 `total_checks == 0` 当成 `1.0`、`failed_checks` 也是 0，
    CLI 于是打印"通过率 100.00% (0/0)"+"✓ 所有数据完全一致"——**另一个源
    挂掉反而让报告更好看**，是交叉对拍最不该有的失效方式。
    """
    import math

    from analysis_v2.data_quality.comparator import ALL_CONFIGS, compare_sources
    from analysis_v2.data_quality.sources import FetchResult

    results = {
        "akshare": FetchResult("akshare", _daily(["2026-08-03"], [11.62])),
        "tushare": FetchResult("tushare", None, "Source 'tushare' reports unavailable"),
    }
    summary = compare_sources(results, ALL_CONFIGS["stock_daily"](), symbol="000001.SZ")

    assert summary.comparable is False
    assert summary.total_checks == 0
    assert math.isnan(summary.pass_rate), "无法比对时 pass_rate 必须是 NaN，不能是 1.0"
    assert "tushare" in (summary.not_comparable_reason or ""), (
        f"原因里要说清哪个源没出数，实际: {summary.not_comparable_reason!r}"
    )


def test_two_sources_actually_compare():
    """正向路径：两个源都出数时确实跑了检查项，且 comparable 为 True。"""
    from analysis_v2.data_quality.comparator import ALL_CONFIGS, compare_sources
    from analysis_v2.data_quality.sources import FetchResult

    dates = ["2026-08-03", "2026-08-04"]
    results = {
        "akshare": FetchResult("akshare", _daily(dates, [11.62, 11.44])),
        "tushare": FetchResult("tushare", _daily(dates, [11.62, 11.44])),
    }
    summary = compare_sources(results, ALL_CONFIGS["stock_daily"](), symbol="000001.SZ")

    assert summary.comparable is True
    assert summary.total_checks > 0, "两个源都出数却一个检查项都没跑"
    assert summary.failed_checks == 0
    assert summary.pass_rate == 1.0


def test_two_sources_detect_real_discrepancy():
    """两个源数值不一致时必须被抓出来——否则上面的"全通过"没有意义。"""
    from analysis_v2.data_quality.comparator import ALL_CONFIGS, compare_sources
    from analysis_v2.data_quality.sources import FetchResult

    dates = ["2026-08-03", "2026-08-04"]
    results = {
        "akshare": FetchResult("akshare", _daily(dates, [11.62, 11.44])),
        "tushare": FetchResult("tushare", _daily(dates, [11.62, 99.99])),
    }
    summary = compare_sources(results, ALL_CONFIGS["stock_daily"](), symbol="000001.SZ")

    assert summary.comparable is True
    assert summary.failed_checks > 0, "close 11.44 vs 99.99 必须被判为差异"
    assert summary.pass_rate < 1.0


def test_report_output_dir_is_repo_root_not_package_dir():
    """报告落在仓库根 `data_cache/`，不是包目录里的 `analysis_v2/data_cache/`。

    回归：`data_quality/*.py` 原来各自算 `PROJECT_ROOT =
    Path(__file__).resolve().parent.parent`——对包内模块而言那是
    `analysis_v2/`，报告因此写进 `analysis_v2/data_cache/temp/validation/`。
    """
    from pathlib import Path

    import analysis_v2
    import qdata
    from analysis_v2.data_quality import compare, scoring_core, spot_check, validation
    from qdata.core.config import TEMP_VALIDATION_DIR as QDATA_TEMP_VALIDATION_DIR

    # 注意不能用"路径里含 analysis_v2/data_cache"来判——仓库根目录本身就叫
    # analysis_v2，正确路径 /home/user/analysis_v2/data_cache 也会命中。
    # 要判的是"落在 Python 包目录内部"，所以拿两个包的 __file__ 当基准。
    pkg_dir = Path(analysis_v2.__file__).resolve().parent
    qdata_pkg_dir = Path(qdata.__file__).resolve().parent

    for mod in (compare, spot_check, validation, scoring_core):
        got = Path(mod.DEFAULT_OUTPUT_DIR).resolve()
        assert got == QDATA_TEMP_VALIDATION_DIR.resolve(), f"{mod.__name__}: {got}"
        assert not got.is_relative_to(pkg_dir), (
            f"{mod.__name__} 的报告目录落在 analysis_v2 包内部 ({got})"
        )
        assert not got.is_relative_to(qdata_pkg_dir), (
            f"{mod.__name__} 的报告目录落在 qdata 包内部 ({got})，应该在仓库根的 data_cache/"
        )
