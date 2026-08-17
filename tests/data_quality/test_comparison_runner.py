"""`comparison_runner.run_comparison` 特征测试（锁行为，不联网）。

背景：这是 data_quality 重构（docs/plans/data_quality_refactor_plan_20260805.md
PR-1）新抽出的唯一 "fetch → compare → 汇总" 流水线，此前这套逻辑在
scoring_rules/validation/compare/spot_check 四处各写一份，kwargs 拼法
互不一致。这里锁住 kwargs 拼法与旧代码逐处一致（省略的参数不出现在传给
`fetch_from_sources` 的 kwargs 里），防止未来改动悄悄让某个调用点的实际
取数参数漂移。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data_quality.comparison_runner import run_comparison
from analysis_v2.data_quality.sources import FetchResult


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


@pytest.fixture
def fake_fetch(monkeypatch):
    """记录每次调用的 (sources, method, symbol, kwargs)，返回两个一致的源。"""
    calls: list[tuple] = []

    def _fake(sources, method, symbol, *, per_source_timeout=25, **kwargs):
        calls.append((tuple(sources), method, symbol, per_source_timeout, kwargs))
        dates = ["2026-08-03", "2026-08-04"]
        return {src: FetchResult(src, _daily(dates, [11.62, 11.44])) for src in sources}

    monkeypatch.setattr(
        "analysis_v2.data_quality.comparison_runner.fetch_from_sources", _fake
    )
    return calls


def test_stock_daily_only_includes_kwargs_actually_passed(fake_fetch):
    """省略 start_date/adjust 时不出现在 kwargs 里——匹配旧 spot_check_daily 的行为。"""
    run_comparison(
        "stock_daily",
        ["000001.SZ"],
        ["akshare", "tushare"],
        end_date="2026-08-08",
        count=5,
    )
    assert len(fake_fetch) == 1
    _, method, symbol, timeout, kwargs = fake_fetch[0]
    assert method == "get_stock_daily"
    assert symbol == "000001.SZ"
    assert timeout == 25
    assert kwargs == {"end_date": "2026-08-08", "count": 5}
    assert "start_date" not in kwargs
    assert "adjust" not in kwargs


def test_stock_daily_includes_all_four_when_all_passed(fake_fetch):
    """compare.run_compare 的调用形态：四个参数都显式传入。"""
    run_comparison(
        "stock_daily",
        ["000001.SZ"],
        ["akshare", "tushare"],
        start_date="2026-08-01",
        end_date="2026-08-08",
        count=5,
        adjust="qfq",
    )
    _, _, _, _, kwargs = fake_fetch[0]
    assert kwargs == {
        "start_date": "2026-08-01",
        "end_date": "2026-08-08",
        "count": 5,
        "adjust": "qfq",
    }


def test_date_range_method_only_passes_start_end(fake_fetch):
    """valuation/finance_indicators/money_flow/index_daily 只认 start/end，不认 count/adjust。"""
    run_comparison(
        "valuation",
        ["000001.SZ"],
        ["akshare", "tushare"],
        start_date="2026-08-01",
        end_date="2026-08-08",
        count=5,
        adjust="qfq",
    )
    _, method, _, _, kwargs = fake_fetch[0]
    assert method == "get_valuation"
    assert kwargs == {"start_date": "2026-08-01", "end_date": "2026-08-08"}


def test_finance_indicators_no_date_kwargs_when_omitted(fake_fetch):
    """spot_check_finance 的调用形态：不传日期，kwargs 应为空。"""
    run_comparison("finance_indicators", ["000001.SZ"], ["akshare", "tushare"])
    _, method, _, _, kwargs = fake_fetch[0]
    assert method == "get_finance_indicators"
    assert kwargs == {}


def test_per_source_timeout_is_threaded_through(fake_fetch):
    """score_accuracy 的调用形态：per_source_timeout=20 而非默认值 25。"""
    run_comparison(
        "stock_daily",
        ["000001.SZ"],
        ["akshare"],
        end_date="2026-08-08",
        count=5,
        per_source_timeout=20,
    )
    _, _, _, timeout, _ = fake_fetch[0]
    assert timeout == 20


def test_one_summary_per_symbol_in_order(fake_fetch):
    """返回值与输入 symbols 一一对应、顺序一致（调用方靠 zip(symbols, results) 配对）。"""
    symbols = ["000001.SZ", "000002.SZ", "600000.SH"]
    results = run_comparison("stock_daily", symbols, ["akshare", "tushare"], count=5)
    assert [s.symbol for s in results] == symbols
    assert len(fake_fetch) == 3


def test_sources_none_falls_back_to_registry(monkeypatch, fake_fetch):
    """sources=None 时按 registry.get_qa_sources(method) 选源。"""
    monkeypatch.setattr(
        "analysis_v2.data_quality.comparison_runner.registry.get_qa_sources",
        lambda _method: ["only_from_registry"],
    )
    run_comparison("stock_daily", ["000001.SZ"], None, count=5)
    sources_used, *_ = fake_fetch[0]
    assert sources_used == ("only_from_registry",)


def test_explicit_sources_bypass_registry(monkeypatch, fake_fetch):
    """caller 显式传 sources 时不查 registry——匹配 compare/spot_check/validation
    现有调用点（全部自己解出 sources 列表）的行为。"""

    def _boom(_method):
        msg = "registry.get_qa_sources 不该被调用"
        raise AssertionError(msg)

    monkeypatch.setattr(
        "analysis_v2.data_quality.comparison_runner.registry.get_qa_sources", _boom
    )
    run_comparison("stock_daily", ["000001.SZ"], ["akshare", "tushare"], count=5)
    sources_used, *_ = fake_fetch[0]
    assert sources_used == ("akshare", "tushare")


def test_end_to_end_summary_reflects_real_comparator(fake_fetch):
    """run_comparison 返回的是真实 ComparisonSummary（不是 mock），比对逻辑没被绕过。"""
    results = run_comparison(
        "stock_daily", ["000001.SZ"], ["akshare", "tushare"], count=5
    )
    summary = results[0]
    assert summary.comparable is True
    assert summary.total_checks > 0
    assert summary.pass_rate == 1.0
