"""`analysis-v2 data meta describe <table>` 的冒烟测试。

见 docs/design/table_contract_dispatch_consolidation_20260902.md Step 4——
这条命令是"一处看完一张表"这个诉求的落地方式：反查已有的 TableDef/domains
覆盖/source fetcher 三份注册表，不引入新数据源。冒烟测试对全部 107 张表各
跑一遍文本和 JSON 两种输出形状，兜住 `inspect` 在被 staticmethod/闭包包装
的 fetcher 上的边界情况。
"""

from __future__ import annotations

import argparse

from analysis_v2.cli_commands.data import _cmd_meta_describe
from analysis_v2.data import build_production_view


def _all_table_names() -> list[str]:
    return sorted(build_production_view()._table_defs)


def test_describe_runs_for_every_table_text_mode(capsys):
    failures: list[tuple[str, str]] = []
    for name in _all_table_names():
        try:
            rc = _cmd_meta_describe(argparse.Namespace(table=name, json=False))
        except Exception as e:  # 冒烟测试要收集全部失败，不是只报第一个
            failures.append((name, f"{type(e).__name__}: {e}"))
            continue
        if rc != 0:
            failures.append((name, f"rc={rc}"))
    assert not failures, f"以下表 describe 时异常：{failures}"


def test_describe_runs_for_every_table_json_mode(capsys):
    failures: list[tuple[str, str]] = []
    for name in _all_table_names():
        try:
            rc = _cmd_meta_describe(argparse.Namespace(table=name, json=True))
        except Exception as e:
            failures.append((name, f"{type(e).__name__}: {e}"))
            continue
        if rc != 0:
            failures.append((name, f"rc={rc}"))
    assert not failures, f"以下表 --json describe 时异常：{failures}"


def test_describe_reports_domains_override_for_stock_daily(capsys):
    """形状 1：读/写都有 domains 覆盖（market.py::get_stock_daily +
    fetch_stock_daily）。"""
    rc = _cmd_meta_describe(argparse.Namespace(table="stock_daily", json=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert "domains/market.py" in out
    assert "[domains 覆盖]" in out
    assert "fetch_stock_daily" in out


def test_describe_reports_one_to_many_provider_method_for_financial(capsys):
    """形状 2：一对多 provider_method（三张 financial 表共用 get_financial，
    见 mixin.py::_INTENTIONAL_SHADOWS）——默认读方法和 domains 覆盖都要
    出现在同一张表的输出里。"""
    rc = _cmd_meta_describe(argparse.Namespace(table="financial_income", json=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert "get_financial_income" in out
    assert "get_financial" in out
    assert "[domains 覆盖]" in out


def test_describe_reports_no_fetcher_for_sentiment_tables(capsys):
    """形状 3：有 sync 计划但没有任何 source fetcher（B4，见设计文档）——
    describe 要如实显示"（无）"，不能假装有实现。"""
    rc = _cmd_meta_describe(
        argparse.Namespace(table="industry_news_sentiment", json=False)
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "tushare  （无）" in out
    assert "akshare  （无）" in out


def test_describe_unknown_table_returns_nonzero(capsys):
    rc = _cmd_meta_describe(argparse.Namespace(table="not_a_real_table", json=False))
    out = capsys.readouterr().out
    assert rc == 1
    assert "未知表" in out
