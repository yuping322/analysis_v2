"""Step 1（`_default_reader` 扩展）+ Step 3（domains/financial.py、
domains/valuation.py、domains/auxiliary.py）的离线测试。

见 docs/plans/data_v2_migration_plan_20260803.md 读路径准备阶段执行记录。
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from analysis_v2.data_v2 import build_view
from analysis_v2.data_v2.domains.auxiliary import AuxiliaryDataMixin
from analysis_v2.data_v2.domains.financial import FinancialDataMixin
from analysis_v2.data_v2.domains.valuation import ValuationDataMixin
from analysis_v2.schemas.base import SyncSpec, TableDef

STOCK_DAILY = TableDef(
    name="stock_daily",
    schema={
        "symbol": "string",
        "date": "date",
        "close": "float64",
        "adjust": "string",
        "_source": "string",
    },
    primary_key=["symbol", "date", "adjust"],
    partition_by="date",
    sync=(SyncSpec(plan="daily", stage=1),),
    source="remote",
    custom_storage=False,
)


def _write(view, table, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    for date, part in df.groupby("date"):
        view.manager.upsert_write(table, part, partition_value=date)


def test_symbol_variant_normalization_matches_stored_format(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write(
        view,
        "stock_daily",
        [{"symbol": "sz000001", "date": "2026-08-03", "close": 10.0, "adjust": "qfq"}],
    )
    got = view.get_stock_daily(symbol="000001.SZ", adjust="qfq")
    assert len(got) == 1, "sz000001 应该能被 000001.SZ 的变体匹配查到"


def test_adjust_filters_via_primary_key_extra_column(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write(
        view,
        "stock_daily",
        [
            {
                "symbol": "000001.SZ",
                "date": "2026-08-03",
                "close": 10.0,
                "adjust": "qfq",
            },
            {
                "symbol": "000001.SZ",
                "date": "2026-08-03",
                "close": 99.0,
                "adjust": "hfq",
            },
        ],
    )
    got = view.get_stock_daily(symbol="000001.SZ", adjust="qfq")
    assert len(got) == 1
    assert got["close"].iloc[0] == 10.0


def test_count_takes_last_n_rows_per_entity(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    rows = [
        {
            "symbol": "000001.SZ",
            "date": f"2026-08-{d:02d}",
            "close": float(d),
            "adjust": "qfq",
        }
        for d in range(1, 6)
    ]
    _write(view, "stock_daily", rows)
    got = view.get_stock_daily(symbol="000001.SZ", adjust="qfq", count=2)
    assert list(got["close"]) == [4.0, 5.0]


def test_date_column_set_as_datetime_index(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write(
        view,
        "stock_daily",
        [{"symbol": "000001.SZ", "date": "2026-08-03", "close": 10.0, "adjust": "qfq"}],
    )
    got = view.get_stock_daily(symbol="000001.SZ", adjust="qfq")
    assert isinstance(got.index, pd.DatetimeIndex)
    assert got.index[0] == pd.Timestamp("2026-08-03")


def test_missing_data_logs_hint_when_table_never_downloaded(tmp_path, caplog):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        got = view.get_stock_daily(symbol="000001.SZ")
    assert got.empty
    assert "sync" in caplog.text
    assert "stock_daily" in caplog.text


def test_missing_data_no_warning_when_table_has_data_but_query_is_empty(
    tmp_path, caplog
):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write(
        view,
        "stock_daily",
        [{"symbol": "000001.SZ", "date": "2026-08-03", "close": 10.0, "adjust": "qfq"}],
    )
    with caplog.at_level(logging.WARNING):
        got = view.get_stock_daily(symbol="999999.SZ")
    assert got.empty
    assert "本地没有表" not in caplog.text


def test_get_valuation_domain_override_reads_stock_valuation_table(tmp_path):
    from analysis_v2.schemas.contracts.valuation import TABLES as VAL_TABLES

    td = next(t for t in VAL_TABLES if t.name == "stock_valuation")
    view = build_view([td], base_dir=tmp_path, mixins=[ValuationDataMixin])
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "date": ["2026-08-03"],
            "pe_ratio": [10.0],
            "_source": ["mock"],
        }
    )
    view.manager.upsert_write("stock_valuation", df, partition_value="2026-08-03")
    got = view.get_valuation(symbol="000001.SZ", end_date="2026-08-03")
    assert len(got) == 1
    assert got["pe_ratio"].iloc[0] == 10.0


def test_get_financial_domain_override_dispatches_by_table_name(tmp_path):
    from analysis_v2.schemas.contracts.financial import TABLES as FIN_TABLES

    td = next(t for t in FIN_TABLES if t.name == "financial_income")
    view = build_view([td], base_dir=tmp_path, mixins=[FinancialDataMixin])
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": ["2026-06-30"],
            "report_type": ["quarterly"],
            "revenue": [100.0],
            "_source": ["mock"],
        }
    )
    view.manager.upsert_write("financial_income", df, partition_value="2026-06-30")
    got = view.get_financial(symbol="000001.SZ", table="income", period="quarterly")
    assert len(got) == 1
    assert got["revenue"].iloc[0] == 100.0


def test_get_financial_falls_back_to_unfiltered_when_period_absent(tmp_path):
    from analysis_v2.schemas.contracts.financial import TABLES as FIN_TABLES

    td = next(t for t in FIN_TABLES if t.name == "financial_income")
    view = build_view([td], base_dir=tmp_path, mixins=[FinancialDataMixin])
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": ["2026-06-30"],
            "report_type": ["annual"],
            "revenue": [100.0],
            "_source": ["mock"],
        }
    )
    view.manager.upsert_write("financial_income", df, partition_value="2026-06-30")
    got = view.get_financial(symbol="000001.SZ", table="income", period="quarterly")
    assert len(got) == 1, "请求 quarterly 没数据时应该退化成不过滤 report_type"


def test_get_trading_calendar_returns_datetime_index(tmp_path):
    from analysis_v2.schemas.contracts.auxiliary import TABLES as AUX_TABLES

    td = next(t for t in AUX_TABLES if t.name == "trading_calendar")
    view = build_view([td], base_dir=tmp_path, mixins=[AuxiliaryDataMixin])
    df = pd.DataFrame(
        {
            "date": ["2026-08-03", "2026-08-04"],
            "is_trading_day": [True, True],
            "fetch_date": ["2026-08-04", "2026-08-04"],
            "_source": ["mock", "mock"],
        }
    )
    view.manager.upsert_write("trading_calendar", df, partition_value="2026-08-04")
    got = view.get_trading_calendar(start_date="2026-08-03", end_date="2026-08-04")
    assert isinstance(got, pd.DatetimeIndex)
    assert list(got) == [pd.Timestamp("2026-08-03"), pd.Timestamp("2026-08-04")]


def test_get_st_stocks_domain_override_dispatches_to_st_history_table(tmp_path):
    from analysis_v2.schemas.contracts.concept import TABLES as CONCEPT_TABLES

    td = next(t for t in CONCEPT_TABLES if t.name == "st_history")
    view = build_view([td], base_dir=tmp_path, mixins=[AuxiliaryDataMixin])
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "date": ["2026-08-03", "2026-08-03"],
            "st_type": ["ST", ""],
            "is_st": [True, False],
            "_source": ["mock", "mock"],
        }
    )
    view.manager.upsert_write("st_history", df, partition_value="2026-08-03")
    got = view.get_st_stocks()
    assert got == ["000001.SZ"]


def test_unmatched_mixin_method_name_still_wins_over_missing_table(tmp_path):
    """`get_valuation` 没有对应名字的 TableDef（真实表叫 stock_valuation），
    mixin 覆盖必须先于"按名字找表"生效，否则会在查到 override 之前就因为
    找不到表而抛 AttributeError（真实 bug，见 View.__getattr__ 顺序修正）。
    """
    from analysis_v2.schemas.contracts.valuation import TABLES as VAL_TABLES

    td = next(t for t in VAL_TABLES if t.name == "stock_valuation")
    view = build_view([td], base_dir=tmp_path, mixins=[ValuationDataMixin])
    got = view.get_valuation(symbol="000001.SZ")
    assert got.empty
