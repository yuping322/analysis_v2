"""financial 域 Source FETCHERS 的离线测试——不需要真实凭证/网络。

只验证字段重命名/单位换算逻辑本身：构造一个模拟 tushare/akshare SDK 原始
返回列名的假 DataFrame，喂给 FETCHERS 里的函数，检查输出列名/值是否符合
schemas/contracts/financial.py 里对应 TableDef 的 schema。

不测试 _concat_per_symbol 之类的网络编排细节以外的东西（那些已经被
test_domain_dispatch.py 覆盖过一次通用的编排语义）。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.sources._akshare_financial import FETCHERS as AK_FETCHERS
from analysis_v2.data.sources._tushare_financial import FETCHERS as TS_FETCHERS


class _FakePro:
    """伪 tushare pro_api：按方法名返回预先注入的 DataFrame（忽略入参）。"""

    def __init__(self, **method_to_df: pd.DataFrame) -> None:
        self._method_to_df = method_to_df

    def __getattr__(self, name: str):
        df = self._method_to_df.get(name)
        if df is None:
            return lambda **_kwargs: pd.DataFrame()
        return lambda **_kwargs: df.copy()


def test_dividend_fixes_old_adapter_dead_rename():
    """回归测试：旧 adapter 的 col_map 找的是 cash_dividend/stock_dividend/
    stock_split 这几个 key，真实 tushare 返回列是 cash_div/stk_bo_rate/
    stk_co_rate，旧代码的 rename 是死代码。这里验证新实现真的把值搬过去了。
    """
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "end_date": ["20231231"],
            "ann_date": ["20240101"],
            "div_proc": ["实施"],
            "stk_div": [0.0],
            "stk_bo_rate": [0.1],
            "stk_co_rate": [0.2],
            "cash_div": [10.0],
            "cash_div_tax": [11.0],
            "record_date": ["20240201"],
            "ex_date": ["20240202"],
        }
    )
    pro = _FakePro(dividend=raw)
    out = TS_FETCHERS["dividend"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "cash_dividend"] == 10.0
    assert out.loc[0, "stock_dividend"] == 0.1
    assert out.loc[0, "stock_split"] == 0.2
    assert out.loc[0, "ex_date"] == "2024-02-02"
    assert out.loc[0, "_source"] == "tushare"


def test_dividend_drops_rows_without_ex_date():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "cash_div": [10.0],
            "stk_bo_rate": [0.0],
            "stk_co_rate": [0.0],
            "ex_date": [None],
        }
    )
    pro = _FakePro(dividend=raw)
    out = TS_FETCHERS["dividend"](None, pro, None, None, ["600519.SH"], None)
    assert out.empty


def test_dividend_detail_reuses_dividend_endpoint_with_own_target_names():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "div_proc": ["实施"],
            "stk_div": [0.3],
            "stk_bo_rate": [0.1],
            "stk_co_rate": [0.2],
            "cash_div": [10.0],
            "record_date": ["20240201"],
            "ex_date": ["20240202"],
        }
    )
    pro = _FakePro(dividend=raw)
    out = TS_FETCHERS["dividend_detail"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "stock_div"] == 0.3
    assert out.loc[0, "transfer_div"] == 0.1
    assert out.loc[0, "bonus_distribution"] == 0.2
    assert out.loc[0, "cash_div"] == 10.0
    assert out.loc[0, "div_describe"] == "实施"


def test_audit_opinion_maps_auditor_and_opinion_type():
    """回归测试：旧 adapter 从不重命名 audit_agency/audit_result。"""
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "ann_date": ["20240403"],
            "end_date": ["20231231"],
            "audit_result": ["标准无保留意见"],
            "audit_fees": [1200000.0],
            "audit_agency": ["天职国际会计师事务所"],
            "audit_sign": ["唐洪春,刘宗磊"],
        }
    )
    pro = _FakePro(fina_audit=raw)
    out = TS_FETCHERS["audit_opinion"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "auditor"] == "天职国际会计师事务所"
    assert out.loc[0, "opinion_type"] == "标准无保留意见"
    assert out.loc[0, "report_date"] == "20231231"


def test_disclosure_date_maps_pre_date_to_disclosure_date():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "ann_date": ["20240401"],
            "end_date": ["20231231"],
            "pre_date": ["20240315"],
            "actual_date": ["20240403"],
            "modify_date": [None],
        }
    )
    pro = _FakePro(disclosure_date=raw)
    out = TS_FETCHERS["disclosure_date"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "disclosure_date"] == "2024-03-15"
    assert out.loc[0, "actual_date"] == "2024-04-03"
    assert out.loc[0, "report_date"] == "2023-12-31"


def test_financial_income_matches_schema_columns():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "end_date": ["20231231"],
            "ann_date": ["20240401"],
            "report_type": ["1"],
            "revenue": [100.0],
            "n_income": [30.0],
            "basic_eps": [2.5],
        }
    )
    pro = _FakePro(income=raw)
    out = TS_FETCHERS["financial_income"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "operating_revenue"] == 100.0
    assert out.loc[0, "net_profit"] == 30.0
    assert out.loc[0, "eps"] == 2.5
    assert out.loc[0, "report_type"] == "1"
    assert out.loc[0, "pub_date"] == "20240401"


def test_financial_income_filters_non_merged_report_type():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH", "600519.SH"],
            "end_date": ["20231231", "20231231"],
            "report_type": ["1", "4"],
            "revenue": [100.0, 999.0],
        }
    )
    pro = _FakePro(income=raw)
    out = TS_FETCHERS["financial_income"](None, pro, None, None, ["600519.SH"], None)
    assert len(out) == 1
    assert out.loc[0, "operating_revenue"] == 100.0


def test_financial_balance_uses_schema_aligned_target_names():
    """回归测试：旧 adapter 的 _BALANCE_COL_MAP 把 total_nca/total_ncl 映射成
    non_current_assets/non_current_liabilities，跟 schema 实际列名
    total_non_current_assets/total_non_current_liabilities 对不上。"""
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "end_date": ["20231231"],
            "report_type": ["1"],
            "total_nca": [500.0],
            "total_ncl": [50.0],
        }
    )
    pro = _FakePro(balancesheet=raw)
    out = TS_FETCHERS["financial_balance"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "total_non_current_assets"] == 500.0
    assert out.loc[0, "total_non_current_liabilities"] == 50.0


def test_financial_cashflow_uses_schema_aligned_target_names():
    """回归测试：旧 adapter 的 _CASHFLOW_COL_MAP 目标名（net_operate_cash_flow
    等）跟 financial_cashflow schema 实际列名（operating_cf 等）几乎全对不上。
    """
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "end_date": ["20231231"],
            "report_type": ["1"],
            "n_cashflow_act": [10.0],
            "n_cashflow_inv_act": [-5.0],
            "n_cash_flows_fnc_act": [-2.0],
            "n_incr_cash_cash_equ": [3.0],
        }
    )
    pro = _FakePro(cashflow=raw)
    out = TS_FETCHERS["financial_cashflow"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "operating_cf"] == 10.0
    assert out.loc[0, "investing_cf"] == -5.0
    assert out.loc[0, "financing_cf"] == -2.0
    assert out.loc[0, "net_increase_cash"] == 3.0


def test_finance_indicators_converts_percent_to_decimal():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "end_date": ["20231231"],
            "ann_date": ["20240401"],
            "roe": [15.2],
            "grossprofit_margin": [91.5],
            "assets_turn": [0.5],
        }
    )
    pro = _FakePro(fina_indicator=raw)
    out = TS_FETCHERS["finance_indicators"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "roe"] == pytest.approx(0.152)
    assert out.loc[0, "gross_profit_margin"] == pytest.approx(0.915)
    assert out.loc[0, "asset_turnover"] == 0.5


def test_fina_indicator_passes_through_literal_field_names():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH"],
            "end_date": ["20231231"],
            "ann_date": ["20240401"],
            "eps": [50.0],
            "roe": [30.0],
            "debt_to_assets": [0.2],
            "assets_turn": [0.5],
        }
    )
    pro = _FakePro(fina_indicator=raw)
    out = TS_FETCHERS["fina_indicator"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "eps"] == 50.0
    assert out.loc[0, "debt_to_assets"] == 0.2
    assert out.loc[0, "assets_turnover"] == 0.5


def test_revenue_composition_tags_segment_type_per_request():
    """回归测试：旧 adapter 依赖不存在的 bz_type 列来填 segment_type，真实
    fina_mainbz() 返回里没有这一列。新实现改成按 type= 请求参数手工赋值。"""
    call_log: list[str | None] = []

    class _MainbzPro:
        def fina_mainbz(self, ts_code, type, start_date=None, end_date=None):  # noqa: A002
            call_log.append(type)
            return pd.DataFrame(
                {
                    "ts_code": [ts_code],
                    "end_date": ["20231231"],
                    "bz_item": [f"segment-{type}"],
                    "bz_sales": [100.0],
                    "bz_cost": [40.0],
                    "bz_profit": [60.0],
                }
            )

    out = TS_FETCHERS["revenue_composition"](
        None, _MainbzPro(), None, None, ["600519.SH"], None
    )
    assert set(call_log) == {"P", "D", "I"}
    assert set(out["segment_type"]) == {"product", "district", "industry"}
    assert out.loc[out["segment_type"] == "product", "revenue"].iloc[0] == 100.0
    assert "revenue_ratio" not in out.columns  # fina_mainbz 不提供，不生造


def test_analyst_forecast_maps_report_date():
    raw = pd.DataFrame(
        {
            "ts_code": ["600519.SH", "600519.SH"],
            "report_date": ["20231231", "20231231"],
            "org_name": ["中信证券", "中金公司"],
            "eps": [48.0, 52.0],
        }
    )
    pro = _FakePro(report_rc=raw)
    out = TS_FETCHERS["analyst_forecast"](None, pro, None, None, ["600519.SH"], None)
    assert out.loc[0, "report_date"] == "2023-12-31"
    assert out.loc[0, "eps_mean"] == 50.0
    assert out.loc[0, "num_analysts"] == 2


class _FakeAkshareSource:
    name = "akshare_sina"


def test_akshare_dividend_maps_chinese_columns(monkeypatch):
    import types

    fake_ak = types.SimpleNamespace()

    def _fake_dividend_detail(symbol, indicator):
        assert indicator == "分红"
        return pd.DataFrame(
            {
                "除权除息日": ["2024-02-02"],
                "派息": [10.0],
                "送股": [0.1],
                "转增": [0.2],
            }
        )

    fake_ak.stock_history_dividend_detail = _fake_dividend_detail
    monkeypatch.setitem(__import__("sys").modules, "akshare", fake_ak)

    out = AK_FETCHERS["dividend"](_FakeAkshareSource(), None, None, ["600519.SH"], None)
    assert out.loc[0, "symbol"] == "600519.SH"
    assert out.loc[0, "ex_date"] == "2024-02-02"
    assert out.loc[0, "cash_dividend"] == 10.0
    assert out.loc[0, "stock_dividend"] == 0.1
    assert out.loc[0, "stock_split"] == 0.2
    assert out.loc[0, "_source"] == "akshare_sina"
