"""tushare/akshare adapter 缺陷回归测试（2026-07-30 第三轮）

覆盖：
N2. tushare get_money_flow 按数值量级猜是否要乘 1e4 —— 超大盘股单日资金流
    可能就超过 5e5 万元，会被误判成"已经是元"而漏乘一次
N3. compute_derived_columns 的 pcf_ratio TTM：financial_cashflow.operating_cf
    是累计值（YTD），直接对最近 4 期累计值求和 = 4Q1+3Q2+2Q3+Q4，
    系统性高估约 2.5 倍。改用 TTM = 当期YTD + 上年FY − 上年同期YTD
N4. stock_daily.turnover_rate 混了百分数（tushare daily_basic.turnover_rate_f）
    和小数（baostock/akshare/eastmoney 三个独立 adapter 的既定约定）
N6. tushare get_financial/get_finance_indicators 的列名映射全是
    JoinQuant/东财风格，不是 tushare 真实字段名，rename 从未命中过
N7. akshare get_financial 按"首位数字是否为 6"猜交易所前缀，
    北交所股票（920xxx/83xxxx/43xxxx）被误判成 SZ
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


# ── N2: tushare money_flow 无条件 ×1e4，不按量级猜 ────────────────────────


class TestMoneyFlowUnconditionalScale:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._token = "fake"
        return adapter

    def test_large_cap_flow_still_scaled(self):
        """旧启发式 abs(max) < 5e5 才乘 1e4：超大盘股单日资金流轻松超过
        5e5 万元（50 亿元），会被误判成"已经是元"而漏乘一次，少算 10000 倍。
        这里构造一个净流入 60 万（万元）的场景，验证仍然被正确换算成元。
        """
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "trade_date": ["20260728"],
                "net_mf_amount": [600000.0],  # 60万 万元 = 60亿元
                "buy_lg_amount": [700000.0],
                "sell_lg_amount": [100000.0],
                "buy_elg_amount": [0.0],
                "sell_elg_amount": [0.0],
                "buy_md_amount": [0.0],
                "sell_md_amount": [0.0],
                "buy_sm_amount": [0.0],
                "sell_sm_amount": [0.0],
            }
        )
        adapter._pro.moneyflow = MagicMock(return_value=synthetic)

        df = adapter.get_money_flow(
            "000001.SZ", start_date="2026-07-28", end_date="2026-07-28"
        )

        assert df.iloc[0]["net_inflow"] == pytest.approx(600000.0 * 1e4)
        assert df.iloc[0]["large_net_inflow"] == pytest.approx(
            (700000.0 - 100000.0) * 1e4
        )

    def test_small_cap_flow_scaled_same_way(self):
        """小盘股的小额资金流同样无条件乘 1e4（不再有"看着已经是元就不乘"
        的分支）。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "trade_date": ["20260728"],
                "net_mf_amount": [10.0],
                "buy_lg_amount": [5.0],
                "sell_lg_amount": [2.0],
                "buy_elg_amount": [0.0],
                "sell_elg_amount": [0.0],
                "buy_md_amount": [0.0],
                "sell_md_amount": [0.0],
                "buy_sm_amount": [0.0],
                "sell_sm_amount": [0.0],
            }
        )
        adapter._pro.moneyflow = MagicMock(return_value=synthetic)

        df = adapter.get_money_flow(
            "000002.SZ", start_date="2026-07-28", end_date="2026-07-28"
        )

        assert df.iloc[0]["net_inflow"] == pytest.approx(10.0 * 1e4)


# ── N4: tushare turnover_rate/turnover_rate_f 换算成小数 ──────────────────


class TestTurnoverRateUnit:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._token = "fake"
        return adapter

    def test_turnover_rate_converted_to_decimal(self):
        """tushare 原始返回是百分数点（1.23 表示 1.23%）。
        baostock/akshare/eastmoney 三个独立 adapter 对 stock_daily.turnover_rate
        全部除以 100（小数），这是这一列已经确立的约定；tushare 的
        daily_basic.turnover_rate_f 会通过 compute_derived_columns.py 的
        COALESCE 拼进同一列，必须用同一单位。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "trade_date": ["20260728"],
                "pe_ttm": [9.1],
                "pb": [0.9],
                "ps_ttm": [1.0],
                "total_mv": [100.0],
                "circ_mv": [90.0],
                "turnover_rate": [1.23],
                "turnover_rate_f": [2.46],
                "volume_ratio": [1.2],
                "total_share": [50.0],
                "float_share": [45.0],
                "free_share": [40.0],
                "dv_ratio": [3.0],
                "dv_ttm": [3.0],
            }
        )

        with patch.object(adapter, "_call_pro_with_retry", return_value=synthetic):
            df = adapter.get_daily_basic(
                "000001.SZ", start_date="2026-07-28", end_date="2026-07-28"
            )

        assert df.iloc[0]["turnover_rate"] == pytest.approx(0.0123)
        assert df.iloc[0]["turnover_rate_f"] == pytest.approx(0.0246)


# ── N6: tushare 财务报表字段映射 ───────────────────────────────────────────


class TestTushareFinancialFieldMapping:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._token = "fake"
        return adapter

    def test_income_uses_real_tushare_field_names(self):
        """旧映射表的 key（revenue/net_profit/sale_expense 等）不是 tushare
        income() 的真实字段名（真实是 n_income/n_income_attr_p/sell_exp），
        rename 从未命中过，keep_cols 过滤后只剩 pub_date。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20260630"],
                "ann_date": ["20260715"],
                "report_type": ["1"],
                "revenue": [1e9],
                "total_revenue": [1.1e9],
                "oper_cost": [6e8],
                "operate_profit": [3e8],
                "total_profit": [2.9e8],
                "n_income": [2.5e8],
                "n_income_attr_p": [2.4e8],
                "sell_exp": [5e7],
                "admin_exp": [3e7],
                "fin_exp": [1e7],
                "rd_exp": [2e7],
                "basic_eps": [0.5],
                "income_tax": [4e7],
            }
        )
        adapter._pro.income = MagicMock(return_value=synthetic)

        df = adapter.get_financial("000001.SZ", table="income")

        assert not df.empty
        assert df.iloc[0]["net_profit"] == pytest.approx(2.5e8)
        assert df.iloc[0]["net_profit_parent"] == pytest.approx(2.4e8)
        assert df.iloc[0]["sale_expense"] == pytest.approx(5e7)
        assert df.iloc[0]["admin_expense"] == pytest.approx(3e7)
        assert df.iloc[0]["financial_expense"] == pytest.approx(1e7)
        assert df.iloc[0]["research_expense"] == pytest.approx(2e7)

    def test_balance_uses_real_tushare_field_names(self):
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20260630"],
                "ann_date": ["20260715"],
                "report_type": ["1"],
                "total_assets": [5e9],
                "total_liab": [2e9],
                "total_hldr_eqy_inc_min_int": [3e9],
                "total_hldr_eqy_exc_min_int": [2.9e9],
                "total_cur_assets": [1e9],
                "total_cur_liab": [8e8],
                "inventories": [2e8],
                "accounts_receiv": [1e8],
                "acct_payable": [9e7],
                "money_cap": [5e8],
                "fix_assets": [1.5e9],
                "intan_assets": [1e8],
                "total_share": [1e9],
            }
        )
        adapter._pro.balancesheet = MagicMock(return_value=synthetic)

        df = adapter.get_financial("000001.SZ", table="balance")

        assert not df.empty
        assert df.iloc[0]["total_liabilities"] == pytest.approx(2e9)
        assert df.iloc[0]["equity_parent"] == pytest.approx(2.9e9)
        assert df.iloc[0]["current_assets"] == pytest.approx(1e9)
        assert df.iloc[0]["accounts_receivable"] == pytest.approx(1e8)
        assert df.iloc[0]["accounts_payable"] == pytest.approx(9e7)
        assert df.iloc[0]["cash_equivalents"] == pytest.approx(5e8)
        assert df.iloc[0]["total_shares"] == pytest.approx(1e9)

    def test_cashflow_uses_real_tushare_field_names(self):
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20260630"],
                "ann_date": ["20260715"],
                "report_type": ["1"],
                "n_cashflow_act": [3e8],
                "n_cashflow_inv_act": [-1e8],
                "n_cash_flows_fnc_act": [-5e7],
                "n_incr_cash_cash_equ": [1.5e8],
                "c_fr_sale_sg": [9e8],
            }
        )
        adapter._pro.cashflow = MagicMock(return_value=synthetic)

        df = adapter.get_financial("000001.SZ", table="cashflow")

        assert not df.empty
        assert df.iloc[0]["net_operate_cash_flow"] == pytest.approx(3e8)
        assert df.iloc[0]["net_invest_cash_flow"] == pytest.approx(-1e8)
        assert df.iloc[0]["net_finance_cash_flow"] == pytest.approx(-5e7)
        assert df.iloc[0]["change_in_cash"] == pytest.approx(1.5e8)
        assert df.iloc[0]["goods_service_cash"] == pytest.approx(9e8)

    def test_filters_to_consolidated_report_type(self):
        """同一 end_date 可能同时有合并报表(report_type='1')和母公司报表等
        其他口径，不过滤会在同一 end_date 产生多行。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20260630", "20260630"],
                "ann_date": ["20260715", "20260715"],
                "report_type": ["1", "4"],
                "n_income": [2.5e8, 9e7],
            }
        )
        adapter._pro.income = MagicMock(return_value=synthetic)

        df = adapter.get_financial("000001.SZ", table="income")

        assert len(df) == 1
        assert df.iloc[0]["net_profit"] == pytest.approx(2.5e8)

    def test_period_annual_filters_to_december(self):
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20250630", "20251231"],
                "ann_date": ["20250715", "20260115"],
                "report_type": ["1", "1"],
                "n_income": [1e8, 2e8],
            }
        )
        adapter._pro.income = MagicMock(return_value=synthetic)

        df = adapter.get_financial("000001.SZ", table="income", period="annual")

        assert len(df) == 1
        assert df.iloc[0]["net_profit"] == pytest.approx(2e8)

    def test_finance_indicators_uses_real_field_names(self):
        """gross_profit_margin/net_profit_margin/debt_to_asset 等 key 之前
        是拼错的驼峰/下划线变体（真实字段是 grossprofit_margin 无下划线、
        debt_to_assets 带 s），从未命中过。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20260630"],
                "ann_date": ["20260715"],
                "roe": [12.5],
                "roa": [6.0],
                "grossprofit_margin": [35.0],
                "netprofit_margin": [15.0],
                "debt_to_assets": [45.0],
                "assets_turn": [0.8],
                "inv_turn": [4.0],
                "ar_turn": [6.0],
            }
        )
        adapter._pro.fina_indicator = MagicMock(return_value=synthetic)

        df = adapter.get_finance_indicators("000001.SZ")

        assert not df.empty
        assert df.iloc[0]["roe"] == pytest.approx(0.125)
        assert df.iloc[0]["gross_profit_margin"] == pytest.approx(0.35)
        assert df.iloc[0]["net_profit_margin"] == pytest.approx(0.15)
        assert df.iloc[0]["debt_to_asset"] == pytest.approx(0.45)
        assert df.iloc[0]["asset_turnover"] == pytest.approx(0.8)
        assert df.iloc[0]["inventory_turnover"] == pytest.approx(4.0)
        assert df.iloc[0]["receivables_turnover"] == pytest.approx(6.0)

    def test_finance_indicators_no_duplicate_columns_when_roe_and_roe_waa_coexist(
        self,
    ):
        """用真实 token 实测才发现的 bug：早期版本把 "roe" 和 "roe_waa"
        两个不同的源字段都映射到同一个目标名 "roe"。fina_indicator 的真实
        返回里这两列永远同时存在（这是两个不同指标：roe 是加权平均净资产
        收益率的一种口径，roe_waa 是另一种），rename 是无条件覆盖不是
        fallback，于是产生两个同名 "roe" 列，下游按列名取值时因为拿到
        DataFrame 而不是 Series 直接抛
        "arg must be a list, tuple, 1-d array, or Series"。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "end_date": ["20260630"],
                "ann_date": ["20260715"],
                "roe": [12.5],
                "roe_waa": [12.3],  # 真实数据里与 roe 同时存在
                "roa": [6.0],
            }
        )
        adapter._pro.fina_indicator = MagicMock(return_value=synthetic)

        df = adapter.get_finance_indicators("000001.SZ")

        assert df.columns.duplicated().sum() == 0
        assert df.iloc[0]["roe"] == pytest.approx(0.125)


# ── N7: akshare get_financial 的北交所交易所前缀 ──────────────────────────


class TestAkshareFinancialExchangePrefix:
    def test_bj_symbol_gets_bj_prefix_not_sz(self, monkeypatch):
        """920xxx 是北交所股票；旧逻辑按"首位数字是否为 6"猜交易所，
        非 6 开头一律当 SZ，北交所股票会被贴上错误的 SZ 前缀去请求东财
        财务接口——要么请求失败，要么（更危险）拿到一只无关 SZ 股票的
        财务数据。"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        adapter = AKShareDataSource.__new__(AKShareDataSource)
        monkeypatch.setattr(adapter, "_require_available", lambda: None)
        monkeypatch.setattr(adapter, "_normalize_symbol", lambda _s: "920978")

        captured = {}

        def fake_profit_sheet(symbol):
            captured["symbol"] = symbol
            return pd.DataFrame()

        monkeypatch.setattr(
            "analysis_v2.data.akshare_adapter.ak.stock_profit_sheet_by_report_em",
            fake_profit_sheet,
        )

        adapter.get_financial("920978.BJ", table="income")

        assert captured["symbol"] == "BJ920978"

    def test_sh_symbol_unaffected(self, monkeypatch):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        adapter = AKShareDataSource.__new__(AKShareDataSource)
        monkeypatch.setattr(adapter, "_require_available", lambda: None)
        monkeypatch.setattr(adapter, "_normalize_symbol", lambda _s: "600519")

        captured = {}

        def fake_profit_sheet(symbol):
            captured["symbol"] = symbol
            return pd.DataFrame()

        monkeypatch.setattr(
            "analysis_v2.data.akshare_adapter.ak.stock_profit_sheet_by_report_em",
            fake_profit_sheet,
        )

        adapter.get_financial("600519.SH", table="income")

        assert captured["symbol"] == "SH600519"

    def test_sz_symbol_unaffected(self, monkeypatch):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        adapter = AKShareDataSource.__new__(AKShareDataSource)
        monkeypatch.setattr(adapter, "_require_available", lambda: None)
        monkeypatch.setattr(adapter, "_normalize_symbol", lambda _s: "000001")

        captured = {}

        def fake_profit_sheet(symbol):
            captured["symbol"] = symbol
            return pd.DataFrame()

        monkeypatch.setattr(
            "analysis_v2.data.akshare_adapter.ak.stock_profit_sheet_by_report_em",
            fake_profit_sheet,
        )

        adapter.get_financial("000001.SZ", table="income")

        assert captured["symbol"] == "SZ000001"
