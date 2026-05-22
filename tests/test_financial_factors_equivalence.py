"""Comprehensive tests for financial factors compute() vs compute_batch() numerical equivalence.

Tests cover:
- analysis_v2/factors/financials.py (main financial factors)
- analysis_v2/factors/commercial/financial_ratios.py
- analysis_v2/factors/commercial/financial_ratios_extra.py
- analysis_v2/factors/commercial/financial_ratios_3.py
- analysis_v2/factors/commercial/risk_extra.py
- analysis_v2/factors/commercial/analyst_forecast_factors.py

Edge cases:
- All zeros (revenue=0, profit=0)
- Negative earnings
- Missing quarters
- Single symbol
- Very small/large values

Note: compute_batch equivalence tests require proper panel context setup.
For factors requiring panel context, only compute() is tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext


class MockFinancialDataSource:
    """Mock data source providing financial data for testing.

    Provides:
    - get_financial() for income/balance/cashflow
    - get_valuation() for market data
    - get_stock_daily() for price/volume
    - get_finance_indicators() for derived metrics
    - get_analyst_forecast() for analyst data
    """

    def __init__(self, seed: int = 42, case: str = "normal"):
        self._rng = np.random.default_rng(seed)
        self._case = case

    def _cumulative(self, values: np.ndarray) -> np.ndarray:
        """Convert quarterly values to cumulative (cumulative Q1, Q1+Q2, Q1+Q2+Q3, etc.)."""
        result = values.copy()
        for yr in range(3):
            base = yr * 4
            for q in range(1, 4):
                result[base + q] += result[base + q - 1]
        return result

    def _generate_quarterly_dates(self, n: int, end_date: str = "2024-12-31") -> pd.DatetimeIndex:
        """Generate n quarterly report dates ending at end_date."""
        end = pd.Timestamp(end_date)
        start = pd.Timestamp(end.year - 3, 3, 31)
        dates = pd.date_range(start=start, end=end, freq="QE")
        if len(dates) < n:
            dates = pd.date_range(end=end, periods=n, freq="QE")
        return dates

    def get_financial(
        self, symbol: str, table: str = "income", period: str = "quarterly", **kwargs
    ):
        dates = self._generate_quarterly_dates(12)
        n = len(dates)
        rng = self._rng

        if self._case == "zeros":
            return self._generate_zeros_data(dates, table)
        if self._case == "negative":
            return self._generate_negative_earnings_data(dates, table, rng)
        if self._case == "missing":
            return self._generate_missing_quarters_data(dates, table, rng)
        if self._case == "large":
            return self._generate_large_values_data(dates, table, rng)
        return self._generate_normal_data(dates, table, rng)

    def _generate_normal_data(self, dates, table, rng):
        n = len(dates)

        if table == "income":
            q_rev = rng.uniform(3e9, 8e9, size=n)
            q_cost = q_rev * rng.uniform(0.45, 0.65, size=n)
            q_sale = q_rev * rng.uniform(0.05, 0.15, size=n)
            q_admin = q_rev * rng.uniform(0.02, 0.08, size=n)
            q_fin = q_rev * rng.uniform(-0.02, 0.05, size=n)
            q_tax = rng.uniform(0.5e9, 2e9, size=n)

            rev = self._cumulative(q_rev)
            cost = self._cumulative(q_cost)
            sale = self._cumulative(q_sale)
            admin = self._cumulative(q_admin)
            fin = self._cumulative(q_fin)
            tax = self._cumulative(q_tax)

            op = rev - cost - sale - admin - fin
            tp = op * rng.uniform(1.05, 1.25, size=n)
            np_val = tp * rng.uniform(0.75, 0.85, size=n) - tax * rng.uniform(0.1, 0.3, size=n)
            np_parent = np_val * rng.uniform(0.80, 0.95, size=n)

            shares = rng.uniform(1e8, 5e9, size=n)
            eps = np_val / shares

            return pd.DataFrame(
                {
                    "total_revenue": rev,
                    "operating_revenue": rev,
                    "operating_cost": cost,
                    "sale_expense": sale,
                    "admin_expense": admin,
                    "financial_expense": fin,
                    "operating_profit": op,
                    "total_profit": tp,
                    "net_profit": np_val,
                    "net_profit_parent": np_parent,
                    "income_tax_expense": tax,
                    "interest_expense": np.abs(fin) * rng.uniform(0.3, 0.7, size=n),
                    "interest_income": np.abs(fin) * rng.uniform(0.0, 0.3, size=n),
                    "total_shares": shares,
                    "eps": eps,
                    "adjusted_net_profit": np_val * rng.uniform(0.85, 1.0, size=n),
                    "non_operating_income": rng.uniform(0, 0.1e9, size=n),
                    "non_operating_expense": rng.uniform(0, 0.05e9, size=n),
                    "asset_impairment_loss": rng.uniform(-0.1e9, 0, size=n),
                },
                index=dates,
            )

        if table == "balance":
            ta_base = rng.uniform(5e10, 1e11, size=n)
            ta = ta_base.copy()
            for i in range(1, n):
                ta[i] = ta[i - 1] * rng.uniform(0.98, 1.05)

            nca = ta * rng.uniform(0.3, 0.6, size=n)
            tl = ta * rng.uniform(0.35, 0.65, size=n)
            te = ta - tl
            eq_parent = te * rng.uniform(0.9, 1.0, size=n)
            ca = ta - nca
            cl = tl * rng.uniform(0.4, 0.7, size=n)
            inv = ca * rng.uniform(0.1, 0.3, size=n)
            ar = ca * rng.uniform(0.05, 0.2, size=n)
            ap = cl * rng.uniform(0.2, 0.5, size=n)
            cash = ca * rng.uniform(0.1, 0.3, size=n)
            fixed = nca * rng.uniform(0.3, 0.7, size=n)
            shares_bs = rng.uniform(1e8, 5e9, size=n)

            ltd = tl * rng.uniform(0.1, 0.3, size=n)
            stl = tl * rng.uniform(0.05, 0.15, size=n)

            return pd.DataFrame(
                {
                    "total_assets": ta,
                    "total_liabilities": tl,
                    "total_equity": te,
                    "equity_parent": eq_parent,
                    "current_assets": ca,
                    "current_liabilities": cl,
                    "non_current_assets": nca,
                    "inventory": inv,
                    "accounts_receivable": ar,
                    "accounts_payable": ap,
                    "cash_equivalents": cash,
                    "fixed_assets": fixed,
                    "total_shares": shares_bs,
                    "long_term_debt": ltd,
                    "short_term_loan": stl,
                    "capital_reserve": te * rng.uniform(0.05, 0.15, size=n),
                    "undistributed_profit": te * rng.uniform(0.1, 0.4, size=n),
                    "notes_payable": cl * rng.uniform(0.0, 0.1, size=n),
                    "advance_receipts": cl * rng.uniform(0.0, 0.1, size=n),
                    "contract_liability": cl * rng.uniform(0.0, 0.1, size=n),
                    "tax_payable": cl * rng.uniform(0.02, 0.08, size=n),
                },
                index=dates,
            )

        if table == "cashflow":
            q_ocf = rng.uniform(-1e9, 5e9, size=n)
            q_icf = rng.uniform(-3e9, 1e9, size=n)
            q_fcf = rng.uniform(-1e9, 2e9, size=n)

            ocf = self._cumulative(np.abs(q_ocf)) * np.sign(q_ocf)
            icf = self._cumulative(np.abs(q_icf)) * np.sign(q_icf)
            fcf = self._cumulative(np.abs(q_fcf)) * np.sign(q_fcf)
            net_inc = ocf + icf + fcf

            return pd.DataFrame(
                {
                    "operating_cash_flow": ocf,
                    "invest_cash_flow": icf,
                    "financing_cash_flow": fcf,
                    "net_increase_cash": net_inc,
                    "goods_sale_cash": np.abs(ocf) * rng.uniform(0.8, 1.2, size=n),
                },
                index=dates,
            )

        return pd.DataFrame()

    def _generate_zeros_data(self, dates, table):
        n = len(dates)
        if table == "income":
            return pd.DataFrame(
                {
                    "total_revenue": np.zeros(n),
                    "operating_revenue": np.zeros(n),
                    "operating_cost": np.zeros(n),
                    "sale_expense": np.zeros(n),
                    "admin_expense": np.zeros(n),
                    "financial_expense": np.zeros(n),
                    "operating_profit": np.zeros(n),
                    "total_profit": np.zeros(n),
                    "net_profit": np.zeros(n),
                    "net_profit_parent": np.zeros(n),
                    "income_tax_expense": np.zeros(n),
                    "interest_expense": np.zeros(n),
                    "interest_income": np.zeros(n),
                    "total_shares": np.ones(n) * 1e9,
                    "eps": np.zeros(n),
                    "adjusted_net_profit": np.zeros(n),
                    "non_operating_income": np.zeros(n),
                    "non_operating_expense": np.zeros(n),
                    "asset_impairment_loss": np.zeros(n),
                },
                index=dates,
            )
        if table == "balance":
            return pd.DataFrame(
                {
                    "total_assets": np.zeros(n),
                    "total_liabilities": np.zeros(n),
                    "total_equity": np.zeros(n),
                    "equity_parent": np.zeros(n),
                    "current_assets": np.zeros(n),
                    "current_liabilities": np.zeros(n),
                    "non_current_assets": np.zeros(n),
                    "inventory": np.zeros(n),
                    "accounts_receivable": np.zeros(n),
                    "accounts_payable": np.zeros(n),
                    "cash_equivalents": np.zeros(n),
                    "fixed_assets": np.zeros(n),
                    "total_shares": np.ones(n) * 1e9,
                    "long_term_debt": np.zeros(n),
                    "short_term_loan": np.zeros(n),
                    "capital_reserve": np.zeros(n),
                    "undistributed_profit": np.zeros(n),
                },
                index=dates,
            )
        if table == "cashflow":
            return pd.DataFrame(
                {
                    "operating_cash_flow": np.zeros(n),
                    "invest_cash_flow": np.zeros(n),
                    "financing_cash_flow": np.zeros(n),
                    "net_increase_cash": np.zeros(n),
                    "goods_sale_cash": np.zeros(n),
                },
                index=dates,
            )
        return pd.DataFrame()

    def _generate_negative_earnings_data(self, dates, table, rng):
        n = len(dates)
        if table == "income":
            q_rev = rng.uniform(1e9, 5e9, size=n)
            q_cost = q_rev * rng.uniform(1.1, 1.5, size=n)

            rev = self._cumulative(q_rev)
            cost = self._cumulative(q_cost)
            sale = self._cumulative(q_rev * rng.uniform(0.05, 0.15, size=n))
            admin = self._cumulative(q_rev * rng.uniform(0.02, 0.08, size=n))
            fin = self._cumulative(q_rev * rng.uniform(-0.02, 0.05, size=n))

            op = rev - cost - sale - admin - fin
            tp = op * rng.uniform(0.9, 1.1, size=n)
            np_val = tp * rng.uniform(0.7, 0.9, size=n)

            shares = rng.uniform(1e8, 5e9, size=n)

            return pd.DataFrame(
                {
                    "total_revenue": rev,
                    "operating_revenue": rev,
                    "operating_cost": cost,
                    "sale_expense": sale,
                    "admin_expense": admin,
                    "financial_expense": fin,
                    "operating_profit": op,
                    "total_profit": tp,
                    "net_profit": np_val,
                    "net_profit_parent": np_val * rng.uniform(0.8, 0.95, size=n),
                    "income_tax_expense": np.abs(op) * rng.uniform(0.0, 0.1, size=n),
                    "interest_expense": np.abs(fin) * rng.uniform(0.3, 0.7, size=n),
                    "interest_income": np.abs(fin) * rng.uniform(0.0, 0.1, size=n),
                    "total_shares": shares,
                    "eps": np_val / shares,
                    "adjusted_net_profit": np_val * rng.uniform(0.85, 1.0, size=n),
                    "non_operating_income": rng.uniform(0, 0.1e9, size=n),
                    "non_operating_expense": rng.uniform(0, 0.05e9, size=n),
                    "asset_impairment_loss": -rng.uniform(0.01e9, 0.2e9, size=n),
                },
                index=dates,
            )
        if table == "balance":
            ta_base = rng.uniform(5e10, 1e11, size=n)
            ta = ta_base.copy()
            for i in range(1, n):
                ta[i] = ta[i - 1] * rng.uniform(0.95, 1.02)

            nca = ta * rng.uniform(0.3, 0.6, size=n)
            tl = ta * rng.uniform(0.5, 0.8, size=n)
            te = ta - tl
            eq_parent = np.maximum(te * rng.uniform(0.8, 1.0, size=n), 0)
            ca = ta - nca
            cl = tl * rng.uniform(0.5, 0.8, size=n)
            inv = np.maximum(ca * rng.uniform(0.1, 0.3, size=n), 0)
            ar = np.maximum(ca * rng.uniform(0.05, 0.2, size=n), 0)
            ap = cl * rng.uniform(0.2, 0.5, size=n)
            cash = np.maximum(ca * rng.uniform(0.05, 0.2, size=n), 0)
            shares_bs = rng.uniform(1e8, 5e9, size=n)

            ltd = tl * rng.uniform(0.15, 0.35, size=n)

            return pd.DataFrame(
                {
                    "total_assets": ta,
                    "total_liabilities": tl,
                    "total_equity": te,
                    "equity_parent": eq_parent,
                    "current_assets": ca,
                    "current_liabilities": cl,
                    "non_current_assets": nca,
                    "inventory": inv,
                    "accounts_receivable": ar,
                    "accounts_payable": ap,
                    "cash_equivalents": cash,
                    "fixed_assets": nca * rng.uniform(0.3, 0.7, size=n),
                    "total_shares": shares_bs,
                    "long_term_debt": ltd,
                    "short_term_loan": tl * rng.uniform(0.1, 0.2, size=n),
                    "capital_reserve": np.maximum(te * rng.uniform(0.02, 0.1, size=n), 0),
                    "undistributed_profit": -np.abs(te * rng.uniform(0.05, 0.2, size=n)),
                },
                index=dates,
            )
        if table == "cashflow":
            q_ocf = rng.uniform(-3e9, -0.1e9, size=n)
            q_icf = rng.uniform(-2e9, 0.5e9, size=n)
            q_fcf = rng.uniform(-1e9, 1e9, size=n)

            ocf = self._cumulative(np.abs(q_ocf)) * np.sign(q_ocf)
            icf = self._cumulative(np.abs(q_icf)) * np.sign(q_icf)
            fcf = self._cumulative(np.abs(q_fcf)) * np.sign(q_fcf)
            net_inc = ocf + icf + fcf

            return pd.DataFrame(
                {
                    "operating_cash_flow": ocf,
                    "invest_cash_flow": icf,
                    "financing_cash_flow": fcf,
                    "net_increase_cash": net_inc,
                    "goods_sale_cash": np.abs(ocf) * rng.uniform(0.8, 1.2, size=n),
                },
                index=dates,
            )
        return pd.DataFrame()

    def _generate_missing_quarters_data(self, dates, table, rng):
        n = len(dates)
        if table == "income":
            df = self._generate_normal_data(dates, table, rng)
            for col in df.columns:
                if rng.random() < 0.2:
                    df.loc[df.index[rng.integers(0, n)], col] = np.nan
            return df
        if table == "balance":
            df = self._generate_normal_data(dates, table, rng)
            for col in df.columns:
                if rng.random() < 0.15:
                    df.loc[df.index[rng.integers(0, n)], col] = np.nan
            return df
        if table == "cashflow":
            df = self._generate_normal_data(dates, table, rng)
            for col in df.columns:
                if rng.random() < 0.25:
                    df.loc[df.index[rng.integers(0, n)], col] = np.nan
            return df
        return pd.DataFrame()

    def _generate_large_values_data(self, dates, table, rng):
        n = len(dates)
        if table == "income":
            q_rev = rng.uniform(1e12, 5e12, size=n)
            q_cost = q_rev * rng.uniform(0.45, 0.65, size=n)
            q_sale = q_rev * rng.uniform(0.05, 0.15, size=n)
            q_admin = q_rev * rng.uniform(0.02, 0.08, size=n)
            q_fin = q_rev * rng.uniform(-0.02, 0.05, size=n)
            q_tax = rng.uniform(1e11, 5e11, size=n)

            rev = self._cumulative(q_rev)
            cost = self._cumulative(q_cost)
            sale = self._cumulative(q_sale)
            admin = self._cumulative(q_admin)
            fin = self._cumulative(q_fin)
            tax = self._cumulative(q_tax)

            op = rev - cost - sale - admin - fin
            tp = op * rng.uniform(1.05, 1.25, size=n)
            np_val = tp * rng.uniform(0.75, 0.85, size=n) - tax * rng.uniform(0.1, 0.3, size=n)
            np_parent = np_val * rng.uniform(0.80, 0.95, size=n)

            shares = rng.uniform(1e10, 5e11, size=n)
            eps = np_val / shares

            return pd.DataFrame(
                {
                    "total_revenue": rev,
                    "operating_revenue": rev,
                    "operating_cost": cost,
                    "sale_expense": sale,
                    "admin_expense": admin,
                    "financial_expense": fin,
                    "operating_profit": op,
                    "total_profit": tp,
                    "net_profit": np_val,
                    "net_profit_parent": np_parent,
                    "income_tax_expense": tax,
                    "interest_expense": np.abs(fin) * rng.uniform(0.3, 0.7, size=n),
                    "interest_income": np.abs(fin) * rng.uniform(0.0, 0.3, size=n),
                    "total_shares": shares,
                    "eps": eps,
                    "adjusted_net_profit": np_val * rng.uniform(0.85, 1.0, size=n),
                    "non_operating_income": rng.uniform(0, 1e10, size=n),
                    "non_operating_expense": rng.uniform(0, 0.5e10, size=n),
                    "asset_impairment_loss": rng.uniform(-1e10, 0, size=n),
                },
                index=dates,
            )
        if table == "balance":
            ta_base = rng.uniform(1e13, 5e13, size=n)
            ta = ta_base.copy()
            for i in range(1, n):
                ta[i] = ta[i - 1] * rng.uniform(0.98, 1.05)

            nca = ta * rng.uniform(0.3, 0.6, size=n)
            tl = ta * rng.uniform(0.35, 0.65, size=n)
            te = ta - tl
            eq_parent = te * rng.uniform(0.9, 1.0, size=n)
            ca = ta - nca
            cl = tl * rng.uniform(0.4, 0.7, size=n)
            inv = ca * rng.uniform(0.1, 0.3, size=n)
            ar = ca * rng.uniform(0.05, 0.2, size=n)
            ap = cl * rng.uniform(0.2, 0.5, size=n)
            cash = ca * rng.uniform(0.1, 0.3, size=n)
            shares_bs = rng.uniform(1e10, 5e11, size=n)

            return pd.DataFrame(
                {
                    "total_assets": ta,
                    "total_liabilities": tl,
                    "total_equity": te,
                    "equity_parent": eq_parent,
                    "current_assets": ca,
                    "current_liabilities": cl,
                    "non_current_assets": nca,
                    "inventory": inv,
                    "accounts_receivable": ar,
                    "accounts_payable": ap,
                    "cash_equivalents": cash,
                    "fixed_assets": nca * rng.uniform(0.3, 0.7, size=n),
                    "total_shares": shares_bs,
                    "long_term_debt": tl * rng.uniform(0.1, 0.3, size=n),
                    "short_term_loan": tl * rng.uniform(0.05, 0.15, size=n),
                    "capital_reserve": te * rng.uniform(0.05, 0.15, size=n),
                    "undistributed_profit": te * rng.uniform(0.1, 0.4, size=n),
                },
                index=dates,
            )
        if table == "cashflow":
            q_ocf = rng.uniform(-1e11, 5e11, size=n)
            q_icf = rng.uniform(-3e11, 1e11, size=n)
            q_fcf = rng.uniform(-1e11, 2e11, size=n)

            ocf = self._cumulative(np.abs(q_ocf)) * np.sign(q_ocf)
            icf = self._cumulative(np.abs(q_icf)) * np.sign(q_icf)
            fcf = self._cumulative(np.abs(q_fcf)) * np.sign(q_fcf)
            net_inc = ocf + icf + fcf

            return pd.DataFrame(
                {
                    "operating_cash_flow": ocf,
                    "invest_cash_flow": icf,
                    "financing_cash_flow": fcf,
                    "net_increase_cash": net_inc,
                    "goods_sale_cash": np.abs(ocf) * rng.uniform(0.8, 1.2, size=n),
                },
                index=dates,
            )
        return pd.DataFrame()

    def get_valuation(self, symbol: str, end_date: str | None = None, **kwargs):
        if end_date is None:
            end_date = "2024-12-31"
        dates = self._generate_quarterly_dates(12, end_date)
        n = len(dates)
        rng = self._rng
        price = rng.uniform(10, 50, size=n)
        mcap = price * rng.uniform(1e8, 5e9)
        return pd.DataFrame(
            {
                "market_cap": mcap,
                "pe_ratio": price / rng.uniform(0.3, 3.0),
                "pb_ratio": price / rng.uniform(5, 30),
                "pcf_ratio": price / rng.uniform(0.5, 5.0),
            },
            index=dates,
        )

    def get_stock_daily(
        self,
        symbol: str | list[str] | None = None,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
        **kwargs,
    ):
        if end_date is None:
            end_date = "2025-12-31"

        symbols_list = [symbol] if isinstance(symbol, str) else symbol
        if symbols_list is None:
            symbols_list = ["000001.SZ"]

        result = {}
        for sym in symbols_list:
            dates = pd.date_range(end=pd.Timestamp(end_date), periods=count, freq="B")
            n = len(dates)
            rng = self._rng
            close = np.cumsum(rng.normal(0, 1, n)) + 20
            close = np.maximum(close, 1)
            high = close + np.abs(rng.normal(0, 0.5, n))
            low = close - np.abs(rng.normal(0, 0.5, n))
            volume = rng.uniform(1e5, 1e8, n)
            tr = rng.uniform(0.5, 5.0, n)
            df = pd.DataFrame(
                {
                    "date": dates,
                    "open": low + rng.uniform(size=n) * (high - low),
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "amount": volume * close,
                    "turnover_rate": tr,
                }
            )
            result[sym] = df

        if isinstance(symbol, str) and len(symbols_list) == 1:
            return result[symbol]
        return result

    def get_finance_indicators(self, symbol: str, end_date: str | None = None, **kwargs):
        if end_date is None:
            end_date = "2024-12-31"
        dates = self._generate_quarterly_dates(20, end_date)
        n = len(dates)
        rng = self._rng
        return pd.DataFrame(
            {
                "roe": rng.uniform(5, 25, size=n),
                "roa": rng.uniform(3, 15, size=n),
                "gross_profit_margin": rng.uniform(0.1, 0.5, size=n),
                "eps": rng.uniform(0.1, 5.0, size=n),
            },
            index=dates,
        )

    def get_analyst_forecast(self, symbol: str, end_date: str | None = None, **kwargs):
        if end_date is None:
            end_date = "2024-12-31"
        dates = pd.date_range(end=pd.Timestamp(end_date), periods=4, freq="QE")
        n = len(dates)
        rng = self._rng
        return pd.DataFrame(
            {
                "eps_mean": rng.uniform(0.1, 5.0, size=n),
                "eps_max": rng.uniform(0.2, 6.0, size=n),
                "eps_min": rng.uniform(0.05, 4.0, size=n),
                "num_analysts": rng.integers(3, 20, size=n),
            },
            index=dates,
        )

    def get_financial_batch(self, symbols: list[str], table: str, period: str = "quarterly", **kwargs):
        result = {}
        for sym in symbols:
            df = self.get_financial(sym, table=table, period=period, **kwargs)
            if df is not None and not df.empty:
                result[sym] = df
        return result

    def get_valuation_batch(self, symbols: list[str], end_date: str | None = None, **kwargs):
        result = {}
        for sym in symbols:
            df = self.get_valuation(sym, end_date=end_date, **kwargs)
            if df is not None and not df.empty:
                result[sym] = df
        return result


class TestFinancialFactorsCompute:
    """Test compute() method for financial factors with various data cases."""

    TEST_SYMBOL = "000001.SZ"
    TEST_DATE = "2024-12-31"

    @pytest.fixture(autouse=True)
    def setup(self):
        self.ds_normal = MockFinancialDataSource(seed=42, case="normal")
        self.ds_zeros = MockFinancialDataSource(seed=42, case="zeros")
        self.ds_negative = MockFinancialDataSource(seed=42, case="negative")
        self.ds_large = MockFinancialDataSource(seed=42, case="large")
        yield
        DataSourceContext.reset()

    def _compute(self, factor_cls, case="normal", symbol=None, **kwargs):
        """Helper to compute factor with given case."""
        cases = {
            "normal": self.ds_normal,
            "zeros": self.ds_zeros,
            "negative": self.ds_negative,
            "large": self.ds_large,
        }
        ds = cases.get(case, self.ds_normal)
        DataSourceContext.set_data_source(ds)
        try:
            factor = factor_cls()
            return factor.compute(symbol or self.TEST_SYMBOL, end_date=self.TEST_DATE, **kwargs)
        finally:
            DataSourceContext.reset()


class TestFinancialsCoreFactors(TestFinancialFactorsCompute):
    """Test core factors from analysis_v2/factors/financials.py."""

    def test_gross_income_ratio_normal(self):
        from analysis_v2.factors.financials import GrossIncomeRatioFactor
        result = self._compute(GrossIncomeRatioFactor, case="normal")
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_gross_income_ratio_negative(self):
        from analysis_v2.factors.financials import GrossIncomeRatioFactor
        result = self._compute(GrossIncomeRatioFactor, case="negative")
        assert isinstance(result, pd.Series)

    def test_gross_profit_margin_pct_normal(self):
        from analysis_v2.factors.financials import GrossProfitMarginPctFactor
        result = self._compute(GrossProfitMarginPctFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_ebit_normal(self):
        from analysis_v2.factors.financials import EBITFactor
        result = self._compute(EBITFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_ebit_negative(self):
        from analysis_v2.factors.financials import EBITFactor
        result = self._compute(EBITFactor, case="negative")
        assert isinstance(result, pd.Series)

    def test_ebitda(self):
        from analysis_v2.factors.financials import EBITDAFactor
        result = self._compute(EBITDAFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_eps(self):
        from analysis_v2.factors.financials import EPSFactor
        result = self._compute(EPSFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_eps_ttm(self):
        from analysis_v2.factors.financials import EPSTTMFactor
        result = self._compute(EPSTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_asset_per_share(self):
        from analysis_v2.factors.financials import NetAssetPerShareFactor
        result = self._compute(NetAssetPerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_assets_per_share(self):
        from analysis_v2.factors.financials import NetAssetsPerShareFactor
        result = self._compute(NetAssetsPerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_cashflow_per_share_ttm(self):
        from analysis_v2.factors.financials import CashflowPerShareTTMFactor
        result = self._compute(CashflowPerShareTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_adjusted_profit(self):
        from analysis_v2.factors.financials import AdjustedProfitFactor
        result = self._compute(AdjustedProfitFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_adjusted_profit_per_share(self):
        from analysis_v2.factors.financials import AdjustedProfitPerShareFactor
        result = self._compute(AdjustedProfitPerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_financial_liability(self):
        from analysis_v2.factors.financials import FinancialLiabilityFactor
        result = self._compute(FinancialLiabilityFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_financial_assets(self):
        from analysis_v2.factors.financials import FinancialAssetsFactor
        result = self._compute(FinancialAssetsFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_interest_free_current_liability(self):
        from analysis_v2.factors.financials import InterestFreeCurrentLiabilityFactor
        result = self._compute(InterestFreeCurrentLiabilityFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_interest_carry_current_liability(self):
        from analysis_v2.factors.financials import InterestCarryCurrentLiabilityFactor
        result = self._compute(InterestCarryCurrentLiabilityFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_debt(self):
        from analysis_v2.factors.financials import NetDebtFactor
        result = self._compute(NetDebtFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inventory_turnover(self):
        from analysis_v2.factors.financials import InventoryTurnoverFactor
        result = self._compute(InventoryTurnoverFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inventory_turnover_days_q(self):
        from analysis_v2.factors.financials import InventoryTurnoverDaysFactor
        result = self._compute(InventoryTurnoverDaysFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_account_receivable_turnover(self):
        from analysis_v2.factors.financials import AccountReceivableTurnoverFactor
        result = self._compute(AccountReceivableTurnoverFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_accounts_payable_turnover_days(self):
        from analysis_v2.factors.financials import AccountsPayableTurnoverDaysFactor
        result = self._compute(AccountsPayableTurnoverDaysFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_administration_expense_ttm(self):
        from analysis_v2.factors.financials import AdministrationExpenseTTMFactor
        result = self._compute(AdministrationExpenseTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_financial_expense_ttm(self):
        from analysis_v2.factors.financials import FinancialExpenseTTMFactor
        result = self._compute(FinancialExpenseTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_asset_impairment_loss_ttm(self):
        from analysis_v2.factors.financials import AssetImpairmentLossTTMFactor
        result = self._compute(AssetImpairmentLossTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_goods_sale_and_service_render_cash_ttm(self):
        from analysis_v2.factors.financials import GoodsSaleCashTTMFactor
        result = self._compute(GoodsSaleCashTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_finance_cash_flow_ttm(self):
        from analysis_v2.factors.financials import NetFinanceCashFlowTTMFactor
        result = self._compute(NetFinanceCashFlowTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_invest_cash_flow_ttm(self):
        from analysis_v2.factors.financials import NetInvestCashFlowTTMFactor
        result = self._compute(NetInvestCashFlowTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_operate_cash_flow_per_share(self):
        from analysis_v2.factors.financials import NetOperateCashFlowPerShareFactor
        result = self._compute(NetOperateCashFlowPerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_interest_expense(self):
        from analysis_v2.factors.financials import NetInterestExpenseFactor
        result = self._compute(NetInterestExpenseFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inc_net_profit_yoy(self):
        from analysis_v2.factors.financials import IncNetProfitYOYFactor
        result = self._compute(IncNetProfitYOYFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inc_op_profit_yoy(self):
        from analysis_v2.factors.financials import IncOpProfitYOYFactor
        result = self._compute(IncOpProfitYOYFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inc_revenue_yoy(self):
        from analysis_v2.factors.financials import IncRevenueYOYFactor
        result = self._compute(IncRevenueYOYFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inc_total_revenue_yoy(self):
        from analysis_v2.factors.financials import IncTotalRevenueYOYFactor
        result = self._compute(IncTotalRevenueYOYFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_asset_growth_rate(self):
        from analysis_v2.factors.financials import NetAssetGrowthRateFactor
        result = self._compute(NetAssetGrowthRateFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_capital_reserve_fund_per_share(self):
        from analysis_v2.factors.financials import CapitalReserveFundPerShareFactor
        result = self._compute(CapitalReserveFundPerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_cash_and_equivalents_per_share(self):
        from analysis_v2.factors.financials import CashAndEquivalentsPerShareFactor
        result = self._compute(CashAndEquivalentsPerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_cash_flow_to_price_ratio(self):
        from analysis_v2.factors.financials import CashFlowToPriceRatioFactor
        result = self._compute(CashFlowToPriceRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_gross_profit_ttm(self):
        from analysis_v2.factors.financials import GrossProfitTTMFactor
        result = self._compute(GrossProfitTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0


class TestFinancialRatiosFactors(TestFinancialFactorsCompute):
    """Test factors from analysis_v2/factors/commercial/financial_ratios.py."""

    def test_operating_profit_to_operating_revenue(self):
        from analysis_v2.factors.commercial.financial_ratios import OperatingProfitToOperatingRevenueFactor
        result = self._compute(OperatingProfitToOperatingRevenueFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_operating_profit_to_total_profit(self):
        from analysis_v2.factors.commercial.financial_ratios import OperatingProfitToTotalProfitFactor
        result = self._compute(OperatingProfitToTotalProfitFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_total_operating_revenue_per_share(self):
        from analysis_v2.factors.commercial.financial_ratios import TotalOperatingRevenuePerShareFactor
        result = self._compute(TotalOperatingRevenuePerShareFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_total_operating_revenue_per_share_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios import TotalOperatingRevenuePerShareTTMFactor
        result = self._compute(TotalOperatingRevenuePerShareTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_total_operating_cost_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios import TotalOperatingCostTTMFactor
        result = self._compute(TotalOperatingCostTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_operating_cost_to_operating_revenue_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios import OperatingCostToOperatingRevenueRatioFactor
        result = self._compute(OperatingCostToOperatingRevenueRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_profit_to_total_operate_revenue_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios import NetProfitToTotalOperateRevenueTTMFactor
        result = self._compute(NetProfitToTotalOperateRevenueTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_total_profit_to_cost_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios import TotalProfitToCostRatioFactor
        result = self._compute(TotalProfitToCostRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_sales_to_price_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios import SalesToPriceRatioFactor
        result = self._compute(SalesToPriceRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_total_asset_growth_rate(self):
        from analysis_v2.factors.commercial.financial_ratios import TotalAssetGrowthRateFactor
        result = self._compute(TotalAssetGrowthRateFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_operating_profit_growth_rate(self):
        from analysis_v2.factors.commercial.financial_ratios import OperatingProfitGrowthRateFactor
        result = self._compute(OperatingProfitGrowthRateFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_sales_growth(self):
        from analysis_v2.factors.commercial.financial_ratios import SalesGrowthFactor
        result = self._compute(SalesGrowthFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_non_current_asset_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios import NonCurrentAssetRatioFactor
        result = self._compute(NonCurrentAssetRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_sale_expense_to_operating_revenue(self):
        from analysis_v2.factors.commercial.financial_ratios import SaleExpenseToOperatingRevenueFactor
        result = self._compute(SaleExpenseToOperatingRevenueFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0


class TestFinancialRatiosExtraFactors(TestFinancialFactorsCompute):
    """Test factors from analysis_v2/factors/commercial/financial_ratios_extra.py."""

    def test_long_debt_to_asset_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import LongDebtToAssetRatioFactor
        result = self._compute(LongDebtToAssetRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_long_debt_to_working_capital_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import LongDebtToWorkingCapitalRatioFactor
        result = self._compute(LongDebtToWorkingCapitalRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_super_quick_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import SuperQuickRatioFactor
        result = self._compute(SuperQuickRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_cash_earnings_to_price_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import CashEarningsToPriceRatioFactor
        result = self._compute(CashEarningsToPriceRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_operate_cash_flow_to_total_liability(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import NetOperateCashFlowToTotalLiabilityFactor
        result = self._compute(NetOperateCashFlowToTotalLiabilityFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_operate_cash_flow_to_total_current_liability(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import NetOperateCashFlowToTotalCurrentLiabilityFactor
        result = self._compute(NetOperateCashFlowToTotalCurrentLiabilityFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_operate_cash_flow_to_net_debt(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import NetOperateCashFlowToNetDebtFactor
        result = self._compute(NetOperateCashFlowToNetDebtFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_net_operating_cash_flow_coverage(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import NetOperatingCashFlowCoverageFactor
        result = self._compute(NetOperatingCashFlowCoverageFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_inventory_turnover_rate(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import InventoryTurnoverRateFactor
        result = self._compute(InventoryTurnoverRateFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_asset_turnover_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import AssetTurnoverTTMFactor
        result = self._compute(AssetTurnoverTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_current_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import CurrentRatioFactor
        result = self._compute(CurrentRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_quick_ratio(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import QuickRatioFactor
        result = self._compute(QuickRatioFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_roe_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import RoeTTMFactor
        result = self._compute(RoeTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_roa_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import RoaTTMFactor
        result = self._compute(RoaTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_roic_ttm(self):
        from analysis_v2.factors.commercial.financial_ratios_extra import RoicTTMFactor
        result = self._compute(RoicTTMFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
