import numpy as np
import pandas as pd


class MockFinancialDataSource:
    """
    Mock 财务数据源 — 结构正确，值为模拟数据。
    后续替换为真实数据源时，只换实现不换接口。
    """

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    #  利润表
    # ------------------------------------------------------------------
    def get_income_statement(self, symbol: str, start_date: str, end_date: str):
        dates = pd.date_range(start_date, end_date, freq="YE")
        n = len(dates)
        rng = self._rng

        base_revenue = rng.uniform(5e9, 5e10, size=n).cumsum()
        base_revenue = base_revenue - base_revenue[0] + rng.uniform(1e9, 1e10)

        total_revenue = base_revenue * rng.uniform(0.95, 1.05, size=n)
        operating_revenue = total_revenue * rng.uniform(0.97, 1.0, size=n)
        operating_cost = operating_revenue * rng.uniform(0.45, 0.65, size=n)

        sale_expense = total_revenue * rng.uniform(0.05, 0.15, size=n)
        admin_expense = total_revenue * rng.uniform(0.03, 0.08, size=n)
        financial_expense = total_revenue * rng.uniform(0.01, 0.04, size=n)
        interest_expense = financial_expense * rng.uniform(0.5, 0.8, size=n)

        asset_impairment_loss = total_revenue * rng.uniform(0.005, 0.02, size=n)

        operating_profit = (
            operating_revenue
            - operating_cost
            - sale_expense
            - admin_expense
            - financial_expense
            - asset_impairment_loss
        ) * rng.uniform(0.85, 1.15, size=n)

        non_operating_income = total_revenue * rng.uniform(0.001, 0.01, size=n)
        non_operating_expense = total_revenue * rng.uniform(0.001, 0.005, size=n)
        total_profit = operating_profit + non_operating_income - non_operating_expense

        income_tax_expense = total_profit * rng.uniform(0.15, 0.25, size=n)
        net_profit = total_profit - income_tax_expense
        net_profit_parent = net_profit * rng.uniform(0.85, 1.0, size=n)
        adjusted_net_profit = net_profit_parent * rng.uniform(0.95, 1.05, size=n)

        total_shares = np.full(n, rng.uniform(1e8, 5e9))
        eps = net_profit_parent / total_shares

        return pd.DataFrame(
            {
                "total_revenue": total_revenue,
                "operating_revenue": operating_revenue,
                "operating_cost": operating_cost,
                "total_profit": total_profit,
                "operating_profit": operating_profit,
                "net_profit": net_profit,
                "net_profit_parent": net_profit_parent,
                "sale_expense": sale_expense,
                "admin_expense": admin_expense,
                "financial_expense": financial_expense,
                "interest_expense": interest_expense,
                "income_tax_expense": income_tax_expense,
                "asset_impairment_loss": asset_impairment_loss,
                "adjusted_net_profit": adjusted_net_profit,
                "total_shares": total_shares,
                "eps": eps,
                "non_operating_income": non_operating_income,
                "non_operating_expense": non_operating_expense,
            },
            index=dates,
        )

    # ------------------------------------------------------------------
    #  资产负债表
    # ------------------------------------------------------------------
    def get_balance_sheet(self, symbol: str, start_date: str, end_date: str):
        dates = pd.date_range(start_date, end_date, freq="YE")
        n = len(dates)
        rng = self._rng

        total_assets = rng.uniform(1e10, 1e12, size=n).cumsum()
        total_assets = total_assets - total_assets[0] + rng.uniform(1e10, 5e10)

        debt_ratio = rng.uniform(0.35, 0.65, size=n)
        total_liabilities = total_assets * debt_ratio
        total_equity = total_assets - total_liabilities
        equity_parent = total_equity * rng.uniform(0.9, 1.0, size=n)

        current_ratio = rng.uniform(1.2, 2.5, size=n)
        current_liabilities = total_liabilities * rng.uniform(0.4, 0.7, size=n)
        current_assets = current_liabilities * current_ratio
        non_current_assets = total_assets - current_assets
        non_current_liabilities = total_liabilities - current_liabilities

        cash_equivalents = current_assets * rng.uniform(0.1, 0.3, size=n)
        accounts_receivable = current_assets * rng.uniform(0.1, 0.25, size=n)
        notes_receivable = current_assets * rng.uniform(0.02, 0.08, size=n)
        prepayments = current_assets * rng.uniform(0.01, 0.05, size=n)
        inventory = current_assets * rng.uniform(0.15, 0.35, size=n)

        accounts_payable = current_liabilities * rng.uniform(0.2, 0.4, size=n)
        notes_payable = current_liabilities * rng.uniform(0.05, 0.15, size=n)
        advance_receipts = current_liabilities * rng.uniform(0.02, 0.08, size=n)
        contract_liability = current_liabilities * rng.uniform(0.03, 0.1, size=n)
        employee_payable = current_liabilities * rng.uniform(0.02, 0.05, size=n)
        tax_payable = current_liabilities * rng.uniform(0.01, 0.04, size=n)

        fixed_assets = non_current_assets * rng.uniform(0.3, 0.6, size=n)
        long_term_debt = non_current_liabilities * rng.uniform(0.3, 0.6, size=n)
        bonds_payable = non_current_liabilities * rng.uniform(0.1, 0.3, size=n)

        capital_reserve = equity_parent * rng.uniform(0.15, 0.35, size=n)
        surplus_reserve = equity_parent * rng.uniform(0.05, 0.15, size=n)
        undistributed_profit = equity_parent * rng.uniform(0.3, 0.6, size=n)

        return pd.DataFrame(
            {
                "total_assets": total_assets,
                "total_liabilities": total_liabilities,
                "total_equity": total_equity,
                "equity_parent": equity_parent,
                "current_assets": current_assets,
                "current_liabilities": current_liabilities,
                "non_current_assets": non_current_assets,
                "non_current_liabilities": non_current_liabilities,
                "inventory": inventory,
                "accounts_receivable": accounts_receivable,
                "accounts_payable": accounts_payable,
                "notes_receivable": notes_receivable,
                "notes_payable": notes_payable,
                "advance_receipts": advance_receipts,
                "contract_liability": contract_liability,
                "prepayments": prepayments,
                "cash_equivalents": cash_equivalents,
                "fixed_assets": fixed_assets,
                "long_term_debt": long_term_debt,
                "bonds_payable": bonds_payable,
                "capital_reserve": capital_reserve,
                "surplus_reserve": surplus_reserve,
                "undistributed_profit": undistributed_profit,
                "employee_payable": employee_payable,
                "tax_payable": tax_payable,
            },
            index=dates,
        )

    # ------------------------------------------------------------------
    #  现金流量表
    # ------------------------------------------------------------------
    def get_cash_flow(self, symbol: str, start_date: str, end_date: str):
        dates = pd.date_range(start_date, end_date, freq="YE")
        n = len(dates)
        rng = self._rng

        goods_sale_cash = rng.uniform(5e9, 1e11, size=n).cumsum()
        goods_sale_cash = goods_sale_cash - goods_sale_cash[0] + rng.uniform(1e9, 1e10)
        employee_cash = goods_sale_cash * rng.uniform(0.05, 0.12, size=n)
        tax_cash = goods_sale_cash * rng.uniform(0.05, 0.15, size=n)
        operating_cash_flow = goods_sale_cash - employee_cash - tax_cash
        operating_cash_flow *= rng.uniform(0.8, 1.2, size=n)

        invest_cash_flow = -rng.uniform(1e8, 1e10, size=n)
        financing_cash_flow = rng.uniform(-5e9, 5e9, size=n)
        net_increase_cash = operating_cash_flow + invest_cash_flow + financing_cash_flow

        return pd.DataFrame(
            {
                "operating_cash_flow": operating_cash_flow,
                "invest_cash_flow": invest_cash_flow,
                "financing_cash_flow": financing_cash_flow,
                "goods_sale_cash": goods_sale_cash,
                "employee_cash": employee_cash,
                "tax_cash": tax_cash,
                "net_increase_cash": net_increase_cash,
            },
            index=dates,
        )

    # ------------------------------------------------------------------
    #  估值数据
    # ------------------------------------------------------------------
    def get_valuation(self, symbol: str, start_date: str, end_date: str):
        dates = pd.date_range(start_date, end_date, freq="D")
        n = len(dates)
        rng = self._rng

        price = np.full(n, rng.uniform(10, 50))
        price += rng.normal(0, 2, size=n).cumsum() * 0.1
        price = np.maximum(price, 1)

        eps = rng.uniform(0.3, 2.0)
        bvps = rng.uniform(5, 30)
        sps = rng.uniform(5, 60)
        cfps = rng.uniform(0.5, 5)

        total_shares = rng.uniform(1e8, 5e9)
        market_cap = price * total_shares
        circulating_ratio = rng.uniform(0.3, 0.8)
        circulating_market_cap = market_cap * circulating_ratio

        pe_ratio = np.where(eps > 0, price / eps, np.nan)
        pb_ratio = np.where(bvps > 0, price / bvps, np.nan)
        ps_ratio = np.where(sps > 0, price / sps, np.nan)
        pcf_ratio = np.where(cfps > 0, price / cfps, np.nan)

        turnover_rate = rng.uniform(0.5, 5, size=n)

        return pd.DataFrame(
            {
                "pe_ratio": pe_ratio,
                "pb_ratio": pb_ratio,
                "ps_ratio": ps_ratio,
                "pcf_ratio": pcf_ratio,
                "market_cap": market_cap,
                "circulating_market_cap": circulating_market_cap,
                "turnover_rate": turnover_rate,
            },
            index=dates,
        )

    # ------------------------------------------------------------------
    #  日线数据
    # ------------------------------------------------------------------
    def get_stock_daily(self, symbols, start_date, end_date):
        dates = pd.date_range(start_date, end_date, freq="B")
        n = len(dates)
        rng = self._rng

        records = []
        for sym in symbols:
            base = rng.uniform(10, 50)
            walk = rng.normal(0, 0.5, size=n).cumsum()
            close = np.maximum(base + walk, 1)

            atr = close * rng.uniform(0.01, 0.03, size=n)
            high = close + atr * rng.uniform(0.5, 1.0, size=n)
            low = close - atr * rng.uniform(0.5, 1.0, size=n)
            open_ = low + rng.uniform(size=n) * (high - low)

            volume = rng.uniform(1e5, 1e8, size=n) * (1 + rng.uniform(-0.3, 0.3, size=n))
            amount = volume * (open_ + close) / 2
            adjust = rng.uniform(0.9, 1.0, size=n)

            for i, d in enumerate(dates):
                records.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "open": round(open_[i], 2),
                        "high": round(high[i], 2),
                        "low": round(low[i], 2),
                        "close": round(close[i], 2),
                        "volume": int(volume[i]),
                        "amount": round(amount[i], 2),
                        "adjust": round(adjust[i], 4),
                    }
                )

        return pd.DataFrame(records).set_index("date")

    # ------------------------------------------------------------------
    #  行业分类
    # ------------------------------------------------------------------
    def get_industry_classification(self, symbols):
        industries = [
            "银行", "非银金融", "房地产", "医药生物", "电子",
            "计算机", "食品饮料", "电力设备", "汽车", "建筑装饰",
        ]
        rng = self._rng
        assigned = [rng.choice(industries) for _ in symbols]
        return pd.DataFrame({"symbol": symbols, "industry": assigned})
