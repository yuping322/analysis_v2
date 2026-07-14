"""
Turnover
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..base import FactorBase, FactorRegistry
from ...core.fin_normalize import _normalize_balance, _normalize_income
from ...core.utils import safe_divide
from ._utils import _SerialComputeBatchMixin, _get_col, _get_revenue, _get_total_shares, _ttm, _calc_yoy_growth

logger = logging.getLogger(__name__)


class AccountReceivableTurnoverFactor(_SerialComputeBatchMixin, FactorBase):
    name = "account_receivable_turnover"
    category = "financial"
    description = "应收账款周转率 = 营业收入 / 平均应收账款"
    detail = (
        "数据来源：利润表 (income: operating_revenue)、资产负债表 (balance: accounts_receivable)\n"
        "构造/计算方法：\n1. 平均应收账款 = (本期应收账款 + 上期应收账款) / 2\n2. 应收账款周转率 = 营业收入 / 平均应收账款\n"
        "经济含义：衡量企业收回应收账款的效率，反映信用政策和回款能力\n"
        "符号处理/解读：值越高说明回款速度越快，营运能力越强；需结合行业特征判断\n"
        "缺失处理：营业收入或应收账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业应收账款管理效率，不同行业差异较大"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "accounts_receivable" not in balance.columns:
            return pd.Series(dtype=float)

        ar = balance["accounts_receivable"].astype(float)

        common_idx = revenue.index.intersection(ar.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        ar = ar.loc[common_idx]

        avg_ar = (ar + ar.shift(1)) / 2
        result = safe_divide(revenue, avg_ar)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        ar = ctx.fin("accounts_receivable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ar_lag1 = group_shift_n(ar, gl, ng, 1).to_numpy(dtype=float)
        avg_ar = np.where(np.isnan(ar_lag1), ar, (ar + ar_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ar) > 1e-12, revenue / avg_ar, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "accounts_payable_turnover_days",
    aliases=["accounts_payable_turnover_days", "应付账款周转天数"],
)


class AccountsPayableTurnoverDaysFactor(_SerialComputeBatchMixin, FactorBase):
    name = "accounts_payable_turnover_days"
    category = "financial"
    description = "应付账款周转天数 = 360 / (营业成本 / 平均应付账款)"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: accounts_payable)\n"
        "构造/计算方法：\n1. 平均应付账款 = (本期应付账款 + 上期应付账款) / 2\n2. 应付账款周转率 = 营业成本 / 平均应付账款\n3. 应付账款周转天数 = 360 / 应付账款周转率\n"
        "经济含义：衡量企业支付供应商款项的平均天数\n"
        "符号处理/解读：天数越长说明企业占用供应商资金能力越强，但过长可能影响供应链关系\n"
        "缺失处理：营业成本或应付账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业应付账款管理能力和供应链议价能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if (
            "operating_cost" not in income.columns
            or "accounts_payable" not in balance.columns
        ):
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        ap = balance["accounts_payable"].astype(float)

        common_idx = cost.index.intersection(ap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        ap = ap.loc[common_idx]

        avg_ap = (ap + ap.shift(1)) / 2
        turnover = safe_divide(cost, avg_ap)
        result = safe_divide(360, turnover)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        ap = ctx.fin("accounts_payable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ap_lag1 = group_shift_n(ap, gl, ng, 1).to_numpy(dtype=float)
        avg_ap = np.where(np.isnan(ap_lag1), ap, (ap + ap_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover = np.where(np.abs(avg_ap) > 1e-12, cost / avg_ap, np.nan)
            result = np.where(np.abs(turnover) > 1e-12, 360 / turnover, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("adjusted_profit", aliases=["adjusted_profit", "扣非净利润"])


class InventoryTurnoverFactor(FactorBase):
    name = "inventory_turnover"
    category = "financial"
    description = "存货周转率 = 营业成本 / 平均存货(两期简单平均)"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: inventory)\n"
        "构造/计算方法：\n1. 平均存货 = (本期存货 + 上期存货) / 2\n2. 存货周转率 = 营业成本 / 平均存货\n"
        "经济含义：存货周转率，衡量企业存货管理效率\n"
        "符号处理/解读：值越高存货周转越快，意味着存货变现能力强；过高可能暗示缺货风险\n"
        "缺失处理：营业成本或存货数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业存货管理效率，不同行业差异大（如零售业高周转）"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        result = safe_divide(cost, avg_inventory)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        inventory = ctx.fin("inventory")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        inv_lag1 = group_shift_n(inventory, gl, ng, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inventory_turnover_days_q",
    aliases=["inventory_turnover_days_q", "存货周转天数"],
)


class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days_q"
    category = "financial"
    description = "存货周转天数(单季) = 365 / 存货周转率"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: inventory)\n"
        "构造/计算方法：\n1. 平均存货 = (本期存货 + 上期存货) / 2\n2. 存货周转率 = 营业成本 / 平均存货\n3. 存货周转天数 = 365 / 存货周转率\n"
        "经济含义：存货周转天数，衡量存货从入库到销售的平均天数\n"
        "符号处理/解读：天数越短存货周转越快；不同行业差异显著\n"
        "缺失处理：营业成本或存货数据缺失时返回空序列\n"
        "使用场景/局限：用于分析存货变现速度和资金占用效率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        turnover = safe_divide(cost, avg_inventory)
        result = safe_divide(365, turnover)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        inventory = ctx.fin("inventory")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        inv_lag1 = group_shift_n(inventory, gl, ng, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
            result = np.where(np.abs(turnover) > 1e-12, 365 / turnover, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_asset_growth_rate", aliases=["净资产增长率"])


class TotalAssetTurnoverFactor(FactorBase):
    name = "total_asset_turnover"
    category = "financial"
    description = "总资产周转率 = 营业收入 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. 平均总资产 = (本期总资产 + 上期总资产) / 2\n2. 总资产周转率 = 营业收入 / 平均总资产\n"
        "经济含义：总资产周转率，衡量企业每元资产产生收入的能力\n"
        "符号处理/解读：值越高资产运营效率越高；不同行业差异显著\n"
        "缺失处理：营收或总资产数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业整体运营效率，杜邦分析组成部分"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        assets = balance["total_assets"].astype(float)

        common_idx = revenue.index.intersection(assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        assets = assets.loc[common_idx]

        avg_assets = (assets + assets.shift(1)) / 2
        result = safe_divide(revenue, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("operating_revenue")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        assets_lag1 = group_shift_n(total_assets, gl, ng, 1).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag1), total_assets, (total_assets + assets_lag1) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_assets) > 1e-12, revenue / avg_assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "total_operating_cost_per_share",
    aliases=["total_operating_cost_per_share", "每股营业总成本"],
)


class OperatingCycleFactor(FactorBase):
    name = "operating_cycle"
    category = "financial"
    description = "营业周期 = 存货周转天数 + 应收账款周转天数"
    detail = (
        "数据来源：利润表 (income: operating_cost, revenue)、资产负债表 (balance: inventory, accounts_receivable)\n"
        "构造/计算方法：\n1. 存货周转率 = 营业成本 / 平均存货\n2. 存货周转天数 = 365 / 存货周转率\n3. 应收账款周转率 = 营业收入 / 平均应收账款\n4. 应收账款周转天数 = 365 / 应收账款周转率\n5. 营业周期 = 存货周转天数 + 应收账款周转天数\n"
        "经济含义：营业周期，企业从采购存货到销售回款的平均天数\n"
        "符号处理/解读：天数越短资金周转越快，营运效率越高；天数越长资金占用越久\n"
        "缺失处理：营业成本、存货或应收账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业营运资金管理效率，不同行业差异大"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        required_income = {"operating_cost"}
        required_balance = {"inventory", "accounts_receivable"}
        if not required_income.issubset(set(income.columns)):
            return pd.Series(dtype=float)
        if not required_balance.issubset(set(balance.columns)):
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        inventory = balance["inventory"].astype(float)
        ar = balance["accounts_receivable"].astype(float)

        common_idx = cost.index.intersection(inventory.index).intersection(ar.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        revenue = revenue.loc[common_idx]
        inventory = inventory.loc[common_idx]
        ar = ar.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        avg_ar = (ar + ar.shift(1)) / 2

        inv_turnover = safe_divide(cost, avg_inventory)
        ar_turnover = safe_divide(revenue, avg_ar)

        inv_days = safe_divide(365, inv_turnover)
        ar_days = safe_divide(365, ar_turnover)

        result = inv_days + ar_days

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        inventory = ctx.fin("inventory")
        ar = ctx.fin("accounts_receivable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        inv_lag1 = group_shift_n(inventory, gl, ng, 1).to_numpy(dtype=float)
        ar_lag1 = group_shift_n(ar, gl, ng, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        avg_ar = np.where(np.isnan(ar_lag1), ar, (ar + ar_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_turnover = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
            ar_turnover = np.where(np.abs(avg_ar) > 1e-12, revenue / avg_ar, np.nan)
            inv_days = np.where(
                np.abs(inv_turnover) > 1e-12, 365 / inv_turnover, np.nan
            )
            ar_days = np.where(np.abs(ar_turnover) > 1e-12, 365 / ar_turnover, np.nan)
            result = inv_days + ar_days
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_liability", aliases=["经营性负债"])


class OperatingLiabilityFactor(FactorBase):
    name = "operating_liability"
    category = "financial"
    description = "经营性负债 = 总负债 - 金融负债"
    detail = (
        "数据来源：资产负债表 (balance: total_liability)、金融负债因子 (financial_liability)\n"
        "构造/计算方法：\n1. 经营性负债 = 总负债 - 金融负债\n"
        "经济含义：经营性负债，企业经营活动中自然形成的负债（如应付账款、预收款项）\n"
        "符号处理/解读：值越高经营性负债越多，说明企业占用上下游资金能力强\n"
        "缺失处理：总负债或金融负债因子缺失时返回空序列\n"
        "使用场景/局限：用于区分经营负债与金融负债，评估企业真实杠杆水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)
        if balance.empty:
            return pd.Series(dtype=float)

        total_liability = _get_col(balance, ["total_liability", "负债合计", "总负债"])
        if total_liability is None:
            return pd.Series(dtype=float)

        fl_factor = FactorRegistry.get("financial_liability")
        if fl_factor is None:
            return pd.Series(dtype=float)

        financial_liability = fl_factor.compute(symbol, end_date=None, **kwargs)
        if financial_liability is None or financial_liability.empty:
            return pd.Series(dtype=float)

        common_idx = total_liability.index.intersection(financial_liability.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = (
            total_liability.loc[common_idx].astype(float)
            - financial_liability.loc[common_idx].astype(float)
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series