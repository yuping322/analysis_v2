"""
Cashflow
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..base import FactorBase, FactorRegistry
from ...core.fin_normalize import _normalize_balance, _normalize_cashflow, _normalize_income
from ...core.utils import safe_divide
from ._utils import _SerialComputeBatchMixin, _get_col, _get_revenue, _get_total_shares, _ttm, _calc_yoy_growth

logger = logging.getLogger(__name__)


class NetOperateCashFlowTTMFactor(FactorBase):
    name = "net_operate_cash_flow_ttm"
    category = "financial"
    description = "经营活动净现金流TTM = 最近4个季度经营活动净现金流之和"
    detail = (
        "数据来源：现金流量表 (cashflow: operating_cash_flow)，经_normalize_cashflow标准化\n"
        "构造/计算方法：\n1. TTM经营活动现金流 = Σ(最近4个季度经营活动现金流量净额)\n2. 通过calc_ttm去累计逻辑实现\n"
        "经济含义：滚动12个月经营活动现金流量净额，反映企业年度经营现金净流入\n"
        "符号处理/解读：正值表示经营现金净流入，持续正值说明造血能力强\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：消除季节性因素，反映年度经营现金流的真实水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)

        if cashflow.empty or "operating_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        cash_flow = cashflow["operating_cash_flow"].astype(float)
        result = _ttm(cash_flow)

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
        result = ctx.fin_ttm("operating_cash_flow")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cashflow_growth_rate", aliases=["经营活动现金流量净额增长率"]
)


class NetFinanceCashFlowTTMFactor(FactorBase):
    name = "net_finance_cash_flow_ttm"
    category = "financial"
    description = "筹资活动现金流量净额TTM（过去4季度求和）"
    detail = (
        "数据来源：现金流量表 (cashflow: financing_cash_flow/筹资活动产生的现金流量净额)\n"
        "构造/计算方法：\n1. TTM筹资现金流 = Σ(最近4个季度筹资活动现金流量净额)\n"
        "经济含义：滚动12个月筹资活动产生的现金流量净额，反映企业外部融资净额\n"
        "符号处理/解读：正值表示净融资流入（借款/增发），负值表示净偿还债务/分红\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业融资活动对现金流的贡献"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if cashflow.empty:
            return pd.Series(dtype=float)

        fcf = _get_col(
            cashflow,
            [
                "筹资活动产生的现金流量净额",
                "net_finance_cash_flow",
                "筹资活动现金流量净额",
                "financing_cash_flow",
                "financing_cf",
            ],
        )
        if fcf is None:
            return pd.Series(dtype=float)

        series = _ttm(fcf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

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
        result = ctx.fin_ttm("financing_cash_flow")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "short_term_predicted_earnings_growth",
    aliases=["短期预测盈利增长率", "short_term_eps_growth"],
)


class NetInvestCashFlowTTMFactor(FactorBase):
    name = "net_invest_cash_flow_ttm"
    category = "financial"
    description = "投资活动现金流量净额TTM（过去4季度求和）"
    detail = (
        "数据来源：现金流量表 (cashflow: investing_cash_flow/投资活动产生的现金流量净额)\n"
        "构造/计算方法：\n1. TTM投资现金流 = Σ(最近4个季度投资活动现金流量净额)\n"
        "经济含义：滚动12个月投资活动产生的现金流量净额，反映企业投资扩张或收缩\n"
        "符号处理/解读：负值通常表示资本开支大于资产处置（扩张），正值表示处置资产>投资（收缩）\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业投资活动现金流向和扩张战略"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if cashflow.empty:
            return pd.Series(dtype=float)

        icf = _get_col(
            cashflow,
            [
                "投资活动产生的现金流量净额",
                "net_invest_cash_flow",
                "投资活动现金流量净额",
                "investing_cash_flow",
                "investing_cf",
            ],
        )
        if icf is None:
            return pd.Series(dtype=float)

        series = _ttm(icf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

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
        result = ctx.fin_ttm("invest_cash_flow")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_per_share",
    aliases=["net_operate_cash_flow_per_share", "每股经营现金流"],
)


class OCFTOOpProfitFactor(FactorBase):
    name = "ocf_to_op_profit"
    category = "financial"
    description = "经营现金流/营业利润"
    detail = (
        "数据来源：利润表 (income: operating_profit)、现金流量表 (cashflow: operating_cash_flow)\n"
        "构造/计算方法：\n1. 经营现金流/营业利润 = 经营活动现金流 / 营业利润\n2. 当营业利润缺失时回退到净利润\n"
        "经济含义：经营现金流对营业利润的覆盖倍数，衡量利润的现金保障程度\n"
        "符号处理/解读：值>1表示利润有足额现金支撑，利润质量高；<1表示利润含金量差\n"
        "缺失处理：营业利润/净利润缺失时返回空序列；经营现金流不可用时返回NaN\n"
        "使用场景/局限：用于评估利润质量，甄别有利润无现金的情况"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            op_profit = _get_col(income, ["net_profit", "净利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        ocf = None
        try:
            cashflow = self.data_source.get_financial(
                symbol, table="cashflow", period="quarterly"
            )
            if not cashflow.empty:
                ocf = _get_col(
                    cashflow,
                    [
                        "经营活动产生的现金流量净额",
                        "net_operate_cash_flow",
                        "经营活动现金流量净额",
                        "operating_cash_flow",
                    ],
                )
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=op_profit.index)

        series = safe_divide(ocf, op_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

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
        ocf = ctx.fin("operating_cash_flow")
        op_profit = ctx.fin("operating_profit")
        op_profit = np.where(np.isnan(op_profit), ctx.fin("net_profit"), op_profit)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(op_profit) > 1e-12,
                ocf / op_profit,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ocf_to_revenue", aliases=["ocf_to_revenue", "经营现金流/营收"]
)


class OCFTORevenueFactor(FactorBase):
    name = "ocf_to_revenue"
    category = "financial"
    description = "经营现金流/营业收入"
    detail = (
        "数据来源：利润表 (income: revenue)、现金流量表 (cashflow: operating_cash_flow)\n"
        "构造/计算方法：\n1. 经营现金流/营收 = 经营活动现金流 / 营业收入\n"
        "经济含义：经营现金流占营收比例，衡量单位营收的现金回收能力\n"
        "符号处理/解读：值越高营收转化为现金的能力越强；负值意味着营收未产生正向现金流\n"
        "缺失处理：营收数据缺失时返回空序列；经营现金流不可用时返回NaN\n"
        "使用场景/局限：用于分析营收的现金质量，辅助判断应收账款管理效率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])

        if net_profit is None or revenue is None:
            return pd.Series(dtype=float)

        ocf = None
        try:
            cashflow = self.data_source.get_financial(
                symbol, table="cashflow", period="quarterly"
            )
            if not cashflow.empty:
                ocf = _get_col(
                    cashflow,
                    [
                        "经营活动产生的现金流量净额",
                        "net_operate_cash_flow",
                        "经营活动现金流量净额",
                        "operating_cash_flow",
                    ],
                )
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=revenue.index)

        series = safe_divide(ocf, revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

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
        ocf = ctx.fin("operating_cash_flow")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12,
                ocf / revenue,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_assets", aliases=["经营性资产"])


class GoodsSaleCashTTMFactor(FactorBase):
    name = "goods_sale_and_service_render_cash_ttm"
    category = "financial"
    description = (
        "销售商品提供劳务收到的现金TTM = 最近4个季度销售商品提供劳务收到的现金之和"
    )
    detail = (
        "数据来源：现金流量表 (cashflow: goods_sale_cash)，经_normalize_cashflow标准化\n"
        "构造/计算方法：\n1. TTM销售商品提供劳务收到的现金 = Σ(最近4个季度销售商品提供劳务收到的现金)\n"
        "经济含义：滚动12个月销售商品收到的现金总额，反映企业现金收入规模\n"
        "符号处理/解读：正值表示现金流入，值越高销售回款能力越强\n"
        "缺失处理：字段不存在时返回空序列\n"
        "使用场景/局限：用于分析销售现金回收情况，与营业收入对比可评估收入现金含量"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)

        if cashflow.empty or "goods_sale_cash" not in cashflow.columns:
            return pd.Series(dtype=float)

        cash = cashflow["goods_sale_cash"].astype(float)
        result = _ttm(cash)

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
        result = ctx.fin_ttm("goods_sale_cash")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "gross_income_ratio",
    aliases=["毛利率"],
)


class CashFlowToPriceRatioFactor(FactorBase):
    name = "cash_flow_to_price_ratio"
    category = "financial"
    description = "现金流市值比 = 1 / pcf_ratio(ttm)"
    detail = (
        "数据来源：估值表 (valuation: pcf_ratio)\n"
        "构造/计算方法：\n1. 现金流市值比 = 1 / 市现率(PCF, TTM)\n2. 即 现金流市值比 = 经营活动现金流(TTM) / 总市值\n"
        "经济含义：单位市值对应的现金流，即现金流收益率（earnings yield的现金流版本）\n"
        "符号处理/解读：值越高说明现金流相对市价越充裕，估值越有吸引力\n"
        "缺失处理：PCF数据缺失时返回空序列\n"
        "使用场景/局限：用于现金流角度估值，比PE更难被操纵，但PCF数据可得性可能有限"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty:
            return pd.Series(dtype=float)

        if "pcf_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pcf = valuation["pcf_ratio"].astype(float)
        series = safe_divide(1.0, pcf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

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
            include_valuation=True,
            **kwargs,
        )
        pcf = ctx.val("pcf_ratio")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(pcf) > 1e-12, 1.0 / pcf, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("cashflow_per_share_ttm", aliases=["每股现金流量净额"])


class CashflowPerShareTTMFactor(_SerialComputeBatchMixin, FactorBase):
    name = "cashflow_per_share_ttm"
    category = "financial"
    description = "每股现金流量净额 = 现金流量净额(TTM) / 总股本"
    detail = (
        "数据来源：现金流量表 (cashflow: net_increase_cash/operating_cash_flow)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM现金流量净额 = Σ(最近4个季度现金流量净额)\n2. 每股现金流量净额 = TTM现金流量净额 / 总股本\n3. 优先取净增加额(net_increase_cash)，回退到经营活动现金流(operating_cash_flow)\n"
        "经济含义：每股现金流量净额（TTM），衡量每股的现金创造能力\n"
        "符号处理/解读：正值表示每股现金净流入\n"
        "缺失处理：现金流或总股本数据缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估现金流水平，结合经营现金流更准确"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if cashflow_raw.empty:
            return pd.Series(dtype=float)

        net_cashflow = _get_col(
            cashflow_raw, ["net_increase_cash", "现金及现金等价物净增加额", "现金流量净额"]
        )
        if net_cashflow is None:
            net_cashflow = _get_col(
                cashflow_raw,
                [
                    "operating_cash_flow",
                    "net_operate_cash_flow",
                    "经营活动产生的现金流量净额",
                    "经营活动现金流量净额",
                ],
            )
        if net_cashflow is None:
            return pd.Series(dtype=float)

        net_cashflow_ttm = _ttm(net_cashflow.astype(float))
        total_shares = _get_total_shares(income_raw, balance_raw)
        if total_shares is None:
            return pd.Series(dtype=float)

        total_shares = total_shares.astype(float).reindex(
            net_cashflow_ttm.index, method="ffill"
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, net_cashflow_ttm / total_shares, np.nan
            )
        series = pd.Series(result, index=net_cashflow_ttm.index, dtype=float)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series
