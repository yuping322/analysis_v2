"""
Growth
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..base import FactorBase, FactorRegistry
from ..core.fin_normalize import _normalize_balance, _normalize_income
from ..core.utils import safe_divide
from ._utils import _SerialComputeBatchMixin, _get_col, _get_revenue, _get_total_shares, _ttm, _calc_yoy_growth

logger = logging.getLogger(__name__)


class IncNetProfitYOYFactor(FactorBase):
    name = "inc_net_profit_yoy"
    category = "financial"
    description = (
        "净利润同比增长%（(本期净利润 - 去年同期净利润) / |去年同期净利润| * 100）"
    )
    detail = (
        "数据来源：利润表 (income: net_profit/净利润)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期净利润 - 去年同期净利润) / |去年同期净利润| × 100%\n2. 实现方式：(net_profit - net_profit.shift(4)) / |net_profit.shift(4)| × 100\n"
        "经济含义：净利润同比增长率（百分比）\n"
        "符号处理/解读：正值表示同比增长，负值表示同比下降；分母取绝对值确保正负方向正确\n"
        "缺失处理：净利润数据不足4个季度时返回空序列\n"
        "使用场景/局限：核心成长性指标，用于分析企业盈利增长趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(net_profit) * 100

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
        result = ctx.fin_yoy("net_profit") * 100
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_op_profit_yoy",
    aliases=["inc_operation_profit_year_on_year", "营业利润同比增长%"],
)


class IncOpProfitYOYFactor(FactorBase):
    name = "inc_op_profit_yoy"
    category = "financial"
    description = "营业利润同比增长%"
    detail = (
        "数据来源：利润表 (income: operating_profit/营业利润)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期营业利润 - 去年同期营业利润) / |去年同期营业利润| × 100%\n2. 实现方式：(operating_profit - operating_profit.shift(4)) / |operating_profit.shift(4)| × 100\n"
        "经济含义：营业利润同比增长率（百分比）\n"
        "符号处理/解读：正值表示同比增长，负值表示同比下降\n"
        "缺失处理：营业利润数据不足时返回空序列\n"
        "使用场景/局限：用于分析主营业务盈利增长趋势，比净利润增长更聚焦核心业务"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(op_profit) * 100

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
        result = ctx.fin_yoy("operating_profit") * 100
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("inc_return", aliases=["inc_return", "ROE变化"])


class IncReturnFactor(FactorBase):
    name = "inc_return"
    category = "financial"
    description = "ROE变化（本期ROE - 去年同期ROE）"
    detail = (
        "数据来源：ROE_Pct因子 (roe_pct)\n"
        "构造/计算方法：\n1. ROE变化 = 本期ROE% - 去年同期ROE%\n2. 实现方式：roe_pct - roe_pct.shift(4)\n"
        "经济含义：ROE的变化幅度（百分点），衡量盈利能力改善或恶化\n"
        "符号处理/解读：正值表示ROE上升（盈利改善），负值表示ROE下降（盈利恶化）\n"
        "缺失处理：ROE数据不足时返回空序列\n"
        "使用场景/局限：用于分析企业盈利能力变化趋势，杜邦分析辅助指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roe_factor = FactorRegistry.get("roe_pct")
        if roe_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        fetch_count = max(count or 8, 12) + 4
        roe = roe_factor.compute(symbol, end_date=None, count=fetch_count)
        if roe.empty:
            return pd.Series(dtype=float)

        series = roe - roe.shift(4)
        series = series.dropna()

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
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
        np_profit = ctx.fin("net_profit")
        te = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum_np = _decumulate_quarterly(np_profit, gl, ng, ctx.report_months, np.nan)
        te_lag1 = group_shift_n(te, gl, ng, 1).to_numpy(dtype=float)
        avg_eq = np.where(np.isnan(te_lag1), te, (te + te_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            roe_q = np.where(
                np.abs(avg_eq) > 1e-12, decum_np / avg_eq * 4 * 100, np.nan
            )
        roe_lag4 = group_shift_n(roe_q, gl, ng, 4).to_numpy(dtype=float)
        result = roe_q - roe_lag4
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_revenue_yoy", aliases=["inc_revenue_year_on_year", "营收同比增长%"]
)


class IncRevenueYOYFactor(FactorBase):
    name = "inc_revenue_yoy"
    category = "financial"
    description = (
        "营业收入同比增长%（(本期营收 - 去年同期营收) / |去年同期营收| * 100）"
    )
    detail = (
        "数据来源：利润表 (income: operating_revenue/营业收入)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期营业收入 - 去年同期营业收入) / |去年同期营业收入| × 100%\n2. 实现方式：(revenue - revenue.shift(4)) / |revenue.shift(4)| × 100\n"
        "经济含义：营业收入同比增长率（百分比）\n"
        "符号处理/解读：正值表示营收增长，负值表示营收下降\n"
        "缺失处理：营收数据不足时返回空序列\n"
        "使用场景/局限：核心成长性指标，衡量企业市场扩张速度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(revenue) * 100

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
        result = ctx.fin_yoy("operating_revenue") * 100
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_total_revenue_yoy", aliases=["inc_total_revenue_year_on_year"]
)


class IncTotalRevenueYOYFactor(FactorBase):
    name = "inc_total_revenue_yoy"
    category = "financial"
    description = "营业总收入同比增长%"
    detail = (
        "数据来源：利润表 (income: total_revenue/营业总收入)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期营业总收入 - 去年同期营业总收入) / |去年同期营业总收入| × 100%\n2. 实现方式：(total_revenue - total_revenue.shift(4)) / |total_revenue.shift(4)| × 100\n"
        "经济含义：营业总收入同比增长率（百分比），包含主营业务和其他业务收入\n"
        "符号处理/解读：正值表示总营收增长，负值表示下降\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：用于分析企业整体收入增长趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        total_revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if total_revenue is None:
            total_revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if total_revenue is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(total_revenue) * 100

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
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum = _decumulate_quarterly(revenue, gl, ng, ctx.report_months, np.nan)
        lagged = group_shift_n(decum, gl, ng, 4).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(lagged) > 1e-12,
                (decum - lagged) / np.abs(lagged) * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])


class NetAssetGrowthRateFactor(FactorBase):
    name = "net_asset_growth_rate"
    category = "financial"
    description = "净资产增长率 = (当季股东权益 / 3季度前股东权益) - 1"
    detail = (
        "数据来源：资产负债表 (balance: total_equity/股东权益合计)\n"
        "构造/计算方法：\n1. 净资产增长率 = (本期股东权益 / 3季度前股东权益) - 1\n2. 实现方式：total_equity / total_equity.shift(3) - 1\n"
        "经济含义：净资产的季度环比增长率（滚动3季度），反映企业净资产积累速度\n"
        "符号处理/解读：正值表示净资产增长，负值表示净资产下降\n"
        "缺失处理：净资产数据不足3个季度时返回空序列\n"
        "使用场景/局限：用于分析企业内生积累和资本充实度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        if total_equity is None:
            return pd.Series(dtype=float)

        series = safe_divide(total_equity, total_equity.shift(3)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_asset_per_share", aliases=["每股净资产_pershare"])


class TotalProfitGrowthRateFactor(FactorBase):
    name = "total_profit_growth_rate"
    category = "financial"
    description = "利润总额增长率 = (今年利润总额TTM / 去年利润总额TTM) - 1"
    detail = (
        "数据来源：利润总额TTM因子 (total_profit_ttm)\n"
        "构造/计算方法：\n1. 利润总额TTM同比增长率 = (本期利润总额TTM / 4季度前利润总额TTM) - 1\n"
        "经济含义：利润总额的年度增长率\n"
        "符号处理/解读：正值表示利润增长\n"
        "缺失处理：依赖因子数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业税前利润增长趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        tp_ttm_factor = FactorRegistry.get("total_profit_ttm")
        if tp_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        tp_ttm = tp_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if tp_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(tp_ttm, tp_ttm.shift(4)) - 1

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
        tp_ttm = ctx.fin_ttm("total_profit")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        tp_ttm_lag4 = group_shift_n(tp_ttm, gl, ng, 4).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(tp_ttm_lag4) > 1e-12,
                tp_ttm / tp_ttm_lag4 - 1,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("total_profit_ttm", aliases=["利润总额TTM"])


class NetOperateCashflowGrowthRateFactor(FactorBase):
    name = "net_operate_cashflow_growth_rate"
    category = "financial"
    description = "经营活动现金流量净额增长率 = (今年OCF_TTM / 去年OCF_TTM) - 1"
    detail = (
        "数据来源：经营活动净现金流TTM因子 (net_operate_cash_flow_ttm)\n"
        "构造/计算方法：\n1. OCF_TTM同比增长率 = (本期经营现金流TTM / 4季度前经营现金流TTM) - 1\n"
        "经济含义：经营活动现金流的年度增长率\n"
        "符号处理/解读：正值表示经营现金流增长，企业造血能力增强\n"
        "缺失处理：依赖因子数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业现金流成长性，是盈利增长质量的验证指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ocf_ttm_factor = FactorRegistry.get("net_operate_cash_flow_ttm")
        if ocf_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        ocf_ttm = ocf_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if ocf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(ocf_ttm, ocf_ttm.shift(4)) - 1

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
        ocf_ttm = ctx.fin_ttm("operating_cash_flow")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        ocf_lag4 = group_shift_n(ocf_ttm, gl, ng, 4).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(ocf_lag4) > 1e-12,
                ocf_ttm / ocf_lag4 - 1,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_profit_margin_pct", aliases=["net_profit_margin_pct", "净利率%"]
)


class FinancingCashGrowthRateFactor(FactorBase):
    name = "financing_cash_growth_rate"
    category = "financial"
    description = "筹资活动现金流量净额增长率 = 过去12个月筹资现金流量净额 / 4季度前的12个月筹资现金流量净额 - 1"
    detail = (
        "数据来源：筹资活动现金流量净额TTM因子 (net_finance_cash_flow_ttm)\n"
        "构造/计算方法：\n1. 筹资现金流TTM同比增长率 = (本期筹资现金流TTM / 4季度前筹资现金流TTM) - 1\n"
        "经济含义：筹资活动现金流的年度增长率\n"
        "符号处理/解读：正值表示筹资现金流增长，可能意味着外部融资增加\n"
        "缺失处理：依赖因子数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业外部融资活动的变化趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        fcf_ttm_factor = FactorRegistry.get("net_finance_cash_flow_ttm")
        if fcf_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        fcf_ttm = fcf_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if fcf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(fcf_ttm, fcf_ttm.shift(4)) - 1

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
        from analysis_v2.factors._vectorize import get_or_create_ctx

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
        fcf_ttm_factor = FactorRegistry.get("net_finance_cash_flow_ttm")
        result_df = fcf_ttm_factor.compute_batch(
            symbols, end_date=end_date, _ctx=ctx, **kwargs
        )
        daily = ctx.daily
        dates = pd.to_datetime(daily["date"])
        syms = daily["symbol"].to_numpy()
        out = {}
        for sym in symbols:
            mask = syms == sym
            if mask.any():
                sym_dates = dates[mask]
                if sym in result_df.columns:
                    fcf_series = result_df[sym].reindex(sym_dates)
                else:
                    fcf_series = pd.Series(np.full(mask.sum(), np.nan), index=sym_dates)
                growth = safe_divide(fcf_series, fcf_series.shift(4)) - 1
                out[sym] = growth
            else:
                out[sym] = pd.Series(dtype=float)
        frame = pd.DataFrame(out)
        _start = start_date or (ctx.start_date if hasattr(ctx, "start_date") else None)
        if _start and not frame.empty:
            frame = frame.loc[frame.index >= pd.Timestamp(_start)]
        _count = kwargs.get("count") or (ctx.count if hasattr(ctx, "count") else None)
        if _count and not frame.empty:
            frame = frame.tail(int(_count))
        return frame


@FactorRegistry.register(
    "goods_sale_and_service_render_cash_ttm",
    aliases=["goods_sale_and_service_render_cash_ttm", "销售商品提供劳务收到的现金TTM"],
)


class PEGFactor(FactorBase):
    name = "PEG"
    category = "financial"
    description = "市盈率相对盈利增长比率 = PE / (归母公司净利润TTM增长率 * 100)"
    detail = (
        "数据来源：估值表 (pe_ratio)、归母净利润TTM因子 (np_parent_company_owners_ttm)\n"
        "构造/计算方法：\n1. PEG = PE / (归母净利润TTM同比增长率 × 100)\n2. 归母净利润TTM同比增长率 = (本期归母净利润TTM / 4季度前归母净利润TTM) - 1\n3. 当PE>0且增长率>0时直接计算，否则用替代参数（增长率取绝对值）\n"
        "经济含义：市盈率相对盈利增长比率，衡量估值与成长性的匹配程度，PEG<1通常表示低估\n"
        "符号处理/解读：PEG越低说明成长性相对估值越便宜；PE或增长率为负时结果可能失真\n"
        "缺失处理：PE或归母净利润TTM缺失时返回空序列\n"
        "使用场景/局限：适用于净利润持续增长的公司，不适用于亏损或周期性强且波动大的公司"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "pe_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pe = valuation["pe_ratio"].astype(float)

        np_parent_ttm_factor = FactorRegistry.get("np_parent_company_owners_ttm")
        if np_parent_ttm_factor is None:
            return pd.Series(dtype=float)

        np_parent_ttm = np_parent_ttm_factor.compute(
            symbol, end_date=end_date, **kwargs
        )
        if np_parent_ttm.empty:
            return pd.Series(dtype=float)

        np_growth = safe_divide(np_parent_ttm, np_parent_ttm.shift(4)) - 1

        common_idx = pe.index.intersection(np_growth.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        pe_aligned = pe.loc[common_idx]
        growth_aligned = np_growth.loc[common_idx]

        series = pd.Series(dtype=float, index=common_idx)
        valid = (pe_aligned > 0) & (growth_aligned > 0)
        series[valid] = safe_divide(pe_aligned[valid], growth_aligned[valid] * 100)
        invalid = ~valid
        if invalid.any():
            safe_growth = growth_aligned.replace(0, 0.001).abs()
            safe_growth = safe_growth.where(growth_aligned > 0, 0.001)
            series[invalid] = safe_divide(
                pe_aligned[invalid], safe_growth[invalid] * 100
            )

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
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            include_financial=True,
            **kwargs,
        )

        pe = ctx.val("pe_ratio")
        np_ttm = ctx.fin_ttm("net_profit_parent")

        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        np_lag4 = group_shift_n(np_ttm, gl, ng, 4).to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            growth = np.where(np.abs(np_lag4) > 1e-12, np_ttm / np_lag4 - 1, np.nan)

            valid = (pe > 0) & np.isfinite(growth) & (growth > 0)
            peg = np.full_like(pe, np.nan, dtype=float)
            peg[valid] = pe[valid] / (growth[valid] * 100)

            invalid = ~valid & np.isfinite(pe)
            if np.any(invalid):
                safe = np.where(
                    np.isfinite(growth) & (growth > 0),
                    np.where(np.abs(growth) < 1e-12, 0.001, np.abs(growth)),
                    0.001,
                )
                peg[invalid] = pe[invalid] / (safe[invalid] * 100)

        return vec_to_wide(peg, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 每股因子扩展
# ============================================================================


@FactorRegistry.register(
    "account_receivable_turnover",
    aliases=["account_receivable_turnover", "应收账款周转率"],
)


class ShortTermPredictedEarningsGrowthFactor(FactorBase):
    name = "short_term_predicted_earnings_growth"
    category = "financial"
    description = "短期预测盈利增长率 = (当年预测EPS - 上年实际EPS) / |上年实际EPS|"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps_mean)、财务指标表 (eps)\n"
        "构造/计算方法：\n1. 短期预测盈利增长率 = (当年预测EPS - 上年实际EPS) / |上年实际EPS|\n"
        "经济含义：分析师对当年EPS增长的预测幅度\n"
        "符号处理/解读：正值表示市场预期盈利增长，负值表示预期下滑\n"
        "缺失处理：预测或实际数据缺失时返回空序列；上年EPS过小（<1e-10）时返回NaN\n"
        "使用场景/局限：用于衡量市场短期盈利预期，辅助判断业绩拐点"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        actual = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if actual.empty or "eps" not in actual.columns:
            return pd.Series(dtype=float)

        actual_eps = actual["eps"].dropna()
        if actual_eps.empty:
            return pd.Series(dtype=float)

        last_actual = actual_eps.iloc[-1] if not actual_eps.empty else np.nan
        if pd.isna(last_actual) or abs(last_actual) < 1e-10:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        forecast_cols = [
            c for c in forecast.columns if "eps" in c.lower() and "mean" in c.lower()
        ]
        if not forecast_cols:
            # try first numeric column
            numeric_cols = forecast.select_dtypes(include="number").columns
            if len(numeric_cols) >= 2:
                forecast_cols = [numeric_cols[0]]
            else:
                return pd.Series(dtype=float)

        forecast_eps = forecast[forecast_cols[0]].dropna()
        if forecast_eps.empty:
            return pd.Series(dtype=float)

        forecast_val = forecast_eps.iloc[-1]
        growth = safe_divide(forecast_val - last_actual, abs(last_actual))
        idx = (
            pd.DatetimeIndex([pd.Timestamp(end_date)])
            if end_date
            else pd.DatetimeIndex([pd.Timestamp.now()])
        )
        return pd.Series(growth, index=idx)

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
            include_analyst=True,
            **kwargs,
        )
        f_eps = ctx.analyst("eps_mean")
        a_eps = ctx.fin("eps")
        last_actual_valid = a_eps.copy()
        growth = np.full_like(f_eps, np.nan, dtype=float)
        valid = (
            ~np.isnan(f_eps)
            & ~np.isnan(last_actual_valid)
            & (np.abs(last_actual_valid) > 1e-10)
        )
        growth[valid] = (f_eps[valid] - last_actual_valid[valid]) / np.abs(
            last_actual_valid[valid]
        )
        return vec_to_wide(growth, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "long_term_predicted_earnings_growth",
    aliases=["长期预测盈利增长率", "long_term_eps_growth"],
)


class LongTermPredictedEarningsGrowthFactor(FactorBase):
    name = "long_term_predicted_earnings_growth"
    category = "financial"
    description = "长期预测盈利增长率 = (下年预测EPS - 当年预测EPS) / |当年预测EPS|"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps相关字段)\n"
        "构造/计算方法：\n1. 长期预测盈利增长率 = (下年预测EPS - 当年预测EPS) / |当年预测EPS|\n"
        "经济含义：分析师对未来一年EPS增长的预测幅度（两年预测值之间的增长率）\n"
        "符号处理/解读：正值表示预期增长，负值表示预期下降\n"
        "缺失处理：预测数据不足两期时返回空序列\n"
        "使用场景/局限：用于衡量市场长期盈利预期，关注分析师一致预期的变化趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        numeric_cols = forecast.select_dtypes(include="number").columns.tolist()
        eps_cols = [
            c for c in numeric_cols if "eps" in c.lower() or "mean" in c.lower()
        ]
        if not eps_cols:
            eps_cols = numeric_cols
        if len(eps_cols) < 2:
            return pd.Series(dtype=float)

        forecast_vals = forecast[eps_cols].dropna(how="all").iloc[-1]
        if len(forecast_vals) < 2:
            return pd.Series(dtype=float)

        vals = forecast_vals.values[:2]
        if pd.isna(vals[0]) or abs(vals[0]) < 1e-10:
            return pd.Series(dtype=float)

        growth = safe_divide(vals[1] - vals[0], abs(vals[0]))
        idx = (
            pd.DatetimeIndex([pd.Timestamp(end_date)])
            if end_date
            else pd.DatetimeIndex([pd.Timestamp.now()])
        )
        return pd.Series(growth, index=idx)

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
            include_analyst=True,
            **kwargs,
        )
        f_eps_current = ctx.analyst("eps_mean")
        f_eps_next = ctx.analyst("eps_max")
        growth = np.full_like(f_eps_current, np.nan, dtype=float)
        valid = (
            ~np.isnan(f_eps_current)
            & ~np.isnan(f_eps_next)
            & (np.abs(f_eps_current) > 1e-10)
        )
        growth[valid] = (f_eps_next[valid] - f_eps_current[valid]) / np.abs(
            f_eps_current[valid]
        )
        return vec_to_wide(growth, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "predicted_earnings_to_price_ratio",
    aliases=["预测市盈率倒数", "forward_earnings_yield"],
)


