"""
Per Share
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


class EPSFactor(FactorBase):
    name = "eps"
    category = "financial"
    description = "每股收益（净利润 / 总股本）"
    detail = (
        "数据来源：财务指标表 (finance_indicators: eps)，回退到利润表 (income: eps/basic_eps/每股收益)，再回退到净利润/总股本计算\n"
        "构造/计算方法：\n1. EPS = 基本每股收益 = 净利润 / 总股本\n2. 优先取财务指标表eps字段\n3. 其次取利润表eps/basic_eps字段\n4. 最后手动计算：EPS = 净利润 / 总股本\n"
        "经济含义：每股净利润（基本每股收益）\n"
        "符号处理/解读：正值表示每股盈利，负值表示每股亏损\n"
        "缺失处理：三级数据源依次回退，全部缺失时返回空序列\n"
        "使用场景/局限：核心估值指标，用于计算市盈率(PE)，是投资者最关注的盈利指标之一"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "eps" in indicators.columns:
            series = indicators["eps"].astype(float)
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        eps_col = _get_col(income, ["eps", "basic_eps", "每股收益"])
        if eps_col is not None:
            series = eps_col
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        net_profit = _get_col(income, ["net_profit", "净利润"])
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        total_shares = _get_total_shares(income, balance)

        if net_profit is None or total_shares is None:
            return pd.Series(dtype=float)

        series = safe_divide(net_profit, total_shares)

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
        eps = ctx.fin("eps")
        net_profit = ctx.fin("net_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            eps_calc = np.where(
                np.abs(total_shares) > 1e-12, net_profit / total_shares, np.nan
            )
        result = np.where(np.isnan(eps), eps_calc, eps)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("eps_ttm", aliases=["每股收益TTM"])


class EPSTTMFactor(FactorBase):
    name = "eps_ttm"
    category = "financial"
    description = "每股收益TTM = 过去12个月归母净利润(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: net_profit_parent/net_profit)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM归母净利润 = Σ(最近4个季度归母净利润)\n2. EPS_TTM = TTM归母净利润 / 总股本\n3. 优先取归母净利润(net_profit_parent)，回退到净利润(net_profit)\n"
        "经济含义：滚动12个月每股收益，消除季节性因素\n"
        "符号处理/解读：正值表示过去12个月每股盈利\n"
        "缺失处理：利润数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于计算TTM市盈率(PE TTM)，比单季EPS更稳定"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(
            income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
        )
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])
        if np_parent is None:
            return pd.Series(dtype=float)

        np_parent_ttm = _ttm(np_parent)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = np_parent_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            np_parent_ttm.loc[common_idx], total_shares.loc[common_idx]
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
        np_parent_ttm = ctx.fin_ttm("net_profit_parent")
        if np.all(np.isnan(np_parent_ttm)):
            np_parent_ttm = ctx.fin_ttm("net_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, np_parent_ttm / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("financial_assets", aliases=["金融资产"])


class NetAssetPerShareFactor(FactorBase):
    name = "net_asset_per_share"
    category = "financial"
    description = "每股净资产 = 归属母公司所有者权益合计 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: equity_parent)、利润表或资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 归母净资产 = 归属母公司所有者权益合计\n2. 每股净资产 = 归母净资产 / 总股本\n3. 归属母公司所有者权益合计已扣除其他权益工具，无需二次扣除\n"
        "经济含义：每股归属于母公司的净资产\n"
        "符号处理/解读：值越高每股净资产越厚实，是股价的安全垫\n"
        "缺失处理：归属母公司所有者权益或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估企业每股内含价值，是市净率(PB)的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        parent_equity = _get_col(
            balance,
            [
                "TOTAL_PARENT_EQUITY",
                "equity_parent",
                "total_parent_equity",
                "parent_company_owners_equity",
                "归属母公司所有者权益合计",
            ],
        )

        if parent_equity is None:
            parent_equity = _get_col(
                balance, ["total_equity", "股东权益合计", "净资产"]
            )
        if parent_equity is None:
            return pd.Series(dtype=float)

        nav = parent_equity.copy()

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = nav.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(nav.loc[common_idx], total_shares.loc[common_idx])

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
        parent_equity = ctx.fin("equity_parent")
        if np.all(np.isnan(parent_equity)):
            parent_equity = ctx.fin("total_equity")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, parent_equity / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_assets_per_share", aliases=["net_assets", "每股净资产", "BPS"]
)


class NetAssetsPerShareFactor(FactorBase):
    name = "net_assets_per_share"
    category = "financial"
    description = "每股净资产（净资产 / 总股本）"
    detail = (
        "数据来源：资产负债表 (balance: net_assets_per_share/每股净资产，或 total_equity + total_shares 手动计算)\n"
        "构造/计算方法：\n1. 每股净资产 = 股东权益 / 总股本\n2. 优先直接取资产负债表net_assets_per_share字段\n3. 若无此字段则手动计算：BPS = total_equity / total_shares\n"
        "经济含义：每股净资产（BPS），即每股对应的账面权益价值\n"
        "符号处理/解读：值越高每股账面价值越高\n"
        "缺失处理：所有数据源均缺失时返回空序列\n"
        "使用场景/局限：用于计算市净率(PB)，适合银行、保险等重资产行业估值"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        nav = _get_col(balance, ["net_assets_per_share", "每股净资产"])
        if nav is not None:
            if end_date:
                nav = nav[nav.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                nav = nav.tail(count)
            return nav

        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        total_shares = _get_col(balance, ["total_shares", "总股本", "期末总股本"])

        if total_equity is None or total_shares is None:
            return pd.Series(dtype=float)

        # Note: Assumes total_equity and total_shares are in consistent units.
        # If total_equity is in 亿元 and total_shares is in 亿股, the result is in 元/股.
        series = safe_divide(total_equity, total_shares)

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
        total_equity = ctx.fin("total_equity")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                total_equity / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_debt", aliases=["净债务"])


class AdjustedProfitFactor(FactorBase):
    name = "adjusted_profit"
    category = "financial"
    description = "扣非净利润（扣除非经常性损益后的净利润）"
    detail = (
        "数据来源：利润表 (income)，字段 adjusted_net_profit / 扣除非经常性损益后的净利润\n"
        "构造/计算方法：\n1. 扣非净利润 = 直接取自利润表该字段\n2. 若不存在则取普通净利润并返回NaN\n"
        "经济含义：反映企业核心经营业务的净利润，排除资产处置、政府补贴等一次性损益干扰\n"
        "符号处理/解读：正值表示核心业务盈利，负值表示核心业务亏损\n"
        "缺失处理：扣非净利润字段不存在时返回普通净利润对应NaN，并记录警告\n"
        "使用场景/局限：用于评估企业可持续盈利能力，是利润质量分析的核心指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        adjusted = _get_col(
            income,
            [
                "adjusted_net_profit",
                "扣除非经常性损益后的净利润",
                "deducted_net_profit",
                "扣非净利润",
                "净利润(扣除非经常性损益)",
            ],
        )

        if adjusted is None:
            logger.warning(
                "adjusted_profit: 扣非净利润数据缺失，返回NaN。symbol=%s", symbol
            )
            net_profit = _get_col(income, ["net_profit", "净利润"])
            if net_profit is None:
                return pd.Series(dtype=float)
            return pd.Series(np.nan, index=net_profit.index)

        if end_date:
            adjusted = adjusted[adjusted.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            adjusted = adjusted.tail(count)

        return adjusted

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
        adjusted = ctx.fin("adjusted_net_profit")
        result = np.where(np.isnan(adjusted), ctx.fin("net_profit"), adjusted)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "adjusted_profit_per_share", aliases=["adjusted_profit_per_share", "每股扣非净利润"]
)


class AdjustedProfitPerShareFactor(FactorBase):
    name = "adjusted_profit_per_share"
    category = "financial"
    description = "每股扣非净利润 = 扣非净利润 / 总股本"
    detail = (
        "数据来源：利润表 (income: 扣非净利润)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股扣非净利润 = 扣非净利润 / 总股本\n2. 若扣非净利润缺失，则使用净利润代替\n"
        "经济含义：每股扣除非经常性损益后的净利润，衡量每股核心盈利能力\n"
        "符号处理/解读：正值表示每股核心盈利为正\n"
        "缺失处理：财务数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估核心盈利能力，消除股本变动影响"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        adjusted = _get_col(
            income_df,
            [
                "扣除非经常性损益后的净利润",
                "deducted_net_profit",
                "扣非净利润",
                "净利润(扣除非经常性损益)",
            ],
        )
        if adjusted is None:
            adjusted = _get_col(income_df, ["net_profit", "净利润"])

        total_shares = _get_total_shares(income_df, balance_df)

        if adjusted is None or total_shares is None:
            return pd.Series(dtype=float)

        common_idx = adjusted.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(adjusted.loc[common_idx], total_shares.loc[common_idx])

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
        adjusted = ctx.fin("adjusted_net_profit")
        if np.all(np.isnan(adjusted)):
            adjusted = ctx.fin("net_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, adjusted / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "administration_expense_ttm",
    aliases=["administration_expense_ttm", "管理费用TTM"],
)


class OperatingProfitPerShareFactor(FactorBase):
    name = "operating_profit_per_share"
    category = "financial"
    description = "每股营业利润 = 营业利润 / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_profit/营业利润)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业利润 = 营业利润 / 总股本\n"
        "经济含义：每股营业利润，衡量每股的主营业务盈利能力\n"
        "符号处理/解读：正值表示每股营业利润为正\n"
        "缺失处理：营业利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估主营业务盈利能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = op_profit.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(op_profit.loc[common_idx], total_shares.loc[common_idx])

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
        op_profit = ctx.fin("operating_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                op_profit / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["每股营业利润TTM"])


class OperatingProfitPerShareTTMFactor(FactorBase):
    name = "operating_profit_per_share_ttm"
    category = "financial"
    description = "每股营业利润TTM = 营业利润(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_profit)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业利润 = Σ(最近4个季度营业利润)\n2. 每股营业利润TTM = TTM营业利润 / 总股本\n"
        "经济含义：每股营业利润（TTM），滚动12个月每股主营业务盈利\n"
        "符号处理/解读：正值表示每股持续盈利\n"
        "缺失处理：营业利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用滚动口径评估每股主营业务盈利能力，消除季节性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        op_profit_ttm = _ttm(op_profit)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = op_profit_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            op_profit_ttm.loc[common_idx], total_shares.loc[common_idx]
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
        op_profit_ttm = ctx.fin_ttm("operating_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, op_profit_ttm / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_profit_ttm",
    aliases=["operating_profit_ttm", "营业利润TTM"],
)


class OperatingRevenuePerShareFactor(FactorBase):
    name = "operating_revenue_per_share"
    category = "financial"
    description = "每股营业收入 = 营业收入 / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业收入 = 营业收入 / 总股本\n"
        "经济含义：每股营业收入\n"
        "符号处理/解读：值越高每股营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income_df, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income_df, ["total_revenue", "营业总收入"])

        total_shares = _get_total_shares(income_df, balance_df)

        if revenue is None or total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue.loc[common_idx], total_shares.loc[common_idx])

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
        revenue = ctx.fin("operating_revenue")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                np.where(
                    np.isnan(revenue),
                    ctx.fin("total_revenue") / total_shares,
                    revenue / total_shares,
                ),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_revenue_per_share_ttm", aliases=["每股营业收入TTM"])


class OperatingRevenuePerShareTTMFactor(FactorBase):
    name = "operating_revenue_per_share_ttm"
    category = "financial"
    description = "每股营业收入TTM = 营业收入(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业收入 = Σ(最近4个季度营业收入)\n2. 每股营业收入TTM = TTM营业收入 / 总股本\n"
        "经济含义：每股营业收入（TTM）\n"
        "符号处理/解读：值越高每股滚动营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估滚动营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        revenue_ttm = _ttm(revenue)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue_ttm.loc[common_idx], total_shares.loc[common_idx])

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
        revenue_ttm = ctx.fin_ttm("operating_revenue")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                np.where(
                    np.isnan(revenue_ttm),
                    ctx.fin_ttm("total_revenue") / total_shares,
                    revenue_ttm / total_shares,
                ),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_revenue_ttm",
    aliases=["operating_revenue_ttm", "营业收入TTM"],
)


class NetOperateCashFlowPerShareFactor(FactorBase):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动净现金流 = 经营活动产生的现金流量净额 / 总股本"
    detail = (
        "数据来源：现金流量表 (cashflow: operating_cash_flow)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股经营活动净现金流 = 经营活动现金流量净额 / 总股本\n"
        "经济含义：每股经营活动净现金流，衡量每股的现金创造能力\n"
        "符号处理/解读：正值表示每股经营现金流为正，持续正值说明造血能力强\n"
        "缺失处理：经营现金流或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估每股现金流质量，是利润质量的验证指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        ocf = None
        cashflow_df = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if not cashflow_df.empty:
            ocf = _get_col(
                cashflow_df,
                [
                    "经营活动产生的现金流量净额",
                    "net_operate_cash_flow",
                    "经营活动现金流量净额",
                    "operating_cash_flow",
                    "operating_cf",
                ],
            )

        if ocf is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income_df, balance_df)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = ocf.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(ocf.loc[common_idx], total_shares.loc[common_idx])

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
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                ocf / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_ttm",
    aliases=["net_operate_cash_flow_ttm", "经营活动净现金流TTM"],
)


class CashflowPerShareTTMFactor(FactorBase):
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
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if cashflow.empty:
            return pd.Series(dtype=float)

        net_cashflow = _get_col(
            cashflow, ["net_increase_cash", "现金及现金等价物净增加额", "现金流量净额"]
        )
        if net_cashflow is None:
            net_cashflow = _get_col(
                cashflow,
                [
                    "operating_cash_flow",
                    "net_operate_cash_flow",
                    "经营活动产生的现金流量净额",
                    "经营活动现金流量净额",
                ],
            )
        if net_cashflow is None:
            return pd.Series(dtype=float)

        net_cashflow_ttm = _ttm(net_cashflow)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = net_cashflow_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            net_cashflow_ttm.loc[common_idx], total_shares.loc[common_idx]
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
        net_cashflow = ctx.fin_ttm("net_increase_cash")
        if np.all(np.isnan(net_cashflow)):
            net_cashflow = ctx.fin_ttm("operating_cash_flow")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, net_cashflow / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ebit",
    aliases=["ebit", "EBIT", "息税前利润"],
)


class CashAndEquivalentsPerShareFactor(FactorBase):
    name = "cash_and_equivalents_per_share"
    category = "financial"
    description = "每股现金及现金等价物余额 = 期末现金及现金等价物余额 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: cash_equivalents/cash_and_equivalents/货币资金)\n"
        "构造/计算方法：\n1. 每股现金及现金等价物 = 期末现金及现金等价物余额 / 总股本\n2. 优先取cash_equivalents字段，回退到货币资金\n"
        "经济含义：每股持有的现金及现金等价物\n"
        "符号处理/解读：值越高每股现金储备越充足，安全边际越大\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业现金充裕度和短期偿债能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        cash = _get_col(
            balance,
            ["cash_equivalents", "cash_and_equivalents", "期末现金及现金等价物余额"],
        )
        if cash is None:
            cash = _get_col(balance, ["cash_equivalents", "monetary_fund", "货币资金"])
        if cash is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = cash.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(cash.loc[common_idx], total_shares.loc[common_idx])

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
        cash = ctx.fin("cash_equivalents")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(total_shares) > 1e-12, cash / total_shares, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("cash_flow_to_price_ratio", aliases=["现金流市值比"])


class CapitalReserveFundPerShareFactor(FactorBase):
    name = "capital_reserve_fund_per_share"
    category = "financial"
    description = "每股资本公积金 = 资本公积金 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: capital_reserve/capital_reserve_fund/资本公积金/资本公积)、利润表或资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股资本公积金 = 资本公积金 / 总股本\n"
        "经济含义：每股资本公积金，反映股本溢价、接受捐赠等形成的资本积累\n"
        "符号处理/解读：值越高资本公积越充裕，企业转增股本潜力越大\n"
        "缺失处理：资本公积金或总股本数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业股本扩张（转增股本）潜力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        capital_reserve = _get_col(
            balance,
            ["capital_reserve", "capital_reserve_fund", "资本公积金", "资本公积"],
        )
        if capital_reserve is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = capital_reserve.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            capital_reserve.loc[common_idx], total_shares.loc[common_idx]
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
        capital_reserve = ctx.fin("capital_reserve")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, capital_reserve / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "cash_and_equivalents_per_share", aliases=["每股现金及现金等价物余额"]
)


class SurplusReserveFundPerShareFactor(FactorBase):
    name = "surplus_reserve_fund_per_share"
    category = "financial"
    description = "每股盈余公积金 = 盈余公积金 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: surplus_reserve/surplus_reserve_fund/盈余公积金)、利润表/资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股盈余公积金 = 盈余公积金 / 总股本\n"
        "经济含义：每股盈余公积金，反映从税后利润中提取的积累资金\n"
        "符号处理/解读：值越高盈余积累越充裕\n"
        "缺失处理：盈余公积金或总股本缺失时返回空序列\n"
        "使用场景/局限：用于分析企业利润留存和资本积累情况"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        surplus = _get_col(
            balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"]
        )
        if surplus is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = surplus.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(surplus.loc[common_idx], total_shares.loc[common_idx])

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
        surplus = ctx.fin("surplus_reserve")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                surplus / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "total_asset_turnover",
    aliases=["total_asset_turnover", "总资产周转率"],
)


class RetainedEarningsPerShareFactor(FactorBase):
    name = "retained_earnings_per_share"
    category = "financial"
    description = "每股留存收益 = 留存收益 / 总股本"
    detail = (
        "数据来源：留存收益因子 (retained_earnings)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股留存收益 = 留存收益 / 总股本\n"
        "经济含义：每股留存收益\n"
        "符号处理/解读：值越高每股留存积累越多\n"
        "缺失处理：留存收益因子或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估企业内生积累"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        re_factor = FactorRegistry.get("retained_earnings")
        if re_factor is None:
            return pd.Series(dtype=float)

        retained_earnings = re_factor.compute(symbol, end_date=None, **kwargs)
        if retained_earnings.empty:
            return pd.Series(dtype=float)

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = retained_earnings.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            retained_earnings.loc[common_idx], total_shares.loc[common_idx]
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
        surplus_reserve = ctx.fin("surplus_reserve")
        undistributed_profit = ctx.fin("undistributed_profit")
        total_shares = ctx.fin("total_shares")
        retained_earnings = np.nansum([surplus_reserve, undistributed_profit], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, retained_earnings / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("retained_profit_per_share", aliases=["每股未分配利润"])


class RetainedProfitPerShareFactor(FactorBase):
    name = "retained_profit_per_share"
    category = "financial"
    description = "每股未分配利润 = 未分配利润 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: undistributed_profit/UNASSIGN_RPOFIT/未分配利润)、利润表/资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股未分配利润 = 未分配利润 / 总股本\n"
        "经济含义：每股未分配利润，反映可用于分配或再投资的留存利润\n"
        "符号处理/解读：正值表示有可分配利润，值越高分红潜力越大\n"
        "缺失处理：未分配利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估企业分红能力和内生积累"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        undistributed = _get_col(
            balance, ["undistributed_profit", "UNASSIGN_RPOFIT", "未分配利润"]
        )
        if undistributed is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = undistributed.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            undistributed.loc[common_idx], total_shares.loc[common_idx]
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
        undistributed_profit = ctx.fin("undistributed_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                undistributed_profit / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "rnoa_ttm",
    aliases=["rnoa_ttm", "RNOA"],
)


class TotalOperatingCostPerShareFactor(FactorBase):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本 = 营业总成本 / 总股本"
    detail = (
        "数据来源：利润表 (income: total_operating_cost/营业总成本，或 operating_cost+sale_expense+admin_expense+financial_expense 手动加总)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业总成本 = 营业总成本 / 总股本\n2. 若无总成本字段，则手动加总：营业总成本 = 营业成本 + 销售费用 + 管理费用 + 财务费用\n"
        "经济含义：每股营业总成本\n"
        "符号处理/解读：值越高每股成本负担越重\n"
        "缺失处理：成本数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估成本结构"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        total_cost = _get_col(
            income_df,
            [
                "营业总成本",
                "total_operating_cost",
            ],
        )
        if total_cost is None:
            operating_cost = _get_col(income_df, ["operating_cost", "营业成本"])
            sale_expense = _get_col(income_df, ["sale_expense", "销售费用"])
            admin_expense = _get_col(income_df, ["admin_expense", "管理费用"])
            financial_expense = _get_col(income_df, ["financial_expense", "财务费用"])

            components = []
            if operating_cost is not None:
                components.append(operating_cost)
            if sale_expense is not None:
                components.append(sale_expense)
            if admin_expense is not None:
                components.append(admin_expense)
            if financial_expense is not None:
                components.append(financial_expense)

            if not components:
                return pd.Series(dtype=float)

            total_cost = pd.concat(components, axis=1).sum(axis=1)

        total_shares = _get_total_shares(income_df, balance_df)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = total_cost.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(total_cost.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("total_operating_revenue_ttm", aliases=["营业总收入TTM"])


class OperatingRevenueTTMFactor(FactorBase):
    name = "total_operating_revenue_ttm"
    category = "financial"
    description = "营业收入TTM = 最近4个季度营业收入之和"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM营业收入 = Σ(最近4个季度营业收入)\n2. 优先取operating_revenue，回退到total_revenue\n"
        "经济含义：滚动12个月营业收入总额\n"
        "符号处理/解读：正值表示营收规模\n"
        "缺失处理：营收字段不存在时返回空序列\n"
        "使用场景/局限：核心营收指标，用于计算营收增长率和各类比率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "operating_revenue" in income.columns:
            revenue = income["operating_revenue"].astype(float)
        elif "total_revenue" in income.columns:
            revenue = income["total_revenue"].astype(float)
        else:
            return pd.Series(dtype=float)

        result = _ttm(revenue)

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
        revenue = ctx.fin_ttm("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.isnan(revenue), ctx.fin_ttm("total_revenue"), revenue)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)