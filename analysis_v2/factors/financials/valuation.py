"""
基础财务因子子模块
"""
from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import pandas as pd

from ...core.fin_cache import (
    _col_cache,
    _df_key,
    _norm_balance_cache,
    _norm_cashflow_cache,
    _norm_income_cache,
    _ttm_cache,
)
from ...core.utils import calc_ttm, safe_divide
from ...data._error import API_EXCEPTIONS
from ..base import FactorBase, FactorComputeError, FactorRegistry
from ...core.fin_normalize import (
    _NS,
    _normalize_balance,
    _normalize_cashflow,
    _normalize_income,
)

from ._utils import (
    _ttm,
    _get_col,
    _get_revenue,
    _get_total_shares,
    _calc_yoy_growth,
    _SerialComputeBatchMixin,
)

logger = logging.getLogger(__name__)

@FactorRegistry.register("PEG", aliases=["市盈率相对盈利增长比率"])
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
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods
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
        np_lag4 = group_shift_n_periods(np_ttm, gl, ng, ctx.report_months, 4).to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            growth = np.where(np.abs(np_lag4) > 1e-12, np_ttm / np_lag4 - 1, np.nan)

            valid = (pe > 0) & np.isfinite(growth) & (growth > 0)
            peg = np.full_like(pe, np.nan, dtype=float)
            peg[valid] = pe[valid] / (growth[valid] * 100)

            invalid = ~valid & np.isfinite(pe)
            if np.any(invalid):
                safe = np.abs(growth)
                safe = np.where(growth == 0, 0.001, safe)
                safe = np.where(growth > 0, safe, 0.001)
                peg[invalid] = pe[invalid] / (safe[invalid] * 100)

        return vec_to_wide(peg, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("net_asset_per_share", aliases=["每股净资产_pershare"])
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

@FactorRegistry.register(
    "predicted_earnings_to_price_ratio",
    aliases=["预测市盈率倒数", "forward_earnings_yield"],
)
class PredictedEarningsToPriceRatioFactor(FactorBase):
    name = "predicted_earnings_to_price_ratio"
    category = "financial"
    description = "预测市盈率倒数 = 当年预测EPS / 最新收盘价"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps_mean)、日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n1. 预测市盈率倒数 = 当年预测EPS / 最新收盘价\n2. 即前瞻性盈利收益率 = 1 / 预测PE\n"
        "经济含义：预测市盈率的倒数，即前瞻性盈利收益率（forward earnings yield）\n"
        "符号处理/解读：值越高前瞻盈利收益率越高，估值越有吸引力\n"
        "缺失处理：预测数据或收盘价缺失时返回空序列\n"
        "使用场景/局限：用于前瞻性估值分析，比历史PE更具时效性"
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
        if not eps_cols:
            return pd.Series(dtype=float)

        forecast_eps = forecast[eps_cols[0]].dropna()
        if forecast_eps.empty:
            return pd.Series(dtype=float)

        eps_val = forecast_eps.iloc[-1]

        daily = self.data_source.get_stock_daily(symbol, end_date=end_date, count=1)
        if daily is None or daily.empty or "close" not in daily.columns:
            return pd.Series(dtype=float)
        close = daily["close"].iloc[-1]
        if pd.isna(close) or close < 1e-10:
            return pd.Series(dtype=float)

        ep = eps_val / close
        idx = (
            pd.DatetimeIndex([pd.Timestamp(end_date)])
            if end_date
            else pd.DatetimeIndex([pd.Timestamp.now()])
        )
        return pd.Series(ep, index=idx)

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
        f_eps = ctx.analyst("eps_mean")
        result = np.where(ctx.close > 1e-10, f_eps / ctx.close, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

@FactorRegistry.register("retained_earnings_per_share", aliases=["每股留存收益"])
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
