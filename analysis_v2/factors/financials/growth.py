"""
基础财务因子子模块
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ...core.utils import safe_divide
from ..base import FactorBase, FactorRegistry
from ._utils import (
    _calc_yoy_growth,
    _get_col,
)

logger = logging.getLogger(__name__)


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
            group_shift_n_periods,
        )

        # 直接用原始累计值同比对比去年同期（同一累计口径），不做去累计——
        # 见 financial_ops.py::yoy_ndarray 同一处修复的说明。
        lagged = group_shift_n_periods(revenue, gl, ng, ctx.report_months, 4).to_numpy(
            dtype=float
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(lagged) > 1e-12,
                (revenue - lagged) / np.abs(lagged) * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_asset_growth_rate", aliases=["净资产增长率"])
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


@FactorRegistry.register(
    "short_term_predicted_earnings_growth",
    aliases=["短期预测盈利增长率", "short_term_eps_growth"],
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
        # 与 compute_batch() 对齐：优先取 eps_mean（当期一致预期）→ eps_max
        # （更乐观的预期，proxy 为"上修空间"），列名不存在时才退回按
        # "eps"/"mean" 泛匹配的前两列——旧实现只做泛匹配，列顺序恰好是
        # [eps_mean, eps_min, ...]，取到的是 eps_min 而非 eps_max，与
        # compute_batch() 用的字段不一致（见 test_equivalence_financials_1.py
        # 的回归）。
        if "eps_mean" in forecast.columns and "eps_max" in forecast.columns:
            current_col, next_col = "eps_mean", "eps_max"
        else:
            numeric_cols = forecast.select_dtypes(include="number").columns.tolist()
            eps_cols = [
                c for c in numeric_cols if "eps" in c.lower() or "mean" in c.lower()
            ]
            if not eps_cols:
                eps_cols = numeric_cols
            if len(eps_cols) < 2:
                return pd.Series(dtype=float)
            current_col, next_col = eps_cols[0], eps_cols[1]

        forecast_vals = forecast[[current_col, next_col]].dropna(how="all").iloc[-1]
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
