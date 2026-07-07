"""
Predicted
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


@FactorRegistry.register("net_interest_expense", aliases=["净利息费用"])


