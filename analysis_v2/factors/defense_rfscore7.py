"""RFScore7 基本面质量因子（Piotroski-style 7 信号打分）。

7 个信号各 +1 分，总分 0-7:
1. ROA > 0                       — 净利润(TTM) / 总资产 > 0
2. ΔROA > 0                      — 同比 ROA 改善 (shift(4))
3. OCFOA > 0                     — 经营活动现金流(TTM) / 总资产 > 0
4. ACCRUAL = OCFOA - ROA < 0     — 应计项为负（现金流优于利润）
5. ΔLEVER < 0                    — 资产负债率同比下降
6. ΔMARGIN > 0                   — 毛利率（TTM）同比改善
7. ΔTURN > 0                     — 资产周转率（营收TTM/总资产）同比改善

计算细节：
- 所有 TTM 指标 = 最近 4 个季度滚动求和
- 同比 = 当前期 TTM - 4 季度前 TTM
- 数据不全时返回 0 分（容错）

参考: testlixingren/strategies/rfscore_offensive
回测: 年化 +20.62%, Sharpe 0.97 (2022熊市 +10%)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry
from .financials import (
    _get_col,
    _normalize_balance,
    _normalize_cashflow,
    _normalize_income,
)

logger = logging.getLogger(__name__)


def _calc_ttm_simple(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return series.rolling(4, min_periods=4).sum()


@FactorRegistry.register(
    "rfscore7",
    aliases=["RFScore7", "rf_score7"],
    category="quality",
)
class RFScore7Factor(FactorBase):
    name = "rfscore7"
    category = "quality"
    description = "RFScore7 基本面 7 信号打分（0-7）"
    detail = (
        "Piotroski-style 7 信号: ROA>0 / ΔROA>0 / OCFOA>0 / ACCRUAL<0 / ΔLEVER<0 / ΔMARGIN>0 / ΔTURN>0\n"
        "1. ROA = net_profit_ttm / total_assets\n"
        "2. ΔROA = ROA - ROA.shift(4)\n"
        "3. OCFOA = net_operate_cash_flow_ttm / total_assets\n"
        "4. ACCRUAL = OCFOA - ROA\n"
        "5. ΔLEVER = (total_liabilities/total_assets) - shift(4)\n"
        "6. ΔMARGIN = gross_margin_ttm - shift(4)\n"
        "7. ΔTURN = revenue_ttm/total_assets - shift(4)"
    )
    min_history = 400
    needs_backfill = True

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs: Any
    ) -> pd.Series:
        ds = self.data_source
        income_raw = ds.get_financial(symbol, table="income", period="quarterly")
        balance_raw = ds.get_financial(symbol, table="balance", period="quarterly")
        cashflow_raw = ds.get_financial(symbol, table="cashflow", period="quarterly")

        if income_raw.empty or balance_raw.empty or cashflow_raw.empty:
            logger.info("rfscore7[%s]: missing financial data, returning 0", symbol)
            return pd.Series(dtype=float)

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)
        cashflow = _normalize_cashflow(cashflow_raw)

        needed_cols = {
            "income": ["net_profit", "total_revenue", "operating_cost"],
            "balance": ["total_assets", "total_liabilities"],
            "cashflow": ["net_operate_cash_flow"],
        }
        has_income = all(c in income.columns for c in needed_cols["income"])
        has_balance = all(c in balance.columns for c in needed_cols["balance"])
        has_cashflow = all(c in cashflow.columns for c in needed_cols["cashflow"])
        if not (has_income and has_balance and has_cashflow):
            logger.info(
                "rfscore7[%s]: missing columns, income=%s balance=%s cashflow=%s",
                symbol,
                has_income,
                has_balance,
                has_cashflow,
            )
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        revenue = _get_col(income, ["total_revenue", "operating_revenue"])
        if revenue is None:
            return pd.Series(dtype=float)
        cost = income["operating_cost"].astype(float)
        total_assets = balance["total_assets"].astype(float)
        total_liab = balance["total_liabilities"].astype(float)
        nocf = cashflow["net_operate_cash_flow"].astype(float)

        common = net_profit.index.intersection(revenue.index)
        common = common.intersection(cost.index)
        common = common.intersection(total_assets.index)
        common = common.intersection(total_liab.index)
        common = common.intersection(nocf.index)
        if len(common) < 8:
            return pd.Series(dtype=float)

        net_profit = net_profit.reindex(common)
        revenue = revenue.reindex(common)
        cost = cost.reindex(common)
        total_assets = total_assets.reindex(common)
        total_liab = total_liab.reindex(common)
        nocf = nocf.reindex(common)

        with np.errstate(divide="ignore", invalid="ignore"):
            net_profit_ttm = _calc_ttm_simple(net_profit)
            revenue_ttm = _calc_ttm_simple(revenue)
            cost_ttm = _calc_ttm_simple(cost)
            nocf_ttm = _calc_ttm_simple(nocf)

            roa = safe_divide(net_profit_ttm, total_assets)
            ocfoa = safe_divide(nocf_ttm, total_assets)
            lever = safe_divide(total_liab, total_assets)
            gross_margin = safe_divide(revenue_ttm - cost_ttm, revenue_ttm)
            turnover = safe_divide(revenue_ttm, total_assets)

            delta_roa = roa - roa.shift(4)
            accrual = ocfoa - roa
            delta_lever = lever - lever.shift(4)
            delta_margin = gross_margin - gross_margin.shift(4)
            delta_turn = turnover - turnover.shift(4)

            score = pd.Series(0, index=common, dtype=float)
            mask_roa = roa > 0
            score[mask_roa] += 1
            mask_droa = delta_roa > 0
            score[mask_droa] += 1
            mask_ocfoa = ocfoa > 0
            score[mask_ocfoa] += 1
            mask_accrual = accrual < 0
            score[mask_accrual] += 1
            mask_dlever = delta_lever < 0
            score[mask_dlever] += 1
            mask_dmargin = delta_margin > 0
            score[mask_dmargin] += 1
            mask_dturn = delta_turn > 0
            score[mask_dturn] += 1

        # 前 4 期无同比数据，score=0 已足够
        if end_date:
            score = score[score.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            score = score.tail(count)
        return score

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs: Any,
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

        np_ttm = ctx.fin_ttm("net_profit")
        rev_ttm = ctx.fin_ttm("total_revenue")
        cost_ttm = ctx.fin_ttm("operating_cost")
        nocf_ttm = ctx.fin_ttm("net_operate_cash_flow")
        ta = ctx.fin("total_assets")
        tl = ctx.fin("total_liabilities")

        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

        with np.errstate(divide="ignore", invalid="ignore"):
            roa = safe_divide(np_ttm, ta)
            ocfoa = safe_divide(nocf_ttm, ta)
            lever = safe_divide(tl, ta)
            gm = safe_divide(rev_ttm - cost_ttm, rev_ttm)
            turn = safe_divide(rev_ttm, ta)

            roa_lag4 = group_shift_n_periods(
                roa, gl, ng, ctx.report_months, 4
            ).to_numpy(dtype=float)
            lever_lag4 = group_shift_n_periods(
                lever, gl, ng, ctx.report_months, 4
            ).to_numpy(dtype=float)
            gm_lag4 = group_shift_n_periods(gm, gl, ng, ctx.report_months, 4).to_numpy(
                dtype=float
            )
            turn_lag4 = group_shift_n_periods(
                turn, gl, ng, ctx.report_months, 4
            ).to_numpy(dtype=float)

            score = np.zeros_like(roa)
            score = np.where(roa > 0, score + 1, score)
            score = np.where(roa - roa_lag4 > 0, score + 1, score)
            score = np.where(ocfoa > 0, score + 1, score)
            score = np.where(ocfoa - roa < 0, score + 1, score)
            score = np.where(lever - lever_lag4 < 0, score + 1, score)
            score = np.where(gm - gm_lag4 > 0, score + 1, score)
            score = np.where(turn - turn_lag4 > 0, score + 1, score)

        return vec_to_wide(score, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "rfscore7_pb10",
    aliases=["RFScore7_PB10"],
    category="quality",
)
class RFScore7PB10Factor(FactorBase):
    """RFScore7 = 7 且 PB 最低 10% 分位"""

    name = "rfscore7_pb10"
    category = "quality"
    description = "RFScore7 满分(7) 且 PB 处于市场最低 10%"
    detail = (
        "当 rfscore7 == 7 且 pb_ratio 处于全市场最低 10% 分位时标记为 1，否则 0。\n"
        "结合高质量与低估值两个维度。"
    )
    min_history = 400
    needs_backfill = True
    cross_sectional = True
    phase = 2

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs: Any
    ) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        rfscore7 = FactorRegistry.get_or_none("rfscore7")
        if rfscore7 is None:
            return pd.DataFrame()

        score_df = rfscore7.compute_batch(
            symbols, end_date=end_date, serial=serial, start_date=start_date, **kwargs
        )
        if score_df.empty:
            return pd.DataFrame()

        ds = self.data_source
        if end_date is None:
            end_date = (
                score_df.index.max().strftime("%Y-%m-%d")
                if hasattr(score_df.index, "max")
                else None
            )

        count = kwargs.get("count", 500)
        pb_dfs = []
        for sym in symbols:
            val = ds.get_valuation(sym, end_date=end_date)
            if val is not None and not val.empty and "pb_ratio" in val.columns:
                pb = val["pb_ratio"].astype(float)
                pb.name = sym
                if end_date:
                    pb = pb[pb.index <= pd.Timestamp(end_date)]
                if not pb.empty:
                    pb_dfs.append(pb)

        if not pb_dfs:
            return pd.DataFrame()

        pb_panel = pd.concat(pb_dfs, axis=1)
        if pb_panel.empty:
            return pd.DataFrame()

        pb_panel = pb_panel.replace([np.inf, -np.inf], np.nan)
        common_dates = score_df.index.intersection(pb_panel.index)
        if common_dates.empty:
            return pd.DataFrame()

        score_aligned = score_df.loc[common_dates]
        pb_aligned = pb_panel.loc[common_dates]

        result = pd.DataFrame(0, index=common_dates, columns=symbols, dtype=float)
        for date in common_dates:
            s = score_aligned.loc[date]
            p = pb_aligned.loc[date]
            full_score = s == 7
            pb_valid = p[full_score].dropna()
            if len(pb_valid) < 10:
                continue
            threshold = pb_valid.quantile(0.1)
            selected = pb_valid[pb_valid <= threshold].index
            result.loc[date, selected] = 1.0

        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result
