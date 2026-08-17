"""价值因子补齐 — 销售企业价值比 (S/EV)

覆盖 docs/factors/economic_completeness_audit.md 价值维度中"用现有数据可建"的
企业价值倍数缺口。

说明：EV/EBIT 已由现有 `ebit_to_ev` 覆盖；EV/EBITDA 因本地财务规范化层未暴露
折旧摊销(D&A)字段而无法可靠构建（视为需新字段，见审计文档更正）。此处补齐
S/EV（营收企业价值比），其分子分母字段均现成。

因子:
    - sales_to_ev: 营业收入TTM / 企业价值（越高越便宜，价值信号）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._vectorize import get_or_create_ctx, panel_to_row_array, vec_to_wide
from .base import FactorBase, FactorRegistry


@FactorRegistry.register(
    "sales_to_ev", aliases=["SALES_TO_EV", "S_EV", "营收企业价值比"]
)
class SalesToEvFactor(FactorBase):
    """营收企业价值比 S/EV = 营业收入TTM / (总市值 + 净债务)。"""

    name = "sales_to_ev"
    category = "value"
    description = "营收企业价值比 = 营业收入TTM / 企业价值(总市值+净债务)，越高越便宜"
    cross_sectional = True
    min_history = 20
    detail = (
        "数据来源：复用已注册因子 operating_revenue_ttm、net_debt；get_valuation(market_cap)\n"
        "构造/计算方法：\n"
        "企业价值 EV = 总市值 + 净债务（net_debt = 短期借款+长期借款+应付债券-货币资金，"
        "与系统 net_debt 因子口径一致）；S/EV = 营业收入TTM / EV\n"
        "经济含义：以企业价值（含债务）为分母的销售估值，相比市销率(S/P)考虑了资本"
        "结构差异，适合跨杠杆水平比较。S/EV 越高表示单位企业价值对应的营收越多、越便宜\n"
        "方向：与 ebit_to_ev/sales_to_price_ratio 一致，高=价值型\n"
        "缺失处理：EV<=0 或营收缺失时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol]

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        rev_df = FactorRegistry.get("operating_revenue_ttm").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        nd_df = FactorRegistry.get("net_debt").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        revenue = panel_to_row_array(rev_df, ctx)
        net_debt = panel_to_row_array(nd_df, ctx)
        market_cap = ctx.val("market_cap")

        ev = market_cap + net_debt
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(ev > 0, revenue / ev, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
