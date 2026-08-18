"""行业相对估值因子 — 用已有 PE/PB + 行业分类构建，无需新数据源

覆盖 docs/factors/data_factor_roadmap.md B8"行业估值"的经济需求，但走的是
A类路径（不新增 akshare 适配器）：个股 pe_ratio/pb_ratio 与行业分类两者均已
在系统内注册且工作正常，本模块只是把二者按行业分组做截面聚合——
不依赖未经验证的 `stock_industry_pe_ratio_cninfo` 新数据源。

因子:
    - industry_relative_pe: 个股PE / 所属行业中位数PE
    - industry_pe_percentile: 个股PE 在所属行业内的截面分位数
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._vectorize import get_or_create_ctx, vec_to_wide
from .base import FactorBase, FactorRegistry


def _symbol_industry_map(data_source, symbols: list[str]) -> dict[str, str]:
    try:
        raw = data_source.get_industry_classification(symbols)
    except Exception:
        return {}
    if raw is None or raw.empty or "symbol" not in raw.columns:
        return {}
    ind_col = "industry" if "industry" in raw.columns else None
    if ind_col is None:
        ind_cols = [c for c in raw.columns if "industry" in str(c).lower()]
        if not ind_cols:
            return {}
        ind_col = ind_cols[0]
    return dict(zip(raw["symbol"].astype(str).str.lower(), raw[ind_col], strict=False))


class _IndustryRelativeValuationFactor(FactorBase):
    category = "valuation"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol]


@FactorRegistry.register(
    "industry_relative_pe", aliases=["INDUSTRY_RELATIVE_PE", "行业相对PE"]
)
class IndustryRelativePeFactor(_IndustryRelativeValuationFactor):
    """个股PE相对所属行业中位数PE的比值。"""

    name = "industry_relative_pe"
    description = "行业相对PE = 个股PE / 所属行业(申万一级)中位数PE"
    detail = (
        "数据来源：复用已注册因子 pe_ratio（ctx.val）、"
        "get_industry_classification(symbols)（申万一级行业映射）\n"
        "构造/计算方法：对每个交易日，按行业分组取 pe_ratio 的截面中位数，"
        "IndustryRelativePE = 个股pe_ratio / 该股所属行业当日中位数pe_ratio\n"
        "经济含义：剔除行业整体估值水平后的相对便宜度——同样PE=20的股票，"
        "在PE中位数10的行业里显著偏贵，在PE中位数30的行业里则偏便宜\n"
        "缺失处理：pe_ratio<=0（亏损股）或行业分类缺失时返回NaN；"
        "compute_batch 传入的股票池即为行业中位数的计算范围，"
        "跨不同股票池调用结果不可直接比较"
    )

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
            **kwargs,
        )
        if ctx.daily is None or ctx.daily.empty:
            return pd.DataFrame()
        pe = ctx.val("pe_ratio")
        sym_to_ind = _symbol_industry_map(self.data_source, symbols)
        if not sym_to_ind:
            return pd.DataFrame()

        tmp = pd.DataFrame(
            {
                "date": ctx.daily["date"].values,
                "symbol": ctx.daily["symbol"].values,
                "pe": pe,
            }
        )
        tmp["industry"] = tmp["symbol"].map(sym_to_ind)
        valid_pe = tmp["pe"].where(tmp["pe"] > 0)
        industry_median = valid_pe.groupby([tmp["date"], tmp["industry"]]).transform(
            "median"
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                (tmp["pe"] > 0) & (industry_median > 0),
                tmp["pe"] / industry_median,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "industry_pe_percentile", aliases=["INDUSTRY_PE_PERCENTILE", "行业PE分位"]
)
class IndustryPePercentileFactor(_IndustryRelativeValuationFactor):
    """个股PE在所属行业内的截面分位数(0-1)。"""

    name = "industry_pe_percentile"
    description = "个股PE在所属行业(申万一级)内的截面分位数(0=最便宜, 1=最贵)"
    detail = (
        "数据来源：复用已注册因子 pe_ratio（ctx.val）、"
        "get_industry_classification(symbols)\n"
        "构造/计算方法：对每个交易日，在同一行业内对 pe_ratio 做截面百分位排名\n"
        "经济含义：比 industry_relative_pe 更稳健（不受极端值影响的排名版本），"
        "分位数越低代表在行业内估值排名越便宜\n"
        "缺失处理：pe_ratio<=0或行业分类缺失时返回NaN；同 industry_relative_pe，"
        "分位数基于 compute_batch 传入的股票池计算"
    )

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
            **kwargs,
        )
        if ctx.daily is None or ctx.daily.empty:
            return pd.DataFrame()
        pe = ctx.val("pe_ratio")
        sym_to_ind = _symbol_industry_map(self.data_source, symbols)
        if not sym_to_ind:
            return pd.DataFrame()

        tmp = pd.DataFrame(
            {
                "date": ctx.daily["date"].values,
                "symbol": ctx.daily["symbol"].values,
                "pe": pe,
            }
        )
        tmp["industry"] = tmp["symbol"].map(sym_to_ind)
        valid_pe = tmp["pe"].where(tmp["pe"] > 0)
        result = valid_pe.groupby([tmp["date"], tmp["industry"]]).transform(
            lambda s: s.rank(pct=True)
        )
        return vec_to_wide(
            result.to_numpy(dtype=float), ctx, symbols, start_date, self.name, **kwargs
        )
