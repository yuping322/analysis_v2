"""股权发行代理因子 — 补齐 MGMT 管理错定价六异象中缺失的两项

覆盖 docs/factors/smart_beta_14_gap_analysis.md 中 #11 MGMT 因子的数据缺口：
六异象中"净股票发行"和"复合股权发行"此前完全无法构造（无股票发行变动表）。
本模块用已有的 total_shares（总股本，资产负债表字段）时序变化构造这两项代理，
另补齐 NOA（净经营资产）与投资资产比，使 MGMT 六异象全部可算，并给出
MGMT 复合因子本身。

因子:
    - net_stock_issuance: 净股票发行 = ln(本期总股本/去年同期总股本)
    - composite_equity_issuance: 复合股权发行 = ln(市值增幅) - 累计股票收益率
    - net_operating_assets: 净经营资产(NOA)，scaled by 滞后总资产
    - investment_to_assets: 投资资产比（投资活动现金流出代理/总资产）
    - mgmt_mispricing: MGMT管理错定价复合因子（六异象截面排名均值）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._vectorize import get_or_create_ctx, panel_to_row_array, vec_to_wide
from .base import FactorBase, FactorRegistry


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, np.nan)


class _EquityIssuanceBatchFactor(FactorBase):
    """本模块因子共享基类 — compute() 委托给 compute_batch([symbol])。"""

    category = "equity_issuance"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol]


# =====================================================================
# 净股票发行 (Net Stock Issuance)
# =====================================================================


@FactorRegistry.register(
    "net_stock_issuance", aliases=["NET_STOCK_ISSUANCE", "净股票发行"]
)
class NetStockIssuanceFactor(_EquityIssuanceBatchFactor):
    """净股票发行 — 总股本同比对数变化，正值表示净增发，负值表示净回购。"""

    name = "net_stock_issuance"
    description = "净股票发行 = ln(本期总股本/去年同期总股本)"
    min_history = 20
    detail = (
        "数据来源：get_financial(balance: total_shares，总股本)\n"
        "构造/计算方法：NSI = ln(total_shares_t / total_shares_{t-4季度})\n"
        "（Daniel & Titman 2006 Net Stock Issuance 异象的季度可比版）\n"
        "经济含义：正值=期内净增发(稀释)，负值=净回购；高NSI公司历史上未来收益偏低\n"
        "缺失处理：任一期总股本缺失或非正时返回 NaN"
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
            include_financial=True,
            **kwargs,
        )
        shares_now = ctx.fin("total_shares")
        shares_lag4 = ctx.fin_lag("total_shares", 4)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                (shares_now > 0) & (shares_lag4 > 0),
                np.log(np.where(shares_now > 0, shares_now, np.nan))
                - np.log(np.where(shares_lag4 > 0, shares_lag4, np.nan)),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 复合股权发行 (Composite Equity Issuance)
# =====================================================================


@FactorRegistry.register(
    "composite_equity_issuance",
    aliases=["COMPOSITE_EQUITY_ISSUANCE", "复合股权发行"],
)
class CompositeEquityIssuanceFactor(_EquityIssuanceBatchFactor):
    """复合股权发行 — 市值增长中无法用股价涨幅解释的部分（来自发行新股）。"""

    name = "composite_equity_issuance"
    description = "复合股权发行 = ln(本期市值/去年同期市值) - 期间累计股票收益率"
    min_history = 260
    detail = (
        "数据来源：get_valuation(market_cap)，get_stock_daily(close)\n"
        "构造/计算方法（Daniel & Titman 2006）：\n"
        "CEI = ln(市值_t/市值_{t-252交易日}) - r_cum(t-252,t)\n"
        "其中 r_cum 为区间累计收益率（复权价计算）\n"
        "经济含义：市值增长若主要来自发行新股而非股价上涨，CEI偏高，"
        "历史上预示未来收益偏低（与净股票发行同源异象，但用市值而非股本，"
        "隐含捕捉了增发定价/可转债转股等股本以外的股权融资渠道）\n"
        "缺失处理：不足252个交易日历史时返回 NaN"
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
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        market_cap = ctx.val("market_cap")
        mc_lag = _rshift(market_cap, ctx.gl, 252).to_numpy(dtype=float)
        close_lag = _rshift(ctx.close, ctx.gl, 252).to_numpy(dtype=float)

        mc_growth = np.where(
            (market_cap > 0) & (mc_lag > 0),
            np.log(np.where(market_cap > 0, market_cap, np.nan))
            - np.log(np.where(mc_lag > 0, mc_lag, np.nan)),
            np.nan,
        )
        cum_return = _safe_div(ctx.close - close_lag, close_lag)
        result = mc_growth - cum_return
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 净经营资产 (Net Operating Assets, NOA)
# =====================================================================


@FactorRegistry.register(
    "net_operating_assets", aliases=["NET_OPERATING_ASSETS", "NOA", "净经营资产"]
)
class NetOperatingAssetsFactor(_EquityIssuanceBatchFactor):
    """净经营资产(NOA) = (经营性资产-经营性负债)/滞后总资产。

    复用已注册的 operating_assets(经营性资产)/operating_liability(经营性负债)
    因子，避免重复实现同一口径。
    """

    name = "net_operating_assets"
    description = "净经营资产(NOA) = (经营性资产-经营性负债)/滞后4期总资产"
    min_history = 20
    detail = (
        "数据来源：复用已注册因子 operating_assets(=总资产-金融资产)、"
        "operating_liability(=总负债-金融负债)；get_financial(balance: total_assets)\n"
        "构造/计算方法（Hirshleifer et al. 2004 NOA异象）：\n"
        "NOA = (经营性资产-经营性负债) / 总资产_{t-4季度}\n"
        "经济含义：NOA越高，账面资产中经营性资产占比越大且扩张越快，"
        "高NOA公司历史上未来收益偏低（会计操纵/过度投资的代理）\n"
        "缺失处理：经营性资产/负债因子或滞后总资产缺失时返回 NaN"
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
            include_financial=True,
            **kwargs,
        )
        oa_df = FactorRegistry.get("operating_assets").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        ol_df = FactorRegistry.get("operating_liability").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        oa_arr = panel_to_row_array(oa_df, ctx)
        ol_arr = panel_to_row_array(ol_df, ctx)
        total_assets_lag4 = ctx.fin_lag("total_assets", 4)

        result = _safe_div(oa_arr - ol_arr, total_assets_lag4)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 投资资产比 (Investment to Assets)
# =====================================================================


@FactorRegistry.register(
    "investment_to_assets", aliases=["INVESTMENT_TO_ASSETS", "投资资产比"]
)
class InvestmentToAssetsFactor(_EquityIssuanceBatchFactor):
    """投资资产比 = 投资活动现金净流出（CapEx代理）/ 总资产。"""

    name = "investment_to_assets"
    description = "投资资产比 = -投资活动现金流净额/总资产（无独立CapEx科目时的代理）"
    min_history = 20
    detail = (
        "数据来源：get_financial(cashflow: invest_cash_flow，"
        "投资活动产生的现金流量净额；balance: total_assets)\n"
        "构造/计算方法：InvToAssets = -投资活动现金流净额 / 总资产\n"
        "近似说明：本地财务字段规范化层（core/fin_normalize.py）未暴露独立的"
        "购建固定资产支付现金(CapEx)科目，用投资活动现金流净额(通常为负，"
        "取负号后为正)整体代理资本性支出强度，会把处置长期资产收到的现金、"
        "对外股权/债权投资一并计入，比纯CapEx口径更宽\n"
        "经济含义：投资率越高，历史上未来收益越低（过度投资/资产增长异象的分量）\n"
        "缺失处理：总资产缺失或非正时返回 NaN"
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
            include_financial=True,
            **kwargs,
        )
        invest_cash_flow = ctx.fin("invest_cash_flow")
        total_assets = ctx.fin("total_assets")
        result = _safe_div(-invest_cash_flow, total_assets)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# MGMT 管理错定价复合因子
# =====================================================================


@FactorRegistry.register("mgmt_mispricing", aliases=["MGMT_MISPRICING", "MGMT错定价"])
class MgmtMispricingFactor(_EquityIssuanceBatchFactor):
    """MGMT管理错定价 — 六异象截面排名均值（净股票发行/复合股权发行/应计/

    净经营资产/资产增长/投资资产比）。
    """

    name = "mgmt_mispricing"
    description = (
        "MGMT管理错定价 = 六异象(净股票发行/复合股权发行/应计/NOA/"
        "资产增长/投资资产比)截面排名均值"
    )
    min_history = 260
    detail = (
        "数据来源：复用本模块 net_stock_issuance/composite_equity_issuance/"
        "net_operating_assets/investment_to_assets，以及已注册的 ACCRUAL、"
        "total_asset_growth_rate\n"
        "构造/计算方法：六个分量各自按日期截面做百分位排名(0~1)后取等权均值\n"
        "（Stambaugh & Yuan 2017 MGMT因子的截面排名均值构造方式）\n"
        "经济含义：综合管理层行为异象打分，分值越高历史上未来收益越低"
        "（错定价程度越高、越应回避）\n"
        "缺失处理：六个分量中任一因子在该日期截面完全无值时，"
        "排名该分量按现有可用分量数等权重新分配"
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
            include_financial=True,
            include_valuation=True,
            **kwargs,
        )
        component_names = [
            "net_stock_issuance",
            "composite_equity_issuance",
            "ACCRUAL",
            "net_operating_assets",
            "total_asset_growth_rate",
            "investment_to_assets",
        ]
        panels = []
        for cname in component_names:
            factor = FactorRegistry.get(cname)
            df = factor.compute_batch(
                symbols,
                end_date=end_date,
                start_date=start_date,
                serial=serial,
                _ctx=ctx,
            )
            if df is None or df.empty:
                continue
            panels.append(df.rank(axis=1, pct=True))
        if not panels:
            return pd.DataFrame()
        stacked = pd.concat(panels).groupby(level=0).mean()
        return stacked.reindex(columns=symbols)
