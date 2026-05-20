"""
财报比率因子 (第二组) — 使用真实数据源接口

这些因子通过 AbstractDataSource 获取真实财务数据：
- get_financial(table="income")    → 利润表
- get_financial(table="balance")   → 资产负债表
- get_financial(table="cashflow")  → 现金流量表
- get_valuation()                  → 市值等估值数据

✅ 已使用真实数据源 (非Mock)
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from analysis_v2.core.fin_cache import get_ttm as _cached_ttm
from analysis_v2.core.utils import safe_divide
from analysis_v2.factors.base import Factor, FactorRegistry
from analysis_v2.factors.commercial._commercial_utils import _apply_filter, _col
from analysis_v2.factors.context import DataContext

def _eval_fallback(self, ctx):
    """默认 evaluate。"""
    from ..compute_fallback_factor import _evaluate_via_compute
    return _evaluate_via_compute(self, ctx)


# ============================================================================
#  1. 长期负债 / 总资产
# ============================================================================
@FactorRegistry.register("long_debt_to_asset_ratio", aliases=["长期负债与总资产比"])
class LongDebtToAssetRatioFactor(Factor):
    name = "long_debt_to_asset_ratio"
    category = "financial"
    description = "长期负债/总资产 = long_term_debt / total_assets"
    detail = {
        "数据来源": "资产负债表: long_term_debt(长期借款), total_assets(资产总计)",
        "构造/计算方法": "长期负债 / 总资产 = long_term_debt / total_assets",
        "经济含义": "衡量企业长期资本结构中债务占比，反映长期偿债压力和财务杠杆水平",
        "符号处理/解读": "比值越高表示长期负债越多，财务杠杆越高；通常介于0-1之间；行业间差异较大",
        "缺失处理": "若长期负债或总资产字段缺失，返回空Series",
        "使用场景/局限": "适用于资本结构分析和偿债能力评估；重资产行业通常该比率较高；需结合行业特点解读",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ltd": ("financial", "long_term_debt", "quarterly"),
        "ta": ("financial", "total_assets", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(safe_divide(ctx["ltd"], ctx["ta"]), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        ltd = _col(balance, ["long_term_debt", "长期借款"])
        ta = _col(balance, ["total_assets", "资产总计"])
        if ltd is None or ta is None:
            return pd.Series(dtype=float)

        common = ltd.index.intersection(ta.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ltd.loc[common], ta.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  2. 长期负债 / 营运资本
# ============================================================================
@FactorRegistry.register(
    "long_debt_to_working_capital_ratio", aliases=["长期负债与营运资本比"]
)
class LongDebtToWorkingCapitalRatioFactor(Factor):
    name = "long_debt_to_working_capital_ratio"
    category = "financial"
    description = (
        "长期负债/营运资本 = long_term_debt / (current_assets - current_liabilities)"
    )
    detail = {
        "数据来源": "资产负债表: long_term_debt(长期借款), current_assets(流动资产合计), current_liabilities(流动负债合计)",
        "构造/计算方法": "长期负债 / 营运资本 = long_term_debt / (current_assets - current_liabilities)",
        "经济含义": "衡量长期负债与营运资本的比率，反映长期资本对短期运营的覆盖能力",
        "符号处理/解读": "比值越低表示长期财务状况越稳健；若营运资本为负，该指标为负且意义较差",
        "缺失处理": "若长期负债、流动资产或流动负债字段缺失，返回空Series",
        "使用场景/局限": "适用于流动性风险评估；营运资本为负时需谨慎解读；结合流动比率综合判断",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ltd": ("financial", "long_term_debt", "quarterly"),
        "ca": ("financial", "current_assets", "quarterly"),
        "cl": ("financial", "current_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ltd = ctx["ltd"].astype(np.float64)
        ca = ctx["ca"].astype(np.float64)
        cl = ctx["cl"].astype(np.float64)
        wc = ca - cl
        return np.asarray(safe_divide(ltd, wc), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        ltd = _col(balance, ["long_term_debt", "长期借款"])
        ca = _col(balance, ["current_assets", "流动资产合计", "流动资产"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if any(x is None for x in [ltd, ca, cl]):
            return pd.Series(dtype=float)

        common = ltd.index.intersection(ca.index).intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        working_capital = ca.loc[common] - cl.loc[common]
        result = safe_divide(ltd.loc[common], working_capital)

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  3. 超速动比率 = (货币资金+交易性金融资产)/流动负债
# ============================================================================
@FactorRegistry.register("super_quick_ratio", aliases=["超速动比率"])
class SuperQuickRatioFactor(Factor):
    name = "super_quick_ratio"
    category = "financial"
    description = "超速动比率 = (cash_equivalents + trading_financial_assets) / current_liabilities"
    detail = {
        "数据来源": "资产负债表: cash_equivalents(货币资金), trading_financial_assets(交易性金融资产), current_liabilities(流动负债合计)",
        "构造/计算方法": "(货币资金 + 交易性金融资产) / 流动负债合计",
        "经济含义": "比速动比率更保守的短期偿债能力指标，排除存货和应收账款，仅保留最流动性资产",
        "符号处理/解读": "比值越高短期偿债能力越强；通常大于1表示良好的短期流动性；接近或低于1时需关注",
        "缺失处理": "若货币资金或流动负债字段缺失，返回空Series；交易性金融资产缺失时仅用货币资金计算",
        "使用场景/局限": "适用于极端流动性风险评估；金融企业该指标解读方式不同；仅反映时点数据",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "cash": ("financial", "cash_equivalents", "quarterly"),
        "tfa": ("financial", "trading_financial_assets", "quarterly"),
        "cl": ("financial", "current_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cash = ctx["cash"].astype(np.float64)
        tfa = ctx["tfa"].astype(np.float64)
        cl = ctx["cl"].astype(np.float64)
        num = cash + np.nan_to_num(tfa, nan=0.0)
        return np.asarray(safe_divide(num, cl), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        cash = _col(balance, ["cash_equivalents", "货币资金"])
        tfa = _col(balance, ["trading_financial_assets", "交易性金融资产"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if cash is None or cl is None:
            return pd.Series(dtype=float)

        common = cash.index.intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        numerator = cash.loc[common].copy()
        if tfa is not None:
            common2 = numerator.index.intersection(tfa.index)
            if len(common2) > 0:
                numerator = numerator.add(tfa.loc[common2], fill_value=0)
        result = safe_divide(numerator, cl.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  4. 经营CF / 总市值
# ============================================================================
@FactorRegistry.register("cash_earnings_to_price_ratio", aliases=["现金流市值比"])
class CashEarningsToPriceRatioFactor(Factor):
    name = "cash_earnings_to_price_ratio"
    category = "financial"
    description = "经营CF/总市值 = operating_cash_flow / market_cap"
    detail = {
        "数据来源": "现金流量表: operating_cash_flow(经营活动产生的现金流量净额); 市值数据: market_cap",
        "构造/计算方法": "经营活动产生的现金流量净额 / 总市值",
        "经济含义": "衡量每单位市值对应的经营现金流，反映股票相对估值的现金流回报",
        "符号处理/解读": "比值越高表示单位市值的现金流回报越高；可类比PE的倒数( earnings/price )但使用更难操纵的现金流",
        "缺失处理": "若经营现金流或市值数据缺失，返回空Series",
        "使用场景/局限": "适用于价值投资筛选；现金流为负时该指标失去意义；需结合行业特点比较",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ocf": ("financial", "cf_operating_cash_flow", "quarterly"),
        "mcap": ("valuation", "market_cap", ""),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(safe_divide(ctx["ocf"], ctx["mcap"]), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(
            cashflow,
            ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"],
        )
        if ocf is None:
            return pd.Series(dtype=float)

        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)

        mcap = valuation["market_cap"].astype(float)
        mcap_ye = mcap.reindex(ocf.index, method="ffill")
        common = ocf.index.intersection(mcap_ye.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], mcap_ye.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  5. 经营CF TTM / 总负债
# ============================================================================
@FactorRegistry.register(
    "net_operate_cash_flow_to_total_liability",
    aliases=["经营现金流与总负债比"],
)
class NetOperateCashFlowToTotalLiabilityFactor(Factor):
    name = "net_operate_cash_flow_to_total_liability"
    category = "financial"
    description = "经营CF TTM/总负债 = operating_cash_flow / total_liabilities"
    detail = {
        "数据来源": "现金流量表: operating_cash_flow(经营活动产生的现金流量净额); 资产负债表: total_liabilities(负债合计)",
        "构造/计算方法": "经营活动产生的现金流量净额 / 负债合计",
        "经济含义": "衡量负债的现金流覆盖程度，反映企业用经营现金流偿还全部债务的能力",
        "符号处理/解读": "比值越高偿债能力越强；该指标属于覆盖率指标；通常越高越好但行业差异大",
        "缺失处理": "若经营现金流或总负债字段缺失，返回空Series",
        "使用场景/局限": "适用于偿债能力综合评估；适合杜邦分析体系；现金流为负时该指标失效",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ocf": ("financial", "cf_operating_cash_flow", "quarterly"),
        "tl": ("financial", "total_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(safe_divide(ctx["ocf"], ctx["tl"]), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(
            cashflow,
            ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"],
        )
        tl = _col(balance, ["total_liabilities", "负债合计"])
        if ocf is None or tl is None:
            return pd.Series(dtype=float)

        common = ocf.index.intersection(tl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], tl.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  6. 经营CF TTM / 流动负债
# ============================================================================
@FactorRegistry.register(
    "net_operate_cash_flow_to_total_current_liability",
    aliases=["经营现金流与流动负债比"],
)
class NetOperateCashFlowToTotalCurrentLiabilityFactor(Factor):
    name = "net_operate_cash_flow_to_total_current_liability"
    category = "financial"
    description = "经营CF TTM/流动负债 = operating_cash_flow / current_liabilities"
    detail = {
        "数据来源": "现金流量表: operating_cash_flow(经营活动产生的现金流量净额); 资产负债表: current_liabilities(流动负债合计)",
        "构造/计算方法": "经营活动产生的现金流量净额 / 流动负债合计",
        "经济含义": "衡量短期负债的现金流覆盖程度，反映企业短期偿债能力和经营现金流的充裕度",
        "符号处理/解读": "比值越高短期偿债能力越强；该指标反映主营业务产生的现金流对短期债务的保障程度",
        "缺失处理": "若经营现金流或流动负债字段缺失，返回空Series",
        "使用场景/局限": "适用于短期流动性风险评估；与流动比率结合使用效果更佳；需注意季节性波动",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ocf": ("financial", "cf_operating_cash_flow", "quarterly"),
        "cl": ("financial", "current_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(safe_divide(ctx["ocf"], ctx["cl"]), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(
            cashflow,
            ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"],
        )
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if ocf is None or cl is None:
            return pd.Series(dtype=float)

        common = ocf.index.intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], cl.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  7. 经营CF TTM / 净债务
# ============================================================================
@FactorRegistry.register(
    "net_operate_cash_flow_to_net_debt",
    aliases=["经营现金流与净债务比"],
)
class NetOperateCashFlowToNetDebtFactor(Factor):
    name = "net_operate_cash_flow_to_net_debt"
    category = "financial"
    description = "经营CF TTM/净债务 = operating_cash_flow / (total_liabilities - cash_equivalents)"
    detail = {
        "数据来源": "现金流量表: operating_cash_flow(经营活动产生的现金流量净额); 资产负债表: total_liabilities(负债合计), cash_equivalents(货币资金)",
        "构造/计算方法": "经营活动产生的现金流量净额 / (负债合计 - 货币资金)",
        "经济含义": "衡量净债务(剔除现金后的实际负债)的现金流覆盖程度，是评估企业真实偿债能力的核心指标",
        "符号处理/解读": "比值越高表示净债务偿付能力越强；该指标消除了现金持有量的影响，更能反映真实杠杆",
        "缺失处理": "若经营现金流、负债合计或货币资金字段缺失，返回空Series",
        "使用场景/局限": "适用于深度信用分析；该指标是债权人关注的核心指标；现金流为负时该指标失效",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ocf": ("financial", "cf_operating_cash_flow", "quarterly"),
        "tl": ("financial", "total_liabilities", "quarterly"),
        "cash": ("financial", "cash_equivalents", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ocf = ctx["ocf"].astype(np.float64)
        tl = ctx["tl"].astype(np.float64)
        cash = ctx["cash"].astype(np.float64)
        net_debt = tl - cash
        return np.asarray(safe_divide(ocf, net_debt), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(
            cashflow,
            ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"],
        )
        tl = _col(balance, ["total_liabilities", "负债合计"])
        cash = _col(balance, ["cash_equivalents", "货币资金"])
        if any(x is None for x in [ocf, tl, cash]):
            return pd.Series(dtype=float)

        common = ocf.index.intersection(tl.index).intersection(cash.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        net_debt = tl.loc[common] - cash.loc[common]
        result = safe_divide(ocf.loc[common], net_debt)

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  8. 经营CF / 总负债 (coverage)
# ============================================================================
@FactorRegistry.register(
    "net_operating_cash_flow_coverage",
    aliases=["经营现金流覆盖比率"],
)
class NetOperatingCashFlowCoverageFactor(Factor):
    name = "net_operating_cash_flow_coverage"
    category = "financial"
    description = "经营CF/总负债 = operating_cash_flow / total_liabilities"
    detail = {
        "数据来源": "现金流量表: operating_cash_flow(经营活动产生的现金流量净额); 资产负债表: total_liabilities(负债合计)",
        "构造/计算方法": "经营活动产生的现金流量净额 / 负债合计",
        "经济含义": "衡量企业整体负债的现金流覆盖率，反映经营现金流对全部债务的保障程度",
        "符号处理/解读": "比值越高偿债能力越强；该指标与net_operate_cash_flow_to_total_liability相同，是覆盖率指标",
        "缺失处理": "若经营现金流或总负债字段缺失，返回空Series",
        "使用场景/局限": "适用于综合偿债能力评估；该指标属于静态指标，需结合动态分析；现金流波动时需谨慎",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ocf": ("financial", "cf_operating_cash_flow", "quarterly"),
        "tl": ("financial", "total_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(safe_divide(ctx["ocf"], ctx["tl"]), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if balance.empty or cashflow.empty:
            return pd.Series(dtype=float)

        ocf = _col(
            cashflow,
            ["operating_cash_flow", "operating_cf", "经营活动产生的现金流量净额"],
        )
        tl = _col(balance, ["total_liabilities", "负债合计"])
        if ocf is None or tl is None:
            return pd.Series(dtype=float)

        common = ocf.index.intersection(tl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ocf.loc[common], tl.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  9. 存货周转率 = 营业成本 / 平均存货  ← 复杂，保留 _eval_fallback
# ============================================================================
@FactorRegistry.register("inventory_turnover_rate", aliases=["存货周转率"])
class InventoryTurnoverRateFactor(Factor):
    evaluate = _eval_fallback
    name = "inventory_turnover_rate"
    category = "financial"
    description = "存货周转率 = 营业成本 / 平均存货"
    detail = {
        "数据来源": "利润表: operating_cost(营业成本); 资产负债表: inventory(存货)",
        "构造/计算方法": "营业成本 / 平均存货 = operating_cost / ((inventory + inventory.shift(1)) / 2)",
        "经济含义": "衡量存货周转速度，反映企业销售能力和存货管理效率",
        "符号处理/解读": "比值越高表示存货周转越快，销售能力越强；但过高可能意味着存货不足",
        "缺失处理": "若营业成本或存货字段缺失，返回空Series；期初存货缺失时影响首期计算",
        "使用场景/局限": "适用于零售、制造等存货密集型行业；行业间差异大，需横向比较；季节性商品需注意周期匹配",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        cost = _col(income, ["operating_cost", "营业成本"])
        inv = _col(balance, ["inventory", "存货"])
        if cost is None or inv is None:
            return pd.Series(dtype=float)

        common = cost.index.intersection(inv.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common].sort_index()
        inv = inv.loc[common].sort_index()
        avg_inv = (inv + inv.shift(1)) / 2
        result = safe_divide(cost, avg_inv)

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  10. 总资产周转率TTM = 营收TTM / 平均总资产  ← 复杂，保留 _eval_fallback
# ============================================================================
@FactorRegistry.register("asset_turnover_ttm", aliases=["总资产周转率TTM"])
class AssetTurnoverTTMFactor(Factor):
    evaluate = _eval_fallback
    name = "asset_turnover_ttm"
    category = "financial"
    description = "总资产周转率TTM = 营业收入 / 平均总资产"
    detail = {
        "数据来源": "利润表: operating_revenue(营业收入); 资产负债表: total_assets(资产总计)",
        "构造/计算方法": "营业收入 / 平均总资产 = operating_revenue / ((total_assets + total_assets.shift(1)) / 2)",
        "经济含义": "衡量总资产的周转效率，反映企业利用全部资产产生收入的运营能力",
        "符号处理/解读": "比值越高表示资产利用效率越高，运营能力越强；不同行业差异显著",
        "缺失处理": "若营业收入或总资产字段缺失，返回空Series",
        "使用场景/局限": "适用于运营效率分析；杜邦分析核心指标之一；重资产与轻资产行业不可直接比较",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        revenue = _col(
            income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"]
        )
        ta = _col(balance, ["total_assets", "资产总计"])
        if revenue is None or ta is None:
            return pd.Series(dtype=float)

        common = revenue.index.intersection(ta.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common].sort_index()
        ta = ta.loc[common].sort_index()
        avg_ta = (ta + ta.shift(1)) / 2
        result = safe_divide(revenue, avg_ta)

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  11. 流动比率 = 流动资产 / 流动负债
# ============================================================================
@FactorRegistry.register("current_ratio", aliases=["流动比率"])
class CurrentRatioFactor(Factor):
    name = "current_ratio"
    category = "financial"
    description = "流动比率 = 流动资产 / 流动负债"
    detail = {
        "数据来源": "资产负债表: current_assets(流动资产合计), current_liabilities(流动负债合计)",
        "构造/计算方法": "流动资产 / 流动负债",
        "经济含义": "衡量短期偿债能力的基本指标，反映企业用流动资产偿付流动负债的能力",
        "符号处理/解读": "通常要求大于1，表示流动资产足以覆盖流动负债；1.5-2较为理想；过低则短期偿债风险高",
        "缺失处理": "若流动资产或流动负债字段缺失，返回空Series",
        "使用场景/局限": "适用于短期流动性风险评估；历史数据适合趋势分析；需注意季节性波动和行业特性",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ca": ("financial", "current_assets", "quarterly"),
        "cl": ("financial", "current_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(safe_divide(ctx["ca"], ctx["cl"]), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        ca = _col(balance, ["current_assets", "流动资产合计", "流动资产"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if ca is None or cl is None:
            return pd.Series(dtype=float)

        common = ca.index.intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(ca.loc[common], cl.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  12. 速动比率 = (流动资产 - 存货) / 流动负债
# ============================================================================
@FactorRegistry.register("quick_ratio", aliases=["速动比率"])
class QuickRatioFactor(Factor):
    name = "quick_ratio"
    category = "financial"
    description = "速动比率 = (流动资产 - 存货) / 流动负债"
    detail = {
        "数据来源": "资产负债表: current_assets(流动资产合计), inventory(存货), current_liabilities(流动负债合计)",
        "构造/计算方法": "(流动资产 - 存货) / 流动负债",
        "经济含义": "比流动比率更严格的短期偿债能力指标，排除存货(流动性较差)后的偿债保障程度",
        "符号处理/解读": "通常要求大于1；该指标消除了存货对流动性的影响；接近或高于1表示良好流动性",
        "缺失处理": "若流动资产、存货或流动负债任一字段缺失，返回空Series",
        "使用场景/局限": "适用于保守流动性分析；零售等存货密集型行业尤为重要；需与流动比率结合解读",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "ca": ("financial", "current_assets", "quarterly"),
        "inv": ("financial", "inventory", "quarterly"),
        "cl": ("financial", "current_liabilities", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ca = ctx["ca"].astype(np.float64)
        inv = ctx["inv"].astype(np.float64)
        cl = ctx["cl"].astype(np.float64)
        qa = ca - inv
        return np.asarray(safe_divide(qa, cl), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        ca = _col(balance, ["current_assets", "流动资产合计", "流动资产"])
        inv = _col(balance, ["inventory", "存货"])
        cl = _col(balance, ["current_liabilities", "流动负债合计", "流动负债"])
        if any(x is None for x in [ca, inv, cl]):
            return pd.Series(dtype=float)

        common = ca.index.intersection(inv.index).intersection(cl.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        quick_assets = ca.loc[common] - inv.loc[common]
        result = safe_divide(quick_assets, cl.loc[common])

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  13. ROE TTM = 净利润TTM / 平均净资产  ← 复杂，保留 _eval_fallback
# ============================================================================
@FactorRegistry.register("roe_ttm", aliases=["净资产收益率TTM"])
class RoeTTMFactor(Factor):
    evaluate = _eval_fallback
    name = "roe_ttm"
    category = "financial"
    description = "ROE TTM = 净利润TTM / 平均净资产"
    detail = {
        "数据来源": "利润表: net_profit_parent(归属于母公司股东的净利润); 资产负债表: total_equity(股东权益合计)",
        "构造/计算方法": "归母净利润TTM / 平均净资产 = calc_ttm(net_profit_parent) / ((total_equity + total_equity.shift(1)) / 2)",
        "经济含义": "衡量股东权益的回报率，反映企业使用自有资本的盈利能力和股东投资价值",
        "符号处理/解读": "越高表示盈利能力越强；巴菲特最看重的指标之一；需长期跟踪而非单期",
        "缺失处理": "若归母净利润或净资产字段缺失，返回空Series；TTM计算依赖连续季度数据",
        "使用场景/局限": "适用于盈利质量和股东价值评估；杜邦分析核心指标；注意高杠杆导致的ROE虚高",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        np_parent = _col(
            income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
        )
        te = _col(balance, ["total_equity", "股东权益合计", "所有者权益合计"])
        if np_parent is None or te is None:
            return pd.Series(dtype=float)

        np_ttm = _cached_ttm(np_parent, "fextra")

        common = np_ttm.index.intersection(te.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        np_ttm = np_ttm.loc[common].sort_index()
        te = te.loc[common].sort_index()
        avg_te = (te + te.shift(1)) / 2
        result = safe_divide(np_ttm, avg_te)

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  14. ROA TTM = 净利润TTM / 平均总资产  ← 复杂，保留 _eval_fallback
# ============================================================================
@FactorRegistry.register("roa_ttm", aliases=["总资产收益率TTM"])
class RoaTTMFactor(Factor):
    evaluate = _eval_fallback
    name = "roa_ttm"
    category = "financial"
    description = "ROA TTM = 净利润TTM / 平均总资产"
    detail = {
        "数据来源": "利润表: net_profit_parent(归属于母公司股东的净利润); 资产负债表: total_assets(资产总计)",
        "构造/计算方法": "归母净利润TTM / 平均总资产 = calc_ttm(net_profit_parent) / ((total_assets + total_assets.shift(1)) / 2)",
        "经济含义": "衡量总资产的盈利能力，反映企业利用全部资产创造利润的效率",
        "符号处理/解读": "越高表示资产利用效率越好；与ROE结合分析可判断财务杠杆效应",
        "缺失处理": "若归母净利润或总资产字段缺失，返回空Series",
        "使用场景/局限": "适用于资产盈利效率分析；不同行业资产密集度不同，比较时需注意；属于综合盈利能力指标",
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        np_parent = _col(
            income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
        )
        ta = _col(balance, ["total_assets", "资产总计"])
        if np_parent is None or ta is None:
            return pd.Series(dtype=float)

        np_ttm = _cached_ttm(np_parent, "fextra")

        common = np_ttm.index.intersection(ta.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        np_ttm = np_ttm.loc[common].sort_index()
        ta = ta.loc[common].sort_index()
        avg_ta = (ta + ta.shift(1)) / 2
        result = safe_divide(np_ttm, avg_ta)

        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  15. ROIC TTM = 营业利润*(1-0.25) / (净债务 + 净资产)
# ============================================================================
@FactorRegistry.register("roic_ttm", aliases=["投入资本回报率TTM"])
class RoicTTMFactor(Factor):
    name = "roic_ttm"
    category = "financial"
    description = "ROIC TTM = 营业利润*(1-0.25) / (净债务+净资产)"
    detail = {
        "数据来源": "利润表: operating_profit(营业利润); 资产负债表: total_liabilities(负债合计), cash_equivalents(货币资金), total_equity(股东权益合计)",
        "构造/计算方法": "营业利润 * (1-0.25) / (净债务 + 净资产) = operating_profit * 0.75 / ((total_liabilities - cash_equivalents) + total_equity)",
        "经济含义": "衡量投入资本(债务+权益)的回报率，反映企业创造价值的真实能力，是估值的重要参考",
        "符号处理/解读": "该指标不考虑税收差异，更适合跨行业比较；高于WACC则创造价值；低于WACC则损毁价值",
        "缺失处理": "若营业利润、负债合计、货币资金或净资产任一字段缺失，返回空Series",
        "使用场景/局限": "适用于价值投资评估；成长股筛选常用指标；公式中0.25为简化税率假设，与实际可能有差异",
    }

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "op": ("financial", "income_operating_profit", "quarterly"),
        "tl": ("financial", "total_liabilities", "quarterly"),
        "cash": ("financial", "cash_equivalents", "quarterly"),
        "te": ("financial", "total_equity", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        op = ctx["op"].astype(np.float64)
        tl = ctx["tl"].astype(np.float64)
        cash = ctx["cash"].astype(np.float64)
        te = ctx["te"].astype(np.float64)
        net_debt = tl - cash
        invested = net_debt + te
        return np.asarray(safe_divide(op * 0.75, invested), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        op = _col(income, ["operating_profit", "营业利润"])
        tl = _col(balance, ["total_liabilities", "负债合计"])
        cash = _col(balance, ["cash_equivalents", "货币资金"])
        te = _col(balance, ["total_equity", "股东权益合计", "所有者权益合计"])
        if any(x is None for x in [op, tl, cash, te]):
            return pd.Series(dtype=float)

        common = (
            op.index.intersection(tl.index)
            .intersection(cash.index)
            .intersection(te.index)
        )
        if len(common) == 0:
            return pd.Series(dtype=float)

        op = op.loc[common]
        tl = tl.loc[common]
        cash = cash.loc[common]
        te = te.loc[common]

        net_debt = tl - cash
        invested_capital = net_debt + te
        numerator = op * 0.75
        result = safe_divide(numerator, invested_capital)

        return _apply_filter(result, end_date, **kwargs)
