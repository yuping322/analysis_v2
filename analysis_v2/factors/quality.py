"""
质量/杠杆因子模块

实现：
- debt_to_assets           资产负债率
- equity_ratio             权益资产比
- leverage                 杠杆率
- super_quick_ratio        超速动比率
- current_ratio            流动比率
- liquidity                流动性 (同流动比率)
- long_term_debt_ratio     长期负债率
- financial_liability      财务负债率

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="balance", period="quarterly") → 资产负债表季度数据
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


@FactorRegistry.register(
    "debt_to_assets",
    aliases=["debt_to_assets", "资产负债率"],
)
class DebtToAssetsFactor(FactorBase):
    name = "debt_to_assets"
    category = "quality"
    description = "资产负债率 = 总负债 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_liabilities" not in df.columns or "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_liabilities"].astype(float), df["total_assets"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "equity_ratio",
    aliases=["equity_to_asset_ratio", "权益资产比"],
)
class EquityToAssetRatioFactor(FactorBase):
    name = "equity_ratio"
    category = "quality"
    description = "权益资产比 = 所有者权益 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_equity" not in df.columns or "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_equity"].astype(float), df["total_assets"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "leverage",
    aliases=["leverage", "杠杆率"],
)
class LeverageFactor(FactorBase):
    name = "leverage"
    category = "quality"
    description = "杠杆率 = 总资产 / 净资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns or "total_equity" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_assets"].astype(float), df["total_equity"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "super_quick_ratio",
    aliases=["super_quick_ratio", "超速动比率"],
)
class SuperQuickRatioFactor(FactorBase):
    name = "super_quick_ratio"
    category = "quality"
    description = "超速动比率 = (流动资产 - 存货) / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        required = ["current_assets", "current_liabilities"]
        if not all(c in df.columns for c in required):
            return pd.Series(dtype=float)

        current_assets = df["current_assets"].astype(float)
        current_liabilities = df["current_liabilities"].astype(float)

        if "inventory" not in df.columns:
            return pd.Series(dtype=float)

        inventory = df["inventory"].astype(float)

        quick_assets = current_assets - inventory
        ratio = safe_divide(quick_assets, current_liabilities)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "current_ratio",
    aliases=["current_ratio", "流动比率"],
)
class CurrentRatioFactor(FactorBase):
    name = "current_ratio"
    category = "quality"
    description = "流动比率 = 流动资产 / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "current_assets" not in df.columns or "current_liabilities" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(
            df["current_assets"].astype(float),
            df["current_liabilities"].astype(float),
        )

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "liquidity",
    aliases=["liquidity"],
)
class LiquidityFactor(FactorBase):
    name = "liquidity"
    category = "quality"
    description = "流动性 (同流动比率)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        factor = FactorRegistry.get("current_ratio")
        if factor is None:
            return pd.Series(dtype=float)
        return factor.compute(symbol, end_date=end_date, **kwargs)


@FactorRegistry.register(
    "long_term_debt_ratio",
    aliases=["long_term_debt_to_asset_ratio", "长期负债率"],
)
class LongTermDebtRatioFactor(FactorBase):
    name = "long_term_debt_ratio"
    category = "quality"
    description = "长期负债率 = 长期负债 / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        total_assets = df["total_assets"].astype(float)

        long_term_debt = df.get("long_term_debt")
        if long_term_debt is None:
            total_liab = df.get("total_liabilities", pd.Series(np.nan, index=df.index))
            current_liab = df.get("current_liabilities", pd.Series(0.0, index=df.index))
            long_term_debt = total_liab.astype(float) - current_liab.astype(float)
        else:
            long_term_debt = long_term_debt.astype(float)

        ratio = safe_divide(long_term_debt, total_assets)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "financial_liability",
    aliases=["financial_liability", "财务负债率"],
)
class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability"
    category = "quality"
    description = "财务负债率 = (总负债 - 应付账款) / 总资产"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        total_assets = df["total_assets"].astype(float)
        total_liab = df.get("total_liabilities", pd.Series(np.nan, index=df.index)).astype(float)
        accounts_payable = df.get("accounts_payable", pd.Series(0.0, index=df.index)).astype(float)

        financial_liab = total_liab - accounts_payable
        ratio = safe_divide(financial_liab, total_assets)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "quick_ratio",
    aliases=["quick_ratio", "速动比率"],
)
class QuickRatioFactor(FactorBase):
    name = "quick_ratio"
    category = "quality"
    description = "速动比率 = (流动资产 - 存货) / 流动负债"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        required = ["current_assets", "current_liabilities", "inventory"]
        if not all(c in df.columns for c in required):
            return pd.Series(dtype=float)

        current_assets = df["current_assets"].astype(float)
        current_liabilities = df["current_liabilities"].astype(float)
        inventory = df["inventory"].astype(float)

        quick_assets = current_assets - inventory
        ratio = safe_divide(quick_assets, current_liabilities)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "debt_to_equity_ratio",
    aliases=["debt_to_equity_ratio", "产权比率"],
)
class DebtToEquityRatioFactor(FactorBase):
    name = "debt_to_equity_ratio"
    category = "quality"
    description = "产权比率 = 总负债 / 总权益"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_liabilities" not in df.columns or "total_equity" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(df["total_liabilities"].astype(float), df["total_equity"].astype(float))

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio


@FactorRegistry.register(
    "mlev",
    aliases=["MLEV", "mlev", "市场杠杆"],
)
class MLEVFactor(FactorBase):
    name = "mlev"
    category = "quality"
    description = "市场杠杆 = (总负债 + 市值) / 市值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if balance_raw.empty:
            return pd.Series(dtype=float)

        if "total_liabilities" not in balance_raw.columns:
            return pd.Series(dtype=float)

        total_liab = balance_raw["total_liabilities"].astype(float)

        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)

        market_cap = valuation["market_cap"].astype(float)

        common_idx = total_liab.index.intersection(market_cap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        total_liab = total_liab.loc[common_idx]
        market_cap = market_cap.loc[common_idx]

        result = (total_liab + market_cap) / market_cap.replace(0, np.nan)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


__all__ = [
    "DebtToAssetsFactor",
    "EquityToAssetRatioFactor",
    "LeverageFactor",
    "SuperQuickRatioFactor",
    "CurrentRatioFactor",
    "LiquidityFactor",
    "LongTermDebtRatioFactor",
    "FinancialLiabilityFactor",
    "QuickRatioFactor",
    "DebtToEquityRatioFactor",
    "MLEVFactor",
]
