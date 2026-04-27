"""
行业因子模块 (Industry Factors)

基于申万一级行业分类的28个行业虚拟变量因子。
每个因子值 = 1（属于该行业）或 0（不属于）。

行业列表来源：申万一级行业分类标准（28个行业）
"""

from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


# 申万一级行业分类 - 官方28个行业
# 数据来源：jk2bt.data.market.industry_sw.SW_LEVEL1_CODES 或聚宽接口
SHENWAN_L1_INDUSTRIES: Dict[str, str] = {
    "农林牧渔": "agriculture_forestry_fishery",
    "采掘": "mining",
    "化工": "chemical",
    "钢铁": "steel",
    "有色金属": "nonferrous_metals",
    "电子": "electronics",
    "汽车": "automobile",
    "家用电器": "household_appliances",
    "食品饮料": "food_beverage",
    "纺织服装": "textile_apparel",
    "轻工制造": "light_manufacturing",
    "医药生物": "pharmaceutical_biotech",
    "公用事业": "utilities",
    "交通运输": "transportation",
    "房地产": "real_estate",
    "商贸零售": "retail_trade",
    "社会服务": "social_services",
    "银行": "banking",
    "非银金融": "nonbank_finance",
    "建筑材料": "building_materials",
    "建筑装饰": "building_decoration",
    "电力设备": "power_equipment",
    "国防军工": "national_defense",
    "计算机": "computer",
    "传媒": "media",
    "通信": "communications",
    "机械设备": "machinery",
    "环保": "environmental_protection",
}


def compute_industry_factors(
    symbols: List[str],
    industry_data: Optional[pd.DataFrame] = None,
    data_source=None,
) -> pd.DataFrame:
    """
    批量计算申万一级28个行业虚拟变量因子

    Args:
        symbols: 股票代码列表
        industry_data: 预加载的行业分类数据，格式 [symbol, industry]
        data_source: 数据源实例，如果 industry_data 为 None 则使用此数据源

    Returns:
        DataFrame，columns = [symbol, industry_1, industry_2, ..., industry_28]
        每行表示该股票在该行业的虚拟变量值 (0 或 1)
    """
    if industry_data is None:
        if data_source is None:
            raise ValueError("Must provide either industry_data or data_source")
        industry_data = data_source.get_industry_classification(symbols)

    if industry_data.empty:
        result_data = []
        for symbol in symbols:
            row = {"symbol": symbol}
            for ind_name in SHENWAN_L1_INDUSTRIES:
                row[SHENWAN_L1_INDUSTRIES[ind_name]] = 0
            result_data.append(row)
        return pd.DataFrame(result_data)

    if "symbol" not in industry_data.columns or "industry" not in industry_data.columns:
        if len(industry_data.columns) >= 2:
            industry_data = industry_data.iloc[:, :2].copy()
            industry_data.columns = ["symbol", "industry"]
        else:
            industry_data = pd.DataFrame({"symbol": symbols, "industry": "Unknown"})

    industry_map = dict(zip(
        industry_data["symbol"].astype(str),
        industry_data["industry"]
    ))

    result_data = []
    for symbol in symbols:
        stock_industry = industry_map.get(symbol, "Unknown")
        row = {"symbol": symbol}
        for ind_name, ind_key in SHENWAN_L1_INDUSTRIES.items():
            row[ind_key] = 1 if stock_industry == ind_name else 0
        result_data.append(row)

    return pd.DataFrame(result_data)


def get_industry_name_mapping() -> Dict[str, str]:
    """获取行业因子名称 -> 中文名称的映射"""
    return {v: k for k, v in SHENWAN_L1_INDUSTRIES.items()}


def get_industry_factor_names() -> List[str]:
    """获取所有行业因子名称列表"""
    return list(SHENWAN_L1_INDUSTRIES.values())


class IndustryDummyFactor(FactorBase):
    """
    申万一级行业虚拟变量因子基类

    子类通过设置 industry_name 类变量来指定对应的行业。
    """

    industry_name: str = ""

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        """
        返回 1 如果股票属于该行业，0 否则

        返回单值Series，索引为日期（固定日期），适配FactorComputer
        """
        df = self.fetch_industry([symbol])
        if df.empty:
            value = 0.0
        else:
            stock_industry = df.iloc[0].get("industry", "Unknown")
            value = 1.0 if stock_industry == self.industry_name else 0.0

        date = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()
        return pd.Series([value], index=[date])

    def compute_batch(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        批量计算行业虚拟变量

        重写此方法以使用批量数据获取，避免逐只调用API
        """
        industry_data = self.fetch_industry(symbols)
        date = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()

        if industry_data.empty:
            result = {symbol: pd.Series([0.0], index=[date]) for symbol in symbols}
        else:
            if "symbol" not in industry_data.columns or "industry" not in industry_data.columns:
                if len(industry_data.columns) >= 2:
                    industry_data = industry_data.iloc[:, :2].copy()
                    industry_data.columns = ["symbol", "industry"]
                else:
                    industry_data = pd.DataFrame({"symbol": symbols, "industry": "Unknown"})

            industry_map = dict(zip(
                industry_data["symbol"].astype(str),
                industry_data["industry"]
            ))

            result = {}
            for symbol in symbols:
                stock_industry = industry_map.get(symbol, "Unknown")
                value = 1.0 if stock_industry == self.industry_name else 0.0
                result[symbol] = pd.Series([value], index=[date])

        if not result:
            return pd.DataFrame()

        return pd.concat(result, axis=1).sort_index()


def _make_industry_class(industry_name: str, industry_key: str) -> Type[IndustryDummyFactor]:
    """动态创建行业因子类"""
    safe_name = industry_key.title().replace("_", "")

    return type(
        f"{safe_name}IndustryFactor",
        (IndustryDummyFactor,),
        {
            'industry_name': industry_name,
            'category': 'industry',
            'description': f'申万一级行业因子: {industry_name} (1=属于该行业, 0=不属于)',
        }
    )


def _register_industry_factors():
    """注册所有申万一级行业因子"""
    for industry_name, industry_key in SHENWAN_L1_INDUSTRIES.items():
        cls = _make_industry_class(industry_name, industry_key)
        FactorRegistry.register(industry_key, cls, aliases=[industry_name])


_register_industry_factors()
del _register_industry_factors


# =====================================================================
# 导出常量（供 factor_computer、pipeline 等模块导入）
# =====================================================================

# 行业因子集合 — 不做后处理（winsorize/neutralize/standardize）
INDUSTRY_FACTORS: set[str] = set(SHENWAN_L1_INDUSTRIES.values())

# 中性化白名单 — 只有在此集合中的因子才会被中性化
# None = 所有非跳过因子都中性化（默认行为）
# 空集合 = 禁用中性化
NEUTRALIZE_ENABLED_FACTORS: set[str] | None = None

# 中性化跳过因子 — 它们本身就是中性化的自变量
NEUTRALIZE_SKIP_FACTORS: set[str] = {"size", "non_linear_size"}

# 所有跳过中性化的因子（size + 行业）
SKIP_NEUTRALIZE_FACTORS: set[str] = NEUTRALIZE_SKIP_FACTORS | INDUSTRY_FACTORS


def is_industry_factor(name: str) -> bool:
    """判断是否为行业因子"""
    return name in INDUSTRY_FACTORS


def detect_unknown_industries(
    industry_data: pd.DataFrame,
) -> set[str]:
    """
    检测数据源中未映射的行业名

    Args:
        industry_data: 行业分类数据，需包含 'industry' 列

    Returns:
        未在 SHENWAN_L1_INDUSTRIES 中定义的行业名集合
    """
    if industry_data.empty or "industry" not in industry_data.columns:
        return set()

    known = set(SHENWAN_L1_INDUSTRIES.keys())
    actual = set(industry_data["industry"].dropna().unique())
    return actual - known