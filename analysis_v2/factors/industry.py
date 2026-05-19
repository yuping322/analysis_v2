"""
行业因子模块 (Industry Factors)

基于申万一级行业分类的28个行业虚拟变量因子。
每个因子值 = 1（属于该行业）或 0（不属于）。

行业列表来源：申万一级行业分类标准（28个行业）
"""

from __future__ import annotations

from functools import lru_cache
from typing import ClassVar

import numpy as np
import pandas as pd

from analysis_v2.data.abstract_data_source import DataSourceContext

from .base import Factor, FactorRegistry

# 申万一级行业分类 - 官方28个行业
# 数据来源：jk2bt.data.market.industry_sw.SW_LEVEL1_CODES 或聚宽接口
SHENWAN_L1_INDUSTRIES: dict[str, str] = {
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

_INDUSTRY_MIN_WIDE_COLS = 2


# 证监会行业分类 → 申万一级行业分类映射
# 数据源（eastmoney/akshare/lixinger）返回的是证监会行业，需转换后才能匹配申万分类
CSRC_TO_SHENWAN: dict[str, str] = {
    # 金融业
    "货币金融服务": "银行",
    "资本市场服务": "非银金融",
    "其他金融业": "非银金融",
    "保险业": "非银金融",
    # 房地产
    "房地产业": "房地产",
    # 制造业 - 材料类
    "黑色金属冶炼和压延加工业": "钢铁",
    "有色金属冶炼和压延加工业": "有色金属",
    "化学原料和化学制品制造业": "化工",
    "非金属矿物制品业": "建筑材料",
    "石油、煤炭及其他燃料加工业": "化工",
    "化学纤维制造业": "化工",
    # 制造业 - 机械电子类
    "计算机、通信和其他电子设备制造业": "电子",
    "电气机械和器材制造业": "电力设备",
    "通用设备制造业": "机械设备",
    "专用设备制造业": "机械设备",
    "仪器仪表制造业": "机械设备",
    "金属制品业": "机械设备",
    "铁路、船舶、航空航天和其他运输设备制造业": "国防军工",
    "汽车制造业": "汽车",
    "其他制造业": "机械设备",
    # 制造业 - 消费类
    "医药制造业": "医药生物",
    "食品制造业": "食品饮料",
    "酒、饮料和精制茶制造业": "食品饮料",
    "农副食品加工业": "食品饮料",
    "纺织业": "纺织服装",
    "纺织服装、服饰业": "纺织服装",
    "家具制造业": "轻工制造",
    "造纸和纸制品业": "轻工制造",
    "印刷和记录媒介复制业": "轻工制造",
    "文教、工美、体育和娱乐用品制造业": "轻工制造",
    "皮革、毛皮、羽毛及其制品和制鞋业": "纺织服装",
    "橡胶和塑料制品业": "化工",
    "木材加工和木、竹、藤、棕、草制品业": "轻工制造",
    # 制造业 - 其他
    "电力、热力生产和供应业": "公用事业",
    "燃气生产和供应业": "公用事业",
    "水的生产和供应业": "公用事业",
    "废弃资源综合利用业": "环保",
    "金属制品、机械和设备修理业": "机械设备",
    # 信息技术
    "软件和信息技术服务业": "计算机",
    "互联网和相关服务": "计算机",
    "电信、广播电视和卫星传输服务": "通信",
    # 其他服务业
    "航空运输业": "交通运输",
    "道路运输业": "交通运输",
    "水上运输业": "交通运输",
    "管道运输业": "交通运输",
    "装卸搬运和运输代理业": "交通运输",
    "仓储业": "交通运输",
    "邮政业": "交通运输",
    "批发业": "商贸零售",
    "零售业": "商贸零售",
    "住宿业": "社会服务",
    "餐饮业": "社会服务",
    "商务服务业": "社会服务",
    "研究和试验发展": "社会服务",
    "专业技术服务业": "社会服务",
    "科技推广和应用服务业": "社会服务",
    "水利管理业": "环保",
    "生态保护和环境治理业": "环保",
    "公共设施管理业": "环保",
    "新闻和出版业": "传媒",
    "广播、电视、电影和录音制作业": "传媒",
    "文化艺术业": "传媒",
    "体育": "社会服务",
    "娱乐业": "社会服务",
    "教育": "社会服务",
    "卫生": "社会服务",
    "社会工作": "社会服务",
    "居民服务业": "社会服务",
    "其他服务业": "社会服务",
    # 农林牧渔
    "农业": "农林牧渔",
    "林业": "农林牧渔",
    "畜牧业": "农林牧渔",
    "渔业": "农林牧渔",
    "农、林、牧、渔专业及辅助性活动": "农林牧渔",
    # 采矿业
    "煤炭开采和洗选业": "采掘",
    "石油和天然气开采业": "采掘",
    "黑色金属矿采选业": "采掘",
    "有色金属矿采选业": "采掘",
    "非金属矿采选业": "采掘",
    "开采专业及辅助性活动": "采掘",
    # 建筑业
    "房屋建筑业": "建筑装饰",
    "土木工程建筑业": "建筑装饰",
    "建筑安装业": "建筑装饰",
    "建筑装饰、装修和其他建筑业": "建筑装饰",
    # 综合
    "综合": "机械设备",
}


def normalize_industry_name(industry: str) -> str:
    """将数据源返回的行业名称统一转换为申万一级行业名

    如果已经是申万行业名则直接返回，否则尝试从证监会行业名映射。
    """
    if industry in SHENWAN_L1_INDUSTRIES:
        return industry
    return CSRC_TO_SHENWAN.get(industry, industry)


def compute_industry_factors(
    symbols: list[str],
    industry_data: pd.DataFrame | None = None,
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
            _err = "Must provide either industry_data or data_source"
            raise ValueError(_err)
        industry_data = data_source.get_industry_classification(symbols)

    if industry_data.empty:
        result_data = []
        for symbol in symbols:
            row = {"symbol": symbol}
            for col_key in SHENWAN_L1_INDUSTRIES.values():
                row[col_key] = 0
            result_data.append(row)
        return pd.DataFrame(result_data)

    if "symbol" not in industry_data.columns or "industry" not in industry_data.columns:
        if (
            len(industry_data.columns) >= _INDUSTRY_MIN_WIDE_COLS
            and industry_data.columns[0]
            in (
                "symbol",
                "code",
                "stock_code",
            )
        ):
            industry_data = industry_data.iloc[:, :2].copy()
            industry_data.columns = ["symbol", "industry"]
        else:
            industry_data = pd.DataFrame({"symbol": symbols, "industry": "Unknown"})

    industry_map = dict(
        zip(
            industry_data["symbol"].astype(str),
            industry_data["industry"],
            strict=True,
        )
    )

    result_data = []
    for symbol in symbols:
        raw_industry = industry_map.get(symbol, "Unknown")
        stock_industry = normalize_industry_name(raw_industry)
        row = {"symbol": symbol}
        for ind_name, ind_key in SHENWAN_L1_INDUSTRIES.items():
            row[ind_key] = 1 if stock_industry == ind_name else 0
        result_data.append(row)

    return pd.DataFrame(result_data)


def get_industry_name_mapping() -> dict[str, str]:
    """获取行业因子名称 -> 中文名称的映射"""
    return {v: k for k, v in SHENWAN_L1_INDUSTRIES.items()}


def get_industry_factor_names() -> list[str]:
    """获取所有行业因子名称列表"""
    return list(SHENWAN_L1_INDUSTRIES.values())


@lru_cache(maxsize=128)
def _industry_symbol_raw_map(
    symbols_key: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    """按 symbol 元组缓存行业原始分类（tuple 便于 lru_cache）。"""
    ds = DataSourceContext.get_data_source()
    out = dict.fromkeys(symbols_key, "Unknown")
    df = ds.get_industry_classification(list(symbols_key))
    if df is not None and not df.empty:
        if "symbol" in df.columns and "industry" in df.columns:
            for _, row in df.iterrows():
                out[str(row["symbol"])] = str(row.get("industry", "Unknown"))
        elif len(df.columns) >= _INDUSTRY_MIN_WIDE_COLS:
            tmp = df.iloc[:, :2].copy()
            tmp.columns = ["symbol", "industry"]
            for _, row in tmp.iterrows():
                out[str(row["symbol"])] = str(row["industry"])
    return tuple(sorted(out.items()))


class IndustryDummyFactor(Factor):
    """
    申万一级行业虚拟变量因子基类

    子类通过设置 industry_name 类变量来指定对应的行业。
    """

    industry_name: str = ""
    industry_key: str = ""
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {}
    detail = (
        "数据来源：industry data cube（行业分类立方体）或 get_industry_classification\n"
        "构造/计算方法：\n1. 获取股票的申万一级行业分类\n"
        "2. 若与目标行业匹配则值为1，否则为0\n"
        "公式：industry_dummy = 1 if stock_industry == target_industry else 0\n"
        "经济含义：行业归属虚拟变量，用于行业中性化和行业风格暴露度量\n"
        "符号处理/解读：仅取0或1两个值，1表示属于该行业，0表示不属于\n"
        "缺失处理：行业分类数据缺失时默认返回0\n"
        "使用场景/局限：用于因子模型中的行业中性化处理，作为横截面回归的自变量使用"
    )

    name = "industry_dummy"
    category = "industry"
    description = "行业虚拟变量因子"

    def evaluate(self, ctx):
        syms = np.asarray(ctx.group_labels, dtype=object)
        if syms.size == 0:
            return np.array([], dtype=np.float32)

        if self.industry_key:
            one_hot = ctx.get_field(self.industry_key)
            if one_hot is not None and len(one_hot) == len(syms):
                return one_hot.astype(np.float32)

        uniq = tuple(sorted({str(s) for s in syms}))
        raw_map = dict(_industry_symbol_raw_map(uniq))
        target = self.industry_name
        vnorm = np.fromiter(
            (normalize_industry_name(raw_map.get(str(s), "Unknown")) for s in syms),
            dtype=object,
            count=len(syms),
        )
        return (vnorm == target).astype(np.float32)

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,  # noqa: ARG002
    ) -> pd.Series:
        """
        返回 1 如果股票属于该行业，0 否则

        返回单值Series，索引为日期（固定日期），适配FactorComputer
        """
        df = self.data_source.get_industry_classification([symbol])
        if df.empty:
            value = 0.0
        else:
            raw_industry = df.iloc[0].get("industry", "Unknown")
            stock_industry = normalize_industry_name(raw_industry)
            value = 1.0 if stock_industry == self.industry_name else 0.0

        date = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()
        return pd.Series([value], index=[date])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        **kwargs,  # noqa: ARG002
    ) -> pd.DataFrame:
        """
        批量计算行业虚拟变量

        重写此方法以使用批量数据获取，避免逐只调用API
        """
        industry_data = self.data_source.get_industry_classification(symbols)
        date = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()

        if industry_data.empty:
            result = {symbol: pd.Series([0.0], index=[date]) for symbol in symbols}
        else:
            if (
                "symbol" not in industry_data.columns
                or "industry" not in industry_data.columns
            ):
                if len(industry_data.columns) >= _INDUSTRY_MIN_WIDE_COLS:
                    industry_data = industry_data.iloc[:, :2].copy()
                    industry_data.columns = ["symbol", "industry"]
                else:
                    industry_data = pd.DataFrame(
                        {"symbol": symbols, "industry": "Unknown"}
                    )

            industry_map = dict(
                zip(
                    industry_data["symbol"].astype(str),
                    industry_data["industry"],
                    strict=True,
                )
            )

            result = {}
            for symbol in symbols:
                raw_industry = industry_map.get(symbol, "Unknown")
                stock_industry = normalize_industry_name(raw_industry)
                value = 1.0 if stock_industry == self.industry_name else 0.0
                result[symbol] = pd.Series([value], index=[date])

        if not result:
            return pd.DataFrame()

        return pd.concat(result, axis=1).sort_index()


def _make_industry_class(
    industry_name: str, industry_key: str
) -> type[IndustryDummyFactor]:
    """动态创建行业因子类"""
    safe_name = industry_key.title().replace("_", "")

    return type(
        f"{safe_name}IndustryFactor",
        (IndustryDummyFactor,),
        {
            "industry_name": industry_name,
            "industry_key": industry_key,
            "category": "industry",
            "description": (
                f"申万一级行业因子: {industry_name} "
                f"(1=属于该行业, 0=不属于)"
            ),
            "inputs": {
                industry_key: ("industry", f"industry_{industry_key}", "sw_l1"),
            },
            "detail": (
                "数据来源：industry data cube（行业分类立方体）或 get_industry_classification\n"
                "构造/计算方法：\n1. 获取股票的申万一级行业分类\n"
                "2. 若与目标行业匹配则值为1，否则为0\n"
                "公式：industry_dummy = 1 if stock_industry == target_industry else 0\n"
                "经济含义：行业归属虚拟变量，用于行业中性化和行业风格暴露度量\n"
                "符号处理/解读：仅取0或1两个值，1表示属于该行业，0表示不属于\n"
                "缺失处理：行业分类数据缺失时默认返回0\n"
                "使用场景/局限：用于因子模型中的行业中性化处理，作为横截面回归的自变量使用"
            ),
        },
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
# 空集合 = 所有因子都中性化（默认行为）
NEUTRALIZE_ENABLED_FACTORS: set[str] = set()

# 中性化跳过因子 — 它们本身就是中性化的自变量
NEUTRALIZE_SKIP_FACTORS: set[str] = {"size", "non_linear_size", "cube_of_size"}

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
        未在 SHENWAN_L1_INDUSTRIES 或 CSRC_TO_SHENWAN 中定义的行业名集合
    """
    if industry_data.empty or "industry" not in industry_data.columns:
        return set()

    known = set(SHENWAN_L1_INDUSTRIES.keys()) | set(CSRC_TO_SHENWAN.keys())
    actual = set(industry_data["industry"].dropna().unique())
    return actual - known
