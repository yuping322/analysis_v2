"""
通过数据源接口获取行业列表并生成配置

用法:
    python -m analysis_v2.utils.generate_industry_config --level sw_l1
    python -m analysis_v2.utils.generate_industry_config --level sw_l2
    python -m analysis_v2.utils.generate_industry_config --level sw_l3
    python -m analysis_v2.utils.generate_industry_config --level sw_l1 --source akshare

输出格式：
1. factors/constants.py / core/config.py 中的 FACTOR_LIBRARY 格式
2. FACTOR_IC_BASE 格式
3. industry.py 中的字典
"""

import argparse
from typing import Dict

from analysis_v2.data.abstract_data_source import DataSourceContext, IndustryLevel
from analysis_v2.data.akshare_adapter import AKShareDataSource


def _chinese_to_snake(cn: str) -> str:
    """将中文转换为 snake_case 英文键"""
    mapping = {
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
        "美容护理": "beauty_care",
        "石油石化": "petrochemical",
        "煤炭": "coal",
        "综合": "comprehensive",
        "纺织服饰": "textile_apparel",
    }
    return mapping.get(cn, cn.lower().replace(" ", "_"))


def get_industries(level: IndustryLevel) -> Dict[str, str]:
    """通过数据源接口获取行业列表"""
    ds = DataSourceContext.get_data_source()
    industry_names = ds.get_industry_list(level=level)
    return {name: _chinese_to_snake(name) for name in industry_names}


def print_factor_library(industries: Dict[str, str], level: str):
    """打印 FACTOR_LIBRARY 格式"""
    print("=" * 60)
    print("1. FACTOR_LIBRARY / FACTOR_CATALOG 格式")
    print(f"   (行业级别: {level})")
    print("=" * 60)
    print()
    print('    "industry": {')
    print(f'        "category_intro": "行业因子({level})",')
    print('        "factors": {')

    items = list(industries.items())
    for i, (cn, en) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        print(f'            "{en}": "{cn}"{comma}')

    print("        },")
    print("    },")


def print_factor_ic_base(industries: Dict[str, str]):
    """打印 FACTOR_IC_BASE 格式"""
    print()
    print("=" * 60)
    print("2. FACTOR_IC_BASE 格式")
    print("=" * 60)
    print()

    for cn, en in industries.items():
        print(f'    "{en}": (0.01, 0.3),')


def print_industry_dict(industries: Dict[str, str], level: str):
    """打印 industry.py 中的字典格式"""
    print()
    print("=" * 60)
    print("3. industry.py 中的字典")
    print(f"   (行业级别: {level})")
    print("=" * 60)
    print()
    var_name = level.upper()
    print(f"{var_name}_INDUSTRIES: Dict[str, str] = {{")
    for cn, en in industries.items():
        print(f'    "{cn}": "{en}",')
    print("}")


def main():
    parser = argparse.ArgumentParser(description="生成行业配置")
    parser.add_argument(
        "--level",
        type=str,
        default="sw_l1",
        choices=["sw_l1", "sw_l2", "sw_l3"],
        help="行业分类级别",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="akshare",
        choices=["akshare"],
        help="数据源",
    )
    args = parser.parse_args()

    # 初始化数据源
    if args.source == "akshare":
        DataSourceContext.set_data_source(AKShareDataSource())

    print(f"正在获取 {args.level} 行业数据...")
    industries = get_industries(args.level)

    if not industries:
        print("未能获取到行业数据")
        return

    print(f"成功获取 {len(industries)} 个行业")

    # 检测未映射的行业
    from analysis_v2.factors.industry import detect_unknown_industries
    import pandas as pd
    test_df = pd.DataFrame({"industry": list(industries.keys())})
    unknown = detect_unknown_industries(test_df)
    if unknown:
        print(f"\n警告: 以下行业未在映射表中定义: {unknown}")

    print()
    print_factor_library(industries, args.level)
    print_factor_ic_base(industries)
    print_industry_dict(industries, args.level)


if __name__ == "__main__":
    main()
