"""
Layer 1: 根本性宏观因子 — 纯宏观时间序列
Layer 2: 宏观状态/周期因子 — 基于 Layer 1 合成的 Regime

三层框架：
  Layer 1: 增长/通胀/利率/风险偏好/汇率/货币 — 驱动大类资产的核心引擎
  Layer 2: 宏观状态因子 — 周期识别、政策取向、压力指数
  Layer 3: 资产宏观暴露因子（macro_beta.py）
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .macro_base import MACRO_PUBLISH_LAG, MacroFactorBase

logger = logging.getLogger(__name__)


# =========================================================================
# 工具函数
# =========================================================================


def _make_reader(method_name: str, column: str):
    """创建 _compute_macro 方法：调用数据源方法，提取指定列

    支持两种返回格式：
    1. 宽格式：列名与 schema 一致（如 get_bond_yield → yield_10y）
    2. 窄格式：date, indicator, value（存储层统一格式），自动按 indicator 过滤
    """

    def _compute(self, end_date=None, **kwargs) -> pd.Series:
        df = getattr(self.data_source, method_name)()
        if df is None or df.empty:
            return pd.Series(dtype=float)
        # 宽格式：列名直接匹配
        if column in df.columns:
            if "date" in df.columns:
                return df.set_index("date")[column].sort_index()
            return df[column].sort_index()
        # 窄格式：date, indicator, value（存储层通用格式）
        if "indicator" in df.columns and "value" in df.columns:
            return df.set_index("date")["value"].sort_index()
        logger.warning(
            "Column '%s' not found in %s(), cols=%s",
            column,
            method_name,
            list(df.columns),
        )
        return pd.Series(dtype=float)

    return _compute


def _make_derived(func):
    """创建 _compute_macro 方法：调用衍生函数"""

    def _compute(self, end_date=None, **kwargs) -> pd.Series:
        return func(self.data_source)

    return _compute


def _camel_name(name: str) -> str:
    """snake_case → CamelCase"""
    return "".join(word.title() for word in name.split("_")) + "Factor"


# =========================================================================
# 纯宏观因子定义
# =========================================================================

_PURE_MACRO_DEFS: list[tuple] = [
    # ── 利率引擎 ──
    (
        "shibor_overnight",
        "get_shibor_rate",
        "shibor_overnight",
        "daily",
        0,
        ["Shibor隔夜", "隔夜Shibor"],
        "Shibor 隔夜利率",
        "衡量银行间短期资金成本，是货币政策最敏感的指标。",
    ),
    (
        "shibor_1w",
        "get_shibor_rate",
        "shibor_1w",
        "daily",
        0,
        ["Shibor1周", "一周Shibor"],
        "Shibor 1 周利率",
        "短期资金成本的基准参考，与政策利率（7天逆回购）高度联动。",
    ),
    (
        "shibor_3m",
        "get_shibor_rate",
        "shibor_3m",
        "daily",
        0,
        ["Shibor3月", "三月Shibor"],
        "Shibor 3 个月利率",
        "衡量中期资金成本与同业存单定价基准，反映市场对中期的流动性预期。",
    ),
    (
        "bond_yield_10y",
        "get_bond_yield",
        "yield_10y",
        "daily",
        0,
        ["10Y国债", "十年期国债"],
        "10 年期国债收益率",
        "长期无风险利率，大类资产定价分母。利率下行利好债券和长久期资产，上行压制估值。",
    ),
    (
        "bond_yield_1y",
        "get_bond_yield",
        "yield_1y",
        "daily",
        0,
        ["1Y国债", "一年期国债"],
        "1 年期国债收益率",
        "短期无风险利率基准，与政策利率联动紧密，反映短期资金面。",
    ),
    # ── 通胀引擎 ──
    (
        "cpi_yoy",
        "get_cpi_data",
        "cpi_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["cpi"],
        ["CPI同比", "居民消费价格指数"],
        "CPI 同比增速",
        "消费端通胀核心指标。温和通胀（1-3%）有利于消费和企业盈利，>3%抑制高估值资产。",
    ),
    (
        "cpi_mom",
        "get_cpi_data",
        "cpi_mom",
        "monthly",
        MACRO_PUBLISH_LAG["cpi"],
        ["CPI环比", "CPI月率"],
        "CPI 环比增速",
        "CPI 环比反映短期价格压力，月度波动更大，领先同比拐点。",
    ),
    (
        "ppi_yoy",
        "get_ppi_data",
        "ppi_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["ppi"],
        ["PPI同比", "工业生产者出厂价格"],
        "PPI 同比增速",
        "生产端通胀指标。PPI 上行利好上游资源股，对中下游制造形成成本压力。",
    ),
    # ── 经济景气引擎 ──
    (
        "pmi_manufacturing",
        "get_pmi_index",
        "pmi_manufacturing",
        "monthly",
        MACRO_PUBLISH_LAG["pmi"],
        ["制造业PMI", "PMI"],
        "制造业采购经理指数",
        "经济增长领先指标，以50为荣枯分水岭。>50扩张，<50收缩。PMI上行利好权益资产。",
    ),
    (
        "pmi_non_manufacturing",
        "get_pmi_index",
        "pmi_non_manufacturing",
        "monthly",
        MACRO_PUBLISH_LAG["pmi"],
        ["非制造业PMI", "服务业PMI"],
        "非制造业采购经理指数",
        "服务业景气度指标，反映消费和服务业活跃度。",
    ),
    # ── 货币/信用引擎 ──
    (
        "m2_yoy",
        "get_m2_supply",
        "m2_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["m2"],
        ["M2同比", "广义货币增速"],
        "M2 货币供应量同比增速",
        "广义货币供应速度，衡量全社会流动性宽松程度。M2上行→资金充裕→利好权益。",
    ),
    (
        "m1_yoy",
        "get_m2_supply",
        "m1_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["m2"],
        ["M1同比", "狭义货币增速"],
        "M1 货币供应量同比增速",
        "反映企业活期资金活化程度，领先经济和通胀。",
    ),
    (
        "social_financing_yoy",
        "get_social_financing",
        "total_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["social_financing"],
        ["社融同比", "社会融资规模增速"],
        "社会融资规模存量同比增速",
        "衡量全社会信用扩张速度，社融回升→信用扩张→经济企稳→利好权益和商品。",
    ),
    # ── 汇率引擎 ──
    (
        "usd_cny",
        "get_currency_exchange_rate",
        "usd_cny",
        "daily",
        0,
        ["美元人民币", "USD/CNY", "人民币汇率"],
        "美元兑人民币汇率（在岸）",
        "人民币兑美元汇率，升值（数值下降）利好进口行业和航空，贬值利好出口行业。",
    ),
    # ── 大宗商品引擎 ──
    (
        "gold_change_pct",
        "get_gold_price",
        "gold_change_pct",
        "daily",
        0,
        ["黄金涨跌", "金价变化"],
        "黄金价格日涨跌幅",
        "黄金作为避险资产和通胀对冲工具，金价上涨通常对应风险偏好下降或通胀预期上升。",
    ),
    (
        "crude_oil_change_pct",
        "get_crude_oil",
        "crude_oil_change_pct",
        "daily",
        0,
        ["原油涨跌", "油价变化"],
        "原油价格日涨跌幅",
        "原油作为工业血液，油价上涨抬高生产成本，利好能源股，压力中下游制造。",
    ),
    # ── 外贸引擎 ──
    (
        "export_yoy",
        "get_foreign_trade",
        "export_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["foreign_trade"],
        ["出口同比", "出口增速"],
        "以美元计出口金额同比增速",
        "衡量外需强弱。出口走强→贸易顺差扩大→支撑汇率和经济增长。",
    ),
    (
        "import_yoy",
        "get_foreign_trade",
        "import_yoy",
        "monthly",
        MACRO_PUBLISH_LAG["foreign_trade"],
        ["进口同比", "进口增速"],
        "以美元计进口金额同比增速",
        "衡量内需强弱。进口走强→内需企稳。",
    ),
    (
        "trade_balance",
        "get_foreign_trade",
        "trade_balance",
        "monthly",
        MACRO_PUBLISH_LAG["foreign_trade"],
        ["贸易差额", "贸易顺差"],
        "以美元计贸易差额",
        "出口减进口 = 贸易顺差。顺差扩大支撑人民币汇率，有利于资本市场外资流入。",
    ),
    # ── 增长引擎 ──
    (
        "gdp_yoy",
        "get_gdp",
        "gdp_yoy",
        "quarterly",
        MACRO_PUBLISH_LAG["gdp"],
        ["GDP同比", "经济增速"],
        "国内生产总值同比增速",
        "最核心的经济增长指标，季度频率滞后。GDP超预期→企业盈利改善→权益上涨。",
    ),
]


# =========================================================================
# 衍生因子定义（多列合成）
# =========================================================================


def _read_col(df: pd.DataFrame, col: str) -> pd.Series:
    """从 DataFrame 提取列，兼容宽格式和窄格式"""
    if col in df.columns:
        if "date" in df.columns:
            return df.set_index("date")[col].sort_index()
        return df[col].sort_index()
    if "indicator" in df.columns and "value" in df.columns:
        return df.set_index("date")["value"].sort_index()
    return pd.Series(dtype=float)


def _read_cpi_ppi_gap(ds) -> pd.Series:
    cpi = ds.get_cpi_data()
    ppi = ds.get_ppi_data()
    if cpi is None or ppi is None or cpi.empty or ppi.empty:
        return pd.Series(dtype=float)
    cpi_s = _read_col(cpi, "cpi_yoy")
    ppi_s = _read_col(ppi, "ppi_yoy")
    if cpi_s.empty or ppi_s.empty:
        return pd.Series(dtype=float)
    gap = cpi_s - ppi_s
    return gap.dropna()


def _read_m1_m2_gap(ds) -> pd.Series:
    m2 = ds.get_m2_supply()
    if m2 is None or m2.empty:
        return pd.Series(dtype=float)
    m1 = _read_col(m2, "m1_yoy")
    m2s = _read_col(m2, "m2_yoy")
    if m1.empty or m2s.empty:
        return pd.Series(dtype=float)
    gap = m1 - m2s
    return gap.sort_index().dropna()


def _read_yield_spread(ds) -> pd.Series:
    df = ds.get_bond_yield()
    if df is None or df.empty:
        return pd.Series(dtype=float)
    y10 = _read_col(df, "yield_10y")
    y1 = _read_col(df, "yield_1y")
    if y10.empty or y1.empty:
        return pd.Series(dtype=float)
    spread = y10 - y1
    return spread.sort_index().dropna()


_DERIVED_DEFS: list[tuple] = [
    (
        "cpi_ppi_gap",
        _read_cpi_ppi_gap,
        "monthly",
        MACRO_PUBLISH_LAG["cpi"],
        ["CPI-PPI剪刀差", "通胀剪刀差"],
        "CPI 与 PPI 同比增速之差",
        "剪刀差走阔（CPI > PPI）意味着利润从上游向下游转移，利好消费和制造。",
    ),
    (
        "m1_m2_gap",
        _read_m1_m2_gap,
        "monthly",
        MACRO_PUBLISH_LAG["m2"],
        ["M1-M2剪刀差", "货币活化"],
        "M1 同比与 M2 同比之差",
        "剪刀差走阔说明企业和居民活期资金增加→实体经济活跃度上升，利好权益。",
    ),
    (
        "yield_spread_10y_1y",
        _read_yield_spread,
        "daily",
        0,
        ["期限利差", "10Y-1Y利差"],
        "10 年与 1 年国债收益率之差",
        "期限利差衡量经济预期。利差走阔=经济改善预期；倒挂=衰退预期。",
    ),
]


# =========================================================================
# 注册所有纯宏观因子
# =========================================================================


def _register_pure_macros() -> None:
    """动态创建并注册所有直接映射和衍生宏观因子"""
    _fd = {"daily": "日度", "monthly": "月度", "quarterly": "季度", "annual": "年度"}

    for name, method, column, freq, lag, aliases, desc, economic in _PURE_MACRO_DEFS:  # noqa: F821
        fd = _fd.get(freq, freq)
        detail = (
            f"数据来源：{method}() → {column}\n"
            f"频率：{fd}\n"
            f"经济含义：{economic}\n"
            f"缺失处理：数据源无数据时返回空 Series；非日频数据通过 forward-fill "
            f"对齐到交易日，按 {lag} 天发布延迟后推以避免 look-ahead bias。"
        )
        cls = type(
            _camel_name(name),  # noqa: F821
            (MacroFactorBase,),
            {
                "name": name,
                "_frequency": freq,
                "_publish_lag_days": lag,
                "_broadcast_to_all": True,
                "description": desc,
                "detail": detail,
                "_compute_macro": _make_reader(method, column),  # noqa: F821
            },
        )
        FactorRegistry.register(name, cls, aliases=aliases)
        logger.debug("Registered pure macro factor: %s", name)

    for name, reader_fn, freq, lag, aliases, desc, economic in _DERIVED_DEFS:  # noqa: F821
        fd = _fd.get(freq, freq)
        detail = (
            f"数据来源：衍生自已有宏数据指标\n"
            f"频率：{fd}\n"
            f"经济含义：{economic}\n"
            f"缺失处理：任一依赖数据缺失时返回空 Series。"
        )
        cls = type(
            _camel_name(name),  # noqa: F821
            (MacroFactorBase,),
            {
                "name": name,
                "_frequency": freq,
                "_publish_lag_days": lag,
                "_broadcast_to_all": True,
                "description": desc,
                "detail": detail,
                "_compute_macro": _make_derived(reader_fn),  # noqa: F821
            },
        )
        FactorRegistry.register(name, cls, aliases=aliases)
        logger.debug("Registered derived macro factor: %s", name)


_register_pure_macros()
del _register_pure_macros, _PURE_MACRO_DEFS, _DERIVED_DEFS
del _camel_name, _make_reader, _make_derived


# =========================================================================
# Layer 2: 宏观状态/周期因子
# =========================================================================


@FactorRegistry.register("growth_regime", aliases=["增长状态", "经济周期位置"])
class GrowthRegimeFactor(MacroFactorBase):
    """增长状态因子：识别经济增长处于加速/平稳/减速阶段"""

    name = "growth_regime"
    _frequency = "monthly"
    _publish_lag_days = MACRO_PUBLISH_LAG["pmi"]
    _broadcast_to_all = True
    description = "经济增长状态分类：0=减速, 1=平稳, 2=加速"
    detail = (
        "数据来源：get_pmi_index\n"
        "构造/计算方法：综合 PMI、PMI 三个月移动均值判断\n"
        "  - 加速(2)：PMI > 50 且 3m > 12m 均值\n"
        "  - 平稳(1)：PMI > 50 或 3m 与 12m 差距不大\n"
        "  - 减速(0)：PMI < 50 且 3m < 12m 均值\n"
        "经济含义：识别经济增长趋势，不同阶段对应不同资产配置策略\n"
        "频率：月度数据，forward-fill 到日频\n"
        "缺失处理：PMI 数据缺失时返回空 Series"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        pmi_df = self.data_source.get_pmi_index()
        if pmi_df.empty:
            return pd.Series(dtype=float)

        pmi = _read_col(pmi_df, "pmi_manufacturing")
        if len(pmi) < 13:
            return pd.Series(dtype=float)

        pmi_3m = pmi.rolling(3).mean()
        pmi_12m = pmi.rolling(12).mean()

        regime = pd.Series(1, index=pmi.index)
        regime[(pmi > 50) & (pmi_3m > pmi_12m)] = 2
        regime[(pmi < 50) & (pmi_3m < pmi_12m)] = 0
        return regime.dropna()


@FactorRegistry.register("inflation_regime", aliases=["通胀状态", "物价周期"])
class InflationRegimeFactor(MacroFactorBase):
    """通胀状态因子：识别物价处于通缩/温和/过热阶段"""

    name = "inflation_regime"
    _frequency = "monthly"
    _publish_lag_days = MACRO_PUBLISH_LAG["cpi"]
    _broadcast_to_all = True
    description = "通胀状态分类：0=通缩, 1=温和, 2=过热"
    detail = (
        "数据来源：get_cpi_data\n"
        "构造/计算方法：基于 CPI 同比水平判断\n"
        "  - 过热(2)：CPI > 3%\n"
        "  - 温和(1)：0% <= CPI <= 3%\n"
        "  - 通缩(0)：CPI < 0%\n"
        "经济含义：不同通胀阶段适配不同资产；过热阶段商品利好、债券承压\n"
        "频率：月度数据，forward-fill 到日频\n"
        "缺失处理：CPI 数据缺失时返回空 Series"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        df = self.data_source.get_cpi_data()
        if df.empty:
            return pd.Series(dtype=float)
        cpi = _read_col(df, "cpi_yoy")
        regime = pd.Series(1, index=cpi.index)
        regime[cpi > 3.0] = 2
        regime[cpi < 0.0] = 0
        return regime.dropna()


@FactorRegistry.register("liquidity_regime", aliases=["流动性状态", "货币环境"])
class LiquidityRegimeFactor(MacroFactorBase):
    """流动性状态因子：识别货币政策处于宽松/中性/紧缩阶段"""

    name = "liquidity_regime"
    _frequency = "monthly"
    _publish_lag_days = MACRO_PUBLISH_LAG["m2"]
    _broadcast_to_all = True
    description = "流动性状态分类：0=紧缩, 1=中性, 2=宽松"
    detail = (
        "数据来源：get_m2_supply, get_shibor_rate\n"
        "构造/计算方法：综合 M2 同比和 Shibor 隔夜利率判断\n"
        "  - 宽松(2)：M2 >= 10% 且 shibor_overnight <= 1.5%\n"
        "  - 紧缩(0)：M2 < 8% 或 shibor_overnight > 2.5%\n"
        "  - 中性(1)：其他情况\n"
        "经济含义：流动性宽松环境支撑权益估值，紧缩环境压制估值\n"
        "频率：月度数据，forward-fill 到日频\n"
        "缺失处理：M2 或 Shibor 数据缺失时返回空 Series"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        m2_df = self.data_source.get_m2_supply()
        if m2_df.empty:
            return pd.Series(dtype=float)
        m2 = _read_col(m2_df, "m2_yoy")

        shibor_df = self.data_source.get_shibor_rate()
        if shibor_df.empty:
            return pd.Series(dtype=float)
        shibor = _read_col(shibor_df, "shibor_overnight")

        combined = pd.DataFrame({"m2": m2, "shibor": shibor}).dropna()
        if len(combined) < 2:
            return pd.Series(dtype=float)

        regime = pd.Series(1, index=combined.index)
        regime[(combined["m2"] >= 10.0) & (combined["shibor"] <= 1.5)] = 2
        regime[(combined["m2"] < 8.0) | (combined["shibor"] > 2.5)] = 0
        return regime.dropna()


@FactorRegistry.register("cycle_phase", aliases=["美林时钟", "经济周期象限"])
class CyclePhaseFactor(MacroFactorBase):
    """经济周期象限因子：美林时钟四象限"""

    name = "cycle_phase"
    _frequency = "monthly"
    _publish_lag_days = MACRO_PUBLISH_LAG["cpi"]
    _broadcast_to_all = True
    description = "经济周期象限：0=衰退, 1=复苏, 2=过热, 3=滞胀"
    detail = (
        "数据来源：get_pmi_index, get_cpi_data\n"
        "构造/计算方法：基于增长(growth_regime)和通胀(inflation_regime)合成\n"
        "  - 衰退(0)：增长减速 + 通胀温和/通缩\n"
        "  - 复苏(1)：增长加速 + 通胀温和/通缩\n"
        "  - 过热(2)：增长加速 + 通胀过热\n"
        "  - 滞胀(3)：增长减速 + 通胀过热\n"
        "经济含义：不同象限资产收益排序差异大\n"
        "频率：月度数据，forward-fill 到日频\n"
        "缺失处理：PMI 或 CPI 数据缺失时返回空 Series"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        pmi_df = self.data_source.get_pmi_index()
        cpi_df = self.data_source.get_cpi_data()
        if pmi_df.empty or cpi_df.empty:
            return pd.Series(dtype=float)

        pmi = _read_col(pmi_df, "pmi_manufacturing")
        cpi = _read_col(cpi_df, "cpi_yoy")

        pmi_3m = pmi.rolling(3).mean()
        pmi_12m = pmi.rolling(12).mean()
        growth_up = ((pmi > 50) & (pmi_3m > pmi_12m)).astype(int)
        inflation_over = (cpi > 3.0).astype(int)

        combined = pd.DataFrame(
            {
                "growth": growth_up,
                "inflation": inflation_over,
            }
        ).dropna()

        phase = pd.Series(0, index=combined.index)
        phase[(combined["growth"] == 1) & (combined["inflation"] == 0)] = 1
        phase[(combined["growth"] == 1) & (combined["inflation"] == 1)] = 2
        phase[(combined["growth"] == 0) & (combined["inflation"] == 1)] = 3
        return phase.dropna()


@FactorRegistry.register("macro_stress_index", aliases=["宏观压力指数", "宏观风险"])
class MacroStressIndexFactor(MacroFactorBase):
    """宏观压力指数：综合反映市场压力水平"""

    name = "macro_stress_index"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "宏观压力指数（0-100），越高压力越大"
    detail = (
        "数据来源：get_shibor_rate, get_bond_yield\n"
        "构造/计算方法：综合指标标准化后合成\n"
        "  当前简化版本仅使用期限利差（倒挂=压力）和 Shibor 高位信号\n"
        "经济含义：高压力指数对应避险模式，低压力指数对应风险偏好\n"
        "频率：日度\n"
        "缺失处理：数据不足时返回空 Series"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        bond_df = self.data_source.get_bond_yield()
        shibor_df = self.data_source.get_shibor_rate()
        if bond_df.empty or shibor_df.empty:
            return pd.Series(dtype=float)

        y10 = _read_col(bond_df, "yield_10y")
        y1 = _read_col(bond_df, "yield_1y")
        spread = (y10 - y1).sort_index()
        shibor = _read_col(shibor_df, "shibor_overnight")

        df = pd.DataFrame({"spread": spread, "shibor": shibor}).dropna()
        if len(df) < 252:
            return pd.Series(dtype=float)

        spread_stress = np.clip(-df["spread"] / 1.0, 0, 1)
        shibor_stress = np.clip((df["shibor"] - 1.0) / 2.0, 0, 1)
        stress = spread_stress * 0.5 + shibor_stress * 0.5
        stress = (stress * 100).astype(int)
        return stress.dropna()


# =========================================================================
# 保留原有的 ShiborBetaFactor
# =========================================================================


@FactorRegistry.register("shibor_beta", aliases=["shibor_beta", "利率敏感度"])
class ShiborBetaFactor(FactorBase):
    """利率敏感度因子：个股收益率对 Shibor 隔夜利率变化的敏感度。"""

    name = "shibor_beta"
    category = "macro"
    description = "股票收益率对 Shibor 隔夜利率变化的 60 日回归系数"
    detail = (
        "数据来源：get_stock_daily（个股日线close），get_macro_indicator（shibor隔夜利率）\n"
        "构造/计算方法：\n1. 个股日收益率：r_stock = Closeₜ / Closeₜ₋₁ - 1\n"
        "2. Shibor变化：ΔShibor = Shiborₜ - Shiborₜ₋₁\n"
        "3. Beta = Cov(r_stock, ΔShibor) / Var(ΔShibor)，60日滚动窗口\n"
        "或使用OLS回归：Beta = Σ(r - r̄)(ΔShibor - mean(ΔShibor)) / Σ(ΔShibor - mean(ΔShibor))²\n"
        "注：Beta表示对货币市场利率变化的敏感度\n"
        "经济含义：度量个股对货币市场利率变化的敏感程度，反映利率风险敞口\n"
        "符号处理/解读：负值表示利率上升时股价下跌（大多数股票），正值表示利率上升时股价反而上涨\n"
        "缺失处理：数据不足60日或Shibor数据缺失时返回空Series\n"
        "使用场景/局限：用于宏观风险暴露分析，了解持仓组合的利率敏感性；Shibor隔夜利率变动较小可能导致beta不稳定"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        window: int = 60,
        **kwargs,
    ) -> pd.Series:
        stock_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=window + 20
        )
        if stock_df.empty:
            return pd.Series(dtype=float)
        stock_ret = stock_df["close"].pct_change(fill_method=None)

        macro_df = self.data_source.get_macro_indicator(indicator_type="shibor")
        if macro_df.empty:
            return pd.Series(dtype=float)
        shibor_change = _read_col(macro_df, "shibor").diff()

        stock_ret.index = pd.to_datetime(stock_ret.index.date)
        stock_start = stock_ret.index.min()
        stock_end = stock_ret.index.max()
        shibor_change = shibor_change[
            (shibor_change.index >= stock_start) & (shibor_change.index <= stock_end)
        ]

        df = pd.DataFrame({"stock": stock_ret, "macro": shibor_change}).dropna()
        if len(df) < window:
            return pd.Series(dtype=float)

        cov = df["stock"].rolling(window).cov(df["macro"])
        var = df["macro"].rolling(window).var()
        beta = cov / var

        if end_date:
            beta = beta[beta.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            beta = beta.tail(count)
        return beta

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        use_process: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        window = kwargs.get("window", 60)
        count = kwargs.get("count")

        macro_df = self.data_source.get_macro_indicator(indicator_type="shibor")
        if macro_df.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols)
        shibor_change = _read_col(macro_df, "shibor").diff()

        from analysis_v2.factor_batch.phase2_cache import (
            get_cached_returns,
            get_cached_shibor_change,
        )

        cached_shibor = get_cached_shibor_change(self.data_source)
        if cached_shibor is not None and not cached_shibor.empty:
            shibor_change = cached_shibor

        norm_symbols = [str(s).lower() for s in symbols]
        returns_df = get_cached_returns(
            norm_symbols, end_date, self.data_source, adjust="qfq"
        )
        if returns_df is None or returns_df.empty:
            logger.warning(
                "ShiborBeta compute_batch: no cached returns for %d symbols",
                len(symbols),
            )
            return pd.DataFrame()

        def _compute_one(sym: str) -> pd.Series | None:
            sym_l = str(sym).lower()
            if sym_l not in returns_df.columns:
                return None
            stock_ret = returns_df[sym_l].dropna()
            stock_start = stock_ret.index.min()
            stock_end = stock_ret.index.max()
            shibor = shibor_change[
                (shibor_change.index >= stock_start)
                & (shibor_change.index <= stock_end)
            ]
            combo = pd.DataFrame({"stock": stock_ret, "macro": shibor}).dropna()
            if len(combo) < window:
                return None
            cov = combo["stock"].rolling(window).cov(combo["macro"])
            var = combo["macro"].rolling(window).var()
            beta = cov / var
            if end_date:
                beta = beta[beta.index <= pd.Timestamp(end_date)]
            if count:
                beta = beta.tail(count)
            return beta

        results = {}
        workers = max(1, (os.cpu_count() or 8) // 2)
        if serial or len(symbols) < 32:
            for sym in symbols:
                beta = _compute_one(sym)
                if beta is not None:
                    results[sym] = beta
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for sym, beta in zip(symbols, ex.map(_compute_one, symbols)):
                    if beta is not None:
                        results[sym] = beta

        if not results:
            return pd.DataFrame()
        return pd.DataFrame(results)
