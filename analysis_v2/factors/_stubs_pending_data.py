"""占位因子骨架 — 等待数据源的因子（akshare 也无数据的 C 类，见 data_factor_roadmap.md §4）

这些因子的经济逻辑明确，但当前**无任何已接入数据源**可支撑。此处写成返回空 Series 的
占位骨架，作用是：
  1. 把因子的经济含义/所需数据/公式沉淀成代码级文档（比 markdown 更靠近实现）；
  2. 数据到位后，把 `compute` 里的 TODO 替换为真实实现即可直接激活。

**默认不注册**：本模块不在 `factors/__init__.py::_LAZY_FACTOR_MODULES` 中，不会被自动加载，
因此不进入主 Registry（保持因子数干净）。需要占位时显式调用 `register_pending_stubs()`，
或设置环境变量 `ANALYSIS_ENABLE_PENDING_STUBS=1` 后手动 import 本模块并调用该函数。

数据到位后的迁移路径：实现对应 adapter 方法 → 在此填 compute → 移入正式因子文件 →
加入 _LAZY_FACTOR_MODULES。
"""

from __future__ import annotations

import pandas as pd

from .base import FactorBase, FactorRegistry

_PENDING_CATEGORY = "pending_data"


class _PendingDataFactor(FactorBase):
    """占位基类：始终返回空 Series，并在 detail 中注明所需数据源。"""

    category = _PENDING_CATEGORY
    #: 说明该因子等待的数据源（子类覆盖）
    pending_source = ""

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        # 占位：数据源接入前始终返回空。数据到位后替换为真实实现。
        return pd.Series(dtype=float)


# ── 专利类（需 incoPat / 智慧芽 / 国家知识产权局；akshare 无）──


class PatentIntensityStub(_PendingDataFactor):
    name = "patent_intensity"
    description = (
        "[占位] 创新研发强度及产出 = 近一年专利/发明专利申请数（待专利数据源）"
    )
    pending_source = (
        "incoPat / 智慧芽 / 国家知识产权局 API（akshare 无 stock 专利函数）"
    )
    detail = (
        "经济含义：创新产出强度，专利密集企业长期成长/护城河更强\n"
        "公式：近12个月发明专利申请数 / 营收 或 研发费用（组合）\n"
        "所需数据：个股专利申请/授权明细（申请日、类型、权利要求项数）\n"
        "现状：akshare 无任何 stock 专利函数；需接专业专利数据源后实现"
    )


class PatentClaimsStub(_PendingDataFactor):
    name = "patent_avg_claims"
    description = "[占位] 近五年新公开专利平均权利要求项数（待专利数据源）"
    pending_source = "incoPat / 智慧芽"
    detail = (
        "经济含义：专利质量代理，权利要求项数越多保护范围越广\n"
        "公式：(1/N)Σ 独立权利要求项数\n"
        "现状：无数据源"
    )


# ── 员工类（可能藏于 akshare 公司概况，需联网核实 stock_profile_cninfo 字段）──


class EmployeeGrowthStub(_PendingDataFactor):
    name = "employee_growth"
    description = (
        "[占位] 年度员工总数增长率（待核实 stock_profile_cninfo 是否含员工数）"
    )
    pending_source = "stock_profile_cninfo / stock_ipo_summary_cninfo（待联网核实字段）"
    detail = (
        "经济含义：扩张速度/人力效率信号；员工激增可能预示产能扩张或效率下降\n"
        "公式：(员工_t - 员工_{t-1}) / 平均员工\n"
        "所需数据：年度员工总数\n"
        "现状：akshare 公司概况函数(stock_profile_cninfo)可能含员工人数字段——"
        "**联网核实后若有，则升级为 B 类接入**；否则需年报文本提取"
    )


class LaborProductivityStub(_PendingDataFactor):
    name = "labor_productivity"
    description = "[占位] 人力资本效率 = 营业收入TTM / 员工总数（待员工数据）"
    pending_source = "同 employee_growth"
    detail = (
        "经济含义：人均创收，衡量人力资本效率\n"
        "公式：营业收入TTM / 员工总数\n"
        "现状：待员工数据"
    )


# ── 银行/保险/券商专用财报（akshare 通用财报模板无行业科目）──


class BankNimStub(_PendingDataFactor):
    name = "bank_nim"
    description = (
        "[占位] 净息差NIM = (利息收入-利息支出)/生息资产均值（银行业，待行业财报）"
    )
    pending_source = "Wind / 年报附注 NLP（akshare 通用财报无行业专用科目）"
    detail = (
        "经济含义：银行核心盈利能力\n"
        "公式：(利息收入-利息支出)/生息资产均值\n"
        "现状：akshare 财报为通用非金融模板，无净息差/生息资产科目"
    )


class InsuranceCombinedRatioStub(_PendingDataFactor):
    name = "insurance_combined_ratio"
    description = "[占位] 综合成本率 = (赔付+费用+税金)/营业收入（保险业，待行业财报）"
    pending_source = "Wind / 年报附注 NLP"
    detail = (
        "经济含义：保险承保盈利能力，<100%表示承保盈利\n"
        "公式：(赔付支出+费用+税金)/营业收入\n"
        "现状：无行业专用科目"
    )


# ── ESG 变动（仅有当期快照，历史需积累落盘）──


class EsgRatingChangeStub(_PendingDataFactor):
    name = "esg_rating_change"
    description = (
        "[占位] ESG评级变动 = 最新ESG评级 - 12个月前评级（待 ESG 历史快照积累）"
    )
    pending_source = "本系统 ESG 快照历史落盘（当前仅当期）"
    detail = (
        "经济含义：ESG 改善动量，评级上调常伴随资金流入\n"
        "公式：ESG_t - ESG_{t-12m}\n"
        "现状：已接入 ESG 当期快照(esg_score)，但无历史序列；"
        "需先按日/季落盘 ESG 快照，积累足够历史后即可实现"
    )


_PENDING_STUBS: list[type[_PendingDataFactor]] = [
    PatentIntensityStub,
    PatentClaimsStub,
    EmployeeGrowthStub,
    LaborProductivityStub,
    BankNimStub,
    InsuranceCombinedRatioStub,
    EsgRatingChangeStub,
]


def register_pending_stubs() -> int:
    """显式注册所有占位因子（默认不调用）。返回注册数量。

    仅在需要"占位"时手动调用；正常运行不注册，保持主 Registry 干净。
    """
    n = 0
    for cls in _PENDING_STUBS:
        FactorRegistry.register(cls.name, cls, aliases=[])
        n += 1
    return n
