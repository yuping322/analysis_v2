#!/usr/bin/env python3
"""
DEPRECATED: 使用 `analysis-v2 eval comprehensive --factor X --mode all` 代替。

此文件为历史脚本，保留用于参考。请勿复制此文件的代码模式
(pd.read_parquet 直接遍历 / scipy.stats.spearmanr 自写 IC / 
 groupby(industry).transform 自写中性化)。

替代方案：
- 因子读取: FactorCache().get(name, start, end)
- 因子评估: FactorEval.ic() / FactorEval.group_returns() / FactorEval.ic_decay()
- 综合评估: analysis-v2 eval comprehensive
- API 详见 docs/api_reference.md
"""
# -*- coding: utf-8 -*-
"""全量基金/ETF综合评价 V4 — 预测倾斜 + 精细分类 + 基准超额 + 可解释报告.

V4 改进 (相对 V3):
  1. 精细分类: 50+ 子类, 解决 233 只「其他ETF」问题
  2. 基准绑定: 每类绑定对应指数, 计算超额收益
  3. 预测倾斜: 近期动量权重 > 历史年度, 加入趋势强度
  4. 可解释输出: 每个 Top 品种附「排在前原因」
  5. 债券细分: 补全可转债/短融/城投债等缺失类别
  6. 报告结构: 每个大类独立排序, 标注基准, 解释原因

用法:
  uv run python3 scripts/framework_evaluate_v4.py
  uv run python3 scripts/framework_evaluate_v4.py --category 国债ETF

输出:
  output/framework_eval_v4_{ts}.csv
  output/framework_eval_v4_{ts}.parquet
  output/framework_eval_v4_report_{ts}.md
"""

from __future__ import annotations

import math
import os
import re
import sys
import glob
import argparse
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── 路径 ──────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACH_DATA = os.path.join(ROOT, "data_cache/market_data/meta/achievement_xq/fetch_date=2026-06-30/data.parquet")
FEE_DATA = os.path.join(ROOT, "data_cache/market_data/meta/etf_fees/etf_fees.parquet")
ETF_LIST = os.path.join(ROOT, "data_cache/market_data/meta/etf_list/fetch_date=2026-05-10/data.parquet")
SPOT_DATA = os.path.join(ROOT, "data_cache/market_data/meta/etf_spot/etf_spot.parquet")
FUND_LIST_DIR = os.path.join(ROOT, "data_cache/market_data/meta/fund_list/fetch_date=2026-06-29")
DAILY_DIR = os.path.join(ROOT, "data_cache/market_data/daily/etf_hist")
INDEX_DIR = os.path.join(ROOT, "data_cache/market_data/daily/index_daily")
OUTPUT_DIR = os.path.join(ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 雪球业绩类型
PERF_TYPES = {"阶段业绩", "年度业绩"}

# ── 工具函数 ──────────────────────────────────────────────────────
def normalize_code(code: Any) -> str:
    return str(code).zfill(6)[:6]

def safe_float(v, default=None) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default

# =============================================================================
# V4 分类规则 — 比 V3 多出 20+ 子类
# =============================================================================
# 格式: (子类名, [关键词列表], [排除关键词列表])
# 规则顺序: 更具体的先匹配
CATEGORY_RULES_V4: List[Tuple[str, List[str], List[str]]] = [
    # ── 另类 ──
    ("REITs",           ["REIT", "reit"],  []),
    ("货币ETF",         ["货币ETF", "保证金", "理财ETF"], []),
    ("商品黄金ETF",     ["黄金ETF", "黄金", "金ETF"], ["黄金股"]),
    ("商品白银ETF",     ["白银"], []),
    ("商品豆粕ETF",     ["豆粕"], []),

    # ── 债券子分类 (更具体优先) ──
    ("30年国债ETF",     ["30年国债"], []),
    ("政金债ETF",       ["政金债"], []),
    ("国开债ETF",       ["国开债"], []),
    ("科创债ETF",       ["科创债"], []),
    ("信用债ETF",       ["信用债"], []),
    ("公司债ETF",       ["公司债"], []),
    ("可转债ETF",       ["可转债", "转债"], []),
    ("短融ETF",         ["短融", "同业存单"], []),
    ("城投债ETF",       ["城投债"], []),
    ("地方债ETF",       ["地方债", "地债"], []),
    ("国债ETF",         ["国债"], []),

    # ── 宽基A股 ──
    ("A500ETF",         ["A500", "中证A500"], []),
    ("A50ETF",          ["A50", "中证A50"],   ["A500"]),
    ("沪深300ETF",      ["沪深300"], ["A500", "A50", "A100"]),
    ("中证500ETF",      ["中证500"], ["A500"]),
    ("中证1000ETF",     ["中证1000"], []),
    ("中证2000ETF",     ["中证2000"], []),
    ("上证50ETF",       ["上证50"], []),
    ("上证180ETF",      ["上证180"], []),
    ("上证指数ETF",     ["上证指数"], []),
    ("A100ETF",         ["A100", "中证A100"], []),
    ("深证100ETF",      ["深证100", "深100"], []),
    ("深证50ETF",       ["深证50", "深50"], []),
    ("创业板综指ETF",   ["创业综指"], []),
    ("国证2000ETF",     ["国证2000"], []),
    ("中证800ETF",      ["中证800"], []),
    ("全市场ETF",       ["A股ETF", "上证380", "上证580"], []),

    # ── 科创板 ──
    ("科创板ETF",       ["科创50", "科创100", "科创200", "科创综指", "科创板", "科创芯片"], []),

    # ── 创业板 ──
    ("创业板ETF",       ["创业板"], []),

    # ── 策略 ──
    ("红利ETF",         ["红利"], []),
    ("低波ETF",         ["低波"], []),
    ("质量ETF",         ["质量"], []),
    ("成长ETF",         ["成长"], []),
    ("价值ETF",         ["价值"], []),
    ("现金流ETF",       ["现金流"], []),
    ("ESGETF",          ["ESG"], []),
    ("龙头ETF",         ["龙头"], []),
    ("动量ETF",         ["动量"], []),
    ("高股息ETF",       ["高股息"], []),

    # ── 跨境 ──
    ("港股ETF",         ["恒生", "H股", "港股", "恒指"], []),
    ("美股ETF",         ["纳斯达克", "标普", "纳指", "美股", "道琼斯", "美国50"], []),
    ("跨境ETF",         ["QDII", "全球", "海外", "亚太", "越南", "印度", "互联", "中概",
                          "德国ETF", "巴西ETF", "沙特ETF", "新兴亚洲"], []),

    # ── 主题-科技 ──
    ("芯片半导体ETF",   ["芯片", "半导体"],    []),
    ("AI人工智能ETF",   ["AI", "人工智能"],    []),
    ("机器人ETF",       ["机器人"],            []),
    ("云计算ETF",       ["云计算"],            []),
    ("通信ETF",         ["通信"],              []),
    ("电信ETF",         ["电信"],              []),
    ("5GETF",           ["5G"],                []),
    ("信创ETF",         ["信创"],              []),
    ("软件ETF",         ["软件"],              []),
    ("计算机ETF",       ["计算机"],            []),
    ("数字经济ETF",     ["数字经济"],          []),
    ("信息技术ETF",     ["信息技术"],          []),
    ("电子ETF",         ["电子", "消费电子"],  []),
    ("物联网ETF",       ["物联网"],            []),
    ("工业软件ETF",     ["工业软件"],          []),
    ("工业母机ETF",     ["工业母机", "机床"],  []),
    ("信息安全ETF",     ["信息安全", "安全"],  []),
    ("数据ETF",         ["数据"],              []),
    ("集成电路ETF",     ["集成电路"],          []),
    ("科创新材料ETF",   ["科创新材料"],        []),
    ("科创信息ETF",     ["科创信息"],          []),
    ("科创机械ETF",     ["科创机械"],          []),
    ("科创创新药ETF",   ["科创创新药"],        []),
    ("科创创业50ETF",   ["科创创业"],          []),
    ("创新药ETF",       ["创新药"],            []),
    ("疫苗ETF",         ["疫苗"],              []),
    ("药ETF",           ["药ETF"],             []),
    ("中药ETF",         ["中药"],              []),

    # ── 主题-宏观 ──
    ("新能源ETF",       ["新能源"],            []),
    ("光伏ETF",         ["光伏"],              []),
    ("风电ETF",         ["风电"],              []),
    ("电池ETF",         ["电池"],              []),
    ("碳中和ETF",       ["碳中和", "环保"],    []),
    ("绿色电力ETF",     ["绿色电力", "绿电"],  []),
    ("电力ETF",         ["电力"],              []),
    ("能源ETF",         ["能源"],              []),
    ("石油ETF",         ["石油", "油气"],      []),
    ("矿业ETF",         ["矿业"],              []),
    ("煤炭ETF",         ["煤炭"],              []),
    ("有色ETF",         ["有色", "稀有金属"],  []),
    ("化工ETF",         ["化工"],              []),
    ("钢铁ETF",         ["钢铁"],              []),
    ("建材ETF",         ["建材", "基建"],      []),
    ("工程机械ETF",     ["工程机械"],          []),
    ("电网设备ETF",     ["电网设备"],          []),
    ("汽车零部件ETF",   ["汽车零部件", "汽车"], []),
    ("交通运输ETF",     ["交通运输", "交运", "物流"], []),
    ("航空ETF",         ["航空"],              []),
    ("军工ETF",         ["军工", "航空航天", "航天", "卫星", "船舶"], []),
    ("央企ETF",         ["央企", "国企"],      []),
    ("银行ETF",         ["银行"],              []),
    ("证券ETF",         ["证券"],              []),
    ("保险ETF",         ["保险"],              []),
    ("消费ETF",         ["消费"],              []),
    ("医药医疗ETF",     ["医药", "医疗"],      []),
    ("农牧ETF",         ["农牧", "养殖", "畜牧", "农业", "粮食"], []),
    ("食品饮料ETF",     ["食品", "饮料"],      []),
    ("家电ETF",         ["家电"],              []),
    ("旅游ETF",         ["旅游"],              []),
    ("传媒ETF",         ["传媒", "影视", "游戏"], []),
    ("教育ETF",         ["教育"],              []),
    ("地产ETF",         ["地产"],              []),
    ("纺织ETF",         ["纺织"],              []),
    ("公用事业ETF",     ["公用事业"],          []),
    ("专精特新ETF",     ["专精特新"],          []),
    ("金融科技ETF",     ["金融科技"],          []),
    ("创50ETF",         ["创50"],              []),
    ("区域ETF",         ["湖北ETF", "张江ETF", "成渝", "北京"], []),
    ("长江保护ETF",     ["长江保护"],          []),
    ("碳中和ETF",       ["碳中和"],            []),
    ("黄金股ETF",       ["黄金股"],            []),
    ("新材料ETF",       ["新材料"],            []),
    ("高端装备ETF",     ["高端装备"],          [""]),

    # ── 增强型 ──
    ("增强型ETF",       ["增强"],              []),
    ("ETF基金(LOF)",    ["ETF基金", "LOF"],    []),

    # ── Other 兜底 ──
        ("科技主题ETF",     ["科技先锋", "科技ETF"],          []),
    ("核心宽基ETF",     ["核心50", "主板50"],          []),
    ("石化ETF",         ["石化"],                []),
    ("其他ETF",         [],                    []),
]

# 主动基金分类规则
ACTIVE_FUND_RULES: List[Tuple[str, List[str]]] = [
    ("主动纯债基金",     ["纯债", "债券发起式", "中长期纯债", "短债", "中短债"]),
    ("主动混合债券基金", ["二级债", "一级债", "可转债基金"]),
    ("灵活配置基金",     ["灵活配置", "灵活"]),
    ("偏股混合基金",     ["偏股混合", "偏股"]),
    ("偏债混合基金",     ["偏债混合", "偏债"]),
    ("平衡混合基金",     ["平衡混合", "平衡"]),
    ("普通股票基金",     ["普通股票", "股票型"]),
    ("指数增强基金",     ["增强", "指数增强"]),
    ("FOF基金",          ["FOF", "行业配置", "行业轮动", "睿智进取", "如意招享"]),
    ("QDII主动基金",     ["QDII"]),
    ("货币基金",         ["货币", "理财"]),
]
ACTIVE_DEFAULT = "主动股混基金"

# =============================================================================
# 用户 13 大类 → V4 子类映射
# =============================================================================
BROAD_CATEGORY: Dict[str, str] = {
    # 宽基A股
    "A500ETF": "宽基A股", "A50ETF": "宽基A股",
    "沪深300ETF": "宽基A股", "中证500ETF": "宽基A股",
    "中证1000ETF": "宽基A股", "中证2000ETF": "宽基A股",
    "上证50ETF": "宽基A股", "上证180ETF": "宽基A股",
    "上证指数ETF": "宽基A股", "A100ETF": "宽基A股",
    "深证100ETF": "宽基A股", "深证50ETF": "宽基A股",
    "创业板综指ETF": "宽基A股", "国证2000ETF": "宽基A股",
    "中证800ETF": "宽基A股", "全市场ETF": "宽基A股",
    # 宽基-科创板
    "科创板ETF": "宽基-科创板",
    # 宽基-创业板
    "创业板ETF": "宽基-创业板",
    # 策略-红利
    "红利ETF": "策略-红利", "高股息ETF": "策略-红利",
    # 策略-SmartBeta
    "低波ETF": "策略-SmartBeta", "质量ETF": "策略-SmartBeta",
    "成长ETF": "策略-SmartBeta", "价值ETF": "策略-SmartBeta",
    "现金流ETF": "策略-SmartBeta", "ESGETF": "策略-SmartBeta",
    "龙头ETF": "策略-SmartBeta", "动量ETF": "策略-SmartBeta",
    # 跨境
    "港股ETF": "跨境", "美股ETF": "跨境", "跨境ETF": "跨境",
    # 商品
    "商品黄金ETF": "商品", "商品白银ETF": "商品",
    "商品豆粕ETF": "商品", "黄金股ETF": "商品",
    # 债券
    "国债ETF": "债券", "政金债ETF": "债券",
    "国开债ETF": "债券", "30年国债ETF": "债券",
    "信用债ETF": "债券", "公司债ETF": "债券",
    "科创债ETF": "债券", "可转债ETF": "债券",
    "短融ETF": "债券", "城投债ETF": "债券",
    "地方债ETF": "债券",
    "主动纯债基金": "债券", "主动混合债券基金": "债券",
    # 货币
    "货币ETF": "货币",
    # REITs
    "REITs": "REITs",
    # 主题-科技
    "芯片半导体ETF": "主题-科技", "AI人工智能ETF": "主题-科技",
    "机器人ETF": "主题-科技", "云计算ETF": "主题-科技",
    "通信ETF": "主题-科技", "电信ETF": "主题-科技",
    "5GETF": "主题-科技", "信创ETF": "主题-科技",
    "软件ETF": "主题-科技", "计算机ETF": "主题-科技",
    "数字经济ETF": "主题-科技", "信息技术ETF": "主题-科技",
    "电子ETF": "主题-科技", "物联网ETF": "主题-科技",
    "工业软件ETF": "主题-科技", "工业母机ETF": "主题-科技",
    "信息安全ETF": "主题-科技", "数据ETF": "主题-科技",
    "集成电路ETF": "主题-科技",
    "科创新材料ETF": "主题-科技", "科创信息ETF": "主题-科技",
    "科创机械ETF": "主题-科技", "科创创新药ETF": "主题-科技",
    "科创创业50ETF": "主题-科技",
    "创新药ETF": "主题-科技", "疫苗ETF": "主题-科技",
    "药ETF": "主题-科技", "中药ETF": "主题-科技",
    "新材料ETF": "主题-科技",
    # 主题-宏观
    "新能源ETF": "主题-宏观", "光伏ETF": "主题-宏观",
    "风电ETF": "主题-宏观", "电池ETF": "主题-宏观",
    "碳中和ETF": "主题-宏观",
    "绿色电力ETF": "主题-宏观", "电力ETF": "主题-宏观",
    "能源ETF": "主题-宏观", "石油ETF": "主题-宏观",
    "矿业ETF": "主题-宏观", "煤炭ETF": "主题-宏观",
    "有色ETF": "主题-宏观", "化工ETF": "主题-宏观",
    "钢铁ETF": "主题-宏观", "建材ETF": "主题-宏观",
    "工程机械ETF": "主题-宏观", "电网设备ETF": "主题-宏观",
    "汽车零部件ETF": "主题-宏观",
    "交通运输ETF": "主题-宏观", "航空ETF": "主题-宏观",
    "军工ETF": "主题-宏观", "央企ETF": "主题-宏观",
    "银行ETF": "主题-宏观", "证券ETF": "主题-宏观",
    "保险ETF": "主题-宏观", "消费ETF": "主题-宏观",
    "医药医疗ETF": "主题-宏观", "农牧ETF": "主题-宏观",
    "食品饮料ETF": "主题-宏观", "家电ETF": "主题-宏观",
    "旅游ETF": "主题-宏观", "传媒ETF": "主题-宏观",
    "教育ETF": "主题-宏观", "地产ETF": "主题-宏观",
    "纺织ETF": "主题-宏观", "公用事业ETF": "主题-宏观",
    "专精特新ETF": "主题-宏观",
    "金融科技ETF": "主题-宏观",
    "创50ETF": "宽基A股",
    "沪深港科技ETF": "主题-科技",
    "民企ETF": "宽基A股",
    "区域ETF": "主题-宏观",
    "科技主题ETF": "主题-科技",
    "核心宽基ETF": "宽基A股",
    "石化ETF": "主题-宏观", "长江保护ETF": "主题-宏观",
    "高端装备ETF": "主题-宏观",
    # 其他 / 增强
    "增强型ETF": "其他", "ETF基金(LOF)": "其他", "其他ETF": "其他",
    # 主动基金
    "灵活配置基金": "主动-混合", "偏股混合基金": "主动-偏股",
    "偏债混合基金": "主动-偏债", "平衡混合基金": "主动-平衡",
    "普通股票基金": "主动-股票", "指数增强基金": "主动-增强",
    "FOF基金": "主动-FOF", "QDII主动基金": "主动-QDII",
    "货币基金": "货币", "主动股混基金": "主动-股混",
}

# =============================================================================
# 基准指数映射 (每品类绑定对应指数代码)
# =============================================================================
# 格式: {子类: (指数代码, 指数名称)}
BENCHMARK_MAP: Dict[str, Tuple[str, str]] = {
    "债券": ("000012.SH", "国债指数"),
    "国债ETF": ("000012.SH", "国债指数"),
    "政金债ETF": ("000012.SH", "国债指数"),
    "国开债ETF": ("000012.SH", "国债指数"),
    "30年国债ETF": ("000012.SH", "国债指数"),
    "信用债ETF": ("000012.SH", "国债指数"),
    "公司债ETF": ("000012.SH", "国债指数"),
    "科创债ETF": ("000012.SH", "国债指数"),
    "可转债ETF": ("000012.SH", "国债指数"),
    "短融ETF": ("000012.SH", "国债指数"),
    "城投债ETF": ("000012.SH", "国债指数"),
    "地方债ETF": ("000012.SH", "国债指数"),
    "货币ETF": ("000012.SH", "国债指数"),
    "REITs": ("000012.SH", "国债指数"),
    "商品黄金ETF": ("000300.SH", "沪深300"),
    "商品白银ETF": ("000300.SH", "沪深300"),
    "商品豆粕ETF": ("000300.SH", "沪深300"),
    # 宽基
    "A500ETF": ("000300.SH", "沪深300"),
    "A50ETF": ("000300.SH", "沪深300"),
    "沪深300ETF": ("000300.SH", "沪深300"),
    "中证500ETF": ("000905.SH", "中证500"),
    "中证1000ETF": ("000852.SH", "中证1000"),
    "中证2000ETF": ("000852.SH", "中证1000"),
    "上证50ETF": ("000016.SH", "上证50"),
    "上证180ETF": ("000016.SH", "上证50"),
    "上证指数ETF": ("000001.SH", "上证指数"),
    "A100ETF": ("000300.SH", "沪深300"),
    "深证100ETF": ("399001.SZ", "深证成指"),
    "深证50ETF": ("399001.SZ", "深证成指"),
    "创业板综指ETF": ("399006.SZ", "创业板指"),
    "国证2000ETF": ("000852.SH", "中证1000"),
    "中证800ETF": ("000300.SH", "沪深300"),
    "全市场ETF": ("000300.SH", "沪深300"),
    # 科创板
    "科创板ETF": ("000688.SH", "科创50"),
    # 创业板
    "创业板ETF": ("399006.SZ", "创业板指"),
    # 策略
    "红利ETF": ("000015.SH", "红利指数"),
    "低波ETF": ("000300.SH", "沪深300"),
    "质量ETF": ("000300.SH", "沪深300"),
    "成长ETF": ("000300.SH", "沪深300"),
    "价值ETF": ("000300.SH", "沪深300"),
    "现金流ETF": ("000300.SH", "沪深300"),
    "ESGETF": ("000300.SH", "沪深300"),
    "龙头ETF": ("000300.SH", "沪深300"),
    "高股息ETF": ("000015.SH", "红利指数"),
}

# 主题类 ETF 的默认基准
THEME_DEFAULT_BENCHMARK = ("000300.SH", "沪深300")

# =============================================================================
# 权重矩阵 V4 (return, risk, liquidity, cost, stability, tracking)
# =============================================================================
WEIGHT_MATRIX_V4: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # 债券 (同质化, 成本+风险为主)
    "国债ETF":      (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "政金债ETF":    (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "国开债ETF":    (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "30年国债ETF":  (0.30, 0.30, 0.10, 0.15, 0.10, 0.05),
    "信用债ETF":    (0.25, 0.30, 0.10, 0.20, 0.10, 0.05),
    "科创债ETF":    (0.25, 0.25, 0.15, 0.20, 0.10, 0.05),
    "公司债ETF":    (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "可转债ETF":    (0.30, 0.30, 0.15, 0.10, 0.10, 0.05),
    "短融ETF":      (0.15, 0.20, 0.20, 0.30, 0.10, 0.05),
    "城投债ETF":    (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "地方债ETF":    (0.20, 0.30, 0.15, 0.20, 0.10, 0.05),
    "货币ETF":      (0.10, 0.10, 0.30, 0.35, 0.10, 0.05),
    # 宽基A股
    "沪深300ETF":   (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "中证500ETF":   (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "中证1000ETF":  (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "中证2000ETF":  (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "科创板ETF":    (0.30, 0.30, 0.15, 0.05, 0.10, 0.10),
    "创业板ETF":    (0.30, 0.30, 0.15, 0.05, 0.10, 0.10),
    "A50ETF":       (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "A500ETF":      (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "上证50ETF":    (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "上证180ETF":   (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "上证指数ETF":  (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "A100ETF":      (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "深证100ETF":   (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "深证50ETF":    (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "国证2000ETF":  (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "创业板综指ETF":(0.30, 0.30, 0.15, 0.05, 0.10, 0.10),
    "中证800ETF":   (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    "全市场ETF":    (0.25, 0.25, 0.20, 0.10, 0.10, 0.10),
    # 策略
    "红利ETF":      (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "低波ETF":      (0.25, 0.30, 0.15, 0.15, 0.10, 0.05),
    "质量ETF":      (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "成长ETF":      (0.35, 0.25, 0.15, 0.10, 0.10, 0.05),
    "价值ETF":      (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "ESGETF":       (0.25, 0.25, 0.20, 0.15, 0.10, 0.05),
    "龙头ETF":      (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    "高股息ETF":    (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    # 跨境
    "港股ETF":      (0.25, 0.20, 0.20, 0.15, 0.10, 0.10),
    "美股ETF":      (0.20, 0.20, 0.20, 0.20, 0.10, 0.10),
    "跨境ETF":      (0.20, 0.20, 0.20, 0.20, 0.10, 0.10),
    # 商品
    "商品黄金ETF":  (0.30, 0.20, 0.20, 0.10, 0.10, 0.10),
    "商品白银ETF":  (0.30, 0.20, 0.20, 0.10, 0.10, 0.10),
    "商品豆粕ETF":  (0.30, 0.20, 0.20, 0.10, 0.10, 0.10),
    "黄金股ETF":    (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    # REITs
    "REITs":        (0.25, 0.30, 0.20, 0.10, 0.10, 0.05),
    # 主题 (收益优先)
    "主题科技":     (0.40, 0.30, 0.10, 0.05, 0.10, 0.05),
    "主题宏观":     (0.40, 0.30, 0.10, 0.05, 0.10, 0.05),
    # 增强
    "增强型ETF":    (0.30, 0.20, 0.20, 0.05, 0.15, 0.10),
    "其他ETF":      (0.30, 0.25, 0.15, 0.10, 0.10, 0.10),
    # 主动基金
    "主动纯债基金":   (0.30, 0.35, 0.00, 0.15, 0.20, 0.00),
    "主动混合债券基金":(0.30, 0.30, 0.00, 0.15, 0.25, 0.00),
    "灵活配置基金":   (0.40, 0.30, 0.00, 0.10, 0.20, 0.00),
    "偏股混合基金":   (0.45, 0.30, 0.00, 0.10, 0.15, 0.00),
    "偏债混合基金":   (0.25, 0.40, 0.00, 0.10, 0.25, 0.00),
    "平衡混合基金":   (0.35, 0.35, 0.00, 0.10, 0.20, 0.00),
    "普通股票基金":   (0.50, 0.25, 0.00, 0.10, 0.15, 0.00),
    "指数增强基金":   (0.40, 0.30, 0.00, 0.10, 0.20, 0.00),
    "FOF基金":       (0.30, 0.40, 0.00, 0.15, 0.15, 0.00),
    "QDII主动基金":  (0.35, 0.30, 0.00, 0.15, 0.20, 0.00),
    "货币基金":      (0.20, 0.20, 0.00, 0.40, 0.20, 0.00),
    "主动股混基金":  (0.40, 0.30, 0.00, 0.10, 0.20, 0.00),
}

DIM_NAMES = ["return", "risk", "liquidity", "cost", "stability", "tracking"]

def get_weights_v4(category: str) -> List[float]:
    w = WEIGHT_MATRIX_V4.get(category, (0.30, 0.25, 0.15, 0.10, 0.10, 0.10))
    return list(w)

# =============================================================================
# 流动性硬过滤阈值 (万元)
# =============================================================================
LIQUIDITY_THRESHOLD: Dict[str, float] = {
    "REITs": 10.0, "货币ETF": 5.0, "短融ETF": 50.0,
    "商品黄金ETF": 50.0, "商品白银ETF": 50.0, "商品豆粕ETF": 50.0,
    "30年国债ETF": 50.0, "科创债ETF": 50.0,
    "可转债ETF": 100.0, "城投债ETF": 50.0, "地方债ETF": 50.0,
}
DEFAULT_THRESHOLD = 100.0

def get_liquidity_threshold(category: str) -> float:
    return LIQUIDITY_THRESHOLD.get(category, DEFAULT_THRESHOLD)

# 同质化品类 (跟踪同一指数或高度同质)
HOMOGENEOUS_FIXED = {
    "国债ETF", "政金债ETF", "国开债ETF", "信用债ETF",
    "公司债ETF", "科创债ETF", "货币ETF", "短融ETF",
    "城投债ETF", "地方债ETF",
    "A50ETF", "A500ETF", "沪深300ETF", "中证500ETF",
    "中证1000ETF", "中证2000ETF", "上证50ETF",
}

# =============================================================================
# 数据加载
# =============================================================================
def load_data():
    """加载所有数据，返回 (ach_data, fee_map, name_map, date_map, spot_map, etf_codes)."""
    # 雪球业绩
    ach_data = pd.read_parquet(ACH_DATA)

    # ETF 费率
    fee_df = pd.read_parquet(FEE_DATA)
    fee_map: Dict[str, float] = {}
    for _, r in fee_df.iterrows():
        c = normalize_code(r["fund_code"])
        fee_map[c] = (safe_float(r.get("management_fee"), 0.5) +
                       safe_float(r.get("custodian_fee"), 0.1))

    # ETF 列表 (用于确定是否 ETF + 上市日期)
    etf_df = pd.read_parquet(ETF_LIST)
    name_map: Dict[str, str] = {}
    date_map: Dict[str, Optional[date]] = {}
    etf_codes: set = set()
    for _, r in etf_df.iterrows():
        c = normalize_code(r["etf_code"])
        etf_codes.add(c)
        name_map[c] = r["name"]
        if pd.notna(r.get("listing_date")):
            try:
                date_map[c] = pd.to_datetime(r["listing_date"]).date()
            except Exception:
                pass

    # 基金列表 (提供非ETF基金名称)
    fund_list_files = sorted(glob.glob(os.path.join(FUND_LIST_DIR, "*.parquet")))
    if fund_list_files:
        fund_df = pd.read_parquet(fund_list_files[0])
        for _, r in fund_df.iterrows():
            c = normalize_code(r["fund_code"])
            name_map.setdefault(c, r["name"])

    # Spot (流动性)
    spot_df = pd.read_parquet(SPOT_DATA)
    spot_map: Dict[str, Dict[str, float]] = {}
    for _, r in spot_df.iterrows():
        c = normalize_code(r["代码"])
        adv = safe_float(r.get("成交额"), 0)  # 成交额（元）
        if adv is not None:
            adv_wan = adv / 10000  # 转成万元
        else:
            adv_wan = 0
        spot_map[c] = {
            "adv_wan": adv_wan,
            "fund_size": safe_float(r.get("总市值"), 0) or 0,
        }

    return ach_data, fee_map, name_map, date_map, spot_map, etf_codes

# =============================================================================
# 分类函数
# =============================================================================
def classify_fund_v4(name: str, is_etf: bool) -> str:
    """按名称 + 是否 ETF 双重判定."""
    if is_etf:
        for cat, keywords, excludes in CATEGORY_RULES_V4:
            if not keywords:
                continue
            if any(ex in name for ex in excludes):
                continue
            if any(kw in name for kw in keywords):
                return cat
        return "其他ETF"
    # 主动基金
    for cat, keywords in ACTIVE_FUND_RULES:
        if any(kw in name for kw in keywords):
            return cat
    return ACTIVE_DEFAULT

def get_broad_category(cat: str) -> str:
    return BROAD_CATEGORY.get(cat, "其他")

# =============================================================================
# 预测倾斜的收益加权 (V4 核心改进)
# =============================================================================
# V4 的加权收益更重视近期:
#   近1月 → 0.25, 近3月 → 0.25, 近6月 → 0.20,
#   今年以来 → 0.15, 近1年 → 0.10, 年度2025 → 0.05
# 这不像 V3 那么依赖历史年度 (2024/2023).
def compute_weighted_return_v4(ach_df: pd.DataFrame, periods_available: Dict[str, float]) -> Tuple[float, float, Dict[str, float]]:
    """预测倾斜的加权收益 + 趋势强度.

    Returns:
        (weighted_return, trend_strength, period_values)
    """
    period_values: Dict[str, float] = {}

    for _, r in ach_df.iterrows():
        period = str(r.get("周期", ""))
        ret = safe_float(r.get("本产品区间收益"), None)
        if ret is not None and not (isinstance(ret, float) and math.isnan(ret)):
            period_values[period] = ret

    if not period_values:
        return 0.0, 0.0, {}

    # V4 预测倾斜权重: 近期 > 历史
    PREDICTIVE_WEIGHTS = {
        "近1月": 0.25,
        "近3月": 0.25,
        "近6月": 0.20,
        "今年以来": 0.15,
        "近1年": 0.10,
        "2025": 0.05,
        "2024": 0.00,
        "2023": 0.00,
    }

    total_w = 0.0
    weighted_sum = 0.0
    for period, w in PREDICTIVE_WEIGHTS.items():
        if period in period_values:
            weighted_sum += period_values[period] * w
            total_w += w

    # Fallback: 如果近期数据不足, 使用所有可用周期平均
    if total_w < 0.3:
        weighted_sum = sum(period_values.values())
        total_w = len(period_values)
        weighted_return = weighted_sum / total_w if total_w > 0 else 0.0
    else:
        weighted_return = weighted_sum / total_w

    # 趋势强度: 近1月 > 近3月 > 这个判断
    trend = 0.0
    if "近1月" in period_values and "近3月" in period_values:
        m1 = period_values["近1月"]
        m3 = period_values["近3月"]
        # 如果近1月比近3月平均月收益高 => 上升趋势
        if abs(m3) > 0.01:
            trend = (m1 - m3 / 3) / max(abs(m3 / 3), 0.01)
            trend = max(min(trend, 3.0), -3.0)  # 截断在 [-3, 3]
    elif "近1月" in period_values and "近6月" in period_values:
        m1 = period_values["近1月"]
        m6 = period_values["近6月"]
        if abs(m6) > 0.01:
            trend = (m1 - m6 / 6) / max(abs(m6 / 6), 0.01)
            trend = max(min(trend, 3.0), -3.0)

    return round(weighted_return, 2), trend, period_values

# =============================================================================
# Daily hist 风险指标
# =============================================================================
def build_daily_stats(code: str, daily_dir: str) -> Optional[Dict[str, float]]:
    """用 close 日间差分计算收益率 (etf_hist 没有 pre_close 列)."""
    rows: List[Tuple[str, float]] = []
    for date_dir in sorted(glob.glob(os.path.join(daily_dir, "date=*"))):
        try:
            df = pd.read_parquet(date_dir)
            r = df[df["etf_code"].astype(str).str[:6] == code]
            if r.empty:
                continue
            row = r.iloc[0]
            close = safe_float(row.get("close"))
            if close and close > 0:
                d = os.path.basename(date_dir).replace("date=", "")
                rows.append((d, close))
        except Exception:
            continue

    if len(rows) < 5:
        return None

    # 按日期排序后计算日间收益率
    rows.sort(key=lambda x: x[0])
    prices = np.array([r[1] for r in rows])
    returns = (prices[1:] / prices[:-1] - 1) * 100

    vol = float(np.std(returns, ddof=1)) * np.sqrt(252)
    cum_ret = float(np.prod(1 + returns / 100) - 1) * 100
    # 最大回撤 (基于价格序列)
    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        peak = max(peak, p)
        dd = (p - peak) / peak
        max_dd = min(max_dd, dd)
    max_dd_pct = max_dd * 100
    calmar = cum_ret / abs(max_dd_pct) if abs(max_dd_pct) > 0.01 else 0.0

    return {
        "vol_ann": round(vol, 2),
        "max_dd": round(max_dd_pct, 2),
        "calmar": round(calmar, 2),
        "cum_ret": round(cum_ret, 2),
        "n_daily": len(rows),
    }

# =============================================================================
# 品类内评分 (V4 预测倾斜版)
# =============================================================================
def evaluate_category_v4(items: List[dict], category: str,
                         fee_map: Dict[str, float],
                         spot_map: Dict[str, Dict[str, float]]) -> List[dict]:
    """对品类内基金进行评分."""
    n = len(items)
    if n == 0:
        return []

    # 1. 提取收益数据
    ret_list: List[float] = []
    trend_list: List[float] = []
    period_data_list: List[Dict[str, float]] = []
    for item in items:
        wr, trend, pv = compute_weighted_return_v4(item["ach_df"], {})
        ret_list.append(wr)
        trend_list.append(trend)
        period_data_list.append(pv)

    ret_arr = np.array(ret_list)
    trend_arr = np.array(trend_list)

    # 2. CV (同质化判断)
    ret_cv = float(np.std(ret_arr, ddof=1) / max(abs(np.mean(ret_arr)), 0.001)) if n > 1 else 0.5
    is_homo = category in HOMOGENEOUS_FIXED or ret_cv < 0.3

    # 3. 费率数据
    fee_list: List[float] = []
    for item in items:
        f = fee_map.get(item["code"])
        if f is None:
            f = 0.50 if not item["is_etf"] else 0.20
        fee_list.append(f)
    fee_arr = np.array(fee_list)

    # 4. 流动性 (成交额)
    adv_list: List[float] = []
    for item in items:
        s = spot_map.get(item["code"], {})
        adv_list.append(s.get("adv_wan", 0))
    adv_arr = np.array(adv_list)

    # 5. Daily hist 风险
    vol_list: List[float] = []
    mdd_list: List[float] = []
    calmar_list: List[float] = []
    n_daily_list: List[int] = []
    for item in items:
        ds = item.get("daily_stats")
        if ds:
            vol_list.append(ds["vol_ann"])
            mdd_list.append(ds["max_dd"])
            calmar_list.append(ds["calmar"])
            n_daily_list.append(ds["n_daily"])
        else:
            vol_list.append(np.nan)
            mdd_list.append(np.nan)
            calmar_list.append(np.nan)
            n_daily_list.append(0)
    vol_arr = np.array(vol_list)
    mdd_arr = np.array(mdd_list)
    calmar_arr = np.array(calmar_list)

    # 6. 稳定性 (雪球周期完整性)
    stability_list: List[float] = []
    for pv in period_data_list:
        n_periods = len(pv)
        # 可用周期越多越稳定
        s = min(100, n_periods * 10)
        stability_list.append(s)
    stability_arr = np.array(stability_list)

    # ── 维度评分 ──
    # 收益分: 同质化用 z-score, 异质化用百分位
    if is_homo and n >= 3:
        mean_ret = np.mean(ret_arr)
        std_ret = np.std(ret_arr, ddof=1) + 1e-6
        z_scores = (ret_arr - mean_ret) / std_ret
        raw_return_scores = 50 + z_scores * 15
        raw_return_scores = np.clip(raw_return_scores, 0, 100)
    else:
        # 百分位 (百分位越高表示收益越高)
        sorted_idx = np.argsort(ret_arr)
        ranks = np.zeros(n)
        for i, si in enumerate(sorted_idx):
            ranks[si] = i + 1
        raw_return_scores = (ranks - 1) / max(n - 1, 1) * 100

    # V4: 叠加趋势强度修正 (动量加分)
    trend_bonus = np.clip(trend_arr * 5, -15, 15)
    return_scores = np.clip(raw_return_scores + trend_bonus, 0, 100)

    # 风险分 (负向: 低波动+低回撤 得高分)
    risk_scores = np.full(n, 50.0)
    has_vol = ~np.isnan(vol_arr) & (np.array(n_daily_list) >= 5)
    if has_vol.any():
        # 用 vol + max_dd 综合
        for i in range(n):
            if has_vol[i]:
                vol_raw = vol_arr[i]
                mdd_raw = abs(mdd_arr[i])
                # vol 越低越好: 线性映射 vol 0~50 → 100~0
                vol_score = max(0, 100 - vol_raw * 2)
                # mdd 越低越好
                mdd_score = max(0, 100 - mdd_raw * 2.5)
                risk_scores[i] = vol_score * 0.5 + mdd_score * 0.5
    else:
        # Fallback: 用雪球 max_dd
        for i, item in enumerate(items):
            ach = item["ach_df"]
            dd_vals = ach[pd.to_numeric(ach["本产品最大回撤"], errors="coerce").notna()]["本产品最大回撤"]
            if not dd_vals.empty:
                avg_dd = float(pd.to_numeric(dd_vals, errors="coerce").mean())
                risk_scores[i] = max(0, 100 - abs(avg_dd) * 3)
    risk_scores = np.clip(risk_scores, 0, 100)

    # 成本分
    if n >= 3 and np.std(fee_arr, ddof=1) > 0.01:
        # 标准化成本
        mean_fee = np.mean(fee_arr)
        std_fee = np.std(fee_arr, ddof=1) + 1e-6
        z_fee = (mean_fee - fee_arr) / std_fee  # 负的z-score意味着低成本高得分
        raw_cost_scores = 50 + z_fee * 15
        cost_scores = np.clip(raw_cost_scores, 0, 100)
        # 同质化品类: 成本分降权 (V4 改进)
        if is_homo:
            cost_scores = 50 + (cost_scores - 50) * 0.3  # 压缩到 50±15
    else:
        # 线性映射: 费率 0.1% → 100, 1.0% → 0
        cost_scores = np.clip(100 - (fee_arr - 0.1) / 0.9 * 100, 0, 100)
        if is_homo:
            cost_scores = 50 + (cost_scores - 50) * 0.3
    cost_scores = np.clip(cost_scores, 0, 100)

    # 流动性分
    liq_scores = np.full(n, 0.0)
    threshold = get_liquidity_threshold(category)
    for i in range(n):
        if adv_arr[i] >= threshold:
            # 线性映射: 门槛值 → 50, 5000万 → 100
            liq_scores[i] = min(100, 50 + (adv_arr[i] - threshold) / (5000 - threshold) * 50)
        else:
            liq_scores[i] = max(0, adv_arr[i] / threshold * 30)  # 低流动性但仍给低分
    liq_scores = np.clip(liq_scores, 0, 100)

    # 稳定性分
    stability_scores = np.clip(stability_arr, 0, 100)

    # 跟踪质量 (ETF特有, 简化版: 用可用周期数)
    tracking_scores = np.full(n, 50.0)
    for i, item in enumerate(items):
        if item["is_etf"]:
            tracking_scores[i] = min(100, n_daily_list[i] * 2)
        else:
            tracking_scores[i] = 50  # 主动基金中性

    # ── 加权总分 ──
    weights = get_weights_v4(category)
    total_scores = np.zeros(n)
    for i in range(n):
        ds = {
            "return": round(return_scores[i], 1),
            "risk": round(risk_scores[i], 1),
            "liquidity": round(liq_scores[i], 1),
            "cost": round(cost_scores[i], 1),
            "stability": round(stability_scores[i], 1),
            "tracking": round(tracking_scores[i], 1),
        }
        total_scores[i] = sum(ds[d] * w for d, w in zip(DIM_NAMES, weights))

    # ── 品类内排名 ──
    sorted_idx = np.argsort(-total_scores)

    # ── 基准超额 ──
    benchmark_name = BENCHMARK_MAP.get(category, THEME_DEFAULT_BENCHMARK)[1]
    # 品类内收益中位数作为基准替代
    bench_ret = np.median(ret_arr) if n >= 3 else 0.0

    # ── 置信度 ──
    max_confidence = 85
    for i in range(n):
        if n_daily_list[i] > 20:
            max_confidence = 85
        elif n_daily_list[i] > 10:
            max_confidence = 70
        elif n_daily_list[i] > 5:
            max_confidence = 60
        elif n_daily_list[i] > 0:
            max_confidence = 50
        else:
            max_confidence = 40
        # 主动基金没有 daily 数据, 用雪球周期数
        if not items[i]["is_etf"] and n_daily_list[i] < 5:
            n_xq = len(period_data_list[i])
            max_confidence = min(70, n_xq * 5 + 20)

        # 如果 adv 为 0 且是 ETF, 降低置信度 (可能不在 spot 中)
        if items[i]["is_etf"] and adv_arr[i] < 1:
            max_confidence = min(max_confidence, 30)

    # 构建结果
    results = []
    for rank, idx in enumerate(sorted_idx, 1):
        item = items[idx]
        wr = ret_arr[idx]
        excess = wr - bench_ret
        ds = {
            "return": round(return_scores[idx], 1),
            "risk": round(risk_scores[idx], 1),
            "liquidity": round(liq_scores[idx], 1),
            "cost": round(cost_scores[idx], 1),
            "stability": round(stability_scores[idx], 1),
            "tracking": round(tracking_scores[idx], 1),
        }
        daily_s = item.get("daily_stats") or {}
        # 置信度
        conf = 85
        nd = daily_s.get("n_daily", 0) if daily_s else 0
        if nd > 20:
            conf = 85
        elif nd > 10:
            conf = 70
        elif nd > 5:
            conf = 60
        elif nd > 0:
            conf = 50
        else:
            conf = 40
        if not item["is_etf"] and nd < 5:
            conf = min(70, len(period_data_list[idx]) * 5 + 20)
        if adv_arr[idx] < 1 and item["is_etf"]:
            conf = min(conf, 30)

        # 异常检测
        anomaly = ""
        median_ret = np.median(ret_arr) if n >= 3 else 0
        if wr < median_ret and ds["cost"] > 60 and n >= 5:
            anomaly = "成本虚高"
        elif wr > median_ret * 1.5 and total_scores[idx] < np.median(total_scores) * 0.8:
            anomaly = "被低估"
        elif fee_arr[idx] > 0.8 and wr < median_ret:
            anomaly = "高成本拖累"

        results.append({
            "code": item["code"],
            "name": item["name"],
            "category": category,
            "broad_category": get_broad_category(category),
            "is_etf": item["is_etf"],
            "category_rank": rank,
            "total_score": round(float(total_scores[idx]), 1),
            "dim_scores": ds,
            "weighted_return": round(float(wr), 2),
            "excess_return": round(float(excess), 2),
            "benchmark": benchmark_name,
            "trend_strength": round(float(trend_arr[idx]), 2),
            "max_dd": daily_s.get("max_dd") if daily_s else None,
            "vol_ann": daily_s.get("vol_ann") if daily_s else None,
            "calmar": daily_s.get("calmar") if daily_s else None,
            "n_daily": nd,
            "total_fee": round(float(fee_arr[idx]), 2),
            "adv_wan": round(float(adv_arr[idx]), 0),
            "confidence": conf,
            "cv_category": round(float(ret_cv), 2),
            "homogeneous": is_homo,
            "anomaly_flag": anomaly,
            "periods": period_data_list[idx],
        })
    return results

# =============================================================================
# 标签 + 可解释原因 (V4 核心: 告诉用户为什么排在前)
# =============================================================================
def assign_tags_v4(r: dict) -> List[str]:
    tags: List[str] = []
    if r.get("category_rank") == 1 and all(v > 50 for v in r["dim_scores"].values()):
        tags.append("品类标杆")
    if r.get("total_fee", 1) < 0.25 and r.get("is_etf"):
        tags.append("低成本")
    if r.get("confidence", 100) < 50:
        tags.append("数据不足")
    if r.get("category_rank") and r["category_rank"] <= 3 and r.get("total_score", 0) >= 50:
        tags.append("同类前三")
    if r.get("max_dd") is not None and abs(r["max_dd"]) < 2 and (r.get("weighted_return") or 0) > 0:
        tags.append("稳健型")
    if r.get("trend_strength") and r["trend_strength"] > 1.0:
        tags.append("动量上升")
    if r.get("trend_strength") and r["trend_strength"] < -1.0:
        tags.append("动量下降")
    if r.get("adv_wan") and r["adv_wan"] > 1000:
        tags.append("高流动性")
    if r.get("excess_return") and r["excess_return"] > 2:
        tags.append("超额显著")
    if r.get("anomaly_flag"):
        tags.append("⚠" + r["anomaly_flag"])
    return tags

# V4 核心: 生成可解释原因
EXPLANATION_TEMPLATES = {
    "收益突出": "近期（近1月/近3月）收益在品类内领先",
    "收益稳健": "多周期收益稳定, 不依赖单一爆发期",
    "动量上升": "近1月收益加速, 短期趋势向上",
    "低成本": "管理费+托管费合计 {fee}%, 处于品类最低水平",
    "高流动性": "日均成交额 {adv}万, 交易摩擦小",
    "风险控制": "年化波动率 {vol}%, 最大回撤 {mdd}%, 低于品类均值",
    "稳健型": "最大回撤 <2%, 收益为正, 持有体验好",
    "同类前三": "多维度综合评分在品类内排名前三",
    "品类标杆": "收益/风险/成本/流动性等维度均 >50 分, 全面领先",
    "超额显著": "相对品类中位超额 {excess}%",
    "数据不足": "日行情数据不足 {nd} 个交易日, 评分参考性有限",
}

def generate_reason_str(r: dict) -> str:
    """生成用户可读的 '排在前原因' 字符串."""
    reasons: List[str] = []
    ds = r["dim_scores"]
    wr = r.get("weighted_return", 0)
    adv = r.get("adv_wan", 0)
    vol = r.get("vol_ann")
    mdd = r.get("max_dd")
    nd = r.get("n_daily", 0)
    fee = r.get("total_fee", 0.5)
    excess = r.get("excess_return", 0)
    trend = r.get("trend_strength", 0)

    # 收益相关
    if ds["return"] > 70:
        if trend > 1.0:
            reasons.append("📈收益领先+动量上升")
        elif excess > 2:
            reasons.append("📈收益领先(品类超额+{:.1f}%)".format(excess))
        else:
            reasons.append("📈收益领先(品类前{:.0f}%)".format(100 - ds["return"]))
    elif ds["return"] < 30:
        reasons.append("📉收益靠后")

    # 风险
    if vol is not None and not np.isnan(vol):
        if vol < 15:
            reasons.append("🛡️低波动({:.0f}%)".format(vol))
    if mdd is not None and not np.isnan(mdd):
        if abs(mdd) < 5:
            reasons.append("🛡️回撤小({:.1f}%)".format(mdd))

    # 成本
    if ds["cost"] > 70:
        reasons.append("💰费率低({:.2f}%)".format(fee))
    elif ds["cost"] < 30:
        reasons.append("💸费率高({:.2f}%)".format(fee))

    # 流动性
    if adv > 3000:
        reasons.append("⚡极高流动性(日均{:.0f}万)".format(adv))
    elif adv > 500:
        reasons.append("💧流动性好({:.0f}万)".format(adv))
    elif adv < 50 and r["is_etf"]:
        reasons.append("⚠️流动性差({:.0f}万)".format(adv))

    # 稳定性
    if ds["stability"] > 60:
        reasons.append("📊业绩稳定(多周期覆盖)")
    elif ds["stability"] < 30:
        reasons.append("⚠️数据较少")

    # 数据充分性
    if nd < 20 and r["is_etf"]:
        reasons.append("🔄日行情仅{}天".format(nd))

    if not reasons:
        reasons.append("⚖️综合评分品类中等")

    return " | ".join(reasons)

# =============================================================================
# 报告生成
# =============================================================================
def generate_report_v4(all_results: List[dict]) -> str:
    by_cat: Dict[str, List[dict]] = {}
    for r in all_results:
        by_cat.setdefault(r["category"], []).append(r)

    lines = [
        "# ETF/基金综合评价报告 V4 — 预测视角 + 精细分类",
        "",
        "> **方法**: V4 预测倾斜评分 (近期动量权重>历史), 同质化用 z-score, 异质化用百分位",
        "> **数据**: 雪球 13 周期业绩 + 39 日 daily hist + 费率 + Spot(流动性) + ETF 列表",
        "> **维度**: 收益(近期倾斜) | 风险(优先 daily hist) | 成本 | 流动性 | 稳定性 | 跟踪质量",
        "> **预测**: 收益权重向近1月/近3月倾斜, 叠加趋势强度(动量)修正",
        "",
        "## 一、全市场总览 (13 大类)",
        "",
        "| 大类 | 子类数 | 基金数 | 平均分 | Top1 品种 | 收益% | 超额% | 排在前原因 |",
        "|------|--------|--------|--------|-----------|-------|-------|-----------|",
    ]
    # 大类聚合
    broad: Dict[str, List[dict]] = {}
    for r in all_results:
        b = r["broad_category"]
        broad.setdefault(b, []).append(r)
    for b, items in sorted(broad.items(), key=lambda x: -len(x[1])):
        n_sub = len({r["category"] for r in items})
        avg = float(np.mean([r["total_score"] for r in items]))
        top1 = max(items, key=lambda r: r["total_score"])
        ret = top1["weighted_return"] or 0
        exc = top1.get("excess_return", 0) or 0
        reason = generate_reason_str(top1).replace("|", "/")
        lines.append(f"| {b} | {n_sub} | {len(items)} | {avg:.0f} | "
                     f"{top1['code']} {top1['name'][:16]} | {ret:.1f} | {exc:+.1f} | "
                     f"{reason[:60]} |")

    lines.append("")
    lines.append("## 二、品类内详细排名 (含预测视角 & 原因)")
    lines.append("")

    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        is_homo = items[0]["homogeneous"]
        cv = items[0]["cv_category"]
        bench = items[0].get("benchmark", "无")
        note = "同质化(z-score)+成本降权" if is_homo else "异质化(百分位)"
        lines.append(f"### {cat} ({len(items)}只, CV={cv:.2f}, 基准:{bench})")
        lines.append(f"> {note} | 预测倾斜: 近期动量权重>历史")
        lines.append("")
        hdr = "| 排名 | 代码 | 名称 | 类型 | 总分 | 收益分 | 风险 | 成本 | 收益% | 超额% | 动量 | ADV万| 排在前原因 |"
        lines.append(hdr)
        lines.append("|" + "|".join(["-" * 6] * 14) + "|")
        for r in items[:20]:
            ds = r["dim_scores"]
            tags = ",".join(assign_tags_v4(r))
            ret_s = f"{r['weighted_return']:.1f}" if r["weighted_return"] is not None else "-"
            exc_s = f"{r['excess_return']:+.2f}" if r["excess_return"] is not None else "-"
            trend_s = f"{r['trend_strength']:+.1f}" if r.get("trend_strength") else "-"
            kind = "E" if r["is_etf"] else "F"
            reason = generate_reason_str(r)
            lines.append(
                f"| {r['category_rank']} | {r['code']} | {r['name'][:18]} | {kind} | "
                f"**{r['total_score']:.0f}** | {ds['return']:.0f} | {ds['risk']:.0f} | "
                f"{ds['cost']:.0f} | {ret_s} | {exc_s} | {trend_s} | "
                f"{r['adv_wan']:.0f} | {reason} |"
            )
        if len(items) > 20:
            lines.append(f"| ... | (共{len(items)}只) | | | | | | | | | | | |")
        lines.append("")

    # 异常清单
    anomalies = [r for r in all_results if r.get("anomaly_flag")]
    if anomalies:
        lines.append("## 三、评分异常清单")
        lines.append("")
        lines.append("| 代码 | 名称 | 类别 | 异常 | 总分 | 收益% | 成本分 |")
        lines.append("|" + "|".join(["-" * 6] * 7) + "|")
        for r in anomalies[:30]:
            lines.append(
                f"| {r['code']} | {r['name'][:20]} | {r['category']} | "
                f"**{r['anomaly_flag']}** | {r['total_score']:.0f} | "
                f"{r['weighted_return']:.1f} | {r['dim_scores']['cost']:.0f} |"
            )
        lines.append("")

    return "\n".join(lines)

# =============================================================================
# 主流程
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--sample", action="store_true", help="采样测试模式（只评估前200只）")
    args = parser.parse_args()

    print(">> 加载数据...")
    ach_data, fee_map, name_map, date_map, spot_map, etf_codes = load_data()
    print(f"   雪球基金: {ach_data['fund_code'].nunique()}, ETF 列表: {len(etf_codes)}")

    print(">> 预计算 daily hist 风险指标...")
    daily_cache: Dict[str, dict] = {}
    daily_files = sorted(glob.glob(os.path.join(DAILY_DIR, "date=*")))
    all_daily_codes: set = set()
    for f in daily_files:
        try:
            df = pd.read_parquet(f, columns=["etf_code"])
            all_daily_codes.update(df["etf_code"].astype(str).str[:6].str.zfill(6).tolist())
        except Exception:
            continue
    ach_codes = set(ach_data["fund_code"].astype(str).str.zfill(6).tolist())
    target_codes = ach_codes & (etf_codes | all_daily_codes)
    for i, code in enumerate(sorted(target_codes)):
        if code in etf_codes:
            s = build_daily_stats(code, DAILY_DIR)
            if s:
                daily_cache[code] = s
        if (i + 1) % 200 == 0:
            print(f"   {i+1}/{len(target_codes)}")
    print(f"   daily hist 命中: {len(daily_cache)} / {len(target_codes)}")

    # 分组
    print(">> 分类 (V4 精细规则)...")
    groups: Dict[str, List[dict]] = {}
    all_codes = ach_data["fund_code"].unique()
    if args.sample:
        all_codes = all_codes[:200]
    for code in all_codes:
        fund_ach = ach_data[ach_data["fund_code"] == code]
        c = normalize_code(code)
        name = name_map.get(c, c)
        is_etf = c in etf_codes
        cat = classify_fund_v4(name, is_etf)
        groups.setdefault(cat, []).append({
            "code": c, "name": name, "ach_df": fund_ach,
            "listing_date": date_map.get(c),
            "is_etf": is_etf,
            "daily_stats": daily_cache.get(c),
        })

    print(f"   分类: {len(groups)} 个细分类别")
    print(f"   覆盖基金总数: {sum(len(v) for v in groups.values())}")

    # 打印分类分布
    for cat, items in sorted(groups.items(), key=lambda x: -len(x[1])):
        bc = get_broad_category(cat)
        print(f"   {bc:>10s} > {cat}: {len(items)}只")

    # 评估
    print(">> 评估 (V4 预测倾斜评分)...")
    all_results: List[dict] = []
    for cat, items in groups.items():
        if args.category and cat != args.category:
            continue
        results = evaluate_category_v4(items, cat, fee_map, spot_map)
        for r in results:
            r["tags"] = assign_tags_v4(r)
        all_results.extend(results)

    # 输出
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    df_out = pd.DataFrame([{
        "code": r["code"], "name": r["name"], "category": r["category"],
        "broad_category": r["broad_category"], "is_etf": r["is_etf"],
        "category_rank": r["category_rank"], "total_score": r["total_score"],
        "benchmark": r.get("benchmark", ""),
        "dim_return": r["dim_scores"]["return"],
        "dim_risk": r["dim_scores"]["risk"],
        "dim_liquidity": r["dim_scores"]["liquidity"],
        "dim_cost": r["dim_scores"]["cost"],
        "dim_stability": r["dim_scores"]["stability"],
        "dim_tracking": r["dim_scores"]["tracking"],
        "weighted_return": r["weighted_return"],
        "excess_return": r["excess_return"],
        "trend_strength": r.get("trend_strength", 0),
        "max_dd": r["max_dd"],
        "vol_ann": r["vol_ann"],
        "calmar": r["calmar"],
        "n_daily": r["n_daily"],
        "total_fee": r["total_fee"],
        "adv_wan": r["adv_wan"],
        "confidence": r["confidence"],
        "cv_category": r["cv_category"],
        "homogeneous": r["homogeneous"],
        "anomaly_flag": r["anomaly_flag"],
        "reason": generate_reason_str(r),
        "tags": ",".join(r.get("tags", [])),
    } for r in all_results])
    df_out.to_csv(os.path.join(OUTPUT_DIR, f"framework_eval_v4_{ts}.csv"), index=False)
    df_out.to_parquet(os.path.join(OUTPUT_DIR, f"framework_eval_v4_{ts}.parquet"), index=False)
    print(f"   CSV/Parquet -> framework_eval_v4_{ts}")

    report = generate_report_v4(all_results)
    with open(os.path.join(OUTPUT_DIR, f"framework_eval_v4_report_{ts}.md"), "w") as f:
        f.write(report)
    print(f"   报告 -> framework_eval_v4_report_{ts}.md")

    print(">> 完成")
    print(f"   总评估: {len(all_results)} 只")
    print(f"   细分类别: {len(groups)}")
    anomalies = [r for r in all_results if r.get("anomaly_flag")]
    print(f"   异常: {len(anomalies)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
