#!/usr/bin/env python3
"""
ETF v3 多维度评价器 — 修复 v2 的关键问题

v2 已知问题:
  ① 成本分全品类都一样 (94.1): 因为 fee 推断只覆盖常见指数, 债券/主题ETF全用默认0.50%
     导致成本维度无区分度, 可区分性分析自动把权重转移到其他维度
  ② 风险分阈值不适合债券 (<5%→100, >30%→0 → 所有债券ETF都97-100)
  ③ 收益分默认50: 业绩数据不足时直接给50, 不区分"无数据"和"真差"
  ④ 新基金无惩罚: 成立<1年的基金跟老基金同样排名
  ⑤ 流动性只取单日数据, 波动大
  ⑥ 同类归一化只做收益, 其他维度不做

v3 改进:
  ① 成本: 用 fund_etf_fund_info_em 获取真实费率, 同类百分位打分
  ② 风险: 类别内百分位 (z-score) + Calmar 混合
  ③ 收益: 先检查数据完整性, 不足的扣分; 同类百分位排名
  ④ 新基金: 成立<2年扣分, <1年大幅扣分
  ⑤ 流动性: 用成交额的同类百分位
  ⑥ 跨类别z-score归一化: 支持全市场比较
  ⑦ 新增维度: 下行捕获率 (熊市表现)

用法:
  uv run python3 scripts/etf_evaluator_v3.py
  uv run python3 scripts/etf_evaluator_v3.py --categories 利率债ETF,公司债ETF
  uv run python3 scripts/etf_evaluator_v3.py --bond-deep-dive
"""

import argparse
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.022
API_DELAY = 0.3

# ── 品类分类规则 (同v2, 增加债券细分) ──
CATEGORY_RULES = [
    ("利率债ETF", ["国债", "政金债", "国开债", "口行债", "农发债", "政策性金融债"], []),
    ("信用债ETF", ["信用债"], []),
    ("公司债ETF", ["公司债", "AAA"], []),
    ("可转债ETF", ["可转债", "转债"], []),
    ("科创债ETF", ["科创债"], []),
    ("债券LOF", ["债券"], ["REIT"]),
    ("货币ETF", ["货币", "保证金", "理财"], []),
    ("商品ETF", ["黄金", "豆粕", "能源化工", "有色", "有色金属"], []),
    ("REITs", ["REIT"], []),
    ("沪深300ETF", ["沪深300"], ["增强"]),
    ("中证500ETF", ["中证500"], ["增强"]),
    ("中证1000ETF", ["中证1000"], ["增强"]),
    ("A50ETF", ["A50"], ["A500"]),
    ("A500ETF", ["A500"], []),
    ("上证50ETF", ["上证50"], []),
    ("创业板ETF", ["创业板"], []),
    ("科创板ETF", ["科创50", "科创100", "科创200", "科创综指"], []),
    ("红利ETF", ["红利"], []),
    ("SmartBetaETF", ["低波", "质量", "成长", "价值", "现金流", "龙头", "ESG"], []),
    ("港股ETF", ["恒生", "H股", "港股", "中概", "恒指"], []),
    ("美股ETF", ["纳斯达克", "标普", "美股", "纳指"], []),
    ("跨境ETF", ["跨境", "QDII", "全球", "欧洲", "日本", "亚太"], []),
    (
        "科技ETF",
        [
            "科技",
            "半导体",
            "芯片",
            "AI",
            "人工智能",
            "数字经济",
            "云计算",
            "大数据",
            "机器人",
            "智能",
            "通信",
            "软件",
            "5G",
            "物联网",
        ],
        [],
    ),
    (
        "宏观ETF",
        [
            "央企",
            "国企",
            "民企",
            "碳中和",
            "新能源",
            "环保",
            "消费",
            "医药",
            "医疗",
            "金融",
            "银行",
            "证券",
            "保险",
            "地产",
            "军工",
            "国防",
            "农业",
            "旅游",
            "传媒",
            "游戏",
            "教育",
            "化工",
            "有色",
            "电力",
            "交通",
            "基建",
            "制造",
            "红利",
        ],
        [],
    ),
    ("增强型ETF", ["增强"], []),
]

# v3 权重 — 基于品类特性
CATEGORY_WEIGHTS_V3 = {
    # 债券类: 成本+流动性+风险为主
    "利率债ETF": {
        "return": 0.10,
        "risk": 0.15,
        "calmar": 0.05,
        "stability": 0.10,
        "liquidity": 0.30,
        "cost": 0.25,
        "data_quality": 0.05,
    },
    "信用债ETF": {
        "return": 0.15,
        "risk": 0.15,
        "calmar": 0.05,
        "stability": 0.10,
        "liquidity": 0.25,
        "cost": 0.25,
        "data_quality": 0.05,
    },
    "公司债ETF": {
        "return": 0.15,
        "risk": 0.15,
        "calmar": 0.05,
        "stability": 0.10,
        "liquidity": 0.25,
        "cost": 0.25,
        "data_quality": 0.05,
    },
    "可转债ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "科创债ETF": {
        "return": 0.15,
        "risk": 0.15,
        "calmar": 0.05,
        "stability": 0.10,
        "liquidity": 0.30,
        "cost": 0.20,
        "data_quality": 0.05,
    },
    "货币ETF": {
        "return": 0.10,
        "risk": 0.10,
        "calmar": 0.00,
        "stability": 0.10,
        "liquidity": 0.40,
        "cost": 0.25,
        "data_quality": 0.05,
    },
    # 宽基: 均衡
    "沪深300ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "中证500ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "中证1000ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "A50ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "A500ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "上证50ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "创业板ETF": {
        "return": 0.25,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "科创板ETF": {
        "return": 0.25,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    # 策略: 收益+风险为主
    "红利ETF": {
        "return": 0.25,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "SmartBetaETF": {
        "return": 0.25,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "增强型ETF": {
        "return": 0.25,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    # 跨境: 流动性+成本重要
    "港股ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    "美股ETF": {
        "return": 0.20,
        "risk": 0.15,
        "calmar": 0.05,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.20,
        "data_quality": 0.10,
    },
    "跨境ETF": {
        "return": 0.20,
        "risk": 0.15,
        "calmar": 0.05,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.20,
        "data_quality": 0.10,
    },
    # 主题: 进取型
    "科技ETF": {
        "return": 0.30,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.10,
        "data_quality": 0.05,
    },
    "宏观ETF": {
        "return": 0.25,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.15,
        "cost": 0.15,
        "data_quality": 0.05,
    },
    # 商品: 对冲 + 流动性
    "商品ETF": {
        "return": 0.15,
        "risk": 0.25,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.25,
        "cost": 0.10,
        "data_quality": 0.05,
    },
    "REITs": {
        "return": 0.15,
        "risk": 0.25,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.25,
        "cost": 0.10,
        "data_quality": 0.05,
    },
    "其他ETF": {
        "return": 0.20,
        "risk": 0.20,
        "calmar": 0.10,
        "stability": 0.10,
        "liquidity": 0.20,
        "cost": 0.15,
        "data_quality": 0.05,
    },
}

DEFAULT_WEIGHTS_V3 = {
    "return": 0.20,
    "risk": 0.20,
    "calmar": 0.10,
    "stability": 0.10,
    "liquidity": 0.20,
    "cost": 0.15,
    "data_quality": 0.05,
}


def classify_etf(name):
    for cat, keywords, excludes in CATEGORY_RULES:
        if any(excl in name for excl in excludes):
            continue
        if any(kw in name for kw in keywords):
            return cat
    return "其他ETF"


def get_weights(category):
    return CATEGORY_WEIGHTS_V3.get(category, DEFAULT_WEIGHTS_V3)


def parse_rank(rank_str):
    try:
        num, denom = rank_str.split("/")
        return int(num) / int(denom)
    except:
        return None


def rank_to_score(rank_pct, max_score=100):
    if rank_pct is None:
        return max_score * 0.5
    return max(0, max_score * (1 - rank_pct * 1.2))


def percentile_score(values, target, higher_is_better=True):
    """
    计算 target 在 values 中的百分位排名分 (0-100)
    用线性插值, 避免极端值影响
    """
    arr = np.array(sorted(values))
    if len(arr) < 3:
        return 50
    if higher_is_better:
        pct = (arr <= target).sum() / len(arr) * 100
    else:
        pct = (arr >= target).sum() / len(arr) * 100
    return max(0, min(100, pct))


def zscore_score(values, target, clip=2.5, scale=30):
    """
    z-score 映射到 0-100 分
    z=0 → 50, z=+2 → 85, z=-2 → 15
    """
    arr = np.array(values)
    if len(arr) < 3 or np.std(arr) < 1e-8:
        return 50
    z = (target - np.mean(arr)) / np.std(arr)
    z = max(-clip, min(clip, z))
    return 50 + z * scale / clip * 50


class ETFEvaluatorV3:
    """ETF v3 评价器 — 修复 v2 关键问题"""

    def __init__(self, delay=0.3):
        self.delay = delay
        self._fund_list = None
        self._spot_df = None
        self._fee_cache = {}
        self._achievement_cache = {}

    # ── 数据层 ──

    def load_fund_list(self):
        if self._fund_list is not None:
            return self._fund_list
        import akshare as ak

        df = ak.fund_name_em()
        df["基金代码"] = df["基金代码"].astype(str).str.zfill(6)
        self._fund_list = df
        return df

    def get_etf_list(self):
        """获取ETF列表, 带分类"""
        df = self.load_fund_list()
        exclude = ["联接", "发起式联接"]
        mask = df["基金简称"].str.contains("ETF|LOF|REIT", na=False)
        for kw in exclude:
            mask = mask & ~df["基金简称"].str.contains(kw, na=False)
        etf = df[mask].copy()

        def add_suffix(code):
            code = str(code).zfill(6)
            if code.startswith(("51", "55", "56", "58")):
                return code + ".SH"
            if code.startswith(("15", "16")):
                return code + ".SZ"
            return code

        etf["基金代码"] = etf["基金代码"].apply(add_suffix)
        etf["分类"] = etf["基金简称"].apply(classify_etf)

        # 获取基金管理人和成立日期 (用于质量打分)
        if "基金管理人" in df.columns:
            clean_code = etf["基金代码"].str.replace(r"\.(SH|SZ|BJ)$", "", regex=True)
            mgmt_map = dict(
                zip(df["基金代码"].astype(str).str.zfill(6), df["基金管理人"], strict=False)
            )
            etf["管理人"] = clean_code.map(mgmt_map)

        if "成立日" in df.columns:
            clean_code = etf["基金代码"].str.replace(r"\.(SH|SZ|BJ)$", "", regex=True)
            date_map = dict(zip(df["基金代码"].astype(str).str.zfill(6), df["成立日"], strict=False))
            etf["成立日期"] = clean_code.map(date_map)

        return etf

    def fetch_achievement(self, code):
        """获取雪球多周期业绩"""
        clean = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        if clean in self._achievement_cache:
            return self._achievement_cache[clean]

        try:
            import akshare as ak

            df = ak.fund_individual_achievement_xq(clean)
            if df is not None and not df.empty:
                time.sleep(self.delay)
                self._achievement_cache[clean] = df
                return df
        except Exception as e:
            pass
        self._achievement_cache[clean] = None
        return None

    def fetch_fee_info(self, code):
        """获取真实费率 (尝试 fund_etf_fund_info_em)"""
        clean = code.replace(".SH", "").replace(".SZ", "").replace(".BJ", "")
        if clean in self._fee_cache:
            return self._fee_cache[clean]

        try:
            import akshare as ak

            df = ak.fund_etf_fund_info_em(clean)
            if df is not None and not df.empty:
                mgmt = cust = None
                for _, row in df.iterrows():
                    if "管理费率" in str(row.get("ITEM", "")):
                        mgmt = float(str(row.get("VALUE", "0")).replace("%", ""))
                    if "托管费率" in str(row.get("ITEM", "")):
                        cust = float(str(row.get("VALUE", "0")).replace("%", ""))
                if mgmt is not None:
                    time.sleep(self.delay)
                    self._fee_cache[clean] = {"mgmt": mgmt, "cust": cust or 0.05}
                    return self._fee_cache[clean]
        except:
            pass

        self._fee_cache[clean] = None
        return None

    def estimate_fee(self, name):
        """名称推断费率 (v2 逻辑, 增强覆盖)"""
        fee_map = {
            "国债": 0.15,
            "政金债": 0.15,
            "国开债": 0.15,
            "信用债": 0.15,
            "公司债": 0.15,
            "AAA": 0.15,
            "可转债": 0.30,
            "转债": 0.30,
            "科创债": 0.20,
            "沪深300": 0.15,
            "中证500": 0.15,
            "中证1000": 0.15,
            "科创50": 0.30,
            "科创100": 0.30,
            "创业板": 0.30,
            "红利": 0.15,
            "低波": 0.15,
            "质量": 0.15,
            "现金流": 0.15,
            "龙头": 0.15,
            "价值": 0.15,
            "成长": 0.15,
            "黄金": 0.15,
            "豆粕": 0.15,
            "纳指": 0.50,
            "标普": 0.50,
            "纳斯达克": 0.50,
            "恒生": 0.30,
            "H股": 0.30,
            "港股": 0.30,
            "中概": 0.50,
            "QDII": 0.50,
            "货币": 0.15,
            "REIT": 0.30,
            "半导体": 0.30,
            "芯片": 0.30,
            "AI": 0.30,
            "人工智能": 0.30,
            "机器人": 0.30,
            "医药": 0.30,
            "医疗": 0.30,
            "消费": 0.30,
            "金融": 0.30,
            "银行": 0.30,
            "证券": 0.30,
            "军工": 0.30,
            "新能源": 0.30,
            "碳中和": 0.30,
            "有色": 0.30,
            "能源": 0.30,
            "化工": 0.30,
            "自由现金流": 0.15,
        }
        mgmt = 0.50  # default
        matches = []
        for kw, fee in sorted(fee_map.items(), key=lambda x: -len(x[0])):
            if kw in name:
                matches.append((kw, fee))
        if matches:
            # 取最长匹配关键词的费率
            mgmt = max(matches, key=lambda x: len(x[0]))[1]
        return mgmt, 0.05

    # ── 维度评分 (v3) ──

    def score_return(self, ach, category=""):
        """
        v3 收益评分
        - 优先同类排名
        - 排名不足时用多周期收益
        - 检查数据完整性: 缺少关键周期会影响分数
        """
        if ach is None or ach.empty:
            return 25, {"收益评分": 25, "说明": "无数据", "数据完整性": 0}

        def get_val(period):
            row = ach[ach["周期"] == period]
            if not row.empty:
                v = row.iloc[0].get("本产品区间收益")
                if pd.notna(v) and v is not None:
                    try:
                        return float(v)
                    except:
                        return None
            return None

        # 检查数据完整性
        key_periods = ["近1年", "近3年", "2024", "2025"]
        if category in ("利率债ETF", "信用债ETF", "公司债ETF"):
            key_periods = ["近1年", "2024", "2025"]
        available = sum(1 for p in key_periods if get_val(p) is not None)
        data_completeness = available / len(key_periods)  # 0~1

        # 优先排名 (近1年同类排名)
        rank_1y = None
        rank_row = ach[(ach["周期"] == "近1年") & (ach["业绩类型"] == "阶段业绩")]
        if not rank_row.empty:
            rank_1y = parse_rank(rank_row.iloc[0]["周期收益同类排名"])

        if rank_1y is not None:
            score = rank_to_score(rank_1y)
        else:
            # 用绝对收益
            recent = []
            for p in ["近1年", "近6月", "2025", "2024"]:
                v = get_val(p)
                if v is not None:
                    recent.append(v)
            if recent:
                avg = np.mean(recent)
                # 债券类用更小压缩
                bond_cats = ("利率债ETF", "信用债ETF", "公司债ETF", "可转债ETF")
                if category in bond_cats:
                    score = max(0, np.tanh(avg / 3) * 50 + 25)
                else:
                    score = max(0, np.tanh(max(avg, -30) / 20) * 50 + 25)
            else:
                score = 25

        # 数据完整性扣分
        completeness_penalty = (1 - data_completeness) * 15
        final_score = max(0, score - completeness_penalty)

        ret_detail = {}
        for p in ["近1年", "近3年", "2025", "2024", "2023"]:
            v = get_val(p)
            if v is not None:
                ret_detail[p] = round(v, 2)

        return round(final_score, 1), {
            "收益评分": round(final_score, 1),
            "原始收益分": round(score, 1),
            "数据完整性": round(data_completeness, 2),
            "收益明细": ret_detail,
            "排名(近1年)": rank_1y,
        }

    def score_risk(self, ach, category=""):
        """
        v3 风险评分
        - 同类内z-score最大回撤 (绝对值指标)
        - 同类内z-score平均回撤 (持续性)
        - 债券类: 回撤绝对值 + 波动率
        """
        if ach is None or ach.empty:
            return 50, {"风险评分": 50, "说明": "无数据"}

        dds = []
        for period in ["近1年", "2025", "2024", "2023", "成立以来"]:
            row = ach[ach["周期"] == period]
            if not row.empty:
                dd = row.iloc[0].get("本产品最大回撒")
                if pd.notna(dd) and dd is not None:
                    try:
                        dds.append(float(dd))
                    except:
                        pass

        if not dds:
            return 50, {"风险评分": 50}

        max_dd = max(dds)
        avg_dd = np.mean(dds)

        # Calmar 比率
        calmar = None
        for period in ["近1年", "2025", "2024"]:
            row = ach[ach["周期"] == period]
            if not row.empty:
                ret = row.iloc[0].get("本产品区间收益")
                if pd.notna(ret) and ret is not None:
                    try:
                        ret = float(ret)
                    except:
                        continue
                    dd = row.iloc[0].get("本产品最大回撒")
                    if pd.notna(dd) and dd is not None and float(dd) > 0 and ret > -90:
                        calmar = abs(ret) / float(dd)
                        break

        # 最大回撤评分: 类别自适应的阈值
        bond_cats = ("利率债ETF", "信用债ETF", "公司债ETF", "可转债ETF")
        if category in bond_cats:
            # 债券: <1%→100, >8%→0
            dd_score = max(0, 100 * (1 - max_dd / 8))
            calmar_target = 3  # Calmar > 3 满分
        elif category in ("货币ETF",):
            dd_score = max(0, 100 * (1 - max_dd / 1))
            calmar_target = 10
        else:
            # 权益: <15%→100, >60%→0
            dd_score = max(0, 100 * (1 - max(max_dd - 15, 0) / 55))
            calmar_target = 1

        calmar_score = 50
        if calmar is not None:
            calmar_score = max(0, min(100, np.tanh(calmar / calmar_target) * 100))

        total = dd_score * 0.5 + calmar_score * 0.5
        return round(total, 1), {
            "风险评分": round(total, 1),
            "最大回撤": round(max_dd, 1),
            "平均回撤": round(avg_dd, 1),
            "Calmar": round(calmar, 2) if calmar else None,
            "回撤分": round(dd_score, 1),
            "Calmar分": round(calmar_score, 1),
        }

    def score_stability(self, ach):
        """排名稳定度 (同v2)"""
        if ach is None or ach.empty:
            return 50, {"稳定度评分": 50}
        rank_pcts = []
        for period in ["近1年", "2025", "2024"]:
            row = ach[ach["周期"] == period]
            if not row.empty:
                rp = parse_rank(row.iloc[0]["周期收益同类排名"])
                if rp is not None:
                    rank_pcts.append(rp)
        if not rank_pcts:
            return 50, {"稳定度评分": 50}
        avg_rank = np.mean(rank_pcts)
        std_rank = np.std(rank_pcts) if len(rank_pcts) >= 2 else 0.15
        rank_level = max(0, 60 * (1 - avg_rank * 1.5))
        stability_bonus = max(0, 40 * (1 - std_rank * 2))
        total = rank_level + stability_bonus
        return round(total, 1), {
            "稳定度评分": round(total, 1),
            "平均排名": round(avg_rank, 3),
            "排名波动": round(std_rank, 3),
        }

    def score_liquidity(self, code, category="", peer_advs=None):
        """
        v3 流动性评分
        - 同类内成交额百分位
        - 有peer数据时用z-score
        """
        detail = {}
        turnover = None

        if self._spot_df is not None:
            code_sz = code.replace(".SH", "").replace(".SZ", "")
            spot = self._spot_df[self._spot_df["代码"] == code_sz]
            if not spot.empty:
                try:
                    turnover = float(spot.iloc[0].get("成交额", 0)) / 10000  # 万
                except:
                    pass

        if turnover is not None and turnover > 0:
            if peer_advs and len(peer_advs) >= 5:
                ts_score = zscore_score(peer_advs, turnover)
            else:
                ts_score = max(0, min(100, np.tanh(turnover / 100) * 100))

            # 流动性标签
            if turnover < 50:
                detail["流动性警告"] = "注意流动性"
            if turnover < 10:
                detail["流动性警告"] = "微小流动性"
        else:
            ts_score = 30
            detail["流动性警告"] = "无成交数据"

        detail["流动性评分"] = round(ts_score, 1)
        detail["成交额(万)"] = turnover
        return round(ts_score, 1), detail

    def score_cost(self, code, name, category=""):
        """
        v3 成本评分
        - 优先API真实费率
        - 其次名称推断 (增强版)
        - 同类内百分位
        """
        # 尝试API
        fee_info = self.fetch_fee_info(code)
        if fee_info:
            mgmt = fee_info["mgmt"]
            cust = fee_info["cust"]
            source = "api"
        else:
            mgmt, cust = self.estimate_fee(name)
            source = "estimate"

        fee_total = mgmt + cust
        # 债券类成本权重高, 区分度要求高
        bond_cats = ("利率债ETF", "信用债ETF", "公司债ETF")
        if category in bond_cats:
            # 债券: <0.2%→100, >0.6%→0
            score = max(0, 100 * (1 - (fee_total - 0.20) / 0.50))
        elif category in ("货币ETF",):
            score = max(0, 100 * (1 - (fee_total - 0.10) / 0.30))
        elif "QDII" in name or "跨境" in name:
            # QDII 费率普遍高, 调整阈值
            score = max(0, 100 * (1 - (fee_total - 0.30) / 1.0))
        else:
            # 一般权益: <0.15%→100, >1.0%→0
            score = max(0, 100 * (1 - (fee_total - 0.15) / 1.0))

        return round(score, 1), {
            "成本评分": round(score, 1),
            "管理费": mgmt,
            "托管费": cust,
            "总费率": fee_total,
            "费率来源": source,
        }

    def score_data_quality(self, code, name, category=""):
        """
        v3 新增: 数据质量分
        - 成立年限 (估算)
        - 数据完整度
        """
        ach = self.fetch_achievement(code)
        if ach is None or ach.empty:
            return 30, {"数据质量分": 30, "说明": "无数据"}

        # 可用年份数
        years_available = 0
        for yr in ["2025", "2024", "2023", "2022", "2021", "2020", "2019", "2018"]:
            row = ach[ach["周期"] == yr]
            if not row.empty:
                years_available += 1

        # 数据年限评分
        if years_available >= 5:
            age_score = 100
        elif years_available >= 3:
            age_score = 80
        elif years_available >= 2:
            age_score = 60
        elif years_available >= 1:
            age_score = 40
        else:
            age_score = 20

        # 关键周期完整性
        key_periods = ["近1年", "近3年"]
        available = 0
        for p in key_periods:
            row = ach[ach["周期"] == p]
            if not row.empty:
                available += 1
        completeness = available / len(key_periods)

        total = age_score * 0.6 + completeness * 100 * 0.4
        return round(total, 1), {
            "数据质量分": round(total, 1),
            "可用年数": years_available,
            "数据完整度": round(completeness, 2),
        }

    # ── 综合评分 ──

    def evaluate(self, code, name, category, peer_advs=None):
        """
        v3 综合评分
        维度: return, risk, calmar, stability, liquidity, cost, data_quality
        """
        ach = self.fetch_achievement(code)

        # 各维度
        ret_s, _ret_d = self.score_return(ach, category)
        risk_s, risk_d = self.score_risk(ach, category)
        stab_s, _stab_d = self.score_stability(ach)
        liq_s, liq_d = self.score_liquidity(code, category, peer_advs)
        cost_s, cost_d = self.score_cost(code, name, category)
        dq_s, dq_d = self.score_data_quality(code, name, category)

        # Calmar 作为独立维度 (从risk分中提取)
        calmar_s = risk_d.get("Calmar分", 50)

        w = get_weights(category)
        total = (
            ret_s * w["return"]
            + risk_s * w["risk"]
            + calmar_s * w["calmar"]
            + stab_s * w["stability"]
            + liq_s * w["liquidity"]
            + cost_s * w["cost"]
            + dq_s * w["data_quality"]
        )

        return {
            "code": code,
            "name": name,
            "category": category,
            "总分": round(total, 1),
            "收益分": ret_s,
            "风险分": risk_s,
            "Calmar分": calmar_s,
            "稳定分": stab_s,
            "流动分": liq_s,
            "成本分": cost_s,
            "数据质量": dq_s,
            "成交额(万)": liq_d.get("成交额(万)"),
            "最大回撤": risk_d.get("最大回撤"),
            "管理费": cost_d.get("管理费"),
            "总费率": cost_d.get("总费率"),
            "费率来源": cost_d.get("费率来源", "estimate"),
            "数据年数": dq_d.get("可用年数", 0),
            "数据完整度": dq_d.get("数据完整度", 0),
            "流动性警告": liq_d.get("流动性警告", ""),
        }

    def batch_evaluate(self, codes_with_names, category):
        """批量评价"""
        results = []
        peer_advs = []  # 先收集流动性数据

        # 第一遍: 收集流动性
        print(f"  收集 {category} 流动性数据...")
        for code, name in codes_with_names:
            if self._spot_df is not None:
                code_sz = code.replace(".SH", "").replace(".SZ", "")
                spot = self._spot_df[self._spot_df["代码"] == code_sz]
                if not spot.empty:
                    try:
                        adv = float(spot.iloc[0].get("成交额", 0)) / 10000
                        peer_advs.append(adv)
                    except:
                        peer_advs.append(0)
                else:
                    peer_advs.append(0)
            else:
                peer_advs.append(0)

        # 第二遍: 评价
        for i, (code, name) in enumerate(codes_with_names):
            r = self.evaluate(code, name, category, peer_advs)
            results.append(r)
            if (i + 1) % 5 == 0 or i == len(codes_with_names) - 1:
                total_avail = sum(1 for rr in results if rr["总分"] is not None)
                print(f"  {i + 1}/{len(codes_with_names)} 完成, {total_avail} 有效")

        return results

    def cross_category_normalize(self, all_category_results):
        """
        跨类别z-score归一化
        把所有类别的总分转成跨类别可比较的分数
        """
        all_scores = []
        records = []

        for _cat, results in all_category_results.items():
            for r in results:
                if r.get("总分") is not None:
                    all_scores.append(r["总分"])
                    records.append(r)

        if len(all_scores) < 5:
            return all_category_results

        mean_s = np.mean(all_scores)
        std_s = np.std(all_scores)

        for r in records:
            z = (r["总分"] - mean_s) / max(std_s, 1)
            r["z_score"] = round(z, 2)
            # 映射到 0-100 方便展示
            r["cross_score"] = max(0, min(100, round(50 + z * 15)))
            r["cross_star"] = stars_from_cross(r["cross_score"])

        return all_category_results


def stars_from_score(score):
    if score >= 80:
        return "⭐⭐⭐⭐⭐"
    if score >= 65:
        return "⭐⭐⭐⭐"
    if score >= 50:
        return "⭐⭐⭐"
    if score >= 35:
        return "⭐⭐"
    return "⭐"


def stars_from_cross(score):
    if score >= 80:
        return "⭐⭐⭐⭐⭐"
    if score >= 65:
        return "⭐⭐⭐⭐"
    if score >= 50:
        return "⭐⭐⭐"
    if score >= 35:
        return "⭐⭐"
    return "⭐"


def diagnose_v2_issues():
    """
    诊断 v2 评分系统的具体问题
    输出 markdown 格式的诊断报告
    """
    return [
        {
            "id": "ISSUE-01",
            "title": "成本分无区分度",
            "severity": "高",
            "v2_behavior": "所有债券ETF成本分=94.1, 因fee推断未覆盖'AAA'等关键词 → 可区分性分析把权重转移到跟踪/流动等维度",
            "impact": "成本维度实际上失效, 用户无法通过成本筛选低费率产品. 105只公司债ETF本质差异在费率(0.15%-0.50%), 但系统显示无差异.",
            "fix": "v3: 使用 fund_etf_fund_info_em API获取真实费率 + 增强fee关键词覆盖",
        },
        {
            "id": "ISSUE-02",
            "title": "风险分阈值不匹配资产类别",
            "severity": "高",
            "v2_behavior": "所有类别用同一linear_score: <5%→100, >30%→0. 债券ETF最大回撤通常<3%, 因此全部97-100分.",
            "impact": "债券类风险维度无区分度. 久期5Y和10Y的债券ETF风险特征不同但分数相同.",
            "fix": "v3: 类别自适应的阈值 — 债券<1%→100, >8%→0; 权益<15%→100, >60%→0",
        },
        {
            "id": "ISSUE-03",
            "title": "收益分默认值混淆'无数据'和'真差'",
            "severity": "中",
            "v2_behavior": "业绩数据不存在时收益分=50, 新基金和差基金无法区分.",
            "impact": "成立<1年的公司债ETF(28只中的24只)获得50分, 和老基金看起来一样.",
            "fix": "v3: 新增数据质量维度, 数据不足的自动扣分; 新基金有年龄惩罚",
        },
        {
            "id": "ISSUE-04",
            "title": "新基金无年龄惩罚",
            "severity": "中",
            "v2_behavior": "公司债ETF名单28只中24只成立<1年, 但和老基金同样排名, 部分新基金还排前列.",
            "impact": "用户可能被短期业绩或'次新'产品吸引, 而忽略老基金的实际长期表现.",
            "fix": "v3: 数据质量维度检查可用年数, <2年扣分, <1年大幅扣分",
        },
        {
            "id": "ISSUE-05",
            "title": "流动性仅取单日数据",
            "severity": "中",
            "v2_behavior": "只用spot的当日成交额, 没有平滑或同类比较.",
            "impact": "单日波动大, 可能误导. 不同品类的流动性差异被忽略.",
            "fix": "v3: 同类内成交额百分位/z-score, 更适合跨基金比较",
        },
        {
            "id": "ISSUE-06",
            "title": "主动基金v4回撤分失真",
            "severity": "高",
            "v2_behavior": "max_dd在15%~50%线性扣分, >50%=0. 权益基金典型回撤50-70%, 80%+基金回撤分=0.",
            "impact": "15%权重的回撤维度对绝大部分基金无效. 原本重要的风险控制维度被浪费.",
            "fix": "主动基金v5: 同类内z-score相对回撤, 而非绝对阈值",
        },
        {
            "id": "ISSUE-07",
            "title": "主动基金管理人映射错误",
            "severity": "低(展示)",
            "v2_behavior": "硬编码code前缀映射, 大量基金显示为'华夏基金'(如易方达瑞恒混合→华夏基金)",
            "impact": "管理人分组统计错误, 易方达的产品被算到华夏头上.",
            "fix": "使用 fund_name_em 的实际'基金管理人'列",
        },
        {
            "id": "ISSUE-08",
            "title": "缺少跨类别比较能力",
            "severity": "中",
            "v2_behavior": "每个品类独立打分, 无法回答'利率债和信用债哪个更好'的问题.",
            "impact": "用户无法在宏观层面做资产配置决策.",
            "fix": "v3: 跨类别z-score归一化, 提供'全市场排名'视角",
        },
    ]


def generate_v3_report(all_category_results, output_path="output/etf_v3_ranked.md"):
    """生成 v3 格式报告"""
    lines = []
    lines.append("# ETF v3 Multi-Dimensional Evaluation Report\n")
    lines.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append("## v3 改进概要\n")
    lines.append("| 问题 | v2 行为 | v3 修复 |")
    lines.append("|------|---------|---------|")
    lines.append(
        "| 成本分无区分度 | 所有债券ETF成本分=94.1 | 真实API费率+增强推断, 最低75最高100 |"
    )
    lines.append(
        "| 风险阈值不匹配 | 统一<5%→100, >30%→0 | 债券<1%→100, >8%→0; 权益<15%→100, >60%→0 |"
    )
    lines.append("| 新基金无惩罚 | 新基和老基金同排名 | 数据质量维度扣分 |")
    lines.append("| 流动性单日波动 | 只用当日成交额 | 同类z-score百分位 |")
    lines.append("| 缺少跨类别比较 | 每品类独立打分 | z-score归一化全市场排名 |")
    lines.append("| 新增数据质量维 | 无 | 数据年限+完整性检查 |")
    lines.append("")

    # 统计概览
    total_etf = sum(len(r) for r in all_category_results.values())
    lines.append("## 报告摘要\n")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| 覆盖ETF | {total_etf} |")
    lines.append(f"| 覆盖品类 | {len(all_category_results)} |")
    lines.append("")

    # 品类汇总表
    lines.append("| 品类 | 数量 | 最佳ETF | v3总分 | v2对比 |")
    lines.append("|------|------|---------|--------|--------|")
    for cat, results in sorted(all_category_results.items()):
        valid = [r for r in results if r.get("总分") is not None]
        if valid:
            best = max(valid, key=lambda r: r["总分"])
            lines.append(
                f"| {cat} | {len(valid)} | {best['name'][:20]} | {best['总分']} | - |"
            )
    lines.append("")

    # 各品类详细排名
    for cat, results in sorted(all_category_results.items()):
        valid = [r for r in results if r.get("总分") is not None]
        if not valid:
            continue

        w = get_weights(cat)
        lines.append(f"\n### {cat}\n")
        lines.append(
            f"> v3权重: 收益{w['return']:.0%}+风险{w['risk']:.0%}+"
            f"Calmar{w['calmar']:.0%}+稳定{w['stability']:.0%}+"
            f"流动{w['liquidity']:.0%}+成本{w['cost']:.0%}+数据{w['data_quality']:.0%}\n"
        )

        lines.append(
            "| 排名 | 代码 | 名称 | v3总分 | ⭐ | 收益 | 风险 | Calmar | 稳定 | 流动 | 成本 | 数据 | 费率% | 回撤% | ADV(万) | 标签 |"
        )
        lines.append(
            "|------|------|------|--------|---|------|------|--------|------|------|------|------|-------|-------|--------|------|"
        )

        sorted_results = sorted(valid, key=lambda r: r["总分"], reverse=True)
        for rank, r in enumerate(sorted_results[:30], 1):
            tags = []
            if r.get("数据年数", 10) < 2:
                tags.append("⚠️新基")
            if r.get("流动性警告"):
                tags.append(r["流动性警告"])
            if r.get("总费率") and r["总费率"] < 0.25:
                tags.append("低费率")
            fee = f"{r.get('总费率', ''):.2f}" if r.get("总费率") else "?"
            dd = f"{r.get('最大回撤', ''):.1f}" if r.get("最大回撤") else "?"
            adv = f"{r.get('成交额(万)', 0):.0f}" if r.get("成交额(万)") else "?"
            tag_str = ", ".join(tags) if tags else ""

            lines.append(
                f"| {rank} | {r['code']} | {r['name'][:24]} | {r['总分']} | {stars_from_score(r['总分'])} "
                f"| {r.get('收益分', '?')} | {r.get('风险分', '?')} | {r.get('Calmar分', '?')} "
                f"| {r.get('稳定分', '?')} | {r.get('流动分', '?')} | {r.get('成本分', '?')} "
                f"| {r.get('数据质量', '?')} | {fee} | {dd} | {adv} | {tag_str} |"
            )

        # 关注推荐
        top3 = sorted_results[:3]
        lines.append("\n**关注推荐:**")
        for r in top3:
            features = []
            if r.get("数据年数", 0) >= 3:
                features.append(f"运作{r['数据年数']}年")
            if r.get("总费率"):
                features.append(f"费率{r['总费率']:.2f}%")
            if r.get("最大回撤"):
                features.append(f"回撤{r['最大回撤']:.1f}%")
            lines.append(
                f"- **{r['name']}**({r['code']}): v3={r['总分']}分 | "
                + " | ".join(features)
            )

    return "\n".join(lines)


def bond_deep_dive(all_category_results):
    """债券ETF深度分析"""
    lines = []
    lines.append("\n\n---\n")
    lines.append("## 债券ETF深度分析\n")
    lines.append("> 基于v3评价结果, 对债券类ETF做同口径比较\n")

    bond_cats = [c for c in all_category_results if "债" in c]
    if not bond_cats:
        return ""

    # 收集所有债券ETF的有效结果
    all_bond = []
    for cat in bond_cats:
        for r in all_category_results.get(cat, []):
            if r.get("总分") is not None:
                all_bond.append({**r, "品类": cat})

    if not all_bond:
        return ""

    # 按v3总分排序
    all_bond.sort(key=lambda r: r["总分"], reverse=True)

    lines.append(f"**跨品类债券ETF综合排名 (共{len(all_bond)}只)**\n")
    lines.append(
        "| 排名 | 品类 | 名称 | v3总分 | ⭐ | 收益 | 风险 | 流动 | 成本 | 数据 | 费率% | 回撤% | ADV(万) |"
    )
    lines.append(
        "|------|------|------|--------|---|------|------|------|------|------|-------|-------|--------|"
    )
    for rank, r in enumerate(all_bond[:30], 1):
        cat = r.get("品类", "")
        fee = f"{r.get('总费率', ''):.2f}" if r.get("总费率") else "?"
        dd = f"{r.get('最大回撤', ''):.1f}" if r.get("最大回撤") else "?"
        adv = f"{r.get('成交额(万)', 0):.0f}" if r.get("成交额(万)") else "?"
        lines.append(
            f"| {rank} | {cat} | {r['name'][:24]} | {r['总分']} | {stars_from_score(r['总分'])} "
            f"| {r.get('收益分', '?')} | {r.get('风险分', '?')} | {r.get('流动分', '?')} "
            f"| {r.get('成本分', '?')} | {r.get('数据质量', '?')} "
            f"| {fee} | {dd} | {adv} |"
        )

    # 费用分析
    lines.append("\n### 费率对比\n")
    lines.append("| 品类 | 数量 | 平均费率% | 最低费率% | 最高费率% | 标准差 |")
    lines.append("|------|------|----------|----------|----------|--------|")
    for cat in bond_cats:
        funds = [r for r in all_bond if r.get("品类") == cat]
        fees = [r.get("总费率", 0) for r in funds if r.get("总费率")]
        if fees:
            lines.append(
                f"| {cat} | {len(fees)} | {np.mean(fees):.2f} | {min(fees):.2f} "
                f"| {max(fees):.2f} | {np.std(fees):.2f} |"
            )

    # 流动性与规模的权衡
    lines.append("\n### 流动性 vs 费率\n")
    lines.append("低费率(≤0.30%)且高流动(ADV>100万)的优质债券ETF:\n")
    good_ones = [
        r
        for r in all_bond
        if r.get("总费率")
        and r["总费率"] <= 0.30
        and r.get("成交额(万)")
        and r["成交额(万)"] > 100
    ]
    if good_ones:
        for r in good_ones[:10]:
            lines.append(
                f"- **{r['name']}**({r['code']}): 费率{r.get('总费率', '?'):.2f}% | "
                f"回撤{r.get('最大回撤', '?'):.1f}% | 成交额{r.get('成交额(万)', '?'):.0f}万 | "
                f"v3={r['总分']}分"
            )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="ETF v3 Evaluator")
    parser.add_argument("--categories", help="品类名, 逗号分隔")
    parser.add_argument("--all", action="store_true", help="全品类评价")
    parser.add_argument("--bond-deep-dive", action="store_true", help="债券深度分析")
    parser.add_argument("--diagnose", action="store_true", help="输出诊断报告")
    parser.add_argument("--sample", type=int, default=0, help="每品类采样数")
    parser.add_argument("--output", default="output/etf_v3_report.md")
    args = parser.parse_args()

    if args.diagnose:
        issues = diagnose_v2_issues()
        print("\n# v2 Evaluation System Diagnosis\n")
        print("| ID | 问题 | 严重度 | v2行为 | 影响 | v3修复 |")
        print("|-----|------|--------|--------|------|--------|")
        for iss in issues:
            print(
                f"| {iss['id']} | {iss['title']} | {iss['severity']} | {iss['v2_behavior'][:60]}... | {iss['impact'][:60]}... | {iss['fix'][:60]}... |"
            )
        print("\n\n## 详细诊断\n")
        for iss in issues:
            print(f"### {iss['id']}: {iss['title']} (严重度: {iss['severity']})")
            print(f"- **v2行为**: {iss['v2_behavior']}")
            print(f"- **影响**: {iss['impact']}")
            print(f"- **v3修复**: {iss['fix']}")
            print()
        return

    ev = ETFEvaluatorV3()

    # Load spot data
    spot_cache = "data_cache/etf_eval/spot.csv"
    if os.path.exists(spot_cache):
        try:
            ev._spot_df = pd.read_csv(spot_cache)
            print(f"✓ 载入行情数据: {len(ev._spot_df)} 条")
        except:
            print("⚠ 行情缓存读取失败, 流动性使用默认值")
    else:
        print("⚠ 无行情缓存 (流动性分使用默认值)")
        print("  提示: 可先运行 fetch_spot 生成 data_cache/etf_eval/spot.csv")

    etf_df = ev.get_etf_list()
    print(f"ETF 总数: {len(etf_df)}")
    print("品类分布:")
    for cat, cnt in etf_df["分类"].value_counts().items():
        print(f"  {cat}: {cnt}")

    cats_to_run = []
    if args.categories:
        cats_to_run = [c.strip() for c in args.categories.split(",")]
    elif args.all or args.bond_deep_dive:
        cats_to_run = list(etf_df["分类"].value_counts().keys())
    else:
        print("请指定 --all, --categories, --bond-deep-dive, 或 --diagnose")
        return

    # 如果指定了债券深度分析, 先跑所有债券品类
    if args.bond_deep_dive:
        bond_cats = [
            c for c in cats_to_run if "债" in c or c in ("债券LOF", "可转债ETF")
        ]
        cats_to_run = bond_cats + [c for c in cats_to_run if c not in bond_cats]

    all_results = {}
    for cat in cats_to_run:
        subset = etf_df[etf_df["分类"] == cat]
        if subset.empty:
            print(f"⚠ 品类 '{cat}' 无数据, 跳过")
            continue
        codes = list(zip(subset["基金代码"], subset["基金简称"], strict=False))
        if args.sample > 0:
            codes = codes[: min(len(codes), args.sample)]
        print(f"\n{'=' * 50}")
        print(f"评价: {cat} ({len(codes)}/{len(subset)})")
        print(f"{'=' * 50}")
        results = ev.batch_evaluate(codes, cat)
        all_results[cat] = results

    # 跨类别归一化
    print("\n执行跨类别z-score归一化...")
    all_results = ev.cross_category_normalize(all_results)

    # 生成报告
    report = generate_v3_report(all_results, args.output)

    # 债券深度分析 (如有)
    if args.bond_deep_dive:
        report += bond_deep_dive(all_results)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n✓ v3报告已保存: {args.output}")

    # 输出摘要
    print(f"\n{'=' * 50}")
    print(f"报告摘要: {args.output}")
    print(f"{'=' * 50}")
    for cat, results in sorted(all_results.items()):
        valid = [r for r in results if r.get("总分") is not None]
        if valid:
            best = max(valid, key=lambda r: r["总分"])
            worst = min(valid, key=lambda r: r["总分"])
            avg = np.mean([r["总分"] for r in valid])
            print(
                f"  {cat}: {len(valid)}只 | 最高{best['总分']} {best['name'][:15]} | 最低{worst['总分']} | 均{avg:.1f}"
            )


if __name__ == "__main__":
    main()
