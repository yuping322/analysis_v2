#!/usr/bin/env python3
"""
ETF v2 多维度评价器

用法:
  uv run python3 scripts/etf_evaluator_v2.py --category 利率债ETF
  uv run python3 scripts/etf_evaluator_v2.py --all --sample 100
  uv run python3 scripts/etf_evaluator_v2.py --compare

评分维度 (v2):
  收益(25%) + 风险调整(25%) + 排名稳定度(20%) + 流动性(20%) + 成本(10%)

数据源:
  - fund_individual_achievement_xq: 多周期收益/回撤/排名 (主要)
  - fund_etf_spot_em: 实时行情/成交额 (流动性, 可用时)
  - fund_etf_fund_info_em: 费率信息 (可用时)

品类差异化权重:
  利率债ETF: 流动性(35%) + 成本(25%)
  宽基A股:   均衡
  行业/主题: 收益(25%) + 风险(25%)
"""

import argparse
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.022  # 10年期国债 2.2%
API_DELAY = 0.3

# ── 品类分类规则 ──
CATEGORY_RULES = [
    ("利率债ETF", ["国债", "政金债", "国开债", "口行债", "农发债", "政策性金融债"], []),
    ("信用债ETF", ["信用债"], []),
    ("公司债ETF", ["公司债"], []),
    ("可转债ETF", ["可转债", "转债"], []),
    ("科创债ETF", ["科创债"], []),
    ("债券LOF", ["债券"], []),
    ("货币ETF", ["货币", "保证金", "理财"], []),
    ("商品ETF", ["黄金", "豆粕", "能源化工", "有色"], []),
    ("REITs", ["REIT"], []),
    ("沪深300ETF", ["沪深300"], ["增强"]),
    ("中证500ETF", ["中证500"], ["增强"]),
    ("中证1000ETF", ["中证1000"], ["增强"]),
    ("A50ETF", ["A50", "A50"], ["A500"]),
    ("A500ETF", ["A500", "A500"], []),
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
        ],
        [],
    ),
    ("增强型ETF", ["增强"], []),
]

CATEGORY_WEIGHTS = {
    "利率债ETF": {
        "return": 0.15,
        "risk": 0.20,
        "stability": 0.15,
        "liquidity": 0.30,
        "cost": 0.20,
    },
    "信用债ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.20,
    },
    "公司债ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.20,
    },
    "可转债ETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "科创债ETF": {
        "return": 0.20,
        "risk": 0.20,
        "stability": 0.15,
        "liquidity": 0.30,
        "cost": 0.15,
    },
    "债券LOF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.20,
        "liquidity": 0.10,
        "cost": 0.25,
    },
    "货币ETF": {
        "return": 0.10,
        "risk": 0.15,
        "stability": 0.15,
        "liquidity": 0.40,
        "cost": 0.20,
    },
    "商品ETF": {
        "return": 0.15,
        "risk": 0.30,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.15,
    },
    "REITs": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.20,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "沪深300ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.15,
    },
    "中证500ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.15,
    },
    "中证1000ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.15,
    },
    "红利ETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "SmartBetaETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "科创板ETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "创业板ETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "港股ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.15,
    },
    "美股ETF": {
        "return": 0.20,
        "risk": 0.20,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.20,
    },
    "跨境ETF": {
        "return": 0.20,
        "risk": 0.20,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.20,
    },
    "科技ETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "宏观ETF": {
        "return": 0.25,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "增强型ETF": {
        "return": 0.25,
        "risk": 0.20,
        "stability": 0.20,
        "liquidity": 0.20,
        "cost": 0.15,
    },
    "其他ETF": {
        "return": 0.20,
        "risk": 0.25,
        "stability": 0.15,
        "liquidity": 0.25,
        "cost": 0.15,
    },
}

DEFAULT_WEIGHTS = {
    "return": 0.20,
    "risk": 0.25,
    "stability": 0.15,
    "liquidity": 0.25,
    "cost": 0.15,
}

INDEXED_FUNDS_MGMT_FEE = {
    "沪深300": 0.15,
    "中证500": 0.15,
    "中证1000": 0.15,
    "科创50": 0.15,
    "科创100": 0.15,
    "创业板": 0.15,
    "国债": 0.15,
    "政金债": 0.15,
    "国开债": 0.15,
    "信用债": 0.15,
    "公司债": 0.15,
    "红利": 0.15,
    "低波": 0.15,
    "质量": 0.15,
    "黄金": 0.15,
    "纳指": 0.15,
    "标普": 0.15,
    "恒生": 0.15,
}

CUSTODIAN_FEE_DEFAULT = 0.05  # 托管费默认 0.05%


def classify_etf(name):
    for cat, keywords, excludes in CATEGORY_RULES:
        if any(excl in name for excl in excludes):
            continue
        if any(kw in name for kw in keywords):
            return cat
    return "其他ETF"


def get_weights(category):
    return CATEGORY_WEIGHTS.get(category, DEFAULT_WEIGHTS)


def parse_rank(rank_str):
    """解析 '39/404' -> 0.0965 (排名百分比, 越小越好)"""
    try:
        num, denom = str(rank_str).split("/")
        return int(num) / int(denom)
    except:
        return None


def rank_to_score(rank_pct, max_score=100):
    """排名百分比(0~1, 越小越靠前) -> 分数"""
    if rank_pct is None:
        return max_score * 0.5
    return max(0, max_score * (1 - rank_pct * 1.2))


def linear_score(value, x1, y1, x2, y2):
    """线性插值评分: value <= x1 -> y1, value >= x2 -> y2"""
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (value - x1) / (x2 - x1) * (y2 - y1)


class ETFEvaluatorV2:
    """ETF v2 评价器"""

    def __init__(self, delay=0.3):
        self.delay = delay
        self._fund_list = None
        self._spot_df = None
        self._hist_cache = {}
        self._info_cache = {}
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
        df = self.load_fund_list()
        # Exclude feeder funds
        exclude = ["联接", "发起式联接"]
        mask = df["基金简称"].str.contains("ETF|LOF|REIT", na=False)
        for kw in exclude:
            mask = mask & ~df["基金简称"].str.contains(kw, na=False)
        etf = df[mask].copy()

        # Add market suffix
        def add_suffix(code):
            code = str(code).zfill(6)
            if code.startswith(("51", "55", "56", "58")):
                return code + ".SH"
            if code.startswith(("15", "16")):
                return code + ".SZ"
            return code

        etf["基金代码"] = etf["基金代码"].apply(add_suffix)
        etf["分类"] = etf["基金简称"].apply(classify_etf)
        return etf

    def fetch_achievement(self, code):
        """获取雪球多周期业绩 (自动去除交易后缀)"""
        # Strip .SH/.SZ/.BJ suffix for API call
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

    # ── 维度评分 ──

    def score_return(self, ach):
        """
        收益评分 (0-100)
        使用多周期收益 + 同类排名
        """
        if ach is None or ach.empty:
            return 50, {"收益评分": 50, "说明": "无数据"}

        def get_val(period):
            row = ach[ach["周期"] == period]
            if not row.empty:
                v = float(row.iloc[0]["本产品区间收益"])
                if not np.isnan(v):
                    return v
            return None

        detail = {}

        # 阶段业绩: 近1年, 近6月
        ret_1y = get_val("近1年")
        ret_6m = get_val("近6月")

        # 年度业绩: 2023, 2024, 2025
        ret_2025 = get_val("2025")
        ret_2024 = get_val("2024")
        ret_2023 = get_val("2023")
        ret_since = get_val("成立以来")

        # 组合多周期 (有数据就用)
        annual_returns = [r for r in [ret_2023, ret_2024, ret_2025] if r is not None]
        recent_returns = [r for r in [ret_6m, ret_1y] if r is not None]

        # 评分策略: 优先使用同类排名, 没有排名用绝对收益
        rank_1y = None
        rank_row = ach[(ach["周期"] == "近1年") & (ach["业绩类型"] == "阶段业绩")]
        if not rank_row.empty:
            rank_1y = parse_rank(rank_row.iloc[0]["周期收益同类排名"])

        if rank_1y is not None:
            score = rank_to_score(rank_1y)
        elif recent_returns:
            avg = np.mean(recent_returns)
            score = np.tanh(max(avg, -30) / 20) * 50 + 50
        elif annual_returns:
            avg = np.mean(annual_returns)
            score = np.tanh(max(avg, -30) / 20) * 50 + 50
        else:
            score = 50

        detail["收益评分"] = round(score, 1)
        detail["收益(近1年)"] = ret_1y
        detail["收益(2024)"] = ret_2024
        detail["收益(2025)"] = ret_2025
        detail["排名(近1年)"] = rank_1y
        return score, detail

    def score_risk(self, ach):
        """
        风险调整评分 (0-100)
        - Calmar比率
        - 最大回撤绝对值
        - 回撤深度
        """
        if ach is None or ach.empty:
            return 50, {"风险评分": 50}

        detail = {}

        # 获取各周期最大回撤
        dds = []
        for period in ["近1年", "近6月", "2025", "2024", "2023", "成立以来"]:
            row = ach[ach["周期"] == period]
            if not row.empty:
                dd = row.iloc[0].get("本产品最大回撒")
                if pd.notna(dd) and dd is not None:
                    dds.append(float(dd))

        if not dds:
            return 50, {"风险评分": 50}

        max_dd = max(dds)
        avg_dd = np.mean(dds)

        # 最大回撤评分: <5% -> 100, >30% -> 0
        dd_score = linear_score(max_dd, 5, 100, 30, 0)

        # Calmar(如可用)
        calmar_score = 50
        for period in ["近1年", "2025", "2024", "2023"]:
            row = ach[ach["周期"] == period]
            if not row.empty:
                ret = float(row.iloc[0]["本产品区间收益"])
                dd = row.iloc[0].get("本产品最大回撒")
                if pd.notna(dd) and dd is not None and dd > 0 and ret > -90:
                    # 年化Calmar近似
                    calmar = abs(ret) / dd if dd > 0 else 3
                    calmar_score = linear_score(calmar, 0.2, 20, 3, 100)
                    break

        total = dd_score * 0.6 + calmar_score * 0.4

        detail["风险评分"] = round(total, 1)
        detail["最大回撤"] = round(max_dd, 1)
        detail["平均回撤"] = round(avg_dd, 1)
        detail["Calmar评分"] = round(calmar_score, 1)
        return total, detail

    def score_stability(self, ach):
        """
        排名稳定度评分 (0-100)
        - 各周期排名一致性
        - 跑赢同类比例
        """
        if ach is None or ach.empty:
            return 50, {"稳定度评分": 50}

        rank_pcts = []
        for period in ["近1年", "近6月", "2025", "2024"]:
            row = ach[ach["周期"] == period]
            if not row.empty:
                rp = parse_rank(row.iloc[0]["周期收益同类排名"])
                if rp is not None:
                    rank_pcts.append(rp)

        if not rank_pcts:
            return 50, {"稳定度评分": 50}

        avg_rank = np.mean(rank_pcts)
        std_rank = np.std(rank_pcts) if len(rank_pcts) >= 2 else 0.2

        # 排名平均水平 (前30%好, 后50%差)
        rank_level = max(0, 60 * (1 - avg_rank * 1.5))
        # 排名稳定性 (波动小加分)
        stability_bonus = max(0, 40 * (1 - std_rank * 2))

        total = rank_level + stability_bonus
        detail = {
            "稳定度评分": round(total, 1),
            "平均排名": round(avg_rank, 3),
            "排名波动": round(std_rank, 3),
            "等级": "稳定"
            if std_rank < 0.15
            else ("一般" if std_rank < 0.3 else "波动"),
        }
        return total, detail

    def score_liquidity(self, code):
        """
        流动性评分 (0-100)
        尝试从spot数据获取成交额, 否则用默认分
        """
        detail = {}
        turnover = None
        aum = None

        # 尝试从fund_etf_spot_em获取
        if self._spot_df is not None:
            code_sz = code.replace(".SH", "").replace(".SZ", "")
            spot = self._spot_df[self._spot_df["代码"] == code_sz]
            if not spot.empty:
                row = spot.iloc[0]
                try:
                    turnover = float(row.get("成交额", 0)) / 10000
                except:
                    pass
                try:
                    aum = (
                        float(row.get("最新价", 0))
                        * float(row.get("成交量", 0))
                        / 100000000
                    )
                except:
                    pass

        if turnover is not None and turnover > 0:
            ts_score = linear_score(turnover, 10, 0, 500, 100)
        else:
            ts_score = 50

        if aum is not None and aum > 0:
            aum_score = linear_score(aum, 1, 0, 50, 100)
        else:
            aum_score = 50

        total = ts_score * 0.6 + aum_score * 0.4
        detail["流动性评分"] = round(total, 1)
        detail["成交额(万)"] = turnover
        detail["规模(亿)"] = aum
        return total, detail

    def score_cost(self, name):
        """
        成本评分 (0-100)
        基于ETF名称推断管理费
        """
        mgmt_fee = INDEXED_FUNDS_MGMT_FEE.get("其他", 0.50)
        for keyword, fee in sorted(
            INDEXED_FUNDS_MGMT_FEE.items(), key=lambda x: -len(x[0])
        ):
            if keyword in name:
                mgmt_fee = fee
                break
            mgmt_fee = 0.50

        mgmt_score = linear_score(mgmt_fee, 0.15, 100, 1.0, 0)
        cust_score = linear_score(CUSTODIAN_FEE_DEFAULT, 0.05, 100, 0.25, 0)

        total = mgmt_score * 0.6 + cust_score * 0.4
        detail = {
            "成本评分": round(total, 1),
            "管理费": mgmt_fee,
            "托管费": CUSTODIAN_FEE_DEFAULT,
        }
        return total, detail

    # ── 综合 ──

    def evaluate(self, code, name, category):
        ach = self.fetch_achievement(code)

        ret_s, ret_d = self.score_return(ach)
        risk_s, risk_d = self.score_risk(ach)
        stab_s, stab_d = self.score_stability(ach)
        liq_s, liq_d = self.score_liquidity(code)
        cost_s, cost_d = self.score_cost(name)

        w = get_weights(category)
        total = (
            ret_s * w["return"]
            + risk_s * w["risk"]
            + stab_s * w["stability"]
            + liq_s * w["liquidity"]
            + cost_s * w["cost"]
        )

        return {
            "code": code,
            "name": name,
            "category": category,
            "总分": round(total, 1),
            "收益分": round(ret_s, 1),
            "风险分": round(risk_s, 1),
            "稳定分": round(stab_s, 1),
            "流动分": round(liq_s, 1),
            "成本分": round(cost_s, 1),
            **{
                k: v
                for d in [ret_d, risk_d, stab_d, liq_d, cost_d]
                for k, v in d.items()
            },
        }

    def batch_evaluate(self, codes_with_names, category, resume_path=None):
        results = []
        done = set()

        if resume_path and os.path.exists(resume_path):
            existing = pd.read_csv(resume_path, encoding="utf-8-sig")
            if "code" in existing.columns:
                done = set(existing["code"].astype(str))
                results = existing.to_dict("records")
                print(f"  Loaded {len(results)} existing ({category})")

        for i, (code, name) in enumerate(codes_with_names):
            if code in done:
                continue
            r = self.evaluate(code, name, category)
            results.append(r)
            if r["总分"] is not None:
                print(f"  {i + 1}/{len(codes_with_names)} {code} -> {r['总分']}")
            else:
                print(f"  {i + 1}/{len(codes_with_names)} {code} -> FAIL")
            if resume_path and (i + 1) % 10 == 0:
                pd.DataFrame(results).to_csv(
                    resume_path, index=False, encoding="utf-8-sig"
                )

        # 同类内收益分归一化
        results = self._normalize_returns(results, category)
        results.sort(key=lambda r: float(r.get("总分", 0) or 0), reverse=True)
        return results

    def _normalize_returns(self, results, category):
        valid = [r for r in results if r.get("收益分") is not None]
        if len(valid) < 3:
            return results

        scores = np.array([float(r["收益分"]) for r in valid])
        # Percentile rank (higher raw score -> higher percentile)
        ranks = np.argsort(np.argsort(scores))
        pct_scores = ranks / max(1, len(ranks) - 1) * 100

        for r, ps in zip(valid, pct_scores, strict=False):
            w = get_weights(category)
            r["总分"] = round(
                float(ps) * w["return"]
                + float(r["风险分"]) * w["risk"]
                + float(r["稳定分"]) * w["stability"]
                + float(r["流动分"]) * w["liquidity"]
                + float(r["成本分"]) * w["cost"],
                1,
            )

        return results


def print_report(results, category):
    w = get_weights(category)
    lines = []
    lines.append(f"\n### {category}\n")
    lines.append(
        f"> 权重: 收益{w['return']:.0%} + 风险{w['risk']:.0%} + "
        f"稳定{w['stability']:.0%} + 流动{w['liquidity']:.0%} + 成本{w['cost']:.0%}\n"
    )
    lines.append("| 排名 | 代码 | 名称 | 总分 | 收益 | 风险 | 稳定 | 流动 | 成本 |")
    lines.append("|------|------|------|------|------|------|------|------|------|")
    for rank, r in enumerate(results[:50], 1):
        lines.append(
            f"| {rank} | {r['code']} | {r['name']} | {r['总分']} "
            f"| {r['收益分']} | {r['风险分']} | {r['稳定分']} "
            f"| {r['流动分']} | {r['成本分']} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", help="品类名")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--sample", type=int, default=10)
    parser.add_argument("--output", default="output/etf_v2_ranked.md")
    args = parser.parse_args()

    ev = ETFEvaluatorV2()
    etf_df = ev.get_etf_list()
    print(f"Total ETFs: {len(etf_df)}")

    # Spot数据: fund_etf_spot_em() 较慢, 有缓存时使用
    import os

    spot_cache = "data_cache/etf_eval/spot.csv"
    if os.path.exists(spot_cache):
        try:
            ev._spot_df = pd.read_csv(spot_cache)
            print(f"Loaded spot data: {len(ev._spot_df)} rows")
        except:
            print("Spot cache unreadable, using defaults")
    else:
        print(
            "No spot cache (run 'fetch-spot' first for liquidity data), using defaults"
        )

    if args.category:
        cat = args.category
        subset = etf_df[etf_df["分类"] == cat]
        codes = list(zip(subset["基金代码"], subset["基金简称"], strict=False))
        if args.sample:
            codes = codes[: args.sample]
        print(f"Evaluating {cat}: {len(codes)} ETFs")
        results = ev.batch_evaluate(codes, cat, f"output/etf_v2_{cat}.csv")
        report = print_report(results, cat)
        print(report)

    elif args.all:
        cats = etf_df["分类"].value_counts()
        all_results = {}
        for cat, cnt in cats.items():
            if cnt < 3:
                continue
            subset = etf_df[etf_df["分类"] == cat]
            codes = list(zip(subset["基金代码"], subset["基金简称"], strict=False))
            if args.sample:
                codes = codes[: min(len(codes), args.sample)]
            print(f"\n{'=' * 40}\n{cat}: {len(codes)}/{cnt}\n{'=' * 40}")
            results = ev.batch_evaluate(codes, cat)
            all_results[cat] = results

        lines = []
        lines.append("# ETF v2 Multi-Dimensional Ranking\n")
        lines.append(f"> {datetime.now().strftime('%Y-%m-%d')}\n")
        for cat in sorted(all_results.keys()):
            lines.append(print_report(all_results[cat], cat))
        with open(args.output, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"\nSaved to {args.output}")

    elif args.compare:
        cats = ["利率债ETF", "信用债ETF", "沪深300ETF", "红利ETF", "科创债ETF"]
        lines = ["# ETF v2 Comparison\n"]
        for cat in cats:
            subset = etf_df[etf_df["分类"] == cat]
            codes = list(zip(subset["基金代码"], subset["基金简称"], strict=False))[:10]
            if not codes:
                continue
            results = ev.batch_evaluate(codes, cat)
            lines.append(print_report(results, cat))
        with open("output/etf_v2_comparison.md", "w") as f:
            f.write("\n".join(lines))
        print("Saved to output/etf_v2_comparison.md")


if __name__ == "__main__":
    main()
