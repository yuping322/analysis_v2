"""
主动基金评价器
基于雪球API的多周期数据做多维度打分
"""

import time
from datetime import datetime

import akshare as ak
import numpy as np
import pandas as pd


class FundEvaluator:
    """主动基金评价器：多周期、多维度打分"""

    def __init__(self):
        self.price_weight = {
            "今年以来": 0.30,
            "近1年": 0.25,
            "近3年": 0.15,
            "近5年": 0.10,
            "近3月": 0.10,
            "近6月": 0.10,
        }

    def fetch(self, fund_code):
        """获取雪球业绩数据"""
        try:
            return ak.fund_individual_achievement_xq(fund_code)
        except Exception as e:
            return None

    def parse_rank(self, x):
        """解析 '1359/4238' 为排名百分比（越小越好）"""
        try:
            num, denom = x.split("/")
            return int(num) / int(denom)
        except:
            return None

    def score(self, df):
        """
        多维度打分

        维度1: 收益表现（50分）— 多周期加权收益
        维度2: 排名表现（20分）— 同类排名百分位（越小越好）
        维度3: 风险控制（20分）— 最大回撤惩罚
        维度4: 稳定性（10分）— 各周期排名一致性
        """
        if df is None or df.empty:
            return None, {}

        df1 = df.copy()
        df1["rank_pct"] = df1["周期收益同类排名"].apply(self.parse_rank)

        # === 维度1: 收益表现 (50分) ===
        ret_score = 0
        ret_detail = {}
        for period, w in self.price_weight.items():
            row = df1[df1["周期"] == period]
            if not row.empty:
                r = row.iloc[0]["本产品区间收益"]
                if pd.notna(r):
                    ret_score += r * w
                    ret_detail[period] = r

        # === 维度2: 排名表现 (20分) ===
        rank_scores = []
        for period in ["今年以来", "近1年", "近3年", "近3月", "近6月"]:
            row = df1[df1["周期"] == period]
            if not row.empty:
                rp = row.iloc[0]["rank_pct"]
                if pd.notna(rp):
                    # rank_pct 是 0~1，越小越好
                    # 转成0~20分: 排名前10%得满分，后10%得0
                    rank_scores.append(max(0, min(20, 20 * (1 - rp * 2.5))))

        rank_dim = np.mean(rank_scores) if rank_scores else 0

        # === 维度3: 风险控制 (20分) ===
        max_dd = df1["本产品最大回撒"].max() if "本产品最大回撒" in df1 else 0
        if pd.isna(max_dd):
            max_dd = 0
        # 回撤<5%不扣分, 回撤>40%扣到0
        dd_score = max(0, 20 * (1 - max_dd / 40))

        # === 维度4: 稳定性 (10分) ===
        yearly_cols = [
            str(y)
            for y in range(datetime.today().year - 1, datetime.today().year - 4, -1)
        ]
        yearly_ranks = []
        for col in yearly_cols:
            row = df1[df1["周期"] == col]
            if not row.empty:
                rp = row.iloc[0]["rank_pct"]
                if pd.notna(rp):
                    yearly_ranks.append(rp)

        if len(yearly_ranks) >= 2:
            # 排名波动越小越稳定
            rank_std = np.std(yearly_ranks)
            stability = max(0, 10 * (1 - rank_std * 3))
        else:
            # 历史短，给保守分数
            stability = 5

        # === 汇总 ===
        # 收益分需要压缩（股票基金-50%~+100%很正常）
        # 用tanh压缩到0~50范围
        ret_dim = max(0, np.tanh(ret_score / 40) * 50)

        total = ret_dim + rank_dim + dd_score + stability

        detail = {
            "收益分": round(ret_dim, 1),
            "排名分": round(rank_dim, 1),
            "风险分": round(dd_score, 1),
            "稳定分": round(stability, 1),
            "总分": round(total, 1),
            "近期收益": ret_detail,
            "最大回撤": max_dd,
        }

        return round(total, 1), detail

    def classify(self, detail):
        """基于打分的星级/推荐"""
        score = detail["总分"]
        if score >= 75:
            return "⭐⭐⭐⭐⭐", "强烈推荐"
        if score >= 60:
            return "⭐⭐⭐⭐", "推荐"
        if score >= 45:
            return "⭐⭐⭐", "一般"
        if score >= 30:
            return "⭐⭐", "谨慎"
        return "⭐", "回避"


def batch_evaluate(fund_codes, names=None, delay=1.5, max_workers=50):
    """
    批量评价
    fund_codes: 基金代码列表（纯数字）
    names: 对应的名称列表
    """
    ev = FundEvaluator()
    results = []
    total = len(fund_codes)

    for i, code in enumerate(fund_codes):
        try:
            df = ev.fetch(code)
            s, detail = ev.score(df)
            star, rec = ev.classify(detail)
            name = names[i] if names and i < len(names) else ""
            results.append(
                {
                    "code": code,
                    "name": name,
                    "score": s,
                    "star": star,
                    "推荐": rec,
                    "detail": detail,
                }
            )
            if (i + 1) % 10 == 0 or i == total - 1:
                print(f"进度: {i + 1}/{total}, 当前: {code} {name} → {s}分 {star}")
            time.sleep(delay)
        except Exception as e:
            results.append(
                {
                    "code": code,
                    "name": names[i] if names else "",
                    "score": None,
                    "error": str(e)[:50],
                }
            )
            time.sleep(delay)

    return results


if __name__ == "__main__":
    # 测试
    ev = FundEvaluator()
    for code in ["110011", "000001", "000311", "008283"]:
        df = ev.fetch(code)
        s, detail = ev.score(df)
        star, rec = ev.classify(detail)
        print(f"{code}: {s}分 {star} {rec}")
        print(f"  明细: {detail}")
        time.sleep(1)
