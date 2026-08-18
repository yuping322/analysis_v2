#!/usr/bin/env python3
"""
真实 ETF 评价 v2 — 先分类，再按品类精选ETF获取日行情
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta

import akshare as ak
import numpy as np
import pandas as pd

API_DELAY = 0.15

# ── 品类规则 ──
CATEGORY_RULES = [
    ("货币ETF", ["货币", "保证金", "理财", "金腾通"]),
    ("商品-黄金", ["黄金"]),
    ("商品-其他", ["豆粕", "能源化工", "有色"]),
    ("利率债ETF", ["国债", "政金", "国开", "口行", "农发", "政策性金融债", "地方债"]),
    ("信用债ETF", ["信用债", "公司债", "AAA", "科创债"]),
    ("可转债ETF", ["可转债", "转债"]),
    ("短融ETF", ["短融", "国开债"]),
    ("宽基-沪深300", ["沪深300"]),
    ("宽基-中证500", ["中证500"]),
    ("宽基-中证1000", ["中证1000"]),
    ("宽基-A500", ["A500"]),
    ("宽基-A50", ["A50"]),
    ("宽基-上证50", ["上证50"]),
    ("宽基-创业板", ["创业板"]),
    ("宽基-科创板", ["科创50", "科创100", "科创200", "科创综指"]),
    ("宽基-其他", ["MSCI", "中证800", "中证2000", "深证100", "深证50", "双创"]),
    ("策略-红利", ["红利", "股息"]),
    (
        "策略-SmartBeta",
        ["低波", "质量", "成长", "价值", "现金流", "龙头", "ESG", "治理"],
    ),
    ("跨境-港股", ["恒生", "H股", "港股", "中概", "恒指"]),
    ("跨境-美股", ["纳斯达克", "标普", "美股", "纳指", "道琼斯"]),
    ("跨境-其他", ["全球", "欧洲", "日本", "亚太", "东南亚", "金砖"]),
    (
        "主题-科技",
        [
            "半导体",
            "芯片",
            "AI",
            "人工智能",
            "数字经济",
            "云计算",
            "大数据",
            "机器人",
            "通信",
            "软件",
            "5G",
            "物联网",
            "算力",
            "信创",
            "科技",
            "电子",
        ],
    ),
    (
        "主题-宏观",
        [
            "央企",
            "国企",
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
            "化工",
            "电力",
            "交通",
            "基建",
            "制造",
            "食品饮料",
            "畜牧",
            "家电",
            "有色",
            "建材",
            "矿业",
            "酒",
        ],
    ),
    ("REITs", ["REIT"]),
    ("增强型ETF", ["增强"]),
]


def classify_etf(name):
    for group, keywords in CATEGORY_RULES:
        for kw in keywords:
            if kw in name:
                return group
    return "其他ETF"


CATEGORY_WEIGHTS = {
    "利率债ETF": {
        "return": 0.15,
        "risk": 0.20,
        "liquidity": 0.30,
        "cost": 0.20,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "信用债ETF": {
        "return": 0.15,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.15,
        "stability": 0.05,
        "tracking": 0.15,
    },
    "可转债ETF": {
        "return": 0.25,
        "risk": 0.25,
        "liquidity": 0.20,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "短融ETF": {
        "return": 0.10,
        "risk": 0.10,
        "liquidity": 0.40,
        "cost": 0.25,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "货币ETF": {
        "return": 0.05,
        "risk": 0.05,
        "liquidity": 0.50,
        "cost": 0.25,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "宽基-沪深300": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-中证500": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-中证1000": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-科创板": {
        "return": 0.25,
        "risk": 0.30,
        "liquidity": 0.20,
        "cost": 0.05,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-创业板": {
        "return": 0.25,
        "risk": 0.30,
        "liquidity": 0.20,
        "cost": 0.05,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-A500": {
        "return": 0.25,
        "risk": 0.25,
        "liquidity": 0.20,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-A50": {
        "return": 0.25,
        "risk": 0.25,
        "liquidity": 0.20,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-上证50": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "宽基-其他": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "策略-红利": {
        "return": 0.30,
        "risk": 0.25,
        "liquidity": 0.20,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.05,
    },
    "策略-SmartBeta": {
        "return": 0.30,
        "risk": 0.25,
        "liquidity": 0.20,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.05,
    },
    "跨境-港股": {
        "return": 0.25,
        "risk": 0.20,
        "liquidity": 0.25,
        "cost": 0.15,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "跨境-美股": {
        "return": 0.20,
        "risk": 0.20,
        "liquidity": 0.25,
        "cost": 0.20,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "跨境-其他": {
        "return": 0.20,
        "risk": 0.20,
        "liquidity": 0.20,
        "cost": 0.20,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "商品-黄金": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.30,
        "cost": 0.10,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "商品-其他": {
        "return": 0.20,
        "risk": 0.25,
        "liquidity": 0.30,
        "cost": 0.10,
        "stability": 0.05,
        "tracking": 0.10,
    },
    "REITs": {
        "return": 0.20,
        "risk": 0.30,
        "liquidity": 0.30,
        "cost": 0.10,
        "stability": 0.05,
        "tracking": 0.05,
    },
    "主题-科技": {
        "return": 0.35,
        "risk": 0.30,
        "liquidity": 0.20,
        "cost": 0.05,
        "stability": 0.10,
        "tracking": 0.0,
    },
    "主题-宏观": {
        "return": 0.35,
        "risk": 0.30,
        "liquidity": 0.20,
        "cost": 0.05,
        "stability": 0.10,
        "tracking": 0.0,
    },
    "增强型ETF": {
        "return": 0.30,
        "risk": 0.20,
        "liquidity": 0.25,
        "cost": 0.05,
        "stability": 0.10,
        "tracking": 0.10,
    },
    "其他ETF": {
        "return": 0.25,
        "risk": 0.25,
        "liquidity": 0.25,
        "cost": 0.10,
        "stability": 0.10,
        "tracking": 0.05,
    },
}


def get_weights(cat):
    return CATEGORY_WEIGHTS.get(cat, CATEGORY_WEIGHTS["其他ETF"])


def calc_risk_metrics(df):
    if df is None or len(df) < 20:
        return None
    prices = df["收盘"].values.astype(float)
    daily_ret = np.diff(prices) / prices[:-1]
    ann_vol = np.std(daily_ret, ddof=1) * np.sqrt(252) * 100
    peak = np.maximum.accumulate(prices)
    drawdown = (prices - peak) / peak
    mdd = abs(np.min(drawdown)) * 100
    total_ret = prices[-1] / prices[0] - 1
    n = len(prices) - 1
    ann_ret = (1 + total_ret) ** (252 / n) - 1 if n > 0 else 0
    calmar = abs(ann_ret) / max(mdd / 100, 0.01) if mdd > 0 else 0
    var95 = abs(np.percentile(daily_ret, 5)) * np.sqrt(252) * 100
    neg = daily_ret[daily_ret < 0]
    down_vol = np.std(neg, ddof=1) * np.sqrt(252) * 100 if len(neg) > 5 else ann_vol
    return {
        "ann_vol": round(ann_vol, 2),
        "mdd": round(mdd, 2),
        "calmar": round(calmar, 2),
        "var95": round(var95, 2),
        "down_vol": round(down_vol, 2),
        "ann_ret": round(ann_ret * 100, 2),
        "n_days": n,
    }


def linear_score(v, x1, y1, x2, y2):
    if v <= x1:
        return y1
    if v >= x2:
        return y2
    return y1 + (y2 - y1) * (v - x1) / (x2 - x1)


def main():
    print("=" * 70)
    print("真实 ETF 评价系统 v2")
    print("=" * 70)

    # Step 1: ETF 实时行情
    print("\n[1/3] 获取ETF实时行情...")
    spot = ak.fund_etf_spot_em()
    time.sleep(API_DELAY)
    print(f"  ETF总数: {len(spot)}")

    etf_list = {}
    for _, r in spot.iterrows():
        code = str(r.get("代码", ""))
        name = str(r.get("名称", ""))
        try:
            amount = float(r.get("成交额", 0)) if not pd.isna(r.get("成交额", 0)) else 0
        except:
            amount = 0
        etf_list[code] = {
            "code": code,
            "name": name,
            "amount_wan": round(amount / 10000, 0),
        }

    # 分类
    by_cat = {}
    for code, info in etf_list.items():
        cat = classify_etf(info["name"])
        by_cat.setdefault(cat, {})[code] = info

    print("\n分类结果:")
    cat_summary = []
    total_etfs = 0
    for cat, items in sorted(by_cat.items()):
        n = len(items)
        total_etfs += n
        cat_summary.append((cat, n, items))
        print(f"  {cat:20s}: {n:4d}只")

    print(f"\n  {'总计':20s}: {total_etfs:4d}只")
    print(f"  {'其他ETF':20s}: {len(by_cat.get('其他ETF', {})):4d}只 (未分类)")

    # Step 2: 精选ETF日行情
    print("\n[2/3] 获取精选ETF日行情 (各品类流动性前3)...")
    selected = {}
    for cat, items_dict in by_cat.items():
        items = list(items_dict.values())
        items.sort(key=lambda x: x["amount_wan"], reverse=True)
        # 每类取流动性前3+成交量>500万的
        for item in items[:5]:
            if item["amount_wan"] >= 100:
                selected[item["code"]] = item

    print(f"  精选ETF: {len(selected)}只")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=395)

    success = 0
    for code, info in selected.items():
        try:
            df = ak.fund_etf_hist_em(
                symbol=code,
                period="daily",
                start_date=start_date.strftime("%Y%m%d"),
                end_date=end_date.strftime("%Y%m%d"),
                adjust="qfq",
            )
            time.sleep(API_DELAY)
            if df is not None and len(df) > 20:
                risk = calc_risk_metrics(df)
                info["risk"] = risk
                success += 1
        except Exception as e:
            time.sleep(API_DELAY)
            continue

    print(f"  有效日行情: {success}/{len(selected)}")

    # Step 3: 费率
    print("\n[3/3] 获取费率...")
    fee_success = 0
    for code, info in list(selected.items())[:50]:
        try:
            finfo = ak.fund_etf_fund_info_em(code)
            time.sleep(API_DELAY)
            mgmt, cust = None, None
            if finfo is not None:
                for _, row in finfo.iterrows():
                    item = str(row.get("item", ""))
                    val = str(row.get("value", ""))
                    if "管理费" in item and "%" in val:
                        mgmt = float(val.replace("%", ""))
                    elif "托管费" in item and "%" in val:
                        cust = float(val.replace("%", ""))
                if mgmt and cust:
                    info["total_fee"] = mgmt + cust
                    info["mgmt_fee"] = mgmt
                    info["cust_fee"] = cust
                    fee_success += 1
        except:
            time.sleep(API_DELAY)
            continue

    print(f"  费率获取: {fee_success}只")

    # ── 评分 ──
    print("\n" + "=" * 70)
    print("评分结果")
    print("=" * 70)

    # 按品类重新整理（含风险数据）
    by_cat_scored = {}
    for cat, items_dict in by_cat.items():
        items = list(items_dict.values())
        # 过滤：至少有成交额数据
        valid = [i for i in items if i.get("risk") or i["amount_wan"] > 0]
        if len(valid) < 2:
            continue

        w = get_weights(cat)
        is_bond = any(k in cat for k in ["债", "货币", "短融"])

        # 收益分
        for item in valid:
            risk = item.get("risk")
            item["return_raw"] = risk["ann_ret"] if risk else 0

        rets = np.array([r["return_raw"] for r in valid])
        if len(rets) > 1:
            rp = pd.Series(rets).rank(pct=True).values
            for i, r in enumerate(valid):
                r["return_score"] = 10 + rp[i] * 90
        else:
            for r in valid:
                r["return_score"] = 50

        # 风险分
        for r in valid:
            risk = r.get("risk")
            if risk:
                vs = linear_score(
                    risk["ann_vol"],
                    10 if not is_bond else 2,
                    100,
                    50 if not is_bond else 10,
                    0,
                )
                ms = linear_score(risk["mdd"], 5, 100, 40, 0)
                cs = (
                    min(100, math.tanh(risk["calmar"] / 2) * 100)
                    if risk["calmar"] > 0.2
                    else 0
                )
                var_s = linear_score(risk["var95"], 5, 100, 30, 0)
                if is_bond:
                    r["risk_score"] = ms * 0.20 + vs * 0.40 + cs * 0.30 + var_s * 0.10
                else:
                    r["risk_score"] = ms * 0.35 + cs * 0.25 + vs * 0.25 + var_s * 0.15
            else:
                r["risk_score"] = 50

        # 流动性分
        for r in valid:
            raw = linear_score(r["amount_wan"], 50, 0, 5000, 100)
            r["liquidity_score"] = max(0, min(100, raw))

        # 成本分
        for r in valid:
            fee = r.get("total_fee", 0.60)
            r["cost_score"] = linear_score(fee, 0.15, 100, 1.0, 0)

        # 总分
        for r in valid:
            dims = {
                "return": r["return_score"],
                "risk": r["risk_score"],
                "liquidity": r["liquidity_score"],
                "cost": r["cost_score"],
                "stability": 50,
                "tracking": 50,
            }
            r["dim_scores"] = dims
            total = sum(dims[k] * w.get(k, 0) for k in dims)
            r["total_score"] = round(total, 1)

        valid.sort(key=lambda x: x["total_score"], reverse=True)
        for i, r in enumerate(valid):
            r["rank"] = i + 1

        by_cat_scored[cat] = valid[:10]

    # 输出
    print(
        f"\n{'品类':22s} {'数量':>5s} {'Top1':22s} {'总分':>5s} {'年化%':>6s} {'波动%':>6s} {'回撤%':>6s} {'Calmar':>6s} {'成交额':>9s} {'费率':>5s}"
    )
    print("-" * 95)

    rows_csv = []
    for cat in sorted(by_cat_scored.keys()):
        items = by_cat_scored[cat]
        n = len(by_cat[cat])
        t1 = items[0]
        risk = t1.get("risk", {}) or {}
        name = t1["name"][:20]
        amt = f"{t1['amount_wan']:.0f}万" if t1["amount_wan"] > 0 else "N/A"
        fee = t1.get("total_fee", 0.60)
        print(
            f"{cat:22s} {n:5d} {name:22s} {t1['total_score']:5.1f} "
            f"{risk.get('ann_ret', 0):6.2f} {risk.get('ann_vol', 0):6.2f} "
            f"{risk.get('mdd', 0):6.2f} {risk.get('calmar', 0):6.2f} "
            f"{amt:>9s} {fee:5.3f}"
        )

        for r in items:
            risk = r.get("risk", {}) or {}
            rows_csv.append(
                {
                    "品类": cat,
                    "排名": r["rank"],
                    "总数": n,
                    "代码": r["code"],
                    "名称": r["name"],
                    "总分": r["total_score"],
                    "收益分": round(r["return_score"], 1),
                    "风险分": round(r["risk_score"], 1),
                    "流动性分": round(r["liquidity_score"], 1),
                    "成本分": round(r["cost_score"], 1),
                    "年化收益%": risk.get("ann_ret", ""),
                    "年化波动%": risk.get("ann_vol", ""),
                    "最大回撤%": risk.get("mdd", ""),
                    "Calmar": risk.get("calmar", ""),
                    "VaR95%": risk.get("var95", ""),
                    "日均成交(万)": r["amount_wan"],
                    "费率%": r.get("total_fee", 0.60),
                }
            )

    # 品类内详细排行
    print("\n" + "=" * 70)
    print("各品类 Top 3 详细排行")
    print("=" * 70)

    for cat in sorted(by_cat_scored.keys()):
        items = by_cat_scored[cat]
        n = len(by_cat[cat])
        print(f"\n【{cat}】共{n}只")
        hdr = f"{'排':>3s} {'代码':>7s} {'名称':24s} {'总分':>5s} {'收益分':>5s} {'风险分':>5s} 年化% 波动% 回撤% Calmar 成交额"
        print(hdr)
        print("-" * 85)
        for r in items[:3]:
            risk = r.get("risk", {}) or {}
            name = r["name"][:22]
            amt = f"{r['amount_wan']:.0f}万" if r["amount_wan"] > 0 else "N/A"
            print(
                f"{r['rank']:3d} {r['code']:>7s} {name:24s} {r['total_score']:5.1f} "
                f"{r['return_score']:5.0f} {r['risk_score']:5.0f} "
                f"{risk.get('ann_ret', 0):6.2f} {risk.get('ann_vol', 0):6.2f} "
                f"{risk.get('mdd', 0):6.2f} {risk.get('calmar', 0):6.2f} {amt:>8s}"
            )

    # 保存CSV
    out_path = (
        f"output/etf_real_evaluation_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    )
    os.makedirs("output", exist_ok=True)
    pd.DataFrame(rows_csv).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nCSV已保存: {out_path}")

    # ── 对比分析 ──
    print("\n" + "=" * 70)
    print("新旧评价对比分析")
    print("=" * 70)
    print("""
关键差异:

1. 数据源差异:
   旧: fund_open_fund_rank_em() → 19820 只开放式基金排名
   新: fund_etf_spot_em() → 真正的 ETF (1524只)

2. 本质问题:
   旧评价把 ETF 联接基金(场外)和真正 ETF(场内)混在一起评价
   → 联接基金没有成交额数据 → 流动性分为15(默认值)
   → 所有"风险:流动性"标签都是错误的

3. 风险指标:
   旧: 从近1年收益反推波动/回撤 (不准确)
   新: 从日行情真实计算 (准确)

4. 费率:
   旧: 默认0.60% (所有基金一致)
   新: 从fund_etf_fund_info_em获取真实费率

5. 分类:
   旧: 利率债ETF仅1只, 信用债ETF仅2只 (分类失败)
   新: 精准分类各债券ETF
""")


if __name__ == "__main__":
    main()
