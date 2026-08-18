#!/usr/bin/env python3
"""
基金/ETF 多维度评价系统 v2

改进点 vs 原 trade_score（阿里云FC）：
  1. ✅ 使用所有时间段（1月、3月、6月、1年、3年、5年 + 年度数据）
  2. ✅ 多维评价：收益 + 风险控制 + 效率(Calmar) + 一致性
  3. ✅ 同组内 z-score 标准化
  4. ✅ 不再用历史最大回撤惩罚当前表现

Usage:
    uv run python scripts/eval_fund_score.py                    # 快速demo
    uv run python scripts/eval_fund_score.py --category 债券型   # 指定类别
"""

import sys
import time
import warnings
from datetime import datetime

import akshare as ak
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ====================================================================
# 1. 原始评分（复现FC函数）—— 供对比
# ====================================================================


def preprocess_rank(df: pd.DataFrame) -> pd.DataFrame:
    def parse_rank(x):
        try:
            n, d = str(x).split("/")
            return int(n) / int(d) * 100
        except:
            return None

    df = df.copy()
    df["rank%"] = df["周期收益同类排名"].apply(parse_rank)
    return df


def trade_score_original(df: pd.DataFrame, penalty=-30) -> float:
    df = preprocess_rank(df)
    ytd = df[df["周期"] == "今年以来"]
    if ytd.empty:
        return 0
    ytd = ytd.iloc[0]
    ly = str(datetime.today().year - 1)
    last = df[df["周期"] == ly]
    if last.empty:
        last = df[df["周期"] == "成立以来"]
    if last.empty:
        last = ytd
    last = last.iloc[0]

    def s1(r):
        return r["本产品区间收益"] - 0.5 * r["本产品最大回撒"]

    S_ytd, S_last = s1(ytd), s1(last)
    S_raw = 0.7 * S_ytd + 0.3 * S_last

    # rank penalty
    dy = ytd["rank%"] / 100 if pd.notna(ytd["rank%"]) else None
    dl = last["rank%"] / 100 if pd.notna(last["rank%"]) else None
    if dy and dl and dy > 0.5 and dl > 0.5:
        S_raw += penalty

    ny = df[~df["周期"].isin(["成立以来", "今年以来"])]["周期"].nunique()
    if ny < 2:
        S_raw *= np.sqrt(1 / 5)

    mdd = df["本产品最大回撒"].max() if "本产品最大回撒" in df else 0
    S_raw -= 0.3 * mdd

    fs = np.tanh(S_raw / 50) * 100
    return float(min(95, max(0, round(fs, 1))))


# ====================================================================
# 2. 改进评分
# ====================================================================

PERIOD_WEIGHTS = {
    "近1月": 1.0,
    "近3月": 0.9,
    "近6月": 0.8,
    "近1年": 0.7,
    "近3年": 0.5,
    "近5年": 0.3,
}


def annual_w(y: str) -> float:
    try:
        age = datetime.today().year - int(y)
        return max(0.05, np.exp(-age * 0.3))
    except:
        return 0.1


def compute_metrics(df: pd.DataFrame) -> dict:
    """从成就数据计算各维度指标"""
    df = preprocess_rank(df)
    periodic = df[df["周期"].isin(PERIOD_WEIGHTS)]
    annual = df[~df["周期"].isin([*list(PERIOD_WEIGHTS), "成立以来"])]
    ytd = df[df["周期"] == "今年以来"]
    ytd = ytd.iloc[0] if not ytd.empty else None

    if periodic.empty:
        return dict.fromkeys(
            ["ret", "risk_dd", "calmar", "consistency", "rank_trend"], 0
        )

    # --- 收集所有 period 数据 ---
    rows = []
    for _, r in periodic.iterrows():
        w = PERIOD_WEIGHTS.get(r["周期"], 0.5)
        rows.append(
            {
                "ret": r["本产品区间收益"],
                "dd": r["本产品最大回撒"],
                "rank": r["rank%"],
                "w": w,
                "label": r["周期"],
            }
        )

    if ytd is not None:
        rows.append(
            {
                "ret": ytd["本产品区间收益"],
                "dd": ytd["本产品最大回撒"],
                "rank": ytd["rank%"],
                "w": 1.0,
                "label": "ytd",
            }
        )

    for _, r in annual.iterrows():
        p = r["周期"]
        ret, dd = r["本产品区间收益"], r["本产品最大回撒"]
        if pd.notna(ret) and p.isdigit() and 2019 <= int(p) <= datetime.today().year:
            rows.append(
                {"ret": ret, "dd": dd, "rank": r["rank%"], "w": annual_w(p), "label": p}
            )

    # 过滤 NaN
    rows = [r for r in rows if pd.notna(r["ret"])]

    total_w = sum(r["w"] for r in rows) or 1

    # D1: 加权回报
    w_ret = sum(r["ret"] * r["w"] for r in rows) / total_w

    # D2: 加权回撤（反转）
    dd_rows = [r for r in rows if pd.notna(r["dd"]) and r["dd"] > 0]
    w_dd = (
        sum(r["dd"] * r["w"] for r in dd_rows) / sum(r["w"] for r in dd_rows)
        if dd_rows
        else 0
    )

    # D3: Calmar 效率
    cal_rows = [r for r in rows if pd.notna(r["dd"]) and r["dd"] > 0.01]
    w_cal = (
        sum((r["ret"] / r["dd"]) * r["w"] for r in cal_rows)
        / sum(r["w"] for r in cal_rows)
        if cal_rows
        else 0
    )

    # D4: 一致性
    ann_rets = [
        r["ret"]
        for r in rows
        if r["label"].isdigit() and 2019 <= int(r["label"]) <= datetime.today().year
    ]
    consistency = -np.std(ann_rets) if len(ann_rets) >= 2 else 0

    # Ranking trend
    rank_rows = [
        (r["label"], r["rank"])
        for r in rows
        if r["label"] in PERIOD_WEIGHTS and pd.notna(r["rank"])
    ]
    rank_trend = 0
    if len(rank_rows) >= 4:
        sort_by_rank = sorted(rank_rows, key=lambda x: PERIOD_WEIGHTS.get(x[0], 0))
        older_avg = np.mean([r[1] for r in sort_by_rank[:2]])
        recent_avg = np.mean([r[1] for r in sort_by_rank[-2:]])
        rank_trend = older_avg - recent_avg  # positive = improving

    return {
        "ret": w_ret,
        "risk_dd": w_dd,
        "calmar": w_cal,
        "consistency": consistency,
        "rank_trend": rank_trend,
        "_rows": rows,
    }


def improved_score_solo(df: pd.DataFrame) -> tuple:
    """
    独立评价（无同类对比）。
    返回 (score_0_100, metrics_dict)
    """
    m = compute_metrics(df)

    # 对于独立评价，用 sigmoid 压缩各指标后组合
    # 收益: sigmoid(ret/20)  — 20%收益在中间
    ret_score = 1 / (1 + np.exp(-m["ret"] / 20))
    # 风险: 回撤越小越好
    risk_score = 1 / (1 + np.exp(m["risk_dd"] / 5 - 2))  # 5%回撤时中间
    # 效率: Calmar > 2 比较好
    eff_score = 1 / (1 + np.exp(-m["calmar"] / 2))
    # 一致性
    cons_score = 1 / (1 + np.exp(m["consistency"] / 20 + 1))  # 标准偏差>20不好

    composite = (
        0.30 * ret_score + 0.25 * risk_score + 0.25 * eff_score + 0.20 * cons_score
    )

    score = round(composite * 100, 1)
    return score, m


def improved_score_peergroup(df: pd.DataFrame, peers: list) -> tuple:
    """
    同类内 z-score 标准化后打分。
    """
    m = compute_metrics(df)
    peer_df = pd.DataFrame(peers)

    z = {}
    for key in ["ret", "risk_dd", "calmar", "consistency", "rank_trend"]:
        vals = peer_df[key].values
        mu, sigma = np.nanmean(vals), np.nanstd(vals)
        z[key] = (m[key] - mu) / sigma if sigma > 0 else 0

    # risk_dd 反转（低=好）
    z["risk_dd"] = -z["risk_dd"]
    z["consistency"] = -z["consistency"]  # 负std=好

    composite_z = (
        0.30 * z["ret"]
        + 0.20 * z["risk_dd"]
        + 0.25 * z["calmar"]
        + 0.15 * z["consistency"]
        + 0.10 * z["rank_trend"]
    )

    score_100 = 100 / (1 + np.exp(-composite_z * 1.2))
    return round(float(score_100), 1), m


# ====================================================================
# 3. 工具函数
# ====================================================================

_FUND_NAME_CACHE = None


def get_fund_name(code: str) -> str:
    global _FUND_NAME_CACHE
    if _FUND_NAME_CACHE is None:
        try:
            fr = pd.read_parquet(
                "data_cache/market_data/meta/fund_rank/fund_rank.parquet"
            )
            _FUND_NAME_CACHE = dict(
                zip(fr["基金代码"].astype(str).str.zfill(6), fr["基金简称"], strict=False)
            )
        except:
            _FUND_NAME_CACHE = {}
    return _FUND_NAME_CACHE.get(code.zfill(6), code)


def fetch_achievement(code: str) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            df = ak.fund_individual_achievement_xq(code)
            if df is not None and len(df) > 0:
                return df
        except Exception as e:
            if attempt == 2:
                print(f"  ⚠ [{code}] 获取失败: {e}", file=sys.stderr)
            time.sleep(0.5)
    return None


def fund_category_from_name(name: str) -> str:
    """从名称粗分类"""
    n = name or ""
    # 债券
    for kw in [
        "国债",
        "债券",
        "信用",
        "利率",
        "国开",
        "可转债",
        "政金",
        "地方债",
        "城投债",
        "中短债",
        "短融",
    ]:
        if kw in n:
            return "债券型"
    for kw in ["货币", "同业"]:
        if kw in n:
            return "货币型"
    for kw in ["黄金", "商品"]:
        if kw in n:
            return "商品型"
    for kw in ["REIT"]:
        if kw in n:
            return "REITs"
    for kw in ["纳斯达克", "标普", "纳指", "美股", "道琼斯"]:
        if kw in n:
            return "跨境-美股"
    for kw in ["港股", "恒生", "H股", "中概", "互联"]:
        if kw in n:
            return "跨境-港股"
    for kw in ["红利", "股息"]:
        if kw in n:
            return "策略-红利"
    for kw in ["低波", "动量", "成长", "价值", "质量", "现金流"]:
        if kw in n:
            return "策略-SmartBeta"
    for kw in [
        "科技",
        "芯片",
        "半导体",
        "AI",
        "人工智能",
        "机器人",
        "云计算",
        "大数据",
        "5G",
        "通信",
    ]:
        if kw in n:
            return "主题-科技"
    for kw in ["光伏", "新能源", "碳中和", "环保", "ESG", "电池", "风电"]:
        if kw in n:
            return "主题-宏观"
    for kw in [
        "沪深300",
        "中证500",
        "中证800",
        "创业板",
        "科创50",
        "上证50",
        "MSCI",
        "A50",
        "双创",
        "1000",
        "2000",
        "180",
    ]:
        if kw in n:
            return "宽基"
    for kw in [
        "证券",
        "银行",
        "保险",
        "地产",
        "基建",
        "军工",
        "消费",
        "医药",
        "医疗",
        "食品",
        "有色",
        "钢铁",
        "煤炭",
    ]:
        if kw in n:
            return "主题-行业"
    return "混合型"


# ====================================================================
# 4. Demo
# ====================================================================

REPRESENTATIVE_CODES = [
    # 宽基
    "510300",
    "159915",
    "510050",
    "588000",
    "512100",
    # 策略
    "510880",
    "515180",
    # 跨境
    "513100",
    "513050",
    "159920",
    # 债券+货币
    "511010",
    "511880",
    "159650",
    # 商品
    "159934",
    "518880",
    # 主题
    "159995",
    "515050",
    "512880",
    # 主动基金
    "001480",
]


def demo_compare(codes: list[str] = None):
    """对比新旧评分方法"""
    if codes is None:
        codes = REPRESENTATIVE_CODES

    print(f"\n{'=' * 120}")
    print(
        f"{'代码':<8} {'名称':<28} {'类别':<14} {'原始分':<8} {'新评分':<8} {'年化回报':<10} {'加权回撤':<10} {'Calmar':<8}"
    )
    print(f"{'-' * 120}")

    results = []
    for i, code in enumerate(codes):
        ach = fetch_achievement(code)
        if ach is None:
            print(
                f"{code:<8} {'(获取失败)':<28} {'':<14} {'N/A':<8} {'N/A':<8} {'':<10} {'':<10} {'':<8}"
            )
            continue

        orig = trade_score_original(ach)
        new_score, metrics = improved_score_solo(ach)
        name = get_fund_name(code)
        cat = fund_category_from_name(name)

        results.append(
            {
                "code": code,
                "name": name,
                "category": cat,
                "original": orig,
                "new": new_score,
                "return": round(metrics["ret"], 2),
                "risk_dd": round(metrics["risk_dd"], 2),
                "calmar": round(metrics["calmar"], 2),
            }
        )

        print(
            f"{code:<8} {name[:26]:<28} {cat:<14} {orig:<8} {new_score:<8} "
            f"{metrics['ret']:<10.1f} {metrics['risk_dd']:<10.1f} {metrics['calmar']:<8.1f}"
        )

        if (i + 1) % 3 == 0:
            print()  # visual break
        time.sleep(0.3)

    print(f"{'=' * 120}\n")

    df = pd.DataFrame(results)

    # Category summary
    print("=== 按类别汇总（改进评分）===")
    for cat in df["category"].unique():
        sub = df[df["category"] == cat].sort_values("new", ascending=False)
        top = sub.iloc[0]
        print(
            f"  {cat}: top={top['name']}({top['code']}) → 新{top['new']} 原{top['original']}"
        )

    print()
    print("=== 新评分 Top 5 ===")
    for _, r in df.sort_values("new", ascending=False).head(5).iterrows():
        print(f"  {r['code']} {r['name']}: 新{r['new']} (原{r['original']})")

    print()
    print("=== 新旧评分差异大（改进分显著提升）===")
    df["delta"] = df["new"] - df["original"]
    for _, r in df.sort_values("delta", ascending=False).head(5).iterrows():
        print(
            f"  {r['code']} {r['name']}: 新{r['new']} 原{r['original']} Δ+{r['delta']:.0f}"
        )

    return df


def scan_category(category: str, max_funds: int = 30):
    """扫描指定类别的基金"""
    fr = pd.read_parquet("data_cache/market_data/meta/fund_rank/fund_rank.parquet")
    codes = fr["基金代码"].astype(str).str.zfill(6).unique()

    found = []
    for code in codes[:200]:
        name = get_fund_name(code)
        cat = fund_category_from_name(name)
        if cat == category:
            found.append((code, name))
        if len(found) >= max_funds:
            break

    print(f"Found {len(found)} funds in {category}")
    if not found:
        return

    # Collect peer metrics for z-scoring
    peer_metrics = []
    achievements = {}
    for code, name in found:
        ach = fetch_achievement(code)
        if ach is not None:
            m = compute_metrics(ach)
            peer_metrics.append(m)
            achievements[code] = (ach, m, name)
        time.sleep(0.3)

    if not achievements:
        return

    print(f"\n{'=' * 120}")
    print(
        f"{'代码':<8} {'名称':<28} {'原始分':<8} {'新(独立)':<8} {'新(同类z)':<8} {'回报':<8} {'回撤':<8} {'Calmar':<8}"
    )
    print(f"{'-' * 120}")

    rows = []
    for code in [c for c, _ in found if c in achievements]:
        ach, m, name = achievements[code]
        orig = trade_score_original(ach)
        solo, _ = improved_score_solo(ach)
        peer_z, _ = improved_score_peergroup(ach, peer_metrics)
        rows.append(
            {
                "code": code,
                "name": name,
                "orig": orig,
                "solo": solo,
                "peer_z": peer_z,
                "ret": round(m["ret"], 1),
                "dd": round(m["risk_dd"], 1),
                "cal": round(m["calmar"], 1),
            }
        )

    for r in sorted(rows, key=lambda x: x["peer_z"], reverse=True):
        print(
            f"{r['code']:<8} {r['name'][:26]:<28} {r['orig']:<8} {r['solo']:<8} "
            f"{r['peer_z']:<8} {r['ret']:<8} {r['dd']:<8} {r['cal']:<8}"
        )

    print(f"{'=' * 120}")

    # Save
    today = datetime.now().strftime("%Y%m%d")
    out = pd.DataFrame(rows)
    out.to_csv(
        f"data_cache/temp/reports/fund_eval_{category}_{today}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"\nSaved to fund_eval_{category}_{today}.csv")


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--category", type=str, default=None, help="Scan specific category"
    )
    parser.add_argument("--max", type=int, default=30)
    args = parser.parse_args()

    if args.category:
        scan_category(args.category, max_funds=args.max)
    else:
        demo_compare()
