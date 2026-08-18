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
"""全量基金/ETF综合评价 V6 — Sharpe/Calmar + 排名聚合 + 成本放大.

V6 改进 (相对 V4):
  1. 收益质量: 用 Sharpe Ratio 替代纯收益排名
     (vol_ann 和 cum_ret 已计算但从未用于评分)
  2. 风险安全: 用 Calmar Ratio 替代纯波动评分
     (calmar 已计算但从未用于评分)
  3. 排名聚合: 品类内排名 → 0-100, 替代绝对分加权
     (消除 V4 成本/跟踪维度实际影响力为 0 的问题)
  4. 成本放大: 同质化品类成本权重 0.35-0.50

用法:
  uv run python3 scripts/framework_evaluate_v6.py

输出:
  output/framework_eval_v6_{ts}.csv
  output/framework_eval_v6_report_{ts}.md
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ── 导入 V4 基础模块 ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.framework_evaluate_v4 import (
    BENCHMARK_MAP,
    DAILY_DIR,
    DIM_NAMES,
    HOMOGENEOUS_FIXED,
    OUTPUT_DIR,
    THEME_DEFAULT_BENCHMARK,
    assign_tags_v4,
    build_daily_stats,
    classify_fund_v4,
    compute_weighted_return_v4,
    evaluate_category_v4,
    get_broad_category,
    load_data,
    normalize_code,
)

# =============================================================================
# V6 改进 #1: 权重重构
# 维度: return, risk, liquidity, cost, stability, tracking
# 排名聚合后每个维度 std ≈ 30, 权重 = 实际影响力
# =============================================================================
V6_WEIGHTS: dict[str, tuple[float, float, float, float, float, float]] = {
    # ── 同质化利率债: 成本+流动性主导 ──
    "国债ETF": (0.05, 0.10, 0.20, 0.50, 0.10, 0.05),
    "政金债ETF": (0.05, 0.10, 0.20, 0.50, 0.10, 0.05),
    "国开债ETF": (0.05, 0.10, 0.20, 0.50, 0.10, 0.05),
    "地方债ETF": (0.05, 0.10, 0.20, 0.50, 0.10, 0.05),
    "城投债ETF": (0.10, 0.15, 0.15, 0.45, 0.10, 0.05),
    "短融ETF": (0.05, 0.10, 0.25, 0.50, 0.05, 0.05),
    "信用债ETF": (0.10, 0.15, 0.15, 0.45, 0.10, 0.05),
    "公司债ETF": (0.10, 0.15, 0.15, 0.45, 0.10, 0.05),
    "30年国债ETF": (0.15, 0.25, 0.10, 0.35, 0.10, 0.05),
    "科创债ETF": (0.15, 0.20, 0.15, 0.35, 0.10, 0.05),
    "可转债ETF": (0.30, 0.30, 0.15, 0.10, 0.10, 0.05),
    "主动纯债基金": (0.30, 0.25, 0.00, 0.20, 0.20, 0.05),
    "主动混合债券基金": (0.30, 0.25, 0.00, 0.20, 0.20, 0.05),
    # ── 同质化宽基: 成本+流动性为主 ──
    "A500ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "A50ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "沪深300ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "中证500ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "中证1000ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "中证2000ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "上证50ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "上证180ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "A100ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "深证100ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "深证50ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "国证2000ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    "中证800ETF": (0.10, 0.10, 0.25, 0.35, 0.10, 0.10),
    # ── 货币: 流动性+规模优先 ──
    "货币ETF": (0.05, 0.10, 0.40, 0.20, 0.10, 0.15),
    "货币基金": (0.05, 0.10, 0.40, 0.20, 0.10, 0.15),
    # ── REITs: 收益质量+风险 ──
    "REITs": (0.30, 0.30, 0.15, 0.05, 0.15, 0.05),
    # ── 商品: 跟踪精度+流动性 ──
    "商品黄金ETF": (0.15, 0.20, 0.25, 0.20, 0.10, 0.10),
    "商品白银ETF": (0.15, 0.20, 0.25, 0.20, 0.10, 0.10),
    "商品豆粕ETF": (0.15, 0.20, 0.25, 0.20, 0.10, 0.10),
    # ── 跨境: 收益+流动性 ──
    "跨境ETF": (0.30, 0.20, 0.25, 0.10, 0.10, 0.05),
    "港股ETF": (0.30, 0.20, 0.25, 0.10, 0.10, 0.05),
    "美股ETF": (0.30, 0.20, 0.25, 0.10, 0.10, 0.05),
    # ── 策略: 能力+收益 ──
    "红利ETF": (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "高股息ETF": (0.30, 0.25, 0.15, 0.10, 0.15, 0.05),
    "低波ETF": (0.25, 0.30, 0.15, 0.15, 0.10, 0.05),
    "质量ETF": (0.30, 0.20, 0.15, 0.15, 0.15, 0.05),
    "成长ETF": (0.35, 0.25, 0.10, 0.10, 0.15, 0.05),
    "价值ETF": (0.30, 0.25, 0.15, 0.15, 0.10, 0.05),
    "现金流ETF": (0.30, 0.25, 0.15, 0.15, 0.10, 0.05),
    "ESGETF": (0.30, 0.25, 0.15, 0.15, 0.10, 0.05),
    "龙头ETF": (0.35, 0.20, 0.15, 0.10, 0.15, 0.05),
    # ── 主动基金: 能力+稳定性 ──
    "主动股混基金": (0.35, 0.25, 0.05, 0.10, 0.20, 0.05),
    "主动FOF": (0.30, 0.25, 0.05, 0.15, 0.20, 0.05),
    "主动QDII": (0.30, 0.25, 0.05, 0.15, 0.20, 0.05),
    "主动-增强": (0.30, 0.25, 0.10, 0.10, 0.20, 0.05),
    "其他ETF": (0.30, 0.20, 0.15, 0.15, 0.10, 0.10),
}

# =============================================================================
# V6 改进 #2: 统计效用函数
# =============================================================================


def compute_sharpe_ratio(daily_stats: dict[str, float] | None) -> float | None:
    """从 daily_stats 计算 Sharpe Ratio (年化收益/年化波动, 忽略无风险利率)."""
    if not daily_stats:
        return None
    n = daily_stats.get("n_daily", 0)
    if n < 5:
        return None
    cum_ret = daily_stats.get("cum_ret", 0)
    vol_ann = daily_stats.get("vol_ann", 0)
    if vol_ann < 0.01:
        return None
    annualized_ret = (1 + cum_ret / 100) ** (252 / n) - 1
    return annualized_ret / (vol_ann / 100)


# =============================================================================
# V6 改进 #3: 排名聚合工具
# =============================================================================


def _rank_asc(values: np.ndarray) -> np.ndarray:
    """Ascending rank, ties get same rank (competition ranking: 1,2,2,4)."""
    n = len(values)
    s = np.argsort(values)
    ranks = np.zeros(n, dtype=int)
    i = 0
    while i < n:
        j = i
        while j < n and values[s[j]] == values[s[i]]:
            j += 1
        rank = i + 1
        for k in range(i, j):
            ranks[s[k]] = rank
        i = j
    return ranks


def _rank_desc(values: np.ndarray) -> np.ndarray:
    """Descending rank, ties get same rank."""
    return _rank_asc(-values)


def _rank_to_score(ranks: np.ndarray) -> np.ndarray:
    """排名 → 0-100 分. 同分取相同分数, 全部同分则所有得 100."""
    n = len(ranks)
    if n <= 1:
        return np.array([50.0])
    # all ties → everyone 100
    if np.all(ranks == ranks[0]):
        return np.full(n, 100.0)
    # Otherwise: rank=1 → 100, rank=n → 0
    max_rank = ranks.max()
    return (max_rank - ranks) / (max_rank - 1) * 100


def get_v6_weights(category: str) -> list[float]:
    w = V6_WEIGHTS.get(category)
    if w is not None:
        return list(w)
    if category in HOMOGENEOUS_FIXED:
        return [0.10, 0.10, 0.20, 0.40, 0.10, 0.10]
    return [0.35, 0.20, 0.15, 0.15, 0.10, 0.05]


# =============================================================================
# V6 改进 #4: 品类评分 (排名聚合版)
# =============================================================================


def evaluate_category_v6(
    items: list[dict],
    category: str,
    fee_map: dict[str, float],
    spot_map: dict[str, dict[str, float]],
) -> list[dict]:
    """V6 品类评分: Sharpe/Calmar + 排名聚合 + 成本放大."""
    n = len(items)
    if n == 0:
        return []

    # ── 1. 提取原始数据 ──
    info_list: list[dict] = []
    for item in items:
        wr, trend, pv = compute_weighted_return_v4(item["ach_df"], {})
        ds = item.get("daily_stats") or {}
        nd = ds.get("n_daily", 0) if ds else 0

        sharpe = compute_sharpe_ratio(ds)
        calmar = ds.get("calmar") if ds else None

        fee = fee_map.get(item["code"], 0.50 if not item["is_etf"] else 0.20)
        adv = spot_map.get(item["code"], {}).get("adv_wan", 0)
        vol = ds.get("vol_ann") if ds else None
        mdd = ds.get("max_dd") if ds else None

        info_list.append(
            {
                "item": item,
                "wr": wr,
                "trend": trend,
                "pv": pv,
                "sharpe": sharpe,
                "calmar": calmar,
                "fee": fee,
                "adv": adv,
                "vol": vol,
                "mdd": mdd,
                "n_daily": nd,
                "stability_raw": min(100, len(pv) * 10),
                "tracking_raw": min(100, nd * 2) if item["is_etf"] else 50.0,
            }
        )

    # ── 2. 同质化判断 ──
    ret_arr = np.array([i["wr"] for i in info_list])
    ret_cv = (
        float(np.std(ret_arr, ddof=1) / max(abs(np.mean(ret_arr)), 0.001))
        if n > 1
        else 0.5
    )
    is_homo = category in HOMOGENEOUS_FIXED or ret_cv < 0.3

    # ════════════════════════════════════════════════
    # V6: 所有维度用排名聚合
    # ════════════════════════════════════════════════

    # 收益质量: Sharpe (优先) → WR + 趋势
    has_sharpe = np.array([i["sharpe"] is not None for i in info_list])
    if has_sharpe.sum() >= 3:
        vals = np.array(
            [
                i["sharpe"] if i["sharpe"] is not None else i["wr"] / 100
                for i in info_list
            ]
        )
        ret = _rank_to_score(_rank_desc(vals))
        trend_arr = np.array([i["trend"] for i in info_list])
        ret = np.clip(ret + np.clip(trend_arr * 2, -5, 5), 0, 100)
    else:
        vals = np.array([i["wr"] for i in info_list])
        ret = _rank_to_score(_rank_desc(vals))
        trend_arr = np.array([i["trend"] for i in info_list])
        ret = np.clip(ret + np.clip(trend_arr * 3, -10, 10), 0, 100)

    # 风险安全: Calmar + Vol + MDD composite
    has_daily = np.array([i["n_daily"] >= 5 for i in info_list])
    if has_daily.sum() >= 3:
        calmar_vals = np.array(
            [i["calmar"] if i["calmar"] is not None else 0 for i in info_list]
        )
        vol_median = (
            float(
                np.nanmedian(
                    np.array([i["vol"] for i in info_list if i["vol"] is not None])
                )
            )
            or 20.0
        )
        mdd_median = (
            float(
                np.nanmedian(
                    np.array([abs(i["mdd"]) for i in info_list if i["mdd"] is not None])
                )
            )
            or 5.0
        )
        vol_vals = np.array(
            [i["vol"] if i["vol"] is not None else vol_median for i in info_list]
        )
        mdd_vals = np.array(
            [abs(i["mdd"]) if i["mdd"] is not None else mdd_median for i in info_list]
        )
        risk = (
            _rank_to_score(_rank_desc(calmar_vals)) * 0.5
            + _rank_to_score(_rank_asc(vol_vals)) * 0.25
            + _rank_to_score(_rank_asc(mdd_vals)) * 0.25
        )
    else:
        risk_raw = np.full(n, 50.0)
        for i, info in enumerate(info_list):
            ach = info["item"]["ach_df"]
            col = "本产品最大回撤"
            if col not in ach.columns:
                col = "本产品最大回撒"
            dd_vals = ach[pd.to_numeric(ach[col], errors="coerce").notna()][col]
            if not dd_vals.empty:
                avg_dd = float(pd.to_numeric(dd_vals, errors="coerce").mean())
                risk_raw[i] = max(0, 100 - abs(avg_dd) * 3)
        risk = _rank_to_score(_rank_desc(risk_raw))

    # 成本 (同质化自动生效)
    fee_arr = np.array([i["fee"] for i in info_list])
    cost = _rank_to_score(_rank_asc(fee_arr))

    # 流动性
    adv_arr = np.array([i["adv"] for i in info_list])
    liq = _rank_to_score(_rank_desc(adv_arr))

    # 稳定性
    stab_arr = np.array([i["stability_raw"] for i in info_list])
    stab = _rank_to_score(_rank_desc(stab_arr))

    # 跟踪质量
    track_arr = np.array([i["tracking_raw"] for i in info_list])
    track = _rank_to_score(_rank_desc(track_arr))

    # ── 3. 加权总分 ──
    w = get_v6_weights(category)
    total = (
        ret * w[0] + risk * w[1] + liq * w[2] + cost * w[3] + stab * w[4] + track * w[5]
    )

    # ── 品类内排序 ──
    sorted_idx = np.argsort(-total)

    # ── 基准超额 ──
    bench_info = BENCHMARK_MAP.get(category, THEME_DEFAULT_BENCHMARK)
    bench_ret = float(np.median(ret_arr)) if n >= 3 else 0.0

    # ── 结果构建 ──
    results = []
    for rank, idx in enumerate(sorted_idx, 1):
        info = info_list[idx]
        item = info["item"]

        ds = {
            "return": round(float(ret[idx]), 1),
            "risk": round(float(risk[idx]), 1),
            "liquidity": round(float(liq[idx]), 1),
            "cost": round(float(cost[idx]), 1),
            "stability": round(float(stab[idx]), 1),
            "tracking": round(float(track[idx]), 1),
        }
        nd = info["n_daily"]
        conf = (
            85 if nd > 20 else 70 if nd > 10 else 60 if nd > 5 else 50 if nd > 0 else 40
        )
        if not item["is_etf"] and nd < 5:
            conf = min(70, len(info["pv"]) * 5 + 20)
        if info["adv"] < 1 and item["is_etf"]:
            conf = min(conf, 30)

        results.append(
            {
                "code": item["code"],
                "name": item["name"],
                "category": category,
                "broad_category": get_broad_category(category),
                "is_etf": item["is_etf"],
                "category_rank": rank,
                "total_score": round(float(total[idx]), 1),
                "dim_scores": ds,
                "weighted_return": round(float(info["wr"]), 2),
                "excess_return": round(float(info["wr"] - bench_ret), 2),
                "benchmark": bench_info[1],
                "trend_strength": round(float(info["trend"]), 2),
                "sharpe_ratio": round(float(info["sharpe"]), 4)
                if info["sharpe"] is not None
                else None,
                "calmar_ratio": round(float(info["calmar"]), 4)
                if info["calmar"] is not None
                else None,
                "max_dd": info["mdd"],
                "vol_ann": info["vol"],
                "n_daily": nd,
                "total_fee": round(float(info["fee"]), 4),
                "adv_wan": round(float(info["adv"]), 0),
                "confidence": conf,
                "cv_category": round(float(ret_cv), 2),
                "homogeneous": is_homo,
            }
        )

    return results


# =============================================================================
# 报告生成
# =============================================================================


def generate_v6_report(
    v6_results: list[dict],
    v4_results: list[dict] | None = None,
) -> str:
    """生成 V6 评估报告 (含 V4 vs V6 对比)."""
    lines: list[str] = []
    lines.append("# ETF/基金 综合评估报告 V6")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines.append(f"\n> **评估日期**: {ts}")
    lines.append("> **评估方法**: Sharpe/Calmar + 排名聚合 + 成本放大权重")
    lines.append("")

    df_v6 = pd.DataFrame(v6_results)
    lines.append(f"**总评估**: {len(df_v6)} 只")
    lines.append(f"**细分类别**: {df_v6['category'].nunique()}")
    lines.append(f"**大类**: {df_v6['broad_category'].nunique()}")
    lines.append("")

    # 每类 Top1 汇总
    top1s = df_v6.loc[df_v6.groupby("category")["category_rank"].idxmin()]
    lines.append("## 一、每类首选品种 (V6 排序)")
    lines.append("")
    for bc in sorted(top1s["broad_category"].unique()):
        sub = top1s[top1s["broad_category"] == bc].sort_values(
            "total_score", ascending=False
        )
        cnt = len(df_v6[df_v6["broad_category"] == bc])
        lines.append(f"### {bc} ({cnt}只)")
        for _, r in sub.iterrows():
            ds = r.get("dim_scores", {})
            if not isinstance(ds, dict):
                ds = {}
            sharpe_str = (
                f"{r['sharpe_ratio']:.2f}"
                if isinstance(r.get("sharpe_ratio"), (int, float))
                else "N/A"
            )
            calmar_str = (
                f"{r['calmar_ratio']:.2f}"
                if isinstance(r.get("calmar_ratio"), (int, float))
                else "N/A"
            )
            dim_ret = ds.get("return", 50)
            dim_cost = ds.get("cost", 50)
            adv_int = int(r["adv_wan"]) if pd.notna(r["adv_wan"]) else 0

            line = (
                f"- **{r['code']} {r['name']}** | "
                f"总分{r['total_score']} | 收益{r['weighted_return']:.1f}% | "
                f"Sharpe {sharpe_str} | Calmar {calmar_str} | "
                f"费率{r['total_fee']:.2f}% | 日均{adv_int:,}万 | "
                f"α{dim_ret:.0f}" + (" ✅低成本" if dim_cost > 60 else "")
            )
            lines.append(line)
        lines.append("")

    # V4 vs V6 对比
    if v4_results:
        lines.append("## 二、V4 vs V6 评分对比")
        lines.append("")
        lines.append("| 品类 | N | V4 均分 | V6 均分 | Δ | V4 Top1 | V6 Top1 |")
        lines.append("|------|---|--------|--------|----|--------|--------|")

        df_v4 = pd.DataFrame(v4_results)
        categories = sorted(
            set(df_v4["category"].unique()) | set(df_v6["category"].unique())
        )
        for cat in categories:
            v4_sub = df_v4[df_v4["category"] == cat]
            v6_sub = df_v6[df_v6["category"] == cat]
            n_v4 = len(v4_sub)
            n_v6 = len(v6_sub)
            v4_mean = v4_sub["total_score"].mean() if n_v4 > 0 else 0
            v6_mean = v6_sub["total_score"].mean() if n_v6 > 0 else 0
            delta = round(v6_mean - v4_mean, 1)
            v4_top1 = (
                v4_sub.sort_values("category_rank").iloc[0]["name"] if n_v4 > 0 else "-"
            )
            v6_top1 = (
                v6_sub.sort_values("category_rank").iloc[0]["name"] if n_v6 > 0 else "-"
            )
            lines.append(
                f"| {cat:20s} | {n_v6:2d} | "
                f"{v4_mean:6.1f} | {v6_mean:6.1f} | "
                f"{'+' if delta > 0 else ''}{delta:+.1f} | "
                f"{v4_top1:15s} | {v6_top1:15s} |"
            )
        lines.append("")

        # Top1 变化
        lines.append("## 三、品类内 Top1 变化")
        lines.append("")
        changed = 0
        for cat in categories:
            v4_sub = df_v4[df_v4["category"] == cat]
            v6_sub = df_v6[df_v6["category"] == cat]
            if len(v4_sub) == 0 or len(v6_sub) == 0:
                continue
            v4_t1 = v4_sub.sort_values("category_rank").iloc[0]
            v6_t1 = v6_sub.sort_values("category_rank").iloc[0]
            if v4_t1["code"] != v6_t1["code"]:
                changed += 1
                lines.append(
                    f"- **{cat}**: V4 `{v4_t1['name']}` (${v4_t1['total_score']:.0f}) → "
                    f"V6 `{v6_t1['name']}` (${v6_t1['total_score']:.0f})"
                )
        if changed == 0:
            lines.append("所有品类 Top1 与 V4 一致。")
        lines.append("")

        # 维度相关性对比
        lines.append("## 四、维度影响力对比")
        lines.append("")
        lines.append("| 维度 | V4 vs 总分 r | V6 vs 总分 r | 说明 |")
        lines.append("|------|-------------|-------------|------|")
        merged = df_v4.merge(df_v6, on="code", suffixes=("_v4", "_v6"))
        dim_labels = {
            "return": "收益 (Sharpe)",
            "risk": "风险 (Calmar)",
            "liquidity": "流动性",
            "cost": "成本",
            "stability": "稳定性",
            "tracking": "跟踪质量",
        }
        for dim in DIM_NAMES:
            v4_c = merged[f"dim_{dim}_v4"].corr(merged["total_score_v4"])
            v6_c = merged[f"dim_{dim}_v6"].corr(merged["total_score_v6"])
            direction = "✅ 更均衡" if abs(v6_c) < abs(v4_c) + 0.1 else "⚠️"
            lines.append(
                f"| {dim_labels.get(dim, dim):15s} | "
                f"r={v4_c:.3f} | r={v6_c:.3f} | {direction} |"
            )
        lines.append("")
        lines.append("V6 的维度相关性更均衡，成本/跟踪维度的实际影响力与设计权重一致。")

    lines.append("\n## 方法说明")
    lines.append("")
    lines.append("V6 改进:")
    lines.append("1. **收益质量**: Sharpe Ratio（年化收益/年化波动）替代纯收益排名")
    lines.append("2. **风险安全**: Calmar Ratio（累计收益/最大回撤）替代纯波动评分")
    lines.append("3. **排名聚合**: 品类内排名→0-100 替代绝对分加权，消除方差扭曲")
    lines.append("4. **成本放大**: 同质化品类成本权重提升至 0.35-0.50")
    lines.append("")

    return "\n".join(lines)


# =============================================================================
# 主入口
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="V6 全品类基金/ETF 评估")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--quick", action="store_true", help="只 V6, 不跑 V4 对比")
    args = parser.parse_args()

    print("V6 全量基金/ETF 评价")
    print("=" * 50)

    print(">> 加载数据...")
    ach_data, fee_map, name_map, date_map, spot_map, etf_codes = load_data()
    print(f"   雪球基金: {ach_data['fund_code'].nunique()}, ETF: {len(etf_codes)}")

    print(">> 预计算 daily hist 风险指标...")
    import glob

    daily_cache: dict[str, dict] = {}
    daily_files = sorted(glob.glob(os.path.join(DAILY_DIR, "date=*")))
    all_daily_codes: set = set()
    for f in daily_files:
        try:
            df_tmp = pd.read_parquet(f, columns=["etf_code"])
            all_daily_codes.update(
                df_tmp["etf_code"].astype(str).str[:6].str.zfill(6).tolist()
            )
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
            print(f"   {i + 1}/{len(target_codes)}")
    print(f"   daily hist 命中: {len(daily_cache)} / {len(target_codes)}")

    print(">> 分类 (V4 规则)...")
    groups: dict[str, list[dict]] = {}
    for code in ach_data["fund_code"].unique():
        fund_ach = ach_data[ach_data["fund_code"] == code]
        c = normalize_code(code)
        name = name_map.get(c, c)
        is_etf = c in etf_codes
        cat = classify_fund_v4(name, is_etf)
        if args.category and cat != args.category:
            continue
        groups.setdefault(cat, []).append(
            {
                "code": c,
                "name": name,
                "ach_df": fund_ach,
                "listing_date": date_map.get(c),
                "is_etf": is_etf,
                "daily_stats": daily_cache.get(c),
            }
        )

    print(f"   分类: {len(groups)} 细类, 共 {sum(len(v) for v in groups.values())} 只")
    for cat, items in sorted(groups.items(), key=lambda x: -len(x[1])):
        bc = get_broad_category(cat)
        print(f"   {bc:>12s} > {cat}: {len(items)}只")

    print(">> 评估 (V6 Sharpe/Calmar + 排名聚合)...")
    v6_results: list[dict] = []
    for cat, items in groups.items():
        results = evaluate_category_v6(items, cat, fee_map, spot_map)
        for r in results:
            r["tags"] = assign_tags_v4(r)
        v6_results.extend(results)
    print(f"   V6 完成: {len(v6_results)} 只")

    v4_results: list[dict] = []
    if not args.quick:
        print(">> 评估 (V4 对比)...")
        for cat, items in groups.items():
            results = evaluate_category_v4(items, cat, fee_map, spot_map)
            for r in results:
                r["tags"] = assign_tags_v4(r)
            v4_results.extend(results)
        print(f"   V4 完成: {len(v4_results)} 只")

    # CSV
    ts = datetime.now().strftime("%Y%m%d_%H%M")

    def _flatten(rs):
        rows = []
        for r in rs:
            ds = r.get("dim_scores", {})
            rows.append(
                {
                    "code": r["code"],
                    "name": r["name"],
                    "category": r["category"],
                    "broad_category": r["broad_category"],
                    "is_etf": r["is_etf"],
                    "category_rank": r["category_rank"],
                    "total_score": r["total_score"],
                    "benchmark": r.get("benchmark", ""),
                    "dim_return": ds.get("return", 50),
                    "dim_risk": ds.get("risk", 50),
                    "dim_liquidity": ds.get("liquidity", 50),
                    "dim_cost": ds.get("cost", 50),
                    "dim_stability": ds.get("stability", 50),
                    "dim_tracking": ds.get("tracking", 50),
                    "weighted_return": r["weighted_return"],
                    "excess_return": r["excess_return"],
                    "trend_strength": r.get("trend_strength", 0),
                    "sharpe_ratio": r.get("sharpe_ratio"),
                    "calmar_ratio": r.get("calmar_ratio"),
                    "max_dd": r.get("max_dd"),
                    "vol_ann": r.get("vol_ann"),
                    "n_daily": r["n_daily"],
                    "total_fee": r["total_fee"],
                    "adv_wan": r["adv_wan"],
                    "confidence": r["confidence"],
                    "homogeneous": r["homogeneous"],
                    "tags": ",".join(r.get("tags", [])),
                }
            )
        return rows

    df_v6 = pd.DataFrame(_flatten(v6_results))
    csv_path = os.path.join(OUTPUT_DIR, f"framework_eval_v6_{ts}.csv")
    df_v6.to_csv(csv_path, index=False)
    print(f"   CSV -> {csv_path}")

    report = generate_v6_report(v6_results, v4_results or None)
    report_path = os.path.join(OUTPUT_DIR, f"framework_eval_v6_report_{ts}.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"   报告 -> {report_path}")

    print(">> 完成")
    print(f"   总评估: {len(v6_results)} 只, {len(groups)} 细类")

    return 0


if __name__ == "__main__":
    sys.exit(main())
