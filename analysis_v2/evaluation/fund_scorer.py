#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主动基金综合评价器

遵循 docs/etf_fund_evaluation_framework.md

数据源:
  - 基金列表: fund_list (全量基金)
  - 雪球业绩: achievement_xq (多周期收益/回撤/排名)

用法:
  uv run python -m analysis_v2.evaluation.fund_scorer --all
  uv run python -m analysis_v2.evaluation.fund_scorer --category 主动股混基金
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .etf.categories import (
    classify_active_fund,
    get_weights,
    get_risk_profile,
)
from .etf.achievement import load_cached, build_achievement_map
from .etf.config import (
    CACHE_DIR, DIMENSION_CACHE_DIR, STAR_THRESHOLDS,
    COST_FEE_LINEAR,
)
from .etf.report import save_report
from .etf.tags import get_star_rating
from .etf.dimensions import linear_score, tanh_score


# ── 主动基金默认费率 (框架 §3.5, 按基金类型估计) ──
ACTIVE_FUND_DEFAULT_FEES: Dict[str, Dict[str, float]] = {
    "主动股混基金": {"mgmt": 1.50, "cust": 0.25},
    "主动债券基金": {"mgmt": 0.50, "cust": 0.15},
    "灵活配置基金": {"mgmt": 1.00, "cust": 0.20},
}


class FundScorer:
    """主动基金综合评价器"""

    def __init__(self):
        self._fund_df: Optional[pd.DataFrame] = None
        self._achievement_map: Dict[str, pd.DataFrame] = {}

    def load_fund_list(self) -> pd.DataFrame:
        """加载基金列表"""
        if self._fund_df is not None:
            return self._fund_df
        meta_dirs = sorted(
            glob.glob("data_cache/market_data/meta/fund_list/fetch_date=*")
        )
        if not meta_dirs:
            raise FileNotFoundError("未找到 fund_list 数据")
        df = pd.read_parquet(meta_dirs[-1] + "/data.parquet")
        df["code_6d"] = df["fund_code"].str.replace(
            r"\.(SH|SZ|OF)$", "", regex=True
        )
        self._fund_df = df
        print(f"  基金列表: {len(df)} 条记录")
        return df

    def get_active_fund_list(self) -> pd.DataFrame:
        """获取主动基金列表"""
        df = self.load_fund_list()
        df = df.copy()

        categories = []
        for _, row in df.iterrows():
            cat = classify_active_fund(
                row.get("name", ""),
                row.get("invest_type", ""),
                row.get("fund_type", ""),
            )
            categories.append(cat)

        df["category"] = categories
        active = df[df["category"].notna()].copy()
        print(f"  主动基金: {len(active)} 只 "
              f"(非ETF/联接/被动产品)")
        for cat in ["主动股混基金", "主动债券基金", "灵活配置基金"]:
            cnt = (active["category"] == cat).sum()
            if cnt > 0:
                print(f"    {cat}: {cnt}")
        return active

    def load_achievement_data(self) -> dict:
        """加载雪球多周期业绩数据"""
        if self._achievement_map:
            return self._achievement_map

        ach_df = load_cached()
        if ach_df.empty:
            print("  ⚠️ 无雪球业绩数据")
            return {}

        self._achievement_map = {k: v.to_frame().T if isinstance(v, pd.Series) else v for k, v in build_achievement_map(ach_df).items()}
        print(f"  雪球业绩: {len(self._achievement_map)} 只基金有数据")
        return self._achievement_map

    def evaluate_one(self, row: pd.Series, ach_series: Optional[pd.DataFrame]) -> Optional[Dict]:
        """评价单只主动基金"""
        category = row.get("category")
        name = row.get("name", "")
        code = row.get("fund_code", "")
        invest_type = str(row.get("invest_type", ""))

        if not category:
            return None

        w = get_weights(category)

        # 收益得分 (使用雪球多周期业绩)
        ret_score, ret_detail = self._score_return(ach_series)

        # 风险得分 (雪球最大回撤)
        risk_score, risk_detail = self._score_risk(ach_series, category)

        # 成本得分 (按类型默认费率)
        cost_score, cost_detail = self._score_cost(category, name, invest_type)

        # 稳定得分 (排名一致性)
        stab_score, stab_detail = self._score_stability(ach_series, category)

        # 汇总
        total = (
            ret_score * w.get("return", 0)
            + risk_score * w.get("risk", 0)
            + cost_score * w.get("cost", 0)
            + stab_score * w.get("stability", 0)
        )

        # 标签
        tags = []
        if total >= 80:
            tags.append("品类标杆")
        if cost_score >= 80:
            tags.append("低成本选择")
        if stab_score >= 70 and ret_score >= 70:
            tags.append("稳健型")

        detail = {"return": ret_detail, "risk": risk_detail,
                  "cost": cost_detail, "stability": stab_detail}

        return {
            "code": code,
            "name": name,
            "category": category,
            "total": round(total, 1),
            "return_score": int(ret_score),
            "risk_score": int(risk_score),
            "cost_score": int(cost_score),
            "stability_score": int(stab_score),
            "tags": tags,
            "invest_type": invest_type,
            "detail": detail,
        }

    def _score_return(self, ach: Optional[pd.DataFrame]) -> Tuple[float, Dict]:
        """收益评分: 多周期加权 (框架 §5.2)"""
        if ach is None or ach.empty:
            return 50.0, {"note": "无数据"}

        ach_yr = ach[ach["业绩类型"] == "年度业绩"].copy()
        if ach_yr.empty:
            return 50.0, {"note": "无年度业绩"}

        periods = {"2025": 0.35, "2024": 0.35, "2023": 0.15, "今年以来": 0.15}
        weighted_ret = 0.0
        total_w = 0.0

        for period, weight in periods.items():
            row = ach_yr[ach_yr["周期"] == period]
            if row.empty:
                continue
            val = row.iloc[0].get("本产品区间收益")
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            weighted_ret += float(val) * 100 * weight
            total_w += weight

        if total_w == 0:
            return 50.0, {"note": "无有效周期"}

        avg_ret = weighted_ret / total_w
        # tanh映射: 年化收益/15
        score = tanh_score(max(0, avg_ret) / 15, lam=2.0) * 100
        score = min(100, max(0, score))

        return round(score, 1), {"avg_ret": round(avg_ret, 2), "periods": total_w}

    def _score_risk(self, ach: Optional[pd.DataFrame], category: str) -> Tuple[float, Dict]:
        """风险评分 (框架 §3.3)"""
        if ach is None or ach.empty:
            return 50.0, {"note": "无数据"}

        mdd = None
        for period in ["今年以来", "2025", "2024", "2023"]:
            row = ach[(ach["业绩类型"] == "年度业绩") & (ach["周期"] == period)]
            if not row.empty:
                mdd_val = row.iloc[0].get("本产品最大回撤")
                if mdd_val is not None and not (isinstance(mdd_val, float) and np.isnan(mdd_val)):
                    mdd = float(mdd_val) * 100 if mdd_val < 1 else float(mdd_val)
                    break

        if mdd is None:
            stg = ach[ach["业绩类型"] == "阶段业绩"]
            if not stg.empty and "本产品最大回撤" in stg.columns:
                mdd_val = stg.iloc[0].get("本产品最大回撤")
                if mdd_val is not None and not (isinstance(mdd_val, float) and np.isnan(mdd_val)):
                    mdd = float(mdd_val) * 100 if mdd_val < 1 else float(mdd_val)

        if mdd is None:
            return 50.0, {"note": "无回撤数据"}

        profile = get_risk_profile(category)
        if profile == "bond":
            x1, y1, x2, y2 = 0.5, 100.0, 5.0, 0.0
        else:
            x1, y1, x2, y2 = 5.0, 100.0, 40.0, 0.0

        score = linear_score(mdd, x1=x1, y1=y1, x2=x2, y2=y2)
        return round(score, 1), {"mdd": round(mdd, 2)}

    def _score_cost(self, category: str, name: str, invest_type: str) -> Tuple[float, Dict]:
        """成本评分 (框架 §3.5)"""
        fees = ACTIVE_FUND_DEFAULT_FEES.get(category, {"mgmt": 1.0, "cust": 0.2})
        if "债券" in str(invest_type):
            fees = {"mgmt": 0.50, "cust": 0.15}
        elif "货币" in str(invest_type):
            fees = {"mgmt": 0.25, "cust": 0.05}

        total_fee = fees["mgmt"] + fees["cust"]
        score = linear_score(total_fee, **COST_FEE_LINEAR)
        return round(score, 1), {"mgmt": fees["mgmt"], "cust": fees["cust"], "total": total_fee}

    def _score_stability(self, ach: Optional[pd.DataFrame], category: str) -> Tuple[float, Dict]:
        """稳定性评分: 排名一致性 (框架 §3.6)"""
        if ach is None or ach.empty:
            return 50.0, {"note": "无数据"}

        ach_yr = ach[ach["业绩类型"] == "年度业绩"].copy()
        if ach_yr.empty:
            return 50.0, {"note": "无年度业绩"}

        ranks = []
        for period in ["2025", "2024", "2023"]:
            row = ach_yr[ach_yr["周期"] == period]
            if row.empty:
                continue
            rank_str = row.iloc[0].get("周期收益同类排名")
            if rank_str is None or not isinstance(rank_str, str):
                continue
            parts = rank_str.split("/")
            if len(parts) == 2:
                try:
                    rank_pct = int(parts[0]) / max(1, int(parts[1]))
                    ranks.append(rank_pct)
                except ValueError:
                    continue

        if len(ranks) < 1:
            return 50.0, {"note": "无排名数据"}

        mean_rank = float(np.mean(ranks))
        std_rank = float(np.std(ranks)) if len(ranks) > 1 else 0.0

        level_score = max(0, 100 * (1 - mean_rank * 1.5))
        bonus = max(0, 30 * (1 - std_rank * 2))
        score = min(100, level_score + bonus)

        return round(score, 1), {"mean_rank": round(mean_rank, 3), "std_rank": round(std_rank, 3)}

    def run_all(self) -> List[Dict]:
        """全量评价主动基金"""
        active = self.get_active_fund_list()
        self.load_achievement_data()

        results = []
        for _, row in active.iterrows():
            code_6d = row.get("code_6d", "")
            ach_series = self._achievement_map.get(code_6d, pd.DataFrame())
            r = self.evaluate_one(row, ach_series)
            if r is not None:
                results.append(r)

        results.sort(key=lambda x: x.get("total", 0), reverse=True)
        return results

    def generate_report(self, results: List[Dict]) -> str:
        """生成主动基金评价报告"""
        lines = [
            "## 主动基金综合评价",
            "",
            f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"> 覆盖: {len(results)} 只主动基金",
            "> 数据源: 雪球多周期业绩 + 基金列表",
            "> 权重: 框架 §4.2",
            "",
        ]

        for category in ["主动股混基金", "主动债券基金", "灵活配置基金"]:
            cat_results = [r for r in results if r["category"] == category]
            if not cat_results:
                continue
            w = get_weights(category)
            lines.append(f"### {category}")
            lines.append("")
            lw = [f"{k}{v*100:.0f}%" for k, v in w.items() if v > 0]
            lines.append(f"> 权重: {' + '.join(lw)}")
            lines.append(f"> 有雪球数据: {len(cat_results)} 只")
            lines.append("")

            lines.append("| 排名 | 代码 | 名称 | 总分 | ⭐ | 收益 | 风险 | 成本 | 稳定 | 类型 | 标签 |")
            lines.append("|------|------|------|------|----|------|------|------|------|------|------|")

            for rank, r in enumerate(cat_results, 1):
                star, _ = get_star_rating(r["total"])
                nd = str(r.get("name", ""))[:20]
                tg = ", ".join(r.get("tags", [])) if r.get("tags") else ""
                it = str(r.get("invest_type", ""))[:6]
                lines.append(
                    f"| {rank} | {r['code']} | {nd} | **{r['total']}** | {star} | "
                    f"{r['return_score']} | {r['risk_score']} | {r['cost_score']} | "
                    f"{r['stability_score']} | {it} | {tg} |"
                )
            lines.append("")

        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="主动基金综合评价")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=str, default="output/fund_evaluation_report.md")
    args = parser.parse_args()

    scorer = FundScorer()
    results = scorer.run_all()
    report = scorer.generate_report(results)

    path = report_path = "output/fund_evaluation_report.md"
    with open(path, "w") as f:
        f.write(report)
    print(f"\n报告已保存: {path}")

    print("\n各品类排名(top 3):")
    for cat in ["主动股混基金", "主动债券基金", "灵活配置基金"]:
        cr = [r for r in results if r["category"] == cat]
        if cr:
            print(f"\n  {cat} ({len(cr)}只):")
            for r in cr[:3]:
                tg = ", ".join(r.get("tags", []))
                print(f"    {r['code']} {r['name'][:16]} -> {r['total']}分 {tg}")


if __name__ == "__main__":
    main()
