"""
主动基金综合评价器

框架对齐: docs/etf_fund_evaluation_framework.md
数据源: 基金列表 + 雪球业绩(fund_individual_achievement_xq)
品类: 主动股混基金 / 主动债券基金 / 灵活配置基金
维度: 收益(35%) / 风险(20%) / 成本(10%) / 稳定(25%) — 按品类调整
"""

from __future__ import annotations

import glob
import os
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.scoring.etf.achievement import (
    build_achievement_map,
    fetch_batch,
)
from analysis_v2.scoring.etf.achievement import (
    load_cached as load_ach_cached,
)

from .categories import (
    classify_active_fund,
    get_weights,
)
from .dimensions import score_cost, score_return, score_risk, score_stability


class FundScorer:
    """主动基金综合评价器"""

    def __init__(self):
        self._fund_df: pd.DataFrame | None = None
        self._achievement_map: dict = {}
        self._active_funds: pd.DataFrame | None = None

    # ── 数据加载 ──

    def load_fund_list(self) -> pd.DataFrame:
        """加载基金列表"""
        if self._fund_df is not None:
            return self._fund_df

        from analysis_v2.core.config import MARKET_DATA_DIR

        fund_list_dir = MARKET_DATA_DIR / "meta" / "fund_list"
        coarse_files = sorted(
            f for f in fund_list_dir.glob("*.parquet")
            if f.is_file() and not f.name.endswith(".tmp")
        ) if fund_list_dir.exists() else []
        if coarse_files:
            df = pd.concat([pd.read_parquet(f) for f in coarse_files], ignore_index=True)
            if "fetch_date" in df.columns:
                latest_fd = df["fetch_date"].astype(str).max()
                df = df[df["fetch_date"].astype(str) == latest_fd].copy()
        else:
            meta_dirs = sorted(glob.glob(str(fund_list_dir / "fetch_date=*")))
            if not meta_dirs:
                msg = "未找到基金列表数据, 请先运行数据同步"
                raise FileNotFoundError(msg)
            meta_dir = meta_dirs[-1]
            files = glob.glob(os.path.join(meta_dir, "*.parquet"))
            if not files:
                raise FileNotFoundError(f"基金列表目录中无 parquet 文件: {meta_dir}")
            df = pd.read_parquet(files[0])
        self._fund_df = df
        print(f"  基金列表: {len(df)} 条记录")
        return df

    def extract_active_funds(self) -> pd.DataFrame:
        """提取主动管理基金 (排除 ETF/联接/指数/FOF等)"""
        if self._active_funds is not None:
            return self._active_funds

        df = self.load_fund_list()

        records = []
        for _, row in df.iterrows():
            code = row["fund_code"]
            name = row["name"]
            fund_type = row.get("fund_type")
            invest_type = row.get("invest_type")

            cat = classify_active_fund(name, fund_type, invest_type)
            if cat is not None:
                records.append(
                    {
                        "fund_code": code,
                        "name": name,
                        "fund_type": fund_type,
                        "invest_type": invest_type,
                        "category": cat,
                    }
                )

        result = pd.DataFrame(records)
        self._active_funds = result
        print(f"  主动基金: {len(result)} 只 (排除联接/指数/FOF/ETF)")
        for cat in sorted(result["category"].unique()):
            cnt = (result["category"] == cat).sum()
            print(f"    {cat}: {cnt}")
        return result

    def load_achievement_data(
        self, force_fetch: bool = False, max_codes: int | None = None
    ) -> dict:
        """加载/抓取雪球业绩数据"""
        ach_df = load_ach_cached()
        if ach_df.empty and force_fetch:
            # 获取主动基金6位数字代码
            if self._active_funds is None:
                self.extract_active_funds()
            codes = (
                self._active_funds["fund_code"]
                .str.replace(r"\.(SH|SZ|OF)$", "", regex=True)
                .str.zfill(6)
                .unique()
                .tolist()
            )
            # 过滤为纯数字6位代码
            codes = [c for c in codes if len(c) == 6 and c.isdigit()]
            if max_codes:
                codes = codes[:max_codes]

            print(
                f"  将抓取 {len(codes)} 只主动基金的雪球数据 (约 {len(codes) * 0.35:.0f}s)..."
            )
            ach_df = fetch_batch(codes)
        elif ach_df.empty:
            print("  ⚠️ 无雪球缓存数据, 跳过业绩评分 (force_fetch=True 可触发抓取)")
            return {}

        self._achievement_map = build_achievement_map(ach_df)
        if self._achievement_map:
            print(f"  雪球业绩: {len(self._achievement_map)} 只基金有数据")
        return self._achievement_map

    # ── 单品评分 ──

    def evaluate_one(
        self,
        code: str,
        name: str,
        category: str,
        fund_type: str | None = None,
        fund_info: pd.Series | None = None,
    ) -> dict[str, Any] | None:
        """
        单只主动基金评价 (完整流水线)

        1. 检查是否有雪球数据
        2. 4维度评分 (return/risk/cost/stability)
        3. 汇总
        """
        # 获取6位代码
        code_6 = code.replace(".SH", "").replace(".SZ", "").replace(".OF", "")
        ach_series = self._achievement_map.get(code_6)
        if ach_series is None:
            ach_series = self._achievement_map.get(code)

        # 真实费率
        real_mgmt = None
        real_cust = None
        if fund_info is not None:
            mgmt = fund_info.get("management")
            cust = fund_info.get("custodian")
            if pd.notna(mgmt) if not isinstance(mgmt, (int, float)) else True:
                try:
                    real_mgmt = float(mgmt) if pd.notna(mgmt) else None
                except (TypeError, ValueError):
                    pass
            try:
                real_cust = float(cust) if pd.notna(cust) else None
            except (TypeError, ValueError):
                pass

        # 评分 (4维度)
        ret_result = score_return(ach_series)
        risk_result = score_risk(ach_series, category)
        cost_result = score_cost(name, category, real_mgmt, real_cust)
        stab_result = score_stability(ach_series)

        # 汇总
        w = get_weights(category)
        total = (
            ret_result["score"] * w["return"]
            + risk_result["score"] * w["risk"]
            + cost_result["score"] * w["cost"]
            + stab_result["score"] * w["stability"]
        )

        # 置信度
        rank_n_years = stab_result.get("rank_n_years", 0)
        if ach_series is not None and not (
            isinstance(ach_series, dict) and not ach_series
        ):
            if rank_n_years >= 3:
                confidence = 80
            elif rank_n_years >= 1:
                confidence = 60
            else:
                confidence = 40
        else:
            confidence = 20

        return {
            "code": code,
            "name": name,
            "category": category,
            "fund_type": fund_type,
            "total": round(total, 1),
            "return_score": ret_result["score"],
            "risk_score": risk_result["score"],
            "cost_score": cost_result["score"],
            "stability_score": stab_result["score"],
            "ret_weighted": ret_result.get("ret_weighted"),
            "max_dd": risk_result.get("max_dd"),
            "total_fee": cost_result.get("total_fee", 0),
            "rank_mean": stab_result.get("rank_mean"),
            "rank_n_years": stab_result.get("rank_n_years", 0),
            "confidence": confidence,
            "has_ach_data": ach_series is not None and bool(ach_series),
        }

    # ── 品类内批量评分 ──

    def batch_evaluate(self, category: str, sample: int | None = None) -> list[dict]:
        """品类内批量评分 + 归一化"""
        if self._active_funds is None:
            self.extract_active_funds()

        subset = self._active_funds[self._active_funds["category"] == category]
        if subset.empty:
            return []

        if sample:
            subset = subset.head(sample)

        print(f"\n  → 评分 {category} ({len(subset)} 只)...")

        results = []
        for _, row in subset.iterrows():
            # 获取 fund_info
            fund_info = None
            df = self._fund_df
            info = df[df["fund_code"] == row["fund_code"]]
            if not info.empty:
                fund_info = info.iloc[0]

            r = self.evaluate_one(
                code=row["fund_code"],
                name=row["name"],
                category=category,
                fund_type=row.get("fund_type"),
                fund_info=fund_info,
            )
            if r is not None:
                results.append(r)

        # 品类内收益分百分位归一化
        if len(results) >= 3:
            self._normalize_returns(results)
            self._normalize_stability(results)

        results.sort(key=lambda r: r.get("total", 0), reverse=True)
        return results

    def _normalize_returns(self, results: list[dict]):
        """收益分百分位归一化 (框架 5.1 方法A)"""
        raw_scores = np.array([r["return_score"] for r in results])
        n = len(raw_scores)
        if n < 2:
            return

        std = float(np.std(raw_scores)) if n > 1 else 0.0

        if std < 0.5:
            for r in results:
                r["return_score"] = 50.0
        else:
            ranks = np.argsort(np.argsort(raw_scores))
            rank_pct = (ranks + 1) / (n + 1)
            scores = np.clip(100 * (1 - rank_pct * 1.2), 0, 100)
            for r, s in zip(results, scores, strict=False):
                r["return_score"] = round(float(s), 1)

        # 重新算总分
        for r in results:
            w = get_weights(r["category"])
            r["total"] = round(
                r["return_score"] * w["return"]
                + r["risk_score"] * w["risk"]
                + r["cost_score"] * w["cost"]
                + r["stability_score"] * w["stability"],
                1,
            )

    def _normalize_stability(self, results: list[dict]):
        """稳定分归一化 (有雪球 vs 无雪球分开)"""
        has_ach = [r for r in results if r.get("has_ach_data")]
        no_ach = [r for r in results if not r.get("has_ach_data")]

        for group in [has_ach, no_ach]:
            if len(group) < 2:
                continue
            scores = np.array([r["stability_score"] for r in group])
            std = float(np.std(scores))
            if std < 1.0:
                # 无差异, 保持原分
                pass
            else:
                ranks = np.argsort(np.argsort(scores))
                rank_pct = (ranks + 1) / (len(group) + 1)
                new_scores = np.clip(100 * (1 - rank_pct * 1.2), 0, 100)
                for r, s in zip(group, new_scores, strict=False):
                    r["stability_score"] = round(float(s), 1)

    # ── 全品类运行 ──

    def run_all(self, sample: int | None = None) -> dict[str, list[dict]]:
        """运行全部主动基金品类评估"""
        if self._active_funds is None:
            self.extract_active_funds()

        categories = self._active_funds["category"].value_counts()
        all_results: dict[str, list[dict]] = {}

        for cat, _cnt in categories.items():
            subset = self._active_funds[self._active_funds["category"] == cat]
            if sample:
                subset = subset.head(min(len(subset), sample))

            results = self.batch_evaluate(cat, sample)
            if results:
                all_results[cat] = results

        return all_results

    # ── 报告打印 ──

    @staticmethod
    def print_results(results: list[dict], category: str, top_n: int = 10):
        """打印品类排名"""
        if not results:
            return

        w = get_weights(category)

        print(f"\n{'=' * 80}")
        print(f"  {category} — 排名结果")
        print(
            f"  权重: 收益{w['return']:.0%} 风险{w['risk']:.0%} "
            f"成本{w['cost']:.0%} 稳定{w['stability']:.0%}"
        )
        print(f"{'=' * 80}")

        # 只显示有雪球数据的
        has_data = [r for r in results if r.get("has_ach_data")]
        if not has_data:
            print("  ⚠️ 该品类无雪球数据, 无法生成有效排名")
            return

        passed = has_data[:top_n]
        print(
            f" {'排名':>3} {'代码':>12} {'名称':<28} {'总分':>5} "
            f"{'收益':>5} {'风险':>5} {'成本':>5} {'稳定':>5} "
            f"{'收益':>6} {'回撤':>5}"
        )
        print(f" {'-' * 90}")
        for rank, r in enumerate(passed, 1):
            name = str(r["name"])[:26]
            ret_w = r.get("ret_weighted", 0)
            ret_w_str = f"{ret_w:.1f}%" if ret_w is not None else "N/A"

            print(
                f" {rank:>3} {r['code']:>12} {name:<28} {r['total']:>5.1f} "
                f"{r['return_score']:>5.1f} {r['risk_score']:>5.1f} "
                f"{r['cost_score']:>5.1f} {r['stability_score']:>5.1f} "
                f"{ret_w_str:>6} {r.get('max_dd', 0):>5.1f}"
            )

        pct_has = len(has_data) / len(results) * 100
        print(f"\n  📊 有雪球数据: {len(has_data)}/{len(results)} ({pct_has:.0f}%)")


# ═══════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════


def main():
    import argparse

    parser = argparse.ArgumentParser(description="主动基金综合评价 — 框架 v1.0")
    parser.add_argument(
        "--category", type=str, default=None, help="指定品类 (如 '主动股混基金')"
    )
    parser.add_argument("--all", action="store_true", help="全品类评估")
    parser.add_argument("--sample", type=int, default=None, help="每品类抽样数量")
    parser.add_argument("--fetch", action="store_true", help="强制抓取雪球数据")
    parser.add_argument("--output", type=str, default=None, help="报告输出路径")
    args = parser.parse_args()

    if not args.category and not args.all:
        parser.print_help()
        print("\n错误: 请指定 --category 或 --all")
        raise SystemExit(1)

    print(f"\n{'=' * 60}")
    print("  主动基金综合评价系统 v1.0")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'=' * 60}\n")

    scorer = FundScorer()
    scorer.extract_active_funds()

    # 加载雪球数据 (必要时抓取)
    scorer.load_achievement_data(force_fetch=args.fetch)

    if args.category:
        results = scorer.batch_evaluate(args.category, args.sample)
        if results:
            scorer.print_results(results, args.category)

        # 统计
        has = sum(1 for r in results if r.get("has_ach_data"))
        total = len(results)
        print(f"\n  品类统计: {has}/{total} 只有雪球数据")
        if has > 0:
            top_5 = [r for r in results if r.get("has_ach_data")][:5]
            print("  品类前5:")
            for r in top_5:
                print(f"    {r['code']} {r['name'][:20]} → {r['total']}分")

    elif args.all:
        categories = ["主动股混基金", "主动债券基金", "灵活配置基金"]
        all_results = {}
        for cat in categories:
            results = scorer.batch_evaluate(cat, args.sample)
            if results:
                all_results[cat] = results
                scorer.print_results(results, cat)

        # 汇总
        print(f"\n{'=' * 60}")
        print("  全品类评估汇总")
        print(f"{'=' * 60}")
        for cat, results in sorted(all_results.items()):
            has = [r for r in results if r.get("has_ach_data")]
            total = len(results)
            if has:
                print(f"\n  {cat} ({len(has)}/{total} 有数据):")
                for r in has[:3]:
                    print(f"    {r['code']} {r['name'][:20]} → {r['total']}分")

        # 保存报告
        if args.output:
            lines = [
                "# 主动基金评价报告",
                f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                "",
            ]
            for cat, results in sorted(all_results.items()):
                has = [r for r in results if r.get("has_ach_data")]
                if has:
                    lines.append(f"## {cat} ({len(has)}/{len(results)} 有数据)")
                    lines.append("")
                    lines.append(
                        "| 排名 | 代码 | 名称 | 总分 | 收益 | 风险 | 成本 | 稳定 |"
                    )
                    lines.append(
                        "|------|------|------|------|------|------|------|------|"
                    )
                    for rank, r in enumerate(has[:10], 1):
                        name = r["name"][:22]
                        lines.append(
                            f"| {rank} | {r['code']} | {name} | {r['total']} | "
                            f"{r['return_score']} | {r['risk_score']} | "
                            f"{r['cost_score']} | {r['stability_score']} |"
                        )
                    lines.append("")

            with open(args.output, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            print(f"\n报告已保存: {args.output}")


if __name__ == "__main__":
    main()
