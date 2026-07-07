"""综合评价器 — 评分主流程"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Optional

import pandas as pd

from .config import SCORE_ADJUSTMENTS, MIN_TRADING_DAYS
from .categories import classify_etf, get_weights, get_star_rating, get_star_label
from .filters import hard_filters
from .dimensions import (
    score_return_from_hist,
    score_return_from_achievement,
    compute_risk_metrics_from_daily,
    score_risk,
    compute_liquidity_metrics,
    score_liquidity,
    score_cost,
    score_stability_from_achievement,
    compute_tracking_quality,
    liquidity_grade,
)
from .tags import assign_tags
from .report import generate_markdown_report
from analysis_v2.core.store.normalize import normalize_for_storage


class ETFEvaluator:
    """ETF/基金综合评价器"""

    EVAL_CACHE_DIR = "data_cache/temp/evaluation"

    def __init__(self, use_cached=True, api_delay=0.3):
        self.use_cached = use_cached
        self.api_delay = api_delay
        self._hist_cache = {}
        self._achievement_cache = {}
        self._fee_cache = {}
        self._spot_cache = {}
        self._etf_list_cache = None
        self._fund_list_cache = None

        if self.use_cached:
            self._load_cached_data()

    def _load_cached_data(self):
        """加载已缓存的数据"""
        # 已非常慢，不预加载
        pass

    def load_all_etfs(self) -> pd.DataFrame:
        """加载ETF列表并分类"""
        try:
            el = pd.read_parquet(
                "data_cache/market_data/meta/etf_list/fetch_date=2026-05-10/data.parquet"
            )
        except Exception:
            from analysis_v2.data.akshare_adapter import get_fund_name_em

            el = get_fund_name_em()

        # 分类
        el["category"] = el["name"].apply(classify_etf)
        return el

    def load_etf_hist(self, code: str) -> Optional[pd.DataFrame]:
        """加载ETF日行情"""
        if code in self._hist_cache:
            return self._hist_cache[code]

        parts = sorted(os.listdir("data_cache/market_data/daily/etf_hist/"))
        frames = []
        for p in parts:
            if not p.startswith("date="):
                continue
            try:
                df = pd.read_parquet(
                    f"data_cache/market_data/daily/etf_hist/{p}/data.parquet"
                )
                # Codes might have .SZ/.SH suffix
                df = df[
                    df["etf_code"].str.replace(r"\.(SZ|SH)$", "", regex=True) == code
                ]
                if not df.empty:
                    frames.append(df)
            except:
                continue

        if not frames:
            return None
        result = pd.concat(frames, ignore_index=True).sort_values("date")
        self._hist_cache[code] = result
        return result

    def fetch_achievement(self, code: str) -> Optional[pd.DataFrame]:
        """获取成就数据（带缓存）"""
        if code in self._achievement_cache:
            return self._achievement_cache[code]

        # Check file cache
        cache_dir = f"{self.EVAL_CACHE_DIR}/achievement"
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = f"{cache_dir}/{code}.parquet"
        if self.use_cached and os.path.exists(cache_file):
            df = pd.read_parquet(cache_file)
            self._achievement_cache[code] = df
            return df

        try:
            from analysis_v2.data.akshare_adapter import (
                get_fund_individual_achievement_xq,
            )

            df = get_fund_individual_achievement_xq(code)
            if df is not None and len(df) > 0:
                normalize_for_storage(df).to_parquet(cache_file)
                self._achievement_cache[code] = df
                return df
        except Exception:
            return None

        return None

    def get_fee_data(self, code: str):
        """获取费率数据"""
        try:
            ef = pd.read_parquet(
                "data_cache/market_data/meta/etf_fees/etf_fees.parquet"
            )
            row = ef[ef["fund_code"].str.startswith(code)]
            if not row.empty:
                return row.iloc[0]["management_fee"], row.iloc[0]["custodian_fee"]
        except:
            pass
        return 0.50, 0.10  # defaults

    def evaluate_single(
        self,
        code: str,
        name: str,
        category: str,
        hist_df: Optional[pd.DataFrame] = None,
        ach_df: Optional[pd.DataFrame] = None,
    ) -> dict:
        """单只ETF/基金评价"""
        # --- Step 1: 数据准备 ---
        if hist_df is None:
            hist_df = self.load_etf_hist(code)

        # --- Step 2: 计算各维度 ---
        result = {"code": code, "name": name, "category": category}
        dim_scores = {}

        # 收益分
        ret_raw = 0
        ret_detail = {}
        if hist_df is not None and len(hist_df) >= MIN_TRADING_DAYS:
            ret_raw, ret_detail = score_return_from_hist(hist_df)
        elif ach_df is not None and len(ach_df) >= 3:
            ret_raw, ret_detail = score_return_from_achievement(ach_df)

        result["weighted_return"] = (
            round(float(ret_raw), 2) if isinstance(ret_raw, (int, float)) else 0
        )
        result["return_detail"] = ret_detail

        # 风险分
        risk_raw = 50
        risk_detail = {}
        if hist_df is not None and len(hist_df) >= 5:
            risk_metrics = compute_risk_metrics_from_daily(hist_df)
            risk_raw, risk_detail = score_risk(risk_metrics, category)
            result.update(
                {
                    "volatility": round(float(risk_metrics["vol"]), 2),
                    "max_drawdown": round(float(risk_metrics["mdd"]), 2),
                    "calmar": round(float(risk_metrics["calmar"]), 2),
                }
            )
        dim_scores["risk"] = round(float(risk_raw), 1)

        # 流动分
        liq_raw = 50
        adv_20d = 0
        if hist_df is not None and len(hist_df) >= 5:
            liq_metrics = compute_liquidity_metrics(hist_df)
            liq_raw, liq_detail = score_liquidity(liq_metrics)
            adv_20d = liq_metrics["adv_20d"]
            result.update(
                {
                    "adv_20d": round(float(adv_20d), 0),
                    "liquidity_grade": liquidity_grade(adv_20d),
                }
            )
        dim_scores["liquidity"] = round(float(liq_raw), 1)

        # 成本分
        fee_raw, cost_detail = self._score_cost_for(code, category)
        dim_scores["cost"] = round(float(fee_raw), 1)
        result.update(
            {
                "total_fee": round(float(cost_detail.get("total_fee", 0.6)), 3),
                "avg_premium": round(float(cost_detail.get("avg_premium", 0)), 2),
            }
        )

        # 稳定分
        stab_raw = 50
        if ach_df is not None and len(ach_df) >= 5:
            stab_raw, stab_detail = score_stability_from_achievement(ach_df)
        dim_scores["stability"] = round(float(stab_raw), 1)

        # 跟踪分
        track_raw, track_detail = compute_tracking_quality(
            hist_df if hist_df is not None else pd.DataFrame()
        )
        dim_scores["tracking"] = round(float(track_raw), 1)

        # --- Step 3: 加权总分 ---
        weights = get_weights(category)
        w_names = ["return", "risk", "liquidity", "cost", "stability", "tracking"]

        total = 0
        for i, wn in enumerate(w_names):
            score = dim_scores.get(wn, 50)
            weight = weights[i] if i < len(weights) else 0.10
            dim_scores[wn] = round(float(score), 1)
            total += score * weight

        total = round(float(total), 1)

        # 调整规则
        for wn in w_names:
            if dim_scores.get(wn, 50) < 10:
                total *= SCORE_ADJUSTMENTS["any_dim_below_10"]

        result["dimension_scores"] = dim_scores
        result["total_score"] = total
        result["star"] = get_star_rating(total)
        result["star_label"] = get_star_label(total)

        # Tags
        result["tags"] = assign_tags(result)

        return result

    def _score_cost_for(self, code: str, category: str):
        """成本评分包装"""
        management_fee, custodian_fee = self.get_fee_data(code)
        is_cross = any(k in category for k in ["跨境", "港股", "美股"])
        return score_cost(management_fee, custodian_fee, is_cross_border=is_cross)

    def evaluate_category(self, etfs: pd.DataFrame, category: str) -> list[dict]:
        """评价一个品类下的所有ETF"""
        subset = etfs[etfs["category"] == category]
        results = []

        for _, row in subset.iterrows():
            code_raw = row.get("etf_code", row.get("基金代码", ""))
            code = code_raw.replace(".SZ", "").replace(".SH", "").replace(".OF", "")
            name = row.get("name", row.get("基金简称", code_raw))

            hist_df = self.load_etf_hist(code)
            n_trading = len(hist_df) if hist_df is not None else 0
            ach_df = self.fetch_achievement(code)
            n_periods = len(ach_df) if ach_df is not None else 0

            # 硬性过滤
            adv = 0
            if hist_df is not None:
                liq = compute_liquidity_metrics(hist_df)
                adv = liq["adv_20d"]

            passed, reasons = hard_filters(
                code,
                name,
                category,
                n_trading_days=n_trading,
                adv_20d=adv,
                listing_date=row.get("listing_date"),
                n_achievement_periods=n_periods,
            )

            result = self.evaluate_single(
                code, name, category, hist_df=hist_df, ach_df=ach_df
            )
            result["filter_passed"] = passed
            result["filter_reasons"] = reasons
            result["n_trading_days"] = n_trading
            results.append(result)

            if self.api_delay > 0:
                time.sleep(self.api_delay)

        # 品类内排名
        valid = [r for r in results if r["filter_passed"]]
        valid.sort(key=lambda r: r["total_score"], reverse=True)
        for i, r in enumerate(valid, 1):
            r["category_rank"] = i

        return valid

    def evaluate_all(
        self, max_per_category: Optional[int] = None, output: str = "markdown"
    ):
        """全量评价"""
        print("Loading ETF list...")
        etfs = self.load_all_etfs()
        categories = etfs["category"].value_counts()
        print(f"Loaded {len(etfs)} ETFs in {len(categories)} categories")

        all_results = {}
        for cat in categories.index:
            count = categories[cat]
            print(f"\nEvaluating {cat} ({count} ETFs)...")
            subset = etfs[etfs["category"] == cat]
            if max_per_category and len(subset) > max_per_category:
                subset = subset.head(max_per_category)
            results = self.evaluate_category(etfs, cat)
            all_results[cat] = results

            # Print summary
            if results:
                top3 = results[:3]
                for r in top3:
                    print(
                        f"  #{r.get('category_rank', '?')} {r['code']} {r['name'][:20]}: "
                        f"{r['total_score']}分 {r['star']}"
                    )

        # Save
        today = datetime.now().strftime("%Y%m%d_%H%M")
        out_dir = f"{self.EVAL_CACHE_DIR}/results"
        os.makedirs(out_dir, exist_ok=True)

        # Flatten for saving
        flat = []
        for cat, items in all_results.items():
            for item in items:
                flat.append(
                    {
                        "code": item["code"],
                        "name": item["name"],
                        "category": item["category"],
                        "total_score": item["total_score"],
                        "star": item["star"],
                        **item.get("dimension_scores", {}),
                        "return": item.get("weighted_return", 0),
                        "volatility": item.get("volatility", 0),
                        "max_drawdown": item.get("max_drawdown", 0),
                        "adv_20d": item.get("adv_20d", 0),
                        "total_fee": item.get("total_fee", 0),
                        "tags": ",".join(item.get("tags", [])),
                        "filter_passed": item.get("filter_passed", False),
                    }
                )
        flat_df = pd.DataFrame(flat)

        # Save parquet + CSV
        normalize_for_storage(flat_df).to_parquet(
            f"{out_dir}/evaluation_{today}.parquet"
        )
        flat_df.to_csv(
            f"{out_dir}/evaluation_{today}.csv", index=False, encoding="utf-8-sig"
        )
        print(f"\nResults saved to {out_dir}/evaluation_{today}.csv")

        # Generate report
        if output == "markdown":
            report = generate_markdown_report(all_results)
            report_file = f"{out_dir}/report_{today}.md"
            with open(report_file, "w") as f:
                f.write(report)
            print(f"Report saved to {report_file}")
            print(report[:2000])  # Print first bit

        return all_results
