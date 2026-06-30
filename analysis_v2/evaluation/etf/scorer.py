
"""
综合评价引擎 — 双管线架构 (ETF + 主动基金)
参考 docs/etf_fund_evaluation_framework.md

管线A: 纯ETF (fund_etf_spot_em → 真实流动性 / 有限日行情)
管线B: 开放式基金 (fund_open_fund_rank_em → 多周期收益 / 评级)

用法:
    python3 -c "from analysis_v2.evaluation.etf.scorer import FundScorer; s=FundScorer(); r=s.evaluate_all(); s.print_summary(r)"
"""
import os
import sys
import time
import math
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .dimensions.return_ import percentile_score
from .dimensions.risk_ import compute_risk_score
from .dimensions.liquidity_ import compute_liquidity_score
from .dimensions.cost_ import compute_cost_score
from .dimensions.stability_ import compute_stability_score
from .dimensions.tracking_ import compute_tracking_score

from .categories import classify_etf, classify_fund, get_weights, is_pure_bond_category, is_any_bond_category, is_mixed_bond_category, is_bond_category, SUPER_CATEGORIES
from .tags import assign_tags
from .report import generate_market_brief, save_report
from .config import API_DELAY

import akshare as ak


class FundScorer:
    """基金/ETF 综合评价器 — 双管线架构"""

    TOP_N_LIVE = 100  # 每品类拉取日行情的top N只

    def __init__(self, use_cache: bool = True, pull_live_etf: bool = True):
        self.use_cache = use_cache
        self.pull_live_etf = pull_live_etf
        self._cache: Dict = {}
        self._etf_hist_cache: Dict[str, pd.DataFrame] = {}
        self._etf_fee_cache: Dict[str, dict] = {}

    # ── 数据加载 ──

    def _load_parquet_or_api(self, cache_key: str, parquet_path: str,
                             api_fn) -> pd.DataFrame:
        if self.use_cache and os.path.exists(parquet_path):
            return pd.read_parquet(parquet_path)
        if cache_key in self._cache:
            return self._cache[cache_key]
        df = api_fn()
        time.sleep(API_DELAY)
        self._cache[cache_key] = df
        return df

    def _load_all_data(self):
        print("=== [数据] 加载缓存 ===")
        self.etf_spot = self._load_parquet_or_api(
            "etf_spot", "data_cache/market_data/meta/etf_spot/etf_spot.parquet", ak.fund_etf_spot_em)
        self.fund_name = self._load_parquet_or_api(
            "fund_list", "data_cache/market_data/meta/fund_list/fund_name.parquet", ak.fund_name_em)
        self.fund_rank = self._load_parquet_or_api(
            "rank", "data_cache/market_data/meta/fund_rank/fund_rank.parquet", ak.fund_open_fund_rank_em)
        self.fund_ratings = self._load_parquet_or_api(
            "ratings", "data_cache/market_data/meta/fund_ratings/fund_ratings.parquet", ak.fund_rating_all)

        # REITs data
        try:
            self.reits_spot = self._load_parquet_or_api(
                "reits_spot", "data_cache/market_data/meta/reits_spot/reits_spot.parquet",
                ak.reits_realtime_em)
        except Exception:
            self.reits_spot = pd.DataFrame()
            time.sleep(0.5)
            try:
                self.reits_spot = ak.reits_realtime_em()
            except Exception:
                self.reits_spot = pd.DataFrame()

        print(f"  ETF实时: {len(self.etf_spot):>6d}")
        print(f"  基金列表: {len(self.fund_name):>6d}")
        print(f"  基金排名: {len(self.fund_rank):>6d}")
        print(f"  基金评级: {len(self.fund_ratings):>6d}")
        print(f"  REITs:   {len(self.reits_spot):>6d}")

    # ── 管线A: 纯ETF评价 ──

    def _evaluate_etfs(self) -> Dict[str, List[Dict]]:
        print("\n=== [管线A] 纯ETF评价 ===")
        by_cat: Dict[str, list] = {}
        for _, r in self.etf_spot.iterrows():
            code = str(r.get("代码", ""))
            name = str(r.get("名称", ""))
            if not name:
                continue
            cat_grp, _ = classify_etf(name)
            adv = float(r.get("成交额", 0) or 0) / 10000
            mcap = float(r.get("流通市值", 0) or 0)
            price = float(r.get("最新价", 0) or 0)
            premium = float(r.get("基金折价率", 0) or 0)
            by_cat.setdefault(cat_grp, []).append({
                "code": code, "name": name,
                "category_group": cat_grp, "source": "ETF",
                "avg_daily_turnover_wan": adv,
                "流通市值": mcap, "最新价": price, "折价率": premium,
                "is_etf": True,
                "R_3m": None, "R_6m": None, "R_1y": None,
                "R_2y": None, "R_3y": None, "R_ytd": None,
                "ann_vol_pct": None, "mdd_pct": None, "calmar": None,
                "total_fee_pct": 0.50, "age_years": 3, "size_yuan": 1e8,
                "morningstar": None,
            })

        for cg, items in sorted(by_cat.items()):
            print(f"  {cg:24s}: {len(items):>4d}")
        print(f"  {'总计':24s}: {sum(len(v) for v in by_cat.values()):>4d}")

        # 拉取日行情 & 费率
        self._pull_live_etf_data(by_cat)

        results = self._score_categories(by_cat, is_etf_pipeline=True)
        print(f"  => {sum(len(v) for v in results.values())} 只ETF评分完成")
        return results

    def _pull_live_etf_data(self, by_cat: Dict[str, list]):
        if not self.pull_live_etf:
            print("  [跳过] 实时数据拉取已禁用")
            return

        print("\n  拉取日行情 & 费率 (每品类Top N)...")
        codes_to_pull = []
        for cg, items in by_cat.items():
            items.sort(key=lambda x: -x["avg_daily_turnover_wan"])
            for r in items[:self.TOP_N_LIVE]:
                codes_to_pull.append((r["code"], r["name"], cg))

        done = 0
        for code, name, cg in codes_to_pull:
            done += 1
            if done % 10 == 0:
                print(f"    {done}/{len(codes_to_pull)} ...")
            try:
                hist = ak.fund_etf_hist_em(code)
                time.sleep(0.25)
                self._etf_hist_cache[code] = hist
            except Exception:
                pass
            try:
                info = ak.fund_etf_fund_info_em(code)
                time.sleep(0.15)
                self._etf_fee_cache[code] = info
            except Exception:
                pass

        for cg, items in by_cat.items():
            for r in items:
                code = r["code"]
                if code in self._etf_hist_cache:
                    self._apply_hist_to_item(r, self._etf_hist_cache[code])
                if code in self._etf_fee_cache:
                    self._apply_fee_to_item(r, self._etf_fee_cache[code])

        print(f"  => {len(codes_to_pull)} 只ETF数据拉取 "
              f"(hist: {len(self._etf_hist_cache)}, fee: {len(self._etf_fee_cache)})")

    def _apply_hist_to_item(self, r: dict, hist: pd.DataFrame):
        if hist is None or len(hist) < 20:
            return
        try:
            close_col = [c for c in hist.columns if "收盘" in c][0]
        except IndexError:
            return
        closes = hist[close_col].dropna().values
        if len(closes) < 20:
            return

        lookbacks = {252: "R_1y", 126: "R_6m", 63: "R_3m"}
        for n, key in lookbacks.items():
            if len(closes) >= n:
                r[key] = (closes[-1] / closes[-n] - 1) * 100
            elif len(closes) > 1:
                r[key] = (closes[-1] / closes[0] - 1) * 100

        daily_ret = np.diff(closes) / closes[:-1]
        if len(daily_ret) > 1:
            r["ann_vol_pct"] = float(np.std(daily_ret) * np.sqrt(252) * 100)

        peak = np.maximum.accumulate(closes)
        drawdown = (closes - peak) / peak
        r["mdd_pct"] = float(abs(np.min(drawdown)) * 100)

        if r.get("ann_vol_pct") and r.get("mdd_pct", 0) > 0.1:
            ann_ret = (closes[-1] / closes[0]) ** (252 / len(closes)) - 1
            r["calmar"] = abs(ann_ret / (r["mdd_pct"] / 100))
        else:
            r["calmar"] = 0.5

        # VaR 95%
        if len(daily_ret) > 20:
            r["var_pct"] = float(abs(np.percentile(daily_ret, 5)) * np.sqrt(252) * 100)
        else:
            r["var_pct"] = r.get("ann_vol_pct", 20) * 1.2

    def _apply_fee_to_item(self, r: dict, info):
        fee = 0
        if isinstance(info, dict):
            fee = sum(info.get(k, 0) for k in ["管理费", "托管费"])
        elif isinstance(info, pd.DataFrame) and len(info) > 0:
            row = info.iloc[0]
            fee = sum(float(row.get(k, 0) or 0) for k in ["管理费", "托管费"])
        if fee > 0:
            r["total_fee_pct"] = fee

    # ── 管线B: 开放式基金评价 ──

    def _evaluate_funds(self) -> Dict[str, List[Dict]]:
        print("\n=== [管线B] 开放式基金评价 ===")

        merged = self.fund_rank.merge(
            self.fund_name[["基金代码", "基金类型"]], on="基金代码", how="left")
        merged = merged.merge(
            self.fund_ratings[["代码", "5星评级家数", "晨星评级",
                               "上海证券", "招商证券", "济安金信"]],
            left_on="基金代码", right_on="代码", how="left",
        )
        for col in ["近1周", "近1月", "近3月", "近6月", "近1年",
                    "近2年", "近3年", "今年来", "成立来", "日增长率"]:
            if col in merged.columns:
                merged[col] = pd.to_numeric(merged[col], errors="coerce")
        # 解析手续费（fund_rank 中为 "0.15%" 格式）
        if "手续费" in merged.columns:
            merged["fee_pct"] = pd.to_numeric(
                merged["手续费"].str.replace("%", ""), errors="coerce"
            )

        etf_amount: Dict[str, float] = {}
        for _, r in self.etf_spot.iterrows():
            code = str(r.get("代码", ""))
            amt = r.get("成交额", 0)
            try:
                etf_amount[code] = float(amt) if not pd.isna(amt) else 0
            except:
                pass

        by_cat: Dict[str, list] = {}
        for _, row in merged.iterrows():
            code = str(row.get("基金代码", ""))
            name = str(row.get("基金简称", ""))
            ftype = str(row.get("基金类型", ""))

            r1, r2, r3 = row.get("近1年"), row.get("近2年"), row.get("近3年")
            if pd.isna(r1) or pd.isna(r2) or pd.isna(r3):
                continue

            # 使用基金类型分类（含债券子品类拆分）
            cat_grp = classify_fund(name, ftype)

            adv = etf_amount.get(code, 0) / 10000
            fee = row.get("fee_pct", 0.60)
            if pd.isna(fee):
                fee = 0.60

            # 评级家数：取各机构非空值之和
            rating_cols = ["晨星评级", "上海证券", "招商证券", "济安金信"]
            n_ratings = sum(1 for c in rating_cols if pd.notna(row.get(c)))

            by_cat.setdefault(cat_grp, []).append({
                "code": code, "name": name, "fund_type": ftype,
                "category_group": cat_grp, "source": "Fund",
                "is_etf": False,
                "R_3m": row.get("近3月"), "R_6m": row.get("近6月"),
                "R_1y": r1, "R_2y": r2, "R_3y": r3,
                "R_ytd": row.get("今年来"),
                "morningstar": row.get("晨星评级"),
                "5星评级家数": row.get("5星评级家数"),
                "上海证券": row.get("上海证券"),
                "招商证券": row.get("招商证券"),
                "济安金信": row.get("济安金信"),
                "n_ratings": n_ratings,
                "avg_daily_turnover_wan": adv,
                "ann_vol_pct": None, "mdd_pct": None, "calmar": None,
                "total_fee_pct": fee,  # 使用真实费率
                "age_years": 3, "size_yuan": 1e8,
                "折价率": 0,
            })

        for cg, items in sorted(by_cat.items()):
            print(f"  {cg:24s}: {len(items):>4d}")
        print(f"  {'总计':24s}: {sum(len(v) for v in by_cat.values()):>4d} (有3年完整数据)")

        results = self._score_categories(by_cat, is_etf_pipeline=False)
        print(f"  => {sum(len(v) for v in results.values())} 只基金评分完成")
        return results

    # ── 评分引擎 ──

    def _score_categories(self, by_cat: Dict[str, list],
                          is_etf_pipeline: bool = True) -> Dict[str, List[Dict]]:
        results: Dict[str, List[Dict]] = {}

        for cat_grp, items in sorted(by_cat.items()):
            if len(items) < 2:
                continue
            w = get_weights(cat_grp)
            is_bond = any(k in cat_grp for k in ["债", "货币", "短融"])
            is_pure_bond = is_pure_bond_category(cat_grp)
            is_cross = "跨境" in cat_grp

            # ── 收益分（多周期加权 + 缩尾） ──
            rets_valid = [r for r in items if r.get("R_1y") is not None]

            if len(rets_valid) > 1:
                # 多周期加权收益率：R_1y×0.5 + R_2y×0.3 + R_3y×0.2
                for r in items:
                    r1 = r.get("R_1y") or 0.0
                    r2 = r.get("R_2y") or 0.0
                    r3 = r.get("R_3y") or 0.0
                    r["composite_ret"] = r1 * 0.5 + r2 * 0.3 + r3 * 0.2

                all_composite = np.array([
                    r["composite_ret"] if r.get("R_1y") is not None else np.nan
                    for r in items
                ])
                # 缩尾处理：剔除 P5/P95 极端值后再排名，防止极端收益扭曲排名
                valid = all_composite[~np.isnan(all_composite)]
                if len(valid) >= 10:
                    p5, p95 = np.percentile(valid, [5, 95])
                    clipped = np.clip(all_composite, p5, p95)
                else:
                    clipped = all_composite
                rp = pd.Series(clipped).rank(pct=True, na_option="bottom").values
                for i, r in enumerate(items):
                    if pd.isna(all_composite[i]):
                        r["return_score"] = 20.0
                    else:
                        r["return_score"] = percentile_score(1 - rp[i])
            else:
                if is_etf_pipeline:
                    advs = np.array([r["avg_daily_turnover_wan"] for r in items])
                    if len(advs) > 1:
                        rp = pd.Series(advs).rank(pct=True).values
                        for i, r in enumerate(items):
                            r["return_score"] = percentile_score(1 - rp[i])
                    else:
                        for r in items:
                            r["return_score"] = 50.0
                else:
                    for r in items:
                        r["return_score"] = 50.0

            # ── 品类内排名百分位（用于稳定性评分）──
            for key in ["R_1y", "R_2y", "R_3y"]:
                vals = np.array([r.get(key) if r.get(key) is not None else np.nan for r in items])
                rps = pd.Series(vals).rank(pct=True, na_option="bottom").values
                for i, r in enumerate(items):
                    r[f"{key}_pct"] = rps[i]  # 0~1, 越小越好

            # 排名一致性：均值越低=排名越高，标准差越小=越稳定
            rank_keys = ["R_1y_pct", "R_2y_pct", "R_3y_pct"]
            for r in items:
                vals = [r.get(k) for k in rank_keys if r.get(k) is not None and not np.isnan(r.get(k))]
                if len(vals) >= 2:
                    r["mean_rank_pct"] = float(np.mean(vals))
                    r["std_rank_pct"] = float(np.std(vals))
                elif len(vals) == 1:
                    r["mean_rank_pct"] = float(vals[0])
                    r["std_rank_pct"] = 0.3
                else:
                    r["mean_rank_pct"] = 0.5
                    r["std_rank_pct"] = 0.3

            # ── 风险（多周期最差收益估算） ──
            for r in items:
                r1 = r.get("R_1y", 0) or 0
                r2 = r.get("R_2y", 0) or 0
                r3 = r.get("R_3y", 0) or 0
                vol = r.get("ann_vol_pct")
                mdd = r.get("mdd_pct")
                cal = r.get("calmar")

                if vol is None:
                    # 用多周期中最差的收益率来估算波动
                    worst = min(r1, r2, r3)
                    if is_bond:
                        vol = max(0.3, abs(worst) * 0.6 + 0.3)
                    else:
                        vol = max(5, abs(worst) * 1.5 + 2)
                if mdd is None:
                    if is_bond:
                        mdd = max(0.3, abs(worst) * 1.2)
                    else:
                        mdd = max(3, abs(worst) * 1.8)
                if cal is None:
                    cal = abs(r1) / max(mdd, 0.1)
                r["ann_vol_pct"] = vol
                r["mdd_pct"] = mdd
                r["calmar"] = cal

            # ── 多维度评分 ──
            for r in items:
                r["risk_score"] = compute_risk_score(r, is_bond=is_bond, is_pure_bond=is_pure_bond)
                r["liquidity_score"] = compute_liquidity_score(r)
                r["cost_score"] = compute_cost_score(r, is_cross_border=is_cross, cat_grp=cat_grp)
                r["stability_score"] = compute_stability_score(r)
                r["tracking_score"] = compute_tracking_score(r)

                # 评级 bonus（仅小幅调整，原+2→+1/每家，max 10→5）
                n_ratings = r.get("n_ratings", 0)
                rating_bonus = min(5, n_ratings * 1)
                r["stability_score"] = min(130, r.get("stability_score", 50) + rating_bonus)

                dims = {
                    "return": r["return_score"],
                    "risk": r["risk_score"],
                    "liquidity": r["liquidity_score"],
                    "cost": r["cost_score"],
                    "stability": r["stability_score"],
                    "tracking": r["tracking_score"],
                }
                r["dim_scores"] = dims
                total = sum(dims[k] * w.get(k, 0) for k in dims)
                r["total_score"] = round(total, 1)

                # 单一极端维度惩罚
                if any(d < 10 for k, d in dims.items() if w.get(k, 0) > 0.05):
                    r["total_score"] = round(r["total_score"] * 0.8, 1)

                r["tags"] = assign_tags(r, cat_grp)

            items.sort(key=lambda x: x["total_score"], reverse=True)
            for i, r in enumerate(items):
                r["category_rank"] = i + 1
                r["n_in_category"] = len(items)

            results[cat_grp] = items

        return results
    # ── 管线C: REITs评价 ──

    def _evaluate_reits(self) -> Dict[str, List[Dict]]:
        """REITs 评价管线"""
        print("\n=== [管线C] REITs评价 ===")
        by_cat: Dict[str, list] = {}
        for _, r in self.reits_spot.iterrows():
            code = str(r.get("代码", ""))
            name = str(r.get("名称", ""))
            if not name:
                continue
            adv = float(r.get("成交额", 0) or 0) / 10000
            price = float(r.get("最新价", 0) or 0)
            by_cat.setdefault("REITs", []).append({
                "code": code, "name": name,
                "category_group": "REITs", "source": "ETF",
                "is_etf": True,
                "avg_daily_turnover_wan": adv,
                "最新价": price, "折价率": 0,
                "R_3m": None, "R_6m": None, "R_1y": None,
                "R_2y": None, "R_3y": None, "R_ytd": None,
                "ann_vol_pct": None, "mdd_pct": None, "calmar": None,
                "total_fee_pct": 0.50, "age_years": 3, "size_yuan": 5e8,
                "morningstar": None,
            })

        items = by_cat.get("REITs", [])
        print(f"  REITs:                    {len(items):>4d}")

        # 拉取日行情
        self._pull_reits_hist(items)

        results = self._score_categories(by_cat, is_etf_pipeline=True)
        n_reits = sum(len(v) for v in results.values())
        print(f"  => {n_reits} REITs scored")
        return results

    def _pull_reits_hist(self, items: List[Dict]):
        """Pull REITs daily history data"""
        if not self.pull_live_etf:
            return
        print("  Pulling REITs history...")
        done = 0
        for r in items:
            code = r["code"]
            done += 1
            if done % 10 == 0:
                print(f"    {done}/{len(items)} ...")
            try:
                hist = ak.reits_hist_em(code)
                time.sleep(0.25)
                if hist is not None and len(hist) >= 20:
                    self._apply_hist_to_item(r, hist)
            except Exception:
                pass


    # ── 主入口 ──

    def evaluate_all(self) -> Dict[str, List[Dict]]:
        self._load_all_data()

        etf_results = self._evaluate_etfs()
        reits_results = self._evaluate_reits()
        fund_results = self._evaluate_funds()

        all_cats = set(etf_results) | set(reits_results) | set(fund_results)
        combined: Dict[str, List[Dict]] = {}
        for cat in sorted(all_cats):
            combined[cat] = etf_results.get(cat, []) + reits_results.get(cat, []) + fund_results.get(cat, [])
            combined[cat].sort(key=lambda x: x["total_score"], reverse=True)
            for i, r in enumerate(combined[cat]):
                r["category_rank"] = i + 1
                r["n_in_category"] = len(combined[cat])

        print(f"\n=== 评价完成: 共{sum(len(v) for v in combined.values())}只 ===")
        return combined

    # ── 输出 ──

    def save_results(self, results: Dict[str, List[Dict]], path: str = "") -> str:
        brief = generate_market_brief(results)
        return save_report(brief, path)

    def print_summary(self, results: Dict[str, List[Dict]], top_n: int = 5,
                      min_items: int = 2):
        for cat_grp, items in sorted(results.items()):
            if len(items) < min_items:
                continue
            print(f"\n{'='*70}")
            src = "纯ETF" if all(r.get("source") == "ETF" for r in items) else (
                  "基金" if all(r.get("source") == "Fund" for r in items) else "混合")
            print(f"【{cat_grp}】共{len(items)}只({src})")
            h = (f"{'排名':>3s} {'代码':>7s} {'名称':22s} {'总分':>5s}  "
                 f"{'收益':>4s} {'风险':>4s} {'流动':>4s} {'成本':>4s} "
                 f"{'稳定':>4s} {'跟踪':>4s}  {'标签':>10s}")
            print(h)
            print(f"{'─'*70}")
            for r in items[:top_n]:
                d = r.get("dim_scores", {})
                tags = "|".join(r.get("tags", [])[:3])
                print(f"{r['category_rank']:3d} {r['code']:>7s} {r['name']:22s} "
                      f"{r['total_score']:5.1f}  "
                      f"{d.get('return',0):4.0f} {d.get('risk',0):4.0f} "
                      f"{d.get('liquidity',0):4.0f} {d.get('cost',0):4.0f} "
                      f"{d.get('stability',0):4.0f} {d.get('tracking',0):4.0f}  "
                      f"{tags}")
            if len(items) > top_n:
                last = items[-1]
                print(f"  ... 还有{len(items)-top_n}只 "
                      f"(范围{items[top_n]['total_score']:.0f}-{last['total_score']:.0f})")

    def print_scores_csv(self, results: Dict[str, List[Dict]], path: str = ""):
        rows = []
        for cat_grp, items in results.items():
            for r in items:
                dims = r.get("dim_scores", {})
                rows.append({
                    "品类": cat_grp, "排名": r["category_rank"], "总数": r["n_in_category"],
                    "代码": r["code"], "名称": r["name"],
                    "类型": r.get("fund_type", ""), "数据源": r.get("source", ""),
                    "总分": r["total_score"],
                    "收益分": round(dims.get("return", 0), 1),
                    "风险分": round(dims.get("risk", 0), 1),
                    "流动性分": round(dims.get("liquidity", 0), 1),
                    "成本分": round(dims.get("cost", 0), 1),
                    "稳定分": round(dims.get("stability", 0), 1),
                    "跟踪分": round(dims.get("tracking", 0), 1),
                    "日均成交_万": round(r.get("avg_daily_turnover_wan", 0), 0),
                    "综合收益%": round(r.get("composite_ret", r.get("R_1y", 0)) or 0, 2),
                    "近1年%": round(r.get("R_1y", 0) or 0, 2),
                    "近2年%": round(r.get("R_2y", 0) or 0, 2),
                    "近3年%": round(r.get("R_3y", 0) or 0, 2),
                    "年化波动%": round(r.get("ann_vol_pct", 0) or 0, 1),
                    "最大回撤%": round(r.get("mdd_pct", 0) or 0, 1),
                    "标签": "|".join(r.get("tags", [])),
                })
        if not path:
            path = f"output/evaluation_scores_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        print(f"\nCSV评分已保存: {path}")
        return path

    def diagnose(self, results: Dict[str, List[Dict]]):
        flat_dims = []
        for cat, items in results.items():
            if len(items) < 3:
                continue
            w = get_weights(cat)
            active_dims = [k for k, v in w.items() if v > 0.01]
            for dim in active_dims:
                vals = [r.get("dim_scores", {}).get(dim, 0) for r in items]
                unique = len(set(vals))
                if unique <= 1:
                    flat_dims.append((cat, dim, "全相同"))
                elif unique < 3:
                    flat_dims.append((cat, dim, f"仅{unique}个值"))

        if flat_dims:
            print(f"\n维度扁平化警告 ({len(flat_dims)}处，仅含权重>0.01的维度):")
            for cat, dim, reason in flat_dims[:30]:
                print(f"  {cat:24s} -> {dim:10s}: {reason}")
            if len(flat_dims) > 30:
                print(f"  ... 还有{len(flat_dims)-30}处")
# ── CLI ──

def run_evaluation(use_cache: bool = True, pull_live: bool = True,
                   output_csv: bool = True) -> Dict:
    t0 = time.time()
    scorer = FundScorer(use_cache=use_cache, pull_live_etf=pull_live)
    results = scorer.evaluate_all()
    scorer.print_summary(results, top_n=5)
    scorer.diagnose(results)

    if output_csv:
        csv_path = scorer.print_scores_csv(results)
    else:
        csv_path = ""

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"完成! 耗时{elapsed:.0f}s "
          f"| {sum(len(v) for v in results.values())}只基金/ETF "
          f"| {len(results)}个品类")
    if csv_path:
        print(f"CSV: {csv_path}")
    print(f"{'='*70}")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ETF & 基金综合评价")
    parser.add_argument("--no-cache", action="store_true", help="不使用缓存")
    parser.add_argument("--no-live", action="store_true", help="不拉取实时ETF数据")
    parser.add_argument("--no-csv", action="store_true", help="不输出CSV")
    args = parser.parse_args()
    run_evaluation(
        use_cache=not args.no_cache,
        pull_live=not args.no_live,
        output_csv=not args.no_csv,
    )
