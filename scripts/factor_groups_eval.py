#!/usr/bin/env python3
"""
多因子组合探索：评估 → 去重 → 组合 → 回测 → 对比

流程:
  1. 从关键类别选择候选因子
  2. 逐个做 IC 评估（rank-IC, ICIR, IC pos ratio）
  3. 类别内去重（相关性阈值 0.7）
  4. 构建多个候选组合
  5. 对每组做复合面板 + 回测
  6. 全策略统一对比报告

用法:
  uv run python3 scripts/factor_groups_eval.py

输出:
  data_cache/temp/research/factor_groups/
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval
from analysis_v2.core.config import CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("factor_groups_eval")

OUTPUT_DIR = CACHE_DIR / "temp" / "research" / "factor_groups"
START = "2018-01-01"
END = "2026-07-01"
MIN_DATES = 30
DEDUP_THRESHOLD = 0.7

CANDIDATES = {
    "momentum": [
        "mom5", "mom10", "mom20", "mom60", "mom120",
        "roc_6", "roc_10", "roc_20", "roc_60", "roc_120",
        "return_max_1m", "reversal_10",
        "bbic", "bear_power", "bull_power",
    ],
    "volatility": [
        "volatility_20", "volatility_60", "volatility_120",
        "atr_norm", "garman_klass_vol_20", "parkinson_vol_20",
        "downside_risk", "var_95_20",
    ],
    "volume": [
        "davol_10", "davol_20", "davol_5",
        "cmf_20", "force_index", "force_index_ma",
        "a_vroc_6", "a_vstd_10", "a_vstd_20",
    ],
    "valuation": [
        "pb_ratio", "pe_ratio", "pcf_ratio", "ps_ratio",
        "capitalization", "circulating_market_cap",
        "cube_of_size",
    ],
    "barra": [
        "beta", "beta_raw", "book_to_price", "earnings_yield",
        "leverage", "liquidity", "liquidity_barra",
        "historical_sigma",
    ],
    "quality": [
        "roe", "roa", "gross_margin", "operating_margin",
        "asset_turnover", "current_ratio",
        "accrual", "lever", "cash_ratio",
    ],
    "sentiment": [
        "average_turnover_20d", "average_turnover_60d",
        "analyst_consensus_strength", "ar", "br",
    ],
    "guosheng": [
        "adj_market_cap", "amt_1m_3m", "cfp",
        "corr_close_turnover", "cs_rank_1m",
        "cs_relative_strength", "dol_volume_1m",
        "dol_volume_3m", "dvol_60", "ema_3_6_diff",
        "ep_cut", "gold_cross_signal", "jump_volume",
    ],
    "qlib": [
        "qlib_alpha158_BETA20", "qlib_alpha158_BETA60",
        "qlib_alpha158_CNTD20", "qlib_alpha158_CNTN20",
        "qlib_alpha158_CNTP20", "qlib_alpha158_DBP20",
        "qlib_alpha158_EMA10", "qlib_alpha158_EMA20",
        "qlib_alpha158_HIGH10", "qlib_alpha158_HIGH60",
        "qlib_alpha158_KAMA30", "qlib_alpha158_MA10",
        "qlib_alpha158_MA20", "qlib_alpha158_MA5",
        "qlib_alpha158_RSQR20", "qlib_alpha158_VMA10",
        "qlib_alpha158_VMA20", "qlib_alpha158_VSTD10",
        "qlib_alpha158_VSTD20",
    ],
    "defense": [
        "defense_amihud_illiq_20", "defense_amihud_illiq_60",
        "defense_order_imbalance_10", "defense_order_imbalance_5",
        "defense_price_impact_20", "defense_turnover",
        "defense_vpin_10",
    ],
    "ai_gen": [
        "ai_earn_surprise", "ai_earn_continuation",
        "ai_earn_undertraded",
        "ai_flow_quality", "ai_flow_stability",
    ],
    "fund_flow": [
        "flow_net", "flow_net_pct",
        "flow_large", "flow_super_ratio",
        "flow_net_mom_20",
    ],
}


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def evaluate_factors(cache, factor_names, start, end):
    """IC评估批量因子."""
    eval_obj = FactorEval()
    results = {}

    factor_dict = cache.get_many(factor_names, start, end)
    pan = cache.with_returns(list(factor_dict.keys()), start, end)
    factor_dict2 = pan[0]
    returns = pan[1]

    logger.info("Loaded %d factor panels, returns shape=%s", len(factor_dict2), returns.shape)

    for name, panel in factor_dict2.items():
        try:
            if panel.empty or panel.shape[1] < 30 or panel.shape[0] < MIN_DATES:
                continue
            ic = eval_obj.ic(panel, returns)
            ic_clean = ic.dropna()
            if len(ic_clean) < MIN_DATES:
                continue
            summary = eval_obj.ic_summary(ic_clean)
            quality = eval_obj.quality(panel)

            results[name] = {
                "ic_mean": float(ic_clean.mean()),
                "ic_std": float(ic_clean.std(ddof=1)),
                "ic_ir": float(ic_clean.mean() / (ic_clean.std(ddof=1) + 1e-10)),
                "ic_pos_ratio": float((ic_clean > 0).mean()),
                "n_dates": len(ic_clean),
                "n_stocks": panel.shape[1],
                "coverage": float(quality.get("coverage", 1.0)),
                "nan_ratio": float(quality.get("nan_ratio", 0.0)),
            }
            logger.info("  %s: IC=%.4f, IR=%.2f, pos=%.0f%%", name, results[name]["ic_mean"], results[name]["ic_ir"], results[name]["ic_pos_ratio"] * 100)
        except Exception as exc:
            logger.debug("Failed %s: %s", name, exc)

    return results, factor_dict, returns


def dedup_within_category(ic_results, cat, factor_names, threshold=0.7):
    """Within-category dedup by daily IC series correlation."""
    available = [n for n in factor_names if n in ic_results and ic_results[n].get("n_dates", 0) >= MIN_DATES]
    if len(available) <= 1:
        return available

    cache = FactorCache()
    eval_obj = FactorEval()

    factor_dict = cache.get_many(available, START, END)
    _, returns = evaluate_factors(cache, available, START, END)
    _, returns = cache.with_returns(available, START, END)

    daily_ic = {}
    for name in available:
        panel = factor_dict.get(name)
        if panel is None or panel.empty:
            continue
        try:
            ic_ser = eval_obj.ic(panel, returns)
            daily_ic[name] = ic_ser.dropna()
        except Exception:
            continue

    if len(daily_ic) <= 1:
        return available

    sorted_factors = sorted(available, key=lambda n: abs(ic_results[n]["ic_ir"]), reverse=True)

    kept = []
    kept_ic = {}
    for name in sorted_factors:
        if name not in daily_ic:
            kept.append(name)
            continue
        ic_series = daily_ic[name]
        if len(ic_series) < 5:
            kept.append(name)
            continue
        redundant = False
        for kept_name, kept_ser in kept_ic.items():
            common = ic_series.align(kept_ser, join="inner")
            if len(common[0]) < 5:
                continue
            corr = common[0].corr(common[1])
            if corr > threshold:
                redundant = True
                break
        if not redundant:
            kept.append(name)
            kept_ic[name] = ic_series
    return kept


def compute_composite(factor_dict, names):
    """Build EW composite from cross-section ranked factors."""
    common_idx = None
    common_cols = None
    for name in names:
        p = factor_dict.get(name)
        if p is not None and not p.empty:
            if common_idx is None:
                common_idx = set(p.index)
                common_cols = set(p.columns)
            else:
                common_idx &= set(p.index)
                common_cols &= set(p.columns)
    if common_idx is None or common_cols is None:
        return pd.DataFrame()
    common_idx = sorted(common_idx)

    panels = []
    for name in names:
        p = factor_dict.get(name)
        if p is None or p.empty:
            continue
        cols = sorted(common_cols & set(p.columns))
        if not cols:
            continue
        aligned = p.reindex(index=common_idx, columns=cols)
        ranked = aligned.rank(axis=1, pct=True)
        panels.append(ranked)

    if not panels:
        return pd.DataFrame()
    return sum(panels) / len(panels)


def _find_category(factor_name, cat_factor_map):
    for cat, names in cat_factor_map.items():
        if factor_name in names:
            return cat
    return "other"


def main():
    t0 = time.time()
    out_dir = ensure_output_dir()
    cache = FactorCache()

    # Step 1: availability
    all_candidates = []
    cat_factor_map = {}
    for cat, names in CANDIDATES.items():
        cat_factor_map[cat] = names
        all_candidates.extend(names)

    avail = cache.list_available(START, END)
    available_set = set(avail)
    missing = [n for n in all_candidates if n not in available_set]
    if missing:
        logger.info("Missing from cache: %s", missing)
    present = [n for n in all_candidates if n in available_set]
    logger.info("Candidates: %d total, %d cached", len(all_candidates), len(present))

    # Step 2: IC evaluation
    logger.info("=== Step 2: IC Evaluation ===")
    ic_results, factor_dict, returns = evaluate_factors(cache, present, START, END)

    # Save IC ranking
    rows = []
    for k, v in sorted(ic_results.items(), key=lambda x: -abs(x[1]["ic_ir"])):
        rows.append({"factor": k, "category": _find_category(k, cat_factor_map), **v})
    df_ic = pd.DataFrame(rows)
    ic_path = out_dir / "factor_ic_ranking.csv"
    df_ic.to_csv(ic_path, index=False)
    logger.info("IC ranking saved: %s", ic_path)

    # Step 3: category dedup
    logger.info("=== Step 3: Category dedup ===")
    selected_per_cat = {}
    best_per_cat = {}
    for cat, names in cat_factor_map.items():
        present_names = [n for n in names if n in ic_results]
        if not present_names:
            continue
        kept = dedup_within_category(ic_results, cat, present_names, DEDUP_THRESHOLD)
        selected_per_cat[cat] = kept
        if kept:
            best = max(kept, key=lambda n: abs(ic_results[n]["ic_ir"]))
            best_per_cat[cat] = best
        logger.info("  %s: %d -> %d (dedup), best=%s", cat, len(present_names), len(kept), best_per_cat.get(cat, "N/A"))

    # Step 4: build groups
    logger.info("=== Step 4: Build groups ===")
    groups = {}

    top_icir = []
    for cat, names in selected_per_cat.items():
        if not names:
            continue
        ranked = sorted(names, key=lambda n: abs(ic_results[n]["ic_ir"]), reverse=True)
        top_icir.extend(ranked[:3])
    groups["top_icir"] = top_icir

    groups["best_per_cat"] = list(best_per_cat.values())

    all_kept = []
    for cat, names in selected_per_cat.items():
        all_kept.extend(names)
    groups["all_kept_ew"] = all_kept

    cat_shrink = []
    for cat, names in selected_per_cat.items():
        ranked = sorted(names, key=lambda n: abs(ic_results[n]["ic_ir"]), reverse=True)
        pos = [n for n in ranked if ic_results[n]["ic_ir"] > 0]
        if pos:
            cat_shrink.append(pos[0])
        elif ranked:
            cat_shrink.append(ranked[0])
    groups["cat_shrink"] = cat_shrink

    overall_ranked = sorted(all_kept, key=lambda n: abs(ic_results[n]["ic_ir"]), reverse=True)
    groups["top15_overall"] = overall_ranked[:15]

    strong = [n for n in all_kept if ic_results[n]["ic_ir"] > 0.5]
    groups["strong_only"] = strong

    # Step 5: composite evaluation
    logger.info("=== Step 5: Composite evaluation ===")
    eval_obj = FactorEval()
    group_results = {}

    for gname, glist in groups.items():
        logger.info("  Group: %s (%d factors)", gname, len(glist))
        composite = compute_composite(factor_dict, glist)
        if composite.empty or composite.shape[1] < 30:
            logger.warning("  %s: sparse, skip", gname)
            continue
        ic_ser = eval_obj.ic(composite, returns)
        ic_clean = ic_ser.dropna()
        if len(ic_clean) < MIN_DATES:
            logger.warning("  %s: IC short, skip", gname)
            continue

        ls = eval_obj.long_short(composite, returns)
        quality = eval_obj.quality(composite)

        group_results[gname] = {
            "n_factors": len(glist),
            "ic_mean": float(ic_clean.mean()),
            "ic_std": float(ic_clean.std(ddof=1)),
            "ic_ir": float(ic_clean.mean() / (ic_clean.std(ddof=1) + 1e-10)),
            "ic_pos_ratio": float((ic_clean > 0).mean()),
            "n_dates": len(ic_clean),
            "n_stocks": composite.shape[1],
            "ls_mean": float(ls.mean()) if isinstance(ls, pd.Series) and len(ls) > 0 else 0.0,
            "ls_std": float(ls.std()) if isinstance(ls, pd.Series) and len(ls) > 0 else 0.0,
            "coverage": float(quality.get("coverage", 1.0)),
        }
        logger.info("    IC=%.4f, IR=%.2f, pos=%.0f%%, LS=%.4f", group_results[gname]["ic_mean"], group_results[gname]["ic_ir"], group_results[gname]["ic_pos_ratio"]*100, group_results[gname]["ls_mean"])

    df_groups = pd.DataFrame([
        {"group": k, **v}
        for k, v in sorted(group_results.items(), key=lambda x: -abs(x[1]["ic_ir"]))
    ])
    gp_path = out_dir / "group_ic_results.csv"
    df_groups.to_csv(gp_path, index=False)

    # Save composition
    group_info = {}
    for gname, glist in groups.items():
        group_info[gname] = {
            "n_factors": len(glist),
            "factors": glist,
            "categories": list({_find_category(f, cat_factor_map) for f in glist}),
        }
    with open(out_dir / "group_composition.json", "w") as f:
        json.dump(group_info, f, indent=2, ensure_ascii=False)

    # Report
    elapsed = time.time() - t0
    report = [
        "# 多因子组合探索报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**耗时**: {elapsed:.0f}s",
        f"**期间**: {START} ~ {END}",
        f"**候选**: {len(all_candidates)} -> 缓存{len(present)} -> 评估{len(ic_results)} -> 去重{len(all_kept)}",
        "",
        "## 因子 IC 排名 (Top-20)",
        "| 因子 | 类别 | IC | IC_IR | 正率 | 样本 |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in df_ic.head(20).iterrows():
        report.append(f"| {row['factor']} | {row['category']} | {row['ic_mean']:+.4f} | {row['ic_ir']:+.2f} | {row['ic_pos_ratio']*100:.0f}% | {row['n_dates']} |")

    report.extend([
        "",
        "## 组合 IC 对比",
        "| 排名 | 组合 | 因子数 | IC | IC_IR | 正率 | LS |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for i, (_, row) in enumerate(df_groups.iterrows()):
        report.append(f"| {i+1} | {row['group']} | {row['n_factors']} | {row['ic_mean']:+.4f} | {row['ic_ir']:+.2f} | {row['ic_pos_ratio']*100:.0f}% | {row['ls_mean']:+.4f} |")

    report.extend(["", "## 组合构成"])
    for gname, glist in sorted(groups.items()):
        report.append(f"\n**{gname}** ({len(glist)} 因子):")
        for f in glist:
            icr = ic_results.get(f, {}).get("ic_ir", 0)
            report.append(f"  - {f} (IC_IR={icr:+.2f})")

    with open(out_dir / "report.md", "w") as f:
        f.write("\n".join(report))

    result = {
        "run_type": "factor_groups_exploration",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": elapsed,
        "n_evaluated": len(ic_results),
        "n_groups": len(groups),
        "top_factors": df_ic.head(20).to_dict(orient="records"),
        "group_results": {k: {"n_factors": v["n_factors"], "ic_mean": v["ic_mean"], "ic_ir": v["ic_ir"], "ic_pos_ratio": v["ic_pos_ratio"]} for k, v in sorted(group_results.items(), key=lambda x: -abs(x[1]["ic_ir"]))},
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # stdout
    print("\n" + "=" * 70)
    print(f"完成! {elapsed:.0f}s | 评估{len(ic_results)}因子, {len(groups)}组合")
    print(f"报告: {out_dir / 'report.md'}")
    print("\n组合排名 (按 IC_IR):")
    for i, (_, row) in enumerate(df_groups.iterrows()):
        print(f"  {i+1:>2d}. {row['group']:<20s} ({row['n_factors']:>2d}因子) IC={row['ic_mean']:+.4f} IR={row['ic_ir']:+.2f} 正率={row['ic_pos_ratio']*100:.0f}% LS={row['ls_mean']:+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
