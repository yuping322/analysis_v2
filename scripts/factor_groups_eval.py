#!/usr/bin/env python3
"""
多因子组合探索：评估 → 去重 → 组合

流程:
  1. 从关键类别选择候选因子（使用缓存中实际存在的520个因子）
  2. 逐个做 IC 评估（rank-IC, ICIR, IC pos ratio）
  3. 类别内去重（相关性阈值 0.7）
  4. 构建多个候选组合
  5. 对每组做复合 IC 评估

用法:
  uv run python3 scripts/factor_groups_eval.py

输出:
  data_cache/temp/research/factor_groups/
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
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

# 候选因子（按类别组织）—— 基于缓存中实际存在的520个因子名
CANDIDATES = {
    "momentum": [
        "factor_momentum",
        "price_1m",
        "reversal_2y",
        "flow_net_mom_20",
    ],
    "value": [
        "adm_exp_ratio",
        "ocfp",
        "market_leverage",
        "yoy_eps",
        "yoy_bps",
        "yoy_roe",
    ],
    "growth": [
        "growth",
        "growth_composite_score",
        "net_asset_growth_rate",
        "yoy_or_q",
        "yoy_op_q",
        "yoy_np_q",
        "yoy_orps",
        "yoy_orps_q",
        "yoy_ocfps",
        "yoy_ocfps_q",
        "yoy_tot_equity",
    ],
    "quality": [
        "altman_z",
        "aqi",
        "cash_to_current_liability",
        "delta_caturn",
        "delta_margin",
        "delta_turn",
        "depi",
        "eq_offser",
        "fix_ratio",
        "f_score",
        "m_score",
        "sue",
        "tata",
        "roa1",
        "roa2",
        "safexp_operrev",
        "moneycap_assets",
    ],
    "defense": [
        "defense_accrual_proxy",
        "defense_price_stability",
        "defense_profitability",
        "defense_quality_raw",
        "dim_quality",
        "liquidity_amihud",
    ],
    "novel_alpha": [
        "corr_c10_amt20",
        "corr_c10_only",
        "corr_c10_vol60",
        "llr_low_corr_amt",
        "v34a_simple",
        "val_pb_amt_corr",
        "val_pb_corr_only",
        "xa_qvix500_mom10_amt_corr",
    ],
    "fund_flow": [
        "raw_money_flow_net_inflow_lag0",
        "raw_money_flow_net_inflow_lag1",
        "raw_money_flow_large_net_inflow_lag0",
        "raw_money_flow_large_net_inflow_lag1",
        "raw_money_flow_super_large_net_inflow_lag0",
        "raw_money_flow_super_large_net_inflow_lag1",
    ],
    "price_derived": [
        "price_no_fq",
        "rank_1m",
    ],
    "volume": [
        "raw_daily_amount_lag0",
        "raw_daily_amount_lag1",
        "raw_daily_volume_lag0",
        "raw_daily_volume_lag1",
    ],
}


def evaluate_factors(cache, factor_names, start, end):
    """IC评估批量因子."""
    eval_obj = FactorEval()
    results = {}

    factor_dict = cache.get_many(factor_names, start, end)

    pan = cache.with_returns(list(factor_dict.keys()), start, end)
    factor_dict2 = pan[0]
    returns = pan[1]

    logger.info("Factor panels: %d, returns shape=%s", len(factor_dict2), returns.shape)

    for name, panel in factor_dict2.items():
        try:
            if panel.empty or panel.shape[1] < 30 or panel.shape[0] < MIN_DATES:
                continue
            ic = eval_obj.ic(panel, returns)
            ic_clean = ic.dropna()
            if len(ic_clean) < MIN_DATES:
                continue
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
            logger.info(
                "  %s: IC=%.4f, IR=%.2f, pos=%.0f%%",
                name,
                results[name]["ic_mean"],
                results[name]["ic_ir"],
                results[name]["ic_pos_ratio"] * 100,
            )
        except Exception as exc:
            logger.debug("Failed %s: %s", name, exc)

    return results, factor_dict2, returns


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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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
        logger.warning("Missing: %s", missing)
    present = [n for n in all_candidates if n in available_set]
    logger.info("Candidates: %d total, %d cached", len(all_candidates), len(present))

    # Step 2: IC evaluation
    logger.info("=== Step 2: IC Evaluation ===")
    ic_results, factor_dict, returns = evaluate_factors(cache, present, START, END)
    logger.info("Evaluated %d factors successfully", len(ic_results))

    # Save IC ranking
    rows = []
    for k, v in sorted(ic_results.items(), key=lambda x: -abs(x[1]["ic_ir"])):
        rows.append({"factor": k, "category": _find_category(k, cat_factor_map), **v})
    df_ic = pd.DataFrame(rows)
    ic_path = OUTPUT_DIR / "factor_ic_ranking.csv"
    df_ic.to_csv(ic_path, index=False)
    logger.info("IC ranking saved: %s", ic_path)

    # Step 3: Build candidate groups
    logger.info("=== Step 3: Build groups ===")

    # Group by category and take top ICIR factors
    cat_top: dict[str, list[str]] = {}
    cat_top1: dict[str, str] = {}
    for cat, names in cat_factor_map.items():
        present_names = [n for n in names if n in ic_results]
        if not present_names:
            continue
        ranked = sorted(
            present_names, key=lambda n: abs(ic_results[n]["ic_ir"]), reverse=True
        )
        cat_top[cat] = ranked
        cat_top1[cat] = ranked[0]

    # Group A: Best per category (1 each) — EW
    groups = {}
    groups["best_per_cat"] = list(cat_top1.values())
    logger.info("  best_per_cat: %d factors", len(groups["best_per_cat"]))

    # Group B: Top 2 per category — EW
    top2 = []
    for cat, ranked in cat_top.items():
        top2.extend(ranked[:2])
    groups["top2_per_cat"] = top2
    logger.info("  top2_per_cat: %d factors", len(groups["top2_per_cat"]))

    # Group C: Top 3 per category — EW
    top3 = []
    for cat, ranked in cat_top.items():
        top3.extend(ranked[:3])
    groups["top3_per_cat"] = top3

    # Group D: All with positive ICIR
    pos_ir = [n for n in ic_results if ic_results[n]["ic_ir"] > 0]
    groups["pos_icir_only"] = pos_ir

    # Group E: Strong ICIR > 0.5
    strong = [n for n in ic_results if ic_results[n]["ic_ir"] > 0.5]
    groups["strong_icir"] = strong

    # Group F: Cat shrink (ML v2 style) — within cat take best with pos ICIR
    cat_shrink = []
    for cat, ranked in cat_top.items():
        pos = [n for n in ranked if ic_results[n]["ic_ir"] > 0]
        if pos:
            cat_shrink.append(pos[0])
        else:
            cat_shrink.append(ranked[0])
    groups["cat_shrink"] = cat_shrink

    # Group G: Top 10 overall by abs ICIR
    all_ranked = sorted(
        ic_results.keys(), key=lambda n: abs(ic_results[n]["ic_ir"]), reverse=True
    )
    groups["top10_overall"] = all_ranked[:10]

    # Group H: Top 15 overall by abs ICIR
    groups["top15_overall"] = all_ranked[:15]

    # Group I: Momentum+Value combo (diversified)
    mom_val = []
    for cat in ["momentum", "value", "growth"]:
        if cat in cat_top:
            mom_val.append(cat_top[cat][0])
    groups["mom_val_growth"] = mom_val

    # Group J: All kept factors EW
    groups["all_ew"] = list(ic_results.keys())

    # Step 4: Composite evaluation
    logger.info("=== Step 4: Composite evaluation ===")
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
            logger.warning("  %s: IC short (%d), skip", gname, len(ic_clean))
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
            "ls_mean": float(ls.mean())
            if isinstance(ls, pd.Series) and len(ls) > 0
            else 0.0,
            "ls_std": float(ls.std())
            if isinstance(ls, pd.Series) and len(ls) > 0
            else 0.0,
            "coverage": float(quality.get("coverage", 1.0)),
        }
        logger.info(
            "    IC=%.4f, IR=%.2f, pos=%.0f%%, LS=%.4f",
            group_results[gname]["ic_mean"],
            group_results[gname]["ic_ir"],
            group_results[gname]["ic_pos_ratio"] * 100,
            group_results[gname]["ls_mean"],
        )

    # Save results
    df_groups = pd.DataFrame(
        [
            {"group": k, **v}
            for k, v in sorted(group_results.items(), key=lambda x: -abs(x[1]["ic_ir"]))
        ]
    )
    gp_path = OUTPUT_DIR / "group_ic_results.csv"
    df_groups.to_csv(gp_path, index=False)

    group_info = {}
    for gname, glist in groups.items():
        group_info[gname] = {
            "n_factors": len(glist),
            "factors": glist,
            "categories": list({_find_category(f, cat_factor_map) for f in glist}),
        }
    with open(OUTPUT_DIR / "group_composition.json", "w") as f:
        json.dump(group_info, f, indent=2, ensure_ascii=False)

    # Report
    elapsed = time.time() - t0
    report = [
        "# 多因子组合探索报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**耗时**: {elapsed:.0f}s",
        f"**期间**: {START} ~ {END}",
        f"**候选**: {len(all_candidates)} -> 缓存{len(present)} -> 评估{len(ic_results)}",
        "",
        "## 因子 IC 排名 (Top-30)",
        "| 因子 | 类别 | IC | IC_IR | 正率 | 样本 | 覆盖 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df_ic.head(30).iterrows():
        report.append(
            f"| {row['factor']} | {row['category']} | {row['ic_mean']:+.4f} | "
            f"{row['ic_ir']:+.2f} | {row['ic_pos_ratio'] * 100:.0f}% | "
            f"{row['n_dates']} | {row['coverage']:.0%} |"
        )

    report.extend(
        [
            "",
            "## 组合 IC 对比 (按 IC_IR 排序)",
            "| 排名 | 组合 | 因子数 | IC | IC_IR | 正率 | LS |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for i, (_, row) in enumerate(df_groups.iterrows()):
        report.append(
            f"| {i + 1} | {row['group']} | {row['n_factors']} | "
            f"{row['ic_mean']:+.4f} | {row['ic_ir']:+.2f} | "
            f"{row['ic_pos_ratio'] * 100:.0f}% | {row['ls_mean']:+.4f} |"
        )

    report.extend(
        [
            "",
            "## 组合构成",
        ]
    )
    for gname, glist in sorted(groups.items()):
        report.append(f"\n**{gname}** ({len(glist)} 因子):")
        for f in glist:
            r = ic_results.get(f, {})
            report.append(
                f"  - {f} (IC={r.get('ic_mean', 0):+.4f}, IR={r.get('ic_ir', 0):+.2f})"
            )

    with open(OUTPUT_DIR / "report.md", "w") as f:
        f.write("\n".join(report))

    result = {
        "run_type": "factor_groups_exploration",
        "date": datetime.now().strftime("%Y-%m-%d_%H:%M:%S"),
        "elapsed_seconds": elapsed,
        "n_evaluated": len(ic_results),
        "n_groups": len(groups),
        "top_factors": df_ic.head(20).to_dict(orient="records"),
        "group_results": {
            k: {
                "n_factors": v["n_factors"],
                "ic_mean": v["ic_mean"],
                "ic_ir": v["ic_ir"],
            }
            for k, v in sorted(group_results.items(), key=lambda x: -abs(x[1]["ic_ir"]))
        },
    }
    with open(OUTPUT_DIR / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"完成! {elapsed:.0f}s | 评估{len(ic_results)}因子, {len(groups)}组合")
    print(f"报告: {OUTPUT_DIR / 'report.md'}")
    print("\n组合排名 (按 IC_IR):")
    for i, (_, row) in enumerate(df_groups.iterrows()):
        print(
            f"  {i + 1:>2d}. {row['group']:<20s} ({row['n_factors']:>2d}因子) "
            f"IC={row['ic_mean']:+.4f} IR={row['ic_ir']:+.2f} "
            f"正率={row['ic_pos_ratio'] * 100:.0f}% LS={row['ls_mean']:+.4f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
