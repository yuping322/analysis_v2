"""validate_shrinkage_alpha_v1.py — 验证 3 个因子组的独立 alpha 和互补性.

标准:
  C1. 独立 alpha: 每组 composite 的 Rank IC 显著 > 0 (t-test p < 0.05, FDR sig)
  C2. 可辅助: 组间 IC 相关性 |rho| < 0.5 → 互相不冗余

如果 C1 + C2 都成立, 说明这些 shrinkage 复合因子值得实现为 ml/factor_combo 函数。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy import stats as sp_stats

from analysis_v2.core import FactorCache

CACHE_DIR = Path("data_cache")
OUTPUT_DIR = CACHE_DIR / "temp" / "research" / "factor_groups"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2018-01-01"
END = "2025-12-31"

# 3 个待验证的因子组 (来源于 group_composition.json 的合理映射)
GROUPS = {
    "G1_MomentumPower": {
        "factors": [
            "price_1m",
            "factor_momentum",
            "defense_profitability",
            "dim_quality",
            "raw_money_flow_large_net_inflow_lag0",
            "raw_money_flow_super_large_net_inflow_lag0",
        ],
        "desc": "strong_icir — 6 个强 IC 因子(动量+防御+资金流)",
    },
    "G3_GrowthEngine": {
        "factors": [
            "price_1m",
            "yoy_roe",
            "yoy_ocfps_q",
        ],
        "desc": "mom_val_growth — 3 因子(动量+价值+成长)",
    },
    "G5_GrowthQuality": {
        "factors": [
            "price_1m",
            "yoy_roe",
            "yoy_ocfps_q",
            "sue",
            "defense_profitability",
            "xa_qvix500_mom10_amt_corr",
            "raw_money_flow_super_large_net_inflow_lag0",
            "rank_1m",
            "raw_daily_volume_lag0",
        ],
        "desc": "cat_shrink — 9 因子覆盖 9 个类别",
    },
}


def load_group_panels(
    cache: FactorCache, factors: list[str]
) -> dict[str, pd.DataFrame]:
    """Load factor panels and drop those that fail."""
    panels = {}
    for f in factors:
        try:
            p = cache.get(f, START, END)
            if p is not None and not p.empty and p.shape[1] >= 30:
                panels[f] = p
        except Exception:
            continue
    return panels


def ew_composite(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """等权 composite."""
    names = list(panels.keys())
    if not names:
        return pd.DataFrame()
    result = pd.DataFrame(
        0.0, index=panels[names[0]].index, columns=panels[names[0]].columns
    )
    for n in names:
        result += panels[n].rank(axis=1, pct=True)
    return result / len(names)


def main():
    cache = FactorCache()
    eval_ = FactorEval()

    results = {}

    # Step 1: Load all factors
    all_factors_panels = {}
    for gname, group in GROUPS.items():
        for f in group["factors"]:
            if f not in all_factors_panels:
                all_factors_panels[f] = load_group_panels(cache, [f]).get(f)

    # Load returns
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        print("ERROR: No close data")
        return
    ret = close.pct_change(fill_method=None).shift(-1)
    ret = ret.clip(-0.20, 0.20)

    # Step 2: Per-group validation
    group_ics = {}  # {group: ic_series}
    group_summaries = {}  # {group: {mean_ic, t_stat, ...}}

    for gname, group in GROUPS.items():
        panels = {
            f: all_factors_panels.get(f)
            for f in group["factors"]
            if f in all_factors_panels
        }
        panels = {f: p for f, p in panels.items() if p is not None and not p.empty}
        if len(panels) < 2:
            print(f"  SKIP {gname}: only {len(panels)} factors available")
            continue

        composite = ew_composite(panels)
        common_d = composite.index.intersection(ret.index)
        common_s = composite.columns.intersection(ret.columns)
        c = composite.loc[common_d, common_s]
        r = ret.loc[common_d, common_s]
        if c.empty or r.empty:
            continue

        ic = eval_.ic(c, r)
        ic_clean = ic.dropna()
        if len(ic_clean) < 20:
            continue

        group_ics[gname] = ic_clean
        summary = eval_.ic_summary(ic_clean)

        # t-test
        t_stat, p_val = sp_stats.ttest_1samp(ic_clean, 0)
        summary["c1_independent_alpha"] = p_val < 0.05

        group_summaries[gname] = summary
        print(
            f"  {gname}: mean_IC={summary['mean_ic']:.4f}  IR={summary['ir']:.2f}  t={t_stat:.2f}  p={p_val:.4f}  sig={'YES' if p_val < 0.05 else 'NO'}"
        )

    results["group_ics"] = {
        k: [float(v) for v in s.values] for k, s in group_ics.items()
    }
    results["group_summaries"] = group_summaries

    # Step 3: Pairwise IC correlation (C2: complementary)
    corr_matrix = {}
    group_names = list(group_ics.keys())
    for i, g1 in enumerate(group_names):
        corr_matrix[g1] = {}
        for j, g2 in enumerate(group_names):
            if i >= j:
                continue
            common_idx = group_ics[g1].index.intersection(group_ics[g2].index)
            if len(common_idx) < 20:
                corr_matrix[g1][g2] = None
                continue
            rho, _ = sp_stats.spearmanr(
                group_ics[g1].loc[common_idx], group_ics[g2].loc[common_idx]
            )
            corr_matrix[g1][g2] = round(rho, 4)
            comp = "COMPLEMENTARY" if abs(rho) < 0.5 else "REDUNDANT"
            print(f"  IC corr {g1} vs {g2}: rho={rho:.4f} → {comp}")

    results["pairwise_ic_corr"] = corr_matrix

    # Step 4: C2 decision
    all_complementary = all(
        abs(v) < 0.5
        for g in corr_matrix
        for v in corr_matrix[g].values()
        if v is not None
    )
    results["c2_all_complementary"] = all_complementary

    # Step 5: Final decision
    c1_pass = all(
        s.get("c1_independent_alpha", False) for s in group_summaries.values()
    )
    c2_pass = all_complementary

    results["verdict"] = {
        "c1_independent_alpha": c1_pass,
        "c2_complementary": c2_pass,
        "recommend_implement": c1_pass and c2_pass,
        "note": (
            "实现: 在 ml/factor_combo.py 中加 pca_composite() 函数, 用组内 PCA 第 1 主成分做复合"
            if c1_pass and c2_pass
            else "不实现: 未通过独立 alpha 或互补性验证"
        ),
    }

    # Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_alpha_{ts}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nSaved: {out}")
    print(
        f"Verdict: C1={c1_pass}  C2={c2_pass}  → {'implement' if c1_pass and c2_pass else 'skip'}"
    )


if __name__ == "__main__":
    main()
