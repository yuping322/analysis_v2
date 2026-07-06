"""验证7个候选因子的 IC（独立alpha）+ 辅助性（与RFScore正交性）

流程:
1. 用 FactorCache 加载已有缓存因子 + ohclv 数据
2. 对候选因子做 IC 计算
3. 检查正交性
4. 输出报告
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.evaluation.unified import FactorEval

START = "2023-01-01"
END = "2026-07-01"

cache = FactorCache()
eval_ = FactorEval()

# 1. 加载行情 + 基础因子
print("Loading market data...")
ohlcv = cache.load_market_panel(START, END)
close = ohlcv.get("close", pd.DataFrame())
if close.empty:
    print("ERROR: close panel is empty")
    sys.exit(1)

# 2. 计算 returns (20d forward)
ret_20d = close.pct_change(20).shift(-20)
ret_5d = close.pct_change(5).shift(-5)

# 3. 候选因子列表（直接从 FactorCache 已有的 + 专用计算）
# 预先注册因子 → 有些需要先算
CANDIDATES = {
    "资本利得突出量": "capital_gain_overhang",
    "球队硬币": "team_coin_cond_mom",
    "CPV价量相关性": "cpv_pv_corr",
    "毛利总资产比": "gross_profitability",
    "EBIT/EV企业倍数": "ebit_to_ev",
    "行业反转20日": "industry_reversal_20d",
    "行业反转60日": "industry_reversal_60d",
}

# 基准因子（RFScore 已有因子）
BENCHMARKS = {
    "质量F_SCORE": "F_SCORE",
    "盈利能力": "dim_quality",
    "PB倒数": "prod_pb_inv",
}

print(f"\nEvaluating {len(CANDIDATES)} candidate + {len(BENCHMARKS)} benchmark factors...")

factors_all = {}
for label, fname in {**CANDIDATES, **BENCHMARKS}.items():
    print(f"  Loading {label} ({fname})...", end=" ")
    panel = cache.get(fname, START, END, ffill_days=0, ohlcv_fallback=True)
    if panel.empty:
        print("EMPTY")
        continue
    print(f"OK ({panel.shape[0]}d x {panel.shape[1]} stocks)")
    factors_all[label] = panel

# 4. IC 评估
print("\n===== IC 评估 (20d 预测期) =====")
rows = []
for label, panel in factors_all.items():
    # 对齐日期
    common_dates = panel.index.intersection(ret_20d.index)
    if len(common_dates) < 20:
        rows.append({"因子": label, "IC_mean": None, "IC_IR": None, "Pos%": None, "Status": "INSUFFICIENT_DATA"})
        continue
    p = panel.loc[common_dates]
    r = ret_20d.loc[common_dates]
    ic = eval_.ic(p, r)
    if ic.empty or len(ic.dropna()) < 5:
        rows.append({"因子": label, "IC_mean": None, "IC_IR": None, "Pos%": None, "Status": "IC_EMPTY"})
        continue
    ic_mean = ic.mean()
    ic_ir = ic.mean() / ic.std() if ic.std() > 0 else 0
    pos_pct = (ic > 0).mean() * 100
    rows.append({"因子": label, "IC_mean": f"{ic_mean:.4f}", "IC_IR": f"{ic_ir:.3f}", "Pos%": f"{pos_pct:.1f}%", "Status": "OK"})

results_ic = pd.DataFrame(rows)
print(results_ic.to_string(index=False))

# 5. 正交性矩阵（候选 vs 基准）
print("\n===== 正交性矩阵（候选 vs 基准）=====")
avail = {k: v for k, v in factors_all.items() if not v.empty}
avail_list = list(avail.keys())

corr_data = {}
for i, name_i in enumerate(avail_list):
    for name_j in avail_list:
        pi = avail[name_i]
        pj = avail[name_j]
        common = pi.index.intersection(pj.index)
        if len(common) < 20:
            continue
        # 横截面秩相关：取每个日期截面 rank 后纵向拼接
        x = pi.loc[common].rank(axis=1, pct=True).values.flatten()
        y = pj.loc[common].rank(axis=1, pct=True).values.flatten()
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() < 100:
            continue
        rho = np.corrcoef(x[valid], y[valid])[0, 1]
        corr_data[(name_i, name_j)] = rho

print(f"Cross Table ({len(avail_list)} factors):")
all_names = [n for n in avail_list if any((n, n2) in corr_data for n2 in avail_list)]
for ni in all_names:
    vals = []
    for nj in all_names:
        if ni == nj:
            vals.append("1.000")
        elif (ni, nj) in corr_data:
            vals.append(f"{corr_data[(ni, nj)]:.4f}")
        else:
            vals.append(".")
    print(f"  {ni:12s}: " + " ".join(vals))

# 6. 结论
print("\n===== 结论 =====")
print(f"成功: {len(avail_list)}/{len(CANDIDATES) + len(BENCHMARKS)} 因子可加载")
for _, row in results_ic.iterrows():
    name = row["因子"]
    ic_mean = row["IC_mean"]
    ic_ir = row["IC_IR"]
    if ic_mean is None:
        print(f"  ❌ {name}: 无数据")
        continue
    ic_v = float(ic_mean)
    ir_v = float(ic_ir)
    if abs(ic_v) > 0.01 and abs(ir_v) > 1.0:
        direction = "正向" if ic_v > 0 else "负向"
        print(f"  ✅ {name}: IC={ic_v:.4f}, IR={ir_v:.3f} ({direction}显著)")
    elif abs(ic_v) > 0.005 and abs(ir_v) > 0.5:
        print(f"  ⚠️  {name}: IC={ic_v:.4f}, IR={ir_v:.3f} (弱)")
    else:
        print(f"  ❌ {name}: IC={ic_v:.4f}, IR={ir_v:.3f} (不显著)")
