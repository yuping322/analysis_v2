"""验证 Tier S/A 因子 — 用 FactorCache (预计算) + 在线计算

用法: uv run python3 scripts/verify_tier_factors.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.evaluation.unified import FactorEval

START = "2024-01-01"
END = "2026-07-01"
N_SYMBOLS = 200  # 在线计算用的股票数

cache = FactorCache()
ev = FactorEval()

# 1. 行情面板
ohlcv = cache.load_market_panel(START, END)
close = ohlcv.get("close", pd.DataFrame())
if close.empty:
    print("FATAL: no close data"); sys.exit(1)
print(f"Close panel: {close.shape}")

ret_20d = close.pct_change(20).shift(-20)
symbols_pool = close.columns.tolist()

# 2. 预计算因子
precalc = {
    "gross_profitability": "GP/A毛利总资产",
    "prod_pb_inv": "PB倒数(基准)",
}
panels = {}
for name, label in precalc.items():
    p = cache.get(name, START, END, ffill_days=0, ohlcv_fallback=True)
    if not p.empty:
        panels[name] = (label, p)
        print(f"  preload {label} ({name}): {p.shape}")
    else:
        print(f"  EMPTY: {name}")

# 3. 在线计算 TeamCoin + CGO + CPV
from analysis_v2.factors.jk2bt import TeamCoinCondMomFactor, CPVPVCorrFactor
# CGO 直接用 capital_gain_overhang（别名 cgo_capital_gain_overhang）
sym_sub = symbols_pool[:N_SYMBOLS]

for cls, name, label in [
    (TeamCoinCondMomFactor, "team_coin_cond_mom", "TeamCoin条件动量"),
    (CPVPVCorrFactor, "cpv_pv_corr", "CPV价量相关"),
]:
    try:
        f = cls()
        panel = f.compute_batch(sym_sub, end_date=END, start_date=START)
        if not panel.empty:
            panels[name] = (label, panel)
            print(f"  online {label}: {panel.shape}")
        else:
            print(f"  EMPTY online: {label}")
    except Exception as e:
        print(f"  ERR {label}: {e}")

# CGO 真实版面板 — 使用时间序列版 CGO (跳过 jk2bt 的别名冲突)
try:
    from analysis_v2.factors.capital_gain_overhang import CGOComputeBatchFactor
    f_cgo = CGOComputeBatchFactor()
    panel = f_cgo.compute_batch(sym_sub[:50], end_date=END, start_date=START)
    if not panel.empty:
        panels["cgo_capital_gain_overhang"] = ("CGO处置效应(真实)", panel)
        print(f"  online CGO: {panel.shape}")
    else:
        print("  EMPTY online: CGO")
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"  ERR CGO: {e}")

# 4. IC 评估
print(f"\n===== IC 评估 (20d 预测期) =====")
results = []
for name, (label, panel) in panels.items():
    common = panel.index.intersection(ret_20d.index)
    if len(common) < 10:
        continue
    p = panel.loc[common]
    r = ret_20d.loc[common]
    try:
        ic = ev.ic(p, r)
    except Exception as e:
        print(f"  IC err {label}: {e}")
        continue
    if ic.empty or ic.dropna().empty:
        continue
    ic_mean = float(ic.mean())
    ic_ir = float(ic_mean / ic.std()) if ic.std() > 0 else 0.0
    pos_pct = float((ic > 0).mean() * 100)
    results.append({
        "因子": label, "IC_mean": f"{ic_mean:.4f}",
        "IC_IR": f"{ic_ir:.3f}", "Pos%": f"{pos_pct:.1f}%",
        "N": len(ic.dropna()),
    })

if results:
    df_ic = pd.DataFrame(results).sort_values("IC_IR", key=lambda s: abs(pd.to_numeric(s, errors="coerce")), ascending=False)
    pd.set_option("display.max_columns", 10, "display.width", 120)
    print(df_ic.to_string(index=False))
else:
    print("No IC results")

    # 5. 正交矩阵 — 按因子对分别对齐日期, 取交集
    print(f"\n===== 正交矩阵 ({n} 因子) =====")
    labels = [panels[n][0] for n in names]
    col_w = max(len(l) for l in labels)
    header = f"{'':>{col_w}s} | " + " | ".join(f"{l:>18s}" for l in labels)
    print(header)
    print("-" * len(header))
    for i, ni in enumerate(names):
        row = f"{labels[i]:>{col_w}s} | "
        for j, nj in enumerate(names):
            if i == j:
                row += f"{'1.000':>18s} "
                continue
            pi = panels[ni][1].rank(axis=1, pct=True)
            pj = panels[nj][1].rank(axis=1, pct=True)
            cd = pi.index.intersection(pj.index)
            if len(cd) < 5:
                row += f"{'N/A':>18s} "
                continue
            x = pi.loc[cd].values.ravel()
            y = pj.loc[cd].values.ravel()
            m = ~(np.isnan(x) | np.isnan(y))
            if m.sum() < 30:
                row += f"{'N/A':>18s} "
                continue
            rho = np.corrcoef(x[m], y[m])[0, 1]
            row += f"{rho:>18.4f} "
        print(row)

# 6. 总结
print("\n===== 结论 =====")
for r in results:
    ic_m = float(r["IC_mean"])
    ic_ir = float(r["IC_IR"])
    name = r["因子"]
    status = "✅ 独立Alpha" if abs(ic_m) > 0.01 and abs(ic_ir) > 1.0 else \
             "⚠️ 弱有效" if abs(ic_m) > 0.005 and abs(ic_ir) > 0.5 else \
             "❓ IR不足" if abs(ic_m) > 0.005 else "❌ 无效"
    print(f"  {status}: {name} (IC={ic_m:.4f}, IR={ic_ir:.3f})")
