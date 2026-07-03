"""
完整管线：backtesting + IC 评估。
修复数据加载——naive 处理 adjust 字段
"""
import sys, warnings, json, time, glob, os
from pathlib import Path

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from analysis_v2.backtesting.factor_strategy import run_factor_strategy_backtest, FactorStrategyConfig
from analysis_v2.core.config import MARKET_DATA_DIR

# ── 数据加载（修复 naive adjust 问题）──
def load_data():
    t0 = time.time()
    base = MARKET_DATA_DIR / "daily"
    start, end = "2023-10-01", "2026-06-30"

    sdirs = sorted(glob.glob(str(base / "stock_daily" / "date=*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]

    dfs = []
    for d in sdirs:
        date_str = d.split("date=")[1]
        f = os.path.join(d, "data.parquet")
        if not os.path.exists(f):
            continue
        df = pd.read_parquet(f, columns=["symbol","close","amount","adjust"])
        # 只保留 qfq（2025+ 数据）或 none（2023-2024 老数据没有复权）
        df = df[df["adjust"].isin(["qfq", "none"])]
        df["date"] = date_str
        dfs.append(df)

    ohlcv = pd.concat(dfs, ignore_index=True)
    ohlcv["symbol"] = ohlcv["symbol"].str.lower()
    ohlcv = ohlcv.drop_duplicates(subset=["date","symbol"])

    cp = ohlcv.pivot(index="date", columns="symbol", values="close").sort_index().astype(float)
    cp.index = pd.to_datetime(cp.index)
    a = ohlcv.pivot(index="date", columns="symbol", values="amount").sort_index().astype(float)
    a.index = pd.to_datetime(a.index)

    adv = a.rolling(60, min_periods=20).mean()
    top800 = adv.rank(axis=1, ascending=False) <= 800
    keep = set(top800.any(axis=0)[top800.any(axis=0)].index) & set(cp.columns)
    cp = cp[sorted(keep)]

    vdirs = sorted(glob.glob(str(base / "stock_valuation" / "date=*")))
    vdirs = [d for d in vdirs if start <= d.split("date=")[1] <= end]
    vdfs = []
    for d in vdirs:
        f = os.path.join(d, "data.parquet")
        if os.path.exists(f):
            try:
                df = pd.read_parquet(f, columns=["symbol","pe_ratio"])
                df["date"] = d.split("date=")[1]
                vdfs.append(df)
            except: pass
    if vdfs:
        val = pd.concat(vdfs, ignore_index=True)
        val["symbol"] = val["symbol"].str.lower()
        val = val.drop_duplicates(subset=["date","symbol"])
        pe = val.pivot(index="date", columns="symbol", values="pe_ratio").sort_index().astype(float)
        pe.index = pd.to_datetime(pe.index)
        common = cp.columns.intersection(pe.columns)
        cp = cp[common]; pe = pe.reindex(index=cp.index, columns=common)
    else:
        pe = pd.DataFrame(index=cp.index, columns=cp.columns, dtype=float)

    print(f"  Loaded: {cp.shape[0]}d x {cp.shape[1]} stocks ({time.time()-t0:.1f}s)", flush=True)
    return cp, pe

def build_s8(cp, pe):
    pe_inv = 1.0 / pe.replace(0, np.nan)
    yoy = (pe_inv - pe_inv.shift(63)) / pe_inv.shift(63).replace(0, np.nan)
    f_growth = yoy.replace([np.inf,-np.inf], np.nan).rank(axis=1, pct=True).clip(0.01, 0.99)
    acc = pe.pct_change(60).replace([np.inf,-np.inf], np.nan)
    f_def = acc.rolling(20, min_periods=10).mean().rank(axis=1, pct=True).clip(0.01, 0.99)
    return f_growth * 0.6 + f_def * 0.4

# ═══════════ Part 1: backtesting ═══════════
print("=" * 65, flush=True)
print("Part 1: backtesting.factor_strategy", flush=True)
print("=" * 65, flush=True)

cp, pe = load_data()
print("  构建 S8_GrowthDefense...", flush=True)
comp = build_s8(cp, pe)
nn_avg = comp.notna().sum(axis=1).mean()
print(f"  因子面板: {comp.shape}, 平均 {nn_avg:.0f} 只/日", flush=True)

periods = [("2024全年","2024-01-01","2024-12-31"),("2025H1","2025-01-01","2025-06-30"),
           ("2025H2","2025-07-01","2025-12-31"),("2026H1","2026-01-01","2026-06-30")]

bt_results = {}
for topk in [30, 50]:
    bt_results[f"top{topk}"] = []
    print(f"\n  ── Top-{topk} ──", flush=True)
    print(f"  {'期间':<10} {'总收益':>9} {'年化':>9} {'Sharpe':>7} {'MaxDD':>9} {'Calmar':>8}", flush=True)
    print(f"  {'-'*58}", flush=True)
    for pn, ps, pe_ in periods:
        cfg = FactorStrategyConfig(top_k=topk, rebalance="weekly", direction="long")
        r = run_factor_strategy_backtest(cp.loc[ps:pe_], comp.loc[ps:pe_], config=cfg).result
        bt_results[f"top{topk}"].append({"period":pn,"ret":r.total_return,"sharpe":r.sharpe_ratio,"mdd":r.max_drawdown})
        print(f"  {pn:<10} {r.total_return*100:>+7.2f}% {r.annual_return*100:>+7.2f}% "
              f"{r.sharpe_ratio:>6.2f} {r.max_drawdown*100:>7.1f}% {r.calmar_ratio:>7.2f}", flush=True)

# ═══════════ Part 2: IC 评估 ═══════════
print("\n" + "=" * 65, flush=True)
print("Part 2: IC 评估（无泄漏验证）", flush=True)
print("=" * 65, flush=True)

from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval

concurrent = cp.pct_change().fillna(0)
panels = {"S8_GrowthDefense": comp}
ic_df = fast_ic_eval(panels, concurrent, min_dates=20, min_stocks=50)
print(f"  IC 评估行数: {len(ic_df)}", flush=True)

if len(ic_df) > 0:
    row = ic_df.iloc[0]
    print(f"\n  S8_GrowthDefense IC:", flush=True)
    print(f"    均值 IC:  {row['ic_mean']:.4f}", flush=True)
    print(f"    均值 IR:  {row['ic_ir']:.4f}", flush=True)
    print(f"    IC 标准差: {row['ic_std']:.4f}", flush=True)
    hit = row.get('ic_positive_pct', 0) * 100 if 'ic_positive_pct' in row else 0
    print(f"    正 IC 占比: {hit:.1f}%", flush=True)
    leak = abs(row['ic_mean']) > 0.05
    print(f"\n    前视泄漏检测: {'⚠️  IC={:.4f}'.format(row['ic_mean']) if leak else '✅  IC={:.4f} < 0.05，无泄漏'.format(row['ic_mean'])}", flush=True)
else:
    print("  ⚠️  IC 评估返回空", flush=True)

# 保存
out = Path("scripts/strategy_a/results/full_pipeline_results.json")
out.write_text(json.dumps(bt_results, indent=2, default=str))
print(f"\n✅ 完成。结果保存到 {out}", flush=True)
