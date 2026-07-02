"""超精简回测: 直接从 raw data 计算 4 个策略因子, 跳过所有缓存."""
import sys, warnings, json, time, math
from pathlib import Path
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np

t_start = time.time()

# ======== 1. Load raw market data ========
print("[1/5] Loading market data...", flush=True)
from analysis_v2.evaluation.fast_batch_evaluator import load_raw_data
c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data("data_cache", "2025-09-01", "2026-06-30")
print(f"  c={c.shape}, range=[{c.index[0]}, {c.index[-1]}]", flush=True)

# ======== 2. 基准 ========
print("[2/5] Loading benchmark...", flush=True)
idx_dirs = sorted([d for d in Path("data_cache/market_data/daily/index_daily").glob("date=*") if d.name.split("=")[1] >= "2020-01-01"])
idx_dfs = []
for id_ in idx_dirs:
    try:
        df = pd.read_parquet(id_ / "data.parquet"); df["date"] = id_.name.split("=")[1]; idx_dfs.append(df)
    except: continue
idx_all = pd.concat(idx_dfs, ignore_index=True)
csi300 = idx_all[idx_all["index_code"] == "000300.SH"].copy().drop_duplicates("date").set_index("date").sort_index()
csi300.index = pd.to_datetime(csi300.index)
bench_series = csi300["close"].pct_change(fill_method=None).fillna(0)
print(f"  CSI300: {len(csi300)} days", flush=True)

eval_start, eval_end = "2026-01-01", "2026-06-30"
c_eval = c.loc[eval_start:eval_end]
bench_eval = bench_series.loc[eval_start:eval_end].reindex(c_eval.index).fillna(0)

# ======== 3. 构建 4+ 个因子 ========
print("[3/5] Building factors directly (no cache)...", flush=True)

# yoy_eps_q — 直接从 PE 同比变化计算
# yoy_eps_q = 每股收益同比增长率 ≈ Δ(pe_inv) / pe_inv_shifted
pe_inv = 1.0 / pe.replace(0, np.nan)
# 季度 YoY: 过去 63 个交易日的 eps 变化 ≈ pe_inv 的同比
yoy = (pe_inv - pe_inv.shift(63)) / pe_inv.shift(63).replace(0, np.nan)
yoy = yoy.replace([np.inf, -np.inf], np.nan)
factor_yoy = yoy.rank(axis=1, pct=True)
print(f"  yoy_eps_q(proxy): factor_yoy ready", flush=True)

# flow_net_mom_20: 20日净资金流强度
# = sum(returns * volume) / sum(amount)
ret_sign = concurrent_rets.copy()
flow_net = (concurrent_rets * v).rolling(20, min_periods=10).sum()
flow_amount = a_amt.rolling(20, min_periods=10).mean().replace(0, np.nan)
factor_flow = (flow_net / flow_amount).rank(axis=1, pct=True)
print(f"  flow_net_mom_20 ready", flush=True)

# liquidity_amihud: Amihud 非流动性
amihud = concurrent_rets.abs() / a_amt.replace(0, np.nan)
amihud = amihud.rolling(5, min_periods=3).mean().replace([np.inf, -np.inf], np.nan)
factor_liq = amihud.rank(axis=1, pct=True)
print(f"  liquidity_amihud ready", flush=True)

# defense_accrual_proxy: PE 变化率的滚动均值 (剔除极端值)
accrual_raw = pe.pct_change(60).replace([np.inf, -np.inf], np.nan)
accrual = accrual_raw.rolling(20, min_periods=10).mean()
factor_accrual = accrual.rank(axis=1, pct=True)
print(f"  defense_accrual_proxy ready", flush=True)

# Macro Shibor Beta
# 简化: 从 rets 与 shibor 的 120 日协方差
# 没有 shibor 数据的话用长端动量代理
macro = concurrent_rets.rolling(120, min_periods=60).std() - concurrent_rets.rolling(20, min_periods=10).std()
factor_macro = macro.rank(axis=1, pct=True)
print(f"  macro_stability_proxy ready", flush=True)

factors = [factor_yoy, factor_flow, factor_liq, factor_accrual, factor_macro]
factor_names = ["yoy_eps_q(proxy)", "flow_net_mom_20", "liquidity_amihud", "defense_accrual_proxy", "macro_stability(proxy)"]

# Forward returns (for IC calculation)
fwd_ret = rets.loc[eval_start:eval_end]

print(f"\n  IC verification (2026 H1, no look-ahead):")
for i, (fn, fp) in enumerate(zip(factor_names, factors)):
    fp_s = fp.loc[eval_start:eval_end]
    rk = fp_s.rank(axis=1, pct=True)
    fr = fwd_ret.reindex(index=fp_s.index, columns=fp_s.columns)
    mask = rk.notna() & fr.notna()
    if mask.sum().sum() > 100:
        ics = rk[mask].corrwith(fr[mask], axis=1).dropna()
        ic = ics.mean()
        ir = ic / ics.std() * math.sqrt(252) if ics.std() > 1e-10 else 0
        print(f"  {fn:<30s} IC={ic:>+7.4f}  IR={ir:>+6.2f}  N={len(ics)}")

# ======== 4. 回测 ========
print(f"\n{'='*95}", flush=True)
print(f"策略回测结果 (2026 H1, Top 30, 周调仓, Long) — 无前视泄漏", flush=True)
print(f"{'策略':<22} {'总收益':>8} {'年化':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7} {'IR':>7}", flush=True)
print(f"{'-'*75}", flush=True)

from analysis_v2.backtesting.factor_strategy import run_factor_strategy_backtest, FactorStrategyConfig

strategies = {
    "S1_GrowthFlowLiq":      {0: 0.35, 1: 0.35, 2: 0.30},
    "S2_GrowthFlow":         {0: 0.50, 1: 0.50},
    "S3_GrowthLiqDefense":   {0: 0.30, 2: 0.30, 3: 0.25, 1: 0.15},
    "S4_GrowthOnly":         {0: 1.0},
    "S5_FlowOnly":           {1: 1.0},
    "S6_LiqOnly":            {2: 1.0},
    "S7_BestPool":           {1: 0.30, 0: 0.30, 2: 0.25, 3: 0.15},
    "S8_Equal3":             {0: 1/3, 1: 1/3, 2: 1/3},
    "S9_Equal4":             {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25},
    "S10_ShortMacro":        {4: 1.0},  # Short high macro beta
}

results = {}
for sname, wmap in strategies.items():
    comp = pd.DataFrame(0.5, index=c_eval.index, columns=c_eval.columns, dtype=float)
    w_sum = sum(wmap.values())
    for fi, w in wmap.items():
        fp = factors[fi].loc[eval_start:eval_end]
        comp += (fp.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5) * (w / w_sum)

    if sname == "S10_ShortMacro":
        # Invert for short
        comp = 1.0 - comp  # rank: low macro beta = good

    cfg = FactorStrategyConfig(top_k=30, rebalance="weekly", direction="long")
    result = run_factor_strategy_backtest(c_eval, comp, config=cfg, benchmark=bench_eval)
    r = result.result
    s_rets = pd.Series(r.daily_returns, index=pd.to_datetime(r.daily_return_dates))
    b_aligned = bench_eval.reindex(s_rets.index).fillna(0)
    active = s_rets - b_aligned
    ir = active.mean() / active.std() * math.sqrt(252) if active.std() > 1e-10 else 0
    print(f"{sname:<22} {r.total_return*100:>+7.2f}% {r.annual_return*100:>+7.2f}% {r.sharpe_ratio:>7.2f} {r.max_drawdown*100:>6.1f}% {r.calmar_ratio:>7.2f} {ir:>7.2f}", flush=True)
    results[sname] = {"total_return": float(r.total_return), "annual_return": float(r.annual_return), "sharpe": float(r.sharpe_ratio), "max_drawdown": float(r.max_drawdown), "calmar": float(r.calmar_ratio), "ir": float(ir)}

csi_tr = float((1 + bench_eval).prod() - 1)
print(f"{'CSI300':<22} {csi_tr*100:>+7.2f}%", flush=True)

# ======== 5. 随机对照 ========
print(f"\n[4/5] Random portfolio benchmarks (50 samples)...", flush=True)
np.random.seed(42)
n_stocks = c_eval.shape[1]
rand_rets = []
for i in range(50):
    rand_scores = pd.DataFrame(np.random.rand(c_eval.shape[0], n_stocks), index=c_eval.index, columns=c_eval.columns)
    rand_result = run_factor_strategy_backtest(c_eval, rand_scores, config=FactorStrategyConfig(top_k=30, rebalance="weekly", direction="long"), benchmark=bench_eval)
    rand_rets.append(float(rand_result.result.total_return))
    if (i+1) % 10 == 0:
        print(f"  {i+1}/50...", flush=True)
rand_mean = float(np.mean(rand_rets))
rand_std = float(np.std(rand_rets))
rand_sharpe_mean = 0.0  # random portfolios should have ~0 sharpe
print(f"{'Random(50)':<22} {rand_mean*100:>+7.2f}% ± {rand_std*100:.2f}%", flush=True)

# ======== Save ========
print(f"[5/5] Saving results...", flush=True)
out_path = Path("scripts/strategy_a/candidate_results_leak_fixed.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump({
        "strategies": results,
        "benchmark": {"csi300_total_return": csi_tr, "random_50_avg": rand_mean, "random_50_std": rand_std, "random_50_rets": rand_rets},
        "meta": {"elapsed_seconds": time.time() - t_start, "eval_period": f"{eval_start}~{eval_end}", "top_k": 30, "rebalance": "weekly", "look_ahead_fixed": True}
    }, f, indent=2, default=str)

print(f"\n✅ 完成 ({time.time()-t_start:.0f}s)")
print(f"   结果: {out_path}")
