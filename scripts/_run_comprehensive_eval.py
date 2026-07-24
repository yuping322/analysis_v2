"""
Comprehensive evaluation: pipeline (with backtest) + factor_gauntlet
on V5 champions (11) + dt_strength, dt_net_amount (13 factors total).
"""
import sys, time, logging, json
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("comprehensive_eval")

# ── Factors ──
V5_CHAMPIONS = [
    "cr_20", "bear_power", "emac_60", "volume_1m", "mass",
    "talib_mfi_14", "mom20", "cci_88", "price_3m", "talib_cci_20", "talib_ad",
]
FIXED_FACTORS = ["dt_strength", "dt_net_amount"]
ALL_FACTORS = V5_CHAMPIONS + FIXED_FACTORS  # 13 factors
START, END = "2026-01-05", "2026-07-21"

# ── Load data ──
logger.info("Loading market data...")
from analysis_v2.core import FactorCache
cache = FactorCache()
ohlcv = cache.load_market_panel(START, END)
close = ohlcv["close"]
rets = close.shift(-1) / close - 1
n_market = close.shape[1]
logger.info(f"Market: {close.shape}")

# ── Step 1: Pipeline evaluation with backtest ──
from analysis_v2.evaluation.unified_types import UnifiedConfig, FactorSpec
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator

# Build config with do_backtest=True
unified_cfg = UnifiedConfig(
    periods=(1, 5, 20),
    do_backtest=True,
    report_dir=str(Path("data_cache/temp/evaluation")),
    export_json=False,
    export_html=False,
)
evaluator = UnifiedEvaluator(config=unified_cfg)

pipeline_results = []
for name in ALL_FACTORS:
    logger.info(f"[{name}] Loading factor...")
    t0 = time.time()
    fp = cache.get(name, START, END)
    if fp is None or fp.empty:
        logger.warning(f"[{name}] No factor data — skipping")
        continue
    
    common_d = fp.index.intersection(close.index)
    common_s = fp.columns.intersection(close.columns)
    if len(common_d) < 20 or len(common_s) < 30:
        logger.warning(f"[{name}] Insufficient aligned data ({len(common_d)}d, {len(common_s)}s)")
        continue
    fp_a = fp.loc[common_d, common_s]
    cp_a = close.loc[common_d, common_s]
    n_stocks = fp_a.notna().sum(axis=1).mean()
    
    try:
        spec = FactorSpec(name=name, panel=fp_a)
        cert = evaluator.evaluate(spec, close_data=cp_a)
        q = cert.quality_gate_result
        
        row = {
            "factor": name,
            "status": cert.status,
            "grade": cert.grade,
            "n_dates": len(common_d),
            "n_stocks_avg": int(n_stocks),
            "ic_mean": getattr(q.ic_analysis, "ic_mean", None) if q else None,
            "ic_ir": getattr(q.ic_analysis, "ic_ir", None) if q else None,
            "ic_pos": getattr(q.ic_analysis, "ic_positive_ratio", None) if q else None,
            "spread_ret": getattr(q.group_analysis, "spread_return", None) if q else None,
            "spread_t": getattr(q.group_analysis, "spread_t_stat", None) if q else None,
            "ann_spread": getattr(q.group_analysis, "annualized_spread", None) if q else None,
            "max_dd": getattr(q.group_analysis, "max_drawdown", None) if q else None,
            "monotonic": getattr(q.group_analysis, "monotonicity", None) if q else None,
            "ic_decay": getattr(q.ic_analysis, "ic_decay", None) if q else None,
            "roll_ic_mean": getattr(q.stability_analysis, "rolling_ic_mean", None) if q else None,
            "turnover": getattr(q.stability_analysis, "turnover_ratio", None) if q else None,
            "coverage": getattr(q.capacity_analysis, "coverage_ratio", None) if q else None,
            "score": cert.score,
        }
        
        # Backtest result
        bt = cert.backtest_result
        if bt:
            row["bt_sharpe"] = float(bt.sharpe_ratio) if hasattr(bt, "sharpe_ratio") else None
            row["bt_ann_ret"] = float(bt.annual_return) if hasattr(bt, "annual_return") else None
            row["bt_max_dd"] = float(bt.max_drawdown) if hasattr(bt, "max_drawdown") else None
            row["bt_win_rate"] = float(bt.win_rate) if hasattr(bt, "win_rate") else None
        
        # Gate results summary
        gate_statuses = {g.gate_name: g.status for g in cert.gates} if cert.gates else {}
        row["gates_passed"] = sum(1 for s in gate_statuses.values() if s == "PASSED")
        row["gates_total"] = len(gate_statuses)
        
        pipeline_results.append(row)
        logger.info(f"[{name}] Done: IC={row.get('ic_mean', '?'):.4f}, "
                     f"score={row.get('score', '?'):.1f}, "
                     f"time={time.time()-t0:.0f}s")
    except Exception as e:
        logger.error(f"[{name}] Evaluation failed: {e}", exc_info=True)
        continue

# ── Save pipeline results ──
df = pd.DataFrame(pipeline_results)
df = df.sort_values("score", ascending=False).reset_index(drop=True)
out_path = Path("data_cache/temp/evaluation/comprehensive_pipeline_results.csv")
df.to_csv(out_path, index=False)
logger.info(f"Saved pipeline results ({len(df)} factors) to {out_path}")

# Print summary
print("\n" + "="*80)
print("PIPELINE EVALUATION (with backtest)")
print("="*80)
summary_cols = ["factor", "ic_mean", "ic_ir", "spread_ret", "spread_t", "max_dd", "monotonic", "score", "bt_sharpe", "bt_ann_ret", "gates_passed"]
for c in summary_cols:
    if c not in df.columns:
        continue
    print(f"  {c:15s}: ", end="")
    vals = []
    for _, r in df.iterrows():
        v = r.get(c)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            vals.append("N/A")
        elif isinstance(v, float):
            vals.append(f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}")
        else:
            vals.append(str(v))
    print(" | ".join(vals))

# ── Step 2: Factor Gauntlet on top 5 ──
print("\n" + "="*80)
print("FACTOR GAUNTLET (top 5)")
print("="*80)

from analysis_v2.backtesting.factor_gauntlet import run_factor_gauntlet

top5 = df.head(5)
gauntlet_results = []

for _, row in top5.iterrows():
    name = row["factor"]
    logger.info(f"[Gauntlet] Running on {name}...")
    t0 = time.time()
    
    try:
        fp = cache.get(name, START, END)
        if fp is None or fp.empty:
            continue
        common_d = fp.index.intersection(close.index)
        common_s = fp.columns.intersection(close.columns)
        fp_a = fp.loc[common_d, common_s]
        rets_a = rets.loc[common_d, common_s]
        
        report = run_factor_gauntlet(
            factor_panel=fp_a,
            returns_panel=rets_a,
            factor_name=name,
            thresholds=None,
        )
        
        elapsed = time.time() - t0
        gauntlet_results.append({
            "factor": name,
            "verdict": report.verdict if hasattr(report, "verdict") else getattr(report, "verdict", "?"),
            "summary": getattr(report, "summary", str(report))[:200],
            "time_s": int(elapsed),
        })
        logger.info(f"[Gauntlet] {name}: {gauntlet_results[-1]['verdict']} ({elapsed:.0f}s)")
    except Exception as e:
        logger.error(f"[Gauntlet] {name} failed: {e}", exc_info=True)
        gauntlet_results.append({"factor": name, "verdict": "FAILED", "summary": str(e)[:200], "time_s": 0})

# Print gauntlet results
for r in gauntlet_results:
    print(f"\n  {r['factor']:20s} → Verdict: {r['verdict']}")
    print(f"  {'':20s}   {r['summary'][:150]}")
    print(f"  {'':20s}   Time: {r['time_s']}s")

# Save final results
final = {
    "pipeline": df.to_dict("records"),
    "gauntlet": gauntlet_results,
    "total_time_s": int(time.time() - start_time) if 'start_time' in dir() else 0,
}
with open(Path("data_cache/temp/evaluation/comprehensive_results.json"), "w") as f:
    json.dump(final, f, indent=2, default=str)

print(f"\nSaved to data_cache/temp/evaluation/comprehensive_results.json")
print("DONE")
