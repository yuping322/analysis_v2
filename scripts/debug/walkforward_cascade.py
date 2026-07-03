#!/usr/bin/env python3
"""
Walkforward Validation for CASCADE Prediction System

Validates the CASCADE system (premium-based exposure override) using 3-fold
walkforward cross-validation, replicating the Phase D hybrid approach.

Results go to: data_cache/temp/research/cascade_walkforward/
"""

from __future__ import annotations
import logging, warnings, time, json, os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("walkforward")

# ── Paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PREM_FILE = PROJECT_ROOT / "data_cache/market_data/daily/premium/premium_regime.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data_cache/temp/research/cascade_walkforward"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Constants ──
TC_COMMISSION = 0.0004    # 0.04% per side
TC_STAMP_TAX = 0.0010     # 0.10% on sell only
CASCADE_WEIGHTS = {"prem_z": 0.4, "prem_accel_z": 0.3, "quintile_dev": 0.3}
QUINTILE_EXP = {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 1.0}

# ── Walkforward folds ──
FOLDS = [
    ("Fold_1", "2023-07-01", "2024-07-01"),
    ("Fold_2", "2024-07-01", "2025-07-01"),
    ("Fold_3", "2025-07-01", "2027-01-01"),
]

THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.5]
FREQUENCIES = [7, 10]


# ═══════════════════════════════════════════════════════════════
#  Data Loading & Feature Engineering
# ═══════════════════════════════════════════════════════════════

def load_premium_data() -> pd.DataFrame:
    """Load premium regime data and rename columns for clarity."""
    df = pd.read_parquet(PREM_FILE)
    df = df.sort_values("date").reset_index(drop=True)
    # Keep only what we need
    keep = ["date", "premium", "premium_bps", "market_ret", "position", "regime"]
    df = df[[c for c in keep if c in df.columns]]
    log.info(f"Loaded {len(df)} days of premium data: {df['date'].min()} → {df['date'].max()}")
    return df


def compute_cascade_features(df: pd.DataFrame, min_window: int = 20) -> pd.DataFrame:
    """
    Compute cascade signal features from premium data.
    Uses expanding window starting from min_window days.
    """
    result = df.copy()
    
    # 1. Rolling premium stats (expanding from min_window)
    result["prem_mean"] = result["premium"].expanding(min_periods=min_window).mean()
    result["prem_std"] = result["premium"].expanding(min_periods=min_window).std()
    
    # 2. Premium z-score
    result["prem_z"] = (result["premium"] - result["prem_mean"]) / result["prem_std"].clip(lower=1e-8)
    # Clip extreme values
    result["prem_z"] = result["prem_z"].clip(-5, 5)
    
    # 3. Premium acceleration (first difference)
    result["prem_accel"] = result["premium"].diff()
    
    # 4. Acceleration rolling stats
    result["accel_mean"] = result["prem_accel"].expanding(min_periods=min_window).mean()
    result["accel_std"] = result["prem_accel"].expanding(min_periods=min_window).std()
    
    # 5. Acceleration z-score
    result["prem_accel_z"] = (result["prem_accel"] - result["accel_mean"]) / result["accel_std"].clip(lower=1e-8)
    result["prem_accel_z"] = result["prem_accel_z"].clip(-5, 5)
    
    # 6. Quintile computation (rolling, using 60-day historical window)
    def compute_quintile(premium_series: pd.Series) -> pd.Series:
        """Assign rolling quintile (1-5) based on expanding window."""
        quintiles = pd.Series(index=premium_series.index, dtype=float)
        for i in range(min_window, len(premium_series)):
            window = premium_series.iloc[:i]
            bins = np.percentile(window, [20, 40, 60, 80])
            val = premium_series.iloc[i]
            q = 5
            if val <= bins[0]: q = 1
            elif val <= bins[1]: q = 2
            elif val <= bins[2]: q = 3
            elif val <= bins[3]: q = 4
            quintiles.iloc[i] = q
        # Fill early values with forward fill from first valid
        quintiles = quintiles.ffill().bfill(3.0)
        return quintiles
    
    result["prem_quintile"] = compute_quintile(result["premium"])
    
    # 7. Quintile deviation (-1 to 1, where 3 is neutral)
    result["quintile_dev"] = (result["prem_quintile"] - 3.0) / 2.0
    
    # 8. Composite cascade score
    result["cascade_score"] = (
        CASCADE_WEIGHTS["prem_z"] * result["prem_z"] +
        CASCADE_WEIGHTS["prem_accel_z"] * result["prem_accel_z"] +
        CASCADE_WEIGHTS["quintile_dev"] * result["quintile_dev"]
    )
    
    # 9. Get base exposure from quintile
    result["base_exposure"] = result["prem_quintile"].map(QUINTILE_EXP)
    
    log.info(f"Cascade score range: {result['cascade_score'].min():.3f} → {result['cascade_score'].max():.3f}")
    
    return result


# ═══════════════════════════════════════════════════════════════
#  Backtest Engine
# ═══════════════════════════════════════════════════════════════

def run_backtest(df: pd.DataFrame, threshold: float = 0.75, 
                 base_freq: int = 10) -> dict:
    """
    Hybrid backtest: base frequency rebalance + daily cascade override.
    
    Returns dict with metrics and daily records.
    """
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    
    # Initialize tracking
    base_exp = 0.5  # Starting exposure
    current_exp = 0.5
    cash = 1.0  # Notional cash (for return calc, initial = 1.0)
    portfolio_value = 1.0
    prev_position = 0.0
    
    daily_records = []
    
    for i, row in df.iterrows():
        date = row["date"]
        market_ret = row["market_ret"]
        cascade_score = row["cascade_score"]
        quintile_exp = row["base_exposure"]
        
        # ── 1. Determine target exposure ──
        
        # Base rebalance: update base_exp at frequency intervals
        if i % base_freq == 0:
            base_exp = quintile_exp
        
        # Cascade override
        target_exp = base_exp
        
        # Bullish override
        if cascade_score > threshold:
            if cascade_score > 1.5:
                target_exp = min(1.3 * base_exp, 1.0)  # Cap at 100%
            elif cascade_score > 1.0:
                target_exp = min(1.3 * base_exp, 1.0)
            else:
                target_exp = min(1.3 * base_exp, 1.0)
        
        # Bearish override
        if cascade_score < -threshold:
            if cascade_score < -1.5:
                target_exp = 0.0  # Full cash
            elif cascade_score < -1.0:
                target_exp = 0.3 * base_exp
            else:
                target_exp = 0.7 * base_exp
        
        target_exp = max(0.0, min(1.0, target_exp))
        override_active = (cascade_score > threshold) or (cascade_score < -threshold)
        
        # ── 2. Compute daily return ──
        daily_ret = market_ret * current_exp
        
        # ── 3. Compute transaction cost ──
        chg = abs(target_exp - current_exp)
        if chg > 0.001:  # Only incur cost if meaningful change
            sell = max(0.0, current_exp - target_exp)  # What we sell
            buy = max(0.0, target_exp - current_exp)    # What we buy
            tc = chg * TC_COMMISSION  # Commission on total change
            tc += sell * TC_STAMP_TAX  # Stamp tax on sell only
            daily_ret -= tc
        else:
            tc = 0.0
            sell = 0.0
        
        # ── 4. Update state ──
        portfolio_value *= 1.0 + daily_ret
        current_exp = target_exp
        
        # ── 5. Record ──
        daily_records.append({
            "date": date,
            "market_ret": market_ret,
            "base_exp": base_exp,
            "target_exp": target_exp,
            "chg": chg,
            "sell": sell,
            "tc": tc,
            "net_ret": daily_ret,
            "cascade_score": cascade_score,
            "override": 1 if override_active else 0,
            "portfolio_value": portfolio_value,
        })
    
    # ── Compute metrics ──
    records = pd.DataFrame(daily_records)
    results = compute_backtest_metrics(records)
    results["records"] = records
    return results


def compute_backtest_metrics(records: pd.DataFrame) -> dict:
    """Compute performance metrics from daily records."""
    # Get daily net returns
    if "net_ret" in records.columns:
        returns = records["net_ret"].values
    elif "portfolio_value" in records.columns:
        eq = records["portfolio_value"].values
        returns = np.diff(eq) / eq[:-1]
    else:
        return {}
    
    n = len(returns)
    if n < 20:
        return {"error": "insufficient data"}
    
    ann_ret = float(np.mean(returns) * 252)
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    
    cum = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    max_dd = float(np.min(dd))
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0
    
    # TC analysis
    tc_ann = float(np.sum(records["tc"].values) * 252 / n) if "tc" in records.columns else 0.0
    n_overrides = int(records["override"].sum()) if "override" in records.columns else 0
    n_trades = int((records["chg"] > 0.001).sum()) if "chg" in records.columns else 0
    
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "tc_ann": tc_ann,
        "n_overrides": n_overrides,
        "n_trades": n_trades,
        "n_days": n,
        "total_return": float(cum[-1] - 1.0) if len(cum) > 0 else 0.0,
    }


# ═══════════════════════════════════════════════════════════════
#  Walkforward Validation
# ═══════════════════════════════════════════════════════════════

def walkforward_validate(df: pd.DataFrame) -> dict:
    """
    3-fold walkforward validation of CASCADE system.
    
    1. Split data into train/test by date
    2. Grid search threshold + base_freq on train set
    3. Apply best params to test set
    4. Collect OOS results across all folds
    """
    results = {
        "experiment": "cascade_walkforward",
        "timestamp": datetime.now().isoformat(),
        "folds": [],
    }
    
    for fold_name, train_end, test_end in FOLDS:
        log.info(f"\n{'='*60}")
        log.info(f"Fold: {fold_name}")
        log.info(f"{'='*60}")
        
        # Split data
        train = df[df["date"] < train_end].copy()
        test = df[(df["date"] >= train_end) & (df["date"] < test_end)].copy()
        
        log.info(f"  Train: {len(train)} days ({train['date'].min() if len(train) > 0 else 'N/A'} → {train['date'].max() if len(train) > 0 else 'N/A'})")
        log.info(f"  Test:  {len(test)} days ({test['date'].min() if len(test) > 0 else 'N/A'} → {test['date'].max() if len(test) > 0 else 'N/A'})")
        
        if len(train) < 100 or len(test) < 50:
            log.warning(f"  Skipping fold: insufficient data")
            continue
        
        # ── Grid search on training data ──
        best_sharpe = -999.0
        best_params = {}
        train_results = []
        
        for freq in FREQUENCIES:
            for thresh in THRESHOLDS:
                bt = run_backtest(train, threshold=thresh, base_freq=freq)
                if "error" in bt:
                    continue
                train_results.append({
                    "freq": freq, "threshold": thresh,
                    "sharpe": bt["sharpe"], "ann_return": bt["ann_return"],
                    "max_dd": bt["max_dd"], "tc_ann": bt["tc_ann"],
                })
                if bt["sharpe"] > best_sharpe:
                    best_sharpe = bt["sharpe"]
                    best_params = {"freq": freq, "threshold": thresh}
        
        log.info(f"  Best train params: freq={best_params.get('freq','N/A')}d, threshold={best_params.get('threshold','N/A')}")
        log.info(f"  Best train Sharpe: {best_sharpe:.4f}")
        
        # ── Apply best params to test data ──
        if not best_params:
            log.warning("  No valid params found, skipping test")
            continue
        
        test_result = run_backtest(test, threshold=best_params["threshold"], 
                                    base_freq=best_params["freq"])
        
        log.info(f"  Test Sharpe: {test_result.get('sharpe', 0):.4f}")
        log.info(f"  Test AnnRet: {test_result.get('ann_return', 0)*100:.1f}%")
        log.info(f"  Test MaxDD: {test_result.get('max_dd', 0)*100:.1f}%")
        log.info(f"  Test TC/yr: {test_result.get('tc_ann', 0)*100:.2f}%")
        log.info(f"  Test Overrides: {test_result.get('n_overrides', 0)}")
        
        # ── Baseline test (no cascade, just base frequency) ──
        baseline_result = run_backtest(test, threshold=999.0, 
                                        base_freq=best_params["freq"])
        
        log.info(f"  Baseline Test Sharpe: {baseline_result.get('sharpe', 0):.4f}")
        
        fold = {
            "name": fold_name,
            "train": {"n_days": len(train), "dates": [str(train["date"].min()), str(train["date"].max())]},
            "test": {"n_days": len(test), "dates": [str(test["date"].min()), str(test["date"].max())]},
            "best_params": best_params,
            "best_train_sharpe": best_sharpe,
            "train_grid": train_results,
            "test": test_result,
            "baseline_test": baseline_result,
        }
        
        # Remove records from summary (keep in parquet)
        fold_summary = {k: v for k, v in fold.items() if k != "train_grid"}
        results["folds"].append(fold_summary)
    
    # ── Overall summary ──
    oos_sharpes = [f["test"]["sharpe"] for f in results["folds"] if "test" in f]
    baseline_sharpes = [f["baseline_test"]["sharpe"] for f in results["folds"] if "baseline_test" in f]
    
    results["summary"] = {
        "mean_oos_sharpe_cascade": float(np.mean(oos_sharpes)) if oos_sharpes else 0,
        "mean_oos_sharpe_baseline": float(np.mean(baseline_sharpes)) if baseline_sharpes else 0,
        "sharpe_improvement": float(np.mean(oos_sharpes) - np.mean(baseline_sharpes)) if oos_sharpes and baseline_sharpes else 0,
        "per_fold": [
            {"fold": f["name"], "cascade": f.get("test", {}).get("sharpe", 0),
             "baseline": f.get("baseline_test", {}).get("sharpe", 0)}
            for f in results["folds"]
        ],
    }
    
    return results


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    log.info("CASCADE Walkforward Validation")
    
    # 1. Load data
    df = load_premium_data()
    
    # 2. Compute cascade features
    df = compute_cascade_features(df)
    
    # 3. Run walkforward validation
    results = walkforward_validate(df)
    
    # 4. Full period test for reference (using best params from fold 1 for simplicity)
    log.info(f"\n{'='*60}")
    log.info("Full Period Reference")
    log.info(f"{'='*60}")
    
    best_params_avg = {}
    for f in results["folds"]:
        for k, v in f["best_params"].items():
            best_params_avg.setdefault(k, []).append(v)
    # Use median of best params across folds
    full_params = {}
    if "freq" in best_params_avg:
        full_params["freq"] = int(np.median(best_params_avg["freq"]))
    if "threshold" in best_params_avg:
        full_params["threshold"] = float(np.median(best_params_avg["threshold"]))
    
    if full_params:
        log.info(f"  Using median params: {full_params}")
        full_cascade = run_backtest(df, threshold=full_params["threshold"], base_freq=full_params["freq"])
        full_baseline = run_backtest(df, threshold=999.0, base_freq=full_params["freq"])
        
        results["full_period"] = {
            "params": full_params,
            "cascade": full_cascade,
            "baseline": full_baseline,
        }
        log.info(f"  Full Cascade Sharpe: {full_cascade.get('sharpe', 0):.4f}")
        log.info(f"  Full Baseline Sharpe: {full_baseline.get('sharpe', 0):.4f}")
    
    # 5. Save results
    elapsed = time.time() - t0
    results["elapsed_seconds"] = round(elapsed, 1)
    
    # Save JSON (summary without records)
    save_results = {}
    for k, v in results.items():
        if k == "folds":
            save_results["folds"] = []
            for f in v:
                f_clean = {}
                for fk, fv in f.items():
                    if fk not in ("records", "train_grid"):
                        f_clean[fk] = fv
                save_results["folds"].append(f_clean)
        elif k == "full_period":
            save_results["full_period"] = {
                "params": v.get("params", {}),
                "cascade": {kk: vv for kk, vv in v.get("cascade", {}).items() if kk != "records"},
                "baseline": {kk: vv for kk, vv in v.get("baseline", {}).items() if kk != "records"},
            }
        else:
            save_results[k] = v
    
    with open(f"{OUTPUT_DIR}/result.json", "w") as f:
        json.dump(save_results, f, ensure_ascii=False, indent=2, default=str)
    
    # Save full data as parquet
    # Collect all per-fold records
    all_records = []
    for f in results["folds"]:
        if "records" in f:
            rdf = f["records"].copy()
            rdf["fold"] = f["name"]
            all_records.append(rdf)
    
    if "full_period" in results and "records" in results["full_period"].get("cascade", {}):
        fdf = results["full_period"]["cascade"]["records"].copy()
        fdf["fold"] = "full_period"
        all_records.append(fdf)
    
    if all_records:
        full_df = pd.concat(all_records, ignore_index=True)
        full_df.to_parquet(f"{OUTPUT_DIR}/all_records.parquet")
    
    # ── Print summary ──
    print(f"\n{'='*80}")
    print(f"CASCADE WALKFORWARD VALIDATION RESULTS")
    print(f"{'='*80}")
    print(f"")
    print(f"  OOS Summary (mean across {len(results['folds'])} folds):")
    print(f"    CASCADE mean OOS Sharpe:  {results['summary']['mean_oos_sharpe_cascade']:.4f}")
    print(f"    Baseline mean OOS Sharpe: {results['summary']['mean_oos_sharpe_baseline']:.4f}")
    print(f"    Improvement:               {results['summary']['sharpe_improvement']:.4f}")
    print(f"")
    print(f"  Per-fold OOS Sharpe:")
    for f in results["summary"]["per_fold"]:
        delta = f.get("cascade", 0) - f.get("baseline", 0)
        print(f"    {f['fold']:15s}  CASCADE={f.get('cascade', 0):.4f}  Baseline={f.get('baseline', 0):.4f}  Δ={delta:+.4f}")
    print(f"")
    
    if "full_period" in results:
        fp = results["full_period"]
        cascade = fp["cascade"]
        baseline = fp["baseline"]
        print(f"  Full Period ({len(df)} days):")
        print(f"    CASCADE:  Sharpe={cascade.get('sharpe', 0):.4f}  Ret={cascade.get('ann_return',0)*100:.1f}%  Vol={cascade.get('ann_vol',0)*100:.1f}%  DD={cascade.get('max_dd',0)*100:.1f}%  TC/yr={cascade.get('tc_ann',0)*100:.2f}%")
        print(f"    Baseline: Sharpe={baseline.get('sharpe', 0):.4f}  Ret={baseline.get('ann_return',0)*100:.1f}%  Vol={baseline.get('ann_vol',0)*100:.1f}%  DD={baseline.get('max_dd',0)*100:.1f}%  TC/yr={baseline.get('tc_ann',0)*100:.2f}%")
    
    print(f"\n  Elapsed: {elapsed:.1f}s")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print(f"{'='*80}")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
