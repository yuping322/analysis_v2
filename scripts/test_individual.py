"""Test individual factors on 2024 data via QuantGPT backtest"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/QuantGPT")
from quantgpt.infra.task_executor import _run_backtest_precomputed_in_process
from quantgpt.strategy._grading import grade_aplus

DATA = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors_all")

# Load top 10 factors from scan + meta columns
scan = pd.read_csv("output/factor_eval/factor_scan_2026.csv")
scan["_abs_ic"] = scan["ic_mean"].abs()
top = scan.nlargest(10, "_abs_ic")
cols = ["instrument", "trade_date", "close", "open", "high", "low", "volume", "amount", *top["factor"].tolist()]
t0 = time.time()
dfs = []
for f in sorted((DATA / "2024").glob("factors_*.csv"))[:120]:
    use = [c for c in cols if c in pd.read_csv(f, nrows=1).columns]
    dfs.append(pd.read_csv(f, usecols=use))
full = pd.concat(dfs, ignore_index=True)
full["trade_date"] = pd.to_datetime(full["trade_date"])
full = full.rename(columns={"instrument": "stock_code"})
full = full.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
print(
    f"Loaded {len(full)} rows, {full['trade_date'].nunique()} days in {time.time() - t0:.1f}s"
)

# Test each individual factor
market_df = full[
    ["trade_date", "stock_code", "close", "open", "high", "low", "volume", "amount"]
].copy()
print("\nSingle factor backtests:")
print(f"{'Factor':35s} {'IC':>8s} {'IR':>6s} {'Sharpe':>7s} {'Turn':>6s} {'Grade':>5s}")
print("-" * 70)
for col in top["factor"].tolist():
    fv = full[col].values.astype(float)
    # Invert negative IC
    ic_row = top[top["factor"] == col].iloc[0]
    if ic_row["ic_mean"] < 0:
        fv = -fv
    try:
        bt = _run_backtest_precomputed_in_process(
            market_df, 5, 5, 0.003, pd.Series(fv, index=full.index)
        )
    except:
        continue
    if bt.get("_insufficient_data"):
        continue
    ic, ir = bt.get("ic_mean", 0), bt.get("ic_ir", 0)
    sh, turn = bt.get("top_group_sharpe", 0), bt.get("turnover", 1)
    g = grade_aplus(
        {"rank_ic": abs(ic), "sharpe": sh, "turnover": turn, "metric_path": "full"}
    )
    print(f"{col:35s} {ic:+8.4f} {ir:6.3f} {sh:7.2f} {turn:6.3f} {g:>5s}")
