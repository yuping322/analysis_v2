"""
Stock Liquidity Threshold for ETF-Style Momentum Rotation

Computes monthly liquidity deciles for A-shares 2020-2026 and measures:
  - 25-day momentum factor IC vs next 5d return per decile
  - Top-1 momentum strategy hit rate per decile
  - Approximate slippage impact
Finds the minimum liquidity threshold for effective momentum rotation.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Ensure we can import analysis_v2
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore")

from analysis_v2.core.config import (
    TEMP_REPORTS_DIR,
)
from analysis_v2.core.factor_cache import FactorCache

START = "2020-01-01"
END = "2026-07-03"
N_GROUPS = 10
MOMENTUM_WINDOW = 25
FORWARD_RETURN = 5

OUTPUT_DIR = TEMP_REPORTS_DIR / "liquidity_threshold"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load Market Data ──────────────────────────────────────────
print("Loading market data via FactorCache...")
cache = FactorCache()
panels = cache.load_market_panel(
    START,
    END,
    columns=[
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "turnover_rate",
    ],
)

close = panels.get("close", pd.DataFrame())
volume = panels.get("volume", pd.DataFrame())
amount = panels.get("amount", pd.DataFrame())
turnover = panels.get("turnover_rate", pd.DataFrame())

# If turnover_rate column is all NaN (pre-2019), create empty frame
if turnover.empty or turnover.dropna(how="all").empty:
    turnover = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

if close.empty:
    print("ERROR: No market data loaded. Check data_cache.")
    sys.exit(1)

dates = close.index.sort_values()
print(f"Loaded {len(close.columns)} stocks x {len(dates)} dates")

# ── 2. Compute returns ───────────────────────────────────────────
returns = close.pct_change()
fwd_5d_returns = close.shift(-FORWARD_RETURN).pct_change(FORWARD_RETURN)

# ── 3. Monthly liquidity metrics ─────────────────────────────────
print("Computing monthly liquidity metrics...")

# Resample to monthly for liquidity measures
monthly_dates = pd.to_datetime(
    [d for d in dates if d.month != (d - pd.Timedelta(days=1)).month] or [dates[-1]]
).sort_values()
monthly_dates = dates[dates.isin(monthly_dates)]
if len(monthly_dates) == 0:
    monthly_dates = dates[::21][1:]  # approximate monthly

# Use monthly date-specific liquidity (average over last ~21 days)
# For each month-end date, compute 21-day averages of volume/amount/turnover
# Amihud: 21-day median of |return|/amount (in millions)

results = []
all_monthly_data = []

# Find dates that exist in the close panel (sub of all panels)
valid_dates_close = close.dropna(how="all").index
valid_dates_volume = volume.dropna(how="all").index.intersection(valid_dates_close)
valid_dates_amount = amount.dropna(how="all").index.intersection(valid_dates_close)
valid_dates = valid_dates_close.intersection(valid_dates_amount).intersection(
    valid_dates_volume
)

volume = volume.loc[valid_dates]
amount = amount.loc[valid_dates]
close = close.loc[valid_dates]
turnover = turnover.loc[turnover.index.intersection(valid_dates)]
returns = returns.loc[valid_dates]
fwd_5d_returns = fwd_5d_returns.loc[valid_dates]
dates = valid_dates.sort_values()

for i, dt in enumerate(monthly_dates):
    if dt not in dates:
        continue
    if i < 1:
        continue
    dt_loc = dates.get_loc(dt)
    start_loc = max(0, dt_loc - 21)

    # Slice last 21 days using integer location for safety
    date_slice_dates = dates[start_loc : dt_loc + 1]

    vol_sub = volume.loc[date_slice_dates]
    amt_sub = amount.loc[date_slice_dates]
    ret_sub = returns.loc[date_slice_dates]
    close_sub = close.loc[date_slice_dates]

    # Turnover may have NaN; handle carefully
    tr_dates_avail = turnover.index.intersection(date_slice_dates)
    if len(tr_dates_avail) > 0:
        tr_sub = turnover.loc[tr_dates_avail]
    else:
        tr_sub = pd.DataFrame(
            index=date_slice_dates, columns=close_sub.columns, dtype=float
        )

    # Volume in shares
    avg_volume = vol_sub.mean(axis=0)

    # Turnover in yuan
    avg_amount = amt_sub.mean(axis=0)

    # Turnover rate (%)
    avg_tr = tr_sub.mean(axis=0)

    # Amihud illiquidity: median(|return| / amount) — price impact per yuan traded
    # Higher = more illiquid. Typical range: 1e-10 (liquid) to 1e-6 (illiquid)
    amihud = (ret_sub.abs() / amt_sub.replace(0, np.nan)).median(axis=0)
    amihud = amihud.replace([np.inf, -np.inf], np.nan)

    # Combine into composite liquidity score
    liq = pd.DataFrame(
        {
            "avg_volume": avg_volume,
            "avg_amount": avg_amount,
            "avg_tr": avg_tr,
            "amihud": amihud,
        }
    )
    liq["date"] = dt

    # Forward 5d returns at this date
    if dt in fwd_5d_returns.index:
        liq["fwd_5d_ret"] = fwd_5d_returns.loc[dt]
    else:
        liq["fwd_5d_ret"] = np.nan

    # Momentum (25d price change)
    if dt in close.index:
        mom_start = (
            close.loc[dt] / close.loc[dates[max(0, dt_loc - MOMENTUM_WINDOW)]] - 1
        )
        liq["mom_25d"] = mom_start
    else:
        liq["mom_25d"] = np.nan

    all_monthly_data.append(liq)

# Concatenate all monthly data
all_data = pd.concat(all_monthly_data, ignore_index=True)

# ── 4. Decile analysis ───────────────────────────────────────────
print("Running decile analysis...")

# Define liquidity dimensions
liquidity_dims = {
    "Avg Daily Volume (shares)": "avg_volume",
    "Avg Daily Turnover (CNY)": "avg_amount",
    "Avg Daily Turnover Rate (%)": "avg_tr",
    "Amihud Illiquidity (low=good)": "amihud",
}

combined_rows = []
decile_stats = []

for dim_name, col in liquidity_dims.items():
    is_amihud = col == "amihud"
    for dt in sorted(all_data["date"].unique()):
        sub = all_data[all_data["date"] == dt].dropna(
            subset=[col, "mom_25d", "fwd_5d_ret"]
        )
        if len(sub) < 20:
            continue
        # Rank: highest is most liquid (for amihud, lowest is most liquid)
        if is_amihud:
            sub = sub.copy()
            sub["liq_rank"] = sub[col].rank(ascending=True, pct=True)
        else:
            sub = sub.copy()
            sub["liq_rank"] = sub[col].rank(ascending=False, pct=True)
        sub["decile"] = (sub["liq_rank"] * N_GROUPS).clip(0, N_GROUPS - 1).astype(int)
        # Decile 0 = most liquid
        sub["dimension"] = dim_name
        combined_rows.append(sub)

        # Decile-level IC & hit rate
        for d in range(N_GROUPS):
            dsub = sub[sub["decile"] == d]
            if len(dsub) < 5:
                continue
            mom = dsub["mom_25d"].values
            fwd = dsub["fwd_5d_ret"].values
            ic, pval = stats.spearmanr(mom, fwd)
            t_stat = (
                ic * np.sqrt(len(dsub) - 2) / np.sqrt(1 - ic * ic)
                if abs(ic) < 0.999
                else 0
            )
            hit = np.mean((mom > 0) == (fwd > 0))
            med_liq = dsub[col].median()
            count = len(dsub)
            decile_stats.append(
                {
                    "date": dt,
                    "dimension": dim_name,
                    "decile": d,
                    "IC": ic,
                    "t_stat": t_stat,
                    "hit_rate": hit,
                    "n_stocks": count,
                    "median_liquidity": med_liq,
                }
            )

    print(f"  {dim_name}: done")

decile_df = pd.DataFrame(decile_stats)

# ── 5. Aggregate by decile ───────────────────────────────────────
print("Aggregating results by decile...")

agg = (
    decile_df.groupby(["dimension", "decile"])
    .agg(
        mean_ic=("IC", "mean"),
        t_stat_mean=("t_stat", "mean"),
        t_stat_abs_mean=("t_stat", lambda x: np.mean(np.abs(x))),
        t_significant_pct=(
            "t_stat",
            lambda x: np.mean(np.abs(x) > 2) * 100,
        ),
        mean_hit_rate=("hit_rate", "mean"),
        median_n_stocks=("n_stocks", "median"),
        mean_n_stocks=("n_stocks", "mean"),
        median_liquidity=("median_liquidity", "mean"),
    )
    .reset_index()
)

# Slippage proxy: 0.5 × bid-ask spread approximation
# Slippage = 0.0005 * (reference_amount / avg_amount)^0.5
# reference_amount = 10M (typical momentum trade size for individual stocks)
REF_TRADE_SIZE = 10_000_000
agg["slippage_est"] = 0.0005 * np.sqrt(
    REF_TRADE_SIZE / np.maximum(agg["median_liquidity"], 1)
)

# Separate slippage for turnover rate dimension (different scale)
avg_amount_for_tr = agg[agg["dimension"] == "Avg Daily Turnover (CNY)"].set_index(
    "decile"
)["median_liquidity"]
if "Avg Daily Turnover Rate (%)" in agg["dimension"].values:
    avg_amount_map = agg[agg["dimension"] == "Avg Daily Volume (shares)"].set_index(
        "decile"
    )["median_liquidity"]
    for idx in agg[agg["dimension"] == "Avg Daily Turnover Rate (%)"].index:
        d = agg.loc[idx, "decile"]
        if d in avg_amount_for_tr.index:
            agg.loc[idx, "slippage_est"] = 0.0005 * np.sqrt(
                REF_TRADE_SIZE / max(avg_amount_for_tr[d], 1)
            )

print("\n" + "=" * 90)
print("LIQUIDITY THRESHOLD ANALYSIS RESULTS")
print("=" * 90)

for dim_name in liquidity_dims:
    print(f"\n{'─' * 90}")
    print(f"DIMENSION: {dim_name}")
    if "Amihud" in dim_name:
        print(
            "NOTE: Amihud < 1e-7 means good liquidity (tiny price impact per yuan traded)"
        )
    print(f"{'─' * 90}")
    sub = agg[agg["dimension"] == dim_name].sort_values("decile")
    print(
        f"{'Decile':>6} | {'Mean IC':>8} | {'|t-stat|':>8} | {'%|t|>2':>7} | {'HitRate':>8} | {'Avg N':>6} | {'Med Liq':>16} | {'Slippage':>9}"
    )
    print("-" * 90)
    for _, r in sub.iterrows():
        liq_val = r["median_liquidity"]
        if "Amihud" in dim_name:
            liq_str = f"{liq_val:.2e}"
            slippage_val = 0.0005 * np.sqrt(REF_TRADE_SIZE * liq_val)
            slippage_str = f"{slippage_val:.4%}"
        elif "Volume (shares)" in dim_name:
            liq_str = f"{liq_val:,.0f}"
            slippage_str = f"{r['slippage_est']:.4%}"
        elif "Turnover (CNY)" in dim_name:
            liq_str = f"¥{liq_val:,.0f}"
            slippage_str = f"{r['slippage_est']:.4%}"
        else:
            # turnover_rate stored as percentage*100, convert to %
            liq_str = f"{liq_val / 100:.2f}%"
            slippage_str = f"{r['slippage_est']:.4%}"
        print(
            f"{int(r['decile']):>6} | {r['mean_ic']:>8.4f} | {r['t_stat_abs_mean']:>8.3f} | {r['t_significant_pct']:>6.1f}% | {r['mean_hit_rate']:>7.3f} | {r['mean_n_stocks']:>6.0f} | {liq_str:>16} | {slippage_str:>9}"
        )

# ── 6. Threshold detection ──────────────────────────────────────
print("\n" + "=" * 90)
print("THRESHOLD DETECTION")
print("=" * 90)

thresholds = {}
for dim_name in liquidity_dims:
    sub = agg[agg["dimension"] == dim_name].sort_values("decile")
    if sub.empty:
        continue
    best = sub.iloc[0]
    worst = sub.iloc[-1]
    # IC degrade from decile 0→9
    ic_range = worst["mean_ic"] - best["mean_ic"]
    # Find where IC loses significance
    threshold_decile = None
    for _, r in sub.iterrows():
        if abs(r["t_stat_mean"]) < 1.96:
            threshold_decile = int(r["decile"])
            break
    thresholds[dim_name] = {
        "threshold_decile": threshold_decile,
        "best_ic": best["mean_ic"],
        "worst_ic": worst["mean_ic"],
        "best_hit": best["mean_hit_rate"],
        "worst_hit": worst["mean_hit_rate"],
    }
    print(f"  {dim_name}:")
    print(
        f"    IC trend: {best['mean_ic']:.4f} → {worst['mean_ic']:.4f} (Δ={ic_range:.4f})"
    )
    if threshold_decile is not None:
        threshold_row = sub[sub["decile"] == threshold_decile].iloc[0]
        print(
            f"    IC below |t|=1.96 at decile {threshold_decile} (liq={threshold_row['median_liquidity']:.2e})"
        )
    else:
        print(
            "    IC stays significant across ALL deciles (well-specified even for illiquid)"
        )
    print(
        f"    Hit rate trend: {best['mean_hit_rate']:.3f} → {worst['mean_hit_rate']:.3f}"
    )

# ── 7. Coverage analysis: how many stocks pass thresholds ────────
print("\n" + "=" * 90)
print("COVERAGE ANALYSIS (at each percentile cut)")
print("=" * 90)

# Use avg_amount as primary liquidity measure
latest_data = all_data[all_data["date"] == all_data["date"].max()]
if not latest_data.empty:
    amounts = latest_data["avg_amount"].dropna().sort_values(ascending=False)
    turnovers = latest_data["avg_tr"].dropna().sort_values(ascending=False)
    total_stocks = len(amounts)

    print(f"\nAs of {all_data['date'].max().strftime('%Y-%m-%d')}:")
    print(f"  Total stocks with data: {total_stocks}")

    for pct in [5, 10, 20, 30, 50, 80]:
        # Amount threshold (top pct% of stocks by amount)
        amount_threshold = amounts.iloc[
            min(int(total_stocks * pct / 100), len(amounts) - 1)
        ]
        n_pass_amount = (amounts >= amount_threshold).sum()
        # Absolute amount levels
        thresholds_yuan = [5e6, 1e7, 5e7, 1e8, 5e8, 1e9]
        print(
            f"\n  Top {pct}% amount threshold: {amount_threshold:,.0f} CNY ({n_pass_amount}/{total_stocks} stocks)"
        )
        print("  Amount cutoff | Stocks passing | % of universe")
        for thresh in thresholds_yuan:
            n_pass = (amounts >= thresh).sum()
            print(
                f"  {thresh:>12,.0f} | {n_pass:>13} | {n_pass / total_stocks * 100:>5.1f}%"
            )

    print("\n  Turnover rate thresholds:")
    for tr_thresh in [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]:
        n_pass_tr = (turnovers >= tr_thresh).sum()
        print(
            f"  {tr_thresh:>6.2%} | {n_pass_tr:>13} | {n_pass_tr / total_stocks * 100:>5.1f}%"
        )

# ── 8. Save report ───────────────────────────────────────────────
print(f"\nSaving results to {OUTPUT_DIR}...")

agg.to_csv(OUTPUT_DIR / "decile_aggregates.csv", index=False)
decile_df.to_csv(OUTPUT_DIR / "decile_monthly.csv", index=False)
all_data.to_parquet(OUTPUT_DIR / "monthly_liquidity.parquet")

# ── Summary table ────────────────────────────────────────────────
summary_md = f"""# Stock Liquidity Threshold for Momentum Rotation

## Data
- Period: {START} to {END}
- Universe: All A-shares (~{len(close.columns):,} stocks)
- Liquidity measured monthly as 21-day rolling averages

## Key Findings

### Dimension: Average Daily Turnover (CNY)

| Decile | Mean IC | |t-stat| | % |t|>2 | HitRate | Avg N | Med Liq (CNY) |
|--------|---------|---------|-------|---------|-------|---------------|
"""

for _, r in (
    agg[agg["dimension"] == "Avg Daily Turnover (CNY)"].sort_values("decile").iterrows()
):
    summary_md += f"| {int(r['decile'])} | {r['mean_ic']:.4f} | {r['t_stat_abs_mean']:.3f} | {r['t_significant_pct']:.1f}% | {r['mean_hit_rate']:.3f} | {r['mean_n_stocks']:.0f} | {r['median_liquidity']:,.0f}\n"

summary_md += """

### Dimension: Average Daily Volume (shares)

| Decile | Mean IC | |t-stat| | % |t|>2 | HitRate | Avg N | Med Volume |
|--------|---------|---------|-------|---------|-------|------------|
"""

for _, r in (
    agg[agg["dimension"] == "Avg Daily Volume (shares)"]
    .sort_values("decile")
    .iterrows()
):
    summary_md += f"| {int(r['decile'])} | {r['mean_ic']:.4f} | {r['t_stat_abs_mean']:.3f} | {r['t_significant_pct']:.1f}% | {r['mean_hit_rate']:.3f} | {r['mean_n_stocks']:.0f} | {r['median_liquidity']:,.0f}\n"

summary_md += """

### Dimension: Average Daily Turnover Rate (%)

| Decile | Mean IC | |t-stat| | % |t|>2 | HitRate | Avg N | Med Turnover |
|--------|---------|---------|-------|---------|-------|-------------|
"""

for _, r in (
    agg[agg["dimension"] == "Avg Daily Turnover Rate (%)"]
    .sort_values("decile")
    .iterrows()
):
    summary_md += f"| {int(r['decile'])} | {r['mean_ic']:.4f} | {r['t_stat_abs_mean']:.3f} | {r['t_significant_pct']:.1f}% | {r['mean_hit_rate']:.3f} | {r['mean_n_stocks']:.0f} | {r['median_liquidity']:.4f}\n"

summary_md += """

### Dimension: Amihud Illiquidity (low=good)

| Decile | Mean IC | |t-stat| | % |t|>2 | HitRate | Avg N | Med Amihud |
|--------|---------|---------|-------|---------|-------|------------|
"""

for _, r in (
    agg[agg["dimension"] == "Amihud Illiquidity (low=good)"]
    .sort_values("decile")
    .iterrows()
):
    summary_md += f"| {int(r['decile'])} | {r['mean_ic']:.4f} | {r['t_stat_abs_mean']:.3f} | {r['t_significant_pct']:.1f}% | {r['mean_hit_rate']:.3f} | {r['mean_n_stocks']:.0f} | {r['median_liquidity']:.6f}\n"

with open(OUTPUT_DIR / "summary.md", "w") as f:
    f.write(summary_md)

print(f"Summary saved to {OUTPUT_DIR / 'summary.md'}")
print("Done!")
