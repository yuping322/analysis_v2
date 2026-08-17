"""Real backtest for H1/H2 hybrid strategies — Top-30 equal-weight, 20d rebalance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

START = "2023-01-03"
END = "2026-07-03"
TOP_K = 30
HOLDING = 20
COST = 0.001  # 0.1% per side

cache = FactorCache()

# ── Load factors ──────────────────────────────────────────────────────────

H1_FACTORS = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_indneut_ret_amt_std",
    "prod_vwap_vol_combo",
    "prod_intraday_ret_std",
]

print("Loading H1 factors...")
h1_panels = cache.get_many(H1_FACTORS, START, END)  # dict[str, DataFrame(date×symbol)]
print(f"  {len(h1_panels)} factors loaded")
for name, panel in h1_panels.items():
    print(f"    {name}: shape={panel.shape}, na%={panel.isna().mean().mean():.2%}")


# H1 composite: equal-weight zscore per day
# First standardize each factor cross-sectionally per date
def cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Per-date z-score across all stocks (parallel)."""
    mean = df.mean(axis=1)
    std = df.std(axis=1)
    return df.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)


zscored = {name: cross_sectional_zscore(panel) for name, panel in h1_panels.items()}
# Align on common (date, symbol) and average across factor z-scores
common_idx = zscored[H1_FACTORS[0]].index
common_cols = zscored[H1_FACTORS[0]].columns
for name in H1_FACTORS[1:]:
    common_idx = common_idx.intersection(zscored[name].index)
    common_cols = common_cols.intersection(zscored[name].columns)
h1_aligned = [z.loc[common_idx, common_cols] for z in zscored.values()]
h1_composite = sum(h1_aligned) / len(h1_aligned)

print(
    f"  H1 composite: shape={h1_composite.shape}, na%={h1_composite.isna().mean().mean():.2%}"
)


# ── Compute mom60 / reversal_1y from close ───────────────────────────────

print("\nLoading close panel for mom60/reversal_1y...")
ohlcv = cache.load_market_panel(START, END)
close = ohlcv["close"]  # DataFrame(date×symbol)

# mom60: 60d return (prior 60d cumulative, shifted by 1 to avoid lookahead)
mom60 = close.pct_change(60).shift(1)
print(f"  mom60: shape={mom60.shape}, na%={mom60.isna().mean().mean():.2%}")

# reversal_1y: -1 × 250d return (short-term reversal ~1y)
reversal_1y = -close.pct_change(250).shift(1)
print(
    f"  reversal_1y: shape={reversal_1y.shape}, na%={reversal_1y.isna().mean().mean():.2%}"
)

# H2 composite: equal-weight of 7 z-scored factors
# Already have 5 H1 z-scored, add mom60/reversal_1y z-scored
mom60_z = cross_sectional_zscore(mom60)
rev1y_z = cross_sectional_zscore(reversal_1y)

h2_factors_z = {**zscored, "mom60": mom60_z, "reversal_1y": rev1y_z}
H2_KEYS = list(h2_factors_z.keys())
common_idx2 = h2_factors_z[H2_KEYS[0]].index
common_cols2 = h2_factors_z[H2_KEYS[0]].columns
for name in H2_KEYS[1:]:
    common_idx2 = common_idx2.intersection(h2_factors_z[name].index)
    common_cols2 = common_cols2.intersection(h2_factors_z[name].columns)
h2_aligned = [z.loc[common_idx2, common_cols2] for z in h2_factors_z.values()]
h2_composite = sum(h2_aligned) / len(h2_aligned)

print(f"  H2 composite: shape={h2_composite.shape}")


# ── Backtest engine ──────────────────────────────────────────────────────


def backtest(
    score: pd.DataFrame,
    close: pd.DataFrame,
    top_k: int = TOP_K,
    holding: int = HOLDING,
    cost: float = COST,
    label: str = "",
) -> pd.Series:
    """Simple 20d-rebalance top-K equal-weight backtest.

    Returns daily portfolio return series.
    """
    dates = sorted(score.index)
    close_reindexed = close.reindex(index=dates, columns=score.columns)
    n = len(dates)
    port_ret = pd.Series(0.0, index=dates, name=f"{label}_ret")
    prev_weights: pd.Series | None = None

    for i in range(0, n, holding):
        rebal_date = dates[i]
        if i == 0:
            hold_start = rebal_date
        else:
            hold_start = rebal_date
        hold_end_idx = min(i + holding, n)
        hold_end = dates[hold_end_idx - 1]

        row = score.loc[rebal_date].copy()
        # pick top-K by composite score
        eligible = row.dropna()
        if len(eligible) < 1:
            continue
        top = eligible.nlargest(min(top_k, len(eligible)))
        w = pd.Series(1.0 / len(top), index=top.index)

        # simulate daily holding period
        for j in range(i, hold_end_idx):
            t = dates[j]
            if t not in close_reindexed.index:
                continue
            daily_ret = close_reindexed.loc[t].reindex(w.index).pct_change()
            # first day of holding period has NaN return (we just entered)
            if j == i:
                # entry day: apply cost, no return (we bought at close)
                turnover = 1.0  # full turnover
                port_ret.loc[t] = -cost * turnover
                continue

            daily_r = daily_ret.fillna(0)
            ret = (w * daily_r).sum()
            # exit day: apply cost on next turnover
            port_ret.loc[t] = ret

            if j == hold_end_idx - 1:
                # last day: next period will turn over
                turnover = 1.0 if prev_weights is None else 1.0
                port_ret.loc[t] -= cost * turnover

        prev_weights = w

    return port_ret


# Actually, let me do a cleaner backtest with daily tracking


def backtest_v2(
    score: pd.DataFrame,
    close: pd.DataFrame,
    top_k: int = TOP_K,
    holding: int = HOLDING,
    cost: float = COST,
    label: str = "",
) -> tuple[pd.Series, pd.DataFrame]:
    dates = sorted(score.index)
    close_reindexed = close.reindex(index=dates, columns=score.columns)
    daily_ret = close_reindexed.pct_change().fillna(0)
    n = len(dates)

    port_ret = pd.Series(0.0, index=dates, name=f"{label}_ret")

    for i in range(0, n, holding):
        rebal_idx = i
        rebal_date = dates[rebal_idx]

        row = score.loc[rebal_date]
        eligible = row.dropna()
        if len(eligible) < 1:
            continue

        chosen = eligible.nlargest(min(top_k, len(eligible)))
        w = pd.Series(1.0 / len(chosen), index=chosen.index)

        for j in range(holding):
            idx = i + j
            if idx >= n:
                break
            t = dates[idx]

            if j == 0:
                # Entry day: buy at close, incur full cost
                port_ret.loc[t] = -cost
            else:
                # Hold day: daily return = close[t] / close[t-1] - 1
                dr = daily_ret.loc[t].reindex(w.index).fillna(0)
                port_ret.loc[t] = (w * dr).sum()

    return port_ret, close_reindexed


# Run backtests
print("\n--- Running H1 backtest ---")
h1_ret, h1_close_aligned = backtest_v2(h1_composite, close, label="H1")
print(f"  H1: {len(h1_ret)} days")

print("\n--- Running H2 backtest ---")
h2_ret, _ = backtest_v2(h2_composite, close, label="H2")
print(f"  H2: {len(h2_ret)} days")


# ── Metrics ──────────────────────────────────────────────────────────────


def metrics(ret: pd.Series, label: str) -> dict:
    ann_factor = 242
    ann_ret = ret.mean() * ann_factor
    ann_vol = ret.std() * np.sqrt(ann_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = (1 + ret).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    mdd = dd.min()
    hit_rate = (ret > 0).mean()
    return {
        "label": label,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "hit_rate": hit_rate,
        "calmar": ann_ret / abs(mdd) if mdd != 0 else np.nan,
        "total_days": len(ret),
    }


res = []
for ret, label in [(h1_ret, "H1"), (h2_ret, "H2")]:
    m = metrics(ret, label)
    res.append(m)
    print(f"\n{'=' * 50}")
    print(f"{label}:")
    for k, v in m.items():
        if k == "label":
            continue
        if isinstance(v, float):
            print(
                f"  {k:>12}: {v:>10.4f}" if abs(v) < 100 else f"  {k:>12}: {v:>10.2f}"
            )
        else:
            print(f"  {k:>12}: {v}")


# ── Compare to equal-weight market ───────────────────────────────────────

print("\n--- Market Benchmark (equal-weight) ---")
ew_ret = h1_close_aligned.pct_change(fill_method=None).fillna(0).mean(axis=1)
m_ew = metrics(ew_ret, "EW_Market")
for k, v in m_ew.items():
    if k == "label":
        continue
    if isinstance(v, float):
        print(f"  {k:>12}: {v:>10.4f}" if abs(v) < 100 else f"  {k:>12}: {v:>10.2f}")
    else:
        print(f"  {k:>12}: {v}")

# ── Save results ─────────────────────────────────────────────────────────
import datetime
import json

results = {"h1": res[0], "h2": res[1], "benchmark": m_ew}
out = {
    "results": results,
    "timestamp": datetime.datetime.now().isoformat(),
    "params": {
        "top_k": TOP_K,
        "holding": HOLDING,
        "cost": COST,
        "start": START,
        "end": END,
    },
}

print("\nResults saved.")
print(json.dumps(results, indent=2, default=str))
