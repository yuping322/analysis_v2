"""
Phase 1 因子修复版:
- 修复 dividend 和 analyst 的 symbol 匹配
- 修复 1D Series evaluation
"""

import os
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

CACHE = "data_cache/market_data/daily"
OUTPUT_DIR = pathlib.Path("output/temp/evaluation/four_dimensions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("  Phase 1 因子开发 v2 — 修复版")
print("=" * 75)
t0 = time.time()

# ═══════ 1. Load data ═══════
print("\n[1/6] 加载行情数据...")
dates = sorted(
    [
        d.split("=")[1]
        for d in os.listdir(f"{CACHE}/stock_daily")
        if d.startswith("date=")
    ]
)
dates = [d for d in dates if "2025-09-01" <= d <= "2026-06-26"]

all_dfs = []
for dt in dates:
    try:
        df = pd.read_parquet(f"{CACHE}/stock_daily/date={dt}/data.parquet")
        df = df.drop_duplicates(subset=["symbol"])
        df["date"] = pd.to_datetime(dt)
        all_dfs.append(df)
    except:
        continue

full = pd.concat(all_dfs, ignore_index=True)
full["symbol"] = full["symbol"].str.upper().str.strip()

# Build symbol conversion: "600519.SH" -> "600519" and vice versa
all_symbols = sorted(full["symbol"].unique())
sym_base = {s: s.split(".")[0] for s in all_symbols}
base_to_sym = {v: k for k, v in sym_base.items()}
print(f"  总股票: {len(all_symbols)}")

c = (
    full.pivot_table(index="date", columns="symbol", values="close")
    .sort_index()
    .astype(np.float64)
)
c = c.dropna(axis=1, thresh=60)
v = (
    full.pivot_table(index="date", columns="symbol", values="volume")
    .sort_index()
    .astype(np.float64)
)
v = v[c.columns.intersection(v.columns)]
a = (
    full.pivot_table(index="date", columns="symbol", values="amount")
    .sort_index()
    .astype(np.float64)
)
a = a[c.columns.intersection(a.columns)]
rets = c.pct_change()
log_ret = np.log(c / c.shift(1))
n_stocks = c.shape[1]
print(f"  {n_stocks} stocks x {len(c)} 天")

# Valuation
val_dir = f"{CACHE}/stock_valuation"
val_dates = sorted(
    [d.split("=")[1] for d in os.listdir(val_dir) if d.startswith("date=")]
)
latest_full = None
for d in reversed(val_dates):
    try:
        df = pd.read_parquet(f"{val_dir}/date={d}")
        if len(df) > 1000:
            latest_full = d
            break
    except:
        continue
print(f"  估值日期: {latest_full}")
val_df = pd.read_parquet(f"{val_dir}/date={latest_full}")
val_df["symbol"] = val_df["symbol"].str.upper().str.strip()
val_map = val_df.set_index("symbol")[["market_cap", "pe_ratio", "pb_ratio"]].to_dict(
    "index"
)

# ═══════ 2. BlockTrade ═══════
print("\n[2/6] BlockTrade 因子...")
bt_dir = f"{CACHE}/block_trade"
bt_dates = sorted(
    [d.split("=")[1] for d in os.listdir(bt_dir) if d.startswith("date=")]
)
bt_dates = [d for d in bt_dates if d >= "2025-09-01"]

all_bt = []
for dt in bt_dates:
    try:
        df = pd.read_parquet(f"{bt_dir}/date={dt}")
        df["date"] = pd.to_datetime(dt)
        all_bt.append(df)
    except:
        continue
bt_full = pd.concat(all_bt, ignore_index=True) if all_bt else pd.DataFrame()
bt_full["symbol"] = bt_full["symbol"].str.upper().str.strip()

bt_full["premium_rate"] = pd.to_numeric(
    bt_full.get("premium_rate", pd.Series([0] * len(bt_full))), errors="coerce"
)
bt_full["amount_to_float_ratio"] = pd.to_numeric(
    bt_full.get("amount_to_float_ratio", pd.Series([0] * len(bt_full))), errors="coerce"
)
bt_full["volume"] = pd.to_numeric(
    bt_full.get("volume", pd.Series([0] * len(bt_full))), errors="coerce"
)
bt_full["amount"] = pd.to_numeric(
    bt_full.get("amount", pd.Series([0] * len(bt_full))), errors="coerce"
)

bt_daily = (
    bt_full.groupby(["date", "symbol"])
    .agg(
        bt_trade_count=("rank", "count"),
        bt_total_amount=("amount", "sum"),
        bt_total_volume=("volume", "sum"),
        bt_avg_premium=("premium_rate", "mean"),
        bt_min_premium=("premium_rate", "min"),
        bt_amount_ratio=("amount_to_float_ratio", "mean"),
    )
    .reset_index()
)

new_panels = {}
for col in [
    "bt_trade_count",
    "bt_total_amount",
    "bt_avg_premium",
    "bt_min_premium",
    "bt_amount_ratio",
]:
    p = bt_daily.pivot_table(
        index="date", columns="symbol", values=col, aggfunc="first"
    ).sort_index()
    p = p.reindex(c.index).fillna(0)
    common = p.columns.intersection(c.columns)
    new_panels[f"block_{col[3:]}"] = p.reindex(c.index, columns=common, fill_value=0)
    print(f"  block_{col[3:]}: {new_panels[f'block_{col[3:]}'].shape}")

if "bt_avg_premium" in bt_daily.columns and "bt_total_amount" in bt_daily.columns:
    premium = new_panels["block_avg_premium"]
    amount = new_panels["block_total_amount"]
    signal = premium.copy()
    signal[:] = 0
    median_amt = (
        amount.values[amount.values > 0].mean() if (amount.values > 0).any() else 0
    )
    signal[(premium < 0) & (amount > 0)] = 1
    signal[(premium < -0.03) & (amount > amount.quantile(0.75))] = 2
    new_panels["block_signal"] = signal
    print(f"  block_signal: {signal.shape}")

# ═══════ 3. DragonTiger ═══════
print("\n[3/6] DragonTiger 因子...")
dt_dir = f"{CACHE}/dragon_tiger"
dt_dates = sorted(
    [d.split("=")[1] for d in os.listdir(dt_dir) if d.startswith("date=")]
)
dt_dates = [d for d in dt_dates if d >= "2025-09-01"]

all_dt = []
for d in dt_dates:
    try:
        df = pd.read_parquet(f"{dt_dir}/date={d}")
        df["date"] = pd.to_datetime(d)
        all_dt.append(df)
    except:
        continue
dt_full = pd.concat(all_dt, ignore_index=True) if all_dt else pd.DataFrame()
dt_full["symbol"] = dt_full["symbol"].str.upper().str.strip()

for col in ["buy_amount", "sell_amount", "net_amount"]:
    dt_full[col] = pd.to_numeric(dt_full[col], errors="coerce")

dt_daily = (
    dt_full.groupby(["date", "symbol"])
    .agg(
        dt_net_amount=("net_amount", "sum"),
        dt_buy_amount=("buy_amount", "sum"),
        dt_sell_amount=("sell_amount", "sum"),
        dt_count=("rank", "count"),
    )
    .reset_index()
)
dt_daily["dt_buy_sell_ratio"] = (
    dt_daily["dt_buy_amount"] / dt_daily["dt_sell_amount"].replace(0, np.nan)
).replace([np.inf, -np.inf], np.nan)
dt_daily["dt_net_amount_ratio"] = (
    dt_daily["dt_net_amount"]
    / (dt_daily["dt_buy_amount"] + dt_daily["dt_sell_amount"]).replace(0, np.nan)
).replace([np.inf, -np.inf], np.nan)

for col in ["dt_net_amount", "dt_buy_sell_ratio", "dt_net_amount_ratio", "dt_count"]:
    p = dt_daily.pivot_table(
        index="date", columns="symbol", values=col, aggfunc="first"
    ).sort_index()
    p = p.reindex(c.index).fillna(0)
    common = p.columns.intersection(c.columns)
    new_panels[f"{col}"] = p.reindex(c.index, columns=common, fill_value=0)
    print(f"  {col}: {new_panels[f'{col}'].shape}")

if "dt_net_amount" in new_panels:
    dt_net = new_panels["dt_net_amount"]
    dt_z = (dt_net - dt_net.mean()) / dt_net.std().replace(0, np.nan)
    new_panels["dt_zscore"] = dt_z
    dt_ma5 = new_panels["dt_net_amount"].rolling(5, min_periods=1).mean()
    new_panels["dt_ma5_net"] = dt_ma5
    print(f"  dt_zscore: {dt_z.shape}, dt_ma5_net: {dt_ma5.shape}")

# ═══════ 4. Dividend + Analyst ═══════
print("\n[4/6] 下载 Dividend + Analyst 数据...")
try:
    import akshare as ak

    # ── Dividend ──
    dh = ak.stock_history_dividend()
    dh["代码"] = dh["代码"].astype(str).str.upper().str.strip()
    dh = dh.drop_duplicates(subset=["代码"])
    div_cum = {
        row["代码"]: row["累计股息"]
        for _, row in dh.iterrows()
        if pd.notna(row.get("累计股息"))
    }
    div_cnt = {
        row["代码"]: row["分红次数"]
        for _, row in dh.iterrows()
        if pd.notna(row.get("分红次数"))
    }

    cum_div = pd.Series(index=all_symbols, dtype=np.float64)
    div_cnt_s = pd.Series(index=all_symbols, dtype=np.float64)
    for sym in all_symbols:
        base = sym.split(".")[0]
        cum_div[sym] = div_cum.get(base, np.nan)
        div_cnt_s[sym] = div_cnt.get(base, np.nan)

    # Normalize by price
    latest_prices = c.iloc[-1]
    valid = cum_div.dropna().index.intersection(latest_prices.dropna().index)
    if len(valid) > 100:
        div_yield = cum_div[valid] / latest_prices[valid]
        dy_rank = div_yield.rank(pct=True)
        new_panels["dividend_cum_yield"] = div_yield
        new_panels["dividend_score"] = dy_rank
        print(f"  dividend_cum_yield: n={len(div_yield.dropna())}")
    else:
        print("  ⚠️ dividend: 只匹配了少量股票")

    # ── Analyst forecast ──
    af = ak.stock_profit_forecast_em()
    af["代码"] = af["代码"].astype(str).str.upper().str.strip()
    af = af.drop_duplicates(subset=["代码"])

    eps_g1 = {}
    eps_g2 = {}
    rpt_cnt = {}
    for _, row in af.iterrows():
        base = row["代码"]
        e25 = pd.to_numeric(row.get("2025预测每股收益", np.nan), errors="coerce")
        e26 = pd.to_numeric(row.get("2026预测每股收益", np.nan), errors="coerce")
        e27 = pd.to_numeric(row.get("2027预测每股收益", np.nan), errors="coerce")
        rpt = pd.to_numeric(row.get("研报数", 0), errors="coerce")

        if pd.notna(e25) and pd.notna(e26) and e25 > 0:
            # Find which full symbol matches
            full_sym = base_to_sym.get(base)
            if full_sym:
                eps_g1[full_sym] = (e26 - e25) / abs(e25)
        if pd.notna(e25) and pd.notna(e27) and e25 > 0:
            full_sym = base_to_sym.get(base)
            if full_sym:
                eps_g2[full_sym] = (e27 - e25) / abs(e25)
        if pd.notna(rpt) and rpt > 0:
            full_sym = base_to_sym.get(base)
            if full_sym:
                rpt_cnt[full_sym] = rpt

    if eps_g1:
        eps1_s = pd.Series({k: v for k, v in eps_g1.items() if k in all_symbols})
        new_panels["analyst_eps_growth_1y"] = eps1_s
        print(f"  analyst_eps_growth_1y: n={len(eps1_s)}")
    if eps_g2:
        eps2_s = pd.Series({k: v for k, v in eps_g2.items() if k in all_symbols})
        new_panels["analyst_eps_growth_2y"] = eps2_s
        print(f"  analyst_eps_growth_2y: n={len(eps2_s)}")
    if rpt_cnt:
        rpt_s = pd.Series({k: v for k, v in rpt_cnt.items() if k in all_symbols})
        new_panels["analyst_report_count"] = rpt_s
        print(f"  analyst_report_count: n={len(rpt_s)}")

except Exception as e:
    print(f"  ⚠️ Error: {e}")
    import traceback

    traceback.print_exc()

# ═══════ 5. Composite Defense Score ═══════
print("\n[5/6] 防御底仓复合得分...")
profitability = (rets.tail(20) > 0).mean()  # 20d win rate
vol_60 = rets.rolling(60, min_periods=20).std().iloc[-1]
low_vol = -vol_60

# Value: inverse PB
value_series = {}
for s in c.columns:
    info = val_map.get(s, {})
    pb = info.get("pb_ratio", np.nan)
    value_series[s] = 1.0 / pb if pd.notna(pb) and pb > 0 else np.nan
value_score = pd.Series(value_series).dropna()


def zscore_df(s):
    return (s - s.mean()) / s.std() if pd.notna(s.std()) and s.std() > 1e-10 else s * 0


composite = (zscore_df(profitability) + zscore_df(value_score) + zscore_df(low_vol)) / 3
new_panels["defense_composite"] = composite.dropna()
new_panels["defense_quality"] = zscore_df(profitability)
new_panels["defense_value"] = zscore_df(value_score)
new_panels["defense_lowvol"] = zscore_df(low_vol)
print(f"  defense_composite: n={len(composite.dropna())}")

# ═══════ 6. Evaluate ═══════
print("\n[6/6] 评估新因子...")
fwd_rets = {p: rets.shift(-p).rolling(p, min_periods=1).sum() for p in [1, 5, 10, 20]}

results = []
for name, panel in new_panels.items():
    for period in [1, 5, 10, 20]:
        fr = fwd_rets[period]

        # Handle both 2D (panel) and 1D (cross-section) factors
        if hasattr(panel, "columns"):  # 2D panel (date x symbol)
            fp = panel
        elif hasattr(panel, "index"):  # 1D Series (cross-section)
            # Convert to single-row panel (one date)
            fp = panel.to_frame().T
            fp.index = [c.index[-1]]
        else:
            continue

        fp = fp[frozenset(fp.columns).intersection(fr.columns)]
        if fp.shape[1] < 30:
            continue

        # Align dates
        common_d = fp.index.intersection(fr.index)
        if len(common_d) < 10:
            continue

        try:
            ic_s = cross_sectional_ic(
                fp.loc[common_d], fr.loc[common_d], method="rank", min_stocks=30
            )
        except:
            continue
        ic_s = ic_s.dropna()
        if len(ic_s) < 10:
            continue

        s = ic_summary(ic_s)
        results.append(
            {
                "factor": name,
                "period": period,
                "ic_mean": s["ic_mean"],
                "ic_std": s["ic_std"],
                "ic_ir": s["ic_ir"],
                "ic_pos_ratio": s["ic_positive_ratio"],
                "n_dates": s["n_dates"],
                "n_stocks": fp.shape[1],
            }
        )

results_df = pd.DataFrame(results)
if len(results_df) > 0:
    results_df = results_df.sort_values(["factor", "period"]).reset_index(drop=True)

for period in [1, 5, 10, 20]:
    sub = results_df[results_df["period"] == period].sort_values(
        "ic_ir", ascending=False
    )
    if len(sub) == 0:
        continue
    print(f"\n  ▸ 持有期 {period}日 ({len(sub)} 因子)")
    print(f"    {'Factor':<30} {'IC':>7} {'IR':>7} {'PosR':>6} {'N':>5}")
    print(f"    {'-' * 30} {'-' * 7} {'-' * 7} {'-' * 6} {'-' * 5}")
    for _, r in sub.iterrows():
        print(
            f"    {r['factor']:<30} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} {r['ic_pos_ratio']:>6.3f} {r['n_dates']:>5}"
        )

# Save
results_path = OUTPUT_DIR / "phase1_factors_v2_eval.csv"
results_df.to_csv(results_path, index=False)
print(f"\n  结果保存: {results_path}")
print(f"  总耗时: {time.time() - t0:.1f}s")
print(f"  因子总数: {len(new_panels)}")
print(f"  评估组合数: {len(results_df)}")
