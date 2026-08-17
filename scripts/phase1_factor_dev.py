"""
Phase 1 因子开发：
1. BlockTrade 因子 (大宗交易)
2. DragonTiger 因子 (龙虎榜)
3. Dividend 代理因子
4. 防御底仓复合得分
5. Analyst 预测因子 (需下载)
6. 统一评估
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
print("  Phase 1 因子开发: BlockTrade + DragonTiger + Dividend + 复合得分")
print("=" * 75)

t0 = time.time()

# ═══════ 1. Load OHLCV + Valuation ═══════
print("\n[1/6] 加载行情与估值数据...")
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
symbols = full["symbol"].unique()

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
mkt_ret = rets.mean(axis=1)
print(f"  OHLCV: {c.shape[1]} stocks x {len(c)} days ({time.time() - t0:.1f}s)")

# Valuation (latest available full date)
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
val_map = val_df.set_index("symbol")[
    ["market_cap", "pe_ratio", "pb_ratio", "ps_ratio"]
].to_dict("index")

# ═══════ 2. Load BlockTrade data ═══════
print("\n[2/6] 加载 BlockTrade 数据...")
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
print(f"  {len(bt_full)} rows, {bt_full['date'].nunique()} days")

# ═══════ 3. Load DragonTiger data ═══════
print("\n[3/6] 加载 DragonTiger 数据...")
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
print(f"  {len(dt_full)} rows, {dt_full['date'].nunique()} days")

# ═══════ 4. Download Analyst Forecast data ═══════
print("\n[4/6] 下载 Analyst Forecast 数据...")
try:
    import akshare as ak

    t_anal = time.time()
    af = ak.stock_profit_forecast_em()
    print(f"  {len(af)} stocks, took {time.time() - t_anal:.1f}s")
    af["代码"] = af["代码"].astype(str).str.upper()
    af_eps = af[
        ["代码", "2025预测每股收益", "2026预测每股收益", "2027预测每股收益"]
    ].copy()
    af_eps.columns = [
        "symbol",
        "eps_forecast_2025",
        "eps_forecast_2026",
        "eps_forecast_2027",
    ]
    for col in ["eps_forecast_2025", "eps_forecast_2026", "eps_forecast_2027"]:
        af_eps[col] = pd.to_numeric(af_eps[col], errors="coerce")
    af_eps = af_eps[~af_eps.index.duplicated(keep="first")]
    af_eps = af_eps[~af_eps["symbol"].duplicated(keep="first")]
    analyst_map = af_eps.set_index("symbol").to_dict("index")
except Exception as e:
    print(f"  ⚠️ 下载失败: {e}")
    analyst_map = {}

# ═══════ 5. Compute new factors ═══════
print("\n[5/6] 计算新增因子...")
new_panels = {}


def cross_section_panel(bt_full, freq="D"):
    """Convert block trade / dragon tiger record data to daily cross-section panels"""
    # We'll compute cross-sectional factors below


# ── 5a. BlockTrade factors ──
if len(bt_full) > 0:
    print("  5a. BlockTrade 因子...")
    bt_full["premium_rate"] = pd.to_numeric(
        bt_full.get("premium_rate", pd.Series([0] * len(bt_full))), errors="coerce"
    )
    bt_full["amount_to_float_ratio"] = pd.to_numeric(
        bt_full.get("amount_to_float_ratio", pd.Series([0] * len(bt_full))),
        errors="coerce",
    )
    bt_full["volume"] = pd.to_numeric(
        bt_full.get("volume", pd.Series([0] * len(bt_full))), errors="coerce"
    )

    # Aggregate per stock per date
    bt_daily = (
        bt_full.groupby(["date", "symbol"])
        .agg(
            bt_trade_count=("rank", "count"),
            bt_total_amount=(
                "amount",
                lambda x: pd.to_numeric(x, errors="coerce").sum(),
            ),
            bt_total_volume=(
                "volume",
                lambda x: pd.to_numeric(x, errors="coerce").sum(),
            ),
            bt_avg_premium=("premium_rate", "mean"),
            bt_min_premium=("premium_rate", "min"),
            bt_amount_ratio=("amount_to_float_ratio", "mean"),
        )
        .reset_index()
    )

    bt_pivot = {}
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
        p = p[common]
        bt_pivot[col] = p
        new_panels[f"block_{col[3:]}"] = p
        print(f"    block_{col[3:]}: {p.shape}")

    # Block signal: negative premium (discount) + high amount = institutional buying signal
    if "bt_avg_premium" in bt_pivot and "bt_total_amount" in bt_pivot:
        premium = bt_pivot["bt_avg_premium"]
        amount = bt_pivot["bt_total_amount"]
        signal = premium.copy()
        signal[:] = 0
        signal[(premium < 0) & (amount > amount.median())] = 1
        signal[(premium < -0.05) & (amount > amount.quantile(0.75))] = 2
        new_panels["block_signal"] = signal
        print(f"    block_signal: {signal.shape} (均值={signal.values.mean():.3f})")

# ── 5b. DragonTiger factors ──
if len(dt_full) > 0:
    print("  5b. DragonTiger 因子...")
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
    dt_daily["dt_buy_sell_ratio"] = dt_daily["dt_buy_amount"] / dt_daily[
        "dt_sell_amount"
    ].replace(0, np.nan)
    dt_daily["dt_net_amount_ratio"] = dt_daily["dt_net_amount"] / (
        dt_daily["dt_buy_amount"] + dt_daily["dt_sell_amount"]
    ).replace(0, np.nan)

    for col in [
        "dt_net_amount",
        "dt_buy_sell_ratio",
        "dt_net_amount_ratio",
        "dt_count",
    ]:
        p = dt_daily.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        ).sort_index()
        p = p.reindex(c.index).fillna(0)
        common = p.columns.intersection(c.columns)
        p = p[common]
        new_panels[f"{col}"] = p
        print(f"    {col}: {p.shape}")

    # DT strength: net amount / (buy + sell)
    if "dt_net_amount" in new_panels:
        dt_net = new_panels["dt_net_amount"]
        # Standardize net amount
        dt_z = (dt_net - dt_net.mean()) / dt_net.std().replace(0, np.nan)
        new_panels["dt_zscore"] = dt_z
        print(f"    dt_zscore: {dt_z.shape}")

    # Average strength over past 10 days
    if "dt_net_amount" in new_panels:
        dt_ma5 = new_panels["dt_net_amount"].rolling(5, min_periods=1).mean()
        new_panels["dt_ma5_net"] = dt_ma5
        print(f"    dt_ma5_net: {dt_ma5.shape}")

# ── 5c. Dividend proxy factors ──
print("  5c. Dividend 代理因子...")
# Use cumulative dividend data from AKShare (static)
try:
    import akshare as ak

    dh = ak.stock_history_dividend()
    dh["代码"] = dh["代码"].astype(str).str.upper()
    # Cumulative div yield = cumulative_dividend / market_cap
    div_map = dh.set_index("代码")[["累计股息", "分红次数"]].to_dict("index")

    cum_div = pd.Series(index=c.columns, dtype=np.float64)
    div_count = pd.Series(index=c.columns, dtype=np.float64)
    for sym in c.columns:
        info = div_map.get(sym, {})
        cum_div[sym] = info.get("累计股息", np.nan)
        div_count[sym] = info.get("分红次数", np.nan)

    # Normalize by latest price
    latest_price = c.iloc[-1]
    # cumulative div yield = cumulative dividends / latest price(s)
    # Use mc if available
    mc_mask = latest_price.index.intersection(list(val_map.keys()))
    mc_series = pd.Series({s: val_map[s].get("market_cap", np.nan) for s in mc_mask})

    if len(cum_div.dropna()) > 100:
        new_panels["dividend_cum_yield"] = cum_div.dropna()
        print(f"    dividend_cum_yield: n={len(cum_div.dropna())}")
    if len(div_count.dropna()) > 100:
        new_panels["dividend_count"] = div_count.dropna()
        print(f"    dividend_count: n={len(div_count.dropna())}")
    # Dividend score proxy
    if len(cum_div.dropna()) > 100:
        div_rank = cum_div.rank(pct=True, method="dense")
        new_panels["dividend_score"] = div_rank
        print(f"    dividend_score: n={len(div_rank.dropna())}")
except Exception as e:
    print(f"  ⚠️ Dividend proxy failed: {e}")

# ── 5d. Analyst EPS growth factors ──
if analyst_map:
    print("  5d. Analyst EPS Growth 因子...")
    eps_growth_1y = pd.Series(index=c.columns, dtype=np.float64)
    eps_growth_2y = pd.Series(index=c.columns, dtype=np.float64)

    for sym in c.columns:
        info = analyst_map.get(sym)
        if info:
            e25 = info.get("eps_forecast_2025", np.nan)
            e26 = info.get("eps_forecast_2026", np.nan)
            e27 = info.get("eps_forecast_2027", np.nan)
            if pd.notna(e25) and pd.notna(e26) and e25 != 0 and e25 > 0:
                eps_growth_1y[sym] = (e26 - e25) / abs(e25)
            if pd.notna(e25) and pd.notna(e27) and e25 != 0 and e25 > 0:
                eps_growth_2y[sym] = (e27 - e25) / abs(e25)

    new_panels["analyst_eps_growth_1y"] = eps_growth_1y.dropna()
    new_panels["analyst_eps_growth_2y"] = eps_growth_2y.dropna()
    print(f"    analyst_eps_growth_1y: n={len(new_panels['analyst_eps_growth_1y'])}")
    print(f"    analyst_eps_growth_2y: n={len(new_panels['analyst_eps_growth_2y'])}")

    # Analyst rating score
    if "研报数" in af.columns and "机构投资评级(近六个月)-买入" in af.columns:
        rating_map = {}
        for _, row in af.iterrows():
            sym = row["代码"].upper()
            rpt_count = row.get("研报数", 0)
            buy_rating = row.get("机构投资评级(近六个月)-买入", 0)
            rating_map[sym] = {"rpt_count": rpt_count, "buy_rating": buy_rating}

        rating_scores = pd.Series(index=c.columns, dtype=np.float64)
        for sym in c.columns:
            info = rating_map.get(sym, {})
            if info.get("rpt_count", 0) > 0:
                rating_scores[sym] = info["rpt_count"]

        new_panels["analyst_report_count"] = rating_scores.dropna()
        print(f"    analyst_report_count: n={len(new_panels['analyst_report_count'])}")

# ── 5e. Composite Defense Score ──
print("  5e. 防御底仓复合得分...")
# Use existing cross-sectional factors + new dividend score
# Quality proxy: profitability (20d win rate)
profitability = (rets.tail(20) > 0).mean()
# Low vol proxy: inverse of volatility_60
vol_60 = rets.rolling(60, min_periods=20).std().iloc[-1]
low_vol = -vol_60
# Value proxy: book_to_price (inverse PB)
val_map_series = {}
for s in c.columns:
    info = val_map.get(s, {})
    pb = info.get("pb_ratio", np.nan)
    val_map_series[s] = 1.0 / pb if (pd.notna(pb) and pb > 0) else np.nan
value_score = pd.Series(val_map_series)


# Normalize all to Z-scores
def zscore(s):
    s = s.dropna()
    s_std = s.std()
    if s_std > 1e-10:
        return (s - s.mean()) / s_std
    return pd.Series(0.0, index=s.index)


z_quality = zscore(profitability)
z_value = zscore(value_score)
z_lowvol = zscore(low_vol)

# Add dividend score if available
components = {"quality": z_quality, "value": z_value, "lowvol": z_lowvol}

if "dividend_score" in new_panels:
    z_dividend = zscore(new_panels["dividend_score"])
    components["dividend"] = z_dividend
    defense_score = (z_quality + z_value + z_lowvol + z_dividend) / 4
    print("    4-维度复合得分 (quality + value + lowvol + dividend)")
else:
    defense_score = (z_quality + z_value + z_lowvol) / 3
    print("    3-维度复合得分 (quality + value + lowvol, dividend缺失)")

new_panels["defense_composite"] = defense_score.dropna()
print(f"    defense_composite: n={len(defense_score.dropna())}")

# Also build defense sub-components
new_panels["defense_quality"] = z_quality
new_panels["defense_value"] = z_value
new_panels["defense_lowvol"] = z_lowvol

print(f"\n  新增因子总计: {len(new_panels)}")

# ═══════ 6. Evaluate ═══════
print("\n[6/6] 评估新因子...")

# Forward returns
fwd_rets = {}
for p in [1, 5, 10, 20]:
    fwd_rets[p] = rets.shift(-p).rolling(p, min_periods=1).sum()

results = []
for name, panel in new_panels.items():
    for period in [1, 5, 10, 20]:
        fr = fwd_rets[period]
        common_d = (
            panel.index.intersection(fr.index)
            if hasattr(panel, "index") and hasattr(panel, "columns")
            else None
        )
        if common_d is None or len(common_d) < 10:
            continue

        fp = panel if hasattr(panel, "columns") else panel.to_frame().T
        if fp.ndim == 1:
            fp = fp.to_frame().T

        if len(common_d) < 15:
            continue

        try:
            ic_s = cross_sectional_ic(
                fp, fr.loc[common_d], method="rank", min_stocks=30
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
                "n_stocks": fp.shape[1] if hasattr(fp, "shape") else len(fp),
            }
        )

# Convert to DataFrame
results_df = pd.DataFrame(results)
if len(results_df) > 0:
    results_df = results_df.sort_values(["factor", "period"]).reset_index(drop=True)

# Print results
print(f"\n  评估完成: {len(results_df)} 因子-周期组合\n")

for period in [1, 5, 10, 20]:
    sub = results_df[results_df["period"] == period].sort_values(
        "ic_ir", ascending=False
    )
    if len(sub) == 0:
        continue
    print(f"  ▸ 持有期 {period}日 ({len(sub)} 因子)")
    print(f"    {'Factor':<30} {'IC':>7} {'IR':>7} {'PosR':>6} {'N':>5}")
    print(f"    {'-' * 30} {'-' * 7} {'-' * 7} {'-' * 6} {'-' * 5}")
    for _, r in sub.iterrows():
        print(
            f"    {r['factor']:<30} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} {r['ic_pos_ratio']:>6.3f} {r['n_dates']:>5}"
        )
    print()

# Save
results_path = OUTPUT_DIR / "phase1_factors_eval.csv"
results_df.to_csv(results_path, index=False)
print(f"  结果保存: {results_path}")
print(f"\n  总耗时: {time.time() - t0:.1f}s")
print(f"  新增因子总数: {len(new_panels)}")
print(f"  评估组合数: {len(results_df)}")
