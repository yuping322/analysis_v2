"""v5: Point-in-time HS300 constituents + proper IS/OOS split.

Fixes survivorship bias by using historical HS300 constituent data at each
rebalance date instead of a fixed current snapshot.

Also includes all fixes from v3_final + v4:
  - Proper costs (commission + slippage + stamp duty buffer)
  - Cash alternative when momentum is weak
  - Pure Beta comparison
  - IS (2020-2024) / OOS (2025-2026) split
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Parameters ──
START = "2020-06-01"
END = "2026-06-30"
IS_END = "2024-12-31"
OOS_START = "2025-01-01"
COMM = 0.0005       # commission rate
SLIP = 0.001        # slippage (includes ~0.05% stamp duty buffer)
BETA_TOP_N = 3
ALPHA_TOP_N = 5
WINDOW = 20
MOMENTUM_WT = 0.7
VOL_WT = 0.3
CASH_PCT_THRESHOLD = 0.3

OUT = Path("data_cache/temp/research/beta_alpha_v5_pit")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300", "510050.SH": "上证50", "510500.SH": "中证500",
    "512100.SH": "中证1000", "159915.SZ": "创业板", "512880.SH": "证券",
    "512800.SH": "银行", "512200.SH": "房地产", "512690.SH": "酒",
    "159928.SZ": "消费", "512010.SH": "医药", "512170.SH": "医疗",
    "512760.SH": "芯片", "512480.SH": "半导体", "515700.SH": "新能源车",
    "515030.SH": "新能源车2", "515050.SH": "通信", "159980.SZ": "有色",
    "518880.SH": "黄金", "513100.SH": "纳指", "513500.SH": "标普500",
    "513050.SH": "中概互联网", "513180.SH": "恒生科技",
    "511010.SH": "国债", "511220.SH": "城投债", "511880.SH": "货币",
}

ETF2IND: dict[str, str] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": "商贸零售", "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}


# ── Helper Functions ──

def risk_momentum(arr: np.ndarray) -> float:
    """Risk-adjusted momentum: slope * R2 from log-price OLS."""
    n = len(arr)
    if n < 5:
        return np.nan
    logp = np.log(arr)
    if not np.all(np.isfinite(logp)):
        return np.nan
    x = np.arange(n, dtype=float)
    A = np.vstack([x, np.ones(n)]).T
    slope, intercept = np.linalg.lstsq(A, logp, rcond=None)[0]
    pred = slope * x + intercept
    ss_res = np.sum((logp - pred) ** 2)
    ss_tot = max(np.sum((logp - np.mean(logp)) ** 2), 1e-10)
    r2 = 1.0 - ss_res / ss_tot
    return (np.exp(slope * 250) - 1.0) * max(r2, 0.0)


def compute_metrics(prices: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute standard performance metrics."""
    rets = prices.pct_change().dropna()
    ann_ret = (prices.iloc[-1] / prices.iloc[0]) ** (252.0 / len(rets)) - 1.0
    ann_vol = rets.std() * np.sqrt(252.0)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum = (1.0 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0

    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_win = (monthly > 0).mean()

    result: dict = {
        "ann_ret": round(ann_ret, 4), "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4), "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4), "monthly_win": round(float(monthly_win), 4),
    }

    if bench is not None:
        brets = bench.pct_change().dropna()
        common = rets.index.intersection(brets.index)
        excess = rets.loc[common] - brets.loc[common]
        ir_denom = excess.std() * np.sqrt(250.0)
        ir = (excess.mean() * 250.0) / ir_denom if ir_denom > 0 else 0.0
        result["ir"] = round(ir, 4)
        result["bench_ann"] = round(
            (bench.iloc[-1] / bench.iloc[0]) ** (252.0 / len(brets)) - 1.0, 4
        )

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Load Data
# ═══════════════════════════════════════════════════════════════════════════════

codes_str = ", ".join(repr(c) for c in ETF_CODES)

# ── ETF Data ──
print("Loading ETF data...", flush=True)
df = C.execute(f"""
    SELECT etf_code AS symbol, date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({codes_str})
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_close = df.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)
print(f"  ETF: {etf_close.shape} [{time.time()-t0:.0f}s]", flush=True)

# ── HS300 Point-in-Time Memberships ──
print("Loading historical HS300 constituents...", flush=True)
hs300_snaps = C.execute(f"""
    SELECT DISTINCT date::DATE AS date
    FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
    WHERE index_code = '000300.SH' AND date >= '2020-01-01' AND date <= '2026-07-03'
    ORDER BY date
""").fetchdf()

hs300_by_date: dict[str, set[str]] = {}
all_hs300_syms: set[str] = set()
for snap_date in hs300_snaps["date"]:
    ds = str(snap_date)[:10]
    syms = C.execute(f"""
        SELECT DISTINCT UPPER(symbol) AS symbol
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date = '{ds}'
    """).fetchdf()["symbol"].tolist()
    hs300_by_date[ds] = set(syms)
    all_hs300_syms.update(syms)

all_hs300_syms = sorted(all_hs300_syms)
print(f"  HS300 snapshots: {len(hs300_by_date)}, unique stocks: {len(all_hs300_syms)} [{time.time()-t0:.0f}s]", flush=True)

# Verify churn
dec20 = hs300_by_date.get("2020-12-31", set())
jun26 = hs300_by_date.get("2026-06-30", set())
if dec20 and jun26:
    dropped_2020 = dec20 - jun26
    added_2026 = jun26 - dec20
    print(f"  Churn 2020->2026: {len(dropped_2020)} dropped, {len(added_2026)} added", flush=True)

# ── Industry Classification ──
print("Loading industry classification...", flush=True)
inds = C.execute("""
    SELECT UPPER(symbol) AS symbol, industry_l1
    FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
""").fetchdf()
ind_map: dict[str, str] = {}
for _, row in inds.iterrows():
    sym = str(row["symbol"]).upper()
    if sym in all_hs300_syms:
        ind_map[sym] = str(row["industry_l1"])
print(f"  Industry labels: {len(ind_map)} / {len(all_hs300_syms)} stocks", flush=True)

# Build industry -> stocks map (from ALL stocks ever in HS300)
ind2stocks: dict[str, list[str]] = {}
for sym, ind_str in ind_map.items():
    ind2stocks.setdefault(ind_str, []).append(sym)

# Count how many stocks per industry
sorted_inds = sorted(ind2stocks.items(), key=lambda x: -len(x[1]))
for ind_name, stocks_list in sorted_inds[:10]:
    in_pit = len([s for s in stocks_list if s in all_hs300_syms])
    print(f"    {ind_name}: {in_pit} stocks", flush=True)

# ── Stock Price Data (all stocks ever in HS300) ──
print(f"Loading stock prices for {len(all_hs300_syms)} symbols...", flush=True)
sym_str = ", ".join(repr(s) for s in all_hs300_syms)

# Load in chunks if too many symbols
stock_close_list = []
chunk_size = 200
for i in range(0, len(all_hs300_syms), chunk_size):
    chunk = all_hs300_syms[i:i + chunk_size]
    chunk_str = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({chunk_str})
          AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    stock_close_list.append(chunk_df)

df = pd.concat(stock_close_list, ignore_index=True)
stock_close = df.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)

# Fill missing stock data: 250-day lookback for survival filter
# First, load extra history for survival check
print(f"  Stock: {stock_close.shape} [{time.time()-t0:.0f}s] Loading extra history for survival check...", flush=True)

# Survival filter: stocks need >=250 days of data during the backtest period
min_data_days = 250
good_stocks: list[str] = []
for s in stock_close.columns:
    valid = stock_close[s].dropna()
    if len(valid) >= min_data_days:
        good_stocks.append(s)
stock_close = stock_close[good_stocks]
print(f"  After >=250d survival filter: {len(good_stocks)} stocks", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Compute Momentum Scores
# ═══════════════════════════════════════════════════════════════════════════════
print("Computing momentum scores...", flush=True)
t1 = time.time()

etf_scores = etf_close.rolling(WINDOW).apply(
    risk_momentum, raw=False
).rank(axis=1, pct=True, ascending=True).fillna(0.5)
etf_vol = np.log(etf_close / etf_close.shift(1)).rolling(WINDOW).std() * np.sqrt(250)
etf_vol_rank = etf_vol.rank(axis=1, pct=True, ascending=True).fillna(0.5)
etf_scores = MOMENTUM_WT * etf_scores + VOL_WT * etf_vol_rank

stock_scores_all = stock_close.rolling(WINDOW).apply(
    risk_momentum, raw=False
).rank(axis=1, pct=True, ascending=True).fillna(0.5)
stock_vol = np.log(stock_close / stock_close.shift(1)).rolling(WINDOW).std() * np.sqrt(250)
stock_vol_rank = stock_vol.rank(axis=1, pct=True, ascending=True).fillna(0.5)
stock_scores_all = MOMENTUM_WT * stock_scores_all + VOL_WT * stock_vol_rank

print(f"  Scores done [{time.time()-t1:.1f}s]", flush=True)

# Align stock data to ETF trading calendar
stock_close_aligned = stock_close.reindex(etf_close.index, method="ffill")
stock_scores_aligned = stock_scores_all.reindex(etf_close.index, method="ffill")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Run Backtest
# ═══════════════════════════════════════════════════════════════════════════════

def run_beta_alpha(
    ec: pd.DataFrame,
    sc: pd.DataFrame,
    ss: pd.DataFrame,
    es: pd.DataFrame,
    hb: dict[str, set[str]],
    im: dict[str, str],
    i2s: dict[str, list[str]],
) -> tuple[pd.Series, list[dict]]:
    """Run Beta+Alpha with point-in-time HS300 stock pool filtering."""
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []
    log_ba: list[dict] = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in ec.columns:
                    p_t = ec.loc[today, item] if today in ec.index else np.nan
                    p_y = ec.loc[yesterday, item] if yesterday in ec.index else np.nan
                else:
                    p_t = sc.loc[today, item] if today in sc.index else np.nan
                    p_y = sc.loc[yesterday, item] if yesterday in sc.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dret += weight * (p_t / p_y - 1.0)
            if dret != 0.0:
                nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)
            else:
                nav.iloc[i] = nav.iloc[i - 1]
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today in rebal_dates and yesterday in es.index:
            # Get point-in-time HS300 members
            yesterday_str = str(yesterday)[:10]
            snap_dates = sorted(d for d in hb if d <= yesterday_str)
            pit_members = hb[snap_dates[-1]] if snap_dates else set()

            # Beta: ETF scores (use es, not ec!)
            top_scores = es.loc[yesterday].dropna().sort_values(ascending=False)

            # Cash alternative
            max_score_pct = (top_scores.rank(pct=True).max()
                             if len(top_scores) > 0 else 0)
            if max_score_pct < CASH_PCT_THRESHOLD:
                positions = [("511880.SH", 1.0)]
                log_ba.append({"date": today, "cash": True})
                continue

            top_etfs = top_scores.head(BETA_TOP_N).index.tolist()
            etf_w = 1.0 / len(top_etfs) if top_etfs else 0.0

            # Bridge: ETF -> industries
            sector_w: dict[str, float] = {}
            for e in top_etfs:
                ind_name = ETF2IND.get(e)
                if ind_name and ind_name in i2s:
                    sector_w[ind_name] = sector_w.get(ind_name, 0.0) + etf_w

            # Alpha: pick top stocks per sector (PIT HS300 only)
            new_pos: list[tuple[str, float]] = []
            for ind_name, sw in sector_w.items():
                candidates = [
                    s for s in i2s.get(ind_name, [])
                    if s in pit_members and s in ss.columns
                ]
                if not candidates:
                    continue
                today_stock_scores = ss.loc[yesterday, candidates].dropna()
                if len(today_stock_scores) == 0:
                    continue
                top_stocks = today_stock_scores.sort_values(
                    ascending=False
                ).head(ALPHA_TOP_N).index.tolist()
                stock_w = sw / len(top_stocks)
                for s in top_stocks:
                    new_pos.append((s, stock_w))

            # Fallback: hold ETFs directly
            if not new_pos and top_etfs:
                new_pos = [(e, etf_w) for e in top_etfs]

            # Trading costs (full turnover monthly)
            turnover = 1.0
            cost_per_trade = COMM * 2 + SLIP * 2
            nav.iloc[i] *= 1.0 - turnover * cost_per_trade

            positions = new_pos
            log_ba.append({
                "date": today,
                "etfs": top_etfs,
                "sectors": list(sector_w.keys()),
                "n_stocks": len(new_pos),
                "pit_stocks": len(pit_members),
            })

        if (i + 1) % 500 == 0:
            print(f"  [Beta+Alpha] {i+1}/{len(dates)} [{time.time()-t0:.0f}s]", flush=True)

    return nav, log_ba


def run_pure_beta(ec: pd.DataFrame, es: pd.DataFrame) -> pd.Series:
    """Pure Beta: hold top ETFs, no stock selection."""
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if today in ec.index and yesterday in ec.index:
                    p_t = ec.loc[today, item]
                    p_y = ec.loc[yesterday, item]
                    if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                        dret += weight * (p_t / p_y - 1.0)
            if dret != 0.0:
                nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)
            else:
                nav.iloc[i] = nav.iloc[i - 1]
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today in rebal_dates and yesterday in es.index:
            top_scores = es.loc[yesterday].dropna().sort_values(ascending=False)
            max_score_pct = (top_scores.rank(pct=True).max()
                             if len(top_scores) > 0 else 0)
            if max_score_pct < CASH_PCT_THRESHOLD:
                positions = [("511880.SH", 1.0)]
                continue
            top_etfs = top_scores.head(BETA_TOP_N).index.tolist()
            etf_w = 1.0 / len(top_etfs) if top_etfs else 0.0
            turnover = 1.0
            cost_per_trade = COMM * 2 + SLIP * 2
            nav.iloc[i] *= 1.0 - turnover * cost_per_trade
            positions = [(e, etf_w) for e in top_etfs]

        if (i + 1) % 500 == 0:
            print(f"  [PureBeta] {i+1}/{len(dates)}", flush=True)

    return nav


# Run both backtests
print("\n=== Beta+Alpha Backtest ===", flush=True)
nav_beta_alpha, log = run_beta_alpha(
    etf_close, stock_close_aligned, stock_scores_aligned, etf_scores,
    hs300_by_date, ind_map, ind2stocks,
)
print(f"Backtest done [{time.time()-t0:.0f}s]", flush=True)

print("\n=== Pure Beta (ETF only) ===", flush=True)
nav_pure_beta = run_pure_beta(etf_close, etf_scores)
print(f"Pure Beta done [{time.time()-t0:.0f}s]", flush=True)

# HS300 benchmark (510300.SH ETF return)
bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Compute Metrics
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

splits = {
    "full": (nav_beta_alpha.index[0], nav_beta_alpha.index[-1]),
    "is": (nav_beta_alpha.index[0], pd.Timestamp(IS_END)),
    "oos": (pd.Timestamp(OOS_START), nav_beta_alpha.index[-1]),
}

all_metrics: dict[str, dict] = {}

for label, (s, e) in splits.items():
    print(f"\n--- {label.upper()} ---")

    ba = nav_beta_alpha.loc[s:e]
    pb = nav_pure_beta.loc[s:e]
    bench = bench_nav.loc[s:e]

    m_ba = compute_metrics(ba, bench)
    m_pb = compute_metrics(pb, bench)
    m_bench = compute_metrics(bench, None)

    print(f"  Beta+Alpha: AnnRet={m_ba['ann_ret']:.2%} Sharpe={m_ba['sharpe']:.2f} "
          f"MaxDD={m_ba['max_dd']:.2%} Calmar={m_ba['calmar']:.2f} "
          f"IR={m_ba.get('ir',0):.2f} Win%={m_ba['monthly_win']:.0%}")
    print(f"  Pure Beta:  AnnRet={m_pb['ann_ret']:.2%} Sharpe={m_pb['sharpe']:.2f} "
          f"MaxDD={m_pb['max_dd']:.2%} Calmar={m_pb['calmar']:.2f}")
    print(f"  HS300:      AnnRet={m_bench['ann_ret']:.2%} Sharpe={m_bench['sharpe']:.2f} "
          f"MaxDD={m_bench['max_dd']:.2%}")

    all_metrics[label] = {
        "beta_alpha": m_ba,
        "pure_beta": m_pb,
        "hs300": m_bench,
    }

# Annual returns
print("\n--- Annual Returns ---")
years = sorted(set(d.year for d in nav_beta_alpha.index))
header = f"{'Year':>6}  {'Beta+Alpha':>10}  {'Pure Beta':>10}  {'HS300':>10}"
print(header)
print("-" * len(header))
for y in years:
    s_yr = nav_beta_alpha.index[0] if y == nav_beta_alpha.index[0].year else pd.Timestamp(f"{y}-01-01")
    e_yr = nav_beta_alpha.index[-1] if y == nav_beta_alpha.index[-1].year else pd.Timestamp(f"{y}-12-31")
    ba_yr = nav_beta_alpha.loc[s_yr:e_yr]
    pb_yr = nav_pure_beta.loc[s_yr:e_yr]
    bench_yr = bench_nav.loc[s_yr:e_yr]
    if len(ba_yr) < 2:
        continue
    ba_r = ba_yr.iloc[-1] / ba_yr.iloc[0] - 1
    pb_r = pb_yr.iloc[-1] / pb_yr.iloc[0] - 1
    hs_r = bench_yr.iloc[-1] / bench_yr.iloc[0] - 1
    flag = " ***" if y >= 2025 else ""
    print(f"{y:>6}  {ba_r:>10.2%}  {pb_r:>10.2%}  {hs_r:>10.2%}{flag}")

# Last 5 rebalances
print("\nLast 5 rebalances:")
for p in log[-5:]:
    if p.get("cash"):
        print(f"  {p['date'].strftime('%Y-%m-%d')}: *** CASH ***")
    else:
        etf_names = [ETF_CODES.get(e, e) for e in p.get("etfs", [])]
        print(f"  {p['date'].strftime('%Y-%m-%d')}: ETFs={etf_names} "
              f"sectors={p.get('sectors',[])} stocks={p.get('n_stocks',0)} "
              f"(pool={p.get('pit_stocks',0)})")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Save Results
# ═══════════════════════════════════════════════════════════════════════════════
nav_beta_alpha.to_frame("nav").to_parquet(OUT / "nav_beta_alpha.parquet")
nav_pure_beta.to_frame("nav").to_parquet(OUT / "nav_pure_beta.parquet")

# Save combined metrics
with open(OUT / "result.json", "w") as f:
    json.dump(all_metrics, f, indent=2, ensure_ascii=False)

# CSV summary
summary_rows = []
for split_name, metrics in all_metrics.items():
    for version, m in metrics.items():
        row = {"split": split_name, "version": version}
        row.update(m)
        summary_rows.append(row)
pd.DataFrame(summary_rows).to_csv(OUT / "summary.csv", index=False)

# Save rebalance log
pd.DataFrame(log).to_csv(OUT / "rebalance_log.csv", index=False)

# Chart
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(nav_beta_alpha.index, nav_beta_alpha.values,
            label="Beta+Alpha (PIT)", lw=1.5)
    ax.plot(nav_pure_beta.index, nav_pure_beta.values,
            label="Pure Beta (PIT)", lw=1.0, alpha=0.8)
    ax.plot(bench_nav.index, bench_nav.values,
            label="HS300 ETF", lw=1.0, alpha=0.6, color="gray")

    is_end_dt = pd.Timestamp(IS_END)
    if IS_END <= str(nav_beta_alpha.index[-1])[:10]:
        ax.axvline(x=is_end_dt, color="red", ls="--", alpha=0.4, lw=0.8)
        y0, y1 = ax.get_ylim()
        ax.text(is_end_dt, y0 + (y1 - y0) * 0.98, "IS | OOS",
                fontsize=9, ha="right", color="red", alpha=0.7)

    ax.set_title("Beta+Alpha v5 (Point-in-Time HS300 Constituents)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT / "nav_comparison.png", dpi=150)
    plt.close()
    print(f"\nChart saved: {OUT}/nav_comparison.png", flush=True)
except Exception as e:
    print(f"Chart save failed: {e}", flush=True)

print(f"\nAll results saved to: {OUT}/", flush=True)
print(f"Total time: {time.time()-t0:.0f}s", flush=True)
print("\nDone.", flush=True)
