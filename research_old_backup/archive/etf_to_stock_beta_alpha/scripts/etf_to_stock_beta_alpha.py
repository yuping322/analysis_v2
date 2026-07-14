"""Beta+Alpha: ETF rotation -> sector -> stock selection."""
import duckdb, json, time, warnings, sys
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pathlib import Path

START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0005, 0.0002
OUT = Path("output/etf_to_stock_beta_alpha")
C = duckdb.connect()

ETF_CODES = {
    "510300.SH":"沪深300","510050.SH":"上证50","510500.SH":"中证500","512100.SH":"中证1000",
    "159915.SZ":"创业板","512880.SH":"证券","512800.SH":"银行","512200.SH":"房地产",
    "512690.SH":"酒","159928.SZ":"消费","512010.SH":"医药","512170.SH":"医疗",
    "512760.SH":"芯片","512480.SH":"半导体","515700.SH":"新能源车","515030.SH":"新能源车2",
    "515050.SH":"通信","159980.SZ":"有色","518880.SH":"黄金","513100.SH":"纳指",
    "513500.SH":"标普500","513050.SH":"中概互联网","513180.SH":"恒生科技",
    "511010.SH":"国债","511220.SH":"城投债","511880.SH":"货币",
}

ETF2IND = {
    "512010.SH":"医药生物","512170.SH":"医药生物","512690.SH":"食品饮料",
    "512760.SH":"电子","512480.SH":"电子","512880.SH":"非银金融","512800.SH":"银行",
    "512200.SH":"房地产","159928.SZ":"商贸零售","515700.SH":"汽车","515030.SH":"汽车",
    "515050.SH":"通信","159980.SZ":"有色金属",
}

t0 = time.time()
sys.stdout.flush()

# ── 1. Load ETF Data ──
codes_str = ", ".join(repr(c) for c in ETF_CODES)
df = C.execute(f"""SELECT etf_code AS symbol, date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
etf_close = df.drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="close").sort_index()
print(f"ETF: {etf_close.shape}  [{time.time()-t0:.0f}s]"); sys.stdout.flush()

# ── 2. Load HS300 Stock Data ──
ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
ind_map = {k: v for k, v in zip(ind_df["symbol"], ind_df[col]) if pd.notna(v)}

sym_str = ", ".join(repr(s.upper()) for s in sorted(ind_map))
df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
    FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
    WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
stock_close = df.drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="close").sort_index()
print(f"Stock: {stock_close.shape}  [{time.time()-t0:.1f}s]"); sys.stdout.flush()

# industry -> stocks
ind2stocks = {}
for s, ind in ind_map.items():
    ind2stocks.setdefault(ind, []).append(s)
print(f"Industries: {len(ind2stocks)}")

# ── 3. Compute Momentum Scores ──
def risk_mom(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))): return np.nan
    y = np.log(arr); x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    r2 = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(slope * 250) - 1) * r2

print("Computing scores..."); sys.stdout.flush()
t1 = time.time()

etf_scores = etf_close.rolling(20).apply(risk_mom, raw=False).rank(axis=1, pct=True, ascending=True).fillna(0)
etf_vol = np.log(etf_close / etf_close.shift(1)).rolling(20).std() * np.sqrt(250)
etf_scores = 0.7 * etf_scores + 0.3 * etf_vol.rank(axis=1, pct=True, ascending=True).fillna(0)

stock_scores = stock_close.rolling(20).apply(risk_mom, raw=False).rank(axis=1, pct=True, ascending=True).fillna(0)
stock_vol = np.log(stock_close / stock_close.shift(1)).rolling(20).std() * np.sqrt(250)
stock_scores = 0.7 * stock_scores + 0.3 * stock_vol.rank(axis=1, pct=True, ascending=True).fillna(0)
print(f"Scores done  [{time.time()-t1:.1f}s]"); sys.stdout.flush()

# Align stock data to ETF trading calendar (ffill for missing dates)
stock_close_aligned = stock_close.reindex(etf_close.index, method="ffill")
stock_scores_aligned = stock_scores.reindex(etf_close.index, method="ffill")
print(f"Aligned stock to ETF dates: {stock_close_aligned.shape}")

# ── 4. Backtest ──
dates = etf_close.index.tolist()
nav = pd.Series(1.0, index=dates)
bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]
rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
positions = []
log = []

for i, today in enumerate(dates):
    if i == 0:
        continue
    yesterday = dates[i - 1]

    if positions:
        dret = 0.0
        for item, weight in positions:
            if item in etf_close.columns and today in etf_close.index and yesterday in etf_close.index:
                dret += weight * (etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1)
            elif item in stock_close.columns and today in stock_close.index and yesterday in stock_close.index:
                val_t = stock_close.loc[today, item] if today in stock_close.index else np.nan
                val_y = stock_close.loc[yesterday, item] if yesterday in stock_close.index else np.nan
                if pd.notna(val_t) and pd.notna(val_y) and val_y > 0:
                    dret += weight * (val_t / val_y - 1)
        nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
    else:
        nav.iloc[i] = nav.iloc[i - 1]
    
    if today in rebal_dates:
        # Beta: pick top 3 ETFs
        top_etfs = etf_scores.loc[yesterday].dropna().sort_values(ascending=False).head(3).index.tolist()
        etf_w = 1.0 / len(top_etfs) if top_etfs else 0.0

        # Bridge: ETF -> industries
        sector_w = {}
        for e in top_etfs:
            ind = ETF2IND.get(e)
            if ind and ind in ind2stocks:
                sector_w[ind] = sector_w.get(ind, 0.0) + etf_w

        # Alpha: pick top stocks per sector
        new_pos = []
        for ind, sw in sector_w.items():
            candidates = [s for s in ind2stocks[ind] if s in stock_scores_aligned.columns]
            if not candidates:
                continue
            today_scores = stock_scores_aligned.loc[yesterday, candidates].dropna()
            if len(today_scores) == 0:
                continue
            top_stocks = today_scores.sort_values(ascending=False).head(5).index.tolist()
            stock_w = sw / len(top_stocks)
            for s in top_stocks:
                new_pos.append((s, stock_w))

        if not new_pos and top_etfs:
            new_pos = [(e, etf_w) for e in top_etfs]

        turnover = 1.0  # full turnover each month
        nav.iloc[i] *= 1 - turnover * (COMM * 2 + SLIP * 2)

        positions = new_pos
        log.append({"date": today, "etfs": list(top_etfs), "sectors": list(sector_w.keys()), "n_stocks": len(new_pos)})

    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(dates)} [{time.time()-t0:.0f}s]")
        sys.stdout.flush()

print(f"Backtest done  [{time.time()-t0:.1f}s]"); sys.stdout.flush()

# ── 5. Metrics ──
rets = nav.pct_change().dropna()
brets = bench_nav.pct_change().dropna()
common = rets.index.intersection(brets.index)
rets, brets = rets.loc[common], brets.loc[common]

ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
ann_vol = rets.std() * np.sqrt(250)
sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
cum = (1 + rets).cumprod()
dd = (cum - cum.cummax()) / cum.cummax()
max_dd = dd.min()
calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0

excess = rets - brets
ir = (excess.mean() * 250) / (excess.std() * np.sqrt(250)) if excess.std() > 0 else 0
monthly = (1 + rets).resample("ME").prod() - 1
hs300_ann = (bench_nav.iloc[-1] / bench_nav.iloc[0]) ** (250 / len(brets)) - 1

print(f"\n=== Beta+Alpha Result ===")
print(f"  AnnRet:     {ann_ret:.2%}")
print(f"  AnnVol:     {ann_vol:.2%}")
print(f"  Sharpe:     {sharpe:.2f}")
print(f"  MaxDD:      {max_dd:.2%}")
print(f"  Calmar:     {calmar:.2f}")
print(f"  IR:         {ir:.2f}")
print(f"  MonthlyWin: {(monthly > 0).mean():.2%}")
print(f"  HS300:      {hs300_ann:.2%}")
print(f"\nLast 5 rebalances:")
for p in log[-5:]:
    etf_names = [ETF_CODES.get(e, e) for e in p["etfs"]]
    print(f"  {p['date'].strftime('%Y-%m-%d')}: ETFs={etf_names} sectors={p['sectors']} stocks={p['n_stocks']}")

# ── 6. Save ──
OUT.mkdir(parents=True, exist_ok=True)
nav.to_frame("nav").to_parquet(OUT / "nav.parquet")
with open(OUT / "result.json", "w") as f:
    json.dump({"ann_return": round(ann_ret, 4), "sharpe": round(sharpe, 4),
               "max_dd": round(max_dd, 4), "calmar": round(calmar, 4),
               "ir": round(ir, 4), "monthly_win": round(float((monthly > 0).mean()), 4),
               "hs300_ann": round(hs300_ann, 4)}, f, indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(nav.index, nav.values, label="Beta+Alpha", lw=1.5)
ax.plot(bench_nav.index, bench_nav.values / bench_nav.iloc[0],
        label="HS300 ETF", alpha=0.7, color="gray")
ax.set_title("Beta+Alpha: ETF Rotation -> Stock Selection (HS300)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.savefig(OUT / "nav.png", dpi=150)
plt.close()

print(f"\nSaved: {OUT/'nav.parquet'}  {OUT/'result.json'}  {OUT/'nav.png'}")
print(f"Total time: {time.time()-t0:.0f}s")