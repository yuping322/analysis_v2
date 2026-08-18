#!/usr/bin/env python3
"""ETF+Alpha 最终方案：HS300 动量选股 + 个股 10% 止损。

架构:
  Beta 层:  ETF 动量(vol_penalty) → Top-3 → 每月再平衡
  Bridge:  ETF 名称 → 申万一级行业
  Alpha 层: HS300 个股动量(20d, vol_penalty) → Top-5/行业 → 每月再平衡
  风控:    个股 -10% 止损

输出: output/etf_alpha_final/
"""

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
START, END = "2020-06-01", "2026-06-30"
COMM, SLIP = 0.0005, 0.001
OUT = Path("output/etf_alpha_final")
t0 = time.time()
C = duckdb.connect()

CORE = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}
ETF2IND = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": "商贸零售",
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}

TOP_N_ETF = 3
TOP_N_STOCK = 5
STOP_LOSS = 0.10  # 个股 -10% 止损

# ── 数据加载 ──
cs = ",".join(repr(c) for c in CORE)
df = C.execute(
    f"""SELECT etf_code AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs}) AND date>='{START}' AND date<='{END}'"""
).fetchdf()
ec = (
    df.drop_duplicates(["d", "s"])
    .pivot(index="d", columns="s", values="close")
    .sort_index()
    .ffill()
)
ec.index = pd.to_datetime(ec.index)
print(f"ETF: {ec.shape} [{time.time() - t0:.0f}s]")

ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
im = {k: v for k, v in zip(ind_df["symbol"], ind_df["industry_l1"], strict=False) if pd.notna(v)}
ss = ",".join(repr(s.upper()) for s in sorted(im))
df = C.execute(
    f"""SELECT UPPER(symbol) AS s,date AS d,close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({ss}) AND date>='{START}' AND date<='{END}'"""
).fetchdf()
sc = (
    df.drop_duplicates(["d", "s"])
    .pivot(index="d", columns="s", values="close")
    .sort_index()
    .ffill()
    .reindex(ec.index)
    .ffill()
)
sc.index = pd.to_datetime(sc.index)
print(f"Stock: {sc.shape} [{time.time() - t0:.1f}s]")

i2s = {}
for s, i in im.items():
    i2s.setdefault(i, []).append(s)
bn = ec["510300.SH"] / ec["510300.SH"].iloc[0]


# ── 因子 ──
def rmom(a):
    if len(a) < 5:
        return np.nan
    y = np.log(a)
    x = np.arange(len(y))
    if np.any(~np.isfinite(y)):
        return np.nan
    s, i = np.polyfit(x, y, 1)
    p = s * x + i
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def scr(c, w=20):
    m = c.rolling(w).apply(rmom, raw=False).rank(axis=1, pct=True).fillna(0)
    v = np.log(c / c.shift(1)).rolling(20).std()
    v = v * np.sqrt(252)
    v = v.rank(axis=1, pct=True).fillna(0)
    return 0.7 * m + 0.3 * v


t1 = time.time()
es = scr(ec[[c for c in CORE if c in ec.columns]])
st = scr(sc[[c for c in im if c in sc.columns]])
print(f"Scores [{time.time() - t1:.1f}s]")

# ── 回测 ──
dates = ec.index.tolist()
n = pd.Series(1.0, index=dates)
rd = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
pos = []
cost = {}

for i, t in enumerate(dates):
    if i == 0:
        continue
    y = dates[i - 1]
    if pos:
        dr = 0
        np2 = []
        for it, w in pos:
            if it in ec.columns:
                dr += w * (ec.loc[t, it] / ec.loc[y, it] - 1)
                np2.append((it, w))
            elif it in sc.columns:
                vt = sc.loc[t, it]
                vy = sc.loc[y, it]
                if pd.notna(vt) and pd.notna(vy) and vy > 0:
                    if STOP_LOSS and it in cost and vt / cost[it] - 1 < -STOP_LOSS:
                        continue
                    dr += w * (vt / vy - 1)
                    np2.append((it, w))
        pos = np2
        n.iloc[i] = n.iloc[i - 1] * (1 + dr)
    else:
        n.iloc[i] = n.iloc[i - 1]
    if t in rd:
        pk = (
            es.loc[y]
            .dropna()
            .sort_values(ascending=False)
            .head(TOP_N_ETF)
            .index.tolist()
        )
        if not pk:
            pos = []
            continue
        ew = 1 / len(pk)
        sw = {}
        for e in pk:
            ind = ETF2IND.get(e)
            if ind and ind in i2s:
                sw[ind] = sw.get(ind, 0) + ew
        np2 = []
        for ind, ww in sw.items():
            cand = [s for s in i2s[ind] if s in sc.columns]
            if not cand:
                continue
            ts = st.loc[y, cand].dropna()
            if len(ts) == 0:
                continue
            top = ts.sort_values(ascending=False).head(TOP_N_STOCK).index.tolist()
            for s in top:
                cost[s] = sc.loc[y, s]
                np2.append((s, ww / len(top)))
        if not np2:
            np2 = [(e, ew) for e in pk]
        pos = np2
        n.iloc[i] *= 1 - (COMM * 2 + SLIP * 2)

# ── 指标 ──
r = n.pct_change().dropna()
br = bn.pct_change().dropna()
ci = r.index.intersection(br.index)
r = r.loc[ci]
ar = (n.iloc[-1] / n.iloc[0]) - 1
aar = (1 + ar) ** (252 / len(r)) - 1 if len(r) > 0 else 0
av = r.std() * np.sqrt(252) if len(r) > 0 else 0
sp = aar / av if av > 0 else 0
cum = (1 + r).cumprod()
dd = (cum - cum.cummax()) / cum.cummax()
mdd = dd.min()
ca = aar / abs(mdd) if mdd < 0 else 0
ex = r - br.loc[ci]
ir = (ex.mean() * 252) / (ex.std() * np.sqrt(252)) if ex.std() > 0 else 0
mn = (1 + r).resample("ME").prod() - 1
mw = float((mn > 0).mean())
ba = (bn.iloc[-1] / bn.iloc[0]) ** (252 / len(br)) - 1

print(f"\n{'=' * 60}")
print(f"ETF+Alpha 最终方案 (止损{STOP_LOSS:.0%})")
print(f"{'=' * 60}")
print(f"  AnnRet:     {aar:.2%}")
print(f"  Sharpe:     {sp:.2f}")
print(f"  MaxDD:      {mdd:.2%}")
print(f"  Calmar:     {ca:.2f}")
print(f"  IR:         {ir:.2f}")
print(f"  MonthlyWin: {mw:.1%}")
print(f"  HS300:      {ba:.2%}")
print(f"  NAV:        {n.iloc[-1]:.2f}")
print(f"{'=' * 60}")

OUT.mkdir(parents=True, exist_ok=True)
n.to_frame("nav").to_parquet(OUT / "nav.parquet")
with open(OUT / "result.json", "w") as f:
    json.dump(
        {
            "ann_return": aar,
            "sharpe": sp,
            "max_dd": mdd,
            "calmar": ca,
            "ir": ir,
            "monthly_win": mw,
            "hs300_ann": ba,
            "nav_end": float(n.iloc[-1]),
        },
        f,
        indent=2,
    )

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(n.index, n.values, label="ETF+Alpha (止损10%)", lw=1.5)
ax.plot(bn.index, bn.values / bn.iloc[0], label="HS300 ETF", alpha=0.7, color="gray")
ax.set_title("ETF+Alpha Final (HS300, stop-loss 10%)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.savefig(OUT / "nav.png", dpi=150)
plt.close()
print(f"Saved {OUT}  [{time.time() - t0:.0f}s]")
