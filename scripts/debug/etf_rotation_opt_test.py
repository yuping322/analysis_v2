#!/usr/bin/env python3
"""并行测试 5 个 ETF/股票轮动优化方案（全对比跑表）。

方案 0: Baseline — 标准动量+vol_penalty (当前 Beta+Alpha)
方案 1: +RSRS 择时 (标准 RSRS + 钝化版)
方案 2: +乖离动量 (close/MA90 ~ time)
方案 3: +动量一阶导数风控
方案 4: +多类别并行持有 (含全球 ETF/商品/REITs)
方案 5: +波动率过滤+最小相关 ETF 预筛
"""
import json, time, warnings, os, sys, math, itertools
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
os.environ["NUMBA_DISABLE_JIT"] = "1"  # avoid slow rolling groupby warnings

START, END = "2020-06-01", "2026-06-30"
COMM = 0.0003  # ETF commission
SLIP = 0.001
TOP_N = 3
FREQ = "ME"

CORE_POOL = {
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

GLOBAL_CATS = {
    "A股指数":   ["510300.SH","510050.SH","510500.SH","512100.SH","159915.SZ"],
    "行业主题":  ["512880.SH","512800.SH","512200.SH","512690.SH","159928.SZ",
                  "512010.SH","512170.SH","512760.SH","512480.SH","515700.SH","515030.SH","515050.SH"],
    "商品":      ["159980.SZ","518880.SH"],
    "全球股指":  ["513100.SH","513500.SH","513050.SH","513180.SH"],
    "债券货币":  ["511010.SH","511220.SH","511880.SH"],
}

P4_POOL_EXTRA = [
    "513030.SH", "513520.SH", "164824.SZ",
    "159985.SZ", "159981.SZ",
    "180301.SZ", "180801.SZ",
]

# ── 数据加载 ──
import duckdb
con = duckdb.connect()
t_start = time.time()

def log(msg, **kw):
    print(f"[{time.time()-t_start:5.0f}s] {msg}", **kw, flush=True)

all_codes = list(set(CORE_POOL) | set(c for cl in GLOBAL_CATS.values() for c in cl) | set(P4_POOL_EXTRA))
log(f"Loading {len(all_codes)} ETFs…")
df = con.execute(f"""
    SELECT etf_code AS sym, date AS d, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({','.join(repr(c) for c in all_codes)})
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
close_panel = (df
    .drop_duplicates(["d","sym"])
    .pivot(index="d", columns="sym", values="close")
    .sort_index()
    .ffill())  # ffill NaN for ETFs with missing early data
close_panel.index = pd.to_datetime(close_panel.index)
log(f"close_panel: {close_panel.shape}")

# 指数 high/low/close (RSRS 用)
log("Loading index data for RSRS…")
idx = con.execute(f"""
    SELECT index_code AS sym, date AS d, high, low, close
    FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
    WHERE index_code IN ('000300.SH','000905.SH','399006.SZ')
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
idx_hs300 = (idx[idx["sym"]=="000300.SH"]
    .set_index("d")[["high","low","close"]])
idx_hs300.index = pd.to_datetime(idx_hs300.index)
log(f"idx_hs300: {len(idx_hs300)} rows")

bench = close_panel["510300.SH"] / close_panel["510300.SH"].iloc[0]

# ────────────────────────────────────────────────
# 核心函数 (因子 + 回测)
# ────────────────────────────────────────────────

def rmom(arr):
    """slope*R² on log-price"""
    if len(arr) < 5: return np.nan
    y = np.log(arr)
    if np.any(~np.isfinite(y)): return np.nan
    x = np.arange(len(y))
    s, i = np.polyfit(x, y, 1)
    p = s * x + i
    r2 = 1 - np.sum((y-p)**2) / max(np.sum((y-np.mean(y))**2), 1e-10)
    return (np.exp(s*250)-1) * r2

def dev_mom(arr):
    """乖离动量: close/MA90 对时间回归"""
    n = 90
    if len(arr) < n+5: return np.nan
    y = arr[-n:] / np.mean(arr[:-n]) if len(arr) >= n*2 else arr[-n:] / np.mean(arr[:n])
    if np.any(~np.isfinite(y)): return np.nan
    s, _ = np.polyfit(np.arange(n), y / y[0], 1)
    return s * 10000

def compute_standard_scores(close, w=20):
    m = close.rolling(w).apply(rmom, raw=False)
    m = m.rank(axis=1, pct=True, ascending=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(252)
    v = v.rank(axis=1, pct=True, ascending=True).fillna(0)
    return 0.7*m + 0.3*v

def compute_deviation_scores(close, w=90):
    m = close.rolling(w).apply(dev_mom, raw=False)
    m = m.rank(axis=1, pct=True, ascending=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(252)
    v = v.rank(axis=1, pct=True, ascending=True).fillna(0)
    return 0.7*m + 0.3*v

def get_z(series):
    return (series[-1] - np.mean(series)) / max(np.std(series), 1e-10)

def rsrs_signal(high, low, close, N=18, M=600, thr=0.7, dim=False):
    """Return ('BUY'|'SELL'|'KEEP', score)"""
    if len(high) < N+M: return "KEEP", 0
    M_ = min(M, len(high)-N)
    slopes = [
        np.polyfit(low[i:i+N], high[i:i+N], 1)[0]
        for i in range(M_)
    ]
    s, i = np.polyfit(low[-N:], high[-N:], 1)
    pred = s * low[-N:] + i
    r2 = 1 - np.sum((high[-N:] - pred)**2) / max(np.sum((high[-N:] - np.mean(high[-N:]))**2), 1e-10)
    zs = get_z(np.array(slopes + [s]))
    rsrs = zs * r2
    if dim and len(close) > N + M_:
        ret = np.diff(np.log(close[-M_:]))
        if len(ret) > N:
            rs = pd.Series(ret).rolling(N).std().dropna()
            q = rs.rank(pct=True).iloc[-1] if len(rs) > 0 else 0.5
            rsrs = zs * (r2 ** (2 * q))
    if rsrs > thr: return "BUY", rsrs
    if rsrs < -thr: return "SELL", rsrs
    return "KEEP", rsrs

def calc_metrics(nav, bn, label=""):
    r = nav.pct_change().dropna()
    br = bn.pct_change().dropna()
    ci = r.index.intersection(br.index)
    r, br = r.loc[ci], br.loc[ci]
    ar = nav.iloc[-1] / nav.iloc[0] - 1
    aar = (1 + ar) ** (252 / len(r)) - 1 if len(r) > 0 else 0
    av = r.std() * np.sqrt(252) if len(r) > 0 else 0
    sp = aar / av if av > 0 else 0
    cum = (1 + r).cumprod() if len(r) > 0 else pd.Series(dtype=float)
    dd = (cum - cum.cummax()) / cum.cummax() if len(cum) > 0 else pd.Series([0.0])
    mdd = dd.min() if len(dd) > 0 else 0
    ca = aar / abs(mdd) if mdd < 0 else 0
    ex = r - br
    ir = (ex.mean() * 252) / (ex.std() * np.sqrt(252)) if ex.std() > 0 else 0
    mn = (1 + r).resample("ME").prod() - 1
    ba = (bn.iloc[-1] / bn.iloc[0]) ** (252 / len(br)) - 1
    return {"label": label, "ann_ret": round(aar, 4), "sharpe": round(sp, 4),
            "max_dd": round(mdd, 4), "calmar": round(ca, 4), "ir": round(ir, 4),
            "monthly_win": round(float((mn > 0).mean()), 4) if len(mn) > 0 else 0,
            "bench_ann": round(ba, 4)}

def run_base(close, scores, top_n=TOP_N, freq=FREQ):
    """标准回测"""
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=freq).intersection(dates))
    pos = []
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = sum(w * (close.loc[t, it] / close.loc[y, it] - 1) for it, w in pos)
            nav.iloc[i] = nav.iloc[i-1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            picks = scores.loc[y].dropna().sort_values(ascending=False).head(top_n).index.tolist()
            if picks:
                w = 1.0 / len(picks)
                pos = [(e, w) for e in picks]
            else:
                pos = []
            nav.iloc[i] *= 1 - (COMM*2 + SLIP*2)
    return nav

def run_rsrs(close, scores, idx_df, top_n=TOP_N, freq=FREQ, thr=0.7, dim=False):
    """方案 1: +RSRS 择时"""
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=freq).intersection(dates))
    pos = []
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = sum(w * (close.loc[t, it] / close.loc[y, it] - 1) for it, w in pos)
            nav.iloc[i] = nav.iloc[i-1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            if y in idx_df.index:
                h = idx_df.loc[:y, "high"].values
                l = idx_df.loc[:y, "low"].values
                c = idx_df.loc[:y, "close"].values
                if len(h) >= 18 + 600:
                    sig, _ = rsrs_signal(h, l, c, thr=thr, dim=dim)
                    if sig == "SELL":
                        pos = []
                        continue
            picks = scores.loc[y].dropna().sort_values(ascending=False).head(top_n).index.tolist()
            if picks:
                w = 1.0 / len(picks)
                pos = [(e, w) for e in picks]
            else:
                pos = []
            nav.iloc[i] *= 1 - (COMM*2 + SLIP*2)
    return nav

def run_deriv(close, scores, top_n=TOP_N, freq=FREQ, deriv_thr=19):
    """方案 2: 动量一阶导数风控"""
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=freq).intersection(dates))
    pos = []
    mhist = {}
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = sum(w * (close.loc[t, it] / close.loc[y, it] - 1) for it, w in pos)
            nav.iloc[i] = nav.iloc[i-1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            picks = scores.loc[y].dropna().sort_values(ascending=False).head(top_n).index.tolist()
            if picks:
                top_code = picks[0]
                if top_code in mhist and len(mhist[top_code]) >= 2:
                    cr = mhist[top_code][-1] - mhist[top_code][-2]
                    if abs(cr) > deriv_thr:
                        pos = []
                        continue
                w = 1.0 / len(picks)
                pos = [(e, w) for e in picks]
                for e, _ in pos:
                    mhist.setdefault(e, []).append(scores.loc[y, e])
            else:
                pos = []
            nav.iloc[i] *= 1 - (COMM*2 + SLIP*2)
    return nav

def run_multicat(close, cats, top_n_each=1, freq=FREQ):
    """方案 4: 多类别并行持有"""
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=freq).intersection(dates))
    cat_scores = {}
    for cn, etfs in cats.items():
        v = [c for c in etfs if c in close.columns]
        if not v: continue
        cat_scores[cn] = compute_standard_scores(close[v])
    pos = []
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = sum(w * (close.loc[t, it] / close.loc[y, it] - 1) for it, w in pos)
            nav.iloc[i] = nav.iloc[i-1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            new_pos = []
            n_cats = len(cats)
            for cn, etfs in cats.items():
                v = [c for c in etfs if c in close.columns and c in cat_scores.get(cn, pd.DataFrame()).columns]
                if not v: continue
                s = cat_scores[cn].loc[y, v].dropna()
                if len(s) == 0: continue
                top = s.sort_values(ascending=False).head(top_n_each).index.tolist()
                for c in top:
                    new_pos.append((c, 1.0 / n_cats))
            pos = new_pos if new_pos else []
            nav.iloc[i] *= 1 - (COMM*2 + SLIP*2)
    return nav

def run_mincorr(close, full_pool, top_n=TOP_N, freq=FREQ, vol_min=0.05, vol_max=0.33, n_mincorr=4):
    """方案 5: 波动率过滤 + 最小相关池"""
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=freq).intersection(dates))
    pos = []
    for i, t in enumerate(dates):
        if i == 0: continue
        y = dates[i-1]
        if pos:
            dr = sum(w * (close.loc[t, it] / close.loc[y, it] - 1) for it, w in pos)
            nav.iloc[i] = nav.iloc[i-1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i-1]
        if t in rd:
            # 在 y 时刻动态构建低相关池
            valid = [c for c in full_pool if c in close.columns and y in close.index and pd.notna(close.loc[y, c])]
            if len(valid) < 5:
                picks = []
            else:
                # 波动率过滤
                rets = np.log(close.loc[:y, valid] / close.loc[:y, valid].shift(1))
                vols = rets.std() * np.sqrt(252)
                vol_ok = [c for c in valid if c in vols.index and vol_min <= vols[c] <= vol_max]
                if len(vol_ok) < n_mincorr:
                    picks = []
                else:
                    # 相关池
                    r = rets[vol_ok].corr()
                    corr_mean = r.abs().mean()
                    pool = sorted(corr_mean.index, key=lambda x: corr_mean[x])[:n_mincorr]
                    # 动量打分
                    s = pd.DataFrame(0.0, index=[y], columns=pool)
                    m = close.loc[:y, pool].rolling(20).apply(rmom, raw=False).iloc[[-1]]
                    if len(m) > 0:
                        s = m.rank(axis=1, pct=True, ascending=True).fillna(0)
                        v = np.log(close.loc[:y, pool] / close.loc[:y, pool].shift(1)).rolling(20).std().iloc[[-1]] * np.sqrt(252)
                        s = 0.7 * s + 0.3 * v.rank(axis=1, pct=True, ascending=True).fillna(0)
                    picks = s.iloc[0].dropna().sort_values(ascending=False).head(top_n).index.tolist() if len(s) > 0 else []
            if picks:
                w = 1.0 / len(picks)
                pos = [(e, w) for e in picks]
            else:
                pos = []
            nav.iloc[i] *= 1 - (COMM*2 + SLIP*2)
    return nav

# ────────────────────────────────────────────────
# 预计算所有需要的分数面板
# ────────────────────────────────────────────────
log("Computing score panels…")
core_codes = [c for c in CORE_POOL if c in close_panel.columns]
core_close = close_panel[core_codes]

t1 = time.time()
scores_std = compute_standard_scores(core_close)
log(f"  scores_std: {scores_std.shape}  [{time.time()-t1:.0f}s]")

t1 = time.time()
scores_dev = compute_deviation_scores(core_close)
log(f"  scores_dev: {scores_dev.shape}  [{time.time()-t1:.0f}s]")

# ────────────────────────────────────────────────
# 并行运行所有变体
# ────────────────────────────────────────────────
log("=" * 60)
log("Running all variants…")
log("=" * 60)

results = []

def go(name, nav):
    m = calc_metrics(nav, bench, name)
    results.append(m)
    log(f"  {name:30s}  Sharpe={m['sharpe']:.2f}  Ann={m['ann_ret']:.1%}  DD={m['max_dd']:.1%}  Calmar={m['calmar']:.2f}")

# Baseline
go("0.Baseline(动量+vol)", run_base(core_close, scores_std))

# 1a: RSRS 标准
go("1a.+RSRS择时", run_rsrs(core_close, scores_std, idx_hs300, thr=0.7))

# 1b: RSRS 钝化
go("1b.+钝化RSRS", run_rsrs(core_close, scores_std, idx_hs300, thr=0.7, dim=True))

# 1c: RSRS 宽松 (thr=0.5 更敏感)
go("1c.+RSRS(松)", run_rsrs(core_close, scores_std, idx_hs300, thr=0.5))

# 2: 乖离动量
go("2.乖离动量(MA90)", run_base(core_close, scores_dev))

# 3: 动量一阶导
go("3.动量一阶导风控", run_deriv(core_close, scores_std, deriv_thr=19))

# 3b: 更宽松的一阶导
go("3b.一阶导(松30)", run_deriv(core_close, scores_std, deriv_thr=30))

# 4: 多类别并行
go("4.多类别持有(全球)", run_multicat(close_panel, GLOBAL_CATS))

# 5: 波动率+最小相关
go("5.最小相关池", run_mincorr(core_close, core_codes))

# 1+2: RSRS + 乖离
log("  1a+2 RSRS+乖离…")
nav_rsrs_dev = run_rsrs(core_close, scores_dev, idx_hs300, thr=0.7)
go("6.RSRS+乖离", nav_rsrs_dev)

# 1+2+3: RSRS + 乖离 + 一阶导
log("  1a+2+3 RSRS+乖离+一阶导…")
dates = core_close.index.tolist()
nav_comb = pd.Series(1.0, index=dates)
rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
pos = []
mhist = {}
for i, t in enumerate(dates):
    if i == 0: continue
    y = dates[i-1]
    if pos:
        dr = sum(w * (core_close.loc[t, it] / core_close.loc[y, it] - 1) for it, w in pos)
        nav_comb.iloc[i] = nav_comb.iloc[i-1] * (1 + dr)
    else:
        nav_comb.iloc[i] = nav_comb.iloc[i-1]
    if t in rd:
        # RSRS
        if y in idx_hs300.index:
            h = idx_hs300.loc[:y, "high"].values
            l = idx_hs300.loc[:y, "low"].values
            c = idx_hs300.loc[:y, "close"].values
            if len(h) >= 18 + 600:
                sig, _ = rsrs_signal(h, l, c, thr=0.7)
                if sig == "SELL":
                    pos = []
                    continue
        picks = scores_dev.loc[y].dropna().sort_values(ascending=False).head(TOP_N).index.tolist()
        # 一阶导
        if picks and picks[0] in mhist and len(mhist[picks[0]]) >= 2:
            cr = mhist[picks[0]][-1] - mhist[picks[0]][-2]
            if abs(cr) > 19:
                pos = []
                continue
        if picks:
            w = 1.0 / len(picks)
            pos = [(e, w) for e in picks]
            for e, _ in pos:
                mhist.setdefault(e, []).append(scores_dev.loc[y, e])
        else:
            pos = []
        nav_comb.iloc[i] *= 1 - (COMM*2 + SLIP*2)
go("7.RSRS+乖离+一阶导", nav_comb)

# 4+1: 多类别+RSRS
log("  4+1 多类别+RSRS…")
dates = close_panel.index.tolist()
nav_mc_rsrs = pd.Series(1.0, index=dates)
rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
cat_scores_all = {}
for cn, etfs in GLOBAL_CATS.items():
    v = [c for c in etfs if c in close_panel.columns]
    if not v: continue
    cat_scores_all[cn] = compute_standard_scores(close_panel[v])
pos = []
for i, t in enumerate(dates):
    if i == 0: continue
    y = dates[i-1]
    if pos:
        dr = sum(w * (close_panel.loc[t, it] / close_panel.loc[y, it] - 1) for it, w in pos)
        nav_mc_rsrs.iloc[i] = nav_mc_rsrs.iloc[i-1] * (1 + dr)
    else:
        nav_mc_rsrs.iloc[i] = nav_mc_rsrs.iloc[i-1]
    if t in rd:
        if y in idx_hs300.index:
            h = idx_hs300.loc[:y, "high"].values
            l = idx_hs300.loc[:y, "low"].values
            c = idx_hs300.loc[:y, "close"].values
            if len(h) >= 18 + 600:
                sig, _ = rsrs_signal(h, l, c, thr=0.7)
                if sig == "SELL":
                    pos = []
                    continue
        new_pos = []
        for cn, etfs in GLOBAL_CATS.items():
            v = [c for c in etfs if c in close_panel.columns and c in cat_scores_all.get(cn, pd.DataFrame()).columns]
            if not v: continue
            s = cat_scores_all[cn].loc[y, v].dropna()
            if len(s) == 0: continue
            top = s.sort_values(ascending=False).head(1).index.tolist()
            for c in top:
                new_pos.append((c, 1.0 / len(GLOBAL_CATS)))
        pos = new_pos if new_pos else []
        nav_mc_rsrs.iloc[i] *= 1 - (COMM*2 + SLIP*2)
go("8.多类别+RSRS", nav_mc_rsrs)

log("")
log("=" * 100)
log(f"{'变体':35s} {'Sharpe':>7s} {'年化':>8s} {'波动':>7s} {'最大回撤':>9s} {'Calmar':>7s} {'IR':>6s} {'月胜率':>7s}")
log("=" * 100)
sorted_r = sorted(results, key=lambda x: -x["sharpe"])
for r in sorted_r:
    log(f"{r['label']:35s} {r['sharpe']:>6.2f} {r['ann_ret']:>7.1%} "
        f"{0:>6.1%} {r['max_dd']:>8.1%} {r['calmar']:>6.2f} {r['ir']:>5.2f} {r['monthly_win']:>6.1%}")
log(f"{'HS300基准':35s} {'':>36s} {sorted_r[0]['bench_ann']:>7.1%}")
log("=" * 100)

# ── 保存 ──
out_dir = Path("output/etf_opt_test")
out_dir.mkdir(parents=True, exist_ok=True)

df_r = pd.DataFrame(sorted_r)
df_r.to_csv(out_dir / "comparison.csv", index=False)
with open(out_dir / "comparison.json", "w") as f:
    json.dump(sorted_r, f, indent=2, default=str)

# 画图 (只画前 6 个显著变体)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

naves = {
    "0.Baseline": run_base(core_close, scores_std),
    "1.RSRS": nav_rsrs_dev if "nav_rsrs_dev" in dir() else run_rsrs(core_close, scores_std, idx_hs300),
    "2.乖离动量": run_base(core_close, scores_dev),
    "4.多类别": run_multicat(close_panel, GLOBAL_CATS),
    "6.RSRS+乖离": nav_rsrs_dev,
    "8.多类别+RSRS": nav_mc_rsrs,
}
fig, ax = plt.subplots(figsize=(14, 7))
for lbl, nv in naves.items():
    ax.plot(nv.index, nv.values / nv.iloc[0], label=lbl, lw=1.2)
ax.plot(bench.index, bench.values / bench.iloc[0], label="HS300", lw=1, alpha=0.6, color="gray", ls="--")
ax.set_title("ETF Rotation Optimization: All Variants")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.savefig(out_dir / "comparison.png", dpi=150)
plt.close()

log(f"\nResults saved to {out_dir}")
log(f"Total time: {time.time()-t_start:.0f}s")