#!/usr/bin/env python3
"""v4 Improved: ETF → Stock Beta+Alpha with RSRS gate + 北向资金 gate + Reversal stock alpha.

Improvements over v3_final:
  1. RSRS gate on HS300 (N=18, M=600, threshold=±0.7)
  2. 北向资金 3d net inflow < 0 → reduce to 50% position
  3. Reversal factor (negative 5d return) instead of 25d momentum in stock selection
  4. Top-50 large-cap filter for stock alpha
  5. Incremental evaluation (v4a through v4e)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

START, END = "2020-01-01", "2026-06-30"
IS_END = "2024-12-31"
COMM, SLIP_S, SLIP_E = 0.0005, 0.001, 0.0003
STAMP = 0.0005
BN, AN, BRD = 3, 5, 20
CASH_P = 0.3
WIN = 20
VPW = 0.3
MIN_I = 3
FREQ = "ME"
CASH_C = "511880.SH"
OUT = Path("data_cache/temp/reports/v4_final_improved")

EC = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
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
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

EM = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "510300.SH": "__b__",
    "510050.SH": "__b__",
    "510500.SH": "__b__",
    "512100.SH": "__b__",
    "159915.SZ": "__b__",
    "588000.SH": "__b__",
    "513100.SH": "__e__",
    "513500.SH": "__e__",
    "513050.SH": "__e__",
    "513180.SH": "__e__",
    "518880.SH": "__e__",
    "511010.SH": "__c__",
    "511220.SH": "__c__",
    "511880.SH": "__c__",
}

# RSRS params
RSRS_N = 18
RSRS_M = 600
RSRS_TH = 0.7
# 北向资金 params
NORTH_DAYS = 3
# Top-50 cap filter
TOP_N_CAP = 50
# Reversal window
REV_WIN = 5


def rm(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, _ = np.polyfit(x, y, 1)
    p = s * x + _
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def cs(close, w=20):
    m = close.rolling(w).apply(rm, raw=False)
    m = m.rank(axis=1, pct=True).fillna(0)
    v = np.log(close / close.shift(1)).rolling(w).std() * np.sqrt(250)
    v = v.rank(axis=1, pct=True).fillna(0)
    return (1 - VPW) * m + VPW * v


def compute_rsrs(high, low, n=RSRS_N, m=RSRS_M):
    """Compute RSRS修正标准分 for HS300 index."""
    h = high.values.astype(float)
    l = low.values.astype(float)
    L = len(h)
    sl = np.full(L, np.nan)
    r2s = np.full(L, np.nan)
    for i in range(n - 1, L):
        y = h[i - n + 1 : i + 1]
        x = l[i - n + 1 : i + 1]
        mk = np.isfinite(x) & np.isfinite(y)
        if mk.sum() < n // 2:
            continue
        xc, yc = x[mk], y[mk]
        try:
            coeffs = np.polyfit(xc, yc, 1)
            slope = coeffs[0]
            yh = slope * xc + coeffs[1]
            ss_res = np.sum((yc - yh) ** 2)
            ss_tot = np.sum((yc - np.mean(yc)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            sl[i] = slope
            r2s[i] = r2
        except:
            continue
    zs = np.full(L, np.nan)
    for i in range(m - 1, L):
        w = sl[i - m + 1 : i + 1]
        v = w[np.isfinite(w)]
        if len(v) < m // 2:
            continue
        zs[i] = (v[-1] - np.mean(v)) / np.std(v)
    return pd.Series(zs * r2s, index=high.index)


_NORTH_DF_CACHE = None


def load_north_money_3d(end_date: pd.Timestamp, north_df) -> float:
    """Return 3d cumulative north net inflow (亿元), negative means outflow."""
    if north_df is None:
        return 0.0
    mask = north_df.index <= end_date
    recent = north_df[mask].tail(NORTH_DAYS)
    if len(recent) < NORTH_DAYS:
        return 0.0
    return recent["total_inflow_yi"].sum()


def met(nav, bench=None):
    if len(nav) < 5:
        return {"ar": 0, "sp": 0, "mdd": 0}
    r = nav.pct_change().dropna()
    if len(r) < 2:
        return {"ar": 0, "sp": 0, "mdd": 0}
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(r)) - 1
    av = r.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    c = (1 + r).cumprod()
    dd = (c - c.cummax()) / c.cummax()
    mdd = dd.min()
    cl = ar / abs(mdd) if mdd < 0 else float("inf")
    mw = float(((1 + r).resample("ME").prod() - 1 > 0).mean())
    m = {
        "ar": round(ar, 4),
        "sp": round(sp, 4),
        "mdd": round(mdd, 4),
        "cl": round(cl, 4),
        "av": round(av, 4),
        "mw": round(mw, 4),
    }
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = r.index.intersection(br.index)
        ex = r.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(r)) - 1
        m["ir"] = round(ir, 4)
        m["ba"] = round(ba, 4)
    yret = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn):
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    m["yr"] = yret
    return m


def build_hs300_pit(con):
    from pathlib import Path as P

    import pyarrow.parquet as pq

    base = P("data_cache/market_data/snapshot/index_components")
    if not base.exists():
        print("  ERROR: index_components dir not found!")
        return {}
    all_parts = sorted(
        d.name.replace("date=", "")
        for d in base.iterdir()
        if d.name.startswith("date=")
    )
    if not all_parts:
        print("  ERROR: No HS300 snapshots!")
        return {}
    partitions = [p for p in all_parts if p >= "2019-06-01"]
    print(f"  Partitions: {len(partitions)} ({partitions[0]} ~ {partitions[-1]})")
    proxy = {}
    for me in pd.date_range("2020-01-31", "2026-06-30", freq="ME"):
        me_str = me.strftime("%Y-%m-%d")
        best = None
        for p in partitions:
            if p <= me_str:
                best = p
            else:
                break
        if not best:
            continue
        pf = base / f"date={best}" / "data.parquet"
        if not pf.exists():
            continue
        table = pq.read_table(str(pf))
        df = table.to_pandas()
        hs = df[df["index_code"] == "000300.SH"]["symbol"].str.upper().tolist()
        if hs:
            proxy[me_str] = sorted(hs)
    print(
        f"  HS300 PIT: {len(proxy)} snapshots ({min(proxy.keys())} ~ {max(proxy.keys())})"
    )
    return proxy


def h300(proxy, date):
    for eff in sorted(proxy.keys(), reverse=True):
        if date >= pd.Timestamp(eff):
            return proxy[eff]
    return list(proxy.values())[0]


def get_top50_by_cap(stocks, st_c, date, cap_map):
    """Filter stocks to top N by circulating market cap."""
    ranked = sorted(
        [(s, cap_map.get(s, 0)) for s in stocks if s in cap_map], key=lambda x: -x[1]
    )
    return [s for s, _ in ranked[:TOP_N_CAP]]


def compute_reversal_score(close, w=REV_WIN):
    """Reversal: negative 5d return = higher score. Scores are percentile-ranked."""
    return -close.pct_change(w).rank(axis=1, pct=True).fillna(0.5)


def bt(
    etf_c,
    st_c,
    i2s,
    hs_p,
    name,
    use_a=True,
    rsrs_series=None,
    north_df=None,
    use_reversal=False,
    use_top50=False,
):
    t0 = time.time()
    print(f"\n  [{name}] ...")

    # ETF scoring: momentum × R²
    es = cs(etf_c)

    # Stock scoring: momentum or reversal
    if use_a:
        if use_reversal:
            ss = compute_reversal_score(st_c)
        else:
            ss = cs(st_c)
    else:
        ss = None

    if use_a and ss is not None:
        hist = st_c.apply(lambda c: c.notna().cumsum())
        act = hist.ge(250)
        act_a = act.reindex(etf_c.index, method="ffill").fillna(False)

    # Build market cap map for top-50 filter — use single snapshot
    st_cap_map = {}
    if use_top50 and use_a:
        for date_try in ["2024-12-31", "2024-12-30", "2026-01-02", "2026-01-03"]:
            try:
                cap_files = list(
                    Path("data_cache/market_data/daily/stock_valuation").glob(
                        f"date={date_try}/*.parquet"
                    )
                )
                if cap_files:
                    df_cap = pd.read_parquet(
                        cap_files[0], columns=["symbol", "circulating_market_cap"]
                    )
                    for _, row in df_cap.iterrows():
                        s = row["symbol"].upper()
                        if pd.notna(row["circulating_market_cap"]):
                            if (
                                s not in st_cap_map
                                or row["circulating_market_cap"] > st_cap_map[s]
                            ):
                                st_cap_map[s] = row["circulating_market_cap"]
            except:
                pass
        print(f"  Market cap map: {len(st_cap_map)} stocks")

    b = etf_c["510300.SH"] / etf_c["510300.SH"].iloc[0]
    dates = etf_c.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rd = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))
    pos = []
    ec = set(etf_c.columns)
    sc = set(st_c.columns) if use_a else set()

    # Pre-compute latest cap snapshot for top-50 (use end of IS)
    latest_cap_map = {}
    if use_top50 and use_a:
        for date_try in ["2024-12-31", "2024-12-30", "2025-12-31", "2025-12-30"]:
            try:
                cap_files = list(
                    Path("data_cache/market_data/daily/stock_valuation").glob(
                        f"date={date_try}/*.parquet"
                    )
                )
                if cap_files:
                    df_cap = pd.read_parquet(
                        cap_files[0], columns=["symbol", "circulating_market_cap"]
                    )
                    for _, row in df_cap.iterrows():
                        s = row["symbol"].upper()
                        if pd.notna(row["circulating_market_cap"]):
                            latest_cap_map[s] = row["circulating_market_cap"]
                    if latest_cap_map:
                        break
            except:
                pass
        if not latest_cap_map:
            print("  WARN: no cap data for top-50 filter, disabling")
            use_top50 = False
        else:
            print(f"  Latest cap map: {len(latest_cap_map)} stocks")

    for i, t in enumerate(dates):
        if i == 0:
            continue
        y = dates[i - 1]
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in ec:
                    if t in etf_c.index and y in etf_c.index:
                        vt, vy = etf_c.loc[t, it], etf_c.loc[y, it]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
                elif it in sc:
                    if t in st_c.index and y in st_c.index:
                        vt, vy = st_c.loc[t, it], st_c.loc[y, it]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if t not in rd:
            continue

        # --- RSRS gate ---
        rsrs_signal = 0  # 0=normal, -1=go cash, 1=keep
        if rsrs_series is not None and t in rsrs_series.index:
            rsrs_val = rsrs_series.loc[t]
            if isinstance(rsrs_val, pd.Series):
                rsrs_val = rsrs_val.iloc[-1]
            if pd.notna(rsrs_val):
                if rsrs_val < -RSRS_TH:
                    rsrs_signal = -1
                elif rsrs_val > RSRS_TH:
                    rsrs_signal = 1

        # --- 北向资金 gate ---
        north_signal = 0  # 0=normal, -1=reduce to 50%
        if north_df is not None:
            nf = load_north_money_3d(t, north_df)
            if nf < 0:
                north_signal = -1

        # RSRS extreme bearish → go to cash
        if rsrs_signal == -1:
            pos = [(CASH_C, 1.0)]
            nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
            continue

        cur = h300(hs_p, t)
        hs = set(cur)
        st = es.loc[y]
        ss_ = st.dropna().sort_values(ascending=False)
        if len(ss_) == 0:
            continue
        if ss_.iloc[0] <= ss_.quantile(CASH_P):
            pos = [(CASH_C, 1.0)]
            nav.iloc[i] *= max(0.85, 1 - (COMM * 2 + SLIP_E * 2))
            continue

        top = ss_.head(BN).index.tolist()
        ew = 1.0 / len(top)
        np_ = []

        # For top-50 filter: build list of eligible stocks
        eligible_hs = hs
        if use_top50 and use_a and latest_cap_map:
            eligible_hs = set(get_top50_by_cap(list(hs), st_c, t, latest_cap_map))

        for e in top:
            m = EM.get(e, "__e__")
            if isinstance(m, list):
                for ind in m:
                    si = [
                        s
                        for s in i2s.get(ind, [])
                        if s in eligible_hs
                        and s in sc
                        and (
                            not use_a
                            or (use_a and s in act_a.columns and act_a.loc[y, s])
                        )
                    ]
                    if len(si) < MIN_I:
                        continue
                    if not use_a:
                        np_.append((e, ew / len(m)))
                        break
                    sc_ = sorted(
                        [(s, ss.loc[y, s]) for s in si],
                        key=lambda x: x[1] if pd.notna(x[1]) else -1e9,
                        reverse=True,
                    )
                    iw = ew / len(m)
                    sw_ = iw / len(sc_[:AN])
                    for s, _ in sc_[:AN]:
                        np_.append((s, sw_))
            elif m == "__b__":
                ca = [
                    s
                    for s in eligible_hs
                    if s in sc
                    and (
                        not use_a or (use_a and s in act_a.columns and act_a.loc[y, s])
                    )
                ]
                if not ca:
                    np_.append((e, ew))
                    continue
                if not use_a:
                    np_.append((e, ew))
                    continue
                sc_ = sorted(
                    [(s, ss.loc[y, s]) for s in ca],
                    key=lambda x: x[1] if pd.notna(x[1]) else -1e9,
                    reverse=True,
                )
                sw_ = ew / len(sc_[:BRD])
                for s, _ in sc_[:BRD]:
                    np_.append((s, sw_))
            elif m in ("__e__", "__c__"):
                np_.append((e, ew))
            else:
                si = [
                    s
                    for s in i2s.get(m, [])
                    if s in eligible_hs
                    and s in sc
                    and (
                        not use_a or (use_a and s in act_a.columns and act_a.loc[y, s])
                    )
                ]
                if len(si) < MIN_I or not use_a:
                    np_.append((e, ew))
                    continue
                sc_ = sorted(
                    [(s, ss.loc[y, s]) for s in si],
                    key=lambda x: x[1] if pd.notna(x[1]) else -1e9,
                    reverse=True,
                )
                sw_ = ew / len(sc_[:AN])
                for s, _ in sc_[:AN]:
                    np_.append((s, sw_))
        if not np_:
            np_ = [(e, 1.0 / len(top)) for e in top] if top else [(CASH_C, 1.0)]

        # --- 北向资金 gate: if outflow, reduce stock exposure to 50% ---
        if north_signal == -1:
            total_stock_w = sum(w for it, w in np_ if it in sc)
            if total_stock_w > 0:
                np_ = [(it, w / 2) if it in sc else (it, w) for it, w in np_]
                # Fill remaining weight with cash
                total_w = sum(w for _, w in np_)
                if total_w < 1.0:
                    np_.append((CASH_C, 1.0 - total_w))
                elif total_w > 1.0:
                    # Renormalize
                    np_ = [(it, w / total_w) for it, w in np_]

        has_ss = any(it in sc for it, _ in np_)
        sl = SLIP_S if has_ss else SLIP_E
        c = COMM * 2 + sl * 2 + (STAMP if has_ss else 0)
        nav.iloc[i] *= max(0.80, 1 - c)
        pos = np_
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")
    print(f"    Done [{time.time() - t0:.1f}s]")
    fu = met(nav, b)
    im = nav.index <= pd.Timestamp(IS_END)
    om = ~im
    return {
        "f": fu,
        "is": met(nav[im], b[im] if b[im].sum() > 0 else None),
        "oos": met(nav[om], b[om] if b[om].sum() > 0 else None),
        "nav": nav,
        "b": b,
    }


def pr(r, n, indent=""):
    print(f"\n{indent}{'=' * 55}\n{indent}  {n}\n{indent}{'=' * 55}")
    for p, l in [("f", "Full"), ("is", "IS 2020-2024"), ("oos", "OOS 2025-2026")]:
        m = r[p]
        ex = f" IR={m['ir']:.2f}" if "ir" in m else ""
        print(
            f"{indent}  [{l}] AR={m['ar']:.2%} SP={m['sp']:.2f} MDD={m['mdd']:.2%} Cal={m['cl']:.2f}{ex}"
        )


def sv(name, r):
    OUT.mkdir(parents=True, exist_ok=True)
    r["nav"].to_frame("nav").to_parquet(OUT / f"nav_{name}.parquet")
    tr = {"full": r["f"], "insample": r["is"], "oosample": r["oos"]}
    with open(OUT / f"result_{name}.json", "w") as f:
        json.dump(tr, f, indent=2, ensure_ascii=False)


def summary_table(results):
    """Print a summary comparison table."""
    print(f"\n{'=' * 110}")
    print(
        f"  {'Strategy':<20} {'AR':>8} {'SP':>8} {'MDD':>8} {'Calmar':>8} {'IR':>8}  {'Period'}"
    )
    print(f"{'=' * 110}")
    for name, r in results:
        for p, pl in [("is", "IS"), ("oos", "OOS")]:
            m = r[p]
            ir_s = f"{m['ir']:.2f}" if "ir" in m else "N/A"
            print(
                f"  {name:<20} {m['ar']:>7.2%} {m['sp']:>7.2f} {m['mdd']:>7.2%} {m['cl']:>7.2f} {ir_s:>7}  {pl}"
            )
    print(f"{'=' * 110}")


def print_year_by_year(results):
    print(f"\n{'=' * 100}")
    print(f"  {'Strategy':<20} ", end="")
    years = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    for y in years:
        print(f"{y:>8}", end="")
    print()
    print(f"{'=' * 100}")
    for name, r in results:
        print(f"  {name:<20} ", end="")
        for y in years:
            v = r["f"]["yr"].get(y, 0)
            print(f"{v:>7.1%} ", end="")
        print()
    print(f"{'=' * 100}")


if __name__ == "__main__":
    t0 = time.time()
    con = duckdb.connect()
    print("=" * 60)
    print("  v4 Final Improved")
    print("=" * 60)

    # ── Load ETF data ──
    print("\nLoading ETF data...")
    cs_ = ", ".join(repr(c) for c in EC)
    df = con.execute(
        f"SELECT etf_code AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code IN ({cs_}) AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf_c_all = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )

    # Also load ETF OHLC for RSRS
    df_ohlcv = con.execute(
        f"SELECT etf_code AS symbol, date, open, high, low, close, volume FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True) WHERE etf_code='510300.SH' AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    etf_ohlcv = (
        df_ohlcv.drop_duplicates(["date", "symbol"])
        .pivot(
            index="date",
            columns="symbol",
            values=["open", "high", "low", "close", "volume"],
        )
        .sort_index()
    )
    etf_ohlcv.columns = [
        c[1] if c[0] == "" else f"{c[0]}_{c[1]}" for c in etf_ohlcv.columns
    ]
    # Simple method: just use HS300 etf index for RSRS
    hs300_idx = (
        df_ohlcv[df_ohlcv["symbol"] == "510300.SH"].set_index("date").sort_index()
    )
    print(f"  ETF: {etf_c_all.shape} [{time.time() - t0:.0f}s]")

    # Build HS300 proxy
    print("\nBuilding HS300 proxy...")
    hs_p = build_hs300_pit(con)

    # Load industry map (same as v3_final_fixed — use pre-built HS300 industry map)
    print("\nLoading industry map...")
    indf = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
    col = "industry_l1" if "industry_l1" in indf.columns else "industry"
    im_ = {k: v for k, v in zip(indf["symbol"], indf[col], strict=False) if pd.notna(v)}
    all_hs_ever = set()
    for v in hs_p.values():
        all_hs_ever.update(v)
    # Only keep stocks ever in HS300
    im_ = {k: im_[k] for k in all_hs_ever if k in im_}
    i2s = {}
    for s, i in im_.items():
        i2s.setdefault(i, []).append(s)
    print(f"  Industry-mapped HS300 stocks: {len(im_)} / {len(all_hs_ever)}")
    print(f"  {len(i2s)} industries")

    # Load stock data
    all_ss = ", ".join(repr(s) for s in sorted(all_hs_ever))
    print(f"  Loading stock data for {len(all_hs_ever)} HS300 stocks...")
    df = con.execute(
        f"SELECT UPPER(symbol) AS symbol, date, close FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True) WHERE UPPER(symbol) IN ({all_ss}) AND date>='{START}' AND date<='{END}'"
    ).fetchdf()
    st_c = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"  Stock: {st_c.shape} [{time.time() - t0:.1f}s]")
    con.close()

    # Compute RSRS on HS300, aligned to etf_c_all index
    print("\nComputing RSRS on HS300...")
    hs300_idx_dedup = hs300_idx[~hs300_idx.index.duplicated(keep="last")]
    hs300_high = hs300_idx_dedup["high"].reindex(etf_c_all.index)
    hs300_low = hs300_idx_dedup["low"].reindex(etf_c_all.index)
    rsrs_series = compute_rsrs(hs300_high, hs300_low)
    rsrs_valid = rsrs_series.dropna()
    print(f"  RSRS: {len(rsrs_valid)} valid values")
    bear_pct = (rsrs_valid < -RSRS_TH).mean()
    bull_pct = (rsrs_valid > RSRS_TH).mean()
    neutral_pct = ((rsrs_valid >= -RSRS_TH) & (rsrs_valid <= RSRS_TH)).mean()
    print(
        f"  Signals: bearish={bear_pct:.1%} bullish={bull_pct:.1%} neutral={neutral_pct:.1%}"
    )

    # ── Load 北向资金 data ──
    print("\nLoading 北向资金 data...")
    _north_df = None
    try:
        north_parts = []
        base_n = Path("data_cache/market_data/daily/north_money")
        for sub in sorted(base_n.glob("date=*")):
            pq = sub / "data.parquet"
            if pq.exists():
                df_n = pd.read_parquet(pq)
                d = sub.name.split("=")[1]
                if "date" not in df_n.columns or df_n["date"].isna().all():
                    df_n["date"] = pd.Timestamp(d)
                else:
                    df_n["date"] = pd.to_datetime(df_n["date"]).fillna(pd.Timestamp(d))
                north_parts.append(df_n)
        if north_parts:
            north_df_full = pd.concat(north_parts, ignore_index=True)
        else:
            import pyarrow.dataset as ds

            ds_ = ds.dataset(str(base_n), format="parquet", partitioning="hive")
            north_df_full = ds_.to_table().to_pandas()
            north_df_full["date"] = pd.to_datetime(north_df_full["date"])
        north_df_full = north_df_full.sort_values("date").set_index("date")
        north_df_full["total_inflow_yi"] = (
            north_df_full["sh_north_net_inflow"] + north_df_full["sz_north_net_inflow"]
        ) / 1e4
        _north_df = north_df_full.loc[START:END]
        # 3d outflow frequency
        outflow_3d = []
        for t in _north_df.index:
            m = _north_df.index <= t
            recent = _north_df[m].tail(NORTH_DAYS)
            if len(recent) == NORTH_DAYS:
                outflow_3d.append(recent["total_inflow_yi"].sum() < 0)
        print(
            f"  3d outflow freq: {sum(outflow_3d) / len(outflow_3d):.1%} ({sum(outflow_3d)}/{len(outflow_3d)} days)"
        )
    except Exception as e:
        print(f"  WARN: cannot load north money data: {e}")
        _north_df = None

    st_im = st_c[list(im_.keys())] if all(s in st_c.columns for s in im_) else st_c

    # ── Run all strategies ──
    results = []

    def run_and_record(name, **kw):
        r = bt(etf_c_all, st_im, i2s, hs_p, name, **kw)
        pr(r, name)
        sv(name, r)
        results.append((name, r))
        return r

    # v3 baseline (Pure Beta)
    pb_v3 = run_and_record("v3_Pure_Beta", use_a=False)
    # v3 baseline (Beta+Alpha)
    ba_v3 = run_and_record("v3_Beta_Alpha", use_a=True)
    # v4a: v3 + RSRS gate
    v4a = run_and_record("v4a_RSRS", use_a=True, rsrs_series=rsrs_series)
    # v4b: v3 + 北向资金 gate
    v4b = run_and_record("v4b_NorthMoney", use_a=True, north_df=_north_df)
    # v4c: v3 + RSRS + 北向资金
    v4c = run_and_record(
        "v4c_RSRS_North", use_a=True, rsrs_series=rsrs_series, north_df=_north_df
    )
    # v4d: v4c + reversal stock alpha
    v4d = run_and_record(
        "v4d_Reversal",
        use_a=True,
        rsrs_series=rsrs_series,
        north_df=_north_df,
        use_reversal=True,
    )
    # v4e: v4d + top-50 cap filter
    v4e = run_and_record(
        "v4e_Top50",
        use_a=True,
        rsrs_series=rsrs_series,
        north_df=_north_df,
        use_reversal=True,
        use_top50=True,
    )

    # ── Print report ──
    print(f"\n{'=' * 60}")
    print("  v4 IMPROVED STRATEGY COMPARISON")
    print(f"{'=' * 60}")
    summary_table(results)
    print_year_by_year(results)

    # Best Sharpe identification
    best_is = max(results, key=lambda x: x[1]["is"]["sp"])
    best_oos = max(results, key=lambda x: x[1]["oos"]["sp"])
    best_full = max(results, key=lambda x: x[1]["f"]["sp"])
    print(f"\n  Best IS Sharpe: {best_is[0]} ({best_is[1]['is']['sp']:.2f})")
    print(f"  Best OOS Sharpe: {best_oos[0]} ({best_oos[1]['oos']['sp']:.2f})")
    print(f"  Best Full Sharpe: {best_full[0]} ({best_full[1]['f']['sp']:.2f})")

    # ── Save report.md ──
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# v4 Final Improved Strategy Report\n")
    lines.append(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"**Period**: {START} ~ {END}\n")
    lines.append(
        f"**Costs**: COMM={COMM} SLIP_S={SLIP_S} SLIP_E={SLIP_E} STAMP={STAMP}\n"
    )

    lines.append("## Design\n")
    lines.append("### v3 Baseline (from v3_final_fixed)\n")
    lines.append("- 27 ETF pool, 20d momentum×R² score, top-3 monthly rebalance")
    lines.append("- HS300 PIT proxy with rolling constituent reconstruction")
    lines.append("- Industry-mapped stock selection within chosen ETF industry")
    lines.append("- Realistic costs\n")

    lines.append("### v4 Improvements\n")
    lines.append("| Version | RSRS Gate | 北向 Gate | Reversal | Top-50 Cap |")
    lines.append("|---------|-----------|-----------|----------|------------|")
    lines.append("| v3_Pure_Beta | - | - | - | - |")
    lines.append("| v3_Beta_Alpha | - | - | - | - |")
    lines.append("| v4a_RSRS | ✓ | - | - | - |")
    lines.append("| v4b_NorthMoney | - | ✓ | - | - |")
    lines.append("| v4c_RSRS_North | ✓ | ✓ | - | - |")
    lines.append("| v4d_Reversal | ✓ | ✓ | ✓ | - |")
    lines.append("| v4e_Top50 | ✓ | ✓ | ✓ | ✓ |\n")

    lines.append("### Implementation Details\n")
    lines.append(
        "- **RSRS**: N=18, M=600, threshold=±0.7 on HS300. Score < -0.7 → cash (511880.SH)"
    )
    lines.append(
        "- **北向资金**: 3d cumulative net inflow < 0 → reduce stock positions to 50%"
    )
    lines.append(
        "- **Reversal**: `-close.pct_change(5)` percentile-ranked (negative return = higher score)"
    )
    lines.append(
        "- **Top-50**: Only pick stocks among top-50 by circulating market cap (large-cap momentum)"
    )
    lines.append(
        "- **ETF scoring unchanged**: 20d log-return×R², combined with 20d volatility rank\n"
    )

    lines.append("## RSRS Signal Statistics\n")
    lines.append(f"- Bearish (RSRS < -{RSRS_TH}): {bear_pct:.1%}")
    lines.append(f"- Bullish (RSRS > {RSRS_TH}): {bull_pct:.1%}")
    lines.append(f"- Neutral: {neutral_pct:.1%}\n")

    lines.append("## 北向资金 3d Flow Statistics\n")
    if _north_df is not None and outflow_3d:
        lines.append(f"- 3d outflow frequency: {sum(outflow_3d) / len(outflow_3d):.1%}")
    lines.append("\n")

    lines.append("## Summary Metrics\n")
    lines.append("| Strategy | Period | AR | Sharpe | MDD | Calmar | IR vs HS300 |")
    lines.append("|----------|--------|----|--------|-----|--------|-------------|")
    for name, r in results:
        for p, pl in [("is", "IS"), ("oos", "OOS")]:
            m = r[p]
            ir_s = f"{m['ir']:.2f}" if "ir" in m else "N/A"
            lines.append(
                f"| {name} | {pl} | {m['ar']:.2%} | {m['sp']:.2f} | {m['mdd']:.2%} | {m['cl']:.2f} | {ir_s} |"
            )
    lines.append("")

    lines.append("## Year-by-Year Returns\n")
    lines.append(
        "| Strategy | "
        + " | ".join(
            f"{y}" for y in ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
        )
        + " |"
    )
    lines.append("|" + "|".join("---" for _ in range(8)) + "|")
    for name, r in results:
        years = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
        vals = " | ".join(f"{r['f']['yr'].get(y, 0):.1%}" for y in years)
        lines.append(f"| {name} | {vals} |")
    lines.append("")

    lines.append("## Incremental Improvement\n")
    lines.append("| Step | Change | IS Sharpe Δ | OOS Sharpe Δ | Full Sharpe Δ |")
    lines.append("|------|--------|-------------|--------------|---------------|")
    base_is = ba_v3["is"]["sp"]
    base_oos = ba_v3["oos"]["sp"]
    base_full = ba_v3["f"]["sp"]
    for name, r in [
        ("v3_Beta_Alpha (base)", ba_v3),
        ("v4a_RSRS", v4a),
        ("v4b_NorthMoney", v4b),
        ("v4c_RSRS_North", v4c),
        ("v4d_Reversal", v4d),
        ("v4e_Top50", v4e),
    ]:
        d_is = r["is"]["sp"] - base_is
        d_oos = r["oos"]["sp"] - base_oos
        d_full = r["f"]["sp"] - base_full
        lines.append(
            f"| {name} | — | {r['is']['sp']:.2f} ({d_is:+.2f}) | {r['oos']['sp']:.2f} ({d_oos:+.2f}) | {r['f']['sp']:.2f} ({d_full:+.2f}) |"
        )
    lines.append("")

    lines.append("## Conclusion\n")
    best = max(results, key=lambda x: x[1]["f"]["sp"])
    best_name = best[0]
    best_m = best[1]["f"]
    lines.append(
        f"**Best Sharpe (Full Period)**: {best_name} — Sharpe {best_m['sp']:.2f}, AR {best_m['ar']:.2%}, MDD {best_m['mdd']:.2%}, Calmar {best_m['cl']:.2f}\n"
    )
    lines.append("### Key Findings\n")

    # Compare each improvement
    def sharpe_improved(r1, r2, period):
        return r2[period]["sp"] > r1[period]["sp"]

    rsrs_help_is = sharpe_improved(ba_v3, v4a, "is")
    rsrs_help_oos = sharpe_improved(ba_v3, v4a, "oos")
    north_help = sharpe_improved(v4a, v4c, "f")
    rev_help = sharpe_improved(v4c, v4d, "f")
    top50_help = sharpe_improved(v4d, v4e, "f")
    lines.append(
        f"1. **RSRS Gate**: IS {'✓ improved' if rsrs_help_is else '✗ hurt'} ({(v4a['is']['sp'] - ba_v3['is']['sp']):+.2f}), OOS {'✓ improved' if rsrs_help_oos else '✗ hurt'} ({(v4a['oos']['sp'] - ba_v3['oos']['sp']):+.2f})"
    )
    lines.append(
        f"2. **北向资金 Gate**: Combined RSRS+北向 {'✓ better' if north_help else '✗ worse'} than RSRS alone"
    )
    lines.append(
        f"3. **Reversal Factor**: {'✓ Improved' if rev_help else '✗ Hurt'} Sharpe vs momentum-based stock selection"
    )
    lines.append(
        f"4. **Top-50 Cap Filter**: {'✓ Improved' if top50_help else '✗ Hurt'} Sharpe vs full universe"
    )
    lines.append(
        "\n**Final Recommendation**: Use the best configuration identified above with appropriate IS/OOS split validation.\n"
    )

    lines.append("## Raw Results\n")
    for name, r in results:
        lines.append(f"### {name}\n")
        for p, pl in [("f", "Full"), ("is", "IS"), ("oos", "OOS")]:
            m = r[p]
            lines.append(
                f"- **{pl}**: AR={m['ar']:.2%}, SP={m['sp']:.2f}, MDD={m['mdd']:.2%}, Calmar={m['cl']:.2f}, IR={m.get('ir', 'N/A')}"
            )
        lines.append("")

    report = "\n".join(lines)
    report_path = OUT / "report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\n  Report saved: {report_path}")

    print(f"\n  Total time: {time.time() - t0:.0f}s")
    print(f"  Output: {OUT}")
