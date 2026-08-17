#!/usr/bin/env python3
"""样本外验证: Train 2022-2023, Test 2024-2026. 推荐策略是否 collapse?"""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

TRAIN = ("2022-01-01", "2023-12-31")
TEST = ("2024-01-01", "2026-06-30")
COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0005
STAMP = 0.0005
ETF_COST = COMM * 2 + SLIP_E * 2
STOCK_COST = COMM * 2 + SLIP_S * 2 + STAMP
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/oot_beta_alpha_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

ETF_CODES = {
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
ETF2IND = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}
FIXED_INCOME = {"511010.SH", "511220.SH", "511880.SH"}

BETA_CONFIGS = OrderedDict(
    [
        ("v3_simple", OrderedDict([("risk_mom20", 1.0)])),
        (
            "risk_mom_dom",
            OrderedDict(
                [("risk_mom20", 0.50), ("rel_strength", 0.25), ("r2_20d", 0.25)]
            ),
        ),
        (
            "trend_boosted",
            OrderedDict(
                [
                    ("mom20", 0.35),
                    ("rel_strength", 0.20),
                    ("r2_20d", 0.25),
                    ("lowvol_20d", 0.20),
                ]
            ),
        ),
        ("r2_20d_alone", OrderedDict([("r2_20d", 1.0)])),
    ]
)


# ── Factor Functions ──
def _risk_mom(arr):
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def _r2(arr):
    if len(arr) < 5:
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        return 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    except:
        return np.nan


def _rsi(arr):
    if len(arr) < 15:
        return np.nan
    d = np.diff(arr)
    g = np.maximum(d, 0)
    l = -np.minimum(d, 0)
    ag = np.mean(g[-14:])
    al = np.mean(l[-14:])
    return 100.0 - 100.0 / (1.0 + ag / al) if al > 0 else 100.0


def compute_beta_scores(close, volume, config, hs300_close=None):
    result = {}
    for f, w in config.items():
        if w == 0:
            continue
        if f == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif f == "mom20":
            fv = (close / close.shift(20) - 1).clip(-1, 10)
        elif f == "mom60":
            fv = (close / close.shift(60) - 1).clip(-1, 10)
        elif f == "mom10":
            fv = (close / close.shift(10) - 1).clip(-1, 10)
        elif f == "lowvol_20d":
            fv = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
        elif f == "lowvol_60d":
            fv = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
        elif f == "r2_20d":
            fv = close.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif f == "volume_20d":
            if volume is None:
                continue
            fv = volume.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif f == "rsi_14":
            fv = (close.rolling(20, min_periods=16).apply(_rsi, raw=True) - 50) / 50
        elif f == "rel_strength":
            if hs300_close is None:
                continue
            fv = (close / close.shift(20) - 1).sub(
                hs300_close / hs300_close.shift(20) - 1, axis=0
            )
        else:
            continue
        if f in ("lowvol_20d", "lowvol_60d"):
            result[f] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[f] = fv.rank(axis=1, pct=True).fillna(0)
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for f, w in config.items():
        if f in result:
            score += result[f] * w
    return score


def compute_alpha_scores(close, valuation, config):
    result = {}
    for f, w in config.items():
        if w == 0:
            continue
        if f == "quality":
            vs = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            nc = 0
            if valuation and "pe_ratio" in valuation:
                vs += (
                    1.0 / (valuation["pe_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.4
                nc += 0.4
            if valuation and "dv_ratio" in valuation:
                vs += (
                    valuation["dv_ratio"].fillna(0).rank(axis=1, pct=True).fillna(0)
                    * 0.3
                )
                nc += 0.3
            if valuation and "peg_ratio" in valuation:
                vs += (
                    1.0 / (valuation["peg_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.3
                nc += 0.3
            result[f] = vs / max(nc, 0.01)
        elif f == "value_multi":
            vs = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            nc = 0
            if valuation:
                for col, wt in [
                    ("pb_ratio", 0.35),
                    ("pe_ratio", 0.35),
                    ("ps_ratio", 0.30),
                ]:
                    if col in valuation:
                        vs += (
                            1.0 / (valuation[col].replace(0, np.nan).abs() + 1e-10)
                        ).rank(axis=1, pct=True).fillna(0) * wt
                        nc += wt
            result[f] = vs / max(nc, 0.01)
        elif f == "turnover_mom":
            if valuation and "turnover_ratio" in valuation:
                result[f] = (
                    valuation["turnover_ratio"] / valuation["turnover_ratio"].shift(20)
                    - 1
                ).clip(-5, 10)
            else:
                continue
        elif f == "short_rev_5d":
            result[f] = -(close / close.shift(5) - 1)
        elif f == "size":
            if valuation and "market_cap" in valuation:
                result[f] = 1.0 / (
                    valuation["market_cap"].abs().replace(0, np.nan) + 1e-10
                )
            else:
                continue
        elif f == "mom20":
            result[f] = (close / close.shift(20) - 1).clip(-1, 10)
        elif f == "lowvol_20d":
            result[f] = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
        elif f == "lowvol_60d":
            result[f] = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
        else:
            continue
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for f, w in config.items():
        if f in result:
            fv = result[f]
            if f in ("lowvol_20d", "lowvol_60d"):
                score += (1 - fv.rank(axis=1, pct=True, ascending=True).fillna(0)) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score


def run_beta(ec, bs):
    d = ec.index.tolist()
    nav = pd.Series(1.0, index=d)
    rb = set(pd.date_range(d[0], d[-1], freq="ME").intersection(d))
    pos = []
    for i, t in enumerate(d):
        if i == 0:
            continue
        y = d[i - 1]
        if pos:
            dr = 0.0
            for it, w in pos:
                if t in ec.index and y in ec.index:
                    pr = ec.loc[t, it] / ec.loc[y, it] - 1
                    dr += w * pr if np.isfinite(pr) else 0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if t in rb:
            top = (
                bs.loc[y]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            if top:
                if pos:
                    nav.iloc[i] *= 1 - ETF_COST
                pos = [(e, 1 / len(top)) for e in top]
    return nav


def run_alpha(sc, pl, als, tn=BROAD_TOP_N):
    d = sc.index.tolist()
    nav = pd.Series(1.0, index=d)
    rb = set(pd.date_range(d[0], d[-1], freq="ME").intersection(d))
    pos = []
    for i, t in enumerate(d):
        if i == 0:
            continue
        y = d[i - 1]
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in sc.columns and t in sc.index and y in sc.index:
                    try:
                        pr = sc.loc[t, it] / sc.loc[y, it] - 1
                        dr += w * pr if np.isfinite(pr) else 0
                    except:
                        pass
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if t in rb:
            hs300 = get_pit_stocks(y, pl, set(sc.columns))
            valid = sorted(hs300 & set(sc.columns) & set(als.columns))
            if len(valid) >= 5:
                ts = als.loc[y, valid].dropna()
                if len(ts) > 0:
                    top = ts.sort_values(ascending=False).head(tn).index.tolist()
                    if pos:
                        nav.iloc[i] *= 1 - STOCK_COST
                    pos = [(s, 1 / len(top)) for s in top]
                else:
                    pos = []
            else:
                pos = []
    return nav


def run_ba(ec, sc, pl, bs, als):
    d = ec.index.tolist()
    nav = pd.Series(1.0, index=d)
    rb = set(pd.date_range(d[0], d[-1], freq="ME").intersection(d))
    pos = []
    for i, t in enumerate(d):
        if i == 0:
            continue
        y = d[i - 1]
        if pos:
            dr = 0.0
            for it, w in pos:
                if it in ec.columns:
                    if t in ec.index and y in ec.index:
                        pr = ec.loc[t, it] / ec.loc[y, it] - 1
                        dr += w * pr if np.isfinite(pr) else 0
                elif it in sc.columns:
                    try:
                        pr = sc.loc[t, it] / sc.loc[y, it] - 1
                        dr += w * pr if np.isfinite(pr) else 0
                    except:
                        pass
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if t in rb:
            etf_scores = bs.loc[y].dropna()
            top_etfs = (
                etf_scores.sort_values(ascending=False).head(BETA_TOP_N).index.tolist()
            )
            new_pos = []
            is_stock = False
            for e in top_etfs:
                ew = 1.0 / len(top_etfs)
                sec = ETF2IND.get(e, [])
                if isinstance(sec, str):
                    sec = [sec]
                if e in BROAD_ETFS or e in FIXED_INCOME or e not in ETF2IND:
                    new_pos.append((e, ew))
                else:
                    hs300 = get_pit_stocks(y, pl, set(sc.columns))
                    valid = sorted(hs300 & set(sc.columns) & set(als.columns))
                    if len(valid) >= 5:
                        ts = als.loc[y, valid].dropna()
                        if len(ts) > 0:
                            top = (
                                ts.sort_values(ascending=False)
                                .head(ALPHA_TOP_N)
                                .index.tolist()
                            )
                            sw = ew / len(top)
                            for s in top:
                                new_pos.append((s, sw))
                            is_stock = True
                        else:
                            new_pos.append((e, ew))
                    else:
                        new_pos.append((e, ew))
            if new_pos:
                cost = STOCK_COST if is_stock else ETF_COST
                if pos:
                    nav.iloc[i] *= 1 - cost
                pos = new_pos
    return nav


def build_pit_lookup(pit_df):
    lu = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        lu[dt] = set(pit_df[pit_df["trade_date"] == dt]["symbol"].str.upper().tolist())
    return lu


def get_pit_stocks(dt, lu, cols):
    if lu is None:
        return cols
    dt = pd.Timestamp(dt)
    avail = sorted(k for k in lu if k <= dt)
    return lu[avail[-1]] & cols if avail else cols


def metrics(nav, bench=None):
    if len(nav) < 5:
        return {}
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {}
    ar = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    av = rets.std() * np.sqrt(250)
    sp = ar / av if av > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    mdd = dd.min()
    cm = ar / abs(mdd) if mdd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    mw = float((monthly > 0).mean())
    r = {
        "ann_ret": round(ar, 4),
        "ann_vol": round(av, 4),
        "sharpe": round(sp, 4),
        "max_dd": round(mdd, 4),
        "calmar": round(cm, 4),
        "monthly_win": round(mw, 4),
    }
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = rets.index.intersection(br.index)
        ex = rets.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(br)) - 1
        r["ir"] = round(ir, 4)
        r["bench_ann"] = round(ba, 4)
    yr = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            yr[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    r["year_ret"] = yr
    return r


def slice_panel(p, ps, pe):
    return p.loc[ps:pe]


def main():
    print("=" * 70)
    print("样本外验证 OOT — Train 2022-2023 → Test 2024-2026")
    print("=" * 70)

    print("\n[1/4] Loading data...")
    cs = ", ".join(repr(c) for c in ETF_CODES)
    df = (
        C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True)
        WHERE etf_code IN ({cs}) AND date>='{TRAIN[0]}' AND date<='{TEST[1]}'
    """)
        .fetchdf()
        .drop_duplicates(["date", "symbol"])
    )
    ec = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    ev = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    hsc = ec.get("510300.SH")
    print(f"  ETF data: {ec.shape}, HS300 dates: {len(hsc)}")

    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    pl = build_pit_lookup(pit_df)
    hs300_syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
    print(f"  PIT: {len(pl)} snapshots, {len(hs300_syms)} stocks")

    ss = ", ".join(repr(s.upper()) for s in hs300_syms)
    sdf = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{TRAIN[0]}' AND date<='{TEST[1]}'
    """).fetchdf()
    sc = (
        sdf.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    print(f"  Stocks: {sc.shape}")

    vdf = C.execute(f"""SELECT UPPER(symbol) AS symbol, date,
        pb_ratio,pe_ratio,ps_ratio,pcf_ratio,peg_ratio,dv_ratio,turnover_ratio,market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{TRAIN[0]}' AND date<='{TEST[1]}'
    """).fetchdf()
    sv = {}
    for col in [
        "pb_ratio",
        "pe_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "dv_ratio",
        "turnover_ratio",
        "market_cap",
    ]:
        sv[col] = (
            vdf.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
    print(f"  Valuation: {len(sv)} panels")

    print("[2/4] Computing factor scores...")
    beta_scores = {}
    for bname, bconfig in BETA_CONFIGS.items():
        bs = compute_beta_scores(ec, ev, bconfig, hsc)
        beta_scores[bname] = bs
        print(f"  Beta {bname:16s}: {bs.shape}")
    alpha_config = {
        "quality": 0.25,
        "value_multi": 0.20,
        "turnover_mom": 0.15,
        "mom20": 0.15,
        "short_rev_5d": 0.10,
        "lowvol_20d": 0.10,
        "size": 0.05,
    }
    als = compute_alpha_scores(sc, sv, alpha_config)
    print(f"  Alpha: {als.shape}")

    ts, te = TRAIN
    vs, ve = TEST
    all_results = {}
    print("[3/4] Running backtests...")
    strategies = (
        [f"B_{k}" for k in BETA_CONFIGS]
        + ["PureAlpha"]
        + [f"BA_{k}" for k in BETA_CONFIGS]
    )
    for label in strategies:
        print(f"  {label:24s} ...", end=" ", flush=True)
        if label.startswith("B_"):
            bname = label[2:]
            nav = run_beta(
                slice_panel(ec, ts, te), slice_panel(beta_scores[bname], ts, te)
            )
            all_results[f"IS_{label}"] = metrics(nav, slice_panel(hsc, ts, te))
            nav = run_beta(
                slice_panel(ec, vs, ve), slice_panel(beta_scores[bname], vs, ve)
            )
            all_results[f"OOS_{label}"] = metrics(nav, slice_panel(hsc, vs, ve))
        elif label == "PureAlpha":
            nav = run_alpha(
                slice_panel(sc, ts, te), pl, slice_panel(als, ts, te), BROAD_TOP_N
            )
            all_results[f"IS_{label}"] = metrics(nav, slice_panel(hsc, ts, te))
            nav = run_alpha(
                slice_panel(sc, vs, ve), pl, slice_panel(als, vs, ve), BROAD_TOP_N
            )
            all_results[f"OOS_{label}"] = metrics(nav, slice_panel(hsc, vs, ve))
        elif label.startswith("BA_"):
            bname = label[3:]
            nav = run_ba(
                slice_panel(ec, ts, te),
                slice_panel(sc, ts, te),
                pl,
                slice_panel(beta_scores[bname], ts, te),
                slice_panel(als, ts, te),
            )
            all_results[f"IS_{label}"] = metrics(nav, slice_panel(hsc, ts, te))
            nav = run_ba(
                slice_panel(ec, vs, ve),
                slice_panel(sc, vs, ve),
                pl,
                slice_panel(beta_scores[bname], vs, ve),
                slice_panel(als, vs, ve),
            )
            all_results[f"OOS_{label}"] = metrics(nav, slice_panel(hsc, vs, ve))
        print(
            f"IS={all_results[f'IS_{label}'].get('sharpe', 0):+.3f} OOS={all_results[f'OOS_{label}'].get('sharpe', 0):+.3f}"
        )

    bmm = metrics(slice_panel(hsc, vs, ve) / slice_panel(hsc, vs, ve).iloc[0])
    print(
        f"\n  HS300(test): AnnRet={bmm.get('ann_ret', 0) * 100:+5.1f}% Sharpe={bmm.get('sharpe', 0):+.3f}"
    )

    print("[4/4] Report...")
    print("\n" + "=" * 110)
    print("样本外验证 — IS(2022-2023) → OOS(2024-2026)")
    print("=" * 110)
    print(
        f"{'Strategy':<26} {'IS Shp':>8} {'IS Ann%':>8} {'OOS Shp':>8} {'OOS Ann%':>9} {'OOS DD':>8} {'Calmar':>8} {'IR':>7} {'Decay':>7}"
    )
    print("-" * 93)
    for label in strategies:
        isk = f"IS_{label}"
        oosk = f"OOS_{label}"
        if isk in all_results and oosk in all_results:
            ism = all_results[isk]
            oosm = all_results[oosk]
            decay = oosm.get("sharpe", 0) - ism.get("sharpe", 0)
            print(
                f"{label:<26} {ism.get('sharpe', 0):>+7.3f}  {ism.get('ann_ret', 0) * 100:>+6.1f}%  "
                f"{oosm.get('sharpe', 0):>+7.3f}  {oosm.get('ann_ret', 0) * 100:>+6.1f}%  "
                f"{oosm.get('max_dd', 0):>7.3f}  {oosm.get('calmar', 0):>7.3f}  {oosm.get('ir', 0):>+6.3f}  {decay:>+6.3f}"
            )

    years_list = [2024, 2025, 2026]
    print(f"\n{'─' * 110}")
    hdr = f"{'Strategy':<26}"
    for y in years_list:
        hdr += f" {y!s:>8}"
    print(f"{'OOS 逐年收益':^110}")
    print(hdr)
    print("-" * len(hdr))
    for label in strategies:
        oosk = f"OOS_{label}"
        if oosk not in all_results:
            continue
        yr = all_results[oosk].get("year_ret", {})
        row = f"{label:<26}"
        for y in years_list:
            row += (
                f" {yr.get(str(y), 0) * 100:>+7.1f}%"
                if str(y) in yr
                else f" {'N/A':>8}"
            )
        print(row)

    print(f"\n{'=' * 110}")
    print("结论")
    print(f"{'=' * 110}")
    for label in strategies:
        oosk = f"OOS_{label}"
        if oosk not in all_results:
            continue
        m = all_results[oosk]
        sp = m.get("sharpe", 0)
        if sp > 0.5:
            s = "✅ 有效"
        elif sp > 0:
            s = "⚠️ 勉强"
        else:
            s = "❌ 失效"
        print(
            f"  {s} {label:<24} OOS Sharpe={sp:+.3f}, AnnRet={m.get('ann_ret', 0) * 100:+5.1f}%, DD={m.get('max_dd', 0):.3f}"
        )

    print(f"\n{'=' * 60}")
    print(f"Total: {time.time() - t0:.0f}s | Saved: {OUT}")
    result_data = {
        "config": {
            "train": "→".join(TRAIN),
            "test": "→".join(TEST),
            "cost_bps": {"etf": ETF_COST * 10000, "stock": STOCK_COST * 10000},
            "beta_configs": {k: list(v.keys()) for k, v in BETA_CONFIGS.items()},
        },
        "benchmark_test": bmm,
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)
    print("Done.")


if __name__ == "__main__":
    main()
