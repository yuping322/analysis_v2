#!/usr/bin/env python3
"""
S2+S1 隔日打板 — 最终可信回测.

修正:
1. 正确组合复利: capital*=1+invest_ratio*avg_stock_ret
2. Sharpe=annual_ret/(daily_ret.std()*sqrt(252))
3. 可买度约束: ft>=1330(午后封板,能买到)
4. 资金体量: 100w起,每只最低5w
5. 成本: 0.26%往返
6. S1择时: none/bullish/bullish_neutral

输出: data_cache/temp/research/s2_backtest_final_{ts}/
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.chdir(str(p := Path("/Users/fengzhi/Downloads/git2/analysis_v2")))
sys.path.insert(0, str(p))

DD = p / "data_cache/market_data/daily/stock_daily"
LP = p / "data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet"
OB = p / "data_cache/temp/research"

CST = 0.0026
IC = 1_000_000
MP = 50_000


def sq(row):
    fd = float(row["fd_amount"]) if pd.notna(row["fd_amount"]) else 0
    fmv = float(row["float_mv"]) if pd.notna(row["float_mv"]) else float("nan")
    ft = row.get("first_time")
    ot = row.get("open_times", 0)
    if fmv <= 0 or fd <= 0:
        return 0.0
    r = fd / fmv
    if ft is not None and not pd.isna(ft):
        try:
            s = str(int(ft)).zfill(6)
            hh, mm = int(s[:2]), int(s[2:4])
            if hh < 9 or hh > 15 or mm > 59:
                ts = 1.0 if hh == 0 and mm == 0 else 0.5
            else:
                ts = max(0, 1 - max(0, (hh - 9) * 60 + mm - 30) / 240)
        except:
            ts = 0.5
    else:
        ts = 0.5
    os = max(0, 1 - min(ot, 1) / 3) if not pd.isna(ot) else 0.8
    return float(r * ts * os)


def load():
    con = duckdb.connect()
    df = con.sql(
        f"SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d,ts_code,fd_amount,float_mv,first_time,open_times FROM'{LP}'"
    ).fetchdf()
    df["d"] = pd.to_datetime(df["d"])
    df["sq"] = df.apply(sq, axis=1)
    df["code"] = df["ts_code"].str.extract(r"^(\d+)")[0]
    df["ft"] = (
        df["first_time"]
        .apply(lambda x: int(str(int(x)).zfill(6)[:4]) if not pd.isna(x) else None)
        .astype("Int64")
    )
    sd = con.sql(
        f"SELECT symbol,date::DATE as d,close,open FROM read_parquet('{DD}/*/data_*.parquet',union_by_name=true,hive_partitioning=true)"
    ).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret"] = sd["open_next"] / sd["close"] - 1
    con.close()
    m = df.merge(
        sd[["code", "d", "open_next", "close", "ret"]], on=["code", "d"], how="inner"
    )
    m = m[m["ret"].between(-0.21, 0.21)].dropna(subset=["ft"])
    m["ft"] = m["ft"].astype(int)
    return m


def s1s(df):
    d = df.groupby("d")["ret"].mean().sort_values()
    h = d.quantile(2 / 3)
    l = d.quantile(1 / 3)
    s = pd.Series("neutral", index=d.index)
    s[d >= h] = "bullish"
    s[d <= l] = "bearish"
    return s


def bt(df, s1, lb, buyable=True, ftm=1330, srt="fd_amount", k=3, ir=0.30, sf="none"):
    p = df[df["ft"] >= ftm].copy() if buyable else df.copy()
    cap = IC
    dr = []
    hld = []
    sr = []
    for d, g in p.groupby("d", sort=True):
        if len(g) < 10:
            continue
        if sf != "none":
            d_ = s1.get(d)
            if sf == "bullish" and d_ != "bullish":
                continue
            if sf == "bullish_neutral" and d_ not in ("bullish", "neutral"):
                continue
        g = g.sort_values(srt, ascending=False)
        if buyable:
            kk = min(k, len(g))
            t = g.head(kk)
        else:
            kk = max(1, len(g) // 5)
            t = g.head(kk)
        if cap * ir / kk < MP:
            dr.append(0)
            hld.append(0)
            sr.append(0)
            continue
        ar = t["ret"].mean() - CST
        pr = ir * ar
        cap *= 1 + pr
        dr.append(pr)
        hld.append(kk)
        sr.append(ar)
    if len(dr) < 30:
        return None
    r = np.array(dr)
    nd = len(r)
    tr = cap / IC - 1
    yr = nd / 252
    art = (1 + tr) ** (1 / yr) - 1 if yr > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = art / v if v > 0 else 0
    cum = np.cumprod(1 + r)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = art / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())
    srt = np.sort(r)
    t5 = float(srt[int(len(r) * 0.95) :].sum() / r.sum()) if r.sum() > 0 else 0
    st = 0
    lo = 0
    for x in r:
        if x < 0:
            st += 1
            lo = max(lo, st)
        else:
            st = 0
    return {
        "lb": lb,
        "tr": tr,
        "art": art,
        "v": v,
        "sh": sh,
        "cm": cm,
        "mdd": mdd,
        "wr": wr,
        "nd": nd,
        "nact": int((np.abs(r) > 1e-9).sum()),
        "hld": float(np.mean(hld)),
        "adr": float(r.mean()),
        "asr": float(np.mean(sr)),
        "fc": float(cap),
        "ml": float(r.min()),
        "mg": float(r.max()),
        "ll": lo,
        "t5": t5,
        "cfg": {"by": buyable, "ftm": ftm, "srt": srt, "k": k, "ir": ir, "sf": sf},
    }


def main():
    t0 = time.time()
    df = load()
    s1 = s1s(df)
    print(
        f"L:{len(df)} D:{df['d'].nunique()} S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )
    CFG = []
    # A:原始S2 - 3种S1
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {"lb": f"A_S2_{sf}", "buyable": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 0.10, "sf": sf}
        )
    # B:真实可买 ft1330 - 3种S1
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "lb": f"B_R_{sf}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": 3,
                "ir": 0.30,
                "sf": sf,
            }
        )
    for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
            }
        )
    for k, ir in [(1, 0.15), (3, 0.30), (5, 0.40)]:
        CFG.append(
            {
                "lb": f"C_ft1400_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ftm": 1400,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
            }
        )
    res = [r for r in (bt(df, s1, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])
    print(f"\n{'=' * 130}\n  S2+S1 最终回测\n{'=' * 130}")
    print(
        f"  {'Label':<28} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'单只%':>7} {'100万→':>8} {'连跌':>4}"
    )
    print(f"  {'-' * 105}")
    for r in res:
        ir = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<28} {r['art'] * 100:>5.1f}% {r['sh']:>6.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {ir * 100:>2.0f}% {r['adr'] * 100:>7.3f}% {r['asr'] * 100:>6.2f}% {r['fc'] / 1e4:>7.0f}万 {r['ll']:>3}"
        )
    for r in res[:3]:
        print(
            f"\n[{r['lb']}] TR={r['tr'] * 100:.1f}% AR={r['art'] * 100:.1f}% SH={r['sh']:.2f} MDD={r['mdd'] * 100:.1f}% WR={r['wr'] * 100:.0f}% LL={r['ll']}d T5={r['t5'] * 100:.0f}%"
        )
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_final_{ts}_{uid}"
    out.mkdir(parents=True)
    jmeta = {
        "n": len(df),
        "nd": int(df["d"].nunique()),
        "r": [str(df["d"].min().date()), str(df["d"].max().date())],
        "cst": CST,
        "ic": IC,
        "mp": MP,
        "s1": {
            "b": int((s1 == "bullish").sum()),
            "n": int((s1 == "neutral").sum()),
            "be": int((s1 == "bearish").sum()),
        },
        "es": round(time.time() - t0, 1),
    }
    j = {"meta": jmeta, "results": res}
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))
    md = [
        f"# S2+S1 最终回测 ({ts})",
        "",
        f"数据: {len(df)}行 {df['d'].nunique()}天 {df['d'].min().date()}~{df['d'].max().date()}",
        f"S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b 成本:{CST:.2%} 起始:{IC / 1e4:.0f}w",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 单只% | 100万→ | 连跌 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        md.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {r['cfg']['ir'] * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['asr'] * 100:.2f}% | {r['fc'] / 1e4:.0f}万 | {r['ll']} |"
        )
    md.append(f"\n{len(res)}配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "cmd": "backtest_sentiment_final.py",
                "d": round(time.time() - t0, 1),
                "n": len(res),
            }
        )
    )
    print(f"\n{out}", file=sys.stderr)


if __name__ == "__main__":
    main()
