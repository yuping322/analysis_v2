#!/usr/bin/env python3
"""S2+S1 v5 final — all fixes combined."""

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
os.chdir(str(Path("/Users/fengzhi/Downloads/git2/analysis_v2")))

DD = Path("data_cache/market_data/daily/stock_daily")
LP = Path("data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet")
OB = Path("data_cache/temp/research")

CST = 0.003 + 0.0003 + 0.0003 + 0.001
IC = 1e6
MP = 5e4
BUY_GAP = 0.07


def sq(rw):
    fd = float(rw["fd_amount"]) if pd.notna(rw["fd_amount"]) else 0
    fm = float(rw["float_mv"]) if pd.notna(rw["float_mv"]) else float("nan")
    ft = rw.get("first_time")
    ot = rw.get("open_times", 0)
    if fm <= 0 or fd <= 0:
        return 0.0
    R = fd / fm
    if ft is not None and not pd.isna(ft):
        try:
            s = str(int(ft)).zfill(6)
            h, m = int(s[:2]), int(s[2:4])
            if h < 9 or h > 15 or m > 59:
                ts = 1.0 if h == 0 and m == 0 else 0.5
            else:
                ts = max(0, 1 - max(0, (h - 9) * 60 + m - 30) / 240)
        except:
            ts = 0.5
    else:
        ts = 0.5
    os_ = max(0, 1 - min(ot, 1) / 3) if not pd.isna(ot) else 0.8
    return float(R * ts * os_)


def ld():
    c = duckdb.connect()
    d = c.sql(
        f"SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d,ts_code,fd_amount,float_mv,first_time,open_times FROM'{LP}'"
    ).fetchdf()
    d["d"] = pd.to_datetime(d["d"])
    d["sq"] = d.apply(sq, axis=1)
    d["code"] = d["ts_code"].str.extract(r"^(\d+)")[0]
    d["ft"] = (
        d["first_time"]
        .apply(lambda x: int(str(int(x)).zfill(6)[:4]) if not pd.isna(x) else None)
        .astype("Int64")
    )
    s = c.sql(
        f"SELECT symbol,date::DATE as d,close,open FROM read_parquet('{DD}/*/data_*.parquet',union_by_name=true,hive_partitioning=true)"
    ).fetchdf()
    s["d"] = pd.to_datetime(s["d"])
    s["code"] = s["symbol"].str.extract(r"^(\d+)")[0]
    s = s.sort_values(["code", "d"]).reset_index(drop=True)
    s["oo"] = s.groupby("code")["open"].shift(-1)
    s["rr"] = s["oo"] / s["close"] - 1
    c.close()
    m = d.merge(s[["code", "d", "oo", "close", "rr"]], on=["code", "d"], how="inner")
    m = m[m["rr"].between(-0.21, 0.21)].dropna(subset=["ft"])
    m["ft"] = m["ft"].astype(int)
    return m[m["rr"] < BUY_GAP].copy()


def s1s(df):
    g = df.groupby("d")["rr"].mean().sort_values()
    h = g.quantile(2 / 3)
    l = g.quantile(1 / 3)
    s = pd.Series("n", index=g.index)
    s[g >= h] = "b"
    s[g <= l] = "b_"
    return s


def bt(df, s1, lb, buyable=True, ftm=1330, srt="fd_amount", k=3, ir=0.3, sf="n"):
    p = df[df["ft"] >= ftm].copy() if buyable else df.copy()
    cap = IC
    DR = []
    for dy, g in p.groupby("d", sort=True):
        if len(g) < 10:
            continue
        if sf != "n":
            x = s1.get(dy)
            if sf == "b" and x != "b":
                continue
            if sf == "bn" and x not in ("b", "n"):
                continue
        g = g.sort_values(srt, ascending=False)
        kk = min(k, len(g)) if buyable else max(1, len(g) // 5)
        t = g.head(kk)
        if cap * ir / kk < MP:
            DR.append(0)
            continue
        ar = t["rr"].mean() - CST
        pr = ir * ar
        cap *= 1 + pr
        DR.append(pr)
    if len(DR) < 60:
        return None
    R = np.array(DR)
    nd = len(R)
    tr = cap / IC - 1
    art = (1 + tr) ** (252 / nd) - 1
    sh = R.mean() / R.std() * np.sqrt(252) if R.std() > 0 else 0
    cum = np.cumprod(1 + R)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    wr = float((R > 0).mean())
    st = lo = 0
    for x in R:
        if x < 0:
            st += 1
            lo = max(lo, st)
        else:
            st = 0
    return {
        "lb": lb,
        "tr": tr,
        "art": art,
        "sh": sh,
        "mdd": mdd,
        "wr": wr,
        "nd": nd,
        "adr": float(R.mean()),
        "fc": float(cap),
        "ll": lo,
        "cfg": {"by": buyable, "ft": ftm, "sr": srt, "k": k, "ir": ir, "sf": sf},
    }


def main():
    t0 = time.time()
    d = ld()
    s = s1s(d)
    nd = d["d"].nunique()
    print(
        f"D:{len(d)} dt:{nd} S1:{(s == 'b').sum()}b {(s == 'n').sum()}n {(s == 'b_').sum()}b",
        file=sys.stderr,
    )
    CFG = []
    for sf in ["n", "b", "bn"]:
        CFG.append(
            {"lb": f"A_{sf}", "buyable": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 0.5, "sf": sf}
        )
        CFG.append(
            {
                "lb": f"B_{sf}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": 3,
                "ir": 0.3,
                "sf": sf,
            }
        )
    for k, ir in [(1, 0.2), (5, 0.4), (8, 0.5), (3, 1)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "n",
            }
        )
    for k, ir in [(1, 0.2), (3, 0.3)]:
        CFG.append(
            {
                "lb": f"C_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ftm": 1400,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "n",
            }
        )
    res = [r for r in (bt(d, s, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])
    print(
        f"\n{'=' * 130}\n  S2+S1 v5 (按Sharpe) 成本{CST * 100:.2f}% 一字板gap<{BUY_GAP:.0%} 全修正\n{'=' * 130}"
    )
    for r in res:
        i2 = r["cfg"]["ir"]
        ok = "✅" if r["sh"] < 3 else ("⚠️" if r["sh"] < 6 else "❌")
        print(
            f"  {ok} {r['lb']:<18} {r['art'] * 100:>5.1f}% {r['sh']:>6.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {i2 * 100:>2.0f}% {r['adr'] * 100:>6.3f}% {r['tr'] * 100:>6.1f}% {r['nd']:>4} {r['ll']:>3}"
        )
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v5_{ts}_{uid}"
    out.mkdir()
    md = [
        f"# S2+S1 v5 最终 ({ts})",
        "",
        f"数据:{len(d)}行 {nd}天 成本{CST * 100:.2f}% 一字板gap<{BUY_GAP:.0%} ✅<3可信 >3偏高",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 总收益% | 天数 | 连跌 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        i2 = r["cfg"]["ir"]
        md.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {i2 * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['tr'] * 100:.1f}% | {r['nd']} | {r['ll']} |"
        )
    md.append(f"\n{len(res)}配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))
    (out / "result.json").write_text(
        json.dumps(
            {
                "meta": {
                    "n": len(d),
                    "nd": nd,
                    "cst": CST,
                    "ic": IC,
                    "mp": MP,
                    "s1": {
                        "b": int((s == "b").sum()),
                        "n": int((s == "n").sum()),
                        "be": int((s == "b_").sum()),
                    },
                },
                "results": res,
            },
            indent=2,
            default=str,
        )
    )
    print(f"→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
