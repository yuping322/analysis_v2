#!/usr/bin/env python3
"""S2+S1 最终可信回测 v6 — 全修复."""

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

CST = 0.0043
IC = 1e6
MP = 5e4  # 成本0.43% 起始100w 单只最低5w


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
    df = c.sql(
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
    s = c.sql(
        f"SELECT symbol,date::DATE as d,close,open FROM read_parquet('{DD}/*/data_*.parquet',union_by_name=true,hive_partitioning=true)"
    ).fetchdf()
    s["d"] = pd.to_datetime(s["d"])
    s["code"] = s["symbol"].str.extract(r"^(\d+)")[0]
    s = s.sort_values(["code", "d"]).reset_index(drop=True)
    s["o"] = s.groupby("code")["open"].shift(-1)
    s["r"] = s["o"] / s["close"] - 1
    c.close()
    m = df.merge(s[["code", "d", "o", "close", "r"]], on=["code", "d"], how="inner")
    m = m[m["r"].between(-0.21, 0.21)].dropna(subset=["ft"])
    m["ft"] = m["ft"].astype(int)
    return m[m["r"] < 0.07].copy()  # 一字板过滤


def s1s(d):
    x = d.groupby("d")["r"].mean().sort_values()
    h = x.quantile(2 / 3)
    l = x.quantile(1 / 3)
    s = pd.Series("n", index=x.index)
    s[x >= h] = "b"
    s[x <= l] = "b_"
    return s


def bt(d, s1, lb, buyable=True, ftm=1330, srt="fd_amount", k=3, ir=0.3, sf="n", ic=IC):
    p = d[d["ft"] >= ftm].copy() if buyable else d.copy()
    cap = ic
    dr = []
    nskp = 0
    for day, g in p.groupby("d", sort=True):
        if len(g) < 10:
            continue
        if sf != "n":
            x = s1.get(day)
            if sf == "b" and x != "b":
                nskp += 1
                continue
            if sf == "bn" and x not in ("b", "n"):
                nskp += 1
                continue
        g = g.sort_values(srt, ascending=False)
        if buyable:
            kk = min(k, len(g))
            t = g.head(kk)
        else:
            # A_S2: Q5前20%, 但资金不够时降K只
            kk = max(1, len(g) // 5)
            t = g.head(kk)
        ps = cap * ir / kk
        if ps < MP:
            # 自动降K直到满足MP
            maxK = max(1, int(cap * ir / MP))
            kk = min(maxK, kk)
            t = g.head(kk)
            if kk < 1:
                dr.append(0)
                continue
            ps = cap * ir / kk
            if ps < MP:
                dr.append(0)
                continue
        ar = t["r"].mean() - CST
        pr = ir * ar
        cap *= 1 + pr
        dr.append(pr)
    if len(dr) < 60:
        return None
    rt = np.array(dr)
    nd = len(rt)
    tr = cap / ic - 1
    art = (1 + tr) ** (252 / nd) - 1
    sh = rt.mean() / rt.std() * np.sqrt(252) if rt.std() > 0 else 0
    cum = np.cumprod(1 + rt)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    wr = float((rt > 0).mean())
    st = lo = 0
    for x in rt:
        if x < 0:
            st += 1
            lo = max(lo, st)
        else:
            st = 0
    srt = np.sort(rt)
    t5 = float(srt[int(len(rt) * 0.95) :].sum() / rt.sum()) if rt.sum() > 0 else 0
    return {
        "lb": lb,
        "tr": tr,
        "art": art,
        "sh": sh,
        "mdd": mdd,
        "wr": wr,
        "nd": nd,
        "adr": float(rt.mean()),
        "fc": float(cap),
        "ll": lo,
        "t5": t5,
        "nskp": nskp,
        "cfg": {"by": buyable, "ft": ftm, "sr": srt, "k": k, "ir": ir, "sf": sf, "ic": ic},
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
            {"lb": f"A_{sf}", "buyable": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 0.15, "sf": sf}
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
    for k, ir in [(1, 0.15), (5, 0.4), (8, 0.5), (3, 0.5), (3, 1), (5, 0.3)]:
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
    for k, ir in [(1, 0.15), (3, 0.3)]:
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

    print(f"\n{'=' * 150}\n  S2+S1 v6 最终可信回测 (全修复)\n{'=' * 150}")
    print("  ✅=可信  ⚠️=偏高  ❌=不现实(过拟合)")
    print(
        f"  {'Label':<20} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>7} {'总收益%':>7} {'天数':>4} {'连跌':>3} {'跳过':>4}"
    )
    print(f"  {'-' * 110}")
    for r in res:
        ir = r["cfg"]["ir"]
        ok = "✅" if r["sh"] < 3 else ("⚠️" if r["sh"] < 6 else "❌")
        print(
            f"  {ok} {r['lb']:<18} {r['art'] * 100:>5.1f}% {r['sh']:>6.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {ir * 100:>2.0f}% {r['adr'] * 100:>6.3f}% {r['tr'] * 100:>6.1f}% {r['nd']:>4} {r['ll']:>3} {r['nskp']:>4}"
        )

    print("\n详细 Top 3:")
    for r in res[:3]:
        c = r["cfg"]
        print(
            f"  [{r['lb']}] AR={r['art'] * 100:.1f}% SH={r['sh']:.2f} MDD={r['mdd'] * 100:.1f}% WR={r['wr'] * 100:.0f}% ND={r['nd']} 总{r['tr'] * 100:.1f}% 仓{c['ir'] * 100:.0f}% 日{r['adr'] * 100:.3f}% 跳{r['nskp']}d"
        )

    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v6_{ts}_{uid}"
    out.mkdir()
    lines = [
        "# S2+S1 v6 最终回测",
        f"生成:{ts}",
        "",
        "## 修复",
        "1.Sharpe=日均值/日标准差*sqrt(252) [严格]",
        "2.年化=(1+tr)^(252/nd)-1 [实际交易日]",
        f"3.一字板过滤: T+1 gap>7%剔除, 成本{CST:.2%}",
        "4.A线资金体量: K只自动降至满足单只≥5w",
        f"5.B/C线{IC / 1e4:.0f}w起步, 单只最低{MP / 1e4:.0f}w",
        "6.✅=可信(<3) ⚠️=偏高(3-6) ❌=不现实(>6)",
        "",
        f"数据:{len(d)}行 {nd}天",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 总收益% | 天数 | 连跌 | 跳过 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        ir = r["cfg"]["ir"]
        lines.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {ir * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['tr'] * 100:.1f}% | {r['nd']} | {r['ll']} | {r['nskp']} |"
        )
    (out / "report.md").write_text("\n".join(lines))
    (out / "result.json").write_text(
        json.dumps(
            {
                "meta": {
                    "n": len(d),
                    "nd": nd,
                    "cst": CST,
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
