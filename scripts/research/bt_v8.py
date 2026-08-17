#!/usr/bin/env python3
"""S2+S1 final v8 — all fixes applied."""

import os
import sys
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PROJ = str(Path("/Users/fengzhi/Downloads/git2/analysis_v2"))
os.chdir(PROJ)
sys.path.insert(0, PROJ)
from pathlib import Path as P

from analysis_v2.core.config import MARKET_DATA_DIR as MD

DD = P(MD) / "daily" / "stock_daily"
LP = (
    P(PROJ)
    / "data_cache"
    / "market_data"
    / "limit_up_pool_tushare"
    / "limit_up_all.parquet"
)
OB = P(PROJ) / "data_cache" / "temp" / "research"

COST = 0.0026
IC = 1e6
MINP = 50000


def sq_(*a, **kw):
    pass


def ld():
    c = duckdb.connect()
    d = c.sql(
        f"SELECT d,ts_code,fd_amount,float_mv,first_time,open_times FROM (SELECT STRPTIME(trade_date,'%Y%m%d')::DATE d,* FROM'{LP}')"
    ).fetchdf()
    d["d"] = pd.to_datetime(d["d"])
    d["sq"] = 1
    d["code"] = d["ts_code"].str.extract(r"^(\d+)")[0]
    d["ft"] = (
        d["first_time"]
        .apply(lambda x: int(str(int(x)).zfill(6)[:4]) if not pd.isna(x) else None)
        .astype("Int64")
    )
    s = c.sql(
        f"SELECT symbol,date::DATE d,close,open FROM read_parquet('{DD}/*/data_*.parquet',union_by_name=true,hive_partitioning=true)"
    ).fetchdf()
    s["d"] = pd.to_datetime(s["d"])
    s["code"] = s["symbol"].str.extract(r"^(\d+)")[0]
    s = s.sort_values(["code", "d"])
    s["o"] = s.groupby("code")["open"].shift(-1)
    s["r"] = s["o"] / s["close"] - 1
    c.close()
    m = d.merge(s[["code", "d", "close", "o", "r"]], on=["code", "d"], how="inner")
    m = m[m["r"].between(-0.21, 0.21)].dropna(subset=["ft"])
    m["ft"] = m["ft"].astype(int)
    return m[m["r"] < 0.07].copy()


def s1s(df):
    g = df.groupby("d")["r"].mean().sort_index()
    h = g.rolling(60, min_periods=30).quantile(2 / 3)
    l = g.rolling(60, min_periods=30).quantile(1 / 3)
    s = pd.Series("n", index=g.index)
    s[g >= h] = "b"
    s[g <= l] = "b_"
    return s.bfill().fillna("n")


def rt(d, s1, lb, *, bb=True, ft=1330, sr="fd_amount", k=3, ir=0.3, sf="n", gap=True):
    t = d[d["ft"] >= ft].copy() if bb else d.copy()
    if gap:
        t = t[t["r"] < 0.07].copy()
    cp = IC
    DR = []
    sk = 0
    for dy, g in t.groupby("d", sort=True):
        if len(g) < 10:
            continue
        if sf != "n":
            x = s1.get(dy)
            if x is None:
                continue
            if sf == "b" and x != "b":
                sk += 1
                continue
            if sf == "bn" and x not in ("b", "n"):
                sk += 1
                continue
        g = g.sort_values(sr, ascending=False)
        kk = min(k, len(g)) if bb else max(1, len(g) // 5)
        tp = g.head(kk)
        ps = cp * ir / max(1, kk)
        if ps < MINP:
            mk = max(1, int(cp * ir / MINP))
            kk = min(mk, kk)
            if kk < 1:
                DR.append(0)
                continue
            tp = g.head(max(1, kk))
            ps = cp * ir / max(1, kk)
            if ps < MINP:
                DR.append(0)
                continue
        if len(tp) == 0:
            DR.append(0)
            continue
        ar = tp["r"].mean() - COST
        pr = ir * ar
        cp *= 1 + pr
        DR.append(pr)
    if len(DR) < 30:
        return None
    R = np.array(DR)
    L = len(R)
    TR = cp / IC - 1
    AR = (1 + TR) ** (252 / L) - 1
    SH = R.mean() / R.std() * np.sqrt(252) if R.std() > 0 else 0
    CM = np.cumprod(1 + R)
    RM = np.maximum.accumulate(CM)
    DD = (CM - RM) / RM
    MD = float(DD.min())
    WR = float((R > 0).mean())
    S = np.sort(R)
    T5 = float(S[int(L * 0.95) :].sum() / R.sum()) if R.sum() > 0 else 0
    st = 0
    lo = 0
    for x in R:
        if x < 0:
            st += 1
            lo = max(lo, st)
        else:
            st = 0
    return {
        "lb": lb,
        "tr": TR,
        "ar": AR,
        "sh": SH,
        "md": MD,
        "wr": WR,
        "nd": L,
        "adr": float(R.mean()),
        "fc": float(cp),
        "ll": lo,
        "t5": T5,
        "hld": float(np.mean([max(1, int(cp * r1)) for r1 in [0.1]])),
        "skp": sk,
        "cfg": {"bb": bb, "ft": ft, "sr": sr, "k": k, "ir": ir, "sf": sf, "gap": gap},
    }


def main():
    t0 = time.time()
    d = ld()
    s1 = s1s(d)
    nd = d["d"].nunique()
    print(
        f"D:{len(d)} dt:{nd} S1:{(s1 == 'b').sum()}b {(s1 == 'n').sum()}n {(s1 == 'b_').sum()}b",
        file=sys.stderr,
    )
    CFG = []
    for sf in ["n", "b", "bn"]:
        CFG.append(
            {"lb": f"A_{sf}", "bb": False, "ft": 0, "sr": "sq", "k": 5, "ir": 0.5, "sf": sf, "gap": False}
        )
        CFG.append(
            {
                "lb": f"B_{sf}",
                "bb": True,
                "ft": 1330,
                "sr": "fd_amount",
                "k": 3,
                "ir": 0.3,
                "sf": sf,
                "gap": True,
            }
        )
    for k, ir in [(1, 0.2), (5, 0.4), (8, 0.5), (3, 1.0)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.0f}",
                "bb": True,
                "ft": 1330,
                "sr": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "n",
                "gap": True,
            }
        )
    for k, ir in [(1, 0.2), (3, 0.3)]:
        CFG.append(
            {
                "lb": f"C_t{k}_ir{ir:.0f}",
                "bb": True,
                "ft": 1400,
                "sr": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "n",
                "gap": True,
            }
        )
    res = [r for r in (rt(d, s1, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])
    print(f"\n{'=' * 140}\n  S2+S1 v8 (全修复) 按Sharpe\n{'=' * 140}")
    for r in res:
        i = r["cfg"]["ir"]
        ok = "✅" if r["sh"] < 3 else ("⚠️" if r["sh"] < 6 else "❌")
        print(
            f"  {ok} {r['lb']:<18} {r['ar'] * 100:>5.1f}% {r['sh']:>6.2f} {r['md'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {i * 100:>2.0f}% {r['adr'] * 100:>6.3f}% {r['tr'] * 100:>6.1f}% {r['nd']:>4} {r['ll']:>3} {r['skp']:>4}"
        )
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v8_{ts}_{uid}"
    out.mkdir()
    md = [
        f"# S2+S1 v8 ({ts}) 全修复",
        "",
        f"数据:{len(d)}行 {nd}天 成本{COST:.2%} 一字板gap<7%过滤 ✅<3可信",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 总收益% | 天数 | 连跌 | 跳过 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        i = r["cfg"]["ir"]
        md.append(
            f"| {r['lb']} | {r['ar'] * 100:.1f}% | {r['sh']:.2f} | {r['md'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {i * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['tr'] * 100:.1f}% | {r['nd']} | {r['ll']} | {r['skp']} |"
        )
    (out / "report.md").write_text("\n".join(md))
    print(f"→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
