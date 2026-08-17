#!/usr/bin/env python3
"""
S2+S1 隔日打板 — 最终可信回测 v7.

修复:
1. Sharpe = mean(daily_ret)/std(daily_ret)*sqrt(252)  （严格）
2. 年化按实际交易天数nd: (1+total)^(252/nd)-1
3. 资金体量: 100w起, 每只5w, 不足自适应降仓
4. 可买度: ft>=1330 + T+1 gap<7%（一字板买不到）
5. 滑点0.46%（打板0.3%滑+佣金+印花税）
6. 多策略对比：original S2 / real buyable / S1开关 / 仓位扫描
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

CST = 0.003 + 0.0003 + 0.0003 + 0.001  # 0.46%
IC = 1_000_000
MP = 50_000
OWG = 0.07


def sq(r_):
    fd = float(r_.get("fd_amount", 0)) if pd.notna(r_.get("fd_amount")) else 0
    fmv = float(r_.get("float_mv", 0)) if pd.notna(r_.get("float_mv")) else float("nan")
    ft = r_.get("first_time")
    ot = r_.get("open_times", 0)
    if fmv <= 0 or fd <= 0:
        return 0.0
    R = fd / fmv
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


def load():
    with duckdb.connect() as c:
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
        s["open_next"] = s.groupby("code")["open"].shift(-1)
        s["ret"] = s["open_next"] / s["close"] - 1
        s["gt1"] = s["open_next"] / s["close"] - 1
        m = d.merge(
            s[["code", "d", "close", "open_next", "ret", "gt1"]],
            on=["code", "d"],
            how="inner",
        )
        m = m[m["ret"].between(-0.21, 0.21)].dropna(subset=["ft"])
        m["ft"] = m["ft"].astype(int)
        return m


def s1s(d):
    x = d.groupby("d")["ret"].mean().sort_values()
    h = x.quantile(2 / 3)
    l = x.quantile(1 / 3)
    s = pd.Series("neutral", index=x.index)
    s[x >= h] = "bullish"
    s[x <= l] = "bearish"
    return s


def bt(
    d,
    s1,
    lb,
    *,
    is_real=True,
    ftm=1330,
    srt="fd_amount",
    k=3,
    ir=0.30,
    sf="none",
    check_min_days=60,
):
    p = d[d["ft"] >= ftm].copy() if is_real else d.copy()
    if is_real:
        p = p[p["gt1"] < OWG]
    cap = IC
    dr = []
    for day, g in p.groupby("d", sort=True):
        if len(g) < 10:
            continue
        if sf != "none":
            x = s1.get(day)
            if sf == "bullish" and x != "bullish":
                continue
            if sf == "bullish_neutral" and x not in ("bullish", "neutral"):
                continue
        g = g.sort_values(srt, ascending=False)
        kk = min(k, len(g)) if is_real else max(1, len(g) // 5)
        t = g.head(kk)
        if cap * ir / kk < MP:
            dr.append(0.0)
            continue
        ar = t["ret"].mean() - CST
        dr.append(ir * ar)
        cap *= 1 + ir * ar
    if len(dr) < check_min_days:
        return None
    r = np.array(dr)
    nd = len(r)
    tr = cap / IC - 1
    yr = nd / 252
    art = (1 + tr) ** (1 / yr) - 1 if yr > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    cum = np.cumprod(1 + r)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = art / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())
    sl = np.sort(r)
    t5 = float(sl[int(len(r) * 0.95) :].sum() / r.sum()) if r.sum() > 0 else 0
    st = lo = 0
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
        "adr": float(r.mean()),
        "asr": float(
            np.mean(
                [
                    t["ret"].mean() - CST
                    for _, (day, g) in p.groupby("d", sort=True)
                    if len(g) >= 10
                    and (
                        sf == "none"
                        or s1.get(day)
                        in (
                            ["bullish", "neutral"]
                            if sf == "bullish_neutral"
                            else ["bullish"]
                        )
                    )
                ]
            )
        ),
        "fc": float(cap),
        "ll": lo,
        "t5": t5,
        "hld": float(
            np.mean(
                [
                    min(k, len(g)) if is_real else max(1, len(g) // 5)
                    for day, g in p.groupby("d", sort=True)
                    if len(g) >= 10
                    and (
                        sf == "none"
                        or s1.get(day)
                        in (
                            ["bullish", "neutral"]
                            if sf == "bullish_neutral"
                            else ["bullish"]
                        )
                    )
                ]
            )
        ),
        "cfg": {"is_real": is_real, "ftm": ftm, "srt": srt, "k": k, "ir": ir, "sf": sf},
    }


def main():
    t0 = time.time()
    d = load()
    s1 = s1s(d)
    print(
        f"D:{len(d)} days:{d['d'].nunique()} S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b cost:{CST * 100:.2f}%",
        file=sys.stderr,
    )

    CFG = []
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {"lb": f"A_S2_{sf}", "is_real": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 0.10, "sf": sf}
        )
        CFG.append(
            {
                "lb": f"B_R_{sf}",
                "is_real": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": 3,
                "ir": 0.30,
                "sf": sf,
            }
        )
    for k, ir in [(3, 0.50), (5, 0.40), (5, 0.50), (1, 0.20)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.0f}",
                "is_real": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
            }
        )
    for k, ir in [(3, 0.30), (5, 0.40)]:
        CFG.append(
            {
                "lb": f"C_ft1400_t{k}_ir{ir:.0f}",
                "is_real": True,
                "ftm": 1400,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
            }
        )

    res = [x for x in (bt(d, s1, **c) for c in CFG) if x]
    res.sort(key=lambda x: -x["sh"])

    print(f"\n{'=' * 140}\n  S2+S1 v7 最终可信回测\n{'=' * 140}")
    print(
        f"  {'Label':<26} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'总收益%':>7} {'连跌':>4} {'样本天':>6}"
    )
    print(f"  {'-' * 110}")
    for r in res:
        ir = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<26} {r['art'] * 100:>5.1f}% {r['sh']:>6.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {ir * 100:>2.0f}% {r['adr'] * 100:>7.3f}% {r['tr'] * 100:>6.1f}% {r['ll']:>3}  {r['nd']:>5}"
        )

    print("\nTop 3 详情:")
    for r in res[:3]:
        c = r["cfg"]
        print(
            f"  [{r['lb']}] 年化{r['art'] * 100:.1f}% Sharpe{r['sh']:.2f} MDD{r['mdd'] * 100:.1f}% Win{r['wr'] * 100:.0f}% 仓{c['ir'] * 100:.0f}% 日{r['adr'] * 100:.3f}% 总{r['tr'] * 100:.1f}% 连跌{r['ll']}d 样本{r['nd']}天 100w→{r['fc'] / 1e4:.0f}w"
        )

    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v7_{ts}_{uid}"
    out.mkdir(parents=True)

    lines = [
        f"# S2+S1 最终可信回测 v7 ({ts})",
        "",
        "## 修复清单",
        "1.Sharpe=mean(daily_ret)/std(daily_ret)*sqrt(252) -- 严格",
        "2.年化=(1+total)^(252/nd)-1 -- 用实际交易天数",
        "3.可买度=ft>=1330(午后封板)+T+1gap<7%(一字板过滤)",
        f"4.成本=买入滑0.3%+佣0.03%+卖佣0.03%+印0.1%={CST * 100:.2f}%",
        "5.资金=100w起,单只最低5w,不足跳过",
        "",
        "## 数据:{len(d)}行 {d['d'].nunique()}天",
        "",
    ]
    lines.append(
        f"S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b"
    )
    lines.append("")
    lines.append(
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 总收益% | 连跌 | 样本天 |"
    )
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in res:
        ir = r["cfg"]["ir"]
        lines.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {ir * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['tr'] * 100:.1f}% | {r['ll']} | {r['nd']} |"
        )
    lines.append(f"\n{len(res)}配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(lines))

    j = {
        "meta": {
            "n": len(d),
            "nd": int(d["d"].nunique()),
            "r": [str(d["d"].min().date()), str(d["d"].max().date())],
            "cst": CST,
            "ic": IC,
            "mp": MP,
            "owg": OWG,
            "s1": {
                "b": int((s1 == "bullish").sum()),
                "n": int((s1 == "neutral").sum()),
                "be": int((s1 == "bearish").sum()),
            },
        },
        "results": res,
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))
    (out / "manifest.json").write_text(
        json.dumps({"cmd": "bt_v7", "es": round(time.time() - t0, 1), "n": len(res)})
    )
    print(f"→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
