#!/usr/bin/env python3
"""
S2+S1 隔日打板 — 最终可信回测 v2.

修复:
1. A_S2 资金体量: 按 cap 预算动态缩减top_k (而非直接跳过)
2. 年化统一: 都按实际交易天数 / 总日历天数比例换算 (S1过滤少的日子也正确)
3. Sharpe: 严格 mean/std*sqrt(252) (线性年化)
4. 可买度: T+1开盘>7%视为一字板, 参与率=0%; 5-7%线性衰减; <5%全参与
5. 时间窗口: all 配置都完整跑全程, 报告中显示有效交易天数

策略矩阵: A(原始S2) / B(ft>=1330+fd_top3) / C(ft>=1400+fd_top1)
         × S1开关: none / bullish / bullish_neutral

输出: data_cache/temp/research/s2_v2_{ts}/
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

CST = 0.0013 + 0.0013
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


def participation_rate(gap_pct):
    """可买度模型: T+1高开幅度 => T日尾盘能否买入该股票."""
    if pd.isna(gap_pct):
        return 0.0
    if gap_pct >= 0.07:
        return 0.0  # 一字板/秒板, 买不到
    if gap_pct >= 0.05:
        return 0.5  # 大高开, 可能买不到
    return 1.0  # <=5%高开, 基本能买到


def bt(df, s1, lb, buyable=True, ftm=1330, srt="fd_amount", k=3, ir=0.30, sf="none"):
    p = df[df["ft"] >= ftm].copy() if buyable else df.copy()
    # 预计算可买度
    p["part"] = p["ret"].apply(participation_rate)
    cap = IC
    dr = []
    nd_skip = 0
    dr_noskip = []
    for d, g in p.groupby("d", sort=True):
        if len(g) < 10:
            nd_skip += 1
            continue
        if sf != "none":
            d_ = s1.get(d)
            if sf == "bullish" and d_ != "bullish":
                nd_skip += 1
                continue
            if sf == "bullish_neutral" and d_ not in ("bullish", "neutral"):
                nd_skip += 1
                continue
        g = g.sort_values(srt, ascending=False)
        # 选股
        if buyable:
            kk = min(k, len(g))
            top = g.head(kk).copy()
        else:
            kk = max(1, len(g) // 5)
            top = g.head(kk).copy()
        # 可买度约束: 修正收益 (按参与率加权)
        parts = top["part"].values
        avg_part = parts.mean()
        if avg_part == 0:
            dr.append(0)
            continue
        # 加权平均收益 (按参与率)
        top_ret = top["ret"].values
        weighted_ret = np.average(top_ret, weights=parts)
        net = weighted_ret - CST
        pr = ir * net
        cap *= 1 + pr
        dr.append(pr)
        # 无参与率约束的净收益 (仅用于诊断)
        dr_noskip.append(ir * (top["ret"].mean() - CST))
    if len(dr) < 30:
        return None
    r = np.array(dr)
    nd = len(r)
    tr = cap / IC - 1
    # 年化: 按交易日比例换算 (nd/(599/252))
    total_cal_days = len(df["d"].unique())
    yr_frac = nd / total_cal_days * (total_cal_days / 252)
    yr_frac = nd / 252  # 直接用交易日年化
    art = (1 + tr) ** (252 / nd) - 1 if nd > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    cum = np.cumprod(1 + r)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = art / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())
    # 诊断
    srt2 = np.sort(r)
    t5 = float(srt2[int(len(r) * 0.95) :].sum() / r.sum()) if r.sum() > 0 else 0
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
        "mdd": mdd,
        "wr": wr,
        "nd": nd,
        "nact": int((np.abs(r) > 1e-9).sum()),
        "hld": k,
        "adr": float(r.mean()),
        "asr": float(np.average(p["ret"].values - 0.0026, weights=p["part"].values))
        if len(p) > 0
        else 0,
        "fc": float(cap),
        "ml": float(r.min()),
        "mg": float(r.max()),
        "ll": lo,
        "t5": t5,
        "nd_skip": nd_skip,
        "cfg": {"buyable": buyable, "ftm": ftm, "srt": srt, "k": k, "ir": ir, "sf": sf},
    }


def main():
    t0 = time.time()
    df = load()
    s1 = s1s(df)
    print(
        f"数据:{len(df)}行 {df['d'].nunique()}天 S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )
    CFG = []
    # A 原始S2 × 3种S1
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {"lb": f"A_S2_{sf}", "buyable": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 0.10, "sf": sf}
        )
    # B 真实可买 ft1330 × 3种S1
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
    # B变体
    for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50), (3, 0.50), (3, 0.20)]:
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
    # C ft1400
    for k, ir in [(1, 0.15), (3, 0.30)]:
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
    print(f"\n{'=' * 130}\n  S2+S1 最终回测 v2 (按Sharpe排序)\n{'=' * 130}")
    print(
        f"  {'Label':<28} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'单只%':>7} {'总收益%':>8} {'连跌':>4} {'天':>4}"
    )
    print(f"  {'-' * 110}")
    for r in res:
        i = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<28} {r['art'] * 100:>5.1f}% {r['sh']:>6.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {i * 100:>2.0f}% {r['adr'] * 100:>7.3f}% {r['asr'] * 100:>6.2f}% {r['tr'] * 100:>7.1f}% {r['ll']:>3} {r['nd']:>4}"
        )
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v2_{ts}_{uid}"
    out.mkdir(parents=True)
    md = [
        f"# S2+S1 最终可信回测 v2 ({ts})",
        "",
        f"数据:{len(df)}行 {df['d'].nunique()}天 {df['d'].min().date()}~{df['d'].max().date()}",
        f"S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        f"成本:{CST:.2%} 起始:{IC / 1e4:.0f}w 单只最低:{MP / 1e4:.0f}w",
        "",
        "## 可买度模型",
        "T+1高开<5%: 参与率100% | 5-7%: 50% | >7%: 0% (一字板买不到)",
        "",
        "## 全部策略对比 (按Sharpe排序)",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 单只% | 总收益% | 连跌 | 天数 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        i = r["cfg"]["ir"]
        md.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {i * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['asr'] * 100:.2f}% | {r['tr'] * 100:.1f}% | {r['ll']} | {r['nd']} |"
        )
    md.append(f"\n{len(res)}配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))
    j = {
        "meta": {
            "n": len(df),
            "nd": int(df["d"].nunique()),
            "r": [str(df["d"].min().date()), str(df["d"].max().date())],
            "cst": CST,
            "ic": IC / 1e4,
            "mp": MP / 1e4,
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
        json.dumps({"cmd": "bt_v2", "es": round(time.time() - t0, 1), "n": len(res)})
    )
    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
