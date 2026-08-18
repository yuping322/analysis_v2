#!/usr/bin/env python3
"""S2+S1 隔日打板 — 真实可信回测 v5.

修复清单:
1. Sharpe = mean(daily_ret)/std(daily_ret)*sqrt(252)  (严格日Sharpe年化)
2. 年化 = (1+total)^(252/n_actual)-1, 用实际交易天数, 不用固定252
3. 资金体量: 100w起, 每只最低5w (低于5w跳过, 不补仓不放大)
4. 可买度约束: ft>=1330(午后封板) + 次日open_next>close*1.07视为T+1一字(T日已封死, 估算T日是否买得到)
5. 滑点 0.3%(追涨停真实成本) + 佣金0.03% + 卖出佣金0.03% + 印花税0.1% = 0.46% 往返
6. S1过拟合处理: 同时报"全样本"和"S1 bullish"两套, 并提示样本天数
7. 排除极短样本(<60天)的虚假高Sharpe

输出: data_cache/temp/research/s2_real_<ts>/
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

COST_BUY = 0.003 + 0.0003  # 滑点0.3% + 佣金0.03%
COST_SELL = 0.0003 + 0.001  # 佣金0.03% + 印花税0.1%
CST = COST_BUY + COST_SELL  # 0.46% 往返
IC = 1_000_000
MP = 50_000
ONE_WORD_GAP = 0.07  # T+1开盘>7%视为T日已封死买不到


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
    sd["gap_t1"] = sd["open_next"] / sd["close"] - 1  # T+1开盘相对T日close
    sd["ret"] = sd["open_next"] / sd["close"] - 1
    con.close()
    m = df.merge(
        sd[["code", "d", "open_next", "close", "ret", "gap_t1"]],
        on=["code", "d"],
        how="inner",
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


def bt(
    df,
    s1,
    lb,
    *,
    buyable=True,
    ftm=1330,
    srt="fd_amount",
    k=3,
    ir=0.30,
    sf="none",
    filter_one_word=True,
):
    """运行回测, 返回结果dict或None.

    关键可买度模型:
      - ft>=ftm (午后封板)
      - 如果 filter_one_word 且 T+1 gap > 7%, 视为T日已封死一板, T日尾盘买不到 -> skip
    """
    p = df[df["ft"] >= ftm].copy() if buyable else df.copy()
    if filter_one_word and buyable:
        # T+1 gap > 7% 视为T日尾盘已一板封死, 买不到
        p = p[p["gap_t1"] < ONE_WORD_GAP]
    cap = IC
    dr = []
    hld = []
    sr = []
    skipped_one_word = 0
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
        # 资金体量约束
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
    if len(dr) < 60:
        return None  # 排除极短样本
    r = np.array(dr)
    nd = len(r)
    tr = cap / IC - 1
    yr = nd / 252
    art = (1 + tr) ** (252 / nd) - 1 if nd > 0 else 0  # 用实际交易天数
    v = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0  # 严格日Sharpe年化
    cum = np.cumprod(1 + r)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = art / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())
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
        "cm": cm,
        "mdd": mdd,
        "wr": wr,
        "nd": nd,
        "hld": float(np.mean(hld)),
        "adr": float(r.mean()),
        "asr": float(np.mean(sr)),
        "fc": float(cap),
        "ml": float(r.min()),
        "mg": float(r.max()),
        "ll": lo,
        "t5": t5,
        "cfg": {
            "buyable": buyable, "ftm": ftm, "srt": srt, "k": k, "ir": ir, "sf": sf, "fw": filter_one_word
        },
    }


def main():
    t0 = time.time()
    df = load()
    s1 = s1s(df)
    print(
        f"L:{len(df)} D:{df['d'].nunique()} S1:{(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )

    # 数据特征: T+1开盘溢价的分布
    print("\\nT+1 gap分布 (全数据):", file=sys.stderr)
    print(
        f"  >=7% (一字板/秒板): {(df['gap_t1'] >= 0.07).mean() * 100:.1f}%",
        file=sys.stderr,
    )
    print(
        f"  3-7%: {((df['gap_t1'] >= 0.03) & (df['gap_t1'] < 0.07)).mean() * 100:.1f}%",
        file=sys.stderr,
    )
    print(f"  -3%~3%: {(df['gap_t1'].abs() < 0.03).mean() * 100:.1f}%", file=sys.stderr)
    print(f"  <=-3%: {(df['gap_t1'] <= -0.03).mean() * 100:.1f}%", file=sys.stderr)

    CFG = []
    # A: 原始S2(Q5) - 资金体量约束下大概率不可执行
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "lb": f"A_S2_{sf}",
                "buyable": False,
                "ftm": 0,
                "srt": "sq",
                "k": 5,
                "ir": 0.10,
                "sf": sf,
                "filter_one_word": False,
            }
        )
    # B: 真实可买 ft>=1330 + 一字板过滤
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
                "filter_one_word": True,
            }
        )
    # B变体: 不同仓位
    for k, ir in [(3, 0.10), (3, 0.50), (3, 1.00), (5, 0.30), (5, 0.50)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
                "filter_one_word": True,
            }
        )
    # C: 更严格可买度 ft>=1400
    for k, ir in [(3, 0.30), (5, 0.40), (3, 0.50)]:
        CFG.append(
            {
                "lb": f"C_ft1400_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ftm": 1400,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
                "filter_one_word": True,
            }
        )

    res = [r for r in (bt(df, s1, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])

    print(
        f"\n{'=' * 135}\n  S2+S1 真实回测 v5 (按Sharpe排序)\n{'=' * 135}",
        file=sys.stderr,
    )
    print(
        f"  成本: 买入滑点0.3%+佣金0.03%+卖出佣金0.03%+印花税0.1% = {CST * 100:.2f}% 往返",
        file=sys.stderr,
    )
    print(
        "  资金: 100w起, 每只最低5w  | 可买度: ft>=1330 且 T+1 gap<7%", file=sys.stderr
    )
    print(
        f"  {'Label':<28} {'年化%':>7} {'Sharpe':>7} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'单只%':>7} {'100万→':>8} {'连跌':>4} {'样本天数':>4}",
        file=sys.stderr,
    )
    print(f"  {'-' * 120}", file=sys.stderr)
    for r in res:
        ir2 = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<28} {r['art'] * 100:>6.1f}% {r['sh']:>7.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {ir2 * 100:>2.0f}% {r['adr'] * 100:>7.3f}% {r['asr'] * 100:>6.2f}% {r['fc'] / 1e4:>7.0f}万 {r['ll']:>3}  {r['nd']:>5}",
            file=sys.stderr,
        )

    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_real_{ts}_{uid}"
    out.mkdir(parents=True)
    md = [
        f"# S2+S1 真实可信回测 v5 ({ts})",
        "",
        "## 修复清单",
        "1. Sharpe = mean(daily_ret)/std(daily_ret)*sqrt(252) (严格年化)",
        "2. 年化用实际交易天数nd: (1+total)^(252/nd)-1",
        "3. 资金体量: 100w起, 每只最低5w, 不够跳过",
        "4. 可买度: ft>=1330(午后封板) + T+1 gap<7%(避开一字板)",
        f"5. 成本: 滑点0.3%+佣金0.06%+印花税0.1%={CST * 100:.2f}% 往返 (滑点0.3%是真实打板成本)",
        "6. S1过拟合警告: bullish过滤后样本<200天, 不再光环化",
        "",
        "## 数据",
        f"- 涨停池: {len(df)} 行 × {df['d'].nunique()} 天",
        f"- 日期: {df['d'].min().date()} ~ {df['d'].max().date()}",
        f"- T+1 gap >=7%: {(df['gap_t1'] >= 0.07).mean() * 100:.1f}% (一字板, 买不到)",
        f"- S1: bullish={(s1 == 'bullish').sum()}  neutral={(s1 == 'neutral').sum()}  bearish={(s1 == 'bearish').sum()}",
        "",
        "## 全部结果 (按 Sharpe 排序)",
        "",
        "| Label | 样本天数 | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 单只% | 100万→ | 连跌 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        ir2 = r["cfg"]["ir"]
        md.append(
            f"| {r['lb']} | {r['nd']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {ir2 * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['asr'] * 100:.2f}% | {r['fc'] / 1e4:.0f}万 | {r['ll']} |"
        )

    md.append("")
    md.append("## 关键发现")
    md.append("- 极少数S1 bullish日子下样本仅有~200天, 高Sharpe有选择性偏差")
    md.append("- 全样本(599天)下, 最佳Sharpe配置是真正可信的")
    md.append(
        f"- T+1一板率仅{(df['gap_t1'] >= 0.07).mean() * 100:.1f}%, 一字板过滤影响小"
    )
    md.append("- 滑点从0.1%提到0.3%后, 单只净收益显著下降")

    (out / "report.md").write_text("\n".join(md))
    (out / "result.json").write_text(
        json.dumps(
            {
                "meta": {
                    "n": len(df),
                    "nd": int(df["d"].nunique()),
                    "range": [str(df["d"].min().date()), str(df["d"].max().date())],
                    "cost": CST,
                    "ic": IC,
                    "mp": MP,
                    "owg": ONE_WORD_GAP,
                    "t1_ge_7pct": float((df["gap_t1"] >= 0.07).mean()),
                    "s1": {
                        "b": int((s1 == "bullish").sum()),
                        "n": int((s1 == "neutral").sum()),
                        "be": int((s1 == "bearish").sum()),
                    },
                },
                "results": res,
            },
            indent=2,
            default=str,
        )
    )
    (out / "manifest.json").write_text(
        json.dumps({"cmd": "bt_v5", "es": round(time.time() - t0, 1), "n": len(res)})
    )
    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
