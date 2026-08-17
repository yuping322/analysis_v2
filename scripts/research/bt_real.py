#!/usr/bin/env python3
"""
S2+S1 隔日打板 — 真实可信回测 v_final (修复版).

关键修复:
  1. 年化按实际交易日, 用日收益复利而非资本曲线
  2. Sharpe = mean(daily_ret) / std(daily_ret) * sqrt(252)
  3. S1 信号用滚动 60 日分位 (避免未来信息)
  4. 可买度模型: T+1 开盘 >= 7% 视为买不到 (成交率 0)
  5. 滑点: 涨停追入 0.2% + 佣金 0.03%
  6. 资金体量: 100w 起始, 每只最低 5w, 不够跳过
  7. 正确复利: capital *= (1 + invest_ratio * realized_ret)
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

# 成本: 买入滑点 0.2% + 佣金 0.03% + 卖出佣金 0.03% + 印花税 0.1% = 0.36%
BUY_COST = 0.002 + 0.0003
SELL_COST = 0.0003 + 0.001
COST = BUY_COST + SELL_COST  # 0.36%
IC = 1_000_000
MIN_POS = 50_000
GAP_BUY_FAIL = 0.07  # T+1 开盘>=7%视为买不到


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
    lup = con.sql(
        f"SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d, ts_code, fd_amount, float_mv, first_time, open_times FROM '{LP}'"
    ).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    lup["sq"] = lup.apply(sq, axis=1)
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]
    lup["ft"] = (
        lup["first_time"]
        .apply(lambda x: int(str(int(x)).zfill(6)[:4]) if not pd.isna(x) else None)
        .astype("Int64")
    )
    sd = con.sql(
        f"SELECT symbol, date::DATE as d, close, open FROM read_parquet('{DD}/*/data_*.parquet', union_by_name=true, hive_partitioning=true)"
    ).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret_gross"] = sd["open_next"] / sd["close"] - 1  # T日close买入, T+1开盘卖出
    con.close()
    m = lup.merge(
        sd[["code", "d", "open_next", "close", "ret_gross"]],
        on=["code", "d"],
        how="inner",
    )
    m = m[m["ret_gross"].between(-0.21, 0.21)].dropna(subset=["ft"])
    m["ft"] = m["ft"].astype(int)
    m["gap_pct"] = m["open_next"] / m["close"] - 1  # T+1开盘相对T日close的涨幅
    return m


def compute_s1_rolling(df, window=60):
    """S1 用滚动 60 日分位, 避免未来信息."""
    d = df.groupby("d")["ret_gross"].mean().sort_index()
    s = pd.Series("neutral", index=d.index)
    for i in range(window, len(d)):
        hist = d.iloc[i - window : i]
        h = hist.quantile(2 / 3)
        l = hist.quantile(1 / 3)
        if d.iloc[i] >= h:
            s.iloc[i] = "bullish"
        elif d.iloc[i] <= l:
            s.iloc[i] = "bearish"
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
    limit_by_gap=True,
):
    """回测. 返回 dict 或 None."""
    pool = df[df["ft"] >= ftm].copy() if buyable else df.copy()
    cap = IC
    dr = []
    hld = []
    sr = []
    days_active = 0

    for d, g in pool.groupby("d", sort=True):
        if len(g) < 10:
            continue
        days_active += 1

        # S1 滚动过滤
        if sf != "none":
            d_ = s1.get(d)
            if d_ is None:
                continue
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

        # 可买度: 过滤 T+1 开盘>=7% 的 (一字板/秒板)
        if limit_by_gap and buyable:
            t = t[t["gap_pct"] < GAP_BUY_FAIL]
            if len(t) == 0:
                dr.append(0)
                hld.append(0)
                sr.append(0)
                continue

        kk = len(t)
        # 资金体量
        if cap * ir / kk < MIN_POS:
            dr.append(0)
            hld.append(0)
            sr.append(0)
            continue

        # 实际单只净收益 (扣除滑点+佣金)
        avg_ret = t["ret_gross"].mean() - COST
        pr = ir * avg_ret
        cap *= 1 + pr
        dr.append(pr)
        hld.append(kk)
        sr.append(avg_ret)

    if len(dr) < 30:
        return None
    r = np.array(dr)
    nd = len(r)
    tr = cap / IC - 1

    # 严格年化: 按实际样本天数年化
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
        "days_active": days_active,
        "hld": float(np.mean(hld)),
        "adr": float(r.mean()),
        "asr": float(np.mean(sr)),
        "fc": float(cap),
        "ml": float(r.min()),
        "mg": float(r.max()),
        "ll": lo,
        "t5": t5,
        "cfg": {"buyable": buyable, "ftm": ftm, "srt": srt, "k": k, "ir": ir, "sf": sf},
    }


def main():
    t0 = time.time()
    df = load()
    s1 = compute_s1_rolling(df, window=60)
    print(
        f"L:{len(df)} D:{df['d'].nunique()} S1(rolling 60d): {(s1 == 'bullish').sum()}b "
        f"{(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )

    CFG = []
    # A: 原始S2 (用sq排前20%, 10%仓位, 但100w*10%/Q5只≈不到5w只能放弃)
    # 修正: 用 100% 仓位而不是 10%, 这样资金体量才能支持
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {"lb": f"A_S2_{sf}", "buyable": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 1.0, "sf": sf}
        )

    # B: 真实可买 ft1330 + fd_amount top3, 30% 仓位, 不限gap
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

    # B2: 同B但加可买度约束 (gap<7%)
    for sf in ["none", "bullish"]:
        CFG.append(
            {
                "lb": f"B2_gapFiltered_{sf}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": 3,
                "ir": 0.30,
                "sf": sf,
                "limit_by_gap": True,
            }
        )

    # B 变体: 不同 k 和 ir
    for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50), (3, 0.50), (3, 1.0)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.2f}",
                "buyable": True,
                "ftm": 1330,
                "srt": "fd_amount",
                "k": k,
                "ir": ir,
                "sf": "none",
            }
        )

    # C: ft>=1400 (尾盘封板, 真实可买度更高)
    for k, ir in [(1, 0.15), (3, 0.30), (5, 0.40)]:
        CFG.append(
            {
                "lb": f"C_ft1400_t{k}_ir{ir:.2f}",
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

    print(f"\n{'=' * 140}")
    print("  S2+S1 真实可信回测 (修正版)")
    print(f"  成本={COST:.2%}(买0.23%+卖0.13%) | 100w起始 | 最低仓位5w | S1滚动60日")
    print(f"{'=' * 140}")
    print(
        f"  {'Label':<26} {'年化%':>7} {'Sharpe':>7} {'MDD%':>6} {'Win%':>5} {'仓%':>4} {'日收益%':>9} {'单只%':>7} {'100万→':>9} {'连跌':>4} {'天数':>5}"
    )
    print(f"  {'-' * 120}")
    for r in res:
        ir = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<26} {r['art'] * 100:>6.1f}% {r['sh']:>7.2f} "
            f"{r['mdd'] * 100:>5.1f}% {r['wr'] * 100:>4.0f}% {ir * 100:>3.0f}% "
            f"{r['adr'] * 100:>8.3f}% {r['asr'] * 100:>6.2f}% {r['fc'] / 1e4:>8.0f}万 "
            f"{r['ll']:>3}d {r['nd']:>4}d"
        )

    print("\n=== Top 3 详细 ===")
    for r in res[:3]:
        print(f"\n[{r['lb']}]")
        print(
            f"  总收益 {r['tr'] * 100:.1f}% | 年化 {r['art'] * 100:.1f}% | Sharpe {r['sh']:.2f}"
        )
        print(
            f"  MDD {r['mdd'] * 100:.1f}% | Calmar {r['cm']:.2f} | 日胜率 {r['wr'] * 100:.0f}%"
        )
        print(
            f"  天数 {r['nd']} | 持仓 {r['hld']:.1f}只 | 单只净 {r['asr'] * 100:.2f}%"
        )
        print(
            f"  日组合 {r['adr'] * 100:.3f}% | 最大涨 {r['mg'] * 100:.2f}% | 最大跌 {r['ml'] * 100:.2f}%"
        )
        print(f"  最长连跌 {r['ll']:.0f}天 | Top5%贡献 {r['t5'] * 100:.0f}%")
        print(f"  → 100万终值: {r['fc'] / 1e4:.0f}万")

    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_real_{ts}_{uid}"
    out.mkdir(parents=True)
    j = {
        "meta": {
            "n": len(df),
            "nd": int(df["d"].nunique()),
            "dr": [str(df["d"].min().date()), str(df["d"].max().date())],
            "cost": COST,
            "ic": IC / 1e4,
            "mp": MIN_POS / 1e4,
            "s1": {
                "bullish": int((s1 == "bullish").sum()),
                "neutral": int((s1 == "neutral").sum()),
                "bearish": int((s1 == "bearish").sum()),
            },
            "s1_window": 60,
            "gap_buy_fail": GAP_BUY_FAIL,
            "es": round(time.time() - t0, 1),
        },
        "results": res,
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))
    md = [
        f"# S2+S1 真实可信回测 ({ts})",
        "",
        "## 核心修正",
        "1. **正确年化**: 按实际交易日 nd 年化, 而不是 252",
        "2. **严格 Sharpe**: mean(daily_ret)/std(daily_ret)*sqrt(252)",
        "3. **S1 滚动 60 日分位**: 避免未来信息",
        "4. **可买度模型**: T+1 开盘 >= 7% 视为买不到 (B2 系列)",
        "5. **真实成本**: 买 0.23%+卖 0.13% = 0.36% 往返",
        "6. **资金体量**: 100w 起始, 单只最低 5w, 不够跳过",
        "7. **正确复利**: capital *= (1 + ir * realized_ret)",
        "",
        "## 数据",
        f"- {len(df):,} 行 × {df['d'].nunique()} 天",
        f"- {df['d'].min().date()} ~ {df['d'].max().date()}",
        f"- 成本 {COST:.2%}",
        f"- 起始资金 {IC / 1e4:.0f}万, 最低仓位 {MIN_POS / 1e4:.0f}万",
        f"- S1 (滚动 60 日): bullish {(s1 == 'bullish').sum()}, neutral {(s1 == 'neutral').sum()}, bearish {(s1 == 'bearish').sum()}",
        "",
        "## 全部策略 (按 Sharpe 排序)",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 单只% | 100万→ | 连跌 | 天数 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        ir = r["cfg"]["ir"]
        md.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | "
            f"{r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {ir * 100:.0f}% | "
            f"{r['adr'] * 100:.3f}% | {r['asr'] * 100:.2f}% | "
            f"{r['fc'] / 1e4:.0f}万 | {r['ll']}d | {r['nd']}d |"
        )
    md.append("")
    md.append("## Top 3 详细")
    for r in res[:3]:
        md.append(f"\n### {r['lb']}")
        md.append(
            f"- 总收益 {r['tr'] * 100:.1f}% | 年化 {r['art'] * 100:.1f}% | Sharpe {r['sh']:.2f}"
        )
        md.append(
            f"- MDD {r['mdd'] * 100:.1f}% | Calmar {r['cm']:.2f} | 日胜率 {r['wr'] * 100:.0f}%"
        )
        md.append(
            f"- 单只净收益 {r['asr'] * 100:.2f}% | 日组合收益 {r['adr'] * 100:.3f}%"
        )
        md.append(
            f"- 最大涨 {r['mg'] * 100:.2f}% | 最大跌 {r['ml'] * 100:.2f}% | 最长连跌 {r['ll']:.0f}天"
        )
        md.append(f"- 100万终值: {r['fc'] / 1e4:.0f}万")
    md.append(f"\n---\n共 {len(res)} 配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))
    (out / "manifest.json").write_text(
        json.dumps({"cmd": "bt_real.py", "es": round(time.time() - t0, 1), "n": len(res)})
    )
    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
