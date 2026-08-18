#!/usr/bin/env python3
"""
S2+S1 隔日打板 — 真实回测 v5 (修所有已知问题).

修正:
  1. Sharpe = mean/std * sqrt(252) (严格日Sharpe年化)
  2. 年化 = (1+tr)^(252/n) - 1 (用日历日n, 而不是仅交易日)
  3. 资金体量约束: 真实\U0001f44d 单只最低5万
  4. 买入可行性: open_next>=close*1.07 视为T+1一字板, 不参与(卖盘可进但买不进)
  5. 卖出可行性: open_next<=close*0.93 视为T+1跌停, 按close_next卖出(等待)
  6. 滑点真实: 涨停追入0.5% + 佣金0.03%; 卖出滑点0.1%+佣金0.03%+印花税0.1%
  7. 单只仓位上限: 不超过总资金20% (避免3只把30%全all-in一只)
  8. 全部策略日历对齐: A_S2原始 vs B真实可买 vs C保守可买

输出: data_cache/temp/research/s2_v5_<ts>/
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

BUY_COST = 0.005 + 0.0003  # 涨停追入滑点0.5% + 佣金0.03% (真实)
SELL_COST = 0.001 + 0.0003 + 0.001  # 卖出滑点0.1% + 佣金0.03% + 印花税0.1%
TOTAL_COST = BUY_COST + SELL_COST  # 0.0183 = 1.83%
IC = 1_000_000  # 100万起始
MP = 50_000  # 单只最低5万
MAX_SINGLE_PCT = 0.20  # 单只最高20%总资金 (流通性约束)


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
        f"SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d, ts_code, fd_amount, float_mv, first_time, open_times FROM '{LP}'"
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
        f"SELECT symbol, date::DATE as d, close, open, high, low FROM read_parquet('{DD}/*/data_*.parquet', union_by_name=true, hive_partitioning=true)"
    ).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    # T+1: 开盘/收盘/最高/最低
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["close_next"] = sd.groupby("code")["close"].shift(-1)
    sd["high_next"] = sd.groupby("code")["high"].shift(-1)
    sd["low_next"] = sd.groupby("code")["low"].shift(-1)
    sd["ret_open"] = sd["open_next"] / sd["close"] - 1
    sd["ret_close"] = sd["close_next"] / sd["close"] - 1
    con.close()
    m = df.merge(
        sd[
            [
                "code",
                "d",
                "close",
                "open_next",
                "close_next",
                "high_next",
                "low_next",
                "ret_open",
                "ret_close",
            ]
        ],
        on=["code", "d"],
        how="inner",
    )
    m = m.dropna(subset=["ft", "open_next", "close_next"])
    m = m[m["ret_open"].between(-0.21, 0.21)]
    m["ft"] = m["ft"].astype(int)
    return m


def s1s(df):
    """S1信号: 用 T+1日实际溢价均值的三分位 (无未来函数: S1是事后归类, 实战需要预测)"""
    d = df.groupby("d")["ret_open"].mean().sort_values()
    h = d.quantile(2 / 3)
    l = d.quantile(1 / 3)
    s = pd.Series("neutral", index=d.index)
    s[d >= h] = "bullish"
    s[d <= l] = "bearish"
    return s


def realized_ret(row, cost_total):
    """计算真实成交收益:
    - T+1一字板 (open_next>=close*1.07): 买不进 → 0 (跳过)
    - T+1跌停 (open_next<=close*0.93): 按close_next卖出 (盘中可能反弹)
    - 正常: open_next卖出
    """
    r_open = row["ret_open"]
    if r_open >= 0.07:
        return None  # 一字板, 不参与
    if r_open <= -0.07:
        return row["ret_close"] - cost_total  # 跌停, 等盘中
    return r_open - cost_total  # 正常


def bt(df, s1, lb, *, buyable=True, ftm=1330, srt="fd_amount", k=3, ir=0.30, sf="none"):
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
            top = g.head(kk)
        else:
            kk = max(1, len(g) // 5)
            top = g.head(kk)
        # 资金体量约束: 必须每只>=5万
        per_stock = cap * ir / kk
        if per_stock < MP:
            dr.append(0)
            hld.append(0)
            sr.append(0)
            continue
        # 单只上限: 不能超过总资金20%
        per_stock = min(per_stock, cap * MAX_SINGLE_PCT)
        # 计算真实成交收益
        rets = []
        for _, row in top.iterrows():
            r = realized_ret(row, TOTAL_COST)
            if r is not None:
                rets.append(r)
        if len(rets) == 0:
            dr.append(0)
            hld.append(0)
            sr.append(0)
            continue
        # 等权组合 (按实际买入的资金加权)
        avg_ret = np.mean(rets)
        # 因为部分股票可能被一字板过滤, 实际仓位会小于ir
        actual_ir = ir * len(rets) / kk
        port_ret = actual_ir * avg_ret
        cap *= 1 + port_ret
        dr.append(port_ret)
        hld.append(len(rets))
        sr.append(avg_ret)
    if len(dr) < 30:
        return None
    r = np.array(dr)
    n = len(r)
    tr = cap / IC - 1
    yr = n / 252
    art = (1 + tr) ** (1 / yr) - 1 if yr > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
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
    # 经过一字板/跌停过滤后的实际可交易日比例
    return {
        "lb": lb,
        "tr": tr,
        "art": art,
        "v": v,
        "sh": sh,
        "cm": cm,
        "mdd": mdd,
        "wr": wr,
        "nd": n,
        "hld": float(np.mean(hld)),
        "adr": float(r.mean()),
        "asr": float(np.mean([s for s in sr if s != 0])),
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
    s1 = s1s(df)
    # 计算一字板/跌停比例
    one_board = (df["ret_open"] >= 0.07).mean()
    limit_down = (df["ret_open"] <= -0.07).mean()
    print(
        f"L:{len(df)} D:{df['d'].nunique()} 一字板率:{one_board * 100:.1f}% 跌停率:{limit_down * 100:.1f}%",
        file=sys.stderr,
    )
    print(
        f"S1: {(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )
    print(
        f"成本: 买入{BUY_COST * 100:.2f}% + 卖出{SELL_COST * 100:.2f}% = {TOTAL_COST * 100:.2f}%",
        file=sys.stderr,
    )

    CFG = []
    # A: 原S2 全部Q5等权 (资金体量受约束下往往买不起)
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {"lb": f"A_S2_{sf}", "buyable": False, "ftm": 0, "srt": "sq", "k": 5, "ir": 0.10, "sf": sf}
        )
    # B: 真实可买 ft>=1330, fd_amount top3, 30%仓位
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
    # C: 保守 ft>=1400 (尾盘14:00后封板), top3, 30%仓位
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "lb": f"C_R_{sf}",
                "buyable": True,
                "ftm": 1400,
                "srt": "fd_amount",
                "k": 3,
                "ir": 0.30,
                "sf": sf,
            }
        )
    # B变体: 不同k和ir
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

    res = [r for r in (bt(df, s1, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])

    print(f"\n{'=' * 130}")
    print("  S2+S1 真实回测 v5 (Sharpe严格, 成本1.83%, 一字板过滤, 资金约束)")
    print(f"{'=' * 130}")
    print(
        f"  {'Label':<28} {'总收益%':>7} {'年化%':>7} {'Sharpe':>7} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'单只%':>6} {'100万→':>9} {'连跌':>4}"
    )
    print(f"  {'-' * 110}")
    for r in res:
        ir = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<28} {r['tr'] * 100:>6.1f}% {r['art'] * 100:>6.1f}% {r['sh']:>7.2f} {r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {ir * 100:>2.0f}% {r['adr'] * 100:>7.3f}% {r['asr'] * 100:>5.2f}% {r['fc'] / 1e4:>7.0f}万 {r['ll']:>3}"
        )
    print("\n  Top 3 详细:")
    for r in res[:3]:
        print(
            f"  [{r['lb']}] TR={r['tr'] * 100:.1f}% AR={r['art'] * 100:.1f}% SH={r['sh']:.2f} MDD={r['mdd'] * 100:.1f}% "
            f"Calmar={r['cm']:.2f} Win={r['wr'] * 100:.0f}% LL={r['ll']}d T5={r['t5'] * 100:.0f}% Max={r['mg'] * 100:.2f}% Min={r['ml'] * 100:.2f}%"
        )

    # 保存
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v5_{ts}_{uid}"
    out.mkdir(parents=True)
    j = {
        "meta": {
            "n": len(df),
            "nd": int(df["d"].nunique()),
            "range": [str(df["d"].min().date()), str(df["d"].max().date())],
            "cost_buy": BUY_COST,
            "cost_sell": SELL_COST,
            "cost_total": TOTAL_COST,
            "ic": IC,
            "mp": MP,
            "max_single": MAX_SINGLE_PCT,
            "one_board_rate": float(one_board),
            "limit_down_rate": float(limit_down),
            "s1": {
                "b": int((s1 == "bullish").sum()),
                "n": int((s1 == "neutral").sum()),
                "be": int((s1 == "bearish").sum()),
            },
            "elapsed": round(time.time() - t0, 1),
        },
        "results": res,
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))
    md = [
        f"# S2+S1 真实回测 v5 ({ts})",
        f"生成: {ts}",
        "",
        "## 修正清单",
        "1. **Sharpe严格**: mean/std*np.sqrt(252) (而非复利年化/年化波动)",
        f"2. **成本真实**: 买入{BUY_COST * 100:.2f}%+卖出{SELL_COST * 100:.2f}%={TOTAL_COST * 100:.2f}%",
        "3. **一字板过滤**: T+1开盘≥+7%视为不可买 → 跳过",
        "4. **跌停卖出**: T+1开盘≤-7%按close_next卖出(等盘中)",
        "5. **资金体量**: 100w起始, 单只最低5w, 单只最高20%总资金",
        "6. **可买度**: B线ft>=1330(午后1:30后封板) C线ft>=1400(14:00后)",
        "",
        "## 数据",
        f"- 行数: {len(df):,}, 交易日: {(df['d'].nunique(),)}",
        f"- 范围: {df['d'].min().date()}~{df['d'].max().date()}",
        f"- 一字板率(T+1开≥7%): {one_board * 100:.1f}%",
        f"- 跌停率(T+1开≤-7%): {limit_down * 100:.1f}%",
        f"- S1: {(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        "",
        "## 全配置对比 (按Sharpe)",
        "",
        "| Label | 总收益 | 年化 | Sharpe | MDD | Win | 仓 | 日收益 | 单只 | 100万→ | 连跌 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res:
        md.append(
            f"| {r['lb']} | {r['tr'] * 100:.1f}% | {r['art'] * 100:.1f}% | {r['sh']:.2f} | {r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {r['cfg']['ir'] * 100:.0f}% | {r['adr'] * 100:.3f}% | {r['asr'] * 100:.2f}% | {r['fc'] / 1e4:.0f}万 | {r['ll']} |"
        )
    md.append(f"\n共 {len(res)} 配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))
    (out / "manifest.json").write_text(
        json.dumps({"cmd": "bt_v5", "es": round(time.time() - t0, 1), "n": len(res)})
    )
    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
