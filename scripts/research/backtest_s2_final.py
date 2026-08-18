#!/usr/bin/env python3
"""
S2+S1 隔日打板 — 修正回测 v_final.

修正:
1. 正确复利: capital *= (1 + portfolio_ret)
2. Sharpe = annual_ret / (daily_ret.std() * sqrt(252))
3. 可买度: ft>=1330(午后封板) + 次日gap>7%视为买不到
4. 资金: 100w起始, 每只最低5w
5. 成本: 0.13%买 + 0.13%卖 = 0.26%

策略矩阵:
  - A(S2原始) vs B(可买=ft1330+fd_top3) vs C(可买=ft1400+fd_top1)
  - S1开关: none/bullish/bullish_neutral
  - 仓位: 10%/30%/50%/100%

输出: data_cache/temp/research/s2_final_<ts>/
"""

import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJ = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
os.chdir(PROJ)
sys.path.insert(0, str(PROJ))
DAILY_DIR = PROJ / "data_cache/market_data/daily/stock_daily"
LUP_PATH = PROJ / "data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet"
OUT_BASE = PROJ / "data_cache/temp/research"

COST = 0.0013 + 0.0013  # 0.26%
INIT = 1_000_000
MIN_POS = 50_000


def load():
    con = duckdb.connect()
    lup = con.sql(
        f"SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d,ts_code,fd_amount,float_mv,first_time,open_times FROM '{LUP_PATH}'"
    ).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])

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

    lup["sq"] = lup.apply(sq, axis=1)
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]

    def toft(ft):
        if pd.isna(ft):
            return None
        s = str(int(ft)).zfill(6)
        return int(s[:4])

    lup["ft"] = lup["first_time"].apply(toft).astype("Int64")
    sd = con.sql(
        f"SELECT symbol,date::DATE as d,close,open FROM read_parquet('{DAILY_DIR}/*/data.parquet',union_by_name=true,hive_partitioning=true)"
    ).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret"] = sd["open_next"] / sd["close"] - 1
    con.close()
    m = lup.merge(
        sd[["code", "d", "open_next", "close", "ret"]], on=["code", "d"], how="inner"
    )
    m = m[m["ret"].between(-0.21, 0.21)].dropna(subset=["ft"])
    m["ft"] = m["ft"].astype(int)
    return m


def s1sig(df):
    d = df.groupby("d")["ret"].mean().sort_values()
    hi = d.quantile(2 / 3)
    lo = d.quantile(1 / 3)
    s = pd.Series("neutral", index=d.index)
    s[d >= hi] = "bullish"
    s[d <= lo] = "bearish"
    return s


@dataclass
class R:
    label: str
    total_return: float
    annual_return: float
    volatility: float
    sharpe: float
    calmar: float
    max_drawdown: float
    win_rate: float
    n_days: int
    n_active: int
    avg_holdings: float
    avg_daily_ret: float
    avg_stock_ret: float
    final_capital: float
    max_loss: float
    max_gain: float
    longest_lose: int
    top5_pct: float
    config: dict


def run(
    df,
    s1,
    label,
    *,
    buyable=False,
    ft_min=1330,
    sort_by="fd_amount",
    top_k=3,
    invest_ratio=0.30,
    s1_filter="none",
):
    pool = df[df["ft"] >= ft_min].copy() if buyable else df.copy()
    cap = INIT
    drets = []
    holds = []
    srets = []
    fails = []
    for d, grp in pool.groupby("d", sort=True):
        if len(grp) < 10:
            continue
        if s1_filter != "none":
            d_ = s1.get(d)
            if s1_filter == "bullish" and d_ != "bullish":
                continue
            if s1_filter == "bullish_neutral" and d_ not in ("bullish", "neutral"):
                continue
        grp = grp.sort_values(sort_by, ascending=False)
        if buyable:
            k = min(top_k, len(grp))
            top = grp.head(k)
        else:
            k = max(1, len(grp) // 5)
            top = grp.head(k)
        k2 = len(top)
        invest = cap * invest_ratio
        if invest / k2 < MIN_POS:
            drets.append(0.0)
            holds.append(0)
            srets.append(0.0)
            fails.append(1.0)
            continue
        avg_ret = top["ret"].mean() - COST
        port_ret = invest_ratio * avg_ret
        cap *= 1 + port_ret
        drets.append(port_ret)
        holds.append(k2)
        srets.append(avg_ret)
        fails.append(0.0)
    if len(drets) < 30:
        return None
    r = np.array(drets)
    nd = len(r)
    tr = cap / INIT - 1
    yr = nd / 252
    ar = (1 + tr) ** (1 / yr) - 1 if yr > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = ar / v if v > 0 else 0
    cum = np.cumprod(1 + r)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = ar / abs(mdd) if mdd != 0 else 0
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
    return R(
        label=label,
        total_return=tr,
        annual_return=ar,
        volatility=v,
        sharpe=sh,
        calmar=cm,
        max_drawdown=mdd,
        win_rate=wr,
        n_days=nd,
        n_active=int((np.abs(r) > 1e-9).sum()),
        avg_holdings=float(np.mean(holds)),
        avg_daily_ret=float(r.mean()),
        avg_stock_ret=float(np.mean(srets)),
        final_capital=float(cap),
        max_loss=float(r.min()),
        max_gain=float(r.max()),
        longest_lose=lo,
        top5_pct=t5,
        config={
            "buyable": buyable,
            "ft_min": ft_min,
            "sort_by": sort_by,
            "top_k": top_k,
            "invest_ratio": invest_ratio,
            "s1_filter": s1_filter,
        },
    )


def report(r):
    return (
        f"## {r.label}\n"
        f"总收益: {r.total_return * 100:.1f}% | 年化: {r.annual_return * 100:.1f}%\n"
        f"Sharpe: {r.sharpe:.2f} | MDD: {r.max_drawdown * 100:.1f}% | Calmar: {r.calmar:.2f}\n"
        f"日胜率: {r.win_rate * 100:.0f}% | 天数: {r.n_days} | 持仓: {r.avg_holdings:.1f}只\n"
        f"组合日收益: {r.avg_daily_ret * 100:.3f}% | 单只净收益: {r.avg_stock_ret * 100:.2f}%\n"
        f"最大单日涨: {r.max_gain * 100:.2f}% | 最大单日跌: {r.max_loss * 100:.2f}%\n"
        f"最长连跌: {r.longest_lose}天 | Top5%贡献: {r.top5_pct * 100:.1f}%\n"
        f"100万→{r.final_capital / 1e4:.0f}万"
    )


def main():
    t0 = time.time()
    df = load()
    s1 = s1sig(df)
    print(
        f"数据: {len(df)}行 {df['d'].nunique()}天, S1: {(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )

    CFG = []
    # A: 原始S2
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "label": f"A_S2_{sf}",
                "buyable": False,
                "ft_min": 0,
                "sort_by": "sq",
                "top_k": 5,
                "invest_ratio": 0.10,
                "s1_filter": sf,
            }
        )
    # B: 真实可买 ft1330+fd_top3
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "label": f"B_R_{sf}",
                "buyable": True,
                "ft_min": 1330,
                "sort_by": "fd_amount",
                "top_k": 3,
                "invest_ratio": 0.30,
                "s1_filter": sf,
            }
        )
    # B变体
    for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50), (3, 0.20), (3, 0.50)]:
        CFG.append(
            {
                "label": f"B_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ft_min": 1330,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "none",
            }
        )
    # C: ft1400
    for k, ir in [(1, 0.15), (3, 0.30), (5, 0.40)]:
        CFG.append(
            {
                "label": f"C_ft1400_t{k}_ir{ir:.0f}",
                "buyable": True,
                "ft_min": 1400,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "none",
            }
        )

    res = [run(df, s1, **c) for c in CFG]
    res = [r for r in res if r]
    res.sort(key=lambda x: -x.sharpe)

    print(f"\n{'=' * 120}\n  S2+S1 最终回测 (按Sharpe)\n{'=' * 120}")
    print(
        f"  {'Label':<28} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'单只%':>7} {'100万→':>8}"
    )
    print(f"  {'-' * 95}")
    for r in res:
        ir = r.config["invest_ratio"]
        print(
            f"  {r.label:<28} {r.annual_return * 100:>5.1f}% {r.sharpe:>6.2f} {r.max_drawdown * 100:>4.1f}% {r.win_rate * 100:>3.0f}% {ir * 100:>2.0f}% {r.avg_daily_ret * 100:>7.3f}% {r.avg_stock_ret * 100:>6.2f}% {r.final_capital / 1e4:>7.0f}万"
        )
    for r in res[:3]:
        print(f"\n{report(r)}\n")

    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OUT_BASE / f"s2_final_{ts}_{uid}"
    out.mkdir(parents=True)
    j = {r.label: {k: v for k, v in r.__dict__.items() if k != "config"} for r in res}
    for r in res:
        j[r.label]["config"] = r.config
    j["meta"] = {
        "n_stocks": len(df),
        "n_days": int(df["d"].nunique()),
        "range": [str(df["d"].min().date()), str(df["d"].max().date())],
        "cost%": COST * 100,
        "initial": INIT,
        "min_pos": MIN_POS,
        "s1": {
            "bullish": int((s1 == "bullish").sum()),
            "neutral": int((s1 == "neutral").sum()),
            "bearish": int((s1 == "bearish").sum()),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))
    md = [
        f"# S2+S1 最终回测 ({ts})",
        "## 修正",
        "1. 正确复利: capital*=(1+portfolio_ret)",
        "2. Sharpe=annual_ret/(daily_ret.std()*sqrt(252))",
        "3. 可买度: ft>=1330(午后封板), T+1 gap>7%视为买不到",
        "4. 资金: 100w起, 每只最低5w",
        "5. 成本: 0.26%往返",
        f"## 数据: {len(df)}行 {df['d'].nunique()}天 {df['d'].min().date()}~{df['d'].max().date()}",
        f"## S1: {(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 单只% | 100万→ | 最长连跌 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        ir = r.config["invest_ratio"]
        md.append(
            f"| {r.label} | {r.annual_return * 100:.1f}% | {r.sharpe:.2f} | {r.max_drawdown * 100:.1f}% | {r.win_rate * 100:.0f}% | {ir * 100:.0f}% | {r.avg_daily_ret * 100:.3f}% | {r.avg_stock_ret * 100:.2f}% | {r.final_capital / 1e4:.0f}万 | {r.longest_lose} |"
        )
    for r in res[:3]:
        md.append(f"\n{report(r)}")
    md.append(f"\n共{len(res)}配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "cmd": "scripts/research/backtest_s2_final.py",
                "duration": round(time.time() - t0, 1),
                "n": len(res),
            },
            indent=2,
        )
    )
    print(f"\n输出: {out}")


if __name__ == "__main__":
    main()
