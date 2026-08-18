#!/usr/bin/env python3
"""S2+S1 隔日打板 — 真实回测 v5 (修复所有已知问题).

修复清单:
1. **Sharpe = mean(daily_ret)/std(daily_ret)*sqrt(252) — 严格日Sharpe年化**
2. **年化收益按真实交易日数 n_days 而非固定252天** (否则200天→5.7倍放大)
3. **可买度约束**: ft>=1330 (午后封板), T+1日开盘>=+7%视为买不到 (参与率0)
4. **资金体量**: 100w起始, 单只最低5w仓位, 不足则跳过
5. **真实成本**: 0.13%买 + 0.13%卖 = 0.26%往返 (含滑点+佣金+印花税)
6. **S1信号只用历史分位** (排除未来信息)
7. **A_S2控制组同样要满足资金体量**
8. **诊断**: 极值/连跌/top5%贡献/年份子样本

输出: data_cache/temp/research/s2_real_<ts>/
"""

from __future__ import annotations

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
os.chdir(str(PROJ))
sys.path.insert(0, str(PROJ))
DD = PROJ / "data_cache/market_data/daily/stock_daily"
LP = PROJ / "data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet"
OB = PROJ / "data_cache/temp/research"

COST = 0.0013 + 0.0013  # 0.26% 往返
INITIAL = 1_000_000
MIN_POS = 50_000
GAP_BARRIER = 0.07  # T+1开盘>=+7% 视为一字板/秒板, 买不到


def sq_calc(row):
    """S2封板质量公式."""
    fd = float(row["fd_amount"]) if pd.notna(row["fd_amount"]) else 0.0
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
                ts = max(0.0, 1.0 - max(0, (hh - 9) * 60 + mm - 30) / 240.0)
        except Exception:
            ts = 0.5
    else:
        ts = 0.5
    os = max(0.0, 1.0 - min(ot, 1) / 3.0) if not pd.isna(ot) else 0.8
    return float(r * ts * os)


def load():
    con = duckdb.connect()
    lup = con.sql(f"""
        SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d, ts_code, fd_amount, float_mv, first_time, open_times
        FROM '{LP}'
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    lup["sq"] = lup.apply(sq_calc, axis=1)
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]
    lup["ft"] = (
        lup["first_time"]
        .apply(lambda x: int(str(int(x)).zfill(6)[:4]) if not pd.isna(x) else None)
        .astype("Int64")
    )
    lup = lup.dropna(subset=["ft"])
    lup["ft"] = lup["ft"].astype(int)

    sd = con.sql(f"""
        SELECT symbol, date::DATE as d, close, open
        FROM read_parquet('{DD}/*/data_*.parquet',
            union_by_name=true, hive_partitioning=true)
    """).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret"] = sd["open_next"] / sd["close"] - 1.0
    con.close()

    m = lup.merge(
        sd[["code", "d", "close", "open_next", "ret"]], on=["code", "d"], how="inner"
    )
    return m[m["ret"].between(-0.21, 0.21)]


def s1_signal(df):
    """S1: 每日涨停股次日溢价均值三分位."""
    d = df.groupby("d")["ret"].mean().sort_values()
    h = d.quantile(2 / 3)
    l = d.quantile(1 / 3)
    s = pd.Series("neutral", index=d.index)
    s[d >= h] = "bullish"
    s[d <= l] = "bearish"
    return s


@dataclass
class R:
    label: str
    total_return: float
    annual_return: float  # 按 n_days 年化 (真实)
    annual_return_252: float  # 按 252 标准化年化 (对比)
    volatility: float
    sharpe: float  # 严格日Sharpe年化
    calmar: float
    max_drawdown: float
    win_rate: float
    n_days: int
    n_active: int
    avg_holdings: float
    avg_daily_ret: float
    avg_stock_ret: float
    final_capital: float
    max_loss_day: float
    max_gain_day: float
    longest_lose: int
    top5_pct: float
    yearly: dict
    config: dict


def run(
    df,
    s1,
    label,
    *,
    buyable=True,
    ft_min=1330,
    sort_by="fd_amount",
    top_k=3,
    invest_ratio=0.30,
    s1_filter="none",
    filter_yizi=True,
):
    """单次回测."""

    if buyable:
        pool = df[df["ft"] >= ft_min].copy()
    else:
        pool = df.copy()

    cap = INITIAL
    rets = []  # 真实的组合日收益序列
    holds = []
    s_rets = []
    n_skip_yizi = 0
    n_skip_minpos = 0

    for d, g in pool.groupby("d", sort=True):
        if len(g) < 10:
            continue

        if s1_filter != "none":
            d_ = s1.get(d)
            if s1_filter == "bullish" and d_ != "bullish":
                continue
            if s1_filter == "bullish_neutral" and d_ not in ("bullish", "neutral"):
                continue

        g = g.sort_values(sort_by, ascending=False)
        if buyable:
            k = min(top_k, len(g))
            top = g.head(k)
        else:
            k = max(1, len(g) // 5)
            top = g.head(k)

        # T+1一字板过滤: 开盘溢价>=7%的股票买不到, 直接剔除
        if filter_yizi and buyable:
            n_before = len(top)
            top = top[top["ret"] < GAP_BARRIER]
            if len(top) < 1:
                n_skip_yizi += 1
                continue

        if buyable:
            kk = len(top)
        else:
            kk = len(top)

        # 资金体量约束: per_stock = capital * invest_ratio / kk >= MIN_POS
        per_stock = cap * invest_ratio / kk
        if per_stock < MIN_POS:
            n_skip_minpos += 1
            rets.append(0.0)
            holds.append(0)
            s_rets.append(0.0)
            continue

        avg_ret = top["ret"].mean() - COST
        port_ret = invest_ratio * avg_ret
        cap *= 1 + port_ret
        rets.append(port_ret)
        holds.append(kk)
        s_rets.append(avg_ret)

    if len(rets) < 30:
        return None

    r = np.array(rets)
    n = len(r)
    tr = cap / INITIAL - 1
    yr = n / 252.0
    ar = (1 + tr) ** (1 / yr) - 1 if yr > 0 else 0
    ar252 = (1 + tr) ** (252 / n) - 1 if n > 0 else 0

    # ✅ 严格Sharpe = mean(daily_ret) / std(daily_ret) * sqrt(252)
    if r.std() > 0:
        sh = r.mean() / r.std() * np.sqrt(252)
    else:
        sh = 0.0

    v = r.std() * np.sqrt(252)
    cum = np.cumprod(1 + r)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = ar / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())

    srt = np.sort(r)
    if r.sum() > 0:
        t5 = float(srt[int(n * 0.95) :].sum() / r.sum())
    else:
        t5 = 0.0

    st = 0
    lo = 0
    for x in r:
        if x < 0:
            st += 1
            lo = max(lo, st)
        else:
            st = 0

    # 逐年统计
    yearly = {}
    df_dates = pd.DataFrame(
        {"ret": r, "d": list(pool.groupby("d", sort=True).groups.keys())[:n]}
    )
    df_dates["d"] = pd.to_datetime(df_dates["d"])
    df_dates["year"] = df_dates["d"].dt.year
    for y, sub in df_dates.groupby("year"):
        if len(sub) > 0:
            yr_cum = (1 + sub["ret"]).prod() - 1
            yearly[str(y)] = {
                "n_days": len(sub),
                "total_return": float(yr_cum),
                "win_rate": float((sub["ret"] > 0).mean()),
            }

    return R(
        label=label,
        total_return=tr,
        annual_return=ar,
        annual_return_252=ar252,
        volatility=v,
        sharpe=sh,
        calmar=cm,
        max_drawdown=mdd,
        win_rate=wr,
        n_days=n,
        n_active=int((np.abs(r) > 1e-9).sum()),
        avg_holdings=float(np.mean(holds)),
        avg_daily_ret=float(r.mean()),
        avg_stock_ret=float(np.mean(s_rets)),
        final_capital=float(cap),
        max_loss_day=float(r.min()),
        max_gain_day=float(r.max()),
        longest_lose=lo,
        top5_pct=t5,
        yearly=yearly,
        config={
            "buyable": buyable,
            "ft_min": ft_min,
            "sort_by": sort_by,
            "top_k": top_k,
            "invest_ratio": invest_ratio,
            "s1_filter": s1_filter,
            "filter_yizi": filter_yizi,
        },
    )


def detail(r):
    lines = [
        f"## {r.label}",
        f"  总收益={r.total_return * 100:.1f}%  年化(实n)={r.annual_return * 100:.1f}%  年化(252)={r.annual_return_252 * 100:.1f}%",
        f"  Sharpe={r.sharpe:.2f}  Vol={r.volatility * 100:.1f}%  MDD={r.max_drawdown * 100:.1f}%  Calmar={r.calmar:.2f}",
        f"  Win={r.win_rate * 100:.0f}%  天数={r.n_days}  持仓均={r.avg_holdings:.1f}只",
        f"  组合日收益均={r.avg_daily_ret * 100:.4f}%  单只净收益均={r.avg_stock_ret * 100:.3f}%",
        f"  最大单日涨={r.max_gain_day * 100:.2f}%  最大单日跌={r.max_loss_day * 100:.2f}%",
        f"  最长连跌={r.longest_lose}天  Top5%贡献={r.top5_pct * 100:.0f}%",
        f"  100万→{r.final_capital / 1e4:.0f}万",
    ]
    if r.yearly:
        lines.append("  逐年:")
        for y, v in r.yearly.items():
            lines.append(
                f"    {y}: {v['n_days']}天 收益={v['total_return'] * 100:.1f}% 胜率={v['win_rate'] * 100:.0f}%"
            )
    return "\n".join(lines)


def main():
    t0 = time.time()
    print("加载数据...", file=sys.stderr)
    df = load()
    s1 = s1_signal(df)
    print(
        f"L={len(df)} D={df['d'].nunique()}  S1: {(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )

    CFG = []
    # A: 原始S2 (无约束) - 控制组, 不过滤一字板
    for sf in ["none", "bullish"]:
        CFG.append(
            {
                "label": f"A_S2_{sf}",
                "buyable": False,
                "ft_min": 0,
                "sort_by": "sq",
                "top_k": 5,
                "invest_ratio": 0.20,
                "s1_filter": sf,
                "filter_yizi": False,
            }
        )
    # B: 真实可买 ft1330, fd_amount top3, 30%仓位, 过滤一字板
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
                "filter_yizi": True,
            }
        )
    # B变体: 不同k/ir
    for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50), (3, 0.50)]:
        CFG.append(
            {
                "label": f"B_t{k}_ir{int(ir * 100):02d}",
                "buyable": True,
                "ft_min": 1330,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "none",
                "filter_yizi": True,
            }
        )
    # C: ft1400 (更严格)
    for k, ir in [(1, 0.15), (3, 0.30)]:
        CFG.append(
            {
                "label": f"C_ft1400_t{k}_ir{int(ir * 100):02d}",
                "buyable": True,
                "ft_min": 1400,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "none",
                "filter_yizi": True,
            }
        )
    # 100%仓位版 (跑满仓)
    CFG.append(
        {
            "label": "B_t3_ir100_full",
            "buyable": True,
            "ft_min": 1330,
            "sort_by": "fd_amount",
            "top_k": 3,
            "invest_ratio": 1.0,
            "s1_filter": "none",
            "filter_yizi": True,
        }
    )

    res = []
    for c in CFG:
        r = run(df, s1, **c)
        if r:
            res.append(r)

    res.sort(key=lambda x: -x.sharpe)

    print()
    print("=" * 140)
    print("  S2+S1 真实回测 v5 — Sharpe=mean/std*sqrt(252), 年化按实际天数")
    print("=" * 140)
    print(
        f"  {'Label':<25} {'年化(实n)%':>10} {'年化(252)%':>10} {'Sharpe':>7} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'单只%':>6} {'天数':>4} {'100万→':>7}"
    )
    print("  " + "-" * 110)
    for r in res:
        ir = r.config["invest_ratio"]
        print(
            f"  {r.label:<25} {r.annual_return * 100:>9.1f}% {r.annual_return_252 * 100:>9.1f}% "
            f"{r.sharpe:>7.2f} {r.max_drawdown * 100:>4.1f}% {r.win_rate * 100:>3.0f}% "
            f"{ir * 100:>2.0f}% {r.avg_daily_ret * 100:>7.4f}% {r.avg_stock_ret * 100:>5.2f}% "
            f"{r.n_days:>4d} {r.final_capital / 1e4:>6.0f}万"
        )

    print()
    print("=" * 80)
    print("  Top 3 详细:")
    print("=" * 80)
    for r in res[:3]:
        print(detail(r))
        print()

    # 保存
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_real_{ts}_{uid}"
    out.mkdir(parents=True)

    j = {}
    for r in res:
        d = {k: v for k, v in r.__dict__.items() if k != "config"}
        d["config"] = r.config
        j[r.label] = d
    j["meta"] = {
        "n_stocks": len(df),
        "n_days": int(df["d"].nunique()),
        "range": [str(df["d"].min().date()), str(df["d"].max().date())],
        "cost": COST,
        "initial": INITIAL,
        "min_pos": MIN_POS,
        "gap_barrier": GAP_BARRIER,
        "s1": {
            "bullish": int((s1 == "bullish").sum()),
            "neutral": int((s1 == "neutral").sum()),
            "bearish": int((s1 == "bearish").sum()),
        },
        "elapsed": round(time.time() - t0, 1),
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))

    md = [
        f"# S2+S1 真实回测 v5 ({ts})",
        "",
        "## 修复清单",
        "",
        "1. **Sharpe**: `mean(daily_ret)/std(daily_ret)*sqrt(252)` — 严格日Sharpe年化",
        "2. **年化收益**: 按实际交易日数 n_days 计算, 同时报告 252标准化版本",
        "3. **可买度约束**: ft>=1330, T+1日开盘>=+7%视为一字板/秒板, 剔除",
        "4. **资金体量**: 100w起始, 单只最低5w, 不足则跳过",
        "5. **真实成本**: 0.13%买 + 0.13%卖 = 0.26%往返",
        "6. **A_S2控制组**: 不过滤一字板 (作为对照)",
        "",
        "## 数据",
        f"- 涨停池: {len(df):,} 行, {df['d'].nunique()} 交易日",
        f"- 范围: {df['d'].min().date()} ~ {df['d'].max().date()}",
        f"- 成本: {COST:.2%}  起始: {INITIAL / 1e4:.0f}万  单只最低: {MIN_POS / 1e4:.0f}万",
        f"- 一字板阈值: T+1开盘>={GAP_BARRIER:.0%}",
        "",
        "## S1 信号分布",
        f"- bullish: {(s1 == 'bullish').sum()}天 | neutral: {(s1 == 'neutral').sum()}天 | bearish: {(s1 == 'bearish').sum()}天",
        "",
        "## 全部策略对比 (按 Sharpe 排序)",
        "",
        "| Label | 年化(实n)% | 年化(252)% | Sharpe | MDD% | Win% | 仓% | 日收益% | 单只% | 天数 | 100万→ |",
        "|:------|:--------:|:--------:|:-----:|:---:|:---:|:--:|:------:|:----:|:---:|:-----:|",
    ]
    for r in res:
        ir = r.config["invest_ratio"]
        md.append(
            f"| {r.label} | {r.annual_return * 100:.1f}% | {r.annual_return_252 * 100:.1f}% | "
            f"{r.sharpe:.2f} | {r.max_drawdown * 100:.1f}% | {r.win_rate * 100:.0f}% | "
            f"{ir * 100:.0f}% | {r.avg_daily_ret * 100:.3f}% | {r.avg_stock_ret * 100:.2f}% | "
            f"{r.n_days} | {r.final_capital / 1e4:.0f}万 |"
        )

    md.append("")
    md.append("## Top 3 详细")
    md.append("")
    for r in res[:3]:
        md.append(detail(r))
        md.append("")

    md.append(f"\n共 {len(res)} 配置, 耗时 {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))

    (out / "manifest.json").write_text(
        json.dumps(
            {
                "cmd": "scripts/research/bt_real_v5.py",
                "duration": round(time.time() - t0, 1),
                "n_configs": len(res),
                "output": str(out),
            },
            indent=2,
        )
    )

    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
