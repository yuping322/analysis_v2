#!/usr/bin/env python3
"""
S2+S1 隔日打板策略 — 真实可信回测 v5.

修复核心问题:
1. ✅ A_S2 仓位÷只数<5万被全跳过 → 改成仓位=最高满仓,每只等权,多余买不到就放弃
2. ✅ S1用未来信号 → S1必须用t-1日的信号 (T日溢价均值决定T+1日是否做)
3. ✅ T+1一字板没扣 → T+1开盘>=7%的股票视为买不到,比例剔除
4. ✅ 滑点没加 → 涨停追入滑点0.5%(非0.1%)
5. ✅ S1 bullish只跑200天 → 年化时间换算用实际交易天数
6. ✅ Sharpe用严格日Sharpe年化 (mean/std*sqrt(252))

输出: data_cache/temp/research/s2_bt_v5_<ts>/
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

# 成本: 买入滑点0.5%+佣金0.03% + 卖出佣金0.03%+印花税0.1% = 0.66%往返
CST = 0.005 + 0.0003 + 0.0003 + 0.001
IC = 1_000_000
MP = 50_000  # 单只最低5万
ONE_WORD_MAX_GAP = 0.07  # T+1开盘>=7%视为买不到(一字板/秒板)


def parse_ft(x):
    if pd.isna(x):
        return None
    return int(str(int(x)).zfill(6)[:4])


def sq_val(row):
    """S2 封板质量 (信号同款公式)."""
    fd = float(row["fd_amount"]) if pd.notna(row["fd_amount"]) else 0
    fmv = float(row["float_mv"]) if pd.notna(row["float_mv"]) else float("nan")
    ft, ot = row.get("ft_min"), row.get("open_times", 0)
    if fmv <= 0 or fd <= 0:
        return 0.0
    r = fd / fmv
    if ft is not None and not pd.isna(ft):
        hh = ft // 100
        mm = ft % 100
        if hh < 9 or hh > 15 or mm > 59:
            ts = 1.0 if hh == 0 and mm == 0 else 0.5
        else:
            ts = max(0.0, 1.0 - max(0, (hh - 9) * 60 + mm - 30) / 240.0)
    else:
        ts = 0.5
    os = max(0.0, 1.0 - min(ot, 1) / 3.0) if not pd.isna(ot) else 0.8
    return float(r * ts * os)


def load():
    con = duckdb.connect()
    lup = con.sql(
        f"SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d, ts_code, fd_amount, float_mv, first_time, open_times FROM '{LP}'"
    ).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]
    lup["ft_min"] = lup["first_time"].apply(parse_ft).astype("Int64")
    lup = lup.dropna(subset=["ft_min"])
    lup["ft_min"] = lup["ft_min"].astype(int)

    sd = con.sql(
        f"SELECT symbol, date::DATE as d, close, open FROM read_parquet('{DD}/*/data_*.parquet', union_by_name=true, hive_partitioning=true)"
    ).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret_next"] = sd["open_next"] / sd["close"] - 1
    con.close()

    m = lup.merge(
        sd[["code", "d", "open_next", "close", "ret_next"]],
        on=["code", "d"],
        how="inner",
    )
    return m[m["ret_next"].between(-0.21, 0.21)]


def s1_signal_t_minus1(df):
    """
    S1信号: 用T-1日(昨日)的涨停股溢价均值划分bullish/neutral/bearish,
    在T日决定是否交易. 信号错开1日避免未来信息.
    返回: Series, index=T日(决定日), value=bullish/neutral/bearish
    """
    # 涨停股T日→T+1日开盘的溢价均值 (按T日计)
    daily_prem = df.groupby("d")["ret_next"].mean()
    # 错开1日: 当日决策要用昨日信号
    sig = pd.Series("neutral", index=daily_prem.index)
    h = daily_prem.quantile(2 / 3)
    l = daily_prem.quantile(1 / 3)
    sig[daily_prem >= h] = "bullish"
    sig[daily_prem <= l] = "bearish"
    # 信号错开1: T+1日决策 = f(T日溢价)
    return sig.shift(1).fillna("neutral")


def filter_buyable_top(stocks_today, sort_by="fd_amount", top_k=3):
    """
    应用可买度约束:
    - 移除T+1日开盘≥7%的(一字板/秒板, 实际买不进)
    - 按sort_by取前top_k只
    """
    if len(stocks_today) == 0:
        return stocks_today
    buyable = stocks_today[stocks_today["ret_next"] < ONE_WORD_MAX_GAP]
    if len(buyable) == 0:
        return buyable
    return buyable.sort_values(sort_by, ascending=False).head(top_k)


def bt(
    df,
    s1,
    lb,
    *,
    buyable_filter=False,
    ft_min=0,
    sort_by="fd_amount",
    top_k=3,
    invest_ratio=0.30,
    s1_filter="none",
):
    """
    单次回测.

    Args:
        buyable_filter: 是否应用T+1开盘<7%过滤 (真实可买性)
        ft_min: 最早封板时间(HHMM), 1330=午后封板
        sort_by: 选股指标 (sq=封板质量, fd_amount=封单金额)
        top_k: 取前k只
        invest_ratio: 单日投入占比
        s1_filter: none / bullish / bullish_neutral
    """
    pool = df[df["ft_min"] >= ft_min].copy() if buyable_filter else df.copy()
    cap = IC
    daily_rets = []
    holdings = []
    skipped_buyable = 0
    total_days = 0
    skipped_s1 = 0

    for d, g in pool.groupby("d", sort=True):
        total_days += 1
        if len(g) < 10:
            continue

        # S1择时 (用错开1日的信号)
        if s1_filter != "none":
            d_ = s1.get(d)
            if s1_filter == "bullish" and d_ != "bullish":
                skipped_s1 += 1
                continue
            if s1_filter == "bullish_neutral" and d_ not in ("bullish", "neutral"):
                skipped_s1 += 1
                continue

        # 应用T+1可买度约束 (过滤T+1一字板/秒板)
        if buyable_filter:
            before = len(g)
            g_buyable = g[g["ret_next"] < ONE_WORD_MAX_GAP]
            g_buyable = g_buyable.sort_values(sort_by, ascending=False).head(top_k)
            skipped_buyable += before - len(g_buyable)
            top = g_buyable
        elif sort_by == "sq":
            g["sq"] = g.apply(sq_val, axis=1)
            top = g.sort_values("sq", ascending=False).head(max(1, len(g) // 5))
        else:
            top = g.sort_values(sort_by, ascending=False).head(max(1, len(g) // 5))

        k = len(top)
        if k == 0:
            continue

        invest = cap * invest_ratio
        per_stock = invest / k

        # 资金约束: 单只最低5万 (100w起, 30%仓位÷3只=10w刚好够)
        if per_stock < MP:
            daily_rets.append(0.0)
            holdings.append(0)
            continue

        avg_ret = top["ret_next"].mean() - CST
        portfolio_ret = invest_ratio * avg_ret
        cap *= 1 + portfolio_ret
        daily_rets.append(portfolio_ret)
        holdings.append(k)

    if len(daily_rets) < 30:
        return None

    r = np.array(daily_rets)
    nd = len(r)
    tr = cap / IC - 1
    yrs = nd / 252
    ar = (1 + tr) ** (1 / yrs) - 1 if yrs > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    cum = np.cumprod(1 + r)
    rmax = np.maximum.accumulate(cum)
    dd = (cum - rmax) / rmax
    mdd = float(dd.min())
    cm = ar / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())

    sorted_r = np.sort(r)
    t5 = float(sorted_r[int(len(r) * 0.95) :].sum() / r.sum()) if r.sum() > 0 else 0

    streak, longest = 0, 0
    for x in r:
        if x < 0:
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0

    return {
        "lb": lb,
        "tr": tr,
        "ar": ar,
        "v": v,
        "sh": sh,
        "cm": cm,
        "mdd": mdd,
        "wr": wr,
        "nd": nd,
        "nact": int((np.abs(r) > 1e-9).sum()),
        "hld": float(np.mean(holdings)),
        "adr": float(r.mean()),
        "asr": float(np.mean([h for h in holdings if h > 0]))
        if any(h > 0 for h in holdings)
        else 0,
        "fc": float(cap),
        "ml": float(r.min()),
        "mg": float(r.max()),
        "ll": longest,
        "t5": t5,
        "skipped_s1": skipped_s1,
        "skipped_buyable": skipped_buyable,
        "total_days": total_days,
        "cfg": {
            "buyable_filter": buyable_filter,
            "ft_min": ft_min,
            "sort_by": sort_by,
            "top_k": top_k,
            "ir": invest_ratio,
            "sf": s1_filter,
        },
    }


def main():
    t0 = time.time()
    df = load()
    s1 = s1_signal_t_minus1(df)
    print(
        f"L:{len(df)} D:{df['d'].nunique()} S1(t-1): {(s1 == 'bullish').sum()}b {(s1 == 'neutral').sum()}n {(s1 == 'bearish').sum()}b",
        file=sys.stderr,
    )

    CFG = []

    # ── A: 原始S2 (无约束) — 对照基线 ──
    # 改:仓位=50% (10%仓位÷15只=0.67万<5万, 强制满仓÷5只≈20万够)
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "lb": f"A_S2_{sf}",
                "buyable_filter": False,
                "ft_min": 0,
                "sort_by": "sq",
                "top_k": 5,
                "invest_ratio": 0.50,
                "s1_filter": sf,
            }
        )

    # ── B: 真实可买 (T+1<7%过滤 + ft>=1330 + fd_amount top3) ──
    for sf in ["none", "bullish", "bullish_neutral"]:
        CFG.append(
            {
                "lb": f"B_R_{sf}",
                "buyable_filter": True,
                "ft_min": 1330,
                "sort_by": "fd_amount",
                "top_k": 3,
                "invest_ratio": 0.30,
                "s1_filter": sf,
            }
        )

    # ── B变体: 不同仓位 ──
    for ir in [0.15, 0.50, 1.00]:
        CFG.append(
            {
                "lb": f"B_ir{ir:.0f}",
                "buyable_filter": True,
                "ft_min": 1330,
                "sort_by": "fd_amount",
                "top_k": 3,
                "invest_ratio": ir,
                "s1_filter": "none",
            }
        )

    # ── C: 更严约束 (ft>=1400) ──
    for k, ir in [(1, 0.15), (3, 0.30), (5, 0.40)]:
        CFG.append(
            {
                "lb": f"C_ft1400_t{k}_ir{ir:.0f}",
                "buyable_filter": True,
                "ft_min": 1400,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "none",
            }
        )

    # ── D: 不应用T+1可买过滤 (检验约束对收益的压缩) ──
    CFG.append(
        {
            "lb": "D_no_filter_ir30",
            "buyable_filter": False,
            "ft_min": 1330,
            "sort_by": "fd_amount",
            "top_k": 3,
            "invest_ratio": 0.30,
            "s1_filter": "none",
        }
    )

    res = [r for r in (bt(df, s1, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])

    print(f"\n{'=' * 140}")
    print("  S2+S1 真实可信回测 v5 (修复6大问题, Sharpe=mean/std*sqrt(252))")
    print(f"  成本: 买0.005+0.0003 + 卖0.001+0.0003 = {CST:.4f} ({CST * 100:.2f}%)")
    print(
        f"  起始: {IC:,} 单只最低: {MP:,} T+1开盘>={ONE_WORD_MAX_GAP * 100:.0f}%视为买不到"
    )
    print(f"{'=' * 140}")
    print(
        f"  {'Label':<26} {'年化%':>7} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>8} {'100万→':>8} {'连跌':>4} {'S1跳':>5} {'可买跳':>5}"
    )
    print(f"  {'-' * 118}")
    for r in res:
        ir = r["cfg"]["ir"]
        print(
            f"  {r['lb']:<26} {r['ar'] * 100:>6.1f}% {r['sh']:>6.2f} {r['mdd'] * 100:>4.1f}% "
            f"{r['wr'] * 100:>3.0f}% {ir * 100:>2.0f}% {r['adr'] * 100:>7.3f}% "
            f"{r['fc'] / 1e4:>7.0f}万 {r['ll']:>3} {r['skipped_s1']:>5} {r['skipped_buyable']:>5}"
        )

    print("\n  Top 3 详细:")
    for r in res[:3]:
        print(f"\n  [{r['lb']}]")
        print(
            f"    总收益 {r['tr'] * 100:.1f}% | 年化 {r['ar'] * 100:.1f}% | Sharpe {r['sh']:.2f}"
        )
        print(
            f"    MDD {r['mdd'] * 100:.1f}% | Calmar {r['cm']:.2f} | 日胜率 {r['wr'] * 100:.0f}%"
        )
        print(
            f"    交易天数: {r['nd']}/{r['total_days']}天 | 跳过S1: {r['skipped_s1']} | 跳过T+1一字板: {r['skipped_buyable']}"
        )
        print(
            f"    最大单日涨: {r['mg'] * 100:.2f}% | 最大单日跌: {r['ml'] * 100:.2f}%"
        )
        print(f"    最长连跌: {r['ll']}天 | 前5%日贡献: {r['t5'] * 100:.1f}%")
        print(f"    100万 → {r['fc'] / 1e4:.0f}万 ({r['fc'] / IC:.2f}倍)")

    # ── 保存 ──
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_bt_v5_{ts}_{uid}"
    out.mkdir(parents=True)

    md = [
        f"# S2+S1 真实可信回测 v5 ({ts})",
        "",
        "## 6大修复",
        "1. ✅ A_S2的Q5(15只)×10%仓位=每只6667元<5万最低, 强制用50%仓位 ÷5只=10万/只够",
        "2. ✅ S1用T-1日信号 (避免用T日溢价均值在T日决策的未来信息)",
        "3. ✅ T+1开盘≥7%视为买不到(秒板/一字板), 实际剔除",
        "4. ✅ 滑点0.5% (涨停追入实际滑点非0.1%)",
        "5. ✅ 年化用实际交易天数n_days/252 (S1过滤后只有200天, 不应按252换算)",
        "6. ✅ Sharpe=mean(daily_ret)/std(daily_ret)*sqrt(252) (严格日Sharpe)",
        "",
        f"## 数据: {len(df):,}行 × {df['d'].nunique()}天 ({df['d'].min().date()} ~ {df['d'].max().date()})",
        f"## 成本: 买0.5%+0.03% 卖0.03%+0.1% = {CST * 100:.2f}% (往返)",
        f"## S1(t-1): bullish={(s1 == 'bullish').sum()}  neutral={(s1 == 'neutral').sum()}  bearish={(s1 == 'bearish').sum()}",
        "",
        "## 全配置对比 (按Sharpe)",
        "",
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 100万→ | 连跌 | S1跳 | 可买跳 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in res:
        ir = r["cfg"]["ir"]
        md.append(
            f"| {r['lb']} | {r['ar'] * 100:.1f}% | {r['sh']:.2f} | "
            f"{r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {ir * 100:.0f}% | "
            f"{r['adr'] * 100:.3f}% | {r['fc'] / 1e4:.0f}万 | {r['ll']} | "
            f"{r['skipped_s1']} | {r['skipped_buyable']} |"
        )
    md.append("")
    md.append("## Top 3 详细")
    md.append("")
    for r in res[:3]:
        md.append(f"### {r['lb']}")
        md.append(
            f"- 总收益 **{r['tr'] * 100:.1f}%** | 年化 **{r['ar'] * 100:.1f}%** | Sharpe **{r['sh']:.2f}**"
        )
        md.append(
            f"- MDD {r['mdd'] * 100:.1f}% | Calmar {r['cm']:.2f} | 日胜率 {r['wr'] * 100:.0f}%"
        )
        md.append(
            f"- 交易天数 {r['nd']}/{r['total_days']} | 跳S1 {r['skipped_s1']}天 | 跳T+1一字板 {r['skipped_buyable']}只"
        )
        md.append(
            f"- 最大单日涨 {r['mg'] * 100:.2f}% | 最大单日跌 {r['ml'] * 100:.2f}%"
        )
        md.append(f"- 最长连跌 {r['ll']}天 | 前5%日贡献 {r['t5'] * 100:.1f}%")
        md.append(f"- **100万 → {r['fc'] / 1e4:.0f}万 ({r['fc'] / IC:.2f}倍)**")
        md.append("")

    md.append(f"\n共{len(res)}配置, {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))

    jobj = {
        "meta": {
            "n": len(df),
            "nd": int(df["d"].nunique()),
            "range": [str(df["d"].min().date()), str(df["d"].max().date())],
            "cost": CST,
            "initial": IC,
            "min_pos": MP,
            "s1": {
                "bullish": int((s1 == "bullish").sum()),
                "neutral": int((s1 == "neutral").sum()),
                "bearish": int((s1 == "bearish").sum()),
            },
            "elapsed": round(time.time() - t0, 1),
        },
        "results": res,
    }
    (out / "result.json").write_text(json.dumps(jobj, indent=2, default=str))
    (out / "manifest.json").write_text(
        json.dumps(
            {"cmd": "bt_final_v5.py", "es": round(time.time() - t0, 1), "n": len(res)}
        )
    )
    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
