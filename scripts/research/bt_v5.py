#!/usr/bin/env python3
"""S2+S1 真实打板回测 v5 — 全修复."""

from __future__ import annotations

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

# ── 真实成本模型 ────────────────────────────────────────────────────────────
# 买入: 滑点 0.3% + 佣金 0.03% = 0.33%
# 卖出: 佣金 0.03% + 印花税 0.1% = 0.13%
# 总往返: 0.46%
# 额外: T+1 一字板 (open_next ≥ close*1.07) 买不到, 收益为 0
COST_BUY = 0.0030 + 0.0003
COST_SELL = 0.0003 + 0.001
TOTAL_COST = COST_BUY + COST_SELL  # 0.46%
INITIAL_CAPITAL = 1_000_000
MIN_POSITION = 50_000  # 单只最低 5 万
ONE_WORD_THRESHOLD = 0.07  # T+1 开盘 >= 7% 视为一字板买不到


def sq(row: pd.Series) -> float:
    """S2 封板质量 (同信号模块)."""
    fd = float(row["fd_amount"]) if not pd.isna(row["fd_amount"]) else 0.0
    fmv = float(row["float_mv"]) if not pd.isna(row["float_mv"]) else float("nan")
    ft = row.get("first_time")
    ot = row.get("open_times", 0)
    if fmv <= 0 or fd <= 0:
        return 0.0
    ratio = fd / fmv
    if ft is not None and not pd.isna(ft):
        try:
            s = str(int(ft)).zfill(6)
            hh, mm = int(s[:2]), int(s[2:4])
            if hh < 9 or hh > 15 or mm > 59:
                ts = 1.0 if hh == 0 and mm == 0 else 0.5
            else:
                delta = max(0, (hh - 9) * 60 + mm - 30)
                ts = max(0.0, 1.0 - delta / 240.0)
        except Exception:
            ts = 0.5
    else:
        ts = 0.5
    os = max(0.0, 1.0 - min(ot, 1) / 3.0) if not pd.isna(ot) else 0.8
    return float(ratio * ts * os)


def load_data() -> pd.DataFrame:
    """加载数据并拼接次日收益."""
    with duckdb.connect() as con:
        lup = con.sql(f"""
            SELECT STRPTIME(trade_date,'%Y%m%d')::DATE as d, ts_code,
                   fd_amount, float_mv, first_time, open_times
            FROM '{LP}'
        """).fetchdf()
        lup["d"] = pd.to_datetime(lup["d"])
        lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]
        lup["ft"] = (
            lup["first_time"]
            .apply(lambda x: int(str(int(x)).zfill(6)[:4]) if not pd.isna(x) else None)
            .astype("Int64")
        )
        lup = lup.dropna(subset=["ft"]).copy()
        lup["ft"] = lup["ft"].astype(int)

        sd = con.sql(f"""
            SELECT symbol, date::DATE as d, close, open, high, low
            FROM read_parquet('{DD}/*/data_*.parquet',
                union_by_name=true, hive_partitioning=true)
        """).fetchdf()
        sd["d"] = pd.to_datetime(sd["d"])
        sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
        sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
        sd["open_next"] = sd.groupby("code")["open"].shift(-1)
        sd["high_next"] = sd.groupby("code")["high"].shift(-1)
        sd["low_next"] = sd.groupby("code")["low"].shift(-1)
        sd["ret"] = sd["open_next"] / sd["close"] - 1

    m = lup.merge(
        sd[["code", "d", "open_next", "close", "ret"]], on=["code", "d"], how="inner"
    )
    m = m[m["ret"].between(-0.21, 0.21)].copy()
    m["sq"] = m.apply(sq, axis=1)
    # 排除 T+1 一字板 (这部分我们无法买到)
    return m[m["ret"] < ONE_WORD_THRESHOLD].copy()


def s1_signal(df: pd.DataFrame, window=60) -> pd.Series:
    """滚动S1 (无未来函数)."""
    d = df.groupby("d")["ret"].mean().sort_index()
    s = pd.Series("n", index=d.index)
    for i in range(window, len(d)):
        w = d.iloc[i - window : i]
        h, l = w.quantile(2 / 3), w.quantile(1 / 3)
        if d.iloc[i] >= h:
            s.iloc[i] = "b"
        elif d.iloc[i] <= l:
            s.iloc[i] = "b_"
    return s


def bt(
    df: pd.DataFrame,
    s1: pd.Series,
    label: str,
    *,
    real: bool = True,
    ftm: int = 1330,
    sort_by: str = "fd_amount",
    top_k: int = 3,
    invest_ratio: float = 0.30,
    s1_filter: str = "n",
) -> dict | None:
    """单次回测.

    Args:
        real: True = 真实可买 (ft >= ftm), False = 原始 S2 (全部 Q5)
    """
    pool = df[df["ft"] >= ftm].copy() if real else df.copy()
    cap = INITIAL_CAPITAL
    daily_rets = []
    skipped = 0

    for d, g in pool.groupby("d", sort=True):
        if len(g) < 10:
            continue
        if s1_filter != "n":
            x = s1.get(d)
            if s1_filter == "b" and x != "b":
                skipped += 1
                continue
            if s1_filter == "bn" and x not in ("b", "n"):
                skipped += 1
                continue
        g = g.sort_values(sort_by, ascending=False)
        if real:
            kk = min(top_k, len(g))
            top = g.head(kk)
        else:
            kk = max(1, len(g) // 5)
            top = g.head(kk)
        # 资金体量约束: 单只 >= MIN_POSITION
        per_stock = cap * invest_ratio / kk
        if per_stock < MIN_POSITION:
            daily_rets.append(0.0)
            skipped += 1
            continue
        avg_ret = top["ret"].mean() - TOTAL_COST
        port_ret = invest_ratio * avg_ret
        cap *= 1 + port_ret
        daily_rets.append(port_ret)

    if len(daily_rets) < 60:
        return None

    r = np.array(daily_rets)
    n = len(r)
    tr = cap / INITIAL_CAPITAL - 1
    # 年化按实际交易日
    art = (1 + tr) ** (252 / n) - 1 if n > 0 else 0
    v = r.std() * np.sqrt(252)
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    cum = np.cumprod(1 + r)
    rmax = np.maximum.accumulate(cum)
    dd = (cum - rmax) / rmax
    mdd = float(dd.min())
    cm = art / abs(mdd) if mdd != 0 else 0
    wr = float((r > 0).mean())
    sr = np.sort(r)
    t5 = float(sr[int(len(r) * 0.95) :].sum() / r.sum()) if r.sum() > 0 else 0
    st = lo = 0
    for x in r:
        if x < 0:
            st += 1
            lo = max(lo, st)
        else:
            st = 0
    return {
        "lb": label,
        "tr": tr,
        "art": art,
        "v": v,
        "sh": sh,
        "cm": cm,
        "mdd": mdd,
        "wr": wr,
        "nd": n,
        "adr": float(r.mean()),
        "fc": float(cap),
        "ll": lo,
        "t5": t5,
        "skp": skipped,
        "cfg": {
            "real": real, "ftm": ftm, "sort_by": sort_by, "k": top_k, "ir": invest_ratio, "sf": s1_filter
        },
    }


def main() -> None:
    t0 = time.time()
    df = load_data()
    s1 = s1_signal(df)
    ndf = df["d"].nunique()
    print(
        f"L:{len(df):,} D:{ndf} S1:{(s1 == 'b').sum()}b {(s1 == 'n').sum()}n",
        file=sys.stderr,
    )

    CFG = []
    for sf in ["n", "b", "bn"]:
        CFG.append(
            {
                "lb": f"A_{sf}",
                "real": False,
                "ftm": 0,
                "sort_by": "sq",
                "top_k": 5,
                "invest_ratio": 0.50,
                "s1_filter": sf,
            }
        )
        CFG.append(
            {
                "lb": f"B_{sf}",
                "real": True,
                "ftm": 1330,
                "sort_by": "fd_amount",
                "top_k": 3,
                "invest_ratio": 0.30,
                "s1_filter": sf,
            }
        )
    for k, ir in [(1, 0.20), (5, 0.40), (8, 0.50), (3, 1.0)]:
        CFG.append(
            {
                "lb": f"B_t{k}_ir{ir:.0f}",
                "real": True,
                "ftm": 1330,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "n",
            }
        )
    for k, ir in [(1, 0.20), (3, 0.30)]:
        CFG.append(
            {
                "lb": f"C_t{k}_ir{ir:.0f}",
                "real": True,
                "ftm": 1400,
                "sort_by": "fd_amount",
                "top_k": k,
                "invest_ratio": ir,
                "s1_filter": "n",
            }
        )

    res = [r for r in (bt(df, s1, **c) for c in CFG) if r]
    res.sort(key=lambda x: -x["sh"])

    print(f"\n{'=' * 145}")
    print(
        f"  S2+S1 真实回测 v5 (成本{TOTAL_COST:.2%}, 一字板过滤<{ONE_WORD_THRESHOLD:.0%})"
    )
    print(f"{'=' * 145}")
    h = f"  {'Label':<20} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>3} {'日收益%':>7} {'总收益%':>7} {'天数':>4} {'连跌':>3}"
    print(h)
    print(f"  {'-' * 95}")
    for r in res:
        ir = r["cfg"]["ir"]
        ok = "✅" if r["sh"] < 2.5 else ("⚠️" if r["sh"] < 6 else "❌")
        print(
            f"  {ok} {r['lb']:<18} {r['art'] * 100:>5.1f}% {r['sh']:>6.2f} "
            f"{r['mdd'] * 100:>4.1f}% {r['wr'] * 100:>3.0f}% {ir * 100:>2.0f}% "
            f"{r['adr'] * 100:>6.3f}% {r['tr'] * 100:>6.1f}% {r['nd']:>4} {r['ll']:>3}"
        )

    print("\n✅ = 可信 (<2.5)  ⚠️ = 偏高 (2.5-6)  ❌ = 不现实 (>6)")

    # 诊断: 过滤太多日子
    for r in res[:3]:
        print(
            f"\n  [{r['lb']}] TR={r['tr'] * 100:.1f}% AR={r['art'] * 100:.1f}% "
            f"Sharpe={r['sh']:.2f} MDD={r['mdd'] * 100:.1f}% Win={r['wr'] * 100:.0f}% "
            f"LL={r['ll']}d T5={r['t5'] * 100:.0f}% SKP={r['skp']}"
        )

    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OB / f"s2_v5_{ts}_{uid}"
    out.mkdir(parents=True)

    rows = [
        "# S2+S1 真实回测 v5",
        f"生成: {ts}",
        "",
        f"成本买{COST_BUY:.2%}+卖{COST_SELL:.2%}={'TOTAL_COST:.2%'} 一字板过滤<{ONE_WORD_THRESHOLD:.0%} S1滚动60天",
        f"数据:{len(df):,}行 {ndf}天 ✅<2.5可信 ⚠️2.5-6偏高 ❌>6不现实",
    ]
    rows.append("")
    rows.append(
        "| Label | 年化% | Sharpe | MDD% | Win% | 仓% | 日收益% | 总收益% | 天数 | 连跌 |"
    )
    rows.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in res:
        ir = r["cfg"]["ir"]
        rows.append(
            f"| {r['lb']} | {r['art'] * 100:.1f}% | {r['sh']:.2f} | "
            f"{r['mdd'] * 100:.1f}% | {r['wr'] * 100:.0f}% | {ir * 100:.0f}% | "
            f"{r['adr'] * 100:.3f}% | {r['tr'] * 100:.1f}% | {r['nd']} | {r['ll']} |"
        )
    (out / "report.md").write_text("\n".join(rows))

    j = {
        "meta": {
            "n": len(df),
            "nd": int(ndf),
            "cost_buy": COST_BUY,
            "cost_sell": COST_SELL,
            "ic": INITIAL_CAPITAL,
            "mp": MIN_POSITION,
            "s1": {
                "b": int((s1 == "b").sum()),
                "n": int((s1 == "n").sum()),
                "be": int((s1 == "b_").sum()),
            },
        },
        "results": res,
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))
    (out / "manifest.json").write_text(
        json.dumps({"cmd": "bt_v5", "es": round(time.time() - t0, 1), "n": len(res)})
    )
    print(f"\n→ {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
