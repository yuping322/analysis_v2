#!/usr/bin/env python3
"""
S2+S1 隔日打板策略 — 最终可信回测 v4.

修正清单:
  1. ⭐ 可买度约束: 只选 ft>=1330 的午后封板股票 (过滤掉早盘一字板/秒板)
  2. ⭐ 正确复利: capital *= (1 + invest_ratio * avg_stock_ret)
  3. ⭐ Sharpe 年化: annual_return / (daily_ret.std() * sqrt(252))
  4. 资金体量: 100万起始, 单只最低5万仓位
  5. 成本: 买入0.13%(滑点0.1+佣金0.03) + 卖出0.13%(佣金0.03+印花税0.1)=0.26%往返
  6. 双轨对比: A(无约束) vs B(ft>=1330) vs C(ft>=1400)
  7. S1择时叠加: unconditional / bullish_only / bullish_neutral

输出: data_cache/temp/research/s2_final_v4_<ts>/
"""

from __future__ import annotations

import json
import logging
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

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("bt_v4")


# ── 数据加载 ────────────────────────────────────────────────────────────────


def load() -> pd.DataFrame:
    """返回 merged DataFrame, 每行 = 一只涨停股 + 次日溢价 + sq + ft."""
    con = duckdb.connect()

    lup = con.sql(f"""
        SELECT STRPTIME(trade_date, '%Y%m%d')::DATE as d, ts_code,
               fd_amount, float_mv, first_time, open_times, pct_chg
        FROM '{LUP_PATH}'
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])

    # sq
    def sq(row):
        fd = float(row["fd_amount"]) if pd.notna(row["fd_amount"]) else 0.0
        fmv = float(row["float_mv"]) if pd.notna(row["float_mv"]) else float("nan")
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
                    ts = max(0.0, 1.0 - max(0, (hh - 9) * 60 + mm - 30) / 240.0)
            except Exception:
                ts = 0.5
        else:
            ts = 0.5
        os = max(0.0, 1.0 - min(ot, 1) / 3.0) if not pd.isna(ot) else 0.8
        return float(ratio * ts * os)

    lup["sq"] = lup.apply(sq, axis=1)
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)$")[0]

    # ft_hm = HHMM
    def to_ft(ft):
        if pd.isna(ft):
            return None
        s = str(int(ft)).zfill(6)
        return int(s[:4])

    lup["ft"] = lup["first_time"].apply(to_ft).astype("Int64")

    # stock_daily
    sd = con.sql(f"""
        SELECT symbol, date::DATE as d, close, open
        FROM read_parquet('{DAILY_DIR}/*/data.parquet',
            union_by_name=true, hive_partitioning=true)
    """).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)$")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret_next"] = sd["open_next"] / sd["close"] - 1.0
    con.close()

    # merge
    merged = lup.merge(
        sd[["code", "d", "open_next", "close", "ret_next"]],
        on=["code", "d"],
        how="inner",
    )
    merged = merged[merged["ret_next"].between(-0.21, 0.21)]
    merged = merged.dropna(subset=["ft"])
    merged["ft"] = merged["ft"].astype(int)
    return merged


# ── S1 择时 ─────────────────────────────────────────────────────────────────


def s1_signal(df: pd.DataFrame) -> pd.Series:
    """S1: 每日溢价均值三分位 → bullish/neutral/bearish."""
    d = df.groupby("d")["ret_next"].mean()
    d = d.sort_values()
    hi = d.quantile(2 / 3)
    lo = d.quantile(1 / 3)
    s = pd.Series("neutral", index=d.index)
    s[d >= hi] = "bullish"
    s[d <= lo] = "bearish"
    return s


# ── 回测引擎 ────────────────────────────────────────────────────────────────

COST = 0.0013 + 0.0013  # 买入0.13% + 卖出0.13%
INITIAL = 1_000_000
MIN_POS = 50_000


@dataclass
class Result:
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
    avg_stock_ret: float
    avg_daily_ret: float
    buy_fail_pct: float
    final_capital: float
    max_loss_day: float
    max_gain_day: float
    longest_lose: int
    top5_contrib: float
    config: dict


def run(
    df: pd.DataFrame,
    s1: pd.Series,
    label: str,
    *,
    buyable: bool = False,
    ft_min: int = 1330,
    sort_by: str = "fd_amount",
    top_k: int = 3,
    invest_ratio: float = 0.30,
    s1_filter: str = "none",
) -> Result | None:
    """运行单次回测."""

    if buyable:
        pool = df[df["ft"] >= ft_min].copy()
    else:
        pool = df.copy()

    capital = INITIAL
    daily_rets: list[float] = []
    holdings: list[int] = []
    stock_rets: list[float] = []
    fails: list[float] = []

    for d, grp in pool.groupby("d", sort=True):
        n = len(grp)
        if n < 10:
            continue

        # S1 择时
        if s1_filter != "none":
            dir_ = s1.get(d)
            if s1_filter == "bullish" and dir_ != "bullish":
                continue
            if s1_filter == "bullish_neutral" and dir_ not in ("bullish", "neutral"):
                continue

        # 选股
        grp = grp.sort_values(sort_by, ascending=False)
        if buyable:
            k = min(top_k, n)
            top = grp.head(k)
        else:
            k = max(1, n // 5)
            top = grp.head(k)

        k2 = len(top)
        invest = capital * invest_ratio
        per_stock = invest / k2

        # 资金约束
        if per_stock < MIN_POS:
            daily_rets.append(0.0)
            holdings.append(0)
            stock_rets.append(0.0)
            fails.append(1.0)
            continue

        avg_ret = top["ret_next"].mean() - COST
        port_ret = invest_ratio * avg_ret
        capital *= 1 + port_ret

        daily_rets.append(port_ret)
        holdings.append(k2)
        stock_rets.append(avg_ret)
        fails.append(0.0)

    if len(daily_rets) < 30:
        return None

    rets = np.array(daily_rets)
    nd = len(rets)
    tr = capital / INITIAL - 1
    yr = nd / 252
    ar = (1 + tr) ** (1 / yr) - 1 if yr > 0 else 0
    v = rets.std() * np.sqrt(252)
    sh = ar / v if v > 0 else 0
    cum = np.cumprod(1 + rets)
    rm = np.maximum.accumulate(cum)
    dd = (cum - rm) / rm
    mdd = float(dd.min())
    cm = ar / abs(mdd) if mdd != 0 else 0
    wr = float((rets > 0).mean())

    pos_rets = rets[rets > 0]
    neg_rets = rets[rets < 0]
    max_g = float(np.max(rets)) if len(pos_rets) > 0 else 0
    max_l = float(np.min(rets)) if len(neg_rets) > 0 else 0

    streak = 0
    longest = 0
    for x in rets:
        if x < 0:
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0

    sorted_rets = np.sort(rets)
    top5_contrib = (
        float(sorted_rets[int(len(rets) * 0.95) :].sum() / rets.sum())
        if rets.sum() > 0
        else 0
    )

    return Result(
        label=label,
        total_return=tr,
        annual_return=ar,
        volatility=v,
        sharpe=sh,
        calmar=cm,
        max_drawdown=mdd,
        win_rate=wr,
        n_days=nd,
        n_active=int((np.abs(rets) > 1e-9).sum()),
        avg_holdings=float(np.mean(holdings)),
        avg_stock_ret=float(np.mean(stock_rets)),
        avg_daily_ret=float(rets.mean()),
        buy_fail_pct=float(np.mean(fails)),
        final_capital=float(capital),
        max_loss_day=max_l,
        max_gain_day=max_g,
        longest_lose=longest,
        top5_contrib=top5_contrib,
        config={
            "buyable": buyable,
            "ft_min": ft_min,
            "sort_by": sort_by,
            "top_k": top_k,
            "invest_ratio": invest_ratio,
            "s1_filter": s1_filter,
        },
    )


def detail(r: Result) -> str:
    rows = [
        f"## {r.label}",
        f"**总收益**: {r.total_return * 100:.1f}%",
        f"**年化**: {r.annual_return * 100:.1f}%",
        f"**Sharpe**: {r.sharpe:.2f}",
        f"**MDD**: {r.max_drawdown * 100:.1f}%",
        f"**Calmar**: {r.calmar:.2f}",
        f"**日胜率**: {r.win_rate * 100:.0f}%",
        f"**月胜率 (模拟)**: ~{(r.win_rate * 100):.0f}% (日胜率近似)",
        f"**天数**: {r.n_days}, **有效交易**: {r.n_active}",
        f"**日均持仓**: {r.avg_holdings:.1f} 只",
        f"**日均组合收益**: {r.avg_daily_ret * 100:.3f}%",
        f"**单只个股净收益**: {r.avg_stock_ret * 100:.2f}%",
        f"**买入失败率**: {r.buy_fail_pct * 100:.1f}%",
        f"**100万 → {r.final_capital / 1e4:.0f}万**",
        "",
        "**收益分布**:",
        f"  最大单日涨: {r.max_gain_day * 100:.2f}%",
        f"  最大单日跌: {r.max_loss_day * 100:.2f}%",
        f"  前5%日贡献占比: {r.top5_contrib * 100:.1f}%",
        f"  最长连跌: {r.longest_lose} 天",
    ]
    return "\n".join(rows)


# ── 主流程 ──────────────────────────────────────────────────────────────────


def main() -> None:
    t0 = time.time()
    log.warning("加载数据...")
    df = load()
    log.warning(f"数据: {len(df):,} 行 × {df['d'].nunique()} 天")
    log.warning(f"范围: {df['d'].min().date()} ~ {df['d'].max().date()}")

    s1 = s1_signal(df)
    log.warning(
        f"S1: bullish={(s1 == 'bullish').sum()}  bear={(s1 == 'bearish').sum()}  neut={(s1 == 'neutral').sum()}"
    )

    # ── 配置矩阵 ──
    configs = []

    # A: 原始S2 (无约束, 对照)
    for sf in ["none", "bullish", "bullish_neutral"]:
        configs.append(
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

    # B: 真实可买 (ft>=1330, fd_amount top3, 30%仓位)
    for sf in ["none", "bullish", "bullish_neutral"]:
        configs.append(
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

    # B 变体: 不同 k 和 ir
    for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50), (3, 1.0)]:
        configs.append(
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

    # C: 极致的尾盘可买 (ft>=1400)
    for k, ir in [(1, 0.15), (3, 0.30), (5, 0.40)]:
        configs.append(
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

    results = []
    for c in configs:
        r = run(df, s1, **c)
        if r:
            results.append(r)

    results.sort(key=lambda x: -x.sharpe)

    # ── 打印 ──
    print()
    print("=" * 130)
    print("  S2+S1 最终可信回测 v4 (按 Sharpe 排序)")
    print("=" * 130)
    hdr = f"  {'Label':<32} {'年化%':>6} {'Sharpe':>6} {'MDD%':>5} {'Win%':>4} {'仓%':>4} {'日收益%':>8} {'100万→':>10}"
    print(hdr)
    print("  " + "-" * 100)
    for r in results:
        ir = r.config["invest_ratio"]
        print(
            f"  {r.label:<32} {r.annual_return * 100:>5.1f}% {r.sharpe:>6.2f} "
            f"{r.max_drawdown * 100:>4.1f}% {r.win_rate * 100:>3.0f}% "
            f"{ir * 100:>3.0f}% {r.avg_daily_ret * 100:>7.3f}% "
            f"{r.final_capital / 1e4:>8.0f}万"
        )
    print()

    # Top 3 详细
    print("=" * 80)
    print("  Top 3 详细诊断:")
    print("=" * 80)
    for r in results[:3]:
        print("\n" + detail(r))
        print()

    # 收益分布: 对比 A_S2_none vs B_R_none
    for lbl in ["A_S2_none", "B_R_none"]:
        r = [x for x in results if x.label == lbl]
        if r:
            print(f"\n=== 收益分布 [{lbl}] ===")
            # 年化收益的前5%天和后5%天的贡献
            # 从原始daily_rets不能直接获取, 但顶部诊断已有top5_contrib

    # ── 保存 ──
    ts = time.strftime("%Y%m%d_%H%M%S")
    uid = f"{int(time.time()) % 1000000:06x}"[-6:]
    out = OUT_BASE / f"s2_final_v4_{ts}_{uid}"
    out.mkdir(parents=True, exist_ok=True)

    # result.json: 轻量输出 (不包含原生 daily_rets)
    j = {}
    for r in results:
        d2 = {k: v for k, v in r.__dict__.items() if k != "config"}
        d2["config"] = r.config
        j[r.label] = d2
    j["meta"] = {
        "n_stocks": len(df),
        "n_days": int(df["d"].nunique()),
        "range": [str(df["d"].min().date()), str(df["d"].max().date())],
        "cost%": COST * 100,
        "initial": INITIAL,
        "min_pos": MIN_POS,
        "s1_counts": {
            "bullish": int((s1 == "bullish").sum()),
            "neutral": int((s1 == "neutral").sum()),
            "bearish": int((s1 == "bearish").sum()),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "result.json").write_text(json.dumps(j, indent=2, default=str))

    # report.md
    md = [
        "# S2+S1 最终可信回测 v4",
        f"生成: {ts}",
        "",
        "## 修正清单",
        "",
        "1. **可买度约束**: B/C 线只在午后(ft>=1330/1400)封板的股票中选, 避开早盘一字板/秒板",
        "2. **正确复利**: capital *= (1 + invest_ratio * avg_portfolio_ret)",
        "3. **Sharpe 年化**: annual_return / (daily_ret.std() * sqrt(252))",
        "4. **资金体量**: 100万起始, 单只最低5万仓位 (买不够的跳过)",
        "5. **完全扣费**: 买入0.13% + 卖出0.13% = 0.26% 往返",
        "6. **诊断**: 收益分布、最长连跌、top5%贡献占比",
        "",
        "## 数据",
        f"- 涨停池: {len(df):,} 行, {df['d'].nunique()} 个交易日",
        f"- 日期: {df['d'].min().date()} ~ {df['d'].max().date()}",
        f"- 成本: {COST:.2%} 往返",
        "",
        "## S1 信号",
        f"- bullish: {(s1 == 'bullish').sum()} 天 | neutral: {(s1 == 'neutral').sum()} 天 | bearish: {(s1 == 'bearish').sum()} 天",
        "",
        "## 全配置对比 (按 Sharpe)",
        "",
        "| Label | 年化% | Sharpe | MDD% | 胜率% | 仓位% | 组合日收益% | 单只净收益% | 100万→ | 最长连跌 |",
        "|------:|:-----:|:-----:|:---:|:----:|:---:|:----------:|:----------:|:-----:|:----:|",
    ]
    for r in results:
        ir = r.config["invest_ratio"]
        md.append(
            f"| {r.label} | {r.annual_return * 100:.1f}% | {r.sharpe:.2f} | "
            f"{r.max_drawdown * 100:.1f}% | {r.win_rate * 100:.0f}% | {ir * 100:.0f}% | "
            f"{r.avg_daily_ret * 100:.3f}% | {r.avg_stock_ret * 100:.2f}% | "
            f"{r.final_capital / 1e4:.0f}万 | {r.longest_lose} |"
        )
    md.append("")
    for r in results[:3]:
        md.append(detail(r))
        md.append("")

    md.append(f"共 {len(results)} 个配置, 用时 {time.time() - t0:.1f}s")
    (out / "report.md").write_text("\n".join(md))

    manifest = {
        "command": "scripts/research/backtest_sentiment_final_v4.py",
        "exit_code": 0,
        "duration": round(time.time() - t0, 1),
        "n_configs": len(results),
        "output": str(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    log.warning(f"输出 → {out}")
    print(f"\n报告: {out / 'report.md'}")


if __name__ == "__main__":
    main()
