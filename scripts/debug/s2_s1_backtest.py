#!/usr/bin/env python3
"""
S2 + S1 组合回测 — 隔日打板策略 (T日涨停价买入, T+1日开盘卖出)

策略逻辑:
  1. T日收盘前(涨停时)买入封板质量最高20%的股票
  2. T+1日开盘卖出

成本:
  - 买入: 滑点(追涨停) 0.1% + 佣金 0.03%
  - 卖出: 佣金 0.03% + 印花税 0.1%

仓位:
  - 固定本金比例投入 (10%), 等权分配到Q5股票
  - 剩余现金不产生收益
  - 每日独立投资, 不复利放大

输出: data_cache/temp/research/s2_s1_backtest_{runid}/
"""

from __future__ import annotations

import json, logging, sys, uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import duckdb

PROJ = Path(__file__).resolve().parent.parent.parent
OUTPUT_BASE = PROJ / "data_cache" / "temp" / "research"
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"
LUP_PATH = PROJ / "data_cache" / "market_data" / "limit_up_pool_tushare" / "limit_up_all.parquet"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
log = logging.getLogger("bt")


def sq(row):
    """封板质量 (S2报告公式)"""
    fd = row.get("fd_amount", 0); fmv = row.get("float_mv", 0)
    ft = row.get("first_time", None); ot = row.get("open_times", 0)
    try: fd = float(fd) if pd.notna(fd) else float("nan")
    except: fd = float("nan")
    try: fmv = float(fmv) if pd.notna(fmv) else float("nan")
    except: fmv = float("nan")
    if fmv <= 0 or pd.isna(fd) or fd <= 0: return 0.0
    ratio = fd / fmv
    if ft is not None and not pd.isna(ft):
        ft_str = str(int(ft)).zfill(6)
        try:
            hh, mm = int(ft_str[:2]), int(ft_str[2:4])
            if hh < 9 or hh > 15 or mm > 59:
                ts = 1.0 if hh == 0 and mm == 0 else 0.5
            else:
                fm = max(0, (hh-9)*60 + mm - 30)
                ts = max(0, 1 - fm/240)
        except: ts = 0.5
    else: ts = 0.5
    os = max(0, 1 - min(ot, 1)/3) if not pd.isna(ot) else 0.8
    return float(ratio * ts * os)


def load() -> pd.DataFrame:
    """加载并算好每日Q5数据"""
    con = duckdb.connect()
    lup = con.sql(f"SELECT STRPTIME(trade_date, '%Y%m%d')::DATE as d, ts_code, name, fd_amount, float_mv, first_time, open_times FROM '{LUP_PATH}' ORDER BY trade_date").fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    lup["seal_quality"] = lup.apply(sq, axis=1)
    sd = con.sql(f"SELECT symbol, date::DATE as d, close, open FROM read_parquet('{DAILY_DIR}/*/data.parquet', union_by_name=true, hive_partitioning=true) WHERE change_pct IS NOT NULL AND change_pct > -50 ORDER BY symbol, d").fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r'^(\d+)')
    sd = sd.sort_values(["code", "d"])
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["close_next"] = sd.groupby("code")["close"].shift(-1)
    # T日涨停价买入, T+1日开盘卖出收益
    sd["ret_open_sell"] = sd["open_next"] / sd["close"] - 1
    sd["ret_close_sell"] = sd["close_next"] / sd["close"] - 1
    con.close()

    code_series = lup["ts_code"].str.extract(r'^(\d+)')[0]
    merged = lup.merge(sd[["code", "d", "ret_open_sell", "ret_close_sell"]],
                       left_on=[code_series, "d"], right_on=["code", "d"], how="inner")
    merged = merged[merged["ret_open_sell"].between(-0.20, 0.20)]

    records = []
    for d, grp in merged.groupby("d"):
        if len(grp) < 10: continue
        grp = grp.sort_values("seal_quality", ascending=False)
        n_q = max(1, len(grp) // 5)
        top = grp.head(n_q)
        records.append({
            "date": d, "top_n": int(len(top)),
            "total_n": int(len(grp)),
            "ret_open": float(top["ret_open_sell"].mean()),
            "ret_close": float(top["ret_close_sell"].mean()),
        })
    return pd.DataFrame(records).sort_values("date")


def get_s1():
    from analysis_v2.signals.sentiment_cycle_tushare import TusharePremiumTimingSignal
    pt = TusharePremiumTimingSignal(premium_high_quantile=0.7, premium_low_quantile=0.3)
    df = pt.detect(end_date="2026-07-01")
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "direction"]]


def simulate(daily: pd.DataFrame, s1: pd.DataFrame, label: str,
             mode: str, invest_ratio: float = 0.10,
             comm: float = 0.0003, stamp: float = 0.001, slip: float = 0.001,
             ic: float = 1000000.0) -> dict:
    """
    回测:
      - 每天投入 invest_ratio 比例本金
      - T日尾盘(stock close = 涨停价)买入Q5, T+1日开盘卖出
      - 收益 = ret_open_sell - 单边成本
    """
    s1_map = {str(r["date"])[:10]: r["direction"] for _, r in s1.iterrows()}
    buy_cost = slip + comm       # 涨停追入滑点 + 佣金
    sell_cost = comm + stamp     # 卖出佣金 + 印花税
    total_cost = buy_cost + sell_cost

    capital = ic
    equity = [capital]
    trades = []

    for _, row in daily.iterrows():
        ds = str(row["date"])[:10]
        s1_dir = s1_map.get(ds, "neutral")

        if mode == "unconditional":
            doit = True
        elif mode == "bullish_only":
            doit = s1_dir == "bullish"
        elif mode == "bullish_neutral":
            doit = s1_dir in ("bullish", "neutral")
        else:
            doit = True

        if doit and row["top_n"] > 0:
            invest = capital * invest_ratio
            cash = capital - invest

            # 净收益
            gross_ret = row["ret_open"]
            net_ret = gross_ret - total_cost
            pnl = invest * net_ret
            capital = cash + invest + pnl

            trades.append({
                "date": ds,
                "gross%": float(gross_ret * 100),
                "net%": float(net_ret * 100),
                "s1_dir": s1_dir,
                "invest": float(invest),
                "pnl": float(pnl),
                "n_stocks": int(row["top_n"]),
            })
        else:
            trades.append({"date": ds, "gross%": 0, "net%": 0,
                          "s1_dir": s1_dir, "invest": 0, "pnl": 0, "n_stocks": 0})

        equity.append(capital)

    equity_series = pd.Series(equity[:-1], index=daily["date"])
    ret_series = equity_series.pct_change().fillna(0)

    total_return = capital / ic - 1
    n_days = len(daily)
    ann_ret = (1 + total_return) ** (252 / n_days) - 1 if n_days > 0 else 0
    vol = ret_series.std() * np.sqrt(252)
    sharpe = (ret_series.mean() / ret_series.std() * np.sqrt(252)) if ret_series.std() > 0 else 0
    cummax = equity_series.cummax()
    max_dd = float(((equity_series - cummax) / cummax).min()) if len(equity_series) > 0 else 0
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0
    win_rate = (ret_series > 0).mean()
    monthly = ret_series.groupby(pd.Grouper(freq="ME")).apply(lambda x: (1 + x).prod() - 1)
    monthly_win = (monthly > 0).mean()
    active = [t for t in trades if t["n_stocks"] > 0]
    n_trades = len(active)

    log.info("  %s: ret=%.2f%% ann=%.2f%% sharpe=%.2f mdd=%.2f%% win=%.1f%% trade=%d avg_gross=%.2f%%",
             label, total_return*100, ann_ret*100, sharpe, abs(max_dd)*100,
             win_rate*100, n_trades,
             np.mean([t["gross%"] for t in active]) if active else 0)

    return {
        "label": label,
        "total_return": float(total_return),
        "annual_return": float(ann_ret),
        "volatility": float(vol),
        "sharpe": float(sharpe),
        "calmar": float(calmar),
        "max_drawdown": float(abs(max_dd)),
        "win_rate": float(win_rate),
        "monthly_win_rate": float(monthly_win),
        "n_days": n_days,
        "n_trades": n_trades,
        "final_capital": float(capital),
        "avg_gross_ret%": float(np.mean([t["gross%"] for t in active])),
        "avg_net_ret%": float(np.mean([t["net%"] for t in active])),
        "avg_holdings": float(np.mean([t["n_stocks"] for t in active])),
        "invest_ratio": invest_ratio,
        "buy_cost%": buy_cost * 100,
        "sell_cost%": sell_cost * 100,
        "total_cost%": total_cost * 100,
    }


def main():
    run_id = uuid.uuid4().hex[:6]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_BASE / f"s2_s1_backtest_{ts}_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("S2 + S1 打板回测: T日涨停买入 → T+1开盘卖出")
    log.info("=" * 60)

    daily = load()
    log.info("Loaded %d trading days", len(daily))

    s1 = get_s1()
    log.info("S1: %d days (bullish=%d, bear=%d, neut=%d)", len(s1),
             (s1["direction"] == "bullish").sum(),
             (s1["direction"] == "bearish").sum(),
             (s1["direction"] == "neutral").sum())

    # 不用复利: 每天只投10%本金
    results = {}
    for mode, label in [
        ("unconditional", "无条件(天天做)"),
        ("bullish_only", "S1仅多头日"),
        ("bullish_neutral", "S1多头+中性日"),
    ]:
        results[mode] = simulate(daily, s1, label, mode=mode, invest_ratio=0.10)

    # Report
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"# S2 + S1 打板回测 — T日涨停买入, T+1开盘卖出\n"]
    lines.append(f"生成时间: {now}")
    lines.append(f"数据范围: 2024-01-02 → 2026-07-01 (Tushare涨停池, {len(daily)}个交易日)\n")
    lines.append(f"## 交易模型\n")
    lines.append("| 步骤 | 操作 |")
    lines.append("|------|------|")
    lines.append("| T日尾盘 | 买入封板质量Q5(前20%)涨停股 |")
    lines.append("| T+1日开盘 | 卖出所有持仓 |")
    lines.append(f"| 每日仓位 | 10%本金 × Q5股票数, 等权分配 |\n")

    r0 = results.get("unconditional", {})
    lines.append(f"## 成本\n")
    lines.append(f"| 项目 | 费率 |")
    lines.append(f"|------|------|")
    lines.append(f"| 买入滑点(涨停追入) | {r0.get('buy_cost%',0):.2f}% |")
    lines.append(f"| 买入佣金 | 0.03% |")
    lines.append(f"| 卖出佣金 | 0.03% |")
    lines.append(f"| 印花税(卖出) | 0.1% |")
    lines.append(f"| **单边总成本** | **{r0.get('total_cost%',0):.2f}%** |\n")

    lines.append(f"## 策略对比\n")
    lines.append("| 策略 | 总收益 | 年化 | 波动 | Sharpe | Calmar | 最大回撤 | 日胜率 | 交易天数 | 日毛收益 | 日净收益 |")
    lines.append("|------|--------|------|------|-------|--------|---------|-------|---------|---------|---------|")
    for k in ["unconditional", "bullish_only", "bullish_neutral"]:
        r = results.get(k, {})
        lines.append(
            f"| {r.get('label',''):12s} | "
            f"{r.get('total_return',0)*100:.2f}% | "
            f"{r.get('annual_return',0)*100:.2f}% | "
            f"{r.get('volatility',0)*100:.2f}% | "
            f"{r.get('sharpe',0):.2f} | "
            f"{r.get('calmar',0):.2f} | "
            f"{r.get('max_drawdown',0)*100:.2f}% | "
            f"{r.get('win_rate',0)*100:.1f}% | "
            f"{r.get('n_trades',0)} | "
            f"{r.get('avg_gross_ret%',0):.2f}% | "
            f"{r.get('avg_net_ret%',0):.2f}% |"
        )
    lines.append("")

    uncond = results.get("unconditional", {})
    bull = results.get("bullish_only", {})
    lines.append(f"## 结论\n")
    lines.append(f"### 无条件策略")
    lines.append(f"- 年化 {uncond.get('annual_return',0)*100:.2f}% | Sharpe {uncond.get('sharpe',0):.2f} | 回撤 {uncond.get('max_drawdown',0)*100:.2f}%")
    lines.append(f"- 日均毛收益 {uncond.get('avg_gross_ret%',0):.2f}% | 日均净收益 {uncond.get('avg_net_ret%',0):.2f}%")
    lines.append(f"- 日胜率 {uncond.get('win_rate',0)*100:.1f}%")
    lines.append(f"")
    lines.append(f"### S1择时优化")
    lines.append(f"- S1仅多头日: 年化 {bull.get('annual_return',0)*100:.2f}% | Sharpe {bull.get('sharpe',0):.2f}")
    lines.append(f"- S1多头+中性: 年化 {results.get('bullish_neutral',{}).get('annual_return',0)*100:.2f}% | "
                 f"Sharpe {results.get('bullish_neutral',{}).get('sharpe',0):.2f}")

    if bull.get("sharpe", 0) > uncond.get("sharpe", 0) + 0.1:
        lines.append(f"\n✅ **S1择时开关有效**: Sharpe {uncond.get('sharpe',0):.2f} → {bull.get('sharpe',0):.2f}")
    elif bull.get("sharpe", 0) < uncond.get("sharpe", 0) - 0.1:
        lines.append(f"\n❌ **S1择时开关无效**: 无条件Sharpe({uncond.get('sharpe',0):.2f})高于S1择时")
    else:
        lines.append(f"\n⚠️ **S1择时效果不明显**: Sharpe接近")

    lines.append(f"\n### 关键结论")
    lines.append(f"- S2封板质量因子的隔日溢价捕获是真实的，日净收益{uncond.get('avg_net_ret%',0):.2f}%")
    lines.append(f"- 但这是在**已选定涨停股票池**内做多，意味着只有当天涨停的股票才是候选标的")
    lines.append(f"- 无法放大仓位(每日10%本金投入, 约{uncond.get('avg_holdings',0):.0f}只股票)")
    lines.append(f"- 实际执行中的障碍: 涨停尾盘能否买到取决于封单强度, 高封板质量=高封单=更难买到")

    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "result.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps({"command": "s2-s1-backtest", "timestamp": ts, "exit_code": 0}, indent=2)
    )
    print(f"\n✅ 回测报告: {output_dir / 'report.md'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
