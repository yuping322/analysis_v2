#!/usr/bin/env python3
"""防守底仓策略回测 — 国债固收+ ETF 月度再平衡。

策略配置:
  - 511010.SH  国债ETF   75%  (缺失红利ETF时自动升至 83%)
  - 518880.SH  黄金ETF   10%
  - 510880.SH  红利ETF    8%  (仅在 2026-07+ 有数据)
  - 513100.SH  纳指ETF    4%

数据: data_cache/market_data/daily/etf_hist/date=YYYY-MM-DD/data.parquet
输出: data_cache/temp/backtest/<run_id>/{result.json,report.md,manifest.json}

用法:
  uv run python3 scripts/defensive_fixed_income_backtest.py
  uv run python3 scripts/defensive_fixed_income_backtest.py --start 2023-01-01 --end 2026-07-01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import PROJECT_ROOT, TEMP_BACKTEST_DIR

# ── 策略参数 ──────────────────────────────────────────────────────
TARGET_WEIGHTS: dict[str, float] = {
    "511010.SH": 0.75,  # 国债ETF
    "518880.SH": 0.10,  # 黄金ETF
    "510880.SH": 0.08,  # 红利ETF
    "513100.SH": 0.04,  # 纳指ETF
}
REBALANCE_THRESHOLD = 0.15  # 偏离 15% 触发再平衡
INITIAL_CAPITAL = 1_000_000

ETF_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "etf_hist"


def load_etf_prices(
    start: str,
    end: str,
    etf_codes: list[str],
) -> pd.DataFrame:
    """加载 ETF 日行情，返回 (date × etf_code) 的 close 面板。

    扫描 parquet 分区，日期范围内的数据逐日加载。
    """
    records = []
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    # 遍历日期分区
    date_dirs = sorted(ETF_DIR.glob("date=*/data.parquet"))
    for parquet_path in date_dirs:
        date_str = parquet_path.parent.name.removeprefix("date=")
        date = pd.Timestamp(date_str)
        if date < start_dt or date > end_dt:
            continue

        try:
            df = pd.read_parquet(
                parquet_path,
                columns=["etf_code", "close"],
            )
            sub = df[df["etf_code"].isin(etf_codes)].copy()
            if not sub.empty:
                sub["date"] = date
                records.append(sub)
        except Exception:
            continue

    if not records:
        return pd.DataFrame()

    panel = pd.concat(records, ignore_index=True)
    # pivot → date × etf_code
    wide = panel.pivot_table(
        index="date", columns="etf_code", values="close", aggfunc="first"
    )
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.sort_index()


def calc_metrics(equity: pd.Series) -> dict:
    """从净值曲线计算回测指标。"""
    if equity.empty or len(equity) < 2:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "win_rate": 0.0,
            "avg_gain": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
            "monthly_return_mean": 0.0,
            "monthly_win_rate": 0.0,
        }

    capital_init = equity.iloc[0]
    capital_final = equity.iloc[-1]

    # 日收益
    daily_returns = equity.pct_change().dropna()

    # 总收益
    total_return = (capital_final / capital_init - 1) * 100

    # 年化收益
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    annual_return = (
        ((capital_final / capital_init) ** (1 / years) - 1) * 100 if years > 0 else 0.0
    )

    # 年化波动率
    annual_vol = float(daily_returns.std() * np.sqrt(252) * 100)

    # 最大回撤
    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd = float(dd.min() * 100)

    # 夏普比率（无风险 2%/年）
    rf_annual = 0.02
    rf_daily = rf_annual / 252
    excess = daily_returns - rf_daily
    sharpe = float(
        (excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0
    )

    # Sortino 比率
    downside = daily_returns[daily_returns < 0]
    downside_std = downside.std() if len(downside) > 0 else 1e-10
    sortino = float((daily_returns.mean() - rf_daily) / downside_std * np.sqrt(252))

    # Calmar 比率
    calmar = float(annual_return / abs(max_dd)) if abs(max_dd) > 1e-10 else 0.0

    # 月度收益
    monthly_returns = equity.resample("ME").last().pct_change().dropna() * 100
    winning_months = monthly_returns[monthly_returns > 0]
    losing_months = monthly_returns[monthly_returns < 0]
    monthly_win_rate = (
        len(winning_months) / len(monthly_returns) * 100
        if len(monthly_returns) > 0
        else 0.0
    )

    # 月胜率／平均盈亏
    avg_gain = float(winning_months.mean()) if len(winning_months) > 0 else 0.0
    avg_loss = float(losing_months.mean()) if len(losing_months) > 0 else 0.0
    profit_factor = (
        abs(float(winning_months.sum() / losing_months.sum()))
        if losing_months.sum() != 0
        else float("inf")
    )

    return {
        "total_return": round(total_return, 4),
        "annual_return": round(annual_return, 4),
        "annual_volatility": round(annual_vol, 4),
        "max_drawdown": round(max_dd, 4),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(monthly_win_rate, 2),
        "avg_gain": round(avg_gain, 4),
        "avg_loss": round(avg_loss, 4),
        "profit_factor": round(profit_factor, 4)
        if profit_factor != float("inf")
        else -1,
        "monthly_return_mean": round(float(monthly_returns.mean()), 4),
        "monthly_win_rate": round(monthly_win_rate, 2),
    }


def run_backtest(
    initial_capital: float = 1_000_000,
    start: str = "2023-01-01",
    end: str = "2025-12-31",
) -> dict:
    """执行防守底仓回测。

    流程:
      1. 加载所有目标 ETF 在整个区间的 close 价格
      2. 每月第一个交易日检查权重偏离
      3. 触发再平衡时调仓至目标权重
      4. 输出净值曲线和指标
    """
    t0 = time.time()
    etf_codes = sorted(TARGET_WEIGHTS.keys())

    print(f"[1/3] Loading ETF prices ({start} → {end})...")
    print(f"      Target: {', '.join(etf_codes)}")
    price_panel = load_etf_prices(start, end, etf_codes)
    if price_panel.empty:
        msg = "No ETF price data loaded — check data cache"
        raise ValueError(msg)

    available = list(price_panel.columns)
    missing = [c for c in etf_codes if c not in available]
    if missing:
        print(f"      ⚠ Missing ETFs: {missing} — will redistribute weight")
    print(f"      Available: {available}")
    print(f"      Trading days: {len(price_panel)}")

    # 构建调仓日历（每月第一个交易日）
    trading_days = price_panel.index.sort_values()
    rebalance_dates: list[pd.Timestamp] = []
    last_month = -1
    for d in trading_days:
        if d.month != last_month:
            rebalance_dates.append(d)
            last_month = d.month

    n_rebalances = len(rebalance_dates)
    print(f"      Rebalance events: {n_rebalances} (monthly)")

    # ── 回测主循环 ──────────────────────────────────────────────
    holdings: dict[str, float] = {}  # etf_code → shares
    portfolio_value = float(initial_capital)
    equity_series: list[tuple[pd.Timestamp, float]] = []

    print("\n[2/3] Running backtest simulation...")
    for i, rb_date in enumerate(rebalance_dates):
        # 当前调仓日价格
        prices = price_panel.loc[rb_date]
        available_etfs = [
            c for c in etf_codes if c in price_panel.columns and pd.notna(prices[c])
        ]

        # 动态权重：不可用的 ETF → weight redistributed to 国债
        weights = dict(TARGET_WEIGHTS)
        for etf_code in list(weights.keys()):
            if etf_code not in available_etfs:
                weights["511010.SH"] += weights.pop(etf_code)

        if not available_etfs:
            continue

        # 初始建仓
        if not holdings:
            shares = {}
            total_capital = portfolio_value
            for etf in available_etfs:
                target_value = total_capital * weights[etf]
                shares[etf] = target_value / float(prices[etf])
            holdings = shares
            print(f"      {rb_date.date()}: 初始建仓 ({len(holdings)} ETFs)")
        else:
            # 计算当前权重偏离
            current_value = sum(
                holdings.get(e, 0) * float(prices[e])
                for e in available_etfs
                if pd.notna(prices[e])
            )
            # 实际组合价值来自上一期结束
            current_value = portfolio_value

            current_weights = {}
            for e in available_etfs:
                ev = holdings.get(e, 0) * float(prices[e])
                current_weights[e] = ev / current_value if current_value > 0 else 0

            # 检查偏离阈值
            need_rebalance = False
            for etf in available_etfs:
                cw = current_weights.get(etf, 0)
                tw = weights.get(etf, 0)
                if abs(cw - tw) > REBALANCE_THRESHOLD:
                    need_rebalance = True
                    break

            if need_rebalance:
                # 执行再平衡
                new_shares = {}
                for etf in available_etfs:
                    target_value = portfolio_value * weights.get(etf, 0)
                    new_shares[etf] = target_value / float(prices[etf])
                holdings = new_shares

        # 计算到下一次调仓的收益
        if i < n_rebalances - 1:
            next_date = rebalance_dates[i + 1]
            next_date_in_range = next_date <= price_panel.index[-1]
        else:
            next_date_in_range = False

        if next_date_in_range:
            next_prices = price_panel.loc[next_date]

            # 计算区间内每日净值（用于回撤计算更精确）
            period_start = rb_date
            period_end = next_date
            period_dates = trading_days[
                (trading_days >= period_start) & (trading_days < period_end)
            ]

            for d in period_dates:
                d_prices = price_panel.loc[d]
                d_value = sum(
                    holdings.get(e, 0) * float(d_prices[e])
                    for e in holdings
                    if e in price_panel.columns and pd.notna(d_prices[e])
                )
                if d_value > 0:
                    equity_series.append((d, d_value))

            # 期末值
            next_value = sum(
                holdings.get(e, 0) * float(next_prices[e])
                for e in holdings
                if e in price_panel.columns and pd.notna(next_prices[e])
            )
            if next_value > 0:
                portfolio_value = next_value
                # 确保期末值记录
                if not equity_series or equity_series[-1][0] != next_date:
                    equity_series.append((next_date, portfolio_value))

    # 确保最后一天
    last_date = trading_days[-1]
    if not equity_series or equity_series[-1][0] != last_date:
        last_prices = price_panel.loc[last_date]
        final_value = sum(
            holdings.get(e, 0) * float(last_prices[e])
            for e in holdings
            if e in price_panel.columns and pd.notna(last_prices[e])
        )
        if final_value > 0:
            equity_series.append((last_date, final_value))

    # 构建净值曲线
    equity = pd.Series(
        [v for _, v in equity_series],
        index=pd.DatetimeIndex([d for d, _ in equity_series]),
    )
    equity = equity.sort_index()

    # ── 计算指标 ────────────────────────────────────────────────
    print("[3/3] Computing metrics...")
    metrics = calc_metrics(equity)

    # 交易日
    if len(equity) >= 2:
        years = (equity.index[-1] - equity.index[0]).days / 365.25
    else:
        years = 0

    results = {
        "run_id": f"defensive_fixed_income_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "status": "ok",
        "strategy": {
            "name": "防守底仓国债固收+",
            "weights": {k: f"{v * 100:.0f}%" for k, v in TARGET_WEIGHTS.items()},
            "rebalance": "monthly",
            "threshold": REBALANCE_THRESHOLD,
        },
        "period": {"start": start, "end": end, "years": round(years, 2)},
        "portfolio": {
            "initial_capital": initial_capital,
            "final_value": round(float(equity.iloc[-1]), 2) if len(equity) > 0 else 0,
            "n_rebalances": n_rebalances,
            "n_trading_days": len(trading_days),
        },
        "metrics": metrics,
        "equity_curve": {str(k.date()): round(float(v), 2) for k, v in equity.items()},
    }
    results["run_time_s"] = round(time.time() - t0, 2)

    # 打印摘要
    pct = results["portfolio"]
    m = results["metrics"]
    print(f"\n{'=' * 55}")
    print("  防守底仓回测结果")
    print(f"{'=' * 55}")
    print(f"  期间:     {start} → {end} ({years:.1f}年)")
    print(f"  初始:     ¥{INITIAL_CAPITAL:,.0f}")
    print(f"  终值:     ¥{pct['final_value']:,.0f}")
    print(f"  总收益:   {m['total_return']:.2f}%")
    print(f"  年化:     {m['annual_return']:.2f}%")
    print(f"  年化波动: {m['annual_volatility']:.2f}%")
    print(f"  最大回撤: {m['max_drawdown']:.2f}%")
    print(f"  夏普比率: {m['sharpe_ratio']:.2f}")
    print(f"  Sortino:  {m['sortino_ratio']:.2f}")
    print(f"  Calmar:   {m['calmar_ratio']:.2f}")
    print(f"  月胜率:   {m['monthly_win_rate']:.1f}%")
    print(f"  月均收益: {m['monthly_return_mean']:.2f}%")
    print(f"{'=' * 55}")
    print(f"  Run time: {results['run_time_s']}s")

    return results


def write_output(results: dict) -> Path:
    """写 result.json + report.md + manifest.json。"""
    run_id = results["run_id"]
    out_dir = TEMP_BACKTEST_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    m = results["metrics"]
    p = results["portfolio"]
    period = results["period"]

    # ── result.json ──
    (out_dir / "result.json").write_text(
        json.dumps(
            {k: v for k, v in results.items() if k != "equity_curve"},
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )

    # ── report.md ──
    weight_lines = "\n".join(
        f"| {k} | {v} |" for k, v in results["strategy"]["weights"].items()
    )
    report = f"""# 防守底仓回测报告

## 策略概览

| 项目 | 值 |
|---|---|
| 策略名称 | {results["strategy"]["name"]} |
| 再平衡频率 | {results["strategy"]["rebalance"]} |
| 偏离阈值 | {results["strategy"]["threshold"] * 100:.0f}% |

### 目标权重

| ETF | 权重 |
|---|---|
{weight_lines}

## 回测期间

| 项目 | 值 |
|---|---|
| 开始 | {period["start"]} |
| 结束 | {period["end"]} |
| 年数 | {period["years"]:.2f} |
| 交易日 | {p["n_trading_days"]} |
| 调仓次数 | {p["n_rebalances"]} |

## 组合表现

| 指标 | 值 |
|---|---|
| 初始资金 | ¥{p["initial_capital"]:,.0f} |
| 结束资金 | ¥{p["final_value"]:,.0f} |
| 总收益 | {m["total_return"]:.2f}% |
| **年化收益** | **{m["annual_return"]:.2f}%** |
| 年化波动率 | {m["annual_volatility"]:.2f}% |
| **最大回撤** | **{m["max_drawdown"]:.2f}%** |
| **夏普比率** | **{m["sharpe_ratio"]:.2f}** |
| Sortino 比率 | {m["sortino_ratio"]:.2f} |
| Calmar 比率 | {m["calmar_ratio"]:.2f} |
| 月胜率 | {m["monthly_win_rate"]:.1f}% |
| 月均收益 | {m["monthly_return_mean"]:.2f}% |
| 平均盈利月 | {m["avg_gain"]:.2f}% |
| 平均亏损月 | {m["avg_loss"]:.2f}% |
| 盈亏比 | {m["profit_factor"]:.2f} |

## 数据说明

- 数据来源: `data_cache/market_data/daily/etf_hist/`
- 红利ETF (510880.SH) 仅在 2026-07+ 有数据，此前期间权重均分至国债ETF
- 无风险利率: 2%/年
- 不考虑交易费用和滑点
- 回测时间: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
"""
    (out_dir / "report.md").write_text(report)

    # ── manifest.json ──
    manifest = {
        "command": "scripts/defensive_fixed_income_backtest.py",
        "args": f"--start {period['start']} --end {period['end']}",
        "exit_code": 0,
        "run_time_s": results["run_time_s"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✅ 输出目录: {out_dir}")
    print("   - result.json (结构化指标)")
    print("   - report.md   (人读报告)")
    print("   - manifest.json (元数据)")
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="防守底仓 (国债固收+) 回测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="2023-01-01", help="开始日期")
    parser.add_argument("--end", default="2025-12-31", help="结束日期")
    parser.add_argument("--capital", type=float, default=1000000, help="初始资金")
    args = parser.parse_args()

    results = run_backtest(start=args.start, end=args.end, initial_capital=args.capital)
    write_output(results)


if __name__ == "__main__":
    main()
