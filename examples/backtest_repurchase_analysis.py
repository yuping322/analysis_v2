"""
回购信号深度分析：收益曲线、月度分布、持仓数量
"""
import sys
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPO_DIR = ROOT / "analysis_v2" / "data_cache" / "repurchase"
CACHE_DIR = REPO_DIR / "ohlcv_cache"
OUTPUT_DIR = ROOT / "examples" / "repurchase_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_repurchase_signals(window_dir: Path) -> dict:
    files = sorted(window_dir.glob("repurchase_*.csv"))
    signals = {}
    for f in files:
        date_str = f.stem.split("_", 2)[-1]
        df = pd.read_csv(f)
        df = df[df["股票代码"].notna()]
        df["股票代码"] = df["股票代码"].astype(str).str.strip()
        df["回购金额(亿)"] = pd.to_numeric(df.get("回购金额(亿)", 0), errors="coerce").fillna(0)
        signals[date_str] = df
    return signals


def load_ohlcv_cached() -> pd.DataFrame:
    all_ohlcv = []
    for f in sorted(CACHE_DIR.glob("*.parquet")):
        df = pd.read_parquet(f)
        if len(df) > 0:
            sym = f.stem
            col_map = {
                "日期": "date", "开盘": "open", "最高": "high", "最低": "low",
                "收盘": "close", "成交量": "volume", "成交额": "amount",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            if "date" not in df.columns:
                df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            df["symbol"] = sym
            all_ohlcv.append(df)
    ohlcv = pd.concat(all_ohlcv, ignore_index=True).set_index(["date", "symbol"]).sort_index()
    return ohlcv


def filter_signals(signals_dict: dict, amount_filter: str, min_amount: float) -> dict:
    filtered = {}
    for date_str, df in signals_dict.items():
        df = df.copy()
        df = df[df["回购金额(亿)"] >= min_amount]
        if df.empty:
            continue
        if amount_filter == "top30pct":
            thresh = df["回购金额(亿)"].quantile(0.7)
            df = df[df["回购金额(亿)"] >= thresh]
        elif amount_filter == "top50pct":
            thresh = df["回购金额(亿)"].quantile(0.5)
            df = df[df["回购金额(亿)"] >= thresh]
        filtered[date_str] = df["股票代码"].tolist()
    return filtered


def run_backtest_detailed(close: pd.DataFrame, signals: dict, holding_days: int):
    """
    返回每日净值 + 每日持仓数量 + 每日持仓明细
    """
    dates = close.index
    stocks = close.columns
    signal_items = sorted(signals.items())

    init_capital = 1_000_000
    cash = init_capital
    positions = []
    equity = []
    daily_holdings = []
    daily_cash = []

    for dt in dates:
        # 卖出
        matured = [p for p in positions if p["exit_date"] <= dt]
        for p in matured:
            try:
                price = close.loc[dt, p["stock"]]
                if pd.notna(price) and price > 0:
                    cash += p["shares"] * price * (1 - 0.0003 - 0.001)
            except KeyError:
                pass
        positions = [p for p in positions if p["exit_date"] > dt]

        # 买入
        entries_today = []
        for date_str, stock_codes in signal_items:
            entry_dt = pd.Timestamp(date_str)
            if entry_dt not in dates:
                future = dates[dates > entry_dt]
                if len(future) == 0:
                    continue
                entry_dt = future[0]
            if entry_dt == dt:
                avail = [s for s in stock_codes if s in stocks]
                if avail and cash >= 1000:
                    entry_prices = close.loc[dt, avail]
                    valid = entry_prices.notna() & (entry_prices > 0)
                    avail = [s for s, v in zip(avail, valid) if v]
                    if avail:
                        entries_today.append(avail)

        if entries_today:
            all_avail = []
            for avail in entries_today:
                all_avail.extend(avail)
            all_avail = list(dict.fromkeys(all_avail))
            all_avail = [s for s in all_avail if s in stocks]

            if all_avail and cash >= 1000:
                n = len(all_avail)
                alloc_per_stock = cash / n
                idx = dates.get_loc(dt)
                exit_idx = min(idx + holding_days, len(dates) - 1)
                exit_dt = dates[exit_idx]
                for sym in all_avail:
                    price = close.loc[dt, sym]
                    shares = alloc_per_stock / (price * (1 + 0.0003))
                    positions.append({
                        "entry_date": dt, "exit_date": exit_dt,
                        "stock": sym, "shares": shares, "entry_price": price,
                    })
                    cash -= alloc_per_stock

        position_val = 0.0
        for p in positions:
            try:
                price = close.loc[dt, p["stock"]]
                if pd.notna(price) and price > 0:
                    position_val += p["shares"] * price
            except KeyError:
                pass
        equity.append(float(cash + position_val))
        daily_holdings.append(len(positions))
        daily_cash.append(float(cash))

    equity = np.array(equity, dtype=float)
    equity = np.maximum(equity, 1e-6)
    daily_rets = pd.Series(np.diff(equity) / equity[:-1], index=dates[1:])

    return {
        "equity": equity,
        "dates": dates,
        "daily_rets": daily_rets,
        "daily_holdings": daily_holdings,
        "daily_cash": daily_cash,
    }


def main():
    print("=" * 70)
    print("  回购信号深度分析")
    print("=" * 70)

    windows = {"7d": REPO_DIR / "7d", "30d": REPO_DIR / "30d", "90d": REPO_DIR / "90d"}
    raw_signals = {name: read_repurchase_signals(wdir) for name, wdir in windows.items()}

    print("\n1. 加载 OHLCV...")
    ohlcv = load_ohlcv_cached()
    close = ohlcv["close"].unstack().dropna(how="all", axis=1)
    print(f"   股票: {close.shape[1]} 只, 交易日: {close.shape[0]} 天")

    # 选择几组代表性参数跑详细回测
    configs = [
        ("30d", 3, "top30pct", 0.05, 0, "30d_3d_top30_0.05"),
        ("30d", 5, "top30pct", 0.05, 0, "30d_5d_top30_0.05"),
        ("90d", 5, "top50pct", 0.01, 0, "90d_5d_top50_0.01"),
        ("90d", 20, "top30pct", 0.05, 0, "90d_20d_top30_0.05"),
        ("30d", 3, "all", 0.0, 0, "30d_3d_all_baseline"),
    ]

    all_results = {}
    for lookback, hold, filt, min_amt, offset, label in configs:
        filtered = filter_signals(raw_signals[lookback], filt, min_amt)
        r = run_backtest_detailed(close, filtered, hold)
        all_results[label] = r
        ann = (1 + (r["equity"][-1]/r["equity"][0]-1)) ** (252/len(r["daily_rets"])) - 1
        print(f"   {label}: 年化={ann:+.2%} 最终净值={r['equity'][-1]:.0f} 平均持仓={np.mean(r['daily_holdings']):.1f}只")

    # ── 图1：收益曲线对比 ──
    print("\n2. 绘制收益曲线对比图...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    colors = plt.cm.tab10(np.linspace(0, 1, len(configs)))

    # 图1a: 净值曲线
    ax = axes[0, 0]
    for (lookback, hold, filt, min_amt, offset, label), c in zip(configs, colors):
        r = all_results[label]
        ax.plot(r["dates"], r["equity"]/1e6, label=label, color=c, linewidth=1.5)
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5)
    ax.set_title("Portfolio Value (Million)", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Value (M)")
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 图1b: 累计收益
    ax = axes[0, 1]
    for (lookback, hold, filt, min_amt, offset, label), c in zip(configs, colors):
        r = all_results[label]
        cumret = r["equity"] / r["equity"][0] - 1
        ax.plot(r["dates"], cumret*100, label=label, color=c, linewidth=1.5)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_title("Cumulative Return (%)", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Return (%)")
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 图1c: 每日持仓数量
    ax = axes[0, 2]
    for (lookback, hold, filt, min_amt, offset, label), c in zip(configs, colors):
        r = all_results[label]
        ax.plot(r["dates"], r["daily_holdings"], label=label, color=c, linewidth=1.2, alpha=0.7)
    ax.set_title("Daily Holdings Count", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("# Stocks Held")
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 图2a: 月度收益热力图（以最佳策略为例）
    ax = axes[1, 0]
    best_label = "30d_3d_top30_0.05"
    r = all_results[best_label]
    monthly = r["daily_rets"].resample("ME").apply(lambda x: (1+x).prod()-1) * 100
    colors_map = ['red' if v < 0 else 'green' for v in monthly.values]
    ax.bar(range(len(monthly)), monthly.values, color=colors_map, alpha=0.7)
    ax.set_title(f"Monthly Return - {best_label} (%)", fontsize=12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Return (%)")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels([d.strftime("%Y-%m") for d in monthly.index], rotation=45, ha='right')
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')

    # 图2b: 月度收益分布（所有策略）
    ax = axes[1, 1]
    for (lookback, hold, filt, min_amt, offset, label), c in zip(configs, colors):
        r = all_results[label]
        monthly = r["daily_rets"].resample("ME").apply(lambda x: (1+x).prod()-1) * 100
        ax.hist(monthly.values, bins=8, alpha=0.4, label=label, color=c, edgecolor='black')
    ax.set_title("Monthly Return Distribution", fontsize=12)
    ax.set_xlabel("Monthly Return (%)")
    ax.set_ylabel("Frequency")
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # 图2c: 持仓数量分布
    ax = axes[1, 2]
    for (lookback, hold, filt, min_amt, offset, label), c in zip(configs, colors):
        r = all_results[label]
        ax.hist(r["daily_holdings"], bins=20, alpha=0.4, label=label, color=c, edgecolor='black')
    ax.set_title("Holdings Count Distribution", fontsize=12)
    ax.set_xlabel("# Stocks Held")
    ax.set_ylabel("Days")
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "repurchase_analysis_overview.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"   ✅ 保存到: {fig_path}")
    plt.close()

    # ── 图2：各策略月度收益对比 ──
    print("\n3. 绘制月度收益对比...")
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(monthly.index))
    width = 0.15
    for i, (lookback, hold, filt, min_amt, offset, label) in enumerate(configs):
        r = all_results[label]
        monthly = r["daily_rets"].resample("ME").apply(lambda x: (1+x).prod()-1) * 100
        ax.bar(x + i*width, monthly.values, width, label=label, alpha=0.8)
    ax.set_title("Monthly Return Comparison", fontsize=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Return (%)")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels([d.strftime("%Y-%m") for d in monthly.index], rotation=45, ha='right')
    ax.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig_path2 = OUTPUT_DIR / "monthly_return_comparison.png"
    plt.savefig(fig_path2, dpi=150, bbox_inches='tight')
    print(f"   ✅ 保存到: {fig_path2}")
    plt.close()

    # ── 打印持仓统计 ──
    print("\n4. 持仓数量统计")
    print("-" * 60)
    for lookback, hold, filt, min_amt, offset, label in configs:
        r = all_results[label]
        h = r["daily_holdings"]
        print(f"{label:<25} 平均={np.mean(h):6.1f} 最大={np.max(h):4d} 最小={np.min(h):3d} 中位数={np.median(h):5.1f}")
    print("-" * 60)

    # ── 打印月度收益表 ──
    print("\n5. 月度收益表 (%)")
    print("-" * 80)
    monthly_df = pd.DataFrame()
    for lookback, hold, filt, min_amt, offset, label in configs:
        r = all_results[label]
        monthly = r["daily_rets"].resample("ME").apply(lambda x: (1+x).prod()-1) * 100
        monthly_df[label] = monthly
    monthly_df.index = [d.strftime("%Y-%m") for d in monthly_df.index]
    print(monthly_df.round(2).to_string())
    print("-" * 80)

    print(f"\n✅ 所有图表已保存到: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
