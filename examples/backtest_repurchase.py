"""
回购信号稀疏回测 — Baseline 版
同时对比 7d / 30d / 90d 三个窗口
持仓 5 个交易日，等权买入全部回购股
"""
import logging
import time
import sys
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
from analysis_v2.data.router import AutoDataSource

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REPO_DIR = ROOT / "analysis_v2" / "data_cache" / "repurchase"
CACHE_DIR = REPO_DIR / "ohlcv_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def read_repurchase_signals(window_dir: Path) -> dict:
    files = sorted(window_dir.glob("repurchase_*.csv"))
    signals = {}
    for f in files:
        date_str = f.stem.split("_", 2)[-1]
        df = pd.read_csv(f)
        codes = [str(c).strip() for c in df["股票代码"] if len(str(c).strip()) >= 5]
        signals[date_str] = codes
    return signals


from typing import Optional
def fetch_one_stock(sym: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    ds = AutoDataSource()
    for attempt in range(5):
        try:
            df = ds.get_stock_daily(
                symbol=sym,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",
            )
            if df is not None and not df.empty:
                return df
            return None
        except Exception:
            if attempt < 4:
                time.sleep(1 + attempt * 0.5)
    return None


def load_ohlcv(all_stocks: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    all_ohlcv = []
    for i, sym in enumerate(all_stocks):
        cache_path = CACHE_DIR / f"{sym}.parquet"
        if cache_path.exists():
            df = pd.read_parquet(cache_path)
        else:
            df = fetch_one_stock(sym, start_date, end_date)
            if df is not None and not df.empty:
                df.to_parquet(cache_path)
            time.sleep(2.5)
        if df is not None and not df.empty:
            col_map = {
                "日期": "date", "开盘": "open", "最高": "high", "最低": "low",
                "收盘": "close", "成交量": "volume", "成交额": "amount",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            if "date" not in df.columns:
                df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
            if not df.empty:
                df["symbol"] = sym
                all_ohlcv.append(df)
        if (i + 1) % 10 == 0 or i == len(all_stocks) - 1:
            print(f"    {i+1}/{len(all_stocks)} (ok={len(all_ohlcv)})")
    ohlcv = pd.concat(all_ohlcv, ignore_index=True).set_index(["date", "symbol"]).sort_index()
    return ohlcv


def run_backtest(close: pd.DataFrame, signals: dict, holding_days: int = 5) -> dict:
    """
    正确的每日净值模拟：逐日跟踪每只持仓的市值变化
    """
    dates = close.index
    stocks = close.columns
    signal_items = sorted(signals.items())

    init_capital = 1_000_000
    cash = init_capital
    # positions: list of {entry_date, exit_date, stock, shares, entry_price}
    positions = []
    equity = []
    all_batch_returns = []

    for dt in dates:
        # 1. 卖出到期的持仓（扣除佣金 0.03% + 印花税 0.1%）
        matured = [p for p in positions if p["exit_date"] <= dt]
        for p in matured:
            try:
                exit_price = close.loc[dt, p["stock"]]
                if pd.notna(exit_price) and exit_price > 0:
                    cash += p["shares"] * exit_price * (1 - 0.0003 - 0.001)
            except KeyError:
                pass
        positions = [p for p in positions if p["exit_date"] > dt]

        # 2. 买入当日信号
        for date_str, stock_codes in signal_items:
            entry_dt = pd.Timestamp(date_str)
            if entry_dt not in dates:
                future = dates[dates >= entry_dt]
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
                        n = len(avail)
                        alloc_per_stock = cash / n
                        idx = dates.get_loc(dt)
                        exit_idx = min(idx + holding_days, len(dates) - 1)
                        exit_dt = dates[exit_idx]

                        for sym in avail:
                            price = entry_prices[sym]
                            # 防御：去重列名导致返回 Series
                            if isinstance(price, pd.Series):
                                price = float(price.iloc[0])
                            # 买入扣除佣金：实际可用资金 = alloc_per_stock / (1 + 0.0003)
                            shares = alloc_per_stock / (price * (1 + 0.0003))
                            positions.append({
                                "entry_date": dt,
                                "exit_date": exit_dt,
                                "stock": sym,
                                "shares": float(shares),
                                "entry_price": float(price),
                            })
                            cash -= alloc_per_stock

                        # 记录这批的平均收益
                        exit_prices = close.loc[exit_dt, avail]
                        rets = (exit_prices / entry_prices[avail] - 1).dropna()
                        if len(rets) > 0:
                            all_batch_returns.append(float(rets.mean()))

        # 3. 计算当日持仓市值
        position_val = 0.0
        for p in positions:
            try:
                price = close.loc[dt, p["stock"]]
                # 防御：确保 price 是标量
                if isinstance(price, pd.Series):
                    price = price.iloc[0] if len(price) > 0 else np.nan
                if pd.notna(price) and price > 0:
                    position_val += float(p["shares"] * price)
            except (KeyError, IndexError):
                pass
        equity.append(float(cash + position_val))

    equity = np.array(equity, dtype=float)
    equity = np.maximum(equity, 1e-6)
    daily_rets = pd.Series(np.diff(equity) / equity[:-1], index=dates[1:])

    total_return = (equity[-1] / equity[0]) - 1
    n_days = max(len(daily_rets), 1)
    annual_return = (1 + total_return) ** (252 / n_days) - 1 if total_return > -1 else -1.0
    sharpe = float(np.sqrt(252) * daily_rets.mean() / daily_rets.std()) if daily_rets.std() > 0 else 0.0
    dd = equity / np.maximum.accumulate(equity) - 1
    max_dd = float(dd.min())

    arr = np.array(all_batch_returns) if all_batch_returns else np.array([0.0])
    win_rate = float((arr > 0).mean())

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "win_rate": float(win_rate),
        "trades": len(all_batch_returns),
        "equity_curve": list(equity),
        "equity_dates": [str(d.date()) for d in dates],
    }


def print_comparison(results: dict):
    print("\n" + "=" * 72)
    print("  回购信号回测对比 (固定持仓5个交易日, 等权买入全部)")
    print("=" * 72)
    print(f"{'策略':<8} {'年化收益':<12} {'Sharpe':<8} {'最大回撤':<12} {'胜率':<8} {'交易批次':<8} {'总收益':<10}")
    print("-" * 72)
    for name in ["7d", "30d", "90d"]:
        r = results.get(name, {})
        print(f"{name:<8} {r.get('annual_return', 0):+10.2%} {r.get('sharpe', 0):>7.2f} {r.get('max_drawdown', 0):>11.2%} {r.get('win_rate', 0):>7.1%} {r.get('trades', 0):>8} {r.get('total_return', 0):+9.2%}")
    print("=" * 72)
    print()


if __name__ == "__main__":
    windows = {
        "7d": REPO_DIR / "7d",
        "30d": REPO_DIR / "30d",
        "90d": REPO_DIR / "90d",
    }

    all_signals = {}
    for name, wdir in windows.items():
        sigs = read_repurchase_signals(wdir)
        all_signals[name] = sigs
        n_stocks = sum(len(v) for v in sigs.values())
        print(f"  {name}: {len(sigs)} 个信号日, {n_stocks} 信号次")

    all_stocks = set()
    for sigs in all_signals.values():
        for codes in sigs.values():
            all_stocks.update(codes)
    all_stocks = sorted(all_stocks)
    print(f"  全部去重股票: {len(all_stocks)} 只")

    all_dates = set()
    for sigs in all_signals.values():
        all_dates.update(sigs.keys())
    sorted_dates = sorted(all_dates)
    start_date = sorted_dates[0]
    end_date = (pd.Timestamp(sorted_dates[-1]) + timedelta(days=10)).strftime("%Y-%m-%d")
    print(f"  回测区间: {start_date} ~ {end_date}")

    print(f"\n获取 OHLCV 数据 ({len(all_stocks)} 只股票, 缓存到 {CACHE_DIR})...")
    ohlcv = load_ohlcv(all_stocks, start_date, end_date)
    print(f"  OHLCV 共 {len(ohlcv)} 行, {len(ohlcv.index.get_level_values('date').unique())} 个交易日")

    close = ohlcv["close"].unstack()
    close = close.dropna(how="all", axis=1)
    print(f"  有数据的股票: {close.shape[1]} 只")

    results = {}
    for name in ["7d", "30d", "90d"]:
        print(f"\n--- {name} 回测中 ---")
        r = run_backtest(close, all_signals[name], holding_days=5)
        results[name] = r
        print(f"  总收益: {r['total_return']:+.4%}, 年化: {r['annual_return']:+.2%}, Sharpe: {r['sharpe']:.2f}, 胜率: {r['win_rate']:.1%}, 批次: {r['trades']}")

    print_comparison(results)
