"""
回购信号全面 Grid Search + 基准对比 + 收益归因（修正版）
正确的每日净值模拟：跟踪每个持仓的每日市值
"""
import logging
import sys
from pathlib import Path
from datetime import timedelta
from dataclasses import dataclass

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

    if not all_ohlcv:
        logger.warning(f"No cached OHLCV data found in {CACHE_DIR}, attempting to fetch via akshare...")
        return _fetch_ohlcv_via_akshare()

    ohlcv = pd.concat(all_ohlcv, ignore_index=True).set_index(["date", "symbol"]).sort_index()
    return ohlcv


def _fetch_ohlcv_via_akshare() -> pd.DataFrame:
    """Fallback: fetch OHLCV data via AutoDataSource for stocks in signal files"""
    ds = AutoDataSource()

    windows = {"7d": REPO_DIR / "7d", "30d": REPO_DIR / "30d", "90d": REPO_DIR / "90d"}
    raw_signals = {name: read_repurchase_signals(wdir) for name, wdir in windows.items()}

    all_codes = set()
    for sigs in raw_signals.values():
        for df in sigs.values():
            all_codes.update(df["股票代码"].tolist())

    if not all_codes:
        raise RuntimeError("No stock codes found in signal files")

    all_codes = [str(c).zfill(6) for c in all_codes]
    logger.info(f"Fetching OHLCV for {len(all_codes)} stocks via AutoDataSource...")

    all_ohlcv = []
    for i, code in enumerate(all_codes):
        try:
            df = ds.get_stock_daily(symbol=code, start_date="2025-01-01", end_date="2026-05-07", adjust="qfq")
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "日期": "date", "开盘": "open", "最高": "high", "最低": "low",
                    "收盘": "close", "成交量": "volume", "成交额": "amount",
                })
                df["date"] = pd.to_datetime(df["date"])
                df["symbol"] = code
                all_ohlcv.append(df[["date", "symbol", "open", "high", "low", "close", "volume", "amount"]])
        except Exception as e:
            logger.debug(f"Failed to fetch {code}: {e}")
        if (i + 1) % 20 == 0:
            logger.info(f"  Fetched {i+1}/{len(all_codes)}")

    if not all_ohlcv:
        raise RuntimeError("Failed to fetch any OHLCV data via AutoDataSource")

    ohlcv = pd.concat(all_ohlcv, ignore_index=True).set_index(["date", "symbol"]).sort_index()
    logger.info(f"Fetched OHLCV: {ohlcv.shape[0]} rows, {ohlcv.index.get_level_values('symbol').nunique()} stocks")
    return ohlcv


@dataclass
class GridResult:
    lookback: str
    holding_days: int
    amount_filter: str
    min_amount: float
    entry_offset: int
    total_return: float
    annual_return: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    trades: int
    avg_trade_return: float
    std_trade_return: float
    market_return: float
    excess_return: float
    alpha: float
    beta: float
    info_ratio: float
    timing_return: float
    selection_return: float
    avg_stocks_per_signal: float
    total_signals: int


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
        codes = df["股票代码"].tolist()
        filtered[date_str] = codes
    return filtered


def run_single_backtest(close: pd.DataFrame, signals: dict, holding_days: int, entry_offset: int = 0) -> dict:
    """
    正确的每日模拟：
    - 每个信号日，把可用现金平均分配给该日信号股
    - 每日跟踪持仓市值 = sum(每只股票当前市值)
    - 持仓 holding_days 天后卖出，回收现金
    """
    dates = close.index
    stocks = close.columns
    signal_items = sorted(signals.items())

    init_capital = 1_000_000
    cash = init_capital
    # positions: list of {entry_date, exit_date, stock, shares, entry_price}
    positions = []
    equity = []

    avg_stocks_list = []
    all_batch_returns = []

    for dt in dates:
        # 1. 卖出到期的持仓（扣佣金 0.03% + 印花税 0.1%）
        matured = [p for p in positions if p["exit_date"] <= dt]
        for p in matured:
            try:
                exit_price = close.loc[dt, p["stock"]]
                if pd.notna(exit_price) and exit_price > 0:
                    cash += p["shares"] * exit_price * (1 - 0.0003 - 0.001)
            except KeyError:
                pass
        positions = [p for p in positions if p["exit_date"] > dt]

        # 2. 收集当日所有信号
        entries_today = []
        for date_str, stock_codes in signal_items:
            entry_dt = pd.Timestamp(date_str)
            if entry_dt not in dates:
                future = dates[dates > entry_dt]
                if len(future) == 0:
                    continue
                entry_dt = future[0]
            if entry_offset > 0:
                entry_idx = dates.get_loc(entry_dt) + entry_offset
                entry_idx = min(entry_idx, len(dates) - 1)
                entry_dt = dates[entry_idx]

            if entry_dt == dt:
                avail = [s for s in stock_codes if s in stocks]
                if avail and cash >= 1000:
                    entry_prices = close.loc[dt, avail]
                    valid = entry_prices.notna() & (entry_prices > 0)
                    avail = [s for s, v in zip(avail, valid) if v]
                    if avail:
                        entries_today.append((date_str, avail))

        # 统一分配现金给当日所有信号股
        if entries_today:
            all_avail = []
            for _, avail in entries_today:
                all_avail.extend(avail)
            all_avail = list(dict.fromkeys(all_avail))
            all_avail = [s for s in all_avail if s in stocks]

            if all_avail and cash >= 1000:
                n = len(all_avail)
                alloc_per_stock = cash / n
                avg_stocks_list.append(n)

                idx = dates.get_loc(dt)
                exit_idx = min(idx + holding_days, len(dates) - 1)
                exit_dt = dates[exit_idx]

                entry_prices = close.loc[dt, all_avail]

                for sym in all_avail:
                    price = entry_prices[sym]
                    # 买入扣除佣金
                    shares = alloc_per_stock / (price * (1 + 0.0003))
                    positions.append({
                        "entry_date": dt,
                        "exit_date": exit_dt,
                        "stock": sym,
                        "shares": shares,
                        "entry_price": price,
                    })
                    cash -= alloc_per_stock

                exit_prices = close.loc[exit_dt, all_avail]
                rets = (exit_prices / entry_prices[all_avail] - 1).dropna()
                if len(rets) > 0:
                    all_batch_returns.append(float(rets.mean()))

        # 3. 计算当日净值
        position_val = 0.0
        for p in positions:
            try:
                price = close.loc[dt, p["stock"]]
                if pd.notna(price) and price > 0:
                    position_val += p["shares"] * price
            except KeyError:
                pass
        equity.append(float(cash + position_val))

    equity = np.array(equity, dtype=float)
    # 避免除零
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
    avg_ret = float(arr.mean())
    std_ret = float(arr.std())

    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "trades": len(all_batch_returns),
        "avg_trade_return": avg_ret,
        "std_trade_return": std_ret,
        "avg_stocks_per_signal": float(np.mean(avg_stocks_list)) if avg_stocks_list else 0.0,
        "daily_rets": daily_rets,
        "equity": equity,
    }


def compute_benchmark_metrics(strategy_rets: pd.Series, market_rets: pd.Series) -> dict:
    common = strategy_rets.index.intersection(market_rets.index)
    sr = strategy_rets[common]
    br = market_rets[common]

    cov = np.cov(sr, br, ddof=0)[0, 1]
    var = np.var(br, ddof=0)
    beta = cov / var if var > 0 else 0.0
    alpha = sr.mean() - beta * br.mean()

    excess = sr - br
    excess_ann = excess.mean() * 252
    excess_std = excess.std()
    info_ratio = (excess.mean() * np.sqrt(252)) / excess_std if excess_std > 0 else 0.0
    market_total = (1 + br).prod() - 1

    return {
        "market_return": market_total,
        "excess_return": excess_ann,
        "alpha": alpha * 252,
        "beta": beta,
        "info_ratio": info_ratio,
    }


def decompose_returns(strategy_rets: pd.Series, signal_mask: pd.Series, market_rets: pd.Series) -> dict:
    common = strategy_rets.index.intersection(market_rets.index).intersection(signal_mask.index)
    sr = strategy_rets[common]
    mr = market_rets[common]
    sm = signal_mask[common]

    market_ann = float(mr.mean()) * 252
    strategy_ann = float(sr.mean()) * 252
    signal_fraction = float(sm.mean())

    timing_return = market_ann * signal_fraction
    selection_return = strategy_ann - market_ann * signal_fraction

    return {
        "timing_return": timing_return,
        "selection_return": selection_return,
    }


def main():
    print("=" * 80)
    print("  回购信号全面 Grid Search + 基准对比 + 收益归因（修正版）")
    print("=" * 80)
    print()

    windows = {"7d": REPO_DIR / "7d", "30d": REPO_DIR / "30d", "90d": REPO_DIR / "90d"}
    raw_signals = {name: read_repurchase_signals(wdir) for name, wdir in windows.items()}
    all_dates = set()
    for sigs in raw_signals.values():
        all_dates.update(sigs.keys())
    start_date = sorted(all_dates)[0]
    end_date = (pd.Timestamp(sorted(all_dates)[-1]) + timedelta(days=30)).strftime("%Y-%m-%d")

    print("1. 加载 OHLCV...")
    ohlcv = load_ohlcv_cached()
    close = ohlcv["close"].unstack().dropna(how="all", axis=1)
    dates = close.index
    print(f"   股票: {close.shape[1]} 只, 交易日: {close.shape[0]} 天")

    print("2. 计算市场基准...")
    market_rets = close.pct_change(fill_method=None).mean(axis=1).fillna(0)
    print(f"   基准序列: {len(market_rets)} 天")

    param_grid = {
        "lookback": ["7d", "30d", "90d"],
        "holding_days": [3, 5, 10, 20],
        "amount_filter": ["all", "top30pct", "top50pct"],
        "min_amount": [0.0, 0.01, 0.05],
        "entry_offset": [0, 1],
    }

    total_combos = (
        len(param_grid["lookback"])
        * len(param_grid["holding_days"])
        * len(param_grid["amount_filter"])
        * len(param_grid["min_amount"])
        * len(param_grid["entry_offset"])
    )
    print(f"3. 参数组合数: {total_combos}")
    print()

    results = []
    combo_idx = 0
    for lookback in param_grid["lookback"]:
        for holding_days in param_grid["holding_days"]:
            for amount_filter in param_grid["amount_filter"]:
                for min_amount in param_grid["min_amount"]:
                    for entry_offset in param_grid["entry_offset"]:
                        combo_idx += 1
                        if combo_idx % 20 == 0 or combo_idx == 1:
                            print(f"   [{combo_idx}/{total_combos}] {lookback} hold={holding_days} filter={amount_filter} min={min_amount} offset={entry_offset}")

                        filtered = filter_signals(raw_signals[lookback], amount_filter, min_amount)
                        bt = run_single_backtest(close, filtered, holding_days, entry_offset)
                        bm = compute_benchmark_metrics(bt["daily_rets"], market_rets)

                        signal_mask = pd.Series(False, index=dates)
                        for date_str in filtered:
                            dt = pd.Timestamp(date_str)
                            if dt in signal_mask.index:
                                entry_idx = dates.get_loc(dt) + entry_offset
                            else:
                                future = dates[dates >= dt]
                                if len(future) == 0:
                                    continue
                                entry_idx = dates.get_loc(future[0]) + entry_offset
                            entry_idx = min(entry_idx, len(dates) - 1)
                            signal_mask.iloc[entry_idx] = True
                        decomp = decompose_returns(bt["daily_rets"], signal_mask, market_rets)

                        results.append(GridResult(
                            lookback=lookback,
                            holding_days=holding_days,
                            amount_filter=amount_filter,
                            min_amount=min_amount,
                            entry_offset=entry_offset,
                            total_return=bt["total_return"],
                            annual_return=bt["annual_return"],
                            sharpe=bt["sharpe"],
                            max_drawdown=bt["max_drawdown"],
                            win_rate=bt["win_rate"],
                            trades=bt["trades"],
                            avg_trade_return=bt["avg_trade_return"],
                            std_trade_return=bt["std_trade_return"],
                            market_return=bm["market_return"],
                            excess_return=bm["excess_return"],
                            alpha=bm["alpha"],
                            beta=bm["beta"],
                            info_ratio=bm["info_ratio"],
                            timing_return=decomp["timing_return"],
                            selection_return=decomp["selection_return"],
                            avg_stocks_per_signal=bt["avg_stocks_per_signal"],
                            total_signals=len(filtered),
                        ))

    df = pd.DataFrame([r.__dict__ for r in results])
    df_sorted = df.sort_values("sharpe", ascending=False)

    print()
    print("=" * 130)
    print("  TOP 20 参数组合 (按 Sharpe 排序)")
    print("=" * 130)
    display_cols = [
        "lookback", "holding_days", "amount_filter", "min_amount", "entry_offset",
        "annual_return", "sharpe", "max_drawdown", "win_rate", "trades",
        "excess_return", "alpha", "info_ratio", "timing_return", "selection_return",
        "avg_stocks_per_signal", "total_signals",
    ]
    print(df_sorted[display_cols].head(20).to_string(index=False))

    print()
    print("=" * 130)
    print("  全部参数组合汇总 (按窗口+持仓天数分组)")
    print("=" * 130)
    summary = df.groupby(["lookback", "holding_days"]).agg({
        "annual_return": ["mean", "std", "max", "min"],
        "sharpe": ["mean", "std", "max", "min"],
        "max_drawdown": ["mean", "min"],
        "win_rate": "mean",
        "excess_return": ["mean", "max"],
        "info_ratio": ["mean", "max"],
    }).round(4)
    print(summary.to_string())

    output_csv = ROOT / "examples" / "repurchase_grid_search_results_v2.csv"
    df_sorted.to_csv(output_csv, index=False, float_format="%.6f")
    print()
    print(f"✅ 结果已保存到: {output_csv}")
    print(f"   总行数: {len(df_sorted)}")


if __name__ == "__main__":
    main()
