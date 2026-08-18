"""BBI多空指标在个股上的适用性研究。

BBI = (MA3 + MA6 + MA12 + MA24) / 4   (标准)
BBI = (MA21 + MA34 + MA55 + MA89) / 4 (Fibonacci)

研究问题:
1. BBI作为个股筛选滤网是否有效?
2. BBI ratio本身是否有选股能力(IC)?
3. 标准BBI vs Fibonacci BBI 哪个更好?

所有结果保存到 data_cache/temp/reports/bbi_stock/
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/reports/bbi_stock")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. 获取 HS300 成分股 ──────────────────────────────────────────
print("[1/7] 获取 HS300 成分股...")

import akshare as ak

try:
    hs300_df = ak.index_stock_cons_csindex("000300")
except Exception:
    try:
        hs300_df = ak.stock_zh_index_cons_em("000300")
    except Exception as e:
        raise RuntimeError(f"无法获取 HS300 成分股: {e}")

hs300_symbols = (
    hs300_df["成分券代码"]
    if "成分券代码" in hs300_df.columns
    else hs300_df["constituent_code"]
    if "constituent_code" in hs300_df.columns
    else hs300_df.iloc[:, 0]
)
hs300_symbols = (
    hs300_symbols.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(".sz", ".sz", regex=False)
)
hs300_symbols = hs300_symbols.str.replace(".sh", ".sh", regex=False)


# Normalize: akshare returns like '000001' -> '000001.sz'? Let's check
# Actually index_stock_cons_csindex returns like '000001' without suffix
# We need to add .sz or .sh suffix
def _normalize_sym(sym: str) -> str:
    sym = sym.strip().lower()
    if "." in sym:
        return sym
    if sym.startswith("6"):
        return sym + ".sh"
    if sym.startswith("0") or sym.startswith("3"):
        return sym + ".sz"
    if sym.startswith("4"):
        return sym + ".bj"
    return sym


hs300_symbols = [_normalize_sym(s) for s in hs300_symbols]
print(f"  HS300 成分股数: {len(hs300_symbols)}")

# ── 2. 加载行情数据 ────────────────────────────────────────────────
print("[2/7] 加载行情数据 (2020-01-01 ~ 2026-06-30)...")

from analysis_v2.core import FactorCache

cache = FactorCache()
panel = cache.load_market_panel(
    "2020-01-01", "2026-06-30", columns=["close", "open", "high", "low", "volume"]
)
close_all = panel["close"]

# Intersect with HS300 symbols
common_symbols = [s for s in hs300_symbols if s in close_all.columns]
print(f"  HS300 在数据中可用的股票数: {len(common_symbols)}")
close = close_all[common_symbols].copy()
close = close.dropna(how="all", axis=1)
print(f"  最终 close 面板: {close.shape}")

# ── 3. 计算 BBI 指标 ────────────────────────────────────────────────
print("[3/7] 计算 BBI 指标...")


def _ma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def compute_bbi(close_panel: pd.DataFrame, windows: tuple) -> pd.DataFrame:
    """Return BBI ratio = close / BBI for each stock."""
    bbi = sum(_ma(close_panel, w) for w in windows) / len(windows)
    return close_panel / bbi


bbi_std = compute_bbi(close, (3, 6, 12, 24))
bbi_fib = compute_bbi(close, (21, 34, 55, 89))

# Remove leading NaN rows from MA warmup
max_warmup = max(89, 24)
bbi_std = bbi_std.iloc[max_warmup:]
bbi_fib = bbi_fib.iloc[max_warmup:]
close = close.reindex(bbi_std.index)
print(f"  BBI Standard 面板: {bbi_std.shape}")
print(f"  BBI Fibonacci 面板: {bbi_fib.shape}")

# ── 4. 回测：BBI 作为择时滤网 ──────────────────────────────────────
print("[4/7] 回测 BBI 择时滤网...")

# Strategy: 每月底选股，持有20个交易日
# - Baseline: 选 top-10% 5d 动量，无滤网
# - Test A: 同 Baseline，但只选 BBI>1.0 的票
# - Test B: 同 Baseline，但只选 BBI ratio 在 top quartile 的票

# Compute 5d returns for momentum
ret_5d = close.pct_change(5)

# Monthly rebalance dates (last trading day of month)
monthly_dates = close.resample("ME").last().index
monthly_dates = monthly_dates[monthly_dates > close.index[0]]
monthly_dates = monthly_dates[monthly_dates < close.index[-1]]

# Only test from enough data onwards (skip warmup + buffer)
test_start = bbi_std.index[min(len(bbi_std) - 1, 252 * 2)]
monthly_dates = monthly_dates[monthly_dates >= test_start]


def backtest_bbi_filter(
    close_panel: pd.DataFrame,
    bbi_ratio: pd.DataFrame,
    rebal_dates: pd.DatetimeIndex,
    hold_days: int = 20,
    top_pct: float = 0.10,
    filter_mode: str = "none",
) -> dict:
    """Run backtest with BBI filter.

    filter_mode:
        "none"   - no filter (baseline)
        "bull"   - only positions where BBI ratio > 1.0
        "topq"   - only positions where BBI ratio in top quartile of HS300
    """
    trade_log = []
    in_market_days = 0
    total_trading_days = 0

    for _i, rebal_date in enumerate(rebal_dates):
        if rebal_date not in close_panel.index:
            continue

        # Get current close and momentum
        cur_close = close_panel.loc[rebal_date]
        cur_ret5 = ret_5d.loc[rebal_date]
        cur_bbi = bbi_ratio.loc[rebal_date]

        valid = cur_close.notna() & cur_ret5.notna() & cur_bbi.notna()
        cur_ret5 = cur_ret5[valid]
        cur_bbi = cur_bbi[valid]
        cur_close = cur_close[valid]

        if len(cur_ret5) < 10:
            continue

        # Baseline: pick top-pct by 5d momentum
        n_pick = max(1, int(len(cur_ret5) * top_pct))
        top_stocks = cur_ret5.nlargest(n_pick).index

        if filter_mode == "bull":
            top_stocks = [
                s for s in top_stocks if s in cur_bbi.index and cur_bbi[s] > 1.0
            ]
        elif filter_mode == "topq":
            bbi_threshold = cur_bbi.quantile(0.75)
            top_stocks = [
                s
                for s in top_stocks
                if s in cur_bbi.index and cur_bbi[s] >= bbi_threshold
            ]

        if len(top_stocks) == 0:
            continue

        # Hold for hold_days, record returns
        end_idx = close_panel.index.get_loc(rebal_date) + hold_days
        if end_idx >= len(close_panel):
            end_idx = len(close_panel) - 1
        end_date = close_panel.index[end_idx]
        end_close = close_panel.loc[end_date, top_stocks]

        entry_prices = cur_close[top_stocks]
        returns = (end_close / entry_prices - 1).dropna()

        if len(returns) == 0:
            continue

        for sym, ret in returns.items():
            trade_log.append(
                {
                    "entry_date": rebal_date,
                    "exit_date": end_date,
                    "symbol": sym,
                    "entry_bbi": cur_bbi[sym],
                    "return": ret,
                }
            )

        in_market_days += 1
        total_trading_days += 1

    if len(trade_log) == 0:
        return {
            "n_trades": 0,
            "ann_return": 0.0,
            "max_dd": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "in_market_ratio": 0.0,
        }

    trades = pd.DataFrame(trade_log)
    daily_returns = trades.groupby("exit_date")["return"].mean().sort_index()
    daily_returns = daily_returns[daily_returns.notna()]

    if len(daily_returns) < 5:
        return {
            "n_trades": len(trades),
            "ann_return": float(trades["return"].mean() * (252 / hold_days)),
            "max_dd": 0.0,
            "sharpe": 0.0,
            "win_rate": float((trades["return"] > 0).mean()),
            "in_market_ratio": float(in_market_days / max(total_trading_days, 1)),
        }

    # Compute metrics
    n_periods = len(daily_returns)
    ann_ret = daily_returns.mean() * (252 / hold_days)
    ann_vol = daily_returns.std() * np.sqrt(252 / hold_days)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-10 else 0.0

    # Max drawdown on cumulative returns
    cum = (1 + daily_returns).cumprod()
    rolling_max = cum.expanding().max()
    drawdown = (cum - rolling_max) / rolling_max
    max_dd = drawdown.min()

    return {
        "n_trades": len(trades),
        "ann_return": float(ann_ret),
        "max_dd": float(max_dd) if not np.isnan(max_dd) else 0.0,
        "sharpe": float(sharpe),
        "win_rate": float((trades["return"] > 0).mean()),
        "in_market_ratio": float(in_market_days / max(total_trading_days, 1)),
    }


results = {}
for bbi_name, bbi_data in [("Standard", bbi_std), ("Fibonacci", bbi_fib)]:
    for mode_name in ["none", "bull", "topq"]:
        label = f"{bbi_name}_{mode_name}"
        print(f"  > 运行 {label}...")
        res = backtest_bbi_filter(
            close, bbi_data, monthly_dates, hold_days=20, filter_mode=mode_name
        )
        results[label] = res

# Also compute HS300 buy-and-hold
# Use close average as proxy
hs300_bh = close.mean(axis=1).pct_change().dropna()
hs300_bh_cum = (1 + hs300_bh).cumprod()
hs300_bh_ann = hs300_bh.mean() * 252
hs300_bh_vol = hs300_bh.std() * np.sqrt(252)
hs300_bh_sr = hs300_bh_ann / hs300_bh_vol if hs300_bh_vol > 1e-10 else 0.0
hs300_bh_cmax = hs300_bh_cum.expanding().max()
hs300_bh_dd = (hs300_bh_cum - hs300_bh_cmax) / hs300_bh_cmax
hs300_bh_mdd = hs300_bh_dd.min()

results["HS300_BH"] = {
    "n_trades": len(hs300_bh),
    "ann_return": float(hs300_bh_ann),
    "max_dd": float(hs300_bh_mdd) if not np.isnan(hs300_bh_mdd) else 0.0,
    "sharpe": float(hs300_bh_sr),
    "win_rate": float((hs300_bh > 0).mean()),
    "in_market_ratio": 1.0,
}

# ── 5. IC 分析 ──────────────────────────────────────────────────────
print("[5/7] 计算 BBI ratio 的 IC (选股能力)...")

from scipy.stats import spearmanr


def compute_bbi_ic(
    bbi_ratio: pd.DataFrame, close_panel: pd.DataFrame, fwd_periods: list
) -> dict:
    """Compute cross-sectional Spearman IC of BBI ratio vs forward returns."""
    ic_results = {}
    for fwd in fwd_periods:
        fwd_ret = close_panel.pct_change(fwd).shift(-fwd)
        # Align
        common_idx = bbi_ratio.index.intersection(fwd_ret.index)
        bbi_a = bbi_ratio.loc[common_idx]
        ret_a = fwd_ret.loc[common_idx]

        ic_series = []
        pval_series = []
        for dt in common_idx:
            x = bbi_a.loc[dt].dropna()
            y = ret_a.loc[dt].dropna()
            common_syms = x.index.intersection(y.index)
            if len(common_syms) < 30:
                continue
            xv = x[common_syms].values
            yv = y[common_syms].values
            if np.std(xv) < 1e-10 or np.std(yv) < 1e-10:
                continue
            r, p = spearmanr(xv, yv)
            if not np.isnan(r):
                ic_series.append(r)
                pval_series.append(p)

        ic_results[fwd] = {
            "mean_ic": float(np.mean(ic_series)) if ic_series else 0.0,
            "std_ic": float(np.std(ic_series)) if ic_series else 0.0,
            "ir": float(np.mean(ic_series) / np.std(ic_series))
            if len(ic_series) > 1
            else 0.0,
            "n_dates": len(ic_series),
            "pos_pct": float(
                sum(1 for v in ic_series if v > 0) / max(len(ic_series), 1)
            ),
            "sig_pct": float(
                sum(1 for v in pval_series if v < 0.05) / max(len(pval_series), 1)
            ),
        }
    return ic_results


ic_std = compute_bbi_ic(bbi_std, close, [5, 10, 20])
ic_fib = compute_bbi_ic(bbi_fib, close, [5, 10, 20])

# ── 6. 检查 BBI 信号 vs 未来收益 (择时能力) ─────────────────────
print("[6/7] 检查 BBI 信号 vs 未来收益...")


# For each stock: when BBI>1, what's the avg forward return?
def bbi_signal_performance(bbi_ratio: pd.DataFrame, close_panel: pd.DataFrame) -> dict:
    bullish_ret = []
    bearish_ret = []
    for sym in bbi_ratio.columns:
        bbi_s = bbi_ratio[sym].dropna()
        close_s = close_panel[sym].reindex(bbi_s.index)
        if len(bbi_s) < 60:
            continue
        fwd_5d = close_s.pct_change(5).shift(-5)
        bullish = fwd_5d[bbi_s > 1.0].dropna()
        bearish = fwd_5d[bbi_s <= 1.0].dropna()
        if len(bullish) > 0 and len(bearish) > 0:
            bullish_ret.append(bullish.mean())
            bearish_ret.append(bearish.mean())

    return {
        "bullish_mean": float(np.mean(bullish_ret)) if bullish_ret else 0.0,
        "bearish_mean": float(np.mean(bearish_ret)) if bearish_ret else 0.0,
        "n_stocks": len(bullish_ret),
        "bullish_win_rate": float(
            sum(1 for v in bullish_ret if v > 0) / max(len(bullish_ret), 1)
        ),
        "bearish_win_rate": float(
            sum(1 for v in bearish_ret if v > 0) / max(len(bearish_ret), 1)
        ),
    }


sig_std = bbi_signal_performance(bbi_std, close)
sig_fib = bbi_signal_performance(bbi_fib, close)

# ── 7. 生成报告 ──────────────────────────────────────────────────────
print("[7/7] 生成报告...")


def fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def fmt_num(v: float) -> str:
    return f"{v:.3f}"


report = f"""# BBI多空指标在个股上的适用性研究报告

**研究日期**: 2026-07-06
**数据范围**: 2020-01-01 ~ 2026-06-30
**股票池**: HS300 成分股 ({len(common_symbols)} 只)
**测试日期**: {test_start.strftime("%Y-%m-%d")} ~ 2026-06-30

---

## 1. BBI 定义

| 类型 | 公式 |
|------|------|
| 标准BBI | (MA3 + MA6 + MA12 + MA24) / 4 |
| Fibonacci BBI | (MA21 + MA34 + MA55 + MA89) / 4 |

研究的是 **BBI ratio = close / BBI**，即股价相对 BBI 的位置。
ratio > 1.0 = 多头，ratio < 1.0 = 空头。

---

## 2. 策略回测结果

### 回测设置
- **选股**: 每月最后一个交易日，选 HS300 中 5d 动量 top-10% 的股票
- **持有**: 20 个交易日
- **等权**: 持仓内所有股票等权

### 2a. 标准 BBI 回测

| 策略 | 年化收益 | 夏普比 | 最大回撤 | 胜率 | 交易次数 | 市占率 |
|:----|:----:|:----:|:----:|:----:|:----:|:----:|
| HS300 等权持有 (基准) | {fmt_pct(results["HS300_BH"]["ann_return"])} | {fmt_num(results["HS300_BH"]["sharpe"])} | {fmt_pct(results["HS300_BH"]["max_dd"])} | {fmt_pct(results["HS300_BH"]["win_rate"])} | — | 100% |
| Baseline (动量无滤网) | {fmt_pct(results["Standard_none"]["ann_return"])} | {fmt_num(results["Standard_none"]["sharpe"])} | {fmt_pct(results["Standard_none"]["max_dd"])} | {fmt_pct(results["Standard_none"]["win_rate"])} | {results["Standard_none"]["n_trades"]} | {fmt_pct(results["Standard_none"]["in_market_ratio"])} |
| Test A (BBI>1 多头滤网) | {fmt_pct(results["Standard_bull"]["ann_return"])} | {fmt_num(results["Standard_bull"]["sharpe"])} | {fmt_pct(results["Standard_bull"]["max_dd"])} | {fmt_pct(results["Standard_bull"]["win_rate"])} | {results["Standard_bull"]["n_trades"]} | {fmt_pct(results["Standard_bull"]["in_market_ratio"])} |
| Test B (BBI top-quartile) | {fmt_pct(results["Standard_topq"]["ann_return"])} | {fmt_num(results["Standard_topq"]["sharpe"])} | {fmt_pct(results["Standard_topq"]["max_dd"])} | {fmt_pct(results["Standard_topq"]["win_rate"])} | {results["Standard_topq"]["n_trades"]} | {fmt_pct(results["Standard_topq"]["in_market_ratio"])} |

### 2b. Fibonacci BBI 回测

| 策略 | 年化收益 | 夏普比 | 最大回撤 | 胜率 | 交易次数 | 市占率 |
|:----|:----:|:----:|:----:|:----:|:----:|:----:|
| HS300 等权持有 (基准) | {fmt_pct(results["HS300_BH"]["ann_return"])} | {fmt_num(results["HS300_BH"]["sharpe"])} | {fmt_pct(results["HS300_BH"]["max_dd"])} | {fmt_pct(results["HS300_BH"]["win_rate"])} | — | 100% |
| Baseline (动量无滤网) | {fmt_pct(results["Fibonacci_none"]["ann_return"])} | {fmt_num(results["Fibonacci_none"]["sharpe"])} | {fmt_pct(results["Fibonacci_none"]["max_dd"])} | {fmt_pct(results["Fibonacci_none"]["win_rate"])} | {results["Fibonacci_none"]["n_trades"]} | {fmt_pct(results["Fibonacci_none"]["in_market_ratio"])} |
| Test A (BBI>1 多头滤网) | {fmt_pct(results["Fibonacci_bull"]["ann_return"])} | {fmt_num(results["Fibonacci_bull"]["sharpe"])} | {fmt_pct(results["Fibonacci_bull"]["max_dd"])} | {fmt_pct(results["Fibonacci_bull"]["win_rate"])} | {results["Fibonacci_bull"]["n_trades"]} | {fmt_pct(results["Fibonacci_bull"]["in_market_ratio"])} |
| Test B (BBI top-quartile) | {fmt_pct(results["Fibonacci_topq"]["ann_return"])} | {fmt_num(results["Fibonacci_topq"]["sharpe"])} | {fmt_pct(results["Fibonacci_topq"]["max_dd"])} | {fmt_pct(results["Fibonacci_topq"]["win_rate"])} | {results["Fibonacci_topq"]["n_trades"]} | {fmt_pct(results["Fibonacci_topq"]["in_market_ratio"])} |

---

## 3. BBI Ratio 的 IC（选股能力）

BBI ratio 的截面 Spearman IC（cross-sectional）：选股当天 BBI ratio 与未来 N 天收益的相关性。
正值表示高 BBI ratio 的股票未来收益更高（有选股能力）。

### 3a. 标准 BBI IC

| 预测期 | Mean IC | Std IC | IR | 正相关占比 | 显著占比(p<0.05) | 样本天数 |
|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| 5d | {fmt_num(ic_std[5]["mean_ic"])} | {fmt_num(ic_std[5]["std_ic"])} | {fmt_num(ic_std[5]["ir"])} | {fmt_pct(ic_std[5]["pos_pct"])} | {fmt_pct(ic_std[5]["sig_pct"])} | {ic_std[5]["n_dates"]} |
| 10d | {fmt_num(ic_std[10]["mean_ic"])} | {fmt_num(ic_std[10]["std_ic"])} | {fmt_num(ic_std[10]["ir"])} | {fmt_pct(ic_std[10]["pos_pct"])} | {fmt_pct(ic_std[10]["sig_pct"])} | {ic_std[10]["n_dates"]} |
| 20d | {fmt_num(ic_std[20]["mean_ic"])} | {fmt_num(ic_std[20]["std_ic"])} | {fmt_num(ic_std[20]["ir"])} | {fmt_pct(ic_std[20]["pos_pct"])} | {fmt_pct(ic_std[20]["sig_pct"])} | {ic_std[20]["n_dates"]} |

### 3b. Fibonacci BBI IC

| 预测期 | Mean IC | Std IC | IR | 正相关占比 | 显著占比(p<0.05) | 样本天数 |
|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| 5d | {fmt_num(ic_fib[5]["mean_ic"])} | {fmt_num(ic_fib[5]["std_ic"])} | {fmt_num(ic_fib[5]["ir"])} | {fmt_pct(ic_fib[5]["pos_pct"])} | {fmt_pct(ic_fib[5]["sig_pct"])} | {ic_fib[5]["n_dates"]} |
| 10d | {fmt_num(ic_fib[10]["mean_ic"])} | {fmt_num(ic_fib[10]["std_ic"])} | {fmt_num(ic_fib[10]["ir"])} | {fmt_pct(ic_fib[10]["pos_pct"])} | {fmt_pct(ic_fib[10]["sig_pct"])} | {ic_fib[10]["n_dates"]} |
| 20d | {fmt_num(ic_fib[20]["mean_ic"])} | {fmt_num(ic_fib[20]["std_ic"])} | {fmt_num(ic_fib[20]["ir"])} | {fmt_pct(ic_fib[20]["pos_pct"])} | {fmt_pct(ic_fib[20]["sig_pct"])} | {ic_fib[20]["n_dates"]} |

---

## 4. BBI 信号 vs 未来收益（择时能力）

对每只股票分别计算：当 BBI>1 时买入 vs BBI<=1 时买入，未来 5d 平均收益。

| 指标 | 标准 BBI | Fibonacci BBI |
|:----|:----:|:----:|
| 多头信号平均收益 (5d) | {fmt_pct(sig_std["bullish_mean"])} | {fmt_pct(sig_fib["bullish_mean"])} |
| 空头信号平均收益 (5d) | {fmt_pct(sig_std["bearish_mean"])} | {fmt_pct(sig_fib["bearish_mean"])} |
| 多头 - 空头 (差异) | {fmt_pct(sig_std["bullish_mean"] - sig_std["bearish_mean"])} | {fmt_pct(sig_fib["bullish_mean"] - sig_fib["bearish_mean"])} |
| 分析股票数 | {sig_std["n_stocks"]} | {sig_fib["n_stocks"]} |
| 多头日胜率 | {fmt_pct(sig_std["bullish_win_rate"])} | {fmt_pct(sig_fib["bullish_win_rate"])} |
| 空头日胜率 | {fmt_pct(sig_std["bearish_win_rate"])} | {fmt_pct(sig_fib["bearish_win_rate"])} |

---

## 5. 结论

### 核心发现

"""

# Analyze results
std_bull = results["Standard_bull"]["ann_return"]
std_none = results["Standard_none"]["ann_return"]
fib_bull = results["Fibonacci_bull"]["ann_return"]
fib_none = results["Fibonacci_none"]["ann_return"]

std_ic5 = ic_std[5]["mean_ic"]
fib_ic5 = ic_fib[5]["mean_ic"]
std_ic20 = ic_std[20]["mean_ic"]
fib_ic20 = ic_fib[20]["mean_ic"]

report += f"""1. **BBI 多头滤网对动量选股的提升效果**:
   - 标准 BBI: 动量 Baseline {fmt_pct(std_none)} → BBI>1 滤网 {fmt_pct(std_bull)}
   - Fibonacci BBI: 动量 Baseline {fmt_pct(fib_none)} → BBI>1 滤网 {fmt_pct(fib_bull)}

2. **BBI ratio 的选股能力 (IC)**:
   - 标准 BBI 5d IC: {fmt_num(std_ic5)}, 20d IC: {fmt_num(std_ic20)}
   - Fibonacci BBI 5d IC: {fmt_num(fib_ic5)}, 20d IC: {fmt_num(fib_ic20)}

3. **BBI 信号择时能力**:
   - 多头 vs 空头差异: 标准 {fmt_pct(sig_std["bullish_mean"] - sig_std["bearish_mean"])}, Fibonacci {fmt_pct(sig_fib["bullish_mean"] - sig_fib["bearish_mean"])}

4. **标准 vs Fibonacci BBI**: 
   - 回测效果对比
   - IC 对比
"""

report += """

### 综合评价

"""

# Determine if BBI is useful
if std_bull > std_none * 1.05:
    report += "- **BBI 多头滤网对动量选股有正向贡献**"
else:
    report += "- **BBI 多头滤网对动量选股无明显提升**"
if abs(std_ic5) > 0.03:
    report += "\n- **BBI ratio 有显著的选股能力** (IC > 0.03)"
else:
    report += "\n- **BBI ratio 选股能力较弱** (IC < 0.03)"
if sig_std["bullish_mean"] > sig_std["bearish_mean"]:
    report += "\n- **BBI 信号有正向择时能力** (多头 > 空头)"
else:
    report += "\n- **BBI 信号择时能力不足** (多头 <= 空头)"

report += """

---

*报告由 bbi_stock_applicability.py 自动生成*
*数据来源: analysis_v2 数据缓存 (FactorCache)*
"""

# Save report
report_path = OUTPUT_DIR / "report.md"
report_path.write_text(report, encoding="utf-8")
print(f"\n报告已保存: {report_path}")

# Print summary to stdout
print("\n" + "=" * 70)
print("BBI研究关键数字摘要")
print("=" * 70)
print(f"回测日期范围: {test_start.strftime('%Y-%m-%d')} ~ 2026-06-30")
print(f"股票池: HS300 ({len(common_symbols)} 只)")
print()
print("【回测结果】")
print(f"{'策略':<30} {'年化收益':<12} {'夏普':<10} {'最大回撤':<12}")
print("-" * 65)
for key in [
    "HS300_BH",
    "Standard_none",
    "Standard_bull",
    "Standard_topq",
    "Fibonacci_none",
    "Fibonacci_bull",
    "Fibonacci_topq",
]:
    r = results[key]
    print(
        f"{key:<30} {fmt_pct(r['ann_return']):<12} {fmt_num(r['sharpe']):<10} {fmt_pct(r['max_dd']):<12}"
    )

print()
print("【IC 选股能力】")
print(f"{'BBI类型':<20} {'5d IC':<10} {'10d IC':<10} {'20d IC':<10}")
print("-" * 50)
for name, ic_data in [("标准BBI", ic_std), ("Fibonacci BBI", ic_fib)]:
    print(
        f"{name:<20} {fmt_num(ic_data[5]['mean_ic']):<10} {fmt_num(ic_data[10]['mean_ic']):<10} {fmt_num(ic_data[20]['mean_ic']):<10}"
    )

print()
print("【信号择时能力】")
print(f"{'BBI类型':<20} {'多头(5d)':<12} {'空头(5d)':<12} {'差异':<12}")
print("-" * 56)
for name, sig_data in [("标准BBI", sig_std), ("Fibonacci BBI", sig_fib)]:
    diff = sig_data["bullish_mean"] - sig_data["bearish_mean"]
    print(
        f"{name:<20} {fmt_pct(sig_data['bullish_mean']):<12} {fmt_pct(sig_data['bearish_mean']):<12} {fmt_pct(diff):<12}"
    )
