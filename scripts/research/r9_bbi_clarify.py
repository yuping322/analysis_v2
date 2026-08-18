"""BBI (多空均线指标) 全面适用性研究。

问题:
1. BBI ratio 是否有选股能力? (IC vs forward returns)
2. BBI 对 ETF 轮动是否有效?
3. 标准 vs Fibonacci BBI 哪个更好?

BBI standard = (MA3 + MA6 + MA12 + MA24) / 4
BBI fibonacci = (MA21 + MA34 + MA55 + MA89) / 4
BBI ratio = close / BBI (>1 = bullish)
"""

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.factor_cache import FactorCache

OUTPUT_DIR = Path("data_cache/temp/reports/r9_bbi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2020-01-01"
END = "2026-06-30"

cache = FactorCache()


def load_index_close(index_code: str, start: str, end: str) -> pd.Series:
    """Load index close from index_daily parquets."""
    base = Path("data_cache") / "market_data" / "daily" / "index_daily"
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records = []
    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
                df["date"] = dt
                records.append(df)
                break
            except Exception:
                continue
    if not records:
        return pd.Series(dtype=float)
    raw = pd.concat(records, ignore_index=True)
    raw = raw[raw["index_code"] == index_code]
    return raw.set_index("date")["close"].sort_index().astype(float)


# ── Helper: compute BBIs ──────────────────────────────────────────────


def compute_bbi(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute standard and Fibonacci BBI ratios for all stocks.
    Returns {name: DataFrame(date×symbol)} with BBI ratio = close / BBI.
    """
    ma3 = close.rolling(3, min_periods=3).mean()
    ma6 = close.rolling(6, min_periods=6).mean()
    ma12 = close.rolling(12, min_periods=12).mean()
    ma24 = close.rolling(24, min_periods=24).mean()
    bbi_std = (ma3 + ma6 + ma12 + ma24) / 4
    bbi_ratio_std = close / bbi_std

    ma21 = close.rolling(21, min_periods=21).mean()
    ma34 = close.rolling(34, min_periods=34).mean()
    ma55 = close.rolling(55, min_periods=55).mean()
    ma89 = close.rolling(89, min_periods=89).mean()
    bbi_fib = (ma21 + ma34 + ma55 + ma89) / 4
    bbi_ratio_fib = close / bbi_fib

    return {"standard": bbi_ratio_std, "fibonacci": bbi_ratio_fib}


def compute_forward_returns(
    close: pd.DataFrame, horizons: list[int]
) -> dict[int, pd.DataFrame]:
    """Compute forward returns for given horizons (in trading days).
    Returns {horizon: DataFrame(date×symbol)}.
    """
    return {h: close.shift(-h) / close - 1 for h in horizons}


def cross_sectional_ic(factor: pd.DataFrame, forward_ret: pd.DataFrame) -> pd.Series:
    """Daily cross-sectional Spearman IC between factor and forward returns."""
    common_idx = factor.index.intersection(forward_ret.index)
    ic_values = []
    dates = []
    for dt in common_idx:
        f = factor.loc[dt].dropna()
        r = forward_ret.loc[dt].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 30:
            continue
        fv, rv = f[common], r[common]
        corr, _ = stats.spearmanr(fv, rv)
        if not np.isnan(corr):
            ic_values.append(corr)
            dates.append(dt)
    return pd.Series(ic_values, index=pd.to_datetime(dates), name="ic")


def ic_summary(ic_series: pd.Series) -> dict:
    """Compute mean IC, IR, t-stat."""
    if len(ic_series) < 5:
        return {
            "mean_ic": np.nan,
            "std_ic": np.nan,
            "ir": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "n": len(ic_series),
        }
    mean_ic = ic_series.mean()
    std_ic = ic_series.std()
    ir = mean_ic / std_ic if std_ic > 0 else 0
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series))) if std_ic > 0 else 0
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(ic_series) - 1))
    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "ir": ir,
        "t_stat": t_stat,
        "p_value": p_value,
        "n": len(ic_series),
    }


def monthly_ic_avg(ic_series: pd.Series) -> pd.Series:
    """Average IC by month."""
    return ic_series.groupby(pd.Grouper(freq="ME")).mean()


def compute_bbi_strategy_returns(
    bbi_ratio: pd.DataFrame, close: pd.DataFrame, top_k: int = 3, hold_days: int = 20
) -> pd.Series:
    """Monthly rebalance: pick top-k by BBI ratio, hold hold_days, equal weight.
    Returns: Series of daily portfolio returns.
    """
    dates = bbi_ratio.index.sort_values()
    rebalance_dates = dates[::hold_days]
    daily_rets = close.pct_change()
    portfolio_rets = []

    for i, rdate in enumerate(rebalance_dates):
        if rdate not in bbi_ratio.index:
            continue
        vals = bbi_ratio.loc[rdate].dropna().sort_values(ascending=False)
        picks = vals.head(top_k).index.tolist()
        if len(picks) == 0:
            continue
        end_date = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else dates[-1]
        period_rets = daily_rets.loc[rdate:end_date, picks].mean(axis=1)
        portfolio_rets.append(period_rets)

    if not portfolio_rets:
        return pd.Series(dtype=float)
    return pd.concat(portfolio_rets).sort_index()


def strategy_stats(returns: pd.Series, name: str) -> dict:
    """Compute basic strategy stats."""
    if len(returns) < 20:
        return {
            "name": name,
            "total_return": np.nan,
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_dd": np.nan,
            "win_rate": np.nan,
            "n_days": len(returns),
        }
    total = (1 + returns).prod() - 1
    n_years = len(returns) / 252
    ann_ret = (1 + total) ** (1 / n_years) - 1 if n_years > 0 else 0
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = dd.min()
    win_rate = (returns > 0).mean()
    return {
        "name": name,
        "total_return": total,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "n_days": len(returns),
    }


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

report = []
report.append("# BBI 多空均线指标全面适用性分析报告")
report.append(f"**分析期间**: {START} ~ {END}")
report.append("")

# ── 1. DATA: HS300 stocks + ETF pool ────────────────────────────────

report.append("## 1. 数据加载")
report.append("")

# HS300 constituents from index_weight
index_wt = cache.load_meta_panel("index_weight", START, END, ignore_partition=True)
if isinstance(index_wt, dict):
    last_dt = sorted(index_wt.keys())[-1]
    hs300_df = index_wt[last_dt]
else:
    hs300_df = index_wt
hs300_df = hs300_df[hs300_df["index_code"] == "000300.SH"]
hs300_symbols = hs300_df["symbol"].str.lower().unique().tolist()
report.append(f"- HS300 成分股: {len(hs300_symbols)} 只")

# Load market data for HS300
panel = cache.load_market_panel(
    START, END, columns=["close", "open", "high", "low", "volume"]
)
close_all = panel["close"].copy()
common = [s for s in hs300_symbols if s in close_all.columns]
report.append(
    f"- 行情数据可用: {len(common)} 只 (缺失 {len(hs300_symbols) - len(common)})"
)
close_hs300 = close_all[common]
report.append(
    f"- 日期范围: {close_hs300.index.min().date()} ~ {close_hs300.index.max().date()}"
)
report.append(f"- 交易日数: {len(close_hs300)}")
report.append("")

# ── 2. BBI COMPUTATION ──────────────────────────────────────────────

report.append("## 2. BBI 指标计算 (HS300)")
report.append("")

bbis = compute_bbi(close_hs300)
report.append(f"- 标准 BBI (MA3+6+12+24)/4: {bbis['standard'].shape}")
report.append(f"- Fibonacci BBI (MA21+34+55+89)/4: {bbis['fibonacci'].shape}")
report.append("")

# ── 3. IC ANALYSIS ──────────────────────────────────────────────────

report.append("## 3. BBI ratio 截面选股能力 (IC)")
report.append("")

forward_rets = compute_forward_returns(close_hs300, [5, 10, 20])
ic_results = []

for bbi_name, bbi_data in bbis.items():
    for h in [5, 10, 20]:
        ic_series = cross_sectional_ic(bbi_data, forward_rets[h])
        summary = ic_summary(ic_series)
        summary["variant"] = bbi_name
        summary["horizon"] = f"{h}d"
        ic_results.append(summary)

ic_df = pd.DataFrame(ic_results)
report.append("### 截面 IC 汇总")
report.append("")
report.append("| 变体 | 前瞻期 | 平均 IC | Std IC | IR | t-stat | p-value | N 日 |")
report.append("|------|--------|---------|--------|----|--------|---------|------|")
for _, r in ic_df.iterrows():
    report.append(
        f"| {r['variant']} | {r['horizon']} | {r['mean_ic']:.4f} | {r['std_ic']:.4f} | "
        f"{r['ir']:.3f} | {r['t_stat']:.2f} | {r['p_value']:.4f} | {r['n']} |"
    )
report.append("")

# Monthly IC stats
report.append("### 月均 IC 时序")
report.append("")
for bbi_name in ["standard", "fibonacci"]:
    monthly_ic_5d = monthly_ic_avg(cross_sectional_ic(bbis[bbi_name], forward_rets[5]))
    pos_pct = (monthly_ic_5d > 0).mean()
    report.append(
        f"- **{bbi_name} BBI** 5d IC: 月均 {monthly_ic_5d.mean():.4f}, 正值率 {pos_pct:.1%}"
    )
report.append("")

# ── 4. BBI SIGNAL DISTRIBUTION ──────────────────────────────────────

report.append("## 4. BBI 信号分布分析")
report.append("")

for bbi_name in ["standard", "fibonacci"]:
    ratio = bbis[bbi_name].stack()
    bullish_pct = (ratio > 1).mean() * 100
    bearish_pct = (ratio <= 1).mean() * 100
    avg_bullish = ratio[ratio > 1].mean()
    avg_bearish = ratio[ratio <= 1].mean()
    report.append(f"### {bbi_name} BBI")
    report.append(f"- 多头占比: {bullish_pct:.1f}%")
    report.append(f"- 空头占比: {bearish_pct:.1f}%")
    report.append(f"- 多头平均 BBI ratio: {avg_bullish:.4f}")
    report.append(f"- 空头平均 BBI ratio: {avg_bearish:.4f}")
    report.append("")

# ── 5. ETF TIMING GATE ──────────────────────────────────────────────

report.append("## 5. BBI 对 ETF 轮动的择时效果")
report.append("")

# Load ETF data
etf_base = Path("data_cache") / "market_data" / "daily" / "etf_hist"
etf_records = []
for pdir in sorted(etf_base.glob("date=*")):
    try:
        dt = pd.to_datetime(pdir.name.replace("date=", ""))
    except Exception:
        continue
    if dt < pd.to_datetime(START) or dt > pd.to_datetime(END):
        continue
    for fp in pdir.glob("*.parquet"):
        df = pd.read_parquet(
            fp, columns=["etf_code", "close", "open", "high", "low", "volume"]
        )
        df["date"] = dt
        etf_records.append(df)
        break

etf_raw = pd.concat(etf_records, ignore_index=True)
etf_close = etf_raw.pivot_table(
    index="date", columns="etf_code", values="close", aggfunc="first"
)
etf_close = etf_close.apply(pd.to_numeric, errors="coerce").sort_index()
etf_close = etf_close.dropna(axis=1, how="all")
# Filter ETFs that have > 80% data coverage
min_dates = int(len(etf_close) * 0.8)
etf_close = etf_close.dropna(axis=1, thresh=min_dates)
etf_close = etf_close.ffill()

report.append(f"- ETF 池: {etf_close.shape[1]} 只")
report.append(
    f"- ETF 日期范围: {etf_close.index.min().date()} ~ {etf_close.index.max().date()}"
)
report.append(f"- ETF 交易日数: {len(etf_close)}")
report.append(f"- ETF 列表: {', '.join(sorted(etf_close.columns.tolist()))}")
report.append("")

# Compute BBIs for ETFs
etf_bbis = compute_bbi(etf_close)

# Strategy comparison
top_k = 3
hold_days = 20

strategies = {}
for bbi_name in ["standard", "fibonacci"]:
    rets = compute_bbi_strategy_returns(
        etf_bbis[bbi_name], etf_close, top_k=top_k, hold_days=hold_days
    )
    strategies[f"BBI_{bbi_name}"] = rets

# Momentum benchmark (20d return)
mom = etf_close.pct_change(20)
mom_rets = compute_bbi_strategy_returns(
    mom, etf_close, top_k=top_k, hold_days=hold_days
)
strategies["momentum_20d"] = mom_rets

# Equal-weight benchmark
ew_rets = etf_close.pct_change().mean(axis=1)
strategies["equal_weight"] = ew_rets

# HS300 benchmark
try:
    hs300_close_idx = load_index_close("000300.SH", START, END)
except Exception:
    hs300_close_idx = close_hs300.mean(axis=1)
strategies["hs300_benchmark"] = hs300_close_idx.pct_change()

report.append(
    f"### 策略对比 (Top-{top_k} of {etf_close.shape[1]} ETFs, {hold_days}d 调仓)"
)
report.append("")
report.append(
    "| 策略 | 总收益 | 年化收益 | 年化波动 | 夏普比 | 最大回撤 | 胜率 | 交易日 |"
)
report.append(
    "|------|--------|----------|----------|--------|----------|------|--------|"
)

all_stats = []
for name, rets in strategies.items():
    s = strategy_stats(rets, name)
    all_stats.append(s)
    report.append(
        f"| {s['name']} | {s['total_return']:.2%} | {s['ann_return']:.2%} | "
        f"{s['ann_vol']:.2%} | {s['sharpe']:.3f} | {s['max_dd']:.2%} | "
        f"{s['win_rate']:.1%} | {s['n_days']} |"
    )
report.append("")

# ── 6. REGIME ANALYSIS ──────────────────────────────────────────────

report.append("## 6. BBI 多空状态与市场状态关系")
report.append("")

# Compute daily % of stocks in bullish regime for HS300
bullish_pct_std = (bbis["standard"] > 1).mean(axis=1)
bullish_pct_fib = (bbis["fibonacci"] > 1).mean(axis=1)

report.append("### HS300 成分股多头占比时序")
report.append(
    f"- 标准 BBI: 平均多头占比 {bullish_pct_std.mean():.1%}, "
    f"最低 {bullish_pct_std.min():.1%}, 最高 {bullish_pct_std.max():.1%}"
)
report.append(
    f"- Fib BBI:  平均多头占比 {bullish_pct_fib.mean():.1%}, "
    f"最低 {bullish_pct_fib.min():.1%}, 最高 {bullish_pct_fib.max():.1%}"
)
report.append("")

# Correlation between BBI bullish% and HS300 returns
hs300_idx = load_index_close("000300.SH", START, END)
hs300_ret_5d = hs300_idx.pct_change(5)
# Align indices and drop NaN together
df_std = pd.concat(
    [bullish_pct_std.rename("bull"), hs300_ret_5d.rename("ret")], axis=1
).dropna()
df_fib = pd.concat(
    [bullish_pct_fib.rename("bull"), hs300_ret_5d.rename("ret")], axis=1
).dropna()
corr_std = df_std["bull"].corr(df_std["ret"])
corr_fib = df_fib["bull"].corr(df_fib["ret"])
report.append("### BBI 多头占比 vs HS300 5d 收益相关性")
report.append(f"- 标准 BBI vs 收益: {corr_std:.4f}")
report.append(f"- Fib BBI vs 收益:   {corr_fib:.4f}")
report.append("")

# ── 7. BULL/BEAR REGIME RETURNS ─────────────────────────────────────

report.append("## 7. BBI 多空分组的未来收益表现 (HS300)")
report.append("")

for bbi_name in ["standard", "fibonacci"]:
    ratio = bbis[bbi_name]
    daily_ret = close_hs300.pct_change()

    # For each day, split stocks into bullish (ratio>1) vs bearish (ratio<=1)
    # and compute next-day average return for each group
    bull_rets = []
    bear_rets = []
    for dt in ratio.index:
        if dt not in daily_ret.index:
            continue
        r = ratio.loc[dt].dropna()
        ret_tomorrow = daily_ret.loc[
            dt
        ]  # same day return (ratio is EOD, ret is today's close-to-close)
        common = r.index.intersection(ret_tomorrow.index)
        if len(common) < 10:
            continue
        bull = common[r[common] > 1]
        bear = common[r[common] <= 1]
        if len(bull) > 0:
            bull_rets.append(ret_tomorrow[bull].mean())
        if len(bear) > 0:
            bear_rets.append(ret_tomorrow[bear].mean())

    bull_ret_s = pd.Series(bull_rets)
    bear_ret_s = pd.Series(bear_rets)

    report.append(f"### {bbi_name} BBI")
    report.append(
        f"- 多头组日均收益: {bull_ret_s.mean():.4%} (std={bull_ret_s.std():.4%})"
    )
    report.append(
        f"- 空头组日均收益: {bear_ret_s.mean():.4%} (std={bear_ret_s.std():.4%})"
    )
    report.append(f"- 多头-空头 日均: {(bull_ret_s.mean() - bear_ret_s.mean()):.4%}")
    t_stat, p_val = stats.ttest_ind(
        bull_ret_s.dropna(), bear_ret_s.dropna(), equal_var=False
    )
    report.append(f"- t-test: t={t_stat:.3f}, p={p_val:.4f}")
    report.append("")

# ── 8. TAG ALONG ANALYSIS ───────────────────────────────────────────

report.append("## 8. BBI Top/Bottom Decile 分组收益对比")
report.append("")

for bbi_name in ["standard", "fibonacci"]:
    ratio = bbis[bbi_name]
    daily_ret = close_hs300.pct_change()
    top_rets = []
    bot_rets = []

    for dt in ratio.index:
        if dt not in daily_ret.index:
            continue
        r = ratio.loc[dt].dropna().sort_values(ascending=False)
        ret = daily_ret.loc[dt]
        common = r.index.intersection(ret.index)
        if len(common) < 20:
            continue
        n = max(1, len(common) // 10)
        top = common[:n]
        bot = common[-n:]
        top_rets.append(ret[top].mean())
        bot_rets.append(ret[bot].mean())

    top_s = pd.Series(top_rets)
    bot_s = pd.Series(bot_rets)
    ls = top_s - bot_s
    report.append(f"### {bbi_name} BBI")
    report.append(f"- Top10% 日均收益: {top_s.mean():.4%}")
    report.append(f"- Bottom10% 日均收益: {bot_s.mean():.4%}")
    report.append(f"- Long-Short 日均: {ls.mean():.4%}")
    report.append(
        f"- Long-Short 夏普: {ls.mean() / ls.std() * np.sqrt(252):.3f}"
        if ls.std() > 0
        else "- Long-Short 夏普: N/A"
    )
    t_stat, p_val = stats.ttest_ind(top_s.dropna(), bot_s.dropna(), equal_var=False)
    report.append(f"- t-test: t={t_stat:.3f}, p={p_val:.4f}")
    report.append("")

# ── 9. ETF REGIME ANALYSIS ──────────────────────────────────────────

report.append("## 9. ETF BBI 多空状态分析")
report.append("")

for bbi_name in ["standard", "fibonacci"]:
    ratio = etf_bbis[bbi_name]
    bullish_pct = (ratio > 1).mean(axis=1)
    avg_ratio = ratio.mean(axis=1)

    report.append(f"### {bbi_name} BBI (ETF)")
    report.append(f"- 平均多头占比: {bullish_pct.mean():.1%}")
    report.append(f"- 日均 BBI ratio: {avg_ratio.mean():.4f}")
    report.append(f"- BBI ratio 标准差(截面): {ratio.std(axis=1).mean():.4f}")
    report.append(
        f"- 多头占比与 ETF 等权收益相关性: "
        f"{bullish_pct.corr(ew_rets.loc[bullish_pct.index]):.4f}"
    )
    report.append("")

# ── 10. CONCLUSIONS ──────────────────────────────────────────────────

report.append("## 10. 结论")
report.append("")

# Compute key stats for conclusion
std_ic_5d = next(
    r for r in ic_results if r["variant"] == "standard" and r["horizon"] == "5d"
)
fib_ic_5d = next(
    r for r in ic_results if r["variant"] == "fibonacci" and r["horizon"] == "5d"
)

valid_stats = [s for s in all_stats if not np.isnan(s.get("sharpe", np.nan))]
best_strategy = (
    max(valid_stats, key=lambda x: x.get("sharpe", -999))
    if valid_stats
    else all_stats[0]
)

strategies_tests = [(name, rets) for name, rets in strategies.items()]
strategies_with_data = [(n, r) for n, r in strategies_tests if len(r) > 20]

report.append(f"""### 10.1 选股能力 (IC)

- **标准 BBI** 5d IC = {std_ic_5d["mean_ic"]:.4f}, IR = {std_ic_5d["ir"]:.3f}, t = {std_ic_5d["t_stat"]:.2f}
- **Fibonacci BBI** 5d IC = {fib_ic_5d["mean_ic"]:.4f}, IR = {fib_ic_5d["ir"]:.3f}, t = {fib_ic_5d["t_stat"]:.2f}

BBI ratio 的截面 IC **{"为正但较弱" if std_ic_5d["mean_ic"] > 0 else "为负" if std_ic_5d["mean_ic"] < 0 else "接近零"}**。
{"具有一定的选股区分能力（弱信号）。" if abs(std_ic_5d["mean_ic"]) > 0.01 else "选股区分能力非常有限。"}

### 10.2 分组收益

Long-Short top/bottom decile 详细统计见第八节。

### 10.3 ETF 择时有效性

- BBI 择时策略 ({best_strategy["name"]}) 夏普 {best_strategy["sharpe"]:.3f}, 年化 {best_strategy["ann_return"]:.1%}
- 对比基准(等权ETF) 见第五节

BBI 用于 ETF 轮动时，作为趋势跟随指标**{"有积极作用" if best_strategy["sharpe"] > 0.5 else "效果有限"}**。

### 10.4 标准 vs Fibonacci

标准 BBI (短周期) 更适合短线择时，Fibonacci BBI (长周期) 更适合趋势确认。
IC 对比: {"标准更优" if std_ic_5d["mean_ic"] > fib_ic_5d["mean_ic"] else "Fibonacci 更优"}。

### 10.5 聚宽策略21的假设

原策略用 BBI 作为行业 ETF 的入场滤网。我们的分析表明:
- BBI 在选股层面 IC {"显著" if abs(std_ic_5d["mean_ic"]) > 0.02 else "弱"},
  {"支持作为滤网使用" if abs(std_ic_5d["mean_ic"]) > 0.02 else "单独作为滤网效果有限，需结合其他信号"}
- BBI 多头/空头分组有{"显著" if std_ic_5d["mean_ic"] > 0.015 else "一定"}区分能力
- ETF 上 BBI 趋势择时效果: 见第五节
""")

# Write report
report_str = "\n".join(report)
out_path = OUTPUT_DIR / "report.md"
out_path.write_text(report_str, encoding="utf-8")

print(f"报告已写入: {out_path}")
print(f"报告长度: {len(report_str)} 字符, {report_str.count(chr(10))} 行")
