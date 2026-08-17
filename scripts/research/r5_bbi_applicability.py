#!/usr/bin/env python3
"""
BBI Applicability Study (r5).

BBI = (MA3 + MA6 + MA12 + MA24) / 4   (standard)
BBI = (MA21 + MA34 + MA55 + MA89) / 4 (Fibonacci)

Analyses:
  1. IC of BBI ratio vs forward 5d/10d/20d returns (HS300 stocks)
  2. BBI as timing filter on momentum strategy (HS300 stocks)
  3. BBI for ETF selection (apply BBI directly on ETFs)
  4. Signal overlap — bullish × forward return confusion matrix

Output: data_cache/temp/reports/r5_bbi/report.md
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("data_cache/temp/reports/r5_bbi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameters ────────────────────────────────────────────
START = "2020-01-01"
END = "2026-07-01"
BBI_STD_WINDOWS = (3, 6, 12, 24)
BBI_FIB_WINDOWS = (21, 34, 55, 89)
MOM_WINDOW = 20
HOLD_DAYS = 20
TOP_PCT = 0.10

# ── Helpers ────────────────────────────────────────────────


def _ma(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=w).mean()


def compute_bbi_ratio(close: pd.DataFrame, windows: tuple) -> pd.DataFrame:
    bbi = sum(_ma(close, w) for w in windows) / len(windows)
    return close / bbi


def fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def fmt_num(v: float) -> str:
    return f"{v:.4f}"


def ann_ret(daily_rets: pd.Series) -> float:
    return float(daily_rets.mean() * 252)


def ann_vol(daily_rets: pd.Series) -> float:
    return float(daily_rets.std() * np.sqrt(252))


def sharpe_ratio(daily_rets: pd.Series) -> float:
    ar = ann_ret(daily_rets)
    av = ann_vol(daily_rets)
    return ar / av if av > 1e-10 else 0.0


def max_dd(daily_rets: pd.Series) -> float:
    cum = (1 + daily_rets).cumprod()
    rmax = cum.expanding().max()
    dd = (cum - rmax) / rmax
    return float(dd.min())


# ── 1. Load HS300 stock data ───────────────────────────────
print("=" * 65)
print("r5: BBI Applicability Study")
print("=" * 65)
print(f"\n[1] Loading market data ({START} ~ {END})...")

from analysis_v2.core.factor_cache import FactorCache

cache = FactorCache()
panel = cache.load_market_panel(START, END, columns=["close"])
close_all = panel["close"]

# HS300 constituents (standard ~300 stocks)
hs300_path = Path("data_cache/market_data/meta/industry")
hs300 = None
# Read index_weight to get HS300 constituents
iw_path = Path("data_cache/market_data/daily/index_weight")
if iw_path.exists():
    iw_dates = sorted(iw_path.glob("date=*"))
    if iw_dates:
        latest = iw_dates[-1]
        for f in latest.glob("*.parquet"):
            df = pd.read_parquet(f)
            if "index_code" in df.columns:
                hs300_mask = df["index_code"].astype(str).str.contains("000300")
                symbols = df.loc[hs300_mask, "symbol"].dropna().unique()
                hs300 = sorted(s.upper().strip() for s in symbols if s)
            break

if hs300 is None or len(hs300) == 0:
    # fallback: top 500 by market cap
    print(
        "  WARNING: HS300 constituents not found, using top 500 symbols by data availability"
    )
    hs300 = list(close_all.columns[:500])

# Normalize to lower case (FactorCache stores lower case)
hs300_norm = [s.lower() for s in hs300]
common = [s for s in hs300_norm if s in close_all.columns]
print(f"  HS300 constituents found: {len(hs300)}, available in data: {len(common)}")
close = close_all[common].dropna(how="all", axis=1)

# ── 2. Compute BBI ratios ──────────────────────────────────
print("\n[2] Computing BBI ratios...")
bbi_std = compute_bbi_ratio(close, BBI_STD_WINDOWS)
bbi_fib = compute_bbi_ratio(close, BBI_FIB_WINDOWS)

max_warmup = max(max(BBI_STD_WINDOWS), max(BBI_FIB_WINDOWS))
bbi_std = bbi_std.iloc[max_warmup:]
bbi_fib = bbi_fib.iloc[max_warmup:]
close = close.reindex(bbi_std.index)
print(f"  Standard BBI:   {bbi_std.shape}")
print(f"  Fibonacci BBI:  {bbi_fib.shape}")

# ── Analysis 1: IC of BBI ratio ────────────────────────────
print("\n[3] Analysis 1: IC of BBI ratio vs forward returns...")


def compute_bbic_ic(
    bbi: pd.DataFrame, close_p: pd.DataFrame, fwd_periods: list[int]
) -> dict:
    results = {}
    for fwd in fwd_periods:
        fwd_ret = close_p.pct_change(fwd).shift(-fwd)
        common_idx = bbi.index.intersection(fwd_ret.index)
        ic_vals, p_vals = [], []
        for dt in common_idx:
            x = bbi.loc[dt].dropna()
            y = fwd_ret.loc[dt].dropna()
            cs = x.index.intersection(y.index)
            if len(cs) < 30:
                continue
            xv, yv = x[cs].values, y[cs].values
            if np.std(xv) < 1e-10 or np.std(yv) < 1e-10:
                continue
            r, p = spearmanr(xv, yv)
            if not np.isnan(r):
                ic_vals.append(r)
                p_vals.append(p)
        n = len(ic_vals)
        mean_ic = float(np.mean(ic_vals)) if ic_vals else 0.0
        std_ic = float(np.std(ic_vals)) if ic_vals else 0.0
        results[fwd] = {
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ir": mean_ic / std_ic if std_ic > 1e-10 and n > 1 else 0.0,
            "t_stat": mean_ic / (std_ic / np.sqrt(n))
            if std_ic > 1e-10 and n > 1
            else 0.0,
            "pos_pct": float(sum(1 for v in ic_vals if v > 0)) / n if n > 0 else 0.0,
            "sig_pct": float(sum(1 for v in p_vals if v < 0.05)) / n if n > 0 else 0.0,
            "n_dates": n,
        }
    return results


ic_std = compute_bbic_ic(bbi_std, close, [5, 10, 20])
ic_fib = compute_bbic_ic(bbi_fib, close, [5, 10, 20])

# ── Analysis 2: BBI as timing filter on momentum ──────────
print("\n[4] Analysis 2: BBI as timing filter...")


def backtest_bbi_timing(
    close_p: pd.DataFrame,
    bbi: pd.DataFrame,
    hold: int = HOLD_DAYS,
    top_pct: float = TOP_PCT,
    filter_type: str = "none",
) -> dict:
    """filter_type: 'none' (baseline), 'bull' (bbi>1.0), 'topq' (bbi top quartile)"""
    momentum = close_p.pct_change(MOM_WINDOW)
    monthly = close_p.resample("ME").last().index
    monthly = monthly[
        (monthly >= close_p.index[int(len(close_p) * 0.3)])
        & (monthly < close_p.index[-1])
    ]

    trade_rets = []
    for rb in monthly:
        if rb not in close_p.index:
            continue
        idx = close_p.index.get_loc(rb)
        c = close_p.loc[rb]
        m = momentum.loc[rb]
        b = bbi.loc[rb]
        valid = c.notna() & m.notna() & b.notna()
        if valid.sum() < 10:
            continue
        m, c, b = m[valid], c[valid], b[valid]
        n_pick = max(1, int(len(m) * top_pct))
        picks = m.nlargest(n_pick).index.tolist()

        if filter_type == "bull":
            picks = [s for s in picks if s in b.index and b[s] > 1.0]
        elif filter_type == "topq":
            thresh = b.quantile(0.75)
            picks = [s for s in picks if s in b.index and b[s] >= thresh]

        if not picks:
            continue

        end_idx = min(idx + hold, len(close_p) - 1)
        end_close = close_p.iloc[end_idx][picks]
        entry = c[picks]
        rets = (end_close / entry - 1).dropna()
        trade_rets.extend(rets.values)

    trade_rets = pd.Series(trade_rets)
    if len(trade_rets) < 5:
        return {
            "n_trades": len(trade_rets),
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "win_rate": 0.0,
        }

    ann = trade_rets.mean() * (252 / hold)
    vol = trade_rets.std() * np.sqrt(252 / hold)
    sr = ann / vol if vol > 1e-10 else 0.0
    cum = (1 + trade_rets).cumprod()
    rmax = cum.expanding().max()
    dd = (cum - rmax) / rmax
    return {
        "n_trades": len(trade_rets),
        "ann_ret": float(ann),
        "sharpe": float(sr),
        "max_dd": float(dd.min()),
        "win_rate": float((trade_rets > 0).mean()),
    }


bt_results = {}
for name, bbi_data in [("Standard", bbi_std), ("Fibonacci", bbi_fib)]:
    for ftype in ["none", "bull", "topq"]:
        label = f"{name}_{ftype}"
        bt_results[label] = backtest_bbi_timing(close, bbi_data, filter_type=ftype)

# HS300 buy-and-hold benchmark
hs300_rets = close.mean(axis=1).pct_change().dropna()
bt_results["HS300_BH"] = {
    "n_trades": len(hs300_rets),
    "ann_ret": ann_ret(hs300_rets),
    "sharpe": sharpe_ratio(hs300_rets),
    "max_dd": max_dd(hs300_rets),
    "win_rate": float((hs300_rets > 0).mean()),
}

# ── Analysis 3: BBI for ETF selection ──────────────────────
print("\n[5] Analysis 3: BBI for ETF selection...")

# Load ETF data
from pathlib import Path as PPath

etf_dates = sorted(PPath("data_cache/market_data/daily/etf_hist").glob("date=*"))
etf_records = []
for d in etf_dates:
    try:
        dt = pd.to_datetime(d.name.replace("date=", ""))
    except Exception:
        continue
    if dt < pd.to_datetime(START) or dt > pd.to_datetime(END):
        continue
    for f in d.glob("*.parquet"):
        df = pd.read_parquet(f)
        df["date"] = dt
        etf_records.append(df)
        break

if etf_records:
    etf_raw = pd.concat(etf_records, ignore_index=True)
    etf_close = etf_raw.pivot_table(
        index="date", columns="etf_code", values="close", aggfunc="first"
    )
    etf_close = etf_close.apply(pd.to_numeric, errors="coerce").sort_index()
    # filter: only ETFs with > 80% data coverage
    min_dates = int(len(etf_close) * 0.8)
    etf_close = etf_close.loc[:, etf_close.notna().sum() >= min_dates]
    print(
        f"  ETF close panel: {etf_close.shape}, date range: {etf_close.index[0]:%Y-%m-%d} ~ {etf_close.index[-1]:%Y-%m-%d}"
    )

    # Compute BBI for ETFs
    etf_bbi_std = compute_bbi_ratio(etf_close, BBI_STD_WINDOWS).iloc[max_warmup:]
    etf_bbi_fib = compute_bbi_ratio(etf_close, BBI_FIB_WINDOWS).iloc[max_warmup:]
    etf_close_aligned = etf_close.reindex(etf_bbi_std.index)

    # ETF momentum strategy (buy top 3 by 20d momentum)
    def etf_strategy(
        close_p: pd.DataFrame,
        bbi: pd.DataFrame | None = None,
        use_bbi: bool = False,
        use_momentum: bool = False,
    ) -> dict:
        monthly = close_p.resample("ME").last().index
        monthly = monthly[
            (monthly > close_p.index[int(len(close_p) * 0.3)])
            & (monthly < close_p.index[-1])
        ]
        trade_rets = []
        for rb in monthly:
            if rb not in close_p.index:
                continue
            idx = close_p.index.get_loc(rb)
            c = close_p.loc[rb]
            valid = c.notna()
            if valid.sum() < 5:
                continue
            c = c[valid]
            if use_bbi and bbi is not None:
                b = bbi.loc[rb].reindex(c.index).dropna()
                if len(b) < 3:
                    continue
                picks = b.nlargest(3).index.tolist()
            elif use_momentum:
                m = close_p.pct_change(MOM_WINDOW).loc[rb].reindex(c.index).dropna()
                if len(m) < 3:
                    continue
                picks = m.nlargest(3).index.tolist()
            else:
                continue

            end_idx = min(idx + HOLD_DAYS, len(close_p) - 1)
            end_close = close_p.iloc[end_idx][picks]
            rets = (end_close / c[picks] - 1).dropna()
            trade_rets.extend(rets.values)

        trade_rets = pd.Series(trade_rets)
        if len(trade_rets) < 5:
            return {
                "n_trades": len(trade_rets),
                "ann_ret": 0.0,
                "sharpe": 0.0,
                "max_dd": 0.0,
                "win_rate": 0.0,
            }
        ann = trade_rets.mean() * (252 / HOLD_DAYS)
        vol = trade_rets.std() * np.sqrt(252 / HOLD_DAYS)
        sr = ann / vol if vol > 1e-10 else 0.0
        cum = (1 + trade_rets).cumprod()
        rmax = cum.expanding().max()
        dd = (cum - rmax) / rmax
        return {
            "n_trades": len(trade_rets),
            "ann_ret": float(ann),
            "sharpe": float(sr),
            "max_dd": float(dd.min()),
            "win_rate": float((trade_rets > 0).mean()),
        }

    etf_results = {
        "ETF_Std_BBI": etf_strategy(etf_close_aligned, etf_bbi_std, use_bbi=True),
        "ETF_Fib_BBI": etf_strategy(etf_close_aligned, etf_bbi_fib, use_bbi=True),
        "ETF_Momentum": etf_strategy(etf_close_aligned, use_momentum=True),
    }
    # ETF benchmark
    etf_bh_rets = etf_close_aligned.mean(axis=1).pct_change().dropna()
    etf_results["ETF_EW_Benchmark"] = {
        "n_trades": len(etf_bh_rets),
        "ann_ret": ann_ret(etf_bh_rets),
        "sharpe": sharpe_ratio(etf_bh_rets),
        "max_dd": max_dd(etf_bh_rets),
        "win_rate": float((etf_bh_rets > 0).mean()),
    }
else:
    print("  No ETF data available, skipping Analysis 3")
    etf_results = {}

# ── Analysis 4: Signal overlap ─────────────────────────────
print("\n[6] Analysis 4: BBI signal overlap analysis...")

fwd_5d = close.pct_change(5).shift(-5)
sig_records = []
for dt in bbi_std.index:
    if dt not in fwd_5d.index:
        continue
    b = bbi_std.loc[dt].dropna()
    f5 = fwd_5d.loc[dt].dropna()
    cs = b.index.intersection(f5.index)
    if len(cs) < 10:
        continue
    b = b[cs]
    f5 = f5[cs]
    bullish_pct = (b > 1.0).mean()
    fwd_pos_pct = (f5 > 0).mean()
    # confusion matrix counts
    bb = ((b > 1.0) & (f5 > 0)).sum()
    bm = ((b > 1.0) & (f5 <= 0)).sum()
    nb = ((b <= 1.0) & (f5 > 0)).sum()
    nm = ((b <= 1.0) & (f5 <= 0)).sum()
    total = bb + bm + nb + nm
    sig_records.append(
        {
            "date": dt,
            "bullish_pct": bullish_pct,
            "fwd_pos_pct": fwd_pos_pct,
            "agree_pct": (bb + nm) / total if total > 0 else 0.0,
            "bb": bb,
            "bm": bm,
            "nb": nb,
            "nm": nm,
        }
    )
sig_df = pd.DataFrame(sig_records)

# ── Generate Report ────────────────────────────────────────
print("\n[7] Generating report...")


# --- IC table ---
def ic_table(ic_data: dict, label: str) -> str:
    rows = ""
    for p in [5, 10, 20]:
        d = ic_data[p]
        rows += f"| {p}d | {fmt_num(d['mean_ic'])} | {fmt_num(d['std_ic'])} | {fmt_num(d['ir'])} | {fmt_num(d['t_stat'])} | {fmt_pct(d['pos_pct'])} | {fmt_pct(d['sig_pct'])} | {d['n_dates']} |\n"
    return rows


# --- Backtest table ---
def bt_table(bt: dict, keys: list[str]) -> str:
    rows = ""
    for k in keys:
        d = bt[k]
        rows += f"| {k} | {fmt_pct(d['ann_ret'])} | {fmt_num(d['sharpe'])} | {fmt_pct(d['max_dd'])} | {fmt_pct(d['win_rate'])} | {d['n_trades']} |\n"
    return rows


report = f"""# BBI 多空指标适用性研究 (r5)

**研究日期**: 2026-07-07
**数据范围**: {START} ~ {END}
**股票池**: HS300 成分股 ({len(common)} 只可用)
**ETF 池**: {etf_close.shape[1] if etf_results else 0} 只 (80%+ 数据覆盖率)

## BBI 定义

| 类型 | 公式 |
|------|------|
| 标准 BBI | (MA3 + MA6 + MA12 + MA24) / 4 |
| Fibonacci BBI | (MA21 + MA34 + MA55 + MA89) / 4 |

BBI ratio = close / BBI. ratio > 1.0 → 多头, ratio < 1.0 → 空头.

---

## 分析 1: BBI Ratio 的 IC (选股能力)

截面 Spearman IC: 选股日 BBI ratio 与未来 N 天收益的相关性.

### 1a. 标准 BBI IC

| 预测期 | Mean IC | Std IC | IR | t-stat | 正相关% | 显著% (p<0.05) | 样本天数 |
|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
{ic_table(ic_std, "标准 BBI")}

### 1b. Fibonacci BBI IC

| 预测期 | Mean IC | Std IC | IR | t-stat | 正相关% | 显著% (p<0.05) | 样本天数 |
|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
{ic_table(ic_fib, "Fibonacci BBI")}

---

## 分析 2: BBI 作为动量择时滤网

策略: 每月末选 HS300 中 {MOM_WINDOW}d 动量 top {TOP_PCT * 100:.0f}% 的股票,持有 {HOLD_DAYS}d,等权.

| 策略 | 年化收益 | 夏普 | 最大回撤 | 胜率 | 交易次数 |
|:----|:----:|:----:|:----:|:----:|:----:|
{bt_table(bt_results, ["HS300_BH", "Standard_none", "Standard_bull", "Standard_topq", "Fibonacci_none", "Fibonacci_bull", "Fibonacci_topq"])}

---

## 分析 3: BBI 用于 ETF 选择

策略: 每月末选 BBI ratio 最高的 top-3 ETF (或 momentum top-3),持有 {HOLD_DAYS}d,等权.
"""

if etf_results:
    report += f"""
| 策略 | 年化收益 | 夏普 | 最大回撤 | 胜率 | 交易次数 |
|:----|:----:|:----:|:----:|:----:|:----:|
{bt_table(etf_results, ["ETF_EW_Benchmark", "ETF_Std_BBI", "ETF_Fib_BBI", "ETF_Momentum"])}
"""
else:
    report += "\n(无 ETF 数据)\n"

report += f"""
---

## 分析 4: BBI 信号覆盖与重叠分析

### 4a. BBI 多头信号比例 (标准 BBI)

- 平均每天多头信号 (BBI ratio > 1.0): {fmt_pct(sig_df["bullish_pct"].mean())}
- 中位数: {fmt_pct(sig_df["bullish_pct"].median())}
- 标准差: {fmt_pct(sig_df["bullish_pct"].std())}
- 10% 分位: {fmt_pct(sig_df["bullish_pct"].quantile(0.1))}
- 90% 分位: {fmt_pct(sig_df["bullish_pct"].quantile(0.9))}

### 4b. BBI 与未来收益的一致性

| 指标 | 值 |
|:----|:----:|
| BBI 与未来 5d 收益正向一致 (both pos / both neg) | {fmt_pct(sig_df["agree_pct"].mean())} |
| BBI 多头时未来 5d 正收益占比 | {fmt_pct(sig_df["fwd_pos_pct"].mean())} |

### 4c. 混淆矩阵 (平均每天)

| | 未来 5d 正收益 | 未来 5d 负收益 |
|:----|:----:|:----:|
| BBI 多头 (ratio > 1) | {sig_df["bb"].mean():.0f} | {sig_df["bm"].mean():.0f} |
| BBI 空头 (ratio ≤ 1) | {sig_df["nb"].mean():.0f} | {sig_df["nm"].mean():.0f} |

### 4d. BBI 时点分布

- 样本总天数: {len(sig_df)}
- BBI 多头比例 > 80% 的天数: {len(sig_df[sig_df["bullish_pct"] > 0.8])} ({fmt_pct((sig_df["bullish_pct"] > 0.8).mean())})
- BBI 多头比例 < 20% 的天数: {len(sig_df[sig_df["bullish_pct"] < 0.2])} ({fmt_pct((sig_df["bullish_pct"] < 0.2).mean())})

---

## 总结

### IC 结论
"""

# Determine IC strength
for label, ic_data in [("标准 BBI", ic_std), ("Fibonacci BBI", ic_fib)]:
    m5 = ic_data[5]["mean_ic"]
    m20 = ic_data[20]["mean_ic"]
    report += f"- **{label}**: 5d IC = {fmt_num(m5)}, 20d IC = {fmt_num(m20)}. "
    if abs(m5) > 0.03 or abs(m20) > 0.03:
        report += "有选股能力."
    else:
        report += "选股能力较弱."
    report += "\n"

report += """
### 择时滤网结论
"""

st_bull = bt_results["Standard_bull"]["ann_ret"]
st_none = bt_results["Standard_none"]["ann_ret"]
fib_bull = bt_results["Fibonacci_bull"]["ann_ret"]
fib_none = bt_results["Fibonacci_none"]["ann_ret"]

report += f"- 标准 BBI 滤网: {fmt_pct(st_none)} → {fmt_pct(st_bull)} (差异 {fmt_pct(st_bull - st_none)})\n"
report += f"- Fibonacci BBI 滤网: {fmt_pct(fib_none)} → {fmt_pct(fib_bull)} (差异 {fmt_pct(fib_bull - fib_none)})\n"
if st_bull > st_none * 1.03:
    report += "- ✅ 标准 BBI 多头滤网对动量选股有正向提升\n"
else:
    report += "- ❌ 标准 BBI 多头滤网对动量选股无明显提升\n"
if fib_bull > fib_none * 1.03:
    report += "- ✅ Fibonacci BBI 多头滤网对动量选股有正向提升\n"
else:
    report += "- ❌ Fibonacci BBI 多头滤网对动量选股无明显提升\n"

if etf_results:
    report += """
### ETF 选择结论
"""
    etf_std = etf_results["ETF_Std_BBI"]["ann_ret"]
    etf_fib = etf_results["ETF_Fib_BBI"]["ann_ret"]
    etf_mom = etf_results["ETF_Momentum"]["ann_ret"]
    etf_bh = etf_results["ETF_EW_Benchmark"]["ann_ret"]
    report += f"- 标准 BBI ETF 选基: {fmt_pct(etf_std)}\n"
    report += f"- Fibonacci BBI ETF 选基: {fmt_pct(etf_fib)}\n"
    report += f"- 动量 ETF 选基: {fmt_pct(etf_mom)}\n"
    report += f"- ETF 等权基准: {fmt_pct(etf_bh)}\n"

report += f"""
### 信号覆盖结论
- BBI 平均每天 {fmt_pct(sig_df["bullish_pct"].mean())} 的股票处于多头
- BBI 与未来收益的一致性: {fmt_pct(sig_df["agree_pct"].mean())}
"""

report += """
---
*报告由 scripts/research/r5_bbi_applicability.py 自动生成*
*数据来源: FactorCache (行情), ETF hist 数据*
"""

# Save
report_path = OUTPUT_DIR / "report.md"
report_path.write_text(report, encoding="utf-8")
print(f"  Report saved: {report_path}")

# ── Stdout summary ─────────────────────────────────────────
print("\n")
print("=" * 65)
print("KEY FINDINGS SUMMARY")
print("=" * 65)
print("\n[Analysis 1: IC]")
print(f"  {'BBI Type':<20} {'5d IC':<10} {'10d IC':<10} {'20d IC':<10} {'5d IR':<10}")
print(f"  {'-' * 55}")
for name, ic in [("Standard", ic_std), ("Fibonacci", ic_fib)]:
    print(
        f"  {name:<20} {fmt_num(ic[5]['mean_ic']):<10} {fmt_num(ic[10]['mean_ic']):<10} {fmt_num(ic[20]['mean_ic']):<10} {fmt_num(ic[5]['ir']):<10}"
    )

print("\n[Analysis 2: Timing Filter]")
print(f"  {'Strategy':<25} {'Ann Ret':<12} {'Sharpe':<10} {'Max DD':<12}")
print(f"  {'-' * 59}")
for k in [
    "HS300_BH",
    "Standard_none",
    "Standard_bull",
    "Fibonacci_none",
    "Fibonacci_bull",
]:
    d = bt_results[k]
    print(
        f"  {k:<25} {fmt_pct(d['ann_ret']):<12} {fmt_num(d['sharpe']):<10} {fmt_pct(d['max_dd']):<12}"
    )

if etf_results:
    print("\n[Analysis 3: ETF Selection]")
    print(f"  {'Strategy':<25} {'Ann Ret':<12} {'Sharpe':<10} {'Max DD':<12}")
    print(f"  {'-' * 59}")
    for k in ["ETF_EW_Benchmark", "ETF_Std_BBI", "ETF_Fib_BBI", "ETF_Momentum"]:
        d = etf_results[k]
        print(
            f"  {k:<25} {fmt_pct(d['ann_ret']):<12} {fmt_num(d['sharpe']):<10} {fmt_pct(d['max_dd']):<12}"
        )

print("\n[Analysis 4: Signal Overlap]")
print(f"  Avg daily BBI bullish ratio: {fmt_pct(sig_df['bullish_pct'].mean())}")
print(f"  BBI vs fwd ret agreement:    {fmt_pct(sig_df['agree_pct'].mean())}")
print(
    f"  BBI bullish → fwd positive:  {fmt_pct((sig_df['bb'] / (sig_df['bb'] + sig_df['bm'] + 1e-10)).mean())}"
)

print(f"\nReport: {report_path}")
