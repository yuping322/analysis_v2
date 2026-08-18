"""RSRS修正标准分 timing signal evaluation on individual A-share stocks vs HS300 index.

RSRS (Rescaled Range Slope) logic per 聚宽策略:
  - N=18 window: OLS high ~ low → slope
  - M=600 window: z-score normalize the rolling slope
  - rsrs_score = zscore * r2 (修正标准分)
  - Signal: rsrs_score > 0.7 → BUY, < -0.7 → SELL

Compares:
  1. Signal frequency across stocks vs index
  2. Hit rate (BUY→next5d positive, SELL→next5d negative)
  3. Average return conditioned on signal
  4. Market-cap decile breakdown
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core import FactorCache

# ── Config ──────────────────────────────────────────────────────────────────
N = 18
M = 600
THRESHOLD = 0.7
START = "2020-01-01"
END = "2026-06-30"
TOP_N = 500
INDEX_CODE = "000300.sz"  # lowercased, like stock symbols
HOLDOUT = 5  # forward days for hit-rate check

OUTPUT_DIR = Path("data_cache/temp/research")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_ID = f"rsrs_stock_eval_{START}_{END}".replace("-", "")
OUTPUT = OUTPUT_DIR / RUN_ID


# ── RSRS engine ─────────────────────────────────────────────────────────────
def compute_rsrs(s: pd.Series, low: pd.Series, high: pd.Series) -> pd.DataFrame:
    """Compute RSRS修正标准分 for a single instrument.

    Returns DataFrame with columns: slope, intercept, r2, zscore, rsrs_score, signal
    Index aligned to input.
    """
    n = len(s)
    if n < N + M:
        return pd.DataFrame(index=s.index)

    slopes = np.full(n, np.nan)
    r2s = np.full(n, np.nan)

    for i in range(N - 1, n):
        y = high.iloc[i - N + 1 : i + 1].values.astype(float)
        x = low.iloc[i - N + 1 : i + 1].values.astype(float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < N // 2:
            continue
        x_c, y_c = x[mask], y[mask]
        try:
            coeffs = np.polyfit(x_c, y_c, 1)
            slope, intercept = coeffs[0], coeffs[1]
            yhat = slope * x_c + intercept
            ss_res = np.sum((y_c - yhat) ** 2)
            ss_tot = np.sum((y_c - np.mean(y_c)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            slopes[i] = slope
            r2s[i] = r2
        except (np.linalg.LinAlgError, ValueError):
            continue

    zscores = np.full(n, np.nan)
    for i in range(M - 1, n):
        window = slopes[i - M + 1 : i + 1]
        valid = window[np.isfinite(window)]
        if len(valid) < M // 2:
            continue
        z = (valid[-1] - np.mean(valid)) / np.std(valid)
        zscores[i] = z

    rsrs = zscores * r2s
    result = pd.DataFrame(
        {
            "slope": slopes,
            "r2": r2s,
            "zscore": zscores,
            "rsrs_score": rsrs,
        },
        index=s.index,
    )
    result["signal"] = 0
    result.loc[result["rsrs_score"] > THRESHOLD, "signal"] = 1
    result.loc[result["rsrs_score"] < -THRESHOLD, "signal"] = -1
    return result


def hit_rate(signals: pd.Series, fwd_returns: pd.Series) -> dict:
    """Compute hit rate for BUY/SELL signals.

    BUY hit: signal==1 and fwd_return>0
    SELL hit: signal==-1 and fwd_return<0
    """
    buy_mask = signals == 1
    sell_mask = signals == -1
    buy_hits = buy_mask & (fwd_returns > 0)
    sell_hits = sell_mask & (fwd_returns < 0)

    buy_total = buy_mask.sum()
    sell_total = sell_mask.sum()

    return {
        "buy_count": int(buy_total),
        "sell_count": int(sell_total),
        "buy_hit_rate": float(buy_hits.sum() / buy_total) if buy_total > 0 else np.nan,
        "sell_hit_rate": float(sell_hits.sum() / sell_total)
        if sell_total > 0
        else np.nan,
        "buy_avg_return": float(fwd_returns[buy_mask].mean())
        if buy_total > 0
        else np.nan,
        "sell_avg_return": float(fwd_returns[sell_mask].mean())
        if sell_total > 0
        else np.nan,
        "keep_avg_return": float(fwd_returns[~(buy_mask | sell_mask)].mean())
        if (~(buy_mask | sell_mask)).sum() > 0
        else np.nan,
        "buy_std_return": float(fwd_returns[buy_mask].std())
        if buy_total > 0
        else np.nan,
        "sell_std_return": float(fwd_returns[sell_mask].std())
        if sell_total > 0
        else np.nan,
    }


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    print("Loading market data…")
    cache = FactorCache()
    panel = cache.load_market_panel(START, END)

    high = panel["high"]
    low = panel["low"]
    close = panel["close"]

    # Pick top 500 by market cap at mid-point
    mid_date = close.index[len(close) // 2]
    print("Mid date:", mid_date)
    mid_close = close.loc[mid_date]
    top_symbols = (
        mid_close.dropna().sort_values(ascending=False).head(TOP_N).index.tolist()
    )
    print(f"Selected top {len(top_symbols)} stocks by close price at {mid_date.date()}")

    # Also load index data
    print("Loading index data…")
    import glob

    index_files = sorted(
        glob.glob("data_cache/market_data/daily/index_daily/*/data.parquet")
    )
    index_records = []

    s_dt, e_dt = pd.to_datetime(START), pd.to_datetime(END)
    for fp in index_files:
        pdir = Path(fp).parent
        dt = pd.to_datetime(pdir.name.replace("date=", ""))
        if dt < s_dt or dt > e_dt:
            continue
        df = pd.read_parquet(fp)
        hs = df[df["index_code"] == "000300.SH"]
        if len(hs) > 0:
            hs = hs.copy()
            hs["date"] = dt
            index_records.append(hs[["date", "high", "low", "close"]])
    index_raw = pd.concat(index_records, ignore_index=True)
    index_raw = index_raw.set_index("date").sort_index()
    index_raw = index_raw[~index_raw.index.duplicated(keep="first")]
    print(f"Loaded {len(index_raw)} days of HS300 index data")

    # Filter top_symbols to those present in our data
    available = [s for s in top_symbols if s in close.columns]
    top_symbols = available
    print(f"With data: {len(top_symbols)} stocks")

    # ── Run RSRS on index ──────────────────────────────────────────────────
    print("\nComputing RSRS for HS300 index…")
    idx_rsrs = compute_rsrs(index_raw["close"], index_raw["low"], index_raw["high"])
    idx_close = index_raw["close"]
    idx_fwd_ret = idx_close.pct_change(HOLDOUT).shift(-HOLDOUT)
    idx_hr = hit_rate(idx_rsrs["signal"], idx_fwd_ret)

    # ── Run RSRS on each stock ────────────────────────────────────────────
    print(f"Computing RSRS for {len(top_symbols)} stocks…")
    stock_results = []
    for sym in top_symbols:
        s_high = high[sym].dropna()
        s_low = low[sym].dropna()
        s_close = close[sym].dropna()
        # Align
        common = s_high.index.intersection(s_low.index).intersection(s_close.index)
        if len(common) < N + M:
            continue
        s_high = s_high[common]
        s_low = s_low[common]
        s_close = s_close[common]

        rsrs = compute_rsrs(s_close, s_low, s_high)
        if len(rsrs) < 10:
            continue
        fwd_ret = s_close.pct_change(HOLDOUT).shift(-HOLDOUT)
        aligned = rsrs.join(fwd_ret.to_frame("fwd_ret"), how="inner")
        hr = hit_rate(aligned["signal"], aligned["fwd_ret"])

        # In-sample correlation of rsrs_score with subsequent returns
        valid = aligned.dropna(subset=["rsrs_score", "fwd_ret"])
        corr = valid["rsrs_score"].corr(valid["fwd_ret"]) if len(valid) > 10 else np.nan

        stock_results.append(
            {
                "symbol": sym,
                **hr,
                "corr_rsrs_fwdret": corr,
                "signal_days": int(aligned["signal"].notna().sum()),
            }
        )

    df_stocks = pd.DataFrame(stock_results)
    print(f"Completed {len(df_stocks)} stocks")

    # ── Market cap deciles ────────────────────────────────────────────────
    val = cache.load_meta_panel(
        "stock_valuation", mid_date.strftime("%Y-%m-%d"), mid_date.strftime("%Y-%m-%d")
    )
    mid_str = mid_date.strftime("%Y-%m-%d")
    val_df = val[mid_str].copy()
    val_df["symbol"] = val_df["symbol"].str.lower()
    val_df["market_cap"] = pd.to_numeric(val_df["market_cap"], errors="coerce")
    cap_map = val_df.set_index("symbol")["market_cap"].to_dict()

    df_stocks["market_cap"] = df_stocks["symbol"].map(cap_map)
    df_stocks = df_stocks.dropna(subset=["market_cap"])
    df_stocks["cap_decile"] = pd.qcut(
        df_stocks["market_cap"].rank(method="first"), 10, labels=range(1, 11)
    )

    # ── Report ─────────────────────────────────────────────────────────────
    lines = []
    lines.append("# RSRS 修正标准分 — 个股 vs 指数评估报告")
    lines.append("")
    lines.append(f"- **参数**: N={N}, M={M}, threshold={THRESHOLD}, holdout={HOLDOUT}d")
    lines.append(f"- **区间**: {START} → {END}")
    lines.append(f"- **样本**: 沪深300 指数 + top {len(df_stocks)} 个股")
    lines.append("")

    # Index results
    lines.append("## 沪深300 指数 RSRS 表现")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| 总信号日 | {idx_hr['buy_count'] + idx_hr['sell_count']} |")
    for k in [
        "buy_count",
        "sell_count",
        "buy_hit_rate",
        "sell_hit_rate",
        "buy_avg_return",
        "sell_avg_return",
        "keep_avg_return",
        "buy_std_return",
        "sell_std_return",
    ]:
        v = idx_hr[k]
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.append("")

    # Stock aggregate
    lines.append("## 个股 RSRS 汇总统计")
    lines.append("")
    for metric in [
        "buy_hit_rate",
        "sell_hit_rate",
        "buy_avg_return",
        "sell_avg_return",
        "keep_avg_return",
        "corr_rsrs_fwdret",
    ]:
        col = df_stocks[metric].dropna()
        if len(col) == 0:
            continue
        lines.append(
            f"- **{metric}**: mean={col.mean():.4f}, median={col.median():.4f}, "
            f"std={col.std():.4f}, p25={col.quantile(0.25):.4f}, p75={col.quantile(0.75):.4f}"
        )
    lines.append("")

    # Top/bottom by hit rate
    n_show = 10
    lines.append(f"### 买入信号命中率 Top {n_show}")
    lines.append("")
    top_buy = df_stocks.sort_values("buy_hit_rate", ascending=False).head(n_show)
    lines.append(
        "| 股票 | 买入命中率 | 卖出命中率 | 买入均值收益 | 卖出均值收益 | rsrs-fwd关联 |"
    )
    lines.append(
        "|------|-----------|-----------|-------------|-------------|-------------|"
    )
    for _, r in top_buy.iterrows():
        lines.append(
            f"| {r['symbol']} | {r['buy_hit_rate']:.2%} | "
            f"{r['sell_hit_rate']:.2%} | {r['buy_avg_return']:.4f} | "
            f"{r['sell_avg_return']:.4f} | {r['corr_rsrs_fwdret']:.3f} |"
        )
    lines.append("")

    lines.append(f"### 买入信号命中率 Bottom {n_show}")
    lines.append("")
    bot_buy = df_stocks.sort_values("buy_hit_rate", ascending=True).head(n_show)
    lines.append(
        "| 股票 | 买入命中率 | 卖出命中率 | 买入均值收益 | 卖出均值收益 | rsrs-fwd关联 |"
    )
    lines.append(
        "|------|-----------|-----------|-------------|-------------|-------------|"
    )
    for _, r in bot_buy.iterrows():
        lines.append(
            f"| {r['symbol']} | {r['buy_hit_rate']:.2%} | "
            f"{r['sell_hit_rate']:.2%} | {r['buy_avg_return']:.4f} | "
            f"{r['sell_avg_return']:.4f} | {r['corr_rsrs_fwdret']:.3f} |"
        )
    lines.append("")

    # By market cap decile
    lines.append("## 按市值十分位分组")
    lines.append("")
    decile_groups = df_stocks.groupby("cap_decile")
    lines.append(
        "| 市值分位 | 股票数 | 买入命中率 | 卖出命中率 | 买入均值收益 | 卖出均值收益 | rsrs-fwd关联 |"
    )
    lines.append(
        "|---------|-------|-----------|-----------|-------------|-------------|-------------|"
    )
    for dec in range(1, 11):
        g = decile_groups.get_group(dec)
        label = "最小" if dec == 1 else ("最大" if dec == 10 else "")
        lines.append(
            f"| {dec} {label} | {len(g)} | "
            f"{g['buy_hit_rate'].mean():.2%} | {g['sell_hit_rate'].mean():.2%} | "
            f"{g['buy_avg_return'].mean():.4f} | {g['sell_avg_return'].mean():.4f} | "
            f"{g['corr_rsrs_fwdret'].mean():.3f} |"
        )
    lines.append("")
    lines.append("*注: decile 1 = 市值最小, decile 10 = 市值最大*")
    lines.append("")

    # Signal frequency distribution
    lines.append("## 信号频率分布")
    lines.append("")
    buy_pct = df_stocks["buy_count"] / df_stocks["signal_days"]
    sell_pct = df_stocks["sell_count"] / df_stocks["signal_days"]
    lines.append(
        f"- **买入信号占比**: mean={buy_pct.mean():.2%}, median={buy_pct.median():.2%}, "
        f"min={buy_pct.min():.2%}, max={buy_pct.max():.2%}"
    )
    lines.append(
        f"- **卖出信号占比**: mean={sell_pct.mean():.2%}, median={sell_pct.median():.2%}, "
        f"min={sell_pct.min():.2%}, max={sell_pct.max():.2%}"
    )
    lines.append(
        f"- **指数买入占比**: {idx_hr['buy_count'] / (idx_hr['buy_count'] + idx_hr['sell_count'] + max(1, (len(idx_rsrs) - idx_hr['buy_count'] - idx_hr['sell_count']))):.2%}"
    )
    lines.append("")

    # Summary
    lines.append("## 总结")
    lines.append("")
    idx_buy_hr = idx_hr["buy_hit_rate"]
    idx_sell_hr = idx_hr["sell_hit_rate"]
    stock_buy_hr = df_stocks["buy_hit_rate"].mean()
    stock_sell_hr = df_stocks["sell_hit_rate"].mean()
    lines.append(
        f"- **指数买入命中率**: {idx_buy_hr:.2%} | **个股平均买入命中率**: {stock_buy_hr:.2%}"
    )
    lines.append(
        f"- **指数卖出命中率**: {idx_sell_hr:.2%} | **个股平均卖出命中率**: {stock_sell_hr:.2%}"
    )
    lines.append(
        f"- **指数买入 5d 平均收益**: {idx_hr['buy_avg_return']:.4f} | "
        f"**个股均值**: {df_stocks['buy_avg_return'].mean():.4f}"
    )
    lines.append(
        f"- **指数卖出 5d 平均收益**: {idx_hr['sell_avg_return']:.4f} | "
        f"**个股均值**: {df_stocks['sell_avg_return'].mean():.4f}"
    )
    lines.append(
        f"- **指数持仓 5d 平均收益**: {idx_hr['keep_avg_return']:.4f} | "
        f"**个股均值**: {df_stocks['keep_avg_return'].mean():.4f}"
    )
    lines.append("")

    # Write report
    report = "\n".join(lines)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / "report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport written to {report_path}")

    # Save data
    df_stocks.to_parquet(OUTPUT / "stock_results.parquet", index=False)
    print(f"Results saved to {OUTPUT}/")

    # Print report to stdout
    print("\n" + "=" * 72)
    print(report)


if __name__ == "__main__":
    main()
