#!/usr/bin/env python3
"""
Multi-Factor Ranking Strategy with Regime Detection
====================================================
基于分析优先级:
  1. Regime-conditional factor model (市场状态条件因子模型)
  2. Dynamic factor weighting via rolling IC (动态权重)
  3. 高价值基本面因子 (F-Score, SUE, M-Score, 质量因子)

数据源:
  - consolidated_v3/ → 基本面因子 (F_SCORE, M_SCORE, sue, ocfp, yoy_roe)
  - stock_daily/     → 日收益率、价格
  - index_daily/     → 指数数据 (CSI300)

策略:
  - 每 20 交易日 (每月) 调仓
  - 截面因子复合得分排名, Top 20% 等权做多
  - 市场状态调整敞口 (HIGH_VOL 减仓)
  - 0.15% 交易成本 (双边)
"""

import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACTORS_DIR = os.path.join(PROJECT_ROOT, "data_cache", "factors")
STOCK_DIR = os.path.join(
    PROJECT_ROOT, "data_cache", "market_data", "daily", "stock_daily"
)
INDEX_DIR = os.path.join(
    PROJECT_ROOT, "data_cache", "market_data", "daily", "index_daily"
)
OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "data_cache", "temp", "research", "best_strategy_v3"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── 因子定义 ───────────────────────────────────────────

FACTOR_DEFS = [
    #  (列名,       方向,    分组,    基础权重)
    ("F_SCORE", +1, "quality", 1.5),  # Piotroski F-Score
    ("M_SCORE", -1, "quality", 0.8),  # Beneish M-Score
    ("sue", +1, "momentum", 1.5),  # SUE
    ("altman_z", +1, "safety", 1.0),  # Altman Z-Score
    ("yoy_roe", +1, "growth", 1.0),  # ROE YoY
    ("yoy_eps", +1, "growth", 0.8),  # EPS YoY
    ("ocfp", +1, "quality", 1.0),  # OCF / Price
    ("yoy_np_q", +1, "growth", 0.5),  # NP QoQ
    ("yoy_or_q", +1, "growth", 0.5),  # Rev QoQ
    ("current_ratio", +1, "safety", 0.5),  # Current Ratio
    ("debt_asset_ratio", -1, "safety", 0.8),  # Debt/Asset
    ("cash_to_current_liability", +1, "safety", 0.5),
]

COL_NAMES = [f[0] for f in FACTOR_DEFS]
GROUPS = list(set(f[2] for f in FACTOR_DEFS))
GROUP_WEIGHTS = {}
for _, _, g, w in FACTOR_DEFS:
    GROUP_WEIGHTS[g] = GROUP_WEIGHTS.get(g, 0) + w


# ─── 数据加载 ───────────────────────────────────────────


def load_stock_returns(start_str, end_str):
    """加载股票日行情 (使用 ParquetFile 逐文件读取, 避免 schema merge 问题)"""
    t0 = time.time()
    print(f"  Stock daily {start_str} → {end_str} ...", flush=True)
    sd = datetime.strptime(start_str, "%Y-%m-%d")
    ed = datetime.strptime(end_str, "%Y-%m-%d")

    frames, nfiles = [], 0
    for dname in sorted(os.listdir(STOCK_DIR)):
        date_s = dname.replace("date=", "")
        try:
            dt = datetime.strptime(date_s, "%Y-%m-%d")
        except ValueError:
            continue
        if dt < sd or dt > ed:
            continue
        fp = os.path.join(STOCK_DIR, dname, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            avail = {c.name for c in pf.schema}
            want = [
                c for c in ["symbol", "change_pct", "close", "volume"] if c in avail
            ]
            df = pf.read(columns=want).to_pandas()
            df["date"] = date_s
            frames.append(df)
            nfiles += 1
        except Exception:
            continue

    if not frames:
        msg = "No stock data loaded!"
        raise RuntimeError(msg)
    result = pd.concat(frames, ignore_index=True)
    result["symbol"] = result["symbol"].str.lower().str.strip()
    result = result[result["change_pct"].notna() & (result["close"] > 0)]
    print(
        f"  → {len(result):,} rows, {result['date'].nunique()}D, "
        f"{result['symbol'].nunique()} stocks [{nfiles} files] "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return result


def load_index_returns(start_str, end_str):
    """加载指数行情 (用于状态感知, 但实际使用截面波动率)"""
    t0 = time.time()
    sd = datetime.strptime(start_str, "%Y-%m-%d")
    ed = datetime.strptime(end_str, "%Y-%m-%d")
    rows = []
    for dname in sorted(os.listdir(INDEX_DIR)):
        date_s = dname.replace("date=", "")
        try:
            dt = datetime.strptime(date_s, "%Y-%m-%d")
        except ValueError:
            continue
        if dt < sd or dt > ed:
            continue
        fp = os.path.join(INDEX_DIR, dname, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            df = pf.read().to_pandas()
            m = df[df["index_code"] == "000300.SH"]
            if len(m) > 0:
                r = m.iloc[0]
                rows.append({"date": date_s, "close": float(r["close"])})
        except Exception:
            continue
    result = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    if len(result) > 0:
        result["return"] = result["close"].pct_change().fillna(0.0)
        print(f"  Index: {len(result)} days in {time.time() - t0:.1f}s", flush=True)
    return result


def load_factors_for(date_strs):
    """从 consolidated_v3 加载因子"""
    t0 = time.time()
    print(f"  Loading factors for {len(date_strs)} dates ...", flush=True)
    frames = []
    for ds in date_strs:
        y, m, d = ds.split("-")
        fp = os.path.join(
            FACTORS_DIR, "consolidated_v3", y, f"factors_{y}{m}{d}.parquet"
        )
        if not os.path.exists(fp):
            continue
        try:
            pf = pq.ParquetFile(fp)
            avail = {c.name for c in pf.schema}
            want = ["symbol"] + [
                c for c in COL_NAMES if c in avail or c.lower() in avail
            ]
            want = list(dict.fromkeys(want))
            if len(want) <= 1:
                continue
            df = pf.read(columns=want).to_pandas()
            df["date"] = ds
            df["symbol"] = df["symbol"].str.lower().str.strip()
            frames.append(df)
        except Exception:
            continue
    if not frames:
        msg = "No factors loaded!"
        raise RuntimeError(msg)
    result = pd.concat(frames, ignore_index=True)
    # 统一列名到小写 (因子列)
    remap = {}
    for c in result.columns:
        if c.lower() != c and c not in ("symbol", "date"):
            lc = c.lower()
            if lc not in result.columns and lc in (x.lower() for x in COL_NAMES):
                remap[c] = lc
    if remap:
        result = result.rename(columns=remap)
    print(
        f"  → {len(result):,} rows, {result['date'].nunique()} dates "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return result


# ─── 因子复合得分 ─────────────────────────────────────────


def compute_scores(factor_df):
    """截面 rank-normalized z-score, 分组加权复合"""
    scores = {}
    for ds in factor_df["date"].unique():
        fd = factor_df[factor_df["date"] == ds].set_index("symbol")
        if len(fd) < 30:
            continue
        composite = pd.Series(0.0, index=fd.index)
        total_gw = 0.0
        for grp in GROUPS:
            gw = GROUP_WEIGHTS[grp]
            gf = [f for f in FACTOR_DEFS if f[2] == grp]
            gs_list = []
            total_fw = 0.0
            for name, direction, _, fw in gf:
                lc = name.lower()
                if lc not in fd.columns:
                    continue
                vals = fd[lc].astype(float)
                vv = vals.dropna()
                if len(vv) < 20:
                    continue
                ranks = vals.rank(pct=True)
                if direction == -1:
                    ranks = 1.0 - ranks
                mu, sigma = ranks.mean(), ranks.std()
                if sigma < 1e-8:
                    continue
                z = ((ranks - mu) / sigma).clip(-3, 3)
                gs_list.append(z * fw)
                total_fw += fw
            if not gs_list or total_fw <= 0:
                continue
            group_z = sum(gs_list) / total_fw
            composite += group_z * gw
            total_gw += gw
        if total_gw > 0:
            scores[ds] = composite / total_gw
    return scores


# ─── 动态权重 (滚动 IC) ──────────────────────────────────


def compute_dynamic_weights(factor_df, returns_pivot, window=60):
    """基于滚动平均 IC 计算因子动态权重"""
    if len(factor_df) == 0 or returns_pivot.empty:
        return {}
    print(f"  Dynamic weights (window={window}) ...", flush=True)

    all_dates = sorted(factor_df["date"].unique())
    lc_names = [f[0].lower() for f in FACTOR_DEFS]
    base_w = {f[0].lower(): f[3] for f in FACTOR_DEFS}
    base_total = sum(base_w.values())
    default_w = {k: v / base_total for k, v in base_w.items()}

    weights = {}
    for i, ds in enumerate(all_dates):
        if i < window:
            weights[ds] = default_w
            continue
        # 滑动窗口计算平均 IC
        window_dates = all_dates[max(0, i - window) : i]
        ics = {}
        for col in lc_names:
            vals = []
            for wd in window_dates:
                wdf = factor_df[factor_df["date"] == wd]
                if len(wdf) < 20 or wd not in returns_pivot.index:
                    continue
                wdf = wdf.set_index("symbol")
                if col not in wdf.columns:
                    continue
                fvals = wdf[col].astype(float).dropna()
                rvals = returns_pivot.loc[wd].dropna()
                common = fvals.index.intersection(rvals.index)
                if len(common) < 20:
                    continue
                ic = fvals[common].corr(rvals[common], method="spearman")
                if not np.isnan(ic):
                    vals.append(ic)
            ics[col] = np.mean(vals) if vals else 0.0
        total_abs = sum(abs(v) for v in ics.values())
        if total_abs > 0:
            weights[ds] = {k: abs(v) / total_abs for k, v in ics.items()}
        else:
            weights[ds] = default_w
    return weights


# ─── 市场状态检测 ───────────────────────────────────────


def detect_regime(returns_pivot, window=20):
    """基于截面波动率分位数检测市场状态"""
    # 确保 index 是 datetime
    idx = returns_pivot.index
    if isinstance(idx[0], str):
        returns_pivot.index = pd.to_datetime(idx)
    cs_vol = returns_pivot.std(axis=1)
    cs_ma = cs_vol.rolling(window, min_periods=10).mean()
    cs_pct = cs_ma.rank(pct=True)

    regimes = {}
    for dt in cs_ma.index:
        ds = dt.strftime("%Y-%m-%d")
        v = cs_ma.get(dt)
        pct = cs_pct.get(dt, 0.5)
        if pd.isna(v) or pd.isna(pct):
            regimes[ds] = "NORMAL"
        elif pct > 0.65:
            regimes[ds] = "HIGH_VOL"
        elif pct < 0.35:
            regimes[ds] = "LOW_VOL"
        else:
            regimes[ds] = "NORMAL"
    rs = pd.Series(regimes)
    print(
        f"  Regime: HV={(rs == 'HIGH_VOL').sum()} N={(rs == 'NORMAL').sum()} LV={(rs == 'LOW_VOL').sum()}",
        flush=True,
    )
    return rs


# ─── 回测引擎 ────────────────────────────────────────────


def run_backtest(
    returns_df,
    factor_scores,
    rebalance_dates,
    regime_series=None,
    top_pct=0.2,
    cost_rate=0.0015,
):
    """截面因子排序回测

    逻辑:
      - 只在 rebalance_dates ∩ factor_scores 调仓
      - 因子得分 Top top_pct 等权做多
      - HIGH_VOL 时持仓减半
      - 扣除双边交易成本
    """
    ret_pivot = returns_df.pivot_table(
        index="date", columns="symbol", values="change_pct"
    )
    if isinstance(ret_pivot.index[0], str):
        ret_pivot.index = pd.to_datetime(ret_pivot.index)
    all_dates = list(ret_pivot.index)
    score_dates = set(factor_scores.keys())
    rb_set = set(rebalance_dates)
    actual_rb = sorted(rb_set & score_dates)
    rb_lookup = set(actual_rb)

    pos = []
    daily_rets, sizes, turns = [], [], []

    for dt in all_dates:
        ds = dt.strftime("%Y-%m-%d")

        if ds in rb_lookup:
            scores = factor_scores[ds]
            n = max(20, int(len(scores) * top_pct))
            if regime_series is not None and ds in regime_series.index:
                if regime_series[ds] == "HIGH_VOL":
                    n = max(10, int(n * 0.5))

            new_stocks = scores.nlargest(n).index.tolist()
            old_set = set(s[0] for s in pos)
            new_set = set(new_stocks)
            if old_set:
                churn = len(old_set ^ new_set) / max(len(old_set), 1)
            else:
                churn = 1.0
            turns.append(churn)
            if new_stocks:
                pos = [(s, 1.0 / len(new_stocks)) for s in new_stocks]
            else:
                pos = []
            sizes.append(len(new_stocks))

        # 计算当日收益
        if pos:
            n_good, ret = 0, 0.0
            for sym, w in pos:
                if sym in ret_pivot.columns:
                    r = ret_pivot.loc[dt, sym]
                    if not pd.isna(r):
                        ret += r * w
                        n_good += 1
            daily_rets.append(ret / n_good if n_good > 0 else 0.0)
        else:
            daily_rets.append(0.0)

    # 交易成本
    ti = 0
    for i, dt in enumerate(all_dates):
        if dt.strftime("%Y-%m-%d") in rb_lookup and ti < len(turns):
            daily_rets[i] -= turns[ti] * cost_rate
            ti += 1

    strat = pd.Series(daily_rets, index=all_dates)
    bench = ret_pivot.mean(axis=1)
    metrics = _compute_metrics(strat, bench)
    metrics["num_rebalances"] = len(actual_rb)
    metrics["avg_positions"] = np.mean(sizes) if sizes else 0
    metrics["avg_turnover"] = np.mean(turns) if turns else 0

    return strat, bench, metrics, actual_rb


def _compute_metrics(strat, bench):
    n, yrs = len(strat), max(len(strat) / 252, 0.1)
    cs = (1 + strat).cumprod()
    cb = (1 + bench).cumprod()
    ann_s = float(cs.iloc[-1] ** (1 / yrs) - 1)
    ann_b = float(cb.iloc[-1] ** (1 / yrs) - 1)
    vs = float(strat.std() * np.sqrt(252))
    vb = float(bench.std() * np.sqrt(252))
    ss = ann_s / vs if vs > 0 else 0.0
    sb = ann_b / vb if vb > 0 else 0.0
    dds = float((cs / cs.expanding().max() - 1).min())
    ddb = float((cb / cb.expanding().max() - 1).min())
    ex = strat - bench
    ce = (1 + ex).cumprod()
    ae = float(ce.iloc[-1] ** (1 / yrs) - 1)
    te = float(ex.std() * np.sqrt(252))
    ir = ae / te if te > 0 else 0.0
    mrets = strat.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    return {
        "total_return": float(cs.iloc[-1] - 1),
        "bench_total_return": float(cb.iloc[-1] - 1),
        "ann_return": ann_s,
        "bench_ann_return": ann_b,
        "ann_vol": vs,
        "bench_ann_vol": vb,
        "sharpe": ss,
        "bench_sharpe": sb,
        "max_drawdown": dds,
        "bench_max_drawdown": ddb,
        "info_ratio": ir,
        "excess_return": ae,
        "tracking_error": te,
        "win_rate": float((strat > bench).mean()),
        "num_days": n,
        "years": yrs,
        "monthly_win_rate": float((mrets > 0).mean()),
    }


# ─── 报告 ────────────────────────────────────────────────


def print_report(strat, bench, metrics, regime_series, label, actual_rb):
    tag = label.strip().replace(" ", "_")
    fmt_row = "  {:<25} {:>10} {:>10} {:>10}"

    print(f"\n  {'=' * 60}")
    print(f"  RESULTS {label}")
    print(f"  {'=' * 60}")
    print(
        f"  Period: {strat.index[0].strftime('%Y-%m-%d')} → "
        f"{strat.index[-1].strftime('%Y-%m-%d')}"
    )
    print(
        f"  Days={metrics['num_days']} ({metrics['years']:.1f}y)  "
        f"Rebal={len(actual_rb)} AvgPos={metrics.get('avg_positions', 0):.0f}"
    )

    print(f"\n  {'Metric':<25} {'Strategy':>10} {'Benchmark':>10} {'Excess':>10}")
    print(f"  {'-' * 55}")
    kws = [
        ("total_return", "Total Return"),
        ("ann_return", "Ann. Return"),
        ("ann_vol", "Ann. Vol"),
        ("sharpe", "Sharpe"),
        ("max_drawdown", "Max DD"),
        ("excess_return", "Excess Return"),
        ("info_ratio", "Info Ratio"),
        ("win_rate", "Win Rate"),
        ("monthly_win_rate", "Month Win Rate"),
        ("avg_turnover", "Avg Turnover"),
    ]
    for key, label_k in kws:
        v = metrics.get(key, None)
        if v is None:
            continue
        s = metrics.get(f"bench_{key}", None)
        bench_v = s if s is not None else v
        if key in ("sharpe", "bench_sharpe", "info_ratio"):
            exc = "-" if key == "bench_sharpe" else "-"
            sr = f"{v:.3f}" if isinstance(v, float) else str(v)
            br = f"{bench_v:.3f}" if isinstance(bench_v, float) else ""
            print(fmt_row.format(label_k, sr, br, exc))
        elif "%" in str(v):
            print(fmt_row.format(label_k, str(v), str(bench_v), str(v)))
        else:
            exc = (
                metrics["excess_return"]
                if key == "total_return"
                else metrics["excess_return"]
            )
            print(
                fmt_row.format(
                    label_k,
                    f"{v:+.{2 if 'win' not in key else 0}f}" + "%",
                    f"{bench_v:+.{2 if 'win' not in key else 0}f}" + "%",
                    f"{exc:+.{2 if 'win' not in key else 0}f}" + "%",
                )
            )

    # Yearly
    print("\n  Yearly:")
    print(f"  {'Year':>6} {'Strat':>9} {'Sharpe':>7} {'Bench':>9} {'Excess':>9}")
    for yr in range(strat.index[0].year, strat.index[-1].year + 1):
        sy = strat[strat.index.year == yr]
        by = bench[bench.index.year == yr]
        if len(sy) < 50:
            continue
        sa = (1 + sy).prod() ** (252 / len(sy)) - 1
        ba = (1 + by).prod() ** (252 / len(by)) - 1
        ss = sa / (sy.std() * np.sqrt(252)) if sy.std() > 0 else 0
        print(f"  {yr:>6} {sa:>+8.2%} {ss:>6.2f} {ba:>+8.2%} {sa - ba:>+8.2%}")

    if regime_series is not None:
        regimes_map = regime_series.to_dict()
        print("\n  Regime breakdown:")
        for regime in ["LOW_VOL", "NORMAL", "HIGH_VOL"]:
            mask = pd.Series(strat.index).apply(
                lambda d: regimes_map.get(d.strftime("%Y-%m-%d"), "") == regime
            )
            if mask.sum() < 5:
                continue
            sy = strat[mask.values]
            by = bench[mask.values]
            if len(sy) == 0:
                continue
            sa = float((1 + sy).prod() ** (252 / len(sy)) - 1)
            ba = float((1 + by).prod() ** (252 / len(by)) - 1)
            ss = sa / (sy.std() * np.sqrt(252)) if sy.std() > 0 else 0
            print(
                f"    {regime:<10}: {len(sy):>4d}d  Ret={sa:>+7.2%} "
                f"Sharpe={ss:.2f}  Bench={ba:>+7.2%}  Excess={sa - ba:>+7.2%}"
            )

    # Write report
    rp = os.path.join(OUTPUT_DIR, f"report_{tag}.md")
    with open(rp, "w") as f:
        f.write(f"# Best Strategy Performance {label}\n\n")
        f.write(
            f"**Period:** {strat.index[0].strftime('%Y-%m-%d')} → "
            f"{strat.index[-1].strftime('%Y-%m-%d')}\n\n"
        )
        f.write("| Metric | Strategy | Benchmark | Excess |\n")
        f.write("|---|---|---|---|\n")
        f.write(
            f"| Total Return | {metrics['total_return']:+.2%} | "
            f"{metrics['bench_total_return']:+.2%} | "
            f"{metrics['total_return'] - metrics['bench_total_return']:+.2%} |\n"
        )
        f.write(
            f"| Ann. Return | {metrics['ann_return']:+.2%} | "
            f"{metrics['bench_ann_return']:+.2%} | {metrics['excess_return']:+.2%} |\n"
        )
        f.write(
            f"| Ann. Vol | {metrics['ann_vol']:.2%} | "
            f"{metrics['bench_ann_vol']:.2%} | - |\n"
        )
        f.write(
            f"| Sharpe | {metrics['sharpe']:.3f} | "
            f"{metrics['bench_sharpe']:.3f} | - |\n"
        )
        f.write(
            f"| Max DD | {metrics['max_drawdown']:.2%} | "
            f"{metrics['bench_max_drawdown']:.2%} | - |\n"
        )
        f.write(f"| Win Rate | {metrics['win_rate']:.1%} | - | - |\n")
        f.write(f"| Info Ratio | {metrics['info_ratio']:.3f} | - | - |\n")
        f.write(f"| Rebalance | {len(actual_rb)} | - | - |\n\n")

        f.write(
            "## Yearly\n\n| Year | Strat | Sharpe | Bench | Excess |\n|---|---|---|---|---|\n"
        )
        for yr in range(strat.index[0].year, strat.index[-1].year + 1):
            sy = strat[strat.index.year == yr]
            by = bench[bench.index.year == yr]
            if len(sy) < 50:
                continue
            sa = (1 + sy).prod() ** (252 / len(sy)) - 1
            ba = (1 + by).prod() ** (252 / len(by)) - 1
            ss = sa / (sy.std() * np.sqrt(252)) if sy.std() > 0 else 0
            f.write(f"| {yr} | {sa:+.2%} | {ss:.2f} | {ba:+.2%} | {sa - ba:+.2%} |\n")
    print(f"\n  Report: {rp}", flush=True)

    jp = os.path.join(OUTPUT_DIR, f"metrics_{tag}.json")
    with open(jp, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics: {jp}", flush=True)


# ─── 主流程 ──────────────────────────────────────────────


def main():
    T0 = time.time()
    TRAIN_S, TRAIN_E = "2018-01-01", "2025-12-31"
    OOS_S, OOS_E = "2026-01-01", "2026-07-03"
    HOLD, TOP_PCT = 20, 0.2
    DYNAMIC_WIN = 60

    print("=" * 60)
    print("  Multi-Factor Ranking + Regime Detection")
    print("=" * 60)
    print(f"  Train: {TRAIN_S} → {TRAIN_E}")
    print(f"  OOS:   {OOS_S} → {OOS_E}")
    print(f"  Rebalance every {HOLD}d, Top {TOP_PCT:.0%}")
    print(f"  Dynamic weight window: {DYNAMIC_WIN}d")

    # 1. 加载全量收益率
    print(f"\n{'=' * 40}\n  STEP 1: Stock Returns\n{'=' * 40}")
    all_rets = load_stock_returns(TRAIN_S, OOS_E)
    ret_pivot = all_rets.pivot_table(
        index="date", columns="symbol", values="change_pct"
    )
    if isinstance(ret_pivot.index[0], str):
        ret_pivot.index = pd.to_datetime(ret_pivot.index)
    all_dates = list(ret_pivot.index)

    # 2. 加载指数 (仅用于参考)
    print(f"\n{'=' * 40}\n  STEP 2: Index Data\n{'=' * 40}")
    load_index_returns(TRAIN_S, OOS_E)

    # 3. 生成调仓日期并加载因子
    print(f"\n{'=' * 40}\n  STEP 3: Factors\n{'=' * 40}")
    # 处理 str 类型日期 (从 Parquet 读取后)
    if all_dates and isinstance(all_dates[0], str):
        rb_dates_all = [all_dates[i] for i in range(0, len(all_dates), HOLD)]
    else:
        rb_dates_all = [
            all_dates[i].strftime("%Y-%m-%d") for i in range(0, len(all_dates), HOLD)
        ]
    print(f"  Rebalance candidates: {len(rb_dates_all)}", flush=True)
    factor_df = load_factors_for(rb_dates_all)

    # 因子覆盖率
    print("  Coverage:", flush=True)
    for col in COL_NAMES:
        lc = col.lower()
        if lc in factor_df.columns:
            cov = factor_df[lc].notna().mean()
            print(f"    {col:<25} {cov:>7.1%}", flush=True)
        else:
            print(f"    {col:<25} NOT FOUND", flush=True)

    # 4. 计算因子得分
    print(f"\n{'=' * 40}\n  STEP 4: Factor Scores\n{'=' * 40}")
    scores = compute_scores(factor_df)
    print(f"  Scored {len(scores)} dates", flush=True)

    # 5. 动态权重
    print(f"\n{'=' * 40}\n  STEP 5: Dynamic Weights\n{'=' * 40}")
    dyn_w = compute_dynamic_weights(factor_df, ret_pivot, DYNAMIC_WIN)
    if dyn_w:
        sample_dates = list(dyn_w.keys())[:3]
        print("  Sample weights:", flush=True)
        for sd in sample_dates:
            w = dyn_w[sd]
            top3 = sorted(w.items(), key=lambda x: -x[1])[:3]
            print(f"    {sd}: {top3}", flush=True)

    # 6. 市场状态
    print(f"\n{'=' * 40}\n  STEP 6: Market Regime\n{'=' * 40}")
    regime = detect_regime(ret_pivot)

    # 7. 训练回测
    train_rb = [d for d in rb_dates_all if TRAIN_S <= d <= TRAIN_E]
    train_rets = all_rets[all_rets["date"].between(TRAIN_S, TRAIN_E)]

    print(f"\n{'=' * 60}")
    print("  BACKTEST: TRAINING")
    print(f"{'=' * 60}")
    strat_tr, bench_tr, m_tr, rb_tr = run_backtest(
        train_rets,
        scores,
        train_rb,
        regime_series=regime,
        top_pct=TOP_PCT,
    )
    print_report(strat_tr, bench_tr, m_tr, regime, " [TRAIN]", rb_tr)

    # 8. OOS 回测
    oos_rets = all_rets[all_rets["date"].between(OOS_S, OOS_E)]
    oos_dates = sorted(oos_rets["date"].unique())
    oos_rb = [d.strftime("%Y-%m-%d") for i, d in enumerate(oos_dates) if i % HOLD == 0]

    print(f"\n{'=' * 60}")
    print("  BACKTEST: OUT-OF-SAMPLE")
    print(f"{'=' * 60}")
    strat_oos, bench_oos, m_oos, rb_oos = run_backtest(
        oos_rets,
        scores,
        oos_rb,
        regime_series=regime,
        top_pct=TOP_PCT,
    )
    print_report(strat_oos, bench_oos, m_oos, regime, " [OOS]", rb_oos)

    # 9. 汇总
    elapsed = time.time() - T0
    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Train ({TRAIN_S} → {TRAIN_E}):")
    print(
        f"    Ret={m_tr['ann_return']:+.2%} Sharpe={m_tr['sharpe']:.3f} "
        f"DD={m_tr['max_drawdown']:.1%} IR={m_tr['info_ratio']:.3f}"
    )
    print(f"  OOS ({OOS_S} → {OOS_E}):")
    print(
        f"    Ret={m_oos['ann_return']:+.2%} Sharpe={m_oos['sharpe']:.3f} "
        f"DD={m_oos['max_drawdown']:.1%} IR={m_oos['info_ratio']:.3f}"
    )
    print(f"\n  Time: {elapsed:.1f}s  Output: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
