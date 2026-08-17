#!/usr/bin/env python3
"""因子信号回测 + 最新选股分析"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# 仓库根从 __file__ 推导（scripts/research_eval/ → 上两级），不要写死本机路径。
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# qsearch 是独立仓库（ADR-0006：只通过因子文件契约通信），默认假设与本仓库
# 平级，可用 QSEARCH_ROOT 覆盖。
QSEARCH_ROOT = Path(os.environ.get("QSEARCH_ROOT", REPO_ROOT.parent / "qsearch"))

Q = QSEARCH_ROOT / "output/research/factor_data"
OUTPUT = QSEARCH_ROOT / "output/research/signal_backtest"
OUTPUT.mkdir(parents=True, exist_ok=True)

T0 = time.time()
print("=" * 70, flush=True)
print("因子信号回测 + 最新选股分析", flush=True)
print("=" * 70, flush=True)

# ─── 1. Load forward returns ──────────────────────────────────────────
print("\n[1] 加载收益率面板...", flush=True)
fwd = {}
for h in [1, 5]:
    p = pd.read_parquet(Q / f"fwd_ret_{h}d.parquet")
    p.index = pd.to_datetime(p.index)
    p.index.name = None
    p.columns.name = None
    fwd[h] = p
    print(f"  fwd_ret_{h}d: {p.shape}", flush=True)

all_stocks = sorted(fwd[1].columns.tolist())
print(f"  共 {len(all_stocks)} 只股票", flush=True)

# ─── 2. Strategy definitions ──────────────────────────────────────────
print("\n[2] 定义策略...", flush=True)

STRAT_A = {
    "name": "S2026_MultiUniverse (原框架)",
    "factors": {
        "net_inflow_20": 0.171,
        "turnover_reverse": 0.150,
        "high_pct_52w": 0.130,
        "cov_vr_10": 0.124,
        "low_vol_20": 0.123,
        "ac_52w_high": 0.119,
        "pb_inv": 0.112,
        "amihud_illiq": 0.070,
    },
    "rebal_freq": 5,
}

STRAT_B = {
    "name": "analysis_v2_ICIR^2 (新框架)",
    "factors": {
        "pb_inv": 0.227,
        "ps_inv": 0.197,
        "turnover_reverse": 0.127,
        "neg_buy_lg_vol": 0.094,
        "sell_reverse": 0.066,
        "cov_ret_vol_5": 0.062,
        "pe_inv": 0.060,
        "low_vol_20": 0.055,
        "low_turnover_20": 0.050,
        "vwap_ratio": 0.040,
        "amihud_illiq": 0.022,
    },
    "rebal_freq": 1,
}

TOP_FACTORS = [
    "pb_inv",
    "ps_inv",
    "turnover_reverse",
    "neg_buy_lg_vol",
    "sell_reverse",
    "cov_ret_vol_5",
    "pe_inv",
    "low_vol_20",
    "low_turnover_20",
    "vwap_ratio",
]

all_fn = list(
    set(list(STRAT_A["factors"].keys()) + list(STRAT_B["factors"].keys()) + TOP_FACTORS)
)
print(f"  需要加载 {len(all_fn)} 个因子: {', '.join(all_fn)}", flush=True)

# ─── 3. Load factor data ──────────────────────────────────────────────
print("\n[3] 加载因子数据...", flush=True)
t0 = time.time()

cols = ["trade_date", "stock_code", *all_fn]
df_long = pd.read_parquet(Q / "all_stocks_factors_5y.parquet", columns=cols)
print(
    f"  加载 {len(df_long)} 行 x {len(cols)} 列 ({time.time() - t0:.1f}s)", flush=True
)

df_long["trade_date"] = pd.to_datetime(df_long["trade_date"])
df_long = df_long.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

START = pd.Timestamp("2021-04-01")
END = pd.Timestamp("2026-06-18")
df_long = df_long[(df_long["trade_date"] >= START) & (df_long["trade_date"] <= END)]
print(
    f"  分析区间: {START.date()} ~ {END.date()} ({df_long['trade_date'].nunique()} 交易日)",
    flush=True,
)

# ─── 4. Cross-sectional ranking ──────────────────────────────────────
print("\n[4] 计算截面排序...", flush=True)
t0 = time.time()

factor_scores = {}
for fname in all_fn:
    sub = df_long[["trade_date", "stock_code", fname]].dropna(subset=[fname])
    sub["rank"] = sub.groupby("trade_date")[fname].rank(pct=True)
    panel = sub.pivot_table(index="trade_date", columns="stock_code", values="rank")
    panel.index.name = None
    panel.columns.name = None
    factor_scores[fname] = panel

print(f"  完成 {len(factor_scores)} 个因子 ({time.time() - t0:.1f}s)", flush=True)
del df_long

common_dates = sorted(
    set.intersection(
        *[set(p.index) for p in factor_scores.values()],
        set(fwd[1].index),
        set(fwd[5].index),
    )
)
common_stocks = sorted(
    set.intersection(
        *[set(p.columns) for p in factor_scores.values()],
        set(fwd[1].columns),
        set(fwd[5].columns),
    )
)
print(f"  对齐后: {len(common_dates)} 日期 x {len(common_stocks)} 股票", flush=True)

for fname in factor_scores:
    factor_scores[fname] = factor_scores[fname].loc[common_dates, common_stocks]
for h in [1, 5]:
    fwd[h] = fwd[h].loc[common_dates, common_stocks]


# ─── 5. Backtest helpers ──────────────────────────────────────────────
def compute_portfolio_returns(composite, returns, top_pct=0.10, bottom_pct=0.10):
    ls_returns = []
    for date in composite.index:
        vals = composite.loc[date].dropna()
        if len(vals) < 20:
            ls_returns.append(np.nan)
            continue
        n_top = max(1, int(len(vals) * top_pct))
        n_bot = max(1, int(len(vals) * bottom_pct))
        top = vals.nlargest(n_top).index
        bot = vals.nsmallest(n_bot).index
        long_ret = returns.loc[date, top].mean()
        short_ret = returns.loc[date, bot].mean()
        ls_returns.append(long_ret - short_ret)
    return pd.Series(ls_returns, index=composite.index, name="ls_return")


def metrics(r, ann=252):
    r = r.dropna()
    if len(r) < 5:
        return {"n": 0}
    ann_ret = r.mean() * ann
    ann_vol = r.std() * np.sqrt(ann)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax()) - 1
    max_dd = dd.min()
    wr = (r > 0).mean()
    t_stat, p_val = stats.ttest_1samp(r, 0)
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else float("inf")
    monthly = (
        r.resample("ME").apply(lambda x: (1 + x).prod() - 1)
        if len(r) > 20
        else pd.Series(dtype=float)
    )
    return {
        "n": len(r),
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": wr,
        "calmar": calmar,
        "t_stat": t_stat,
        "p_value": p_val,
        "monthly_win_rate": (monthly > 0).mean() if len(monthly) > 0 else 0,
        "avg_monthly_return": monthly.mean() if len(monthly) > 0 else 0,
    }


# ─── 6. Individual factor backtests ──────────────────────────────────
print("\n[5] 单因子回测...", flush=True)

factor_results = {}
for fname in TOP_FACTORS:
    panel = factor_scores[fname]
    idx5 = panel.index[::5]
    ls5d = compute_portfolio_returns(panel.loc[idx5], fwd[5].loc[idx5])
    ls1d = compute_portfolio_returns(panel, fwd[1])
    m_5d = metrics(ls5d, ann=252 / 5)
    m_1d = metrics(ls1d)
    factor_results[fname] = {"m5": m_5d, "m1": m_1d, "ls5": ls5d}
    print(
        f"  {fname:<22} 5d: AnnRet={m_5d['ann_return']:+.2%} Sharpe={m_5d['sharpe']:.3f} "
        f"MaxDD={m_5d['max_drawdown']:.2%} WR={m_5d['win_rate']:.1%}",
        flush=True,
    )

# ─── 7. Multi-factor strategies ──────────────────────────────────────
print("\n[6] 多因子策略回测...", flush=True)

strat_results = {}
for sk, sd in [("A", STRAT_A), ("B", STRAT_B)]:
    fw = sd["factors"]
    tw = sum(fw.values())
    composite = pd.DataFrame(
        0.0, index=common_dates, columns=common_stocks, dtype=float
    )
    for fn, w in fw.items():
        if fn in factor_scores:
            composite += factor_scores[fn].reindex_like(composite).fillna(0.5) * (
                w / tw
            )

    ls1d = compute_portfolio_returns(composite, fwd[1])
    # 5d: non-overlapping every-5th-day for clean metrics
    idx5 = composite.index[::5]
    ls5d = compute_portfolio_returns(composite.loc[idx5], fwd[5].loc[idx5])
    m1d = metrics(ls1d)
    m5d = metrics(ls5d, ann=252 / 5)
    strat_results[sk] = {
        "composite": composite,
        "m5": m5d,
        "m1": m1d,
        "ls1": ls1d,
        "ls5": ls5d,
    }
    print(f"  [{sk}] {sd['name']}", flush=True)
    print(
        f"    日均: AnnRet={m1d['ann_return']:+.2%} Sharpe={m1d['sharpe']:.3f} "
        f"MaxDD={m1d['max_drawdown']:.2%} WR={m1d['win_rate']:.1%}",
        flush=True,
    )
    print(
        f"    5日:  AnnRet={m5d['ann_return']:+.2%} Sharpe={m5d['sharpe']:.3f} "
        f"MaxDD={m5d['max_drawdown']:.2%} WR={m5d['win_rate']:.1%}",
        flush=True,
    )

# ─── 8. Latest stock picks ────────────────────────────────────────────
print(f"\n[7] 最新选股 (截止 {common_dates[-1].date()})", flush=True)

for sk, sd in [("A", STRAT_A), ("B", STRAT_B)]:
    fw = sd["factors"]
    tw = sum(fw.values())
    ld = common_dates[-1]

    score = pd.Series(0.0, index=common_stocks, dtype=float)
    details = {}
    for fn, w in fw.items():
        if fn in factor_scores:
            sc = factor_scores[fn].loc[ld].fillna(0.5)
            score += sc * (w / tw)
            details[fn] = sc

    picks = score.sort_values(ascending=False)
    n_pick = max(1, int(len(picks) * 0.05))
    top10 = picks.head(min(10, n_pick))
    bot5 = picks.tail(5)

    print(f"\n  [{sk}] {sd['name']}", flush=True)
    print("  Top 10 选股:", flush=True)
    for i, (s, sc) in enumerate(top10.items()):
        det = " | ".join(f"{fn}:{details[fn][s]:.3f}" for fn in list(fw.keys())[:4])
        print(f"    {i + 1:2d}. {s:<8} score={sc:.4f}  [{det}]", flush=True)

    print("  Bottom 5:", flush=True)
    for i, (s, sc) in enumerate(bot5.items()):
        det = " | ".join(f"{fn}:{details[fn][s]:.3f}" for fn in list(fw.keys())[:4])
        print(f"    {i + 1:2d}. {s:<8} score={sc:.4f}  [{det}]", flush=True)

# ─── 9. Performance summary table ──────────────────────────────────
print(f"\n{'=' * 70}", flush=True)
print("完整绩效对比表 (5日多空收益)", flush=True)
print(f"{'=' * 70}", flush=True)
header = f"{'因子/策略':<26} {'年化收益':>8} {'年化波动':>8} {'夏普':>7} {'最大回撤':>8} {'胜率':>7} {'Calmar':>7} {'T值':>7}"
print(header, flush=True)
print(f"{'-' * 80}", flush=True)

for fname in TOP_FACTORS:
    m = factor_results[fname]["m5"]
    print(
        f"  {fname:<24} {m['ann_return']:>+7.2%} {m['ann_vol']:>7.2%} {m['sharpe']:>6.3f} {m['max_drawdown']:>7.2%} {m['win_rate']:>6.1%} {m['calmar']:>6.1f} {m['t_stat']:>6.2f}",
        flush=True,
    )

print(f"{'-' * 80}", flush=True)
for sk, sd in [("A", STRAT_A), ("B", STRAT_B)]:
    m = strat_results[sk]["m5"]
    print(
        f"  [{sk}] {sd['name']:<24} {m['ann_return']:>+7.2%} {m['ann_vol']:>7.2%} {m['sharpe']:>6.3f} {m['max_drawdown']:>7.2%} {m['win_rate']:>6.1%} {m['calmar']:>6.1f} {m['t_stat']:>6.2f}",
        flush=True,
    )

# Monthly stats
print(f"\n{'=' * 70}", flush=True)
print("月度统计 (5日多空)", flush=True)
print(f"{'=' * 70}", flush=True)
for sk, sd in [("A", STRAT_A), ("B", STRAT_B)]:
    m = strat_results[sk]["m5"]
    print(
        f"  [{sk}] {sd['name']}: 月均={m['avg_monthly_return']:+.2%} 月胜率={m['monthly_win_rate']:.1%}",
        flush=True,
    )

print(f"\n{'=' * 70}", flush=True)
print(f"总耗时: {time.time() - T0:.1f}s", flush=True)
print(f"{'=' * 70}", flush=True)
