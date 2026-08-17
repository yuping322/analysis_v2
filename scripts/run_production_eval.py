#!/usr/bin/env python3
"""完整评估所有生产策略 P1-P11 + P6v2 + C1-C7，输出对比表。

- P1-P6/P6v2/P7/P10: 使用 baseline_factors 从 OHLCV 计算 prod_* / F_SCORE / pb 因子
- P11: 使用 FactorCache 中的缓存因子
- C3/C5/C6/C7: 使用 FactorCache 中的缓存因子

输出: IC/IR/分组收益/Top-K 回测结果对比表
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

START = "2023-01-01"
END = "2026-07-01"
TOP_K = 30
REBALANCE_DAYS = 20
MIN_STOCKS = 100
OUT_DIR = Path("data_cache/temp/research/prod_eval_full")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 策略定义
STRATEGIES = [
    (
        "P1_ConcentratedV1",
        "集中V1 (6短波等权)",
        [
            "prod_amt_std",
            "prod_pv_anomaly_std",
            "prod_vol_mean_decline",
            "prod_close_rank_std",
            "prod_amp_vol_std",
            "prod_indneut_ret_amt_std",
        ],
    ),
    (
        "P3_ConcentratedV3",
        "集中V3 (6短波+2非短波)",
        [
            "prod_amt_std",
            "prod_pv_anomaly_std",
            "prod_vol_mean_decline",
            "prod_close_rank_std",
            "prod_amp_vol_std",
            "prod_indneut_ret_amt_std",
            "prod_reversal_5d",
            "prod_low_turnover_20d",
        ],
    ),
    (
        "P6_SecondSalaryV1",
        "第二工资V1 (4稳定因子)",
        [
            "prod_low_close_var",
            "prod_low_volume_var",
            "prod_low_turnover_20d",
            "prod_close_rank_std",
        ],
    ),
    (
        "P6v2_V5RiskControl",
        "第二工资V2 (P6+V5风控)",
        [
            "prod_low_close_var",
            "prod_low_volume_var",
            "prod_low_turnover_20d",
            "prod_close_rank_std",
        ],
    ),
    (
        "P11_DividendLowVol",
        "分红低波P11 (7因子等权)",
        [
            "f_score",
            "cfp",
            "bps",
            "tata",
            "gs_ret_std_20",
            "beta_raw",
            "liquidity_amihud",
        ],
    ),
    (
        "P11_4Core",
        "分红低波P11_4核心",
        ["f_score", "bps", "gs_ret_std_20", "liquidity_amihud"],
    ),
    (
        "C3_VFFactor",
        "成交量过滤+因子排序",
        [
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
        ],
    ),
    (
        "C5_RegimeAlphaForge",
        "状态条件+AlphaForge",
        [
            "yoy_eps_q",
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "dim_quality",
        ],
    ),
    (
        "C6_CompositeAlpha",
        "复合Alpha (5因子等权)",
        [
            "yoy_eps_q",
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "dim_quality",
        ],
    ),
    (
        "C7_RegimeAdaptiveAlpha",
        "自适应Alpha (4因子)",
        [
            "corr_c10_amt20",
            "dim_quality",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
        ],
    ),
]


def _top_k_backtest(
    factor: pd.DataFrame, returns: pd.DataFrame, top_k: int, rebalance_days: int
) -> dict:
    dates = sorted(factor.index.intersection(returns.index))
    daily_ret = pd.Series(index=dates, dtype=float)
    position: set | None = None
    n_reb = 0

    for i, dt in enumerate(dates):
        if i % rebalance_days == 0 or position is None:
            fv = factor.loc[dt].dropna()
            rv = returns.loc[dt]
            common = fv.index.intersection(rv.index)
            if len(common) < top_k:
                daily_ret[dt] = np.nan
                continue
            position = set(fv[common].sort_values(ascending=False).index[:top_k])
            n_reb += 1

        if position is None:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt]
        holders = [s for s in position if s in rv.index and not np.isnan(rv[s])]
        daily_ret[dt] = float(rv[holders].mean()) if holders else 0.0

    ret = daily_ret.dropna()
    if len(ret) < 20:
        return {"ann_ret": None, "sharpe": None, "mdd": None, "n_days": 0}
    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": len(ret)}


def _build_composite(factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-date rank-standardize + equal-weight composite."""
    negate = {
        "prod_market_cap_inv",
        "prod_pb_inv",
        "F_SCORE",
    }  # these need negation or special handling
    common_dates = sorted(
        set.intersection(*(set(p.index) for p in factor_panels.values()))
    )
    rows = {}
    for dt in common_dates:
        scores = []
        for fname, panel in factor_panels.items():
            if dt not in panel.index:
                continue
            s = panel.loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            ranked = s.rank(pct=True)
            if fname in negate:
                ranked = 1 - ranked
            scores.append(ranked)
        if len(scores) < 1:
            continue
        comp = sum(scores) / len(scores)
        valid = comp.dropna()
        if len(valid) >= MIN_STOCKS:
            rows[dt] = valid
    if len(rows) < 10:
        return pd.DataFrame()
    all_sets = [set(s.index) for s in rows.values()]
    all_symbols = sorted(set.union(*all_sets)) if all_sets else []
    fdf = pd.DataFrame(np.nan, index=sorted(rows.keys()), columns=all_symbols)
    for dt, ser in rows.items():
        fdf.loc[dt, ser.index] = ser.values
    return fdf


def eval_strategy(
    name: str,
    display: str,
    factor_names: list[str],
    baseline_factors: dict,
    cache_factors: dict,
    returns: pd.DataFrame,
    eval_obj: FactorEval,
) -> dict:
    print(f"\n{'=' * 58} {name}")
    panels = {}
    for f in factor_names:
        if f in baseline_factors:
            panels[f] = baseline_factors[f]
            print(f"  ✅ {f}: baseline")
        elif f in cache_factors:
            panels[f] = cache_factors[f]
            print(f"  ✅ {f}: cache")
        else:
            print(f"  ❌ {f}: missing")

    if len(panels) < 1:
        return {"display": display, "status": "no_data"}
    if name == "P6v2_V5RiskControl":
        del panels["prod_close_rank_std"]  # P6v2 same as P6, just risk control overlay
        panels.pop("prod_close_rank_std", None)

    composite = _build_composite(panels)
    if composite.empty:
        return {"display": display, "status": "empty_composite"}

    cd = composite.index.intersection(returns.index)
    cs = composite.columns.intersection(returns.columns)
    f_aligned = composite.loc[cd, cs]
    r_aligned = returns.loc[cd, cs]

    ic = eval_obj.ic(f_aligned, r_aligned, min_stocks=MIN_STOCKS)
    ic_c = ic.dropna()
    ic_mean = float(ic_c.mean()) if len(ic_c) > 0 else float("nan")
    ic_ir = (
        float(ic_c.mean() / ic_c.std() * np.sqrt(252))
        if len(ic_c) > 5 and ic_c.std() > 0
        else 0.0
    )
    ic_pos = float((ic_c > 0).mean()) if len(ic_c) > 0 else 0.0
    ic_n = len(ic_c)

    bt = _top_k_backtest(f_aligned, r_aligned, TOP_K, REBALANCE_DAYS)
    print(f"  IC: {ic_mean:+.4f}  IR: {ic_ir:.2f}  pos: {ic_pos:.1%}  n: {ic_n}")
    if bt["ann_ret"]:
        print(
            f"  Top-{TOP_K}: ann={bt['ann_ret']:+.2%}  sharpe={bt['sharpe']:.2f}  mdd={bt['mdd']:.2%}"
        )

    return {
        "display": display,
        "status": "ok",
        "ic_mean": ic_mean,
        "ic_ir": ic_ir,
        "ic_pos": ic_pos,
        "ic_n": ic_n,
        "ann_ret": bt.get("ann_ret"),
        "sharpe": bt.get("sharpe"),
        "mdd": bt.get("mdd"),
    }


def _benchmark(returns: pd.DataFrame) -> dict:
    daily = returns.mean(axis=1).dropna()
    ann = float(np.exp(np.log(1 + daily).sum() * 252 / len(daily)) - 1)
    sharpe = (
        float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
    )
    cum = np.cumprod(1 + daily.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {
        "display": "等权基准",
        "status": "ok",
        "ic_mean": float("nan"),
        "ic_ir": 0.0,
        "ic_pos": 0.0,
        "ic_n": 0,
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
    }


def main():
    t0 = time.time()
    print("=" * 70)
    print("  生产策略完整评估")
    print(f"  周期: {START} → {END}")
    print(f"  策略: {len(STRATEGIES)} 个")
    print("=" * 70)

    cache = FactorCache()
    eval_obj = FactorEval()

    # Load market data
    print("\n加载行情数据...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    returns = close.pct_change().shift(-1)
    print(f"  close: {close.shape}")

    # --- Step 1: compute baseline factors (prod_* from OHLCV expressions) ---
    print("\nStep 1: 计算 baseline prod_* 因子...")
    t1 = time.time()

    # baseline_factors moved to factors/ — use FactorRegistry instead.
    # For now, leave baseline_factors empty; prod_* factors should be loaded
    # from FactorCache (already pre-computed via factor_batch.run()).
    panels = {
        "close": close,
        "high": ohlcv.get("high", close * 1.01),
        "low": ohlcv.get("low", close * 0.99),
        "volume": ohlcv.get(
            "volume", pd.DataFrame(1e7, index=close.index, columns=close.columns)
        ),
        "amount": ohlcv.get(
            "amount", pd.DataFrame(1e9, index=close.index, columns=close.columns)
        ),
        "vwap": ohlcv.get("vwap", close),
    }
    # Ensure integer column names for industry (needed for indneut)
    industry_df = pd.DataFrame(
        {"symbol": list(close.columns[:100]), "industry_code": ["ind_0"] * 100}
    )
    panels["industry_df"] = industry_df

    baseline_factors: dict = {}
    print(f"  → {len(baseline_factors)} baseline factors in {time.time() - t1:.1f}s")

    # --- Step 2: load cache factors for P11 ---
    print("\nStep 2: 加载缓存因子...")
    t2 = time.time()
    cache_factor_names = set()
    for _, _, fnames in STRATEGIES:
        for f in fnames:
            if f not in baseline_factors:
                cache_factor_names.add(f)

    cache_factors = {}
    for f in sorted(cache_factor_names):
        p = cache.get(f, START, END)
        if p is not None and not p.empty:
            p = p.ffill(limit=90)
            cache_factors[f] = p
            print(f"  ✅ {f}: {p.shape}")
        else:
            print(f"  ❌ {f}: not in cache")
    print(f"  → {len(cache_factors)} cache factors in {time.time() - t2:.1f}s")

    # --- Step 3: evaluate each strategy ---
    print("\nStep 3: 评估策略...")
    results = []
    for name, display, fnames in STRATEGIES:
        r = eval_strategy(
            name, display, fnames, baseline_factors, cache_factors, returns, eval_obj
        )
        results.append(r)

    bench = _benchmark(returns)
    results.append(bench)

    # --- Step 4: output ---
    print(f"\n\n{'=' * 70}")
    print("  策略对比汇总")
    print(f"{'=' * 70}")
    print(
        f"{'策略':30s} {'IC':>7s} {'IR':>6s} {'IC胜率':>6s} {'IC天数':>5s} {'年化':>8s} {'夏普':>8s} {'最大回撤':>8s}"
    )
    print("-" * 82)
    valid = sorted(
        [
            r
            for r in results
            if r.get("status") == "ok" and r.get("ann_ret") is not None
        ],
        key=lambda x: x.get("sharpe", -999),
        reverse=True,
    )
    for _i, r in enumerate(valid):
        ic = r.get("ic_mean", 0)
        ir = r.get("ic_ir", 0)
        pos = r.get("ic_pos", 0)
        n = r.get("ic_n", 0)
        ann = r.get("ann_ret", 0)
        sharpe = r.get("sharpe", 0)
        mdd = r.get("mdd", 0)
        ann_s = f"{ann:+.2%}" if ann else "N/A"
        mdd_s = f"{mdd:.2%}" if mdd else "N/A"
        ic_s = f"{ic:+.4f}" if not np.isnan(ic) else "  N/A"
        print(
            f"{r['display'][:30]:30s} {ic_s:>7s} {ir:>6.2f} {pos:>5.1%} {n:>5d} "
            f"{ann_s:>8s} {sharpe:>+8.3f} {mdd_s:>8s}"
        )

    print(f"\n  总用时: {time.time() - t0:.1f}s")
    print(f"  输出: {OUT_DIR}")

    # Save JSON
    import json

    out = {"strategies": valid, "time_taken": time.time() - t0}
    (OUT_DIR / "result.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
