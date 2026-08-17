#!/usr/bin/env python3
"""Phase 2/3/4: 单维度与复合策略回测 + GATE 1 验证 (优化版)。

按方案 §1.3 七大门: G1 IS/OOS Sharpe, G2 子区间 Sharpe 一致性,
G3 交易成本敏感度, G4 vs baseline, G5 收益相关性 < 0.7。

输出:
  data_cache/temp/research/etf_timing_p2/backtest_metrics.csv
  data_cache/temp/research/etf_timing_p2/gate1_decision.md
  data_cache/temp/research/etf_timing_p2/nav_<strategy>.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "etf_timing_p2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2020-01-01"
END = "2026-07-22"
IS_END = "2024-12-31"
OOS_START = "2025-01-01"

DEFAULT_ETF_POOL = [
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
    "512880.SH",
    "512800.SH",
    "512200.SH",
    "512690.SH",
    "159928.SZ",
    "512010.SH",
    "512170.SH",
    "512760.SH",
    "512480.SH",
    "515700.SH",
    "515030.SH",
    "515050.SH",
    "159980.SZ",
    "518880.SH",
    "513100.SH",
    "513500.SH",
    "513050.SH",
    "513180.SH",
    "511010.SH",
    "511220.SH",
    "511880.SH",
]

CACHE_ROOT = PROJECT_ROOT / "data_cache" / "market_data" / "daily"


def _load_etf_panel(cache_root, start, end):
    base = cache_root / "etf_hist"
    dates = sorted(
        d.name.split("=")[1]
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            df = pd.read_parquet(
                base / f"date={d}" / "data.parquet",
                columns=["etf_code", "close", "_source"],
            )
        except Exception:
            continue
        df = df[df["etf_code"].isin(DEFAULT_ETF_POOL)]
        if df.empty:
            continue
        df = df.sort_values("_source", ascending=False).drop_duplicates(
            "etf_code", keep="first"
        )
        rows[d] = df.set_index("etf_code")["close"]
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def compute_metrics(nav: pd.Series) -> dict:
    ret = nav.pct_change().dropna()
    if len(ret) < 5:
        return {
            "sharpe": 0.0,
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "max_dd": 0.0,
            "n_days": 0,
        }
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (252 / max(len(ret), 1)) - 1
    ann_vol = float(ret.std()) * np.sqrt(252)
    sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
    cummax = nav.cummax()
    dd = nav / cummax - 1
    max_dd = float(dd.min())
    return {
        "sharpe": round(float(sharpe), 4),
        "ann_ret": round(float(ann_ret), 4),
        "ann_vol": round(float(ann_vol), 4),
        "max_dd": round(float(max_dd), 4),
        "n_days": len(nav),
    }


def simulate_strategy_fast(
    strategy,
    close_panel: pd.DataFrame,
    start: str,
    end: str,
    cost_bps: float = 0.3,
) -> tuple[pd.Series, pd.Series]:
    """快速 NAV 模拟: 月末调仓, 等权持仓, 含双边交易成本。

    关键优化: 提前预算所有门控信号, 缓存 lookup, 避免在每个 rebalance
    重复调用昂贵的 _compute_gate_signal。
    """
    # 1. 预计算所有门控信号缓存到 strategy._gate_signals
    strategy._gate_signals = {}
    for g in (
        strategy.gates
        if hasattr(strategy, "gates")
        else ([strategy.gate_name] if strategy.gate_name else [])
    ):
        if not g:
            continue
        from analysis_v2.strategies.etf_timing_gated import _compute_gate_signal

        try:
            strategy._gate_signals[g] = _compute_gate_signal(g, start, end)
        except Exception:
            strategy._gate_signals[g] = pd.Series(dtype=float)

    dates = close_panel.index
    # 月末调仓日
    rebal_set = set()
    for _, group in close_panel.groupby([dates.year, dates.month]):
        rebal_set.add(group.index[-1])
    rebal_dates = sorted(rebal_set)

    nav = pd.Series(1.0, index=dates, dtype=float)
    weights = pd.Series(0.0, index=close_panel.columns)
    cost_per_trade = cost_bps / 100.0

    for d in dates:
        if d in rebal_set:
            sig = strategy.generate_signals(
                factor=pd.Series(dtype=float),
                close=close_panel.loc[:d],
                date=str(d.date()),
                start=start,
                end=end,
            )
            new_weights = strategy.get_weights(sig)
            turnover = float((new_weights - weights).abs().sum())
            if d == dates[0]:
                cost = 0.0
            else:
                cost = turnover * cost_per_trade
            weights = new_weights
        else:
            cost = 0.0

        if d == dates[0]:
            nav.loc[d] = 1.0
            continue

        prev_d = dates[dates < d]
        if len(prev_d) == 0:
            nav.loc[d] = 1.0
            continue
        prev = prev_d[-1]
        ret_today = (close_panel.loc[d] / close_panel.loc[prev] - 1).fillna(0.0)
        port_ret = float((weights * ret_today).sum())
        nav.loc[d] = nav.loc[prev] * (1 + port_ret - cost)

    return nav, weights


def main() -> int:
    print("[load] ETF panel...", flush=True)
    t0 = time.time()
    close = _load_etf_panel(CACHE_ROOT, START, END)
    print(f"  {time.time() - t0:.1f}s, shape={close.shape}")

    from analysis_v2.strategies.etf_momentum_gated import ETFMomentumGatedStrategy
    from analysis_v2.strategies.etf_timing_gated import (
        ETFTimingCompositeStrategy,
        ETFTimingGated_D1Adx,
        ETFTimingGated_D1Donchian,
        ETFTimingGated_D4North,
        ETFTimingGated_D5LargeSmall,
        ETFTimingGated_D7Pe,
        ETFTimingGated_D8Usd,
    )

    strategies = {
        "baseline_momentum_only": ETFMomentumGatedStrategy(),
        "D1_donchian": ETFTimingGated_D1Donchian(),
        "D1_adx": ETFTimingGated_D1Adx(),
        "D4_north": ETFTimingGated_D4North(),
        "D5_large_small": ETFTimingGated_D5LargeSmall(),
        "D7_pe": ETFTimingGated_D7Pe(),
        "D8_usd": ETFTimingGated_D8Usd(),
        "composite_6dim": ETFTimingCompositeStrategy(),
    }
    strategies["baseline_momentum_only"].gate_type = "none"
    # baseline has no gates — make sure generate_signals skips gate check
    # baseline is ETFMomentumGatedStrategy not ETFTimingGated, so OK

    metrics_rows = []
    navs: dict[str, pd.Series] = {}
    for name, strat in strategies.items():
        print(f"\n[run] {name}...", flush=True)
        t0 = time.time()
        try:
            nav, _ = simulate_strategy_fast(strat, close, START, END, cost_bps=0.3)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            continue
        print(f"  {time.time() - t0:.1f}s, nav end={nav.iloc[-1]:.3f}")
        navs[name] = nav
        nav.to_csv(OUT_DIR / f"nav_{name}.csv", header=["nav"])

        is_nav = nav.loc[:IS_END]
        oos_nav = nav.loc[OOS_START:]
        is_m = compute_metrics(is_nav)
        oos_m = compute_metrics(oos_nav)
        full_m = compute_metrics(nav)

        n = len(nav)
        sub_sharpes = []
        for i in range(5):
            s_i = nav.index[int(i * n / 5)]
            e_i = nav.index[min(int((i + 1) * n / 5) - 1, n - 1)]
            sub_sharpes.append(compute_metrics(nav.loc[s_i:e_i])["sharpe"])
        consistency = float(np.std(sub_sharpes)) if sub_sharpes else float("nan")

        metrics_rows.append(
            {
                "strategy": name,
                "is_sharpe": is_m["sharpe"],
                "oos_sharpe": oos_m["sharpe"],
                "full_sharpe": full_m["sharpe"],
                "is_ann_ret": is_m["ann_ret"],
                "oos_ann_ret": oos_m["ann_ret"],
                "is_max_dd": is_m["max_dd"],
                "oos_max_dd": oos_m["max_dd"],
                "sub_sharpe_std": consistency,
                "sub_sharpes": ",".join(f"{m:.2f}" for m in sub_sharpes),
                "n_days": full_m["n_days"],
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT_DIR / "backtest_metrics.csv", index=False)

    print("\n=== GATE 1: IS/OOS Sharpe ===")
    print(metrics_df.to_string(index=False))

    # G3
    print("\n=== G3: 交易成本敏感度 ===")
    cost_results = []
    for cost_bps in [0.1, 0.3, 0.5]:
        for name in [
            "composite_6dim",
            "baseline_momentum_only",
            "D1_donchian",
            "D4_north",
        ]:
            strat = strategies[name]
            try:
                nav, _ = simulate_strategy_fast(
                    strat, close, START, END, cost_bps=cost_bps
                )
                m = compute_metrics(nav)
                cost_results.append(
                    {
                        "strategy": name,
                        "cost_bps": cost_bps,
                        "sharpe": m["sharpe"],
                        "ann_ret": m["ann_ret"],
                    }
                )
            except Exception as e:
                print(f"  ERR {name} cost={cost_bps}: {e}")
    cost_df = pd.DataFrame(cost_results)
    cost_df.to_csv(OUT_DIR / "cost_sensitivity.csv", index=False)
    print(
        cost_df.pivot_table(
            index="strategy", columns="cost_bps", values="sharpe"
        ).to_string()
    )

    # G5
    print("\n=== G5: 与 baseline 日收益相关性 ===")
    base_ret = (
        navs["baseline_momentum_only"].pct_change().dropna()
        if "baseline_momentum_only" in navs
        else None
    )
    corr_rows = []
    if base_ret is not None:
        for name, nav in navs.items():
            if name == "baseline_momentum_only":
                continue
            r = nav.pct_change().dropna()
            idx = base_ret.index.intersection(r.index)
            if len(idx) < 50:
                continue
            c = float(base_ret.loc[idx].corr(r.loc[idx]))
            corr_rows.append({"strategy": name, "corr_vs_baseline": c})
        corr_df = pd.DataFrame(corr_rows)
        corr_df.to_csv(OUT_DIR / "corr_vs_baseline.csv", index=False)
        print(corr_df.to_string(index=False))

    # Decision
    md = ["# GATE 1 决策报告 — ETF 择时策略研究 (Phase 2/3/4)\n"]
    md.append(
        f"日期: 2026-07-22  \n样本期: {START} ~ {END} (IS: 2020-2024, OOS: 2025-2026)  \n成本: 30 bps/边 (默认)\n\n"
    )
    md.append("## 1. G1: IS / OOS Sharpe (锁参数一次性)\n\n")
    md.append(
        metrics_df[
            [
                "strategy",
                "is_sharpe",
                "oos_sharpe",
                "full_sharpe",
                "is_max_dd",
                "oos_max_dd",
                "sub_sharpe_std",
            ]
        ].to_markdown(index=False, floatfmt=".3f")
    )
    md.append("\n\n## 2. G2: 子区间 Sharpe 一致性 (5 个等长子区间 Sharpe 的 std)\n\n")
    md.append(
        metrics_df[["strategy", "sub_sharpe_std", "sub_sharpes"]].to_markdown(
            index=False
        )
    )
    md.append("\n\n## 3. G3: 交易成本敏感度\n\n")
    md.append(
        cost_df.pivot_table(
            index="strategy", columns="cost_bps", values="sharpe"
        ).to_markdown(floatfmt=".3f")
    )
    md.append("\n\n## 4. G5: 与 baseline 收益相关性\n\n")
    if base_ret is not None:
        md.append(corr_df.to_markdown(index=False, floatfmt=".3f"))
    md.append("\n\n## 5. GATE 1 决策\n\n")
    if not metrics_df.empty:
        base_full = metrics_df[metrics_df["strategy"] == "baseline_momentum_only"][
            "full_sharpe"
        ].iloc[0]
        base_oos = metrics_df[metrics_df["strategy"] == "baseline_momentum_only"][
            "oos_sharpe"
        ].iloc[0]
        passed = []
        for _, row in metrics_df.iterrows():
            if row["strategy"] == "baseline_momentum_only":
                continue
            cond = (
                row["full_sharpe"] > base_full
                and row["oos_sharpe"] > 0
                and row["sub_sharpe_std"] < 0.6
            )
            if cond:
                passed.append(row["strategy"])
        md.append(
            "**通过 GATE 1 的策略** (full_sharpe > baseline AND oos_sharpe > 0 AND sub_sharpe_std < 0.6):\n\n"
        )
        md.append("\n".join(f"- {s}" for s in passed) if passed else "- (无)")
        md.append(
            f"\n\n**基线**: baseline_momentum_only full_sharpe={base_full:.3f}, oos_sharpe={base_oos:.3f}\n\n"
        )
        md.append(
            "**GATE 1 → GATE 2 决策**: 通过 GATE 1 的策略进入 GATE 2 (paper trading 2-4 周).\n"
        )

    (OUT_DIR / "gate1_decision.md").write_text("\n".join(md))
    print(f"\n[OK] Wrote {OUT_DIR}/gate1_decision.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
