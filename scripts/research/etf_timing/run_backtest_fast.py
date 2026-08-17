#!/usr/bin/env python3
"""Phase 2/3/4: ETF 择时策略回测 + GATE 1 (干净版)。"""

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


def compute_metrics(nav):
    ret = nav.pct_change().dropna()
    if len(ret) < 5:
        return {"sharpe": 0.0, "ann_ret": 0.0, "max_dd": 0.0, "n_days": 0}
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (252 / max(len(ret), 1)) - 1
    ann_vol = float(ret.std()) * np.sqrt(252)
    sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1).min())
    return {
        "sharpe": round(float(sharpe), 4),
        "ann_ret": round(float(ann_ret), 4),
        "max_dd": round(float(max_dd), 4),
        "n_days": len(nav),
    }


def precompute_gate_signals(gate_names, start, end):
    from analysis_v2.strategies.etf_timing_gated import _compute_gate_signal

    cache = {}
    for g in gate_names:
        try:
            cache[g] = _compute_gate_signal(g, start, end)
        except Exception as e:
            print(f"  gate {g} ERROR: {e}")
            cache[g] = pd.Series(dtype=float)
    return cache


def _momentum_picks(close_slice, top_n, mom_window):
    """从 close_slice 计算动量并取 top_n; close_slice 太短返回空 list。"""
    if len(close_slice) <= mom_window:
        return []
    last = close_slice.iloc[-1]
    prior = close_slice.iloc[-mom_window - 1]
    mom = (last / prior - 1).replace([np.inf, -np.inf], np.nan).fillna(-np.inf)
    return list(mom.nlargest(top_n).index)


def _portfolio_weights(symbols, etf_cols):
    """对 symbols 等权, 缺失位补 0。"""
    weights = pd.Series(0.0, index=etf_cols)
    if symbols:
        per = 1.0 / len(symbols)
        for s in symbols:
            weights.loc[s] = per
    return weights


def backtest_with_picker(
    close_panel,
    pick_func,
    cost_bps=0.3,
):
    """通用回测: pick_func(date, close_slice) -> list[str] (空 = 全平)。"""
    dates = close_panel.index
    rebal_set = set()
    for _, group in close_panel.groupby([dates.year, dates.month]):
        rebal_set.add(group.index[-1])

    nav = pd.Series(1.0, index=dates, dtype=float)
    weights = pd.Series(0.0, index=close_panel.columns)
    cost_per_trade = cost_bps / 100.0

    for i, d in enumerate(dates):
        is_rebal = d in rebal_set
        if is_rebal:
            close_slice = close_panel.loc[:d]
            picks = pick_func(d, close_slice)
            new_weights = _portfolio_weights(picks, close_panel.columns)
            if i == 0:
                cost = 0.0
            else:
                turnover = float((new_weights - weights).abs().sum())
                cost = turnover * cost_per_trade
            weights = new_weights

        if i == 0:
            nav.iloc[i] = 1.0
            continue
        prev_d = dates[i - 1]
        ret_today = (close_panel.loc[d] / close_panel.loc[prev_d] - 1).fillna(0.0)
        port_ret = float((weights * ret_today).sum())
        c = cost if is_rebal else 0.0
        nav.iloc[i] = nav.iloc[i - 1] * (1 + port_ret - c)
    return nav


def main() -> int:
    print("[load] ETF panel...", flush=True)
    t0 = time.time()
    close = _load_etf_panel(CACHE_ROOT, START, END)
    print(f"  {time.time() - t0:.1f}s, shape={close.shape}")

    gate_names = [
        "D1_donchian",
        "D1_adx",
        "D4_north",
        "D5_large_small",
        "D7_pe",
        "D8_usd",
    ]
    gate_weights = [0.20, 0.18, 0.17, 0.16, 0.15, 0.14]

    print("\n[gate signals] 预计算...", flush=True)
    t0 = time.time()
    gate_signals = precompute_gate_signals(gate_names, START, END)
    print(f"  {time.time() - t0:.1f}s")

    # 预对齐到 close_panel dates
    dates = close.index
    aligned = {g: s.reindex(dates).ffill().fillna(0.0) for g, s in gate_signals.items()}

    navs: dict[str, pd.Series] = {}

    # Baseline: 无门控
    print("\n[run] baseline_momentum_only...", flush=True)
    t0 = time.time()

    def _pick_baseline(d, close_slice):
        return _momentum_picks(close_slice, top_n=3, mom_window=20)

    navs["baseline_momentum_only"] = backtest_with_picker(
        close, _pick_baseline, cost_bps=0.3
    )
    print(
        f"  {time.time() - t0:.1f}s, nav end={navs['baseline_momentum_only'].iloc[-1]:.3f}"
    )

    # 单 gate
    for g in gate_names:
        print(f"\n[run] {g}...", flush=True)
        t0 = time.time()
        gate_aligned = aligned[g]

        def _pick(d, close_slice, _g=g, _aligned=gate_aligned):
            picks = _momentum_picks(close_slice, top_n=3, mom_window=20)
            gate_val = float(_aligned.loc[d]) if pd.notna(_aligned.loc[d]) else 1.0
            if gate_val <= 0:
                return []
            return picks

        navs[g] = backtest_with_picker(close, _pick, cost_bps=0.3)
        print(f"  {time.time() - t0:.1f}s, nav end={navs[g].iloc[-1]:.3f}")

    # Composite
    print("\n[run] composite_6dim...", flush=True)
    t0 = time.time()
    total_w = sum(gate_weights)

    def _pick_composite(d, close_slice):
        picks = _momentum_picks(close_slice, top_n=3, mom_window=20)
        vote = (
            sum(
                gate_weights[j] * float(aligned[g].loc[d])
                if pd.notna(aligned[g].loc[d])
                else 0.0
                for j, g in enumerate(gate_names)
            )
            / total_w
        )
        if vote < 0.5:
            return []
        return picks

    navs["composite_6dim"] = backtest_with_picker(close, _pick_composite, cost_bps=0.3)
    print(f"  {time.time() - t0:.1f}s, nav end={navs['composite_6dim'].iloc[-1]:.3f}")

    # Save NAVs and compute metrics
    metrics_rows = []
    for name, nav in navs.items():
        nav.to_csv(OUT_DIR / f"nav_{name}.csv", header=["nav"])
        is_m = compute_metrics(nav.loc[:IS_END])
        oos_m = compute_metrics(nav.loc[OOS_START:])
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
        # baseline
        nav_b = backtest_with_picker(close, _pick_baseline, cost_bps=cost_bps)
        m_b = compute_metrics(nav_b)
        cost_results.append(
            {
                "strategy": "baseline_momentum_only",
                "cost_bps": cost_bps,
                "sharpe": m_b["sharpe"],
                "ann_ret": m_b["ann_ret"],
            }
        )
        # composite
        nav_c = backtest_with_picker(close, _pick_composite, cost_bps=cost_bps)
        m_c = compute_metrics(nav_c)
        cost_results.append(
            {
                "strategy": "composite_6dim",
                "cost_bps": cost_bps,
                "sharpe": m_c["sharpe"],
                "ann_ret": m_c["ann_ret"],
            }
        )
        # best single gates
        for g in ["D1_donchian", "D4_north"]:
            gate_aligned = aligned[g]

            def _pick(d, close_slice, _aligned=gate_aligned):
                picks = _momentum_picks(close_slice, top_n=3, mom_window=20)
                gate_val = float(_aligned.loc[d]) if pd.notna(_aligned.loc[d]) else 1.0
                if gate_val <= 0:
                    return []
                return picks

            nav_g = backtest_with_picker(close, _pick, cost_bps=cost_bps)
            m_g = compute_metrics(nav_g)
            cost_results.append(
                {
                    "strategy": g,
                    "cost_bps": cost_bps,
                    "sharpe": m_g["sharpe"],
                    "ann_ret": m_g["ann_ret"],
                }
            )

    cost_df = pd.DataFrame(cost_results)
    cost_df.to_csv(OUT_DIR / "cost_sensitivity.csv", index=False)
    print(
        cost_df.pivot_table(
            index="strategy", columns="cost_bps", values="sharpe"
        ).to_string()
    )

    # G5
    print("\n=== G5: 与 baseline 日收益相关性 ===")
    base_ret = navs["baseline_momentum_only"].pct_change().dropna()
    corr_rows = []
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
    md.append(corr_df.to_markdown(index=False, floatfmt=".3f"))
    md.append("\n\n## 5. GATE 1 决策\n\n")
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
