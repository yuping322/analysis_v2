#!/usr/bin/env python3
"""
P0a: Regime × DT Open→Close 交互验证

核心假设: DT 股票的 T+1 open→close 收益在不同 CSI300 市场状态下表现相反。
- TRENDING_UP: DT 跳空应被延续（正收益）
- TRENDING_DOWN: DT 跳空应反转（负收益）

方法: 复用 P0 的 trades.parquet，合并 CSI300 regime 标签。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
P0_DIR = ROOT / "data_cache" / "temp" / "research" / "p0_dt_open_close_20260703_232323"
REGIME_FILE = (
    ROOT
    / "data_cache"
    / "temp"
    / "research"
    / "phase0_q3"
    / "csi300_with_transitions.csv"
)
OUT_DIR = (
    ROOT
    / "data_cache"
    / "temp"
    / "research"
    / f"p0a_regime_dt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)


def to_native(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_native(item) for item in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def compute_sharpe(returns: np.ndarray, ann_factor: int = 242) -> float:
    if len(returns) < 5:
        return 0.0
    r = np.array(returns, dtype=np.float64)
    return float((r.mean() / r.std() * np.sqrt(ann_factor)) if r.std() > 0 else 0.0)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("P0a: Regime × DT Open→Close 交互验证")
    print("=" * 60)

    # ── 1. Load P0 trades ──
    print("\n[1/4] Loading P0 trades...")
    trades = pd.read_parquet(P0_DIR / "trades.parquet")
    print(f"  {len(trades)} trades, {trades['dt_date'].nunique()} DT days")
    print(f"  Date range: {trades['dt_date'].min()} → {trades['dt_date'].max()}")

    # ── 2. Load CSI300 regime labels ──
    print("\n[2/4] Loading CSI300 regime labels...")
    regime = pd.read_csv(REGIME_FILE)
    regime = regime[regime["regime"].notna()].copy()
    regime["date"] = pd.to_datetime(regime["date"]).dt.strftime("%Y-%m-%d")
    regime_map = dict(zip(regime["date"], regime["regime"], strict=False))
    print(f"  {len(regime_map)} dates with regime labels")
    print(f"  Regime distribution: {regime['regime'].value_counts().to_dict()}")

    # ── 3. Merge regimes with T+1 date ──
    print("\n[3/4] Merging trades with regime labels on T+1 date...")
    trades["t1_regime"] = trades["t1_date"].map(regime_map)
    trades = trades[trades["t1_regime"].notna()].copy()
    print(f"  {len(trades)} trades after merge")
    print("  Regime distribution on T+1:")
    for reg, cnt in trades["t1_regime"].value_counts().items():
        print(f"    {reg}: {cnt}")

    # ── 4. Compute results ──
    print("\n[4/4] Computing regime-conditional results...")
    regimes_t1 = sorted(trades["t1_regime"].unique())
    top_ns = sorted(trades["top_n"].unique())

    all_rows = []
    for tn in top_ns:
        sub = trades[trades["top_n"] == tn]
        all_ret = sub["net_ret"].values
        row = {
            "top_n": int(tn),
            "regime": "ALL",
            "n_trades": len(sub),
            "n_days": sub["t1_date"].nunique(),
            "mean_ret_pct": float(all_ret.mean() * 100),
            "std_ret_pct": float(all_ret.std() * 100),
            "sharpe": compute_sharpe(all_ret),
            "win_rate_pct": round(float((all_ret > 0).mean() * 100), 2),
            "cum_ret_pct": float((np.prod(1 + all_ret) - 1) * 100),
        }
        all_rows.append(row)
        for reg in regimes_t1:
            rs = sub[sub["t1_regime"] == reg]
            if len(rs) < 5:
                continue
            ret = rs["net_ret"].values
            row = {
                "top_n": int(tn),
                "regime": reg,
                "n_trades": len(rs),
                "n_days": rs["t1_date"].nunique(),
                "mean_ret_pct": float(ret.mean() * 100),
                "std_ret_pct": float(ret.std() * 100),
                "sharpe": compute_sharpe(ret),
                "win_rate_pct": round(float((ret > 0).mean() * 100), 2),
                "cum_ret_pct": float((np.prod(1 + ret) - 1) * 100),
            }
            all_rows.append(row)

    results_df = pd.DataFrame(all_rows)

    # Also aggregate across all top_n per regime
    for reg in regimes_t1:
        rs = trades[trades["t1_regime"] == reg]
        ret = rs["net_ret"].values
        row = {
            "top_n": 0,  # 0 = aggregate
            "regime": reg,
            "n_trades": len(rs),
            "n_days": rs["t1_date"].nunique(),
            "mean_ret_pct": float(ret.mean() * 100),
            "std_ret_pct": float(ret.std() * 100),
            "sharpe": compute_sharpe(ret),
            "win_rate_pct": round(float((ret > 0).mean() * 100), 2),
            "cum_ret_pct": float((np.prod(1 + ret) - 1) * 100),
        }
        all_rows.append(row)

    results_df = pd.DataFrame(all_rows)

    # ── 5. Print ──
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    for reg in ["ALL", *regimes_t1]:
        print(f"\n--- {reg} ---")
        for tn in [5, 10, 20, 30]:
            r = results_df[(results_df["top_n"] == tn) & (results_df["regime"] == reg)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            print(
                f"  Top {tn}: Sharpe={r['sharpe']:.2f}, Win={r['win_rate_pct']:.1f}%, "
                f"Mean={r['mean_ret_pct']:.3f}%, Cum={r['cum_ret_pct']:.1f}%, "
                f"n={r['n_trades']}"
            )

    print(f"\n{'=' * 60}")
    print("KEY INSIGHT: Sharpe comparison by regime")
    print(f"{'=' * 60}")
    for tn in [5, 10, 20, 30]:
        parts = []
        for reg in regimes_t1:
            r = results_df[(results_df["top_n"] == tn) & (results_df["regime"] == reg)]
            if len(r) > 0:
                parts.append(f"{reg}={r.iloc[0]['sharpe']:.2f}")
        print(f"  Top {tn}: {', '.join(parts)}")

    # ── 6. Save ──
    elapsed = round(time.time() - t0, 1)

    # JSON output
    output = {
        "run_id": OUT_DIR.name,
        "elapsed_sec": elapsed,
        "parameter": {
            "cost_rate": 0.0015,
            "top_n_list": [5, 10, 20, 30],
            "regime_source": "csi300_with_transitions",
        },
        "results": {
            row["regime"] + (f"_top{row['top_n']}" if row["top_n"] > 0 else "_agg"): {
                "top_n": row["top_n"],
                "regime": row["regime"],
                "n_trades": row["n_trades"],
                "n_days": row["n_days"],
                "mean_ret_pct": row["mean_ret_pct"],
                "std_ret_pct": row["std_ret_pct"],
                "sharpe": row["sharpe"],
                "win_rate_pct": row["win_rate_pct"],
                "cum_ret_pct": row["cum_ret_pct"],
            }
            for _, row in results_df.iterrows()
        },
    }
    output = to_native(output)
    with open(OUT_DIR / "result.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Report
    with open(OUT_DIR / "report.md", "w", encoding="utf-8") as f:
        f.write("# P0a: Regime × DT Open→Close 交互验证\n\n")
        f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M')} | {elapsed}s\n\n")
        f.write("### 全量结果\n\n")
        f.write(
            "| TopN | Regime | Sharpe | WinRate% | MeanRet% | CumRet% | nTrades |\n"
        )
        f.write("|---|---|---|---|---|---|---|\n")
        for reg in ["ALL", *regimes_t1]:
            for tn in sorted(trades["top_n"].unique()):
                r = results_df[
                    (results_df["top_n"] == tn) & (results_df["regime"] == reg)
                ]
                if len(r) > 0:
                    r = r.iloc[0]
                    f.write(
                        f"| {r['top_n']} | {r['regime']} | {r['sharpe']:.2f} | {r['win_rate_pct']:.1f} | {r['mean_ret_pct']:.3f} | {r['cum_ret_pct']:.1f} | {r['n_trades']} |\n"
                    )
        f.write("\n### Sharpe 对比表\n\n")
        f.write(f"| TopN | {' | '.join(regimes_t1)} | ALL |\n")
        f.write(f"|---|---{''.join(['---|' for _ in range(len(regimes_t1))])}\n")
        for tn in sorted(trades["top_n"].unique()):
            parts = [f"| {tn} "]
            for reg in regimes_t1:
                r = results_df[
                    (results_df["top_n"] == tn) & (results_df["regime"] == reg)
                ]
                parts.append(f"| {r.iloc[0]['sharpe']:.2f} " if len(r) > 0 else "| — ")
            r_all = results_df[
                (results_df["top_n"] == tn) & (results_df["regime"] == "ALL")
            ]
            parts.append(
                f"| {r_all.iloc[0]['sharpe']:.2f} |\n" if len(r_all) > 0 else "| |\n"
            )
            f.write("".join(parts))

    print(f"\n  → {OUT_DIR}")
    print(f"  Done in {elapsed}s")


if __name__ == "__main__":
    main()
