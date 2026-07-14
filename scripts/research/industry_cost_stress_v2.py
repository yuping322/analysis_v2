#!/usr/bin/env python3
"""Gap D: 成本 stress v2 - slippage 乘数 + 三变种对比.

复用 industry_cost_stress_test.py 的 backtest_with_ac_costs (向后兼容 N_eps_dmi 默认),
新增:
  1. extra_slippage_bps 维度 stress (AC 模型 + 额外固定滑点, 模拟实盘偏差)
  2. variant 维度 (H_eps_reversal / N_eps_dmi / O_eps_mfs_reversal)

用法:
    uv run python3 scripts/research/industry_cost_stress_v2.py

目的: 填 07 §8 Open Risk #8 (单边 30bps 假设与 80% 换手不匹配, 实盘 Sharpe 区间未给).

输出:
    data_cache/temp/research/cost_stress_v2_<run_id>/
        result.json   # 矩阵: variant × slippage_bps
        report.md     # 人读总结 + Sharpe 区间
        manifest.json # run 元数据
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT_ROOT = Path("data_cache/temp/research")
START = "2020-01-01"
END = "2026-06-30"
W2_PARAMS = {"n_industries": 4, "top_k_per_industry": 5, "rebal_days": 10, "w_eps": 0.5}
VARIANTS = ["H_eps_reversal", "N_eps_dmi", "O_eps_mfs_reversal"]
EXTRA_SLIPPAGE_BPS = [0, 10, 20, 40]  # 0 = 纯 AC, 10 = +0.1% / rebal, etc.
AUM_FIXED = 100_000_000  # 1 亿 AUM (per W3 v1 mid-range)


def _load_cost_test_module():
    """Import industry_cost_stress_test.py to reuse backtest_with_ac_costs."""
    path = Path("scripts/research/industry_cost_stress_test.py")
    spec = importlib.util.spec_from_file_location("cost_test_v2", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cost_test_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_v2_module():
    """Import 01_industry_rotation_v2.py helpers."""
    v2_path = Path(
        "docs/research/industry_rotation_research/01_industry_rotation_v2.py"
    )
    spec = importlib.util.spec_from_file_location("v2_cost", str(v2_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_cost"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_data(v2_mod):
    """Load data identical to W3 v1 setup (N_eps_dmi baseline)."""
    from analysis_v2.core import FactorCache

    con = duckdb.connect()
    panels = v2_mod.load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    prosperity = v2_mod.load_prosperity_l1(con)

    cache = FactorCache()
    stock_to_l1 = v2_mod.load_stock_l1_mapping()
    mkt = v2_mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    close_l1_self = v2_mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, 5
    )
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = v2_mod.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = v2_mod.compute_industry_change_pct(close_l1)

    momentum_60d = v2_mod.compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = v2_mod.compute_davol(volume_l1, window=20)
    composite_3f = (
        v2_mod.zscore_cross_section(momentum_60d)
        - v2_mod.zscore_cross_section(crowding_davol)
        + 0.5 * v2_mod.zscore_cross_section(prosperity)
    )

    stock_factors = v2_mod.load_stock_factors(cache)
    money_flow_strength = v2_mod.compute_money_flow_strength(
        close_stock,
        volume_stock,
        change_pct_l1,
        stock_to_l1,
        lookback=20,
        top_n=5,
    )
    dmi_panel = v2_mod.compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    con.close()

    return {
        "close_l1": close_l1,
        "close_stock": close_stock,
        "adv20": adv20,
        "returns": returns,
        "stock_factors": stock_factors,
        "stock_to_l1": stock_to_l1,
        "composite_3f": composite_3f,
        "money_flow_strength": money_flow_strength,
        "dmi_panel": dmi_panel,
    }


def run_grid(cost_mod, data: dict) -> list[dict]:
    """Run variant × slippage grid.

    Total: len(VARIANTS) * len(EXTRA_SLIPPAGE_BPS) = 12 backtests + 1 baseline (1w AUM).
    """
    rows = []
    # Baseline (1w AUM, 0 slippage) for reference
    t_base = time.time()
    baseline = cost_mod.backtest_with_ac_costs(
        close_l1=data["close_l1"],
        close_stock=data["close_stock"],
        adv20=data["adv20"],
        returns=data["returns"],
        stock_factors=data["stock_factors"],
        stock_to_l1=data["stock_to_l1"],
        composite_3f=data["composite_3f"],
        money_flow_strength=data["money_flow_strength"],
        dmi_panel=data["dmi_panel"],
        aum=10_000,
        variant_name="N_eps_dmi",
        extra_slippage_bps=0.0,
        **W2_PARAMS,
    )
    print(
        f"  Baseline (1w AUM, 0 slippage): Sh={baseline['sharpe']:.3f} "
        f"AR={baseline['ann_ret']:+.2%} cost={baseline['avg_cost_bps_per_rebal']:.1f}bps/rebal "
        f"({time.time() - t_base:.1f}s)"
    )

    for variant in VARIANTS:
        for slip in EXTRA_SLIPPAGE_BPS:
            t = time.time()
            use_mfs = variant == "O_eps_mfs_reversal"
            use_dmi = variant == "N_eps_dmi"
            r = cost_mod.backtest_with_ac_costs(
                close_l1=data["close_l1"],
                close_stock=data["close_stock"],
                adv20=data["adv20"],
                returns=data["returns"],
                stock_factors=data["stock_factors"],
                stock_to_l1=data["stock_to_l1"],
                composite_3f=data["composite_3f"],
                money_flow_strength=data["money_flow_strength"] if use_mfs else None,
                dmi_panel=data["dmi_panel"] if use_dmi else None,
                aum=AUM_FIXED,
                variant_name=variant,
                extra_slippage_bps=float(slip),
                **W2_PARAMS,
            )
            row = {
                "variant": variant,
                "extra_slippage_bps": slip,
                "aum": AUM_FIXED,
                "sharpe": r["sharpe"],
                "ann_ret": r["ann_ret"],
                "mdd": r["mdd"],
                "avg_turnover": r["avg_turnover"],
                "win_rate": r["win_rate"],
                "avg_cost_bps_per_rebal": r["avg_cost_bps_per_rebal"],
                "total_cost_bps": r["total_cost_bps"],
                "n_days": r["n_days"],
                "elapsed": round(time.time() - t, 1),
            }
            rows.append(row)
            print(
                f"  {variant:20s} +{slip:>3}bps  Sh={r['sharpe']:.3f}  "
                f"AR={r['ann_ret']:+.2%}  MDD={r['mdd']:.2%}  "
                f"cost={r['avg_cost_bps_per_rebal']:.1f}bps/rebal "
                f"({row['elapsed']:.1f}s)"
            )
    return rows, baseline


def decide_sharpe_range(rows: list[dict]) -> tuple[dict, str]:
    """Compute Sharpe range across slippage stress.

    乐观 = +0bps 最高
    保守 = +20bps 中位
    悲观 = +40bps 最低
    """
    by_slip: dict[int, list[dict]] = {s: [] for s in EXTRA_SLIPPAGE_BPS}
    for r in rows:
        by_slip[r["extra_slippage_bps"]].append(r)

    def avg(rows_, key="sharpe"):
        return float(np.mean([r[key] for r in rows_])) if rows_ else 0.0

    opt = max(avg(by_slip[0]), key=lambda x: x) if False else None
    opt_sharpe = avg(by_slip[0])  # at +0bps
    cons_sharpe = avg(by_slip[20])  # at +20bps
    pess_sharpe = avg(by_slip[40])  # at +40bps

    if cons_sharpe >= 0.5:
        decision = "GO"
        reason = (
            f"保守 (+20bps) Sharpe {cons_sharpe:.3f} >= 0.5, "
            f"乐观 {opt_sharpe:.3f}, 悲观 {pess_sharpe:.3f}"
        )
    elif cons_sharpe >= 0.3:
        decision = "CAUTION"
        reason = (
            f"保守 (+20bps) Sharpe {cons_sharpe:.3f} ∈ [0.3, 0.5], "
            f"乐观 {opt_sharpe:.3f}, 悲观 {pess_sharpe:.3f}; 实盘需密切监控滑点"
        )
    else:
        decision = "NO-GO"
        reason = (
            f"保守 (+20bps) Sharpe {cons_sharpe:.3f} < 0.3; 实盘滑点假设下策略不可用"
        )

    return {
        "optimistic_sharpe": round(opt_sharpe, 4),
        "conservative_sharpe": round(cons_sharpe, 4),
        "pessimistic_sharpe": round(pess_sharpe, 4),
        "decision": decision,
        "reason": reason,
    }, decision


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"cost_stress_v2_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Gap D: 成本 stress v2 - slippage 乘数 + 三变种")
    print(f"  AUM={AUM_FIXED:,.0f} (1 亿), W2 锁定参数")
    print(f"  Variants: {VARIANTS}")
    print(f"  Extra slippage sweep: {EXTRA_SLIPPAGE_BPS} bps/rebal")
    print("=" * 60)

    cost_mod = _load_cost_test_module()
    v2_mod = _load_v2_module()

    print("\n[1/3] Loading data...")
    t_data = time.time()
    data = load_data(v2_mod)
    print(f"  Data loaded: {time.time() - t_data:.1f}s")

    print("\n[2/3] Running grid (12 backtests + baseline)...")
    rows, baseline = run_grid(cost_mod, data)

    print("\n[3/3] Sharpe range decision...")
    range_decision, decision = decide_sharpe_range(rows)
    print(
        f"  Sharpe 区间: 乐观 {range_decision['optimistic_sharpe']:.3f}, "
        f"保守 {range_decision['conservative_sharpe']:.3f}, "
        f"悲观 {range_decision['pessimistic_sharpe']:.3f}"
    )
    print(f"  判定: {decision}")
    print(f"  理由: {range_decision['reason']}")

    result_json = {
        "run_id": run_id,
        "frozen_params": W2_PARAMS,
        "variants": VARIANTS,
        "extra_slippage_bps": EXTRA_SLIPPAGE_BPS,
        "aum": AUM_FIXED,
        "baseline": {k: v for k, v in baseline.items() if k != "daily_ret"},
        "grid": [{k: v for k, v in r.items() if k != "daily_ret"} for r in rows],
        "sharpe_range": range_decision,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    lines = []
    lines.append("# Gap D: 成本 stress v2 - 三变种 × slippage 矩阵")
    lines.append("")
    lines.append(f"**AUM**: {AUM_FIXED:,.0f} (1 亿, W3 v1 mid-range)")
    lines.append(f"**W2 锁定参数**: {W2_PARAMS}")
    lines.append(
        f"**Slippage sweep**: {EXTRA_SLIPPAGE_BPS} bps/rebal (在 AC 模型之上额外扣减)"
    )
    lines.append("")

    lines.append("## Baseline (1w AUM, 0 slippage)")
    lines.append("")
    lines.append(
        f"- Sharpe={baseline['sharpe']:.3f}, AR={baseline['ann_ret']:+.2%}, "
        f"MDD={baseline['mdd']:.2%}"
    )
    lines.append(
        f"- cost={baseline['avg_cost_bps_per_rebal']:.1f}bps/rebal, "
        f"turnover={baseline['avg_turnover']:.1%}"
    )
    lines.append("")

    lines.append("## Sharpe 矩阵 (Variant × Extra Slippage)")
    lines.append("")
    header = "| Variant | " + " | ".join(f"+{s}bps" for s in EXTRA_SLIPPAGE_BPS) + " |"
    sep = "|---|" + "---:|" * len(EXTRA_SLIPPAGE_BPS)
    lines.append(header)
    lines.append(sep)
    for variant in VARIANTS:
        row_str = f"| {variant} | "
        sharpes = []
        for s in EXTRA_SLIPPAGE_BPS:
            match = [
                r
                for r in rows
                if r["variant"] == variant and r["extra_slippage_bps"] == s
            ]
            sharpes.append(f"{match[0]['sharpe']:.3f}" if match else "—")
        row_str += " | ".join(sharpes) + " |"
        lines.append(row_str)
    lines.append("")

    lines.append("## AnnRet 矩阵")
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for variant in VARIANTS:
        row_str = f"| {variant} | "
        ars = []
        for s in EXTRA_SLIPPAGE_BPS:
            match = [
                r
                for r in rows
                if r["variant"] == variant and r["extra_slippage_bps"] == s
            ]
            ars.append(f"{match[0]['ann_ret']:+.2%}" if match else "—")
        row_str += " | ".join(ars) + " |"
        lines.append(row_str)
    lines.append("")

    lines.append("## Cost/rebal 矩阵 (bps)")
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for variant in VARIANTS:
        row_str = f"| {variant} | "
        cs = []
        for s in EXTRA_SLIPPAGE_BPS:
            match = [
                r
                for r in rows
                if r["variant"] == variant and r["extra_slippage_bps"] == s
            ]
            cs.append(f"{match[0]['avg_cost_bps_per_rebal']:.1f}" if match else "—")
        row_str += " | ".join(cs) + " |"
        lines.append(row_str)
    lines.append("")

    lines.append("## Sharpe 区间估计 (跨变种平均)")
    lines.append("")
    lines.append(
        f"- **乐观 (0 bps 额外滑点)**: {range_decision['optimistic_sharpe']:.3f}"
    )
    lines.append(
        f"- **保守 (+20 bps 额外滑点)**: {range_decision['conservative_sharpe']:.3f}"
    )
    lines.append(
        f"- **悲观 (+40 bps 额外滑点)**: {range_decision['pessimistic_sharpe']:.3f}"
    )
    lines.append("")
    lines.append(f"**判定**: {decision}")
    lines.append(f"**理由**: {range_decision['reason']}")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_cost_stress_v2.py",
        "variants": VARIANTS,
        "extra_slippage_bps": EXTRA_SLIPPAGE_BPS,
        "aum": AUM_FIXED,
        "frozen_params": W2_PARAMS,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n  输出: {out_dir}")
    print(f"  总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
