#!/usr/bin/env python3
"""W3: 行业轮动成本压力测试 — Almgren-Chriss 模型 + 5 AUM 场景 + 容量评估.

用法:
    uv run python3 scripts/research/industry_cost_stress_test.py

输出:
    data_cache/temp/research/cost_stress_<run_id>/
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

from analysis_v2.backtesting.market_impact import (
    compute_turnover_cost,
    estimate_capacity,
)
from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore")

# ── Config ──
START, END = "2014-01-01", "2026-06-30"
W2_PARAMS = {"n_industries": 4, "top_k_per_industry": 5, "rebal_days": 10, "w_eps": 0.5}
OUT_ROOT = Path("data_cache/temp/research")

# ── Import research module ──
RESEARCH_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "research"
    / "industry_rotation_research"
)
sys.path.insert(
    0,
    str(
        Path(__file__).parent.parent
        / "docs"
        / "research"
        / "industry_rotation_research"
    ),
)
sys.path.insert(0, str(Path(__file__).parent))
from _shared_backtest import position_turnover  # noqa: E402
from industry_multi_factor_ic import (  # noqa: E402
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)

_v2_path = RESEARCH_DIR / "01_industry_rotation_v2.py"
_spec = importlib.util.spec_from_file_location("ir_v2_cost", str(_v2_path))
_v2_mod = importlib.util.module_from_spec(_spec)
sys.modules["ir_v2_cost"] = _v2_mod
_spec.loader.exec_module(_v2_mod)

select_stocks_by_variant = _v2_mod.select_stocks_by_variant
load_stock_l1_mapping = _v2_mod.load_stock_l1_mapping
load_market_data = _v2_mod.load_market_data
load_stock_factors = _v2_mod.load_stock_factors
compute_industry_index = _v2_mod.compute_industry_index
compute_industry_volume = _v2_mod.compute_industry_volume
compute_industry_change_pct = _v2_mod.compute_industry_change_pct
compute_money_flow_strength = _v2_mod.compute_money_flow_strength
compute_dmi_panel = _v2_mod.compute_dmi_panel


# ═════════════════════════════════════════════════════════════════════
#  Backtest with Almgren-Chriss cost model
# ═════════════════════════════════════════════════════════════════════


def backtest_with_ac_costs(
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    adv20: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    composite_3f: pd.DataFrame,
    money_flow_strength: pd.DataFrame | None,
    dmi_panel: pd.DataFrame | None,
    aum: float,
    *,
    comm_bps: float = 3.0,
    stamp_bps: float = 5.0,
    n_industries: int = 4,
    top_k_per_industry: int = 5,
    rebal_days: int = 10,
    w_eps: float = 0.5,
    min_price: float = 2.0,
    min_liq_rank: float = 0.3,
    variant_name: str = "N_eps_dmi",
    extra_slippage_bps: float = 0.0,
) -> dict:
    """Backtest N_eps_dmi with Almgren-Chriss transaction costs.

    Cost is applied as a one-time deduction on the rebalance day.
    """
    all_dates = sorted(
        close_stock.index.intersection(returns.index).intersection(close_l1.index)
    )
    empty_result = {
        "ann_ret": 0.0,
        "sharpe": 0.0,
        "mdd": 0.0,
        "n_days": 0,
        "win_rate": 0.0,
        "avg_turnover": 0.0,
        "total_cost_bps": 0.0,
        "avg_cost_bps_per_rebal": 0.0,
        "daily_ret": pd.Series(dtype=float),
    }
    if len(all_dates) < 60:
        return empty_result

    daily_vol = returns.rolling(20).std().fillna(0.02)

    daily_ret = pd.Series(0.0, index=all_dates, dtype=float)
    prev_pos: set[str] = set()
    prev_weights: dict[str, float] = {}
    rebal_cnt = 0
    turnover_sum = 0.0
    total_cost_bps_accum = 0.0
    cost_count = 0

    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0
        rebal_cost_bps = 0.0  # cost for THIS rebalance day

        if is_rebal:
            if dt not in composite_3f.index:
                daily_ret[dt] = np.nan
                prev_pos = set()
                prev_weights = {}
                continue
            row = composite_3f.loc[dt].dropna()
            valid_l1 = row.nsmallest(n_industries).index.tolist()
            if len(valid_l1) < n_industries:
                daily_ret[dt] = np.nan
                prev_pos = set()
                prev_weights = {}
                continue

            all_liquid_stocks: set[str] = set()
            for l1_name in valid_l1:
                l1_stocks = [s for s, ind in stock_to_l1.items() if ind == l1_name]
                if not l1_stocks:
                    continue
                if dt in adv20.index:
                    adv_rank = adv20.loc[dt].reindex(l1_stocks).rank(pct=True)
                    l1_stocks = (
                        adv_rank[adv_rank >= min_liq_rank].dropna().index.tolist()
                    )
                if dt in close_stock.index:
                    px = close_stock.loc[dt].reindex(l1_stocks).dropna()
                    l1_stocks = px[px >= min_price].index.tolist()
                all_liquid_stocks.update(l1_stocks)
            all_liquid_stocks_list = list(all_liquid_stocks)
            if not all_liquid_stocks_list:
                daily_ret[dt] = np.nan
                prev_pos = set()
                prev_weights = {}
                continue

            new_pos = select_stocks_by_variant(
                dt=dt,
                mkt={"close": close_stock, "volume": None},
                stock_factors=stock_factors,
                stock_to_l1=stock_to_l1,
                valid_l1=valid_l1,
                valid_stocks=all_liquid_stocks_list,
                all_liquid_stocks=all_liquid_stocks_list,
                variant_name=variant_name,
                top_k=top_k_per_industry,
                money_flow_strength=money_flow_strength,
                dmi_panel=dmi_panel,
                w_eps=w_eps,
                w_rev=1.0 - w_eps,
                rev_window=20,
            )
            if not new_pos:
                daily_ret[dt] = np.nan
                prev_pos = set()
                prev_weights = {}
                continue

            n_stocks = len(new_pos)
            ew = 1.0 / n_stocks if n_stocks > 0 else 0.0
            new_weights = dict.fromkeys(new_pos, ew)

            # Compute AC transaction cost for this rebalance
            if (
                prev_pos
                and dt in close_stock.index
                and dt in adv20.index
                and dt in daily_vol.index
            ):
                w_before = pd.Series(prev_weights)
                w_after = pd.Series(new_weights)
                prices = close_stock.loc[dt]
                adv_slice = adv20.loc[dt]
                vol_slice = daily_vol.loc[dt]

                rebal_cost_bps = compute_turnover_cost(
                    weights_before=w_before,
                    weights_after=w_after,
                    prices=prices,
                    adv_20d=adv_slice,
                    volatility=vol_slice,
                    aum=aum,
                    commission_bps=comm_bps,
                    stamp_duty_bps=stamp_bps,
                )
                total_cost_bps_accum += rebal_cost_bps
                cost_count += 1

            # IMPORTANT: turnover must be computed BEFORE prev_pos is updated
            # to the new selection; otherwise symmetric_difference is empty.
            turnover_sum += position_turnover(prev_pos, new_pos)

            prev_pos = new_pos
            prev_weights = new_weights
            rebal_cnt += 1

        # Daily return
        if not prev_pos:
            daily_ret[dt] = np.nan
            continue

        rv = returns.loc[dt].reindex(list(prev_pos))
        rv = rv.dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv.mean())
            # Deduct cost on rebalance days only
            cost_fraction = (
                (rebal_cost_bps + extra_slippage_bps) / 10000.0
                if (rebal_cost_bps + extra_slippage_bps) > 0
                else 0.0
            )
            daily_ret[dt] = gross - cost_fraction

    ret = daily_ret.dropna()
    for label in ["daily_ret"]:
        pass
    n = len(ret)
    if n < 60:
        return {**empty_result, "n_days": n, "daily_ret": ret}

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    avg_cost_bps = total_cost_bps_accum / cost_count if cost_count > 0 else 0.0

    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
        "total_cost_bps": total_cost_bps_accum,
        "avg_cost_bps_per_rebal": avg_cost_bps,
        "daily_ret": ret,
    }


# ═════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"cost_stress_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  W3: 行业轮动成本压力测试 — Almgren-Chriss + AUM sweep")
    print(
        f"  W2 锁定参数: N={W2_PARAMS['n_industries']} K={W2_PARAMS['top_k_per_industry']} "
        f"R={W2_PARAMS['rebal_days']} w_eps={W2_PARAMS['w_eps']}"
    )
    print("=" * 60)

    con = duckdb.connect()

    print("\n[1/5] 加载数据...")
    panels = load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    prosperity = load_prosperity_l1(con)

    cache = FactorCache()
    stock_to_l1 = load_stock_l1_mapping()
    mkt = load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    close_l1_self = compute_industry_index(close_stock, volume_stock, stock_to_l1, 5)
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    # Merge industry volume for pre-2020
    volume_l1_self = compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = compute_industry_change_pct(close_l1)
    print(f"  L1: {close_l1.shape[1]} ind, stock: {close_stock.shape[1]}")

    print("\n[2/5] 计算因子...")
    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    composite_3f = (
        zscore_cross_section(momentum_60d)
        - zscore_cross_section(crowding_davol)
        + 0.5 * zscore_cross_section(prosperity)
    )
    stock_factors = load_stock_factors(cache)

    t1 = time.time()
    money_flow_strength = compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    print(f"  MFS+DMI: {time.time() - t1:.1f}s")

    print("\n[3/5] 运行 Baseline (1万 AUM, 接近零冲击)...")
    t_baseline = time.time()
    baseline_aum = 10_000
    baseline_result = backtest_with_ac_costs(
        close_l1=close_l1,
        close_stock=close_stock,
        adv20=adv20,
        returns=returns,
        stock_factors=stock_factors,
        stock_to_l1=stock_to_l1,
        composite_3f=composite_3f,
        money_flow_strength=money_flow_strength,
        dmi_panel=dmi_panel,
        aum=baseline_aum,
        **W2_PARAMS,
    )
    print(
        f"  Baseline: Sh={baseline_result['sharpe']:.3f}  "
        f"AR={baseline_result['ann_ret']:+.2%}  MDD={baseline_result['mdd']:.2%}  "
        f"({time.time() - t_baseline:.1f}s)"
    )

    scenarios = [
        ("S1_100w", 1_000_000),
        ("S2_500w", 5_000_000),
        ("S3_2000w", 20_000_000),
        ("S4_1e", 100_000_000),
        ("S5_high_slip", 50_000_000),
    ]
    results = [{"label": "Baseline (1w)", "aum": baseline_aum, **baseline_result}]

    print("\n[4/5] 运行 5 AUM 场景...")
    for label, aum in scenarios:
        t_var = time.time()
        r = backtest_with_ac_costs(
            close_l1=close_l1,
            close_stock=close_stock,
            adv20=adv20,
            returns=returns,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            composite_3f=composite_3f,
            money_flow_strength=money_flow_strength,
            dmi_panel=dmi_panel,
            aum=aum,
            **W2_PARAMS,
        )
        r["label"] = label
        r["aum"] = aum
        results.append(r)
        elapsed = time.time() - t_var
        print(
            f"  {label:20s}  Sh={r['sharpe']:.3f}  AR={r['ann_ret']:+.2%}  "
            f"MDD={r['mdd']:.2%}  cost={r['avg_cost_bps_per_rebal']:.1f}bps/rebal  "
            f"({elapsed:.1f}s)"
        )

    print("\n[5/5] AUM sweep (容量曲线)...")
    aum_sweep = [
        500_000,
        1_000_000,
        2_000_000,
        5_000_000,
        10_000_000,
        20_000_000,
        50_000_000,
        100_000_000,
        200_000_000,
        500_000_000,
    ]
    sweep_results = []
    for aum in aum_sweep:
        label = (
            f"AUM_{aum // 10000}w" if aum < 100_000_000 else f"AUM_{aum // 100000000}e"
        )
        r = backtest_with_ac_costs(
            close_l1=close_l1,
            close_stock=close_stock,
            adv20=adv20,
            returns=returns,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            composite_3f=composite_3f,
            money_flow_strength=money_flow_strength,
            dmi_panel=dmi_panel,
            aum=aum,
            **W2_PARAMS,
        )
        sweep_results.append({"label": label, "aum": aum, **r})
        print(
            f"  {label:10s}  Sh={r['sharpe']:.3f}  cost={r['avg_cost_bps_per_rebal']:.1f}bps/rebal"
        )

    baseline_sh = baseline_result["sharpe"]
    sharpe_vals = [r["sharpe"] for r in sweep_results]
    capacity = estimate_capacity(
        baseline_sharpe=baseline_sh,
        aum_scenarios=aum_sweep,
        sharpe_decay=sharpe_vals,
        max_decay_pct=0.30,
    )

    # ── Report ──
    print("\n  生成报告...")
    lines = []
    lines.append("# W3: 行业轮动成本压力测试 — Almgren-Chriss 模型")
    lines.append("")
    lines.append(
        f"**W2 锁定参数**: N={W2_PARAMS['n_industries']} K={W2_PARAMS['top_k_per_industry']} "
        f"R={W2_PARAMS['rebal_days']} w_eps={W2_PARAMS['w_eps']}"
    )
    lines.append(
        "**成本模型**: Almgren-Chriss (eta=0.142, gamma=2.5e-6) + commission=3bps + stamp=5bps"
    )
    lines.append("")

    lines.append("## 5 AUM 场景对比")
    lines.append("")
    lines.append(
        "| 场景 | AUM | Sharpe | DeltaSh | AnnRet | MDD | Cost/rebal | TotCost | WinRate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        d_sh = r["sharpe"] - baseline_sh
        lines.append(
            f"| {r['label']} | {r['aum']:,.0f} | {r['sharpe']:.3f} | {d_sh:+.3f} | "
            f"{r['ann_ret']:+.2%} | {r['mdd']:.2%} | "
            f"{r['avg_cost_bps_per_rebal']:.1f}bps | {r['total_cost_bps']:.0f}bps | "
            f"{r['win_rate']:.1%} |"
        )
    lines.append("")

    lines.append("## AUM 容量曲线")
    lines.append("")
    lines.append("| AUM | Sharpe | AnnRet | MDD | Cost/rebal |")
    lines.append("|---:|---:|---:|---:|---:|")
    for sr in sweep_results:
        lines.append(
            f"| {sr['aum']:,.0f} | {sr['sharpe']:.3f} | "
            f"{sr['ann_ret']:+.2%} | {sr['mdd']:.2%} | "
            f"{sr['avg_cost_bps_per_rebal']:.1f}bps |"
        )
    lines.append("")

    cap_str = (
        f"{capacity:,.0f} CNY ({capacity / 10000:.0f}万)"
        if capacity is not None
        else "> 5 亿 (scenario 衰减均 < 30%)"
    )
    lines.append(f"**估计容量上限** (Sharpe 衰减 < 30%): {cap_str}")
    lines.append(f"**Baseline Sharpe** (1万 AUM, 接近零冲击): {baseline_sh:.3f}")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    result_json = {
        "run_id": run_id,
        "w2_params": W2_PARAMS,
        "cost_model": {
            "eta": 0.142,
            "gamma": 2.5e-6,
            "commission_bps": 3.0,
            "stamp_duty_bps": 5.0,
        },
        "baseline": {k: v for k, v in baseline_result.items() if k != "daily_ret"},
        "scenarios": [
            {k: v for k, v in r.items() if k != "daily_ret"} for r in results
        ],
        "aum_sweep": [
            {k: v for k, v in sr.items() if k != "daily_ret"} for sr in sweep_results
        ],
        "estimated_capacity": capacity,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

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
        "script": "scripts/research/industry_cost_stress_test.py",
        "start": START,
        "end": END,
        "w2_params": W2_PARAMS,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n  输出: {out_dir}")
    print(f"  总耗时: {time.time() - t0:.1f}s")
    con.close()


if __name__ == "__main__":
    main()
