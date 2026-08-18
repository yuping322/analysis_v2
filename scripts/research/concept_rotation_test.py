#!/usr/bin/env python3
"""W5: Concept rotation backtest - concept-level industry reversal + stock EPS+DMI.

Compares concept rotation (bottom-N concepts by industry-aggregated momentum,
stocks by EPS+DMI) against the industry rotation baseline.

Usage:
    uv run python3 scripts/research/concept_rotation_test.py

Output:
    data_cache/temp/research/concept_rotation_<run_id>/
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
)
from analysis_v2.core import FactorCache
from analysis_v2.data.concept_industry_mapping import load_concept_industry_mapping
from analysis_v2.data.concept_loader import load_concept_board_mapping

warnings.filterwarnings("ignore")

# -- Config --
START, END = "2014-01-01", "2026-06-30"
W2_PARAMS = {"n_industries": 4, "top_k_per_industry": 5, "rebal_days": 10, "w_eps": 0.5}
N_CONCEPTS = 4
K_STOCKS_PER_CONCEPT = 5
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
from industry_multi_factor_ic import (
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
                variant_name="N_eps_dmi",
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

            if prev_pos:
                n_changed = len(new_pos.symmetric_difference(prev_pos)) / 2
                turnover_sum += n_changed / max(len(new_pos), 1)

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
            cost_fraction = rebal_cost_bps / 10000.0 if rebal_cost_bps > 0 else 0.0
            daily_ret[dt] = gross - cost_fraction

    ret = daily_ret.dropna()
    for _label in ["daily_ret"]:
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


# =============================================================================
#  Concept rotation functions
# =============================================================================


def build_concept_momentum(
    momentum_60d: pd.DataFrame,
    ci_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Build concept-level momentum from industry momentum."""
    concept_names = sorted(ci_map.keys())
    concept_mom = pd.DataFrame(
        index=momentum_60d.index, columns=concept_names, dtype=float
    )
    for concept_name in concept_names:
        industries = ci_map.get(concept_name, [])
        if not industries:
            continue
        ind_cols = [c for c in industries if c in momentum_60d.columns]
        if not ind_cols:
            continue
        sub = momentum_60d[ind_cols]
        concept_mom[concept_name] = sub.mean(axis=1)
    return concept_mom.dropna(axis=1, how="all")


def backtest_concept_rotation(
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    concept_momentum: pd.DataFrame,
    ci_map: dict[str, list[str]],
    concept_members: dict[str, list[str]],
    money_flow_strength: pd.DataFrame | None,
    dmi_panel: pd.DataFrame | None,
    *,
    n_concepts: int = 4,
    top_k_per_concept: int = 5,
    rebal_days: int = 10,
    w_eps: float = 0.5,
    min_price: float = 2.0,
) -> dict:
    """Backtest concept-level rotation strategy."""
    all_dates = sorted(close_stock.index.intersection(returns.index))
    empty_result = {
        "ann_ret": 0.0,
        "sharpe": 0.0,
        "mdd": 0.0,
        "n_days": 0,
        "win_rate": 0.0,
        "avg_turnover": 0.0,
        "daily_ret": pd.Series(dtype=float),
    }
    if len(all_dates) < 60:
        return empty_result

    daily_ret = pd.Series(0.0, index=all_dates, dtype=float)
    prev_pos: set[str] = set()
    rebal_cnt = 0
    turnover_sum = 0.0
    n_skipped = 0

    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0

        if is_rebal:
            if dt not in concept_momentum.index:
                daily_ret[dt] = np.nan
                prev_pos = set()
                n_skipped += 1
                continue

            row = concept_momentum.loc[dt].dropna()
            if len(row) < n_concepts:
                daily_ret[dt] = np.nan
                prev_pos = set()
                n_skipped += 1
                continue

            bottom_concepts = row.nsmallest(n_concepts).index.tolist()

            # Collect stocks via industry mapping
            concept_stocks_map: dict[str, list[str]] = {}
            for concept_name in bottom_concepts:
                industries = ci_map.get(concept_name, [])
                stocks_for_concept: list[str] = []
                for ind in industries:
                    stocks_for_concept.extend(
                        [s for s, i in stock_to_l1.items() if i == ind]
                    )
                if stocks_for_concept:
                    concept_stocks_map[concept_name] = list(set(stocks_for_concept))

            if not concept_stocks_map:
                daily_ret[dt] = np.nan
                prev_pos = set()
                n_skipped += 1
                continue

            # Price filter + EPS+DMI ranking per concept
            new_pos_set: set[str] = set()
            for concept_name, stock_list in concept_stocks_map.items():
                if dt in close_stock.index:
                    px = close_stock.loc[dt].reindex(stock_list).dropna()
                    stock_list = px[px >= min_price].index.tolist()
                if not stock_list:
                    continue

                dmi_s = pd.Series(dtype=float)
                if dmi_panel is not None and dt in dmi_panel.index:
                    dmi_s = dmi_panel.loc[dt].dropna()
                eps_df = stock_factors.get("yoy_eps", pd.DataFrame())
                eps_s = pd.Series(dtype=float)
                if dt in eps_df.index:
                    eps_s = eps_df.loc[dt].dropna()
                common = dmi_s.index.intersection(eps_s.index).intersection(stock_list)
                if len(common) == 0:
                    new_pos_set.update(stock_list[:top_k_per_concept])
                else:
                    dmi_rank = dmi_s.loc[common].rank(pct=True)
                    eps_rank = eps_s.loc[common].rank(pct=True)
                    score = w_eps * eps_rank + (1 - w_eps) * dmi_rank
                    top_stocks = score.nlargest(
                        min(top_k_per_concept, len(score))
                    ).index.tolist()
                    new_pos_set.update(top_stocks)

            if not new_pos_set:
                daily_ret[dt] = np.nan
                prev_pos = set()
                n_skipped += 1
                continue

            if prev_pos:
                n_changed = len(new_pos_set.symmetric_difference(prev_pos)) / 2
                turnover_sum += n_changed / max(len(new_pos_set), 1)

            prev_pos = new_pos_set
            rebal_cnt += 1

        if not prev_pos:
            daily_ret[dt] = np.nan
            continue

        rv = returns.loc[dt].reindex(list(prev_pos))
        rv = rv.dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            daily_ret[dt] = float(rv.mean())

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 60:
        return {**empty_result, "n_days": n, "daily_ret": ret, "n_skipped": n_skipped}

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0

    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
        "daily_ret": ret,
        "n_skipped": n_skipped,
    }


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"concept_rotation_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  W5: Concept Rotation vs Industry Rotation Baseline")
    print(
        f"  N_concepts={N_CONCEPTS} K={K_STOCKS_PER_CONCEPT} R={W2_PARAMS['rebal_days']} w_eps={W2_PARAMS['w_eps']}"
    )
    print("=" * 60)

    con = duckdb.connect()

    print("\n[1/5] Loading data...")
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

    close_l1_self = compute_industry_index(close_stock, volume_stock, stock_to_l1, 5)
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = compute_industry_change_pct(close_l1)
    print(f"  L1: {close_l1.shape[1]} ind, stock: {close_stock.shape[1]}")

    print("\n[2/5] Computing factors + concept mapping...")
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

    ci_map = load_concept_industry_mapping()
    concept_members = load_concept_board_mapping()
    concept_momentum = build_concept_momentum(momentum_60d, ci_map)
    all_inds = set(i for ilist in ci_map.values() for i in ilist)
    print(f"  MFS+DMI: {time.time() - t1:.1f}s")
    print(f"  Concepts: {len(ci_map)}, covering {len(all_inds)} SW L1 industries")
    print(f"  Concept momentum: {concept_momentum.shape}")

    print("\n[3/5] Running backtests...")

    # Industry rotation baseline
    t_ind = time.time()
    ind_result = backtest_with_ac_costs(
        close_l1=close_l1,
        close_stock=close_stock,
        adv20=mkt["adv20"],
        returns=returns,
        stock_factors=stock_factors,
        stock_to_l1=stock_to_l1,
        composite_3f=composite_3f,
        money_flow_strength=money_flow_strength,
        dmi_panel=dmi_panel,
        aum=10_000,  # near-zero impact
        **W2_PARAMS,
    )
    print(
        f"  Industry(baseline): Sh={ind_result['sharpe']:.3f}  "
        f"AR={ind_result['ann_ret']:+.2%}  "
        f"MDD={ind_result['mdd']:.2%}  "
        f"({time.time() - t_ind:.1f}s)"
    )

    # Concept rotation
    t_con = time.time()
    con_result = backtest_concept_rotation(
        close_l1=close_l1,
        close_stock=close_stock,
        returns=returns,
        stock_factors=stock_factors,
        stock_to_l1=stock_to_l1,
        concept_momentum=concept_momentum,
        ci_map=ci_map,
        concept_members=concept_members,
        money_flow_strength=money_flow_strength,
        dmi_panel=dmi_panel,
        n_concepts=N_CONCEPTS,
        top_k_per_concept=K_STOCKS_PER_CONCEPT,
        rebal_days=W2_PARAMS["rebal_days"],
        w_eps=W2_PARAMS["w_eps"],
    )
    print(
        f"  Concept rotation:   Sh={con_result['sharpe']:.3f}  "
        f"AR={con_result['ann_ret']:+.2%}  "
        f"MDD={con_result['mdd']:.2%}  "
        f"({time.time() - t_con:.1f}s)"
    )

    print("\n[4/5] Writing report...")
    ish = ind_result["sharpe"]
    iar = ind_result["ann_ret"]
    imdd = ind_result["mdd"]
    csh = con_result["sharpe"]
    car = con_result["ann_ret"]
    cmdd = con_result["mdd"]

    lines = []
    lines.append("# W5: Concept Rotation vs Industry Rotation Baseline")
    lines.append("")
    lines.append(
        f"**Params**: N_concepts={N_CONCEPTS} K={K_STOCKS_PER_CONCEPT} "
        f"R={W2_PARAMS['rebal_days']} w_eps={W2_PARAMS['w_eps']}"
    )
    lines.append(f"**Period**: {START} ~ {END}")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Strategy | Sharpe | AnnRet | MDD | WinRate | Turnover |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Industry(baseline) | {ish:.3f} | {iar:+.2%} | "
        f"{imdd:.2%} | {ind_result['win_rate']:.1%} | "
        f"{ind_result['avg_turnover']:.0%} |"
    )
    lines.append(
        f"| Concept rotation | {csh:.3f} | {car:+.2%} | "
        f"{cmdd:.2%} | {con_result['win_rate']:.1%} | "
        f"{con_result['avg_turnover']:.0%} |"
    )
    lines.append("")
    d_sh = csh - ish
    lines.append(f"**Sharpe delta**: {d_sh:+.3f}")
    n_skip = con_result.get("n_skipped", 0)
    if n_skip:
        lines.append(f"**Skipped rebalances**: {n_skip}")
    lines.append("")

    lines.append("## Concept-Industry Coverage (Top 15)")
    lines.append("")
    lines.append("| Concept | Top Industries |")
    lines.append("|---|---|")
    for concept_name in sorted(ci_map.keys())[:15]:
        inds = ", ".join(ci_map[concept_name][:3])
        lines.append(f"| {concept_name} | {inds} |")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    result_json = {
        "run_id": run_id,
        "params": {
            "n_concepts": N_CONCEPTS,
            "k_stocks_per_concept": K_STOCKS_PER_CONCEPT,
            "rebal_days": W2_PARAMS["rebal_days"],
            "w_eps": W2_PARAMS["w_eps"],
        },
        "industry_rotation_baseline": {
            k: v for k, v in ind_result.items() if k != "daily_ret"
        },
        "concept_rotation": {k: v for k, v in con_result.items() if k != "daily_ret"},
        "concept_count": len(ci_map),
        "industry_count": len(all_inds),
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
        "script": "scripts/research/concept_rotation_test.py",
        "start": START,
        "end": END,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"\n  Output: {out_dir}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    con.close()


if __name__ == "__main__":
    main()
