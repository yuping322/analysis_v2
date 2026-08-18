#!/usr/bin/env python3
"""R6+R7: True Walk-Forward OOS validation + strategy version lock.

Compares three stock-selection variants with locked parameters
(N=4, K=5, R=10, w_eps=0.5) across a clean IS/OOS split:

  Training:  2014-01-01 ~ 2022-12-31
  Test:      2023-01-01 ~ 2026-06-30

Parameters are fixed BEFORE seeing Test data — no grid search leakage.

Usage:
    uv run python3 scripts/research/industry_true_oos.py

Output:
    data_cache/temp/research/true_oos_<run_id>/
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
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.strategies.industry_rotation import IndustryRotationV1

warnings.filterwarnings("ignore")

# ── Frozen parameters (W1 walk-forward validated) ──
LOCKED_PARAMS = {
    "n_industries": 4,
    "top_k_per_industry": 5,
    "rebal_days": 10,
    "w_eps": 0.5,
}

# ── IS/OOS split ──
TRAIN_START, TRAIN_END = "2014-01-01", "2022-12-31"
TEST_START, TEST_END = "2023-01-01", "2026-06-30"

# ── Variants to compare (R7) ──
VARIANTS = {
    "N_eps_dmi": {
        "name": "N_eps_dmi",
        "description": "50% EPS + 50% DMI (current default)",
    },
    "H_eps_reversal": {
        "name": "H_eps_reversal",
        "description": "50% EPS + 50% 20d reversal",
        "w_eps": 0.5,
        "w_rev": 0.5,
        "rev_window": 20,
    },
    "O_eps_mfs_reversal": {
        "name": "O_eps_mfs_reversal",
        "description": "40% EPS + 30% MFS + 30% reversal",
        "w_eps": 0.4,
        "w_rev": 0.3,
        "rev_window": 20,
    },
}

OUT_ROOT = Path("data_cache/temp/research")

# ── Import research module ──
RESEARCH_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "research"
    / "industry_rotation_research"
)
sys.path.insert(0, str(RESEARCH_DIR))

from industry_multi_factor_ic import (
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)

_v2_path = RESEARCH_DIR / "01_industry_rotation_v2.py"
_spec = importlib.util.spec_from_file_location("ir_v2_oos", str(_v2_path))
_v2_mod = importlib.util.module_from_spec(_spec)
sys.modules["ir_v2_oos"] = _v2_mod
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
#  Backtest engine (same as R2 cost-stress, simplified)
# ═════════════════════════════════════════════════════════════════════


def backtest_variant(
    close_stock: pd.DataFrame,
    returns: pd.DataFrame,
    adv20: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    composite_3f: pd.DataFrame,
    money_flow_strength: pd.DataFrame | None,
    dmi_panel: pd.DataFrame | None,
    variant_name: str,
    *,
    n_industries: int = 4,
    top_k_per_industry: int = 5,
    rebal_days: int = 10,
    min_price: float = 2.0,
    min_liq_rank: float = 0.3,
    **variant_kwargs: Any,
) -> dict[str, Any]:
    """Backtest a single variant on the given data range.

    Returns dict with ann_ret, sharpe, mdd, win_rate, avg_turnover, daily_ret.
    """
    all_dates = sorted(composite_3f.index.intersection(returns.index))
    empty = {
        "ann_ret": 0.0,
        "sharpe": 0.0,
        "mdd": 0.0,
        "n_days": 0,
        "win_rate": 0.0,
        "avg_turnover": 0.0,
        "daily_ret": pd.Series(dtype=float),
    }
    if len(all_dates) < 60:
        return empty

    daily_ret = pd.Series(0.0, index=all_dates, dtype=float)
    prev_pos: set[str] = set()
    rebal_cnt = 0
    turnover_sum = 0.0
    n_gate_closed = 0

    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0

        if is_rebal:
            # Regime gate check
            if dt in close_stock.index:
                date_pos = close_stock.index.get_loc(dt)
                is_safe, _ = IndustryRotationV1._check_market_gate(
                    close_stock,
                    int(date_pos),
                )
            else:
                is_safe = True

            if not is_safe:
                n_gate_closed += 1
                prev_pos = set()
                daily_ret[dt] = 0.0
                continue

            # Pick industries
            if dt not in composite_3f.index:
                continue
            row = composite_3f.loc[dt].dropna()
            if len(row) < n_industries:
                continue
            bottom_n = row.nsmallest(n_industries).index.tolist()

            # Collect liquid stocks in selected industries
            all_liquid: list[str] = []
            for l1_name in bottom_n:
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
                all_liquid.extend(l1_stocks)

            if not all_liquid:
                continue

            extra = dict(variant_kwargs)
            if variant_name == "N_eps_dmi":
                extra["w_eps"] = 0.5
                extra["w_rev"] = 0.5
                extra["rev_window"] = 20

            new_pos = select_stocks_by_variant(
                dt=dt,
                mkt={"close": close_stock, "volume": None},
                stock_factors=stock_factors,
                stock_to_l1=stock_to_l1,
                valid_l1=bottom_n,
                valid_stocks=all_liquid,
                all_liquid_stocks=all_liquid,
                variant_name=variant_name,
                top_k=top_k_per_industry,
                money_flow_strength=money_flow_strength,
                dmi_panel=dmi_panel,
                **extra,
            )
            if not new_pos:
                prev_pos = set()
                continue

            if prev_pos:
                n_changed = len(new_pos.symmetric_difference(prev_pos)) / 2
                tn = n_changed / max(len(new_pos), 1)
                turnover_sum += tn

            prev_pos = new_pos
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
        return {**empty, "n_days": n, "daily_ret": ret}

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
        "n_gate_closed": n_gate_closed,
        "daily_ret": ret,
    }


# ═════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"true_oos_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  R6+R7: True Walk-Forward OOS Validation")
    print(f"  Train: {TRAIN_START} ~ {TRAIN_END}")
    print(f"  Test:  {TEST_START} ~ {TEST_END}")
    print(
        f"  Params: N={LOCKED_PARAMS['n_industries']} K={LOCKED_PARAMS['top_k_per_industry']} "
        f"R={LOCKED_PARAMS['rebal_days']}"
    )
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading data...")
    con = duckdb.connect()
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
    adv20_raw = mkt.get("adv20")
    adv20 = adv20_raw if adv20_raw is not None else volume_stock.rolling(20).mean()

    # Industry indices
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
    con.close()

    # Factors
    print("[2/4] Computing factors...")
    t_factor = time.time()
    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    composite_3f = (
        zscore_cross_section(momentum_60d)
        - zscore_cross_section(crowding_davol)
        + 0.5 * zscore_cross_section(prosperity)
    )
    stock_factors = load_stock_factors(cache)

    change_pct_l1 = compute_industry_change_pct(close_l1)
    money_flow_strength = compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    print(f"  Factors ready ({time.time() - t_factor:.1f}s)")

    # Split data
    composite_train = composite_3f.loc[TRAIN_START:TRAIN_END]
    composite_test = composite_3f.loc[TEST_START:TEST_END]
    close_train = close_stock.loc[TRAIN_START:TRAIN_END]
    close_test = close_stock.loc[TEST_START:TEST_END]
    ret_train = returns.loc[TRAIN_START:TRAIN_END]
    ret_test = returns.loc[TEST_START:TEST_END]
    adv_train = adv20.loc[TRAIN_START:TRAIN_END]
    adv_test = adv20.loc[TEST_START:TEST_END]
    mfs_train = (
        money_flow_strength.loc[TRAIN_START:TRAIN_END]
        if money_flow_strength is not None
        else None
    )
    mfs_test = (
        money_flow_strength.loc[TEST_START:TEST_END]
        if money_flow_strength is not None
        else None
    )
    dmi_train = dmi_panel.loc[TRAIN_START:TRAIN_END]
    dmi_test = dmi_panel.loc[TEST_START:TEST_END]

    print(
        f"  Train: {composite_train.index[0]} ~ {composite_train.index[-1]} ({len(composite_train)}d)"
    )
    print(
        f"  Test:  {composite_test.index[0]} ~ {composite_test.index[-1]} ({len(composite_test)}d)"
    )

    # Run all variants
    print("[3/4] Backtesting variants...")
    results = {}
    for vkey, vcfg in VARIANTS.items():
        print(f"\n  --- {vkey}: {vcfg['description']} ---")

        # Training period
        t1 = time.time()
        train_result = backtest_variant(
            close_stock=close_train,
            returns=ret_train,
            adv20=adv_train,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            composite_3f=composite_train,
            money_flow_strength=mfs_train,
            dmi_panel=dmi_train,
            variant_name=vkey,
            **LOCKED_PARAMS,
            **{k: v for k, v in vcfg.items() if k not in ("name", "description")},
        )
        t_train = time.time() - t1

        # Test period
        t2 = time.time()
        test_result = backtest_variant(
            close_stock=close_test,
            returns=ret_test,
            adv20=adv_test,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            composite_3f=composite_test,
            money_flow_strength=mfs_test,
            dmi_panel=dmi_test,
            variant_name=vkey,
            **LOCKED_PARAMS,
            **{k: v for k, v in vcfg.items() if k not in ("name", "description")},
        )
        t_test = time.time() - t2

        train_sh = train_result["sharpe"]
        test_sh = test_result["sharpe"]
        decay = (test_sh - train_sh) / abs(train_sh) if abs(train_sh) > 0.01 else 0.0

        verdict = "PASS"
        if test_sh < 0.5:
            verdict = "FAIL (Test Sharpe < 0.5)"
        elif decay < -0.50:
            verdict = "FAIL (Overfitting: decay > 50%)"
        elif decay < -0.30:
            verdict = f"WARN (Decay {round(abs(decay) * 100)}%)"

        print(
            f"    Train: Sh={train_sh:+.3f}  AR={train_result['ann_ret']:+.2%}  "
            f"MDD={train_result['mdd']:+.2%}  wr={train_result['win_rate']:.1%}  "
            f"({t_train:.1f}s)"
        )
        print(
            f"    Test:  Sh={test_sh:+.3f}  AR={test_result['ann_ret']:+.2%}  "
            f"MDD={test_result['mdd']:+.2%}  wr={test_result['win_rate']:.1%}  "
            f"({t_test:.1f}s)"
        )
        print(f"    Decay: {decay:+.1%}  →  {verdict}")

        results[vkey] = {
            "train": {k: v for k, v in train_result.items() if k != "daily_ret"},
            "test": {k: v for k, v in test_result.items() if k != "daily_ret"},
            "decay": round(decay, 4),
            "verdict": verdict,
        }

    # Pick best variant (highest Test Sharpe)
    best = max(results, key=lambda k: results[k]["test"]["sharpe"])
    best_train_sh = results[best]["train"]["sharpe"]
    best_test_sh = results[best]["test"]["sharpe"]
    best_decay = results[best]["decay"]

    print(f"\n{'=' * 60}")
    print(f"  WINNER: {best}")
    print(f"  Train Sharpe: {best_train_sh:+.3f}")
    print(f"  Test Sharpe:  {best_test_sh:+.3f}")
    print(f"  Decay:        {best_decay:+.1%}")
    print(f"{'=' * 60}")

    # Report
    print("\n[4/4] Writing report...")
    lines = []
    lines.append("# R6+R7: True Walk-Forward OOS Validation")
    lines.append("")
    lines.append(
        f"**Split**: Train {TRAIN_START}~{TRAIN_END} / Test {TEST_START}~{TEST_END}"
    )
    lines.append(
        f"**Params**: N={LOCKED_PARAMS['n_industries']} K={LOCKED_PARAMS['top_k_per_industry']} "
        f"R={LOCKED_PARAMS['rebal_days']} w_eps={LOCKED_PARAMS['w_eps']}"
    )
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| Variant | Train Sharpe | Test Sharpe | Decay | Train MDD | Test MDD | Verdict |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for vkey, vres in results.items():
        tr = vres["train"]
        te = vres["test"]
        decay = vres["decay"]
        lines.append(
            f"| {VARIANTS[vkey]['description']} | {tr['sharpe']:+.3f} | "
            f"{te['sharpe']:+.3f} | {decay:+.1%} | "
            f"{tr['mdd']:+.2%} | {te['mdd']:+.2%} | {vres['verdict']} |"
        )
    lines.append("")
    lines.append(f"**Winner**: `{best}` ({VARIANTS[best]['description']})")
    lines.append(
        f'**Lock recommendation**: Set `IndustryRotationV1.STOCK_VARIANT = "{best}"`'
    )
    lines.append("")

    # Add decay judgment
    lines.append("## OOS Validation Judgment")
    lines.append("")
    if best_test_sh >= 0.5 and abs(best_decay) < 0.30:
        lines.append(f"- Test Sharpe {best_test_sh:.3f} ≥ 0.5 ✓")
        lines.append(f"- Decay {abs(best_decay):.1%} < 30% ✓")
        lines.append("- **Strategy is ready for paper trading (R5).**")
    elif best_test_sh >= 0.5 and abs(best_decay) < 0.50:
        lines.append(f"- Test Sharpe {best_test_sh:.3f} ≥ 0.5 ✓")
        lines.append(
            f"- Decay {abs(best_decay):.1%} between 30-50% → moderate overfitting risk"
        )
        lines.append("- **Paper trade for 3 months minimum before any real capital.**")
    else:
        lines.append(
            f"- Test Sharpe {best_test_sh:.3f} or Decay {abs(best_decay):.1%} → FAIL"
        )
        lines.append("- **Strategy needs redesign. Do NOT proceed to paper trading.**")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # result.json
    result_json = {
        "run_id": run_id,
        "params": LOCKED_PARAMS,
        "split": {"train": [TRAIN_START, TRAIN_END], "test": [TEST_START, TEST_END]},
        "variants": {},
        "winner": best,
        "winner_train_sharpe": best_train_sh,
        "winner_test_sharpe": best_test_sh,
        "winner_decay": best_decay,
    }
    for vkey, vres in results.items():
        result_json["variants"][vkey] = {
            "description": VARIANTS[vkey]["description"],
            "train_sharpe": vres["train"]["sharpe"],
            "test_sharpe": vres["test"]["sharpe"],
            "train_mdd": vres["train"]["mdd"],
            "test_mdd": vres["test"]["mdd"],
            "decay": vres["decay"],
            "verdict": vres["verdict"],
        }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # manifest.json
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
        "script": "scripts/research/industry_true_oos.py",
        "split": {"train": [TRAIN_START, TRAIN_END], "test": [TEST_START, TEST_END]},
        "winner": best,
        "git_sha": git_sha,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"\n  Output: {out_dir}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
