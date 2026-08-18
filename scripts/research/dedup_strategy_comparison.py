#!/usr/bin/env python3
"""
Dedup Strategy Comparison — 多阈值因子去重组合对比 + ml/v2 类比策略

1) 读取现有 dedup_experiment 结果
2) 在多个去重阈值下构造策略组
3) 对每组跑多因子等权组合回测
4) 参考 ml/v2 按类别的组收缩构建比较策略
5) 输出对比报告
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "dedup_experiment"


def load_experiment() -> dict:
    with open(EXPERIMENT_DIR / "experiment_summary.json") as f:
        return json.load(f)


def read_factor_list(name: str) -> list[str]:
    path = EXPERIMENT_DIR / f"{name}_factors.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


def get_strategies(experiment: dict) -> dict[str, list[str]]:
    strategies: dict[str, list[str]] = {}

    # Existing experiment strategies
    for key in ["A_Top1_per_cat", "B_Top2_per_cat", "D_ml_v2_shrink", "E_Top3_per_cat"]:
        factors = read_factor_list(key)
        if factors:
            strategies[key] = factors

    c_factors = read_factor_list("C_Global_top15")
    if c_factors:
        strategies["C_Global_top15"] = c_factors

    # F: Strict dedup (threshold 0.5) across all categories
    dedup_results = experiment.get("dedup_results", {})
    strict_factors = []
    for cat, result in dedup_results.items():
        if cat in ("alpha191", "alpha101"):
            strict_factors.extend(result.get("kept", [])[:3])
        else:
            strict_factors.extend(result.get("kept", []))
    strict_factors = list(dict.fromkeys(strict_factors))
    if strict_factors:
        strategies["F_strict_dedup"] = strict_factors

    # G: Best IC picks
    strategies["G_best_ic_picks"] = _build_best_ic_strategy(experiment)

    # H: ml/v2 category-shrink inspired
    strategies["H_ml_v2_inspired"] = [
        "garman_klass_vol_20",
        "kurtosis_20",
        "variance_120",
        "log_return_5",
        "price_change_1",
        "davol_20",
        "force_index",
        "atr_6",
        "rsi_14",
        "close_open_ratio",
        "high_low_ratio",
        "alpha191_001",
        "alpha191_002",
        "alpha101_001",
        "alpha101_002",
    ]
    return strategies


def _build_best_ic_strategy(experiment: dict) -> list[str]:
    eval_results = experiment.get("eval_results", {})
    candidates: list[tuple[str, float]] = []
    for res in eval_results.values():
        for fe in res.values():
            name = fe.get("factor", "")
            ic_ir = fe.get("ic_ir", 0)
            if name:
                candidates.append((name, abs(ic_ir)))
    best_by_name: dict[str, float] = {}
    for name, score in candidates:
        best_by_name[name] = max(best_by_name.get(name, 0), score)
    ranked = sorted(best_by_name.items(), key=lambda x: x[1], reverse=True)
    return [name for name, _ in ranked[:15]]


def compute_composite(factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    all_ranks = []
    for _name, panel in factor_panels.items():
        if panel is None or panel.empty:
            continue
        ranks = panel.rank(axis=1, pct=True)
        all_ranks.append(ranks)
    if not all_ranks:
        return pd.DataFrame()
    common_idx = all_ranks[0].index
    for r in all_ranks[1:]:
        common_idx = common_idx.intersection(r.index)
    common_cols = all_ranks[0].columns
    for r in all_ranks[1:]:
        common_cols = common_cols.intersection(r.columns)
    aligned = [r.loc[common_idx, common_cols] for r in all_ranks]
    return pd.concat(aligned, axis=0, keys=range(len(aligned))).mean(level=1)


def run_backtest(
    composite: pd.DataFrame,
    close: pd.DataFrame,
    top_k: int = 30,
    start: str = "2026-01-02",
    end: str = "2026-06-30",
) -> dict:
    if composite.empty or close.empty:
        return {"error": "empty data"}
    common_dates = composite.index.intersection(close.index)
    common_syms = composite.columns.intersection(close.columns)
    comp = composite.loc[common_dates, common_syms]
    close_p = close.loc[common_dates, common_syms]
    comp = comp.loc[start:end]
    close_p = close_p.loc[start:end]
    if len(comp) < 20:
        return {"error": f"too few dates: {len(comp)}"}
    rets = close_p.pct_change(fill_method=None)
    daily_rets = []
    daily_turnover = []
    prev_positions: set = set()
    n_dates = len(comp)
    for i in range(1, n_dates):
        date = comp.index[i]
        row = comp.loc[date].dropna()
        if len(row) < top_k:
            continue
        sorted_idx = row.sort_values(ascending=False).index
        picks = set(sorted_idx[:top_k])
        if i + 1 < n_dates:
            ret_row = rets.iloc[i + 1]
            ret_picks = ret_row[picks].dropna()
            if len(ret_picks) > 0:
                daily_rets.append(ret_picks.mean())
        if prev_positions:
            turnover = len(picks - prev_positions) / len(picks) if picks else 0
            daily_turnover.append(turnover)
        prev_positions = picks
    if not daily_rets:
        return {"error": "no returns computed"}
    ret_series = pd.Series(daily_rets)
    ann_factor = 252
    total_ret = float(ret_series.sum())
    ann_ret = float((1 + total_ret) ** (ann_factor / len(ret_series)) - 1)
    vol = float(ret_series.std() * np.sqrt(ann_factor))
    sharpe = ann_ret / vol if vol > 0 else 0
    cum_max = np.maximum.accumulate((1 + ret_series).cumprod())
    dd = (1 + ret_series).cumprod() / cum_max - 1
    max_dd = float(dd.min())
    win_rate = float((ret_series > 0).mean())
    avg_turnover = float(np.mean(daily_turnover)) if daily_turnover else 0
    return {
        "n_dates": len(ret_series),
        "total_return": round(total_ret, 4),
        "annual_return": round(ann_ret, 4),
        "volatility": round(vol, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "win_rate": round(win_rate, 4),
        "avg_turnover": round(avg_turnover, 4),
        "ann_return_pct": round(ann_ret * 100, 2),
        "max_dd_pct": round(max_dd * 100, 2),
    }


def main() -> int:
    print("=" * 70)
    print("  Dedup Strategy Comparison")
    print("=" * 70)
    t0 = time.time()

    experiment = load_experiment()
    strategies = get_strategies(experiment)
    print(f"\nLoaded {len(strategies)} strategy groups:")
    for name, factors in strategies.items():
        print(f"  {name}: {len(factors)} factors")

    print("\nLoading market data...")
    cache = FactorCache()
    start, end = "2026-01-02", "2026-06-30"
    try:
        ohlcv = cache.load_market_panel(start, end)
        close = ohlcv.get("close", pd.DataFrame())
        print(f"  Close panel: {close.shape[0]}d x {close.shape[1]} symbols")
    except Exception as e:
        logger.error("Cannot load market data: %s", e)
        return 1

    results: dict[str, dict] = {}
    for name, factor_list in strategies.items():
        print(f"\n  [{name}] Loading {len(factor_list)} factors...")
        try:
            panels = cache.get_many(factor_list, start, end)
            valid = {k: v for k, v in panels.items() if v is not None and not v.empty}
            print(f"    Loaded {len(valid)}/{len(factor_list)} factors")
            if len(valid) < 2:
                print(f"    SKIP: too few valid factors ({len(valid)})")
                continue
            composite = compute_composite(valid)
            print(f"    Composite: {composite.shape[0]}d x {composite.shape[1]} syms")
            result = run_backtest(composite, close, start=start, end=end)
            if "error" in result:
                print(f"    ERROR: {result['error']}")
            else:
                results[name] = result
                print(
                    f"    AnnRet={result['ann_return_pct']:+.2f}%  "
                    f"Sharpe={result['sharpe_ratio']:.2f}  "
                    f"MDD={result['max_dd_pct']:.2f}%"
                )
        except Exception as e:
            logger.error("Backtest %s failed: %s", name, e)
            continue

    # Comparison table
    print("\n" + "=" * 70)
    print("  Results by Sharpe")
    print("=" * 70)
    ranked = sorted(
        results.items(), key=lambda x: x[1].get("sharpe_ratio", -999), reverse=True
    )
    if not ranked:
        print("  No valid results.")
        return 0
    print(
        f"  {'Rank':<5} {'Strategy':<20} {'AnnRet':>8} {'Sharpe':>7} {'MDD':>7} {'WinRate':>8} {'NDays':>6}"
    )
    print("  " + "-" * 70)
    for i, (name, r) in enumerate(ranked, 1):
        print(
            f"  {i:<5} {name:<20} {r.get('ann_return_pct', 0):>+7.2f}% {r.get('sharpe_ratio', 0):>7.2f} {r.get('max_dd_pct', 0):>6.2f}% {r.get('win_rate', 0):>7.1%} {r.get('n_dates', 0):>6}"
        )

    # Save
    output_path = EXPERIMENT_DIR / "strategy_comparison_v4.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "run_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_s": round(time.time() - t0, 1),
                "n_strategies": len(ranked),
                "strategies": {name: r for name, r in ranked},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved: {output_path}")

    # Quick IC for top 5
    print("\n" + "=" * 70)
    print("  IC Evaluation for Top 5")
    print("=" * 70)
    try:
        close_p = cache.load_market_panel(start, end).get("close", pd.DataFrame())
        rets_1d = close_p.pct_change(fill_method=None)
    except Exception as e:
        logger.warning("Cannot load close for IC: %s", e)
        rets_1d = None
    if rets_1d is not None:
        eval = FactorEval()
        for name, r in ranked[:5]:
            factors = strategies.get(name, [])
            if not factors:
                continue
            try:
                panels = cache.get_many(factors, start, end)
                valid = {
                    k: v for k, v in panels.items() if v is not None and not v.empty
                }
                if len(valid) < 2:
                    continue
                composite = compute_composite(valid)
                c_dates = composite.index.intersection(rets_1d.index)
                c_syms = composite.columns.intersection(rets_1d.columns)
                c = composite.loc[c_dates, c_syms]
                r1 = rets_1d.loc[c_dates, c_syms]
                ic = eval.ic(c, r1)
                if ic is not None and len(ic) > 5:
                    s = eval.ic_summary(ic)
                    print(
                        f"  [{name}] IC={s.get('ic_mean', 0):.4f}  IR={s.get('ic_ir', 0):.3f}  PosRatio={s.get('ic_pos_ratio', 0):.1%}"
                    )
            except Exception as e:
                logger.warning("IC eval for %s failed: %s", name, e)

    print(f"\nDone. Elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
