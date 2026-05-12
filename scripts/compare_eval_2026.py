"""
compare_eval_2026.py — 对比 eval_2026.py 和 analysis_v2.evaluation 的评估结果

验证迁移一致性：用同一份数据，分别跑两套评估逻辑，逐字段对比。

用法:
    uv run python scripts/compare_eval_2026.py [--limit N] [--factor FACTOR]
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── data paths ──────────────────────────────────────────────────────────────────

FACTOR_BASE = PROJECT / "data_cache" / "factors" / "2026"
START_DATE = "2026-01-05"
END_DATE = "2026-04-30"

META_COLS = {
    "date", "symbol", "close", "open", "high", "low", "volume", "amount",
    "__fragment_index", "__batch_index", "__last_in_fragment", "__filename",
}


def load_factors() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """同 eval_2026.py 的数据加载逻辑"""
    parquet_files = sorted(FACTOR_BASE.glob("*/factors.parquet"))
    records = []
    for fp in parquet_files:
        date_str = fp.parent.name
        if date_str < START_DATE or date_str > END_DATE:
            continue
        try:
            df = pd.read_parquet(fp)
            if "close" in df.columns:
                records.append(df)
        except Exception:
            continue

    all_data = pd.concat(records, ignore_index=True)
    all_data["date"] = pd.to_datetime(all_data["date"])

    close_panel = (
        all_data[["date", "symbol", "close"]].copy()
        .pivot_table(index="date", columns="symbol", values="close", aggfunc="first")
    )
    close_panel.index = pd.to_datetime(close_panel.index)
    close_panel = close_panel.sort_index().sort_index(axis=1)

    factor_names = sorted(set(all_data.columns) - META_COLS)
    logger.info("Loaded %d factors, close panel: %s", len(factor_names), close_panel.shape)
    return all_data, close_panel, factor_names


def build_panels(
    all_data: pd.DataFrame, factor_names: list[str]
) -> dict[str, pd.DataFrame]:
    """为每个因子构建 date x symbol 面板"""
    panels = {}
    for fname in factor_names:
        try:
            pivoted = all_data.pivot_table(
                index="date", columns="symbol", values=fname, aggfunc="first"
            )
            pivoted.index = pd.to_datetime(pivoted.index)
            pivoted = pivoted.sort_index().sort_index(axis=1)
            panels[fname] = pivoted
        except Exception:
            continue
    return panels


def evaluate_old(
    fname: str, fp: pd.DataFrame, close_panel: pd.DataFrame
) -> dict | None:
    """同 eval_2026.py scripts/eval_2026.py 的 evaluate_single (非debug版)"""
    from analysis_v2.core.ic_core import cross_sectional_ic, ic_decay, ic_half_life
    from scipy import stats as sp_stats

    try:
        # align
        common_stocks = fp.columns.intersection(close_panel.columns)
        if len(common_stocks) == 0:
            return None
        fp_a = fp.copy()
        cp_a = close_panel.copy()
        fp_a.index = pd.to_datetime(fp_a.index)
        cp_a.index = pd.to_datetime(cp_a.index)
        common_dates = fp_a.index.intersection(cp_a.index)
        if len(common_dates) < 15:
            return None
        fp_a = fp_a.loc[common_dates, common_stocks]
        cp_a = cp_a.loc[common_dates, common_stocks]
        fp_a = fp_a.dropna(how="all", axis=0)
        if fp_a.empty:
            return None
        fp_a = fp_a.dropna(how="all", axis=1)
        if fp_a.empty:
            return None

        returns = cp_a.pct_change(fill_method=None).shift(-1)
        returns = returns.dropna(how="all")
        rank_ic = cross_sectional_ic(fp_a, returns)
        valid_ic = rank_ic.dropna()
        if len(valid_ic) < 5:
            return None

        ic_mean = float(valid_ic.mean())
        ic_std = float(valid_ic.std())
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_pos_ratio = float((valid_ic > 0).mean())
        ic_decay_val = float(ic_decay(valid_ic))
        ic_half_life_val = float(ic_half_life(valid_ic))
        t_stat, p_val = sp_stats.ttest_1samp(valid_ic, 0)

        # Group returns
        quantiles = 5
        common_group_dates = fp_a.index.intersection(returns.index)
        n_group_dates = len(common_group_dates)
        q_returns = np.full((n_group_dates, quantiles), np.nan)
        for idx, date in enumerate(common_group_dates):
            fv = fp_a.loc[date].dropna()
            rv = returns.loc[date].reindex(fv.index).dropna()
            common = fv.index.intersection(rv.index)
            fv = fv[common]
            rv = rv[common]
            if len(fv) < quantiles:
                continue
            pct = fv.rank(pct=True)
            q = (pct * quantiles).clip(0, quantiles - 1e-10).astype(int)
            for j in range(quantiles):
                mask = q == j
                if mask.sum() > 0:
                    q_returns[idx, j] = rv[mask].mean()

        mean_returns = np.nanmean(q_returns, axis=0)
        if len(mean_returns) < quantiles or np.any(np.isnan(mean_returns)):
            return None

        q1_ret = float(mean_returns[0])
        q5_ret = float(mean_returns[-1])
        spread_ret = q5_ret - q1_ret
        ann_spread = spread_ret * np.sqrt(252)

        # Monotonicity
        diffs = np.diff(mean_returns)
        monotonicity = float(np.mean(diffs > 0))

        # Rolling IC
        roll_ic_vals = []
        window = min(60, len(valid_ic))
        for i in range(window, len(valid_ic) + 1):
            roll_ic_vals.append(valid_ic.iloc[i - window : i].mean())
        roll_ic_mean = float(np.mean(roll_ic_vals)) if roll_ic_vals else 0.0
        roll_ic_std = float(np.std(roll_ic_vals)) if roll_ic_vals else 0.0

        # Turnover
        prev_q5 = None
        turnovers = []
        for date in common_group_dates:
            fv = fp_a.loc[date].dropna()
            if len(fv) < quantiles:
                continue
            pct = fv.rank(pct=True)
            q = (pct * quantiles).clip(0, quantiles - 1e-10).astype(int)
            cur_top = set(fv.index[q == (quantiles - 1)])
            if prev_q5 is not None and len(prev_q5) > 0 and len(cur_top) > 0:
                overlap = len(cur_top & prev_q5) / len(prev_q5)
                turnovers.append(1 - overlap)
            prev_q5 = cur_top
        turnover = float(np.mean(turnovers)) if turnovers else 0.0

        # Coverage
        coverage = float(fp_a.notna().sum().sum() / fp_a.size)

        # Score
        score = 0.0
        score += min(25, max(0, ic_mean * 500))
        score += min(25, max(0, ic_ir * 25))
        score += min(25, max(0, ann_spread * 200))
        score += min(25, max(0, monotonicity * 25))
        grade = "A" if score >= 80 else "B" if score >= 60 else "C" if score >= 40 else "D"

        return {
            "factor": fname,
            "n_dates": len(fp_a),
            "n_stocks_avg": int(fp_a.notna().sum(axis=1).mean()),
            "ic_mean": round(ic_mean, 6),
            "ic_std": round(ic_std, 6),
            "ic_ir": round(ic_ir, 4),
            "ic_pos_ratio": round(ic_pos_ratio, 4),
            "ic_pvalue": round(float(p_val), 4),
            "ic_half_life": round(ic_half_life_val, 2),
            "ic_decay": round(ic_decay_val, 4),
            "q1_ret": round(q1_ret, 6),
            "q5_ret": round(q5_ret, 6),
            "spread_ret": round(spread_ret, 6),
            "ann_spread": round(ann_spread, 4),
            "monotonicity": round(monotonicity, 4),
            "roll_ic_mean": round(roll_ic_mean, 6),
            "roll_ic_std": round(roll_ic_std, 6),
            "turnover": round(turnover, 4),
            "coverage": round(coverage, 4),
            "total_score": round(score, 2),
            "grade": grade,
        }
    except Exception as e:
        logger.warning("old_eval(%s) failed: %s", fname, e)
        return None


def evaluate_new(
    fname: str, fp: pd.DataFrame, close_panel: pd.DataFrame
) -> dict | None:
    """用 analysis_v2.evaluation.Evaluator 评估"""
    try:
        from analysis_v2.evaluation import Evaluator
        from analysis_v2.evaluation.data import build_returns_panel

        evaluator = Evaluator()
        result = evaluator.evaluate(fp, close_panel, factor_name=fname, periods=[1])
        if result.quality_gate is None:
            return None

        ic = result.quality_gate.ic_analysis
        grp = result.quality_gate.group_analysis
        stb = result.quality_gate.stability_analysis
        cap = result.quality_gate.capacity_analysis

        return {
            "factor": fname,
            "n_dates": len(fp),
            "n_stocks_avg": int(fp.notna().sum(axis=1).mean()),
            "ic_mean": round(float(ic.ic_mean), 6),
            "ic_std": round(float(ic.ic_std), 6),
            "ic_ir": round(float(ic.ic_ir), 4),
            "ic_pos_ratio": round(float(ic.ic_positive_ratio), 4),
            "ic_pvalue": round(float(ic.ic_significance), 4),
            "ic_half_life": round(float(ic.ic_half_life), 2),
            "ic_decay": round(float(ic.ic_decay), 4),
            "q1_ret": round(float(grp.q1_return), 6),
            "q5_ret": round(float(grp.q5_return), 6),
            "spread_ret": round(float(grp.spread_return), 6),
            "ann_spread": round(float(grp.annualized_spread), 4),
            "monotonicity": round(float(grp.monotonicity), 4),
            "roll_ic_mean": round(float(stb.rolling_ic_mean), 6),
            "roll_ic_std": round(float(stb.rolling_ic_std), 6),
            "turnover": round(float(stb.turnover_ratio), 4),
            "coverage": round(float(cap.coverage_ratio), 4),
        }
    except Exception as e:
        logger.warning("new_eval(%s) failed: %s", fname, e)
        return None


def compare_factor_results(old: dict, new: dict) -> dict:
    """对比两个版本的因子评估结果"""
    # 需要对比的字段及容差
    numeric_fields = [
        ("ic_mean", 1e-6),
        ("ic_std", 1e-6),
        ("ic_ir", 1e-4),
        ("ic_pos_ratio", 1e-4),
        ("ic_pvalue", 1e-4),
        ("ic_half_life", 1e-2),
        ("ic_decay", 1e-4),
        ("q1_ret", 1e-4),
        ("q5_ret", 1e-4),
        ("spread_ret", 1e-4),
        ("ann_spread", 1e-2),
        ("monotonicity", 1e-4),
        ("roll_ic_mean", 1e-4),
        ("roll_ic_std", 1e-4),
        ("turnover", 1e-4),
        ("coverage", 1e-4),
    ]

    diffs: dict[str, dict] = {}
    for field, tol in numeric_fields:
        ov = old.get(field, None)
        nv = new.get(field, None)
        if ov is None and nv is None:
            continue
        if ov is None or nv is None:
            diffs[field] = {"old": ov, "new": nv, "diff": None, "within_tol": False}
            continue
        diff = abs(ov - nv)
        within = diff <= tol
        if not within:
            diffs[field] = {
                "old": ov,
                "new": nv,
                "diff": diff,
                "within_tol": within,
                "tol": tol,
            }

    return {
        "factor": old.get("factor", new.get("factor")),
        "total_diffs": len(diffs),
        "diff_fields": diffs,
        "old": old,
        "new": new,
    }


def main():
    TEST_FACTORS = [
        "ma_5",
        "ma_10",
        "rsi_14",
        "boll_upper",
        "volume_zscore_20",
        "macd_dif",
        "atr_14",
        "kdj_k",
    ]

    logger.info("Loading data...")
    all_data, close_panel, factor_names = load_factors()
    logger.info("Building factor panels...")
    panels = build_panels(all_data, factor_names)

    available = [f for f in TEST_FACTORS if f in panels]
    if not available:
        available = factor_names[:5]
        logger.info("Falling back to first 5 available factors")

    logger.info("Testing %d factors: %s", len(available), available)

    results_rows = []
    for fname in available:
        fp = panels[fname]
        old_r = evaluate_old(fname, fp, close_panel)
        new_r = evaluate_new(fname, fp, close_panel)

        if old_r is None or new_r is None:
            logger.warning(
                "  %s: old=%s new=%s — skipping", fname, "OK" if old_r else "FAIL", "OK" if new_r else "FAIL"
            )
            continue

        comp = compare_factor_results(old_r, new_r)
        results_rows.append(comp)

    # ── 打印报告 ────────────────────────────────────────────────
    print("\n" + "=" * 100)
    print(f"Comparison Report: eval_2026.py vs evaluation.Evaluator")
    print(f"Factors tested: {len(results_rows)}")
    print("=" * 100)

    all_ic_ok = True
    all_ok_count = 0

    for comp in results_rows:
        nd = comp["total_diffs"]
        if nd == 0:
            all_ok_count += 1

        print(f"\n{comp['factor']}: {nd} field(s) differ" if nd > 0 else f"\n{comp['factor']}: ✅ ALL MATCH")
        if nd > 0:
            for fname, fd in comp["diff_fields"].items():
                print(f"  {fname}: old={fd['old']}, new={fd['new']}, diff={fd['diff']:.6f} (tol={fd['tol']})")

    print("\n" + "=" * 100)
    print(f"Summary: {all_ok_count}/{len(results_rows)} fully match within tolerance")

    # 核心 IC 指标单独汇总
    print("\n--- IC Core Metrics ---")
    print(f"{'Factor':<25} {'ic_mean(old)':<15} {'ic_mean(new)':<15} {'ic_ir(old)':<15} {'ic_ir(new)':<15}")
    print("-" * 85)
    for comp in results_rows:
        o = comp["old"]
        n = comp["new"]
        print(f"{o['factor']:<25} {o['ic_mean']:<15} {n['ic_mean']:<15} {o['ic_ir']:<15} {n['ic_ir']:<15}")

    # Save full report
    out_dir = PROJECT / "data_cache" / "temp" / "evaluation_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compare_eval_report.txt"
    with open(out_path, "w") as f:
        f.write("Comparison Report\n")
        f.write(f"{'Factor':<25} {'field':<20} {'old':<15} {'new':<15} {'diff':<15} {'tol':<15} {'match':<8}\n")
        f.write("=" * 113 + "\n")
        for comp in results_rows:
            o = comp["old"]
            n = comp["new"]
            if comp["diff_fields"]:
                for fname, fd in comp["diff_fields"].items():
                    f.write(
                        f"{o['factor']:<25} {fname:<20} {fd['old']:<15} {fd['new']:<15} "
                        f"{fd['diff']:<15.6f} {fd['tol']:<15} {'NO':<8}\n"
                    )
            else:
                f.write(f"{o['factor']:<25} {'<all>':<20} {'':<15} {'':<15} {'':<15} {'':<15} {'YES':<8}\n")
    logger.info("Report saved to %s", out_path)


if __name__ == "__main__":
    main()
