"""pipeline — alpha_lab 主流程编排。"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import (
    TEMP_ALPHA_LAB_CHAMPIONS_DIR,
    TEMP_ALPHA_LAB_DIR,
)
from analysis_v2.ml.alpha_lab.config import AlphaLabConfig
from analysis_v2.ml.alpha_lab.data import (
    load_factor_panel,
)
from analysis_v2.ml.alpha_lab.evaluation.backtest_runner import run_backtest
from analysis_v2.ml.alpha_lab.grading.a_plus_grader import grade_a_plus
from analysis_v2.ml.alpha_lab.mining.complexity import count_expression_complexity
from analysis_v2.ml.alpha_lab.mining.multi_period_ga import run_multi_period_ga
from analysis_v2.ml.alpha_lab.registry import ALChampionRegistry

logger = logging.getLogger(__name__)


@dataclass
class AlphaLabResult:
    """alpha_lab run 的总体结果。"""

    run_id: str
    config: dict[str, Any]
    n_candidates_evaluated: int = 0
    n_after_dedup: int = 0
    n_registered: int = 0
    n_a_plus: int = 0
    a_plus_factors: list[dict[str, Any]] = field(default_factory=list)
    top_factors: list[dict[str, Any]] = field(default_factory=list)
    all_factor_scores: list[dict[str, Any]] = field(default_factory=list)
    backtest_results: list[dict[str, Any]] = field(default_factory=list)
    ga_summary: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    output_dir: Path | None = None
    elapsed_seconds: float = 0.0
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.output_dir is not None:
            d["output_dir"] = str(self.output_dir)
        return d


def _dedup_by_ic(
    factors: list[dict[str, Any]],
    ic_series_dict: dict[str, pd.Series],
    threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """基于 IC 时间序列相关性去重。"""
    if not factors or len(factors) <= 1:
        return list(factors)

    selected: list[dict[str, Any]] = []
    selected_series: list[pd.Series] = []
    for f in factors:
        expr = f.get("expression", "")
        if not expr or expr not in ic_series_dict:
            continue
        cur_ic = ic_series_dict[expr]
        is_dup = False
        for prev_ic in selected_series:
            common = cur_ic.index.intersection(prev_ic.index)
            if len(common) < 20:
                continue
            try:
                corr = float(cur_ic.loc[common].corr(prev_ic.loc[common]))
            except Exception:
                continue
            if abs(corr) > threshold:
                is_dup = True
                break
        if not is_dup:
            selected.append(f)
            selected_series.append(cur_ic)
    return selected


def _safe_compute_ic_series(
    expression: str,
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
) -> pd.Series | None:
    """GA 候选表达式的 IC 序列（仅在 alpha_lab 内部 dedup 用）。"""
    from analysis_v2.mining.genetic import GeneticMiner

    try:
        df = factor_panel.copy()
        df["returns"] = returns_panel["future_return_1d"]
        miner = GeneticMiner(
            base_factors=[c for c in factor_panel.columns if c not in {"future_return_1d", "returns"}],
            data=df,
            return_column="returns",
            population_size=2,
            n_generations=1,
            max_depth=4,
            eval_sample_ratio=0.1,
            seed=1,
        )

        from deap import base, creator  # type: ignore

        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)

        result = miner._compute_expr(expression)
        if result is None:
            return None
        from analysis_v2.core.ic_core import cross_sectional_ic

        factor_panel_w = result.unstack()
        returns_w = returns_panel["future_return_1d"].unstack()
        ic = cross_sectional_ic(factor_panel_w, returns_w)
        return ic.dropna()
    except Exception as e:
        logger.debug("Compute IC for %s failed: %s", expression[:50], e)
        return None


def _build_factor_wide(
    factor_panel: pd.DataFrame, returns_panel: pd.DataFrame, factor_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从 MultiIndex 面板构建单个因子的 wide (date × symbol) 面板。"""
    if factor_name in factor_panel.columns:
        f_w = factor_panel[factor_name].unstack(level=1)
    else:
        f_w = factor_panel.iloc[:, 0].unstack(level=1)
    r_w = returns_panel["future_return_1d"].unstack(level=1)
    f_w.index.name = "date"
    r_w.index.name = "date"
    f_w.columns.name = "symbol"
    r_w.columns.name = "symbol"
    common_dates = f_w.index.intersection(r_w.index)
    common_syms = f_w.columns.intersection(r_w.columns)
    return f_w.loc[common_dates, common_syms], r_w.loc[common_dates, common_syms]


def run(
    config: AlphaLabConfig | None = None,
    output_dir: Path | None = None,
) -> AlphaLabResult:
    """alpha_lab 主流程：数据加载 → GA 挖掘 → 评估 → A+ 评级 → 注册 → 回测 → 报告。"""
    import time

    cfg = config or AlphaLabConfig()
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    started_at = datetime.now(timezone.utc).isoformat()

    out_root = Path(output_dir) if output_dir else TEMP_ALPHA_LAB_DIR / f"run_{run_id}"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "logs").mkdir(exist_ok=True)

    result = AlphaLabResult(
        run_id=run_id,
        config=cfg.to_dict(),
        started_at=started_at,
        output_dir=out_root,
    )

    logger.info("=" * 80)
    logger.info("alpha_lab run started: %s", run_id)
    logger.info("Output dir: %s", out_root)
    logger.info("Years: %s, OOS year: %d", cfg.years, cfg.oos_year)
    logger.info("Criteria preset: %s", cfg.criteria_preset)
    logger.info("A+ thresholds: score>=%.0f |IR|>=%.1f AO>=%.0f HL>%.0f pools>=%d",
                cfg.a_plus.min_total_score, cfg.a_plus.min_ir_per_year,
                cfg.a_plus.min_anti_overfit_score, cfg.a_plus.min_ic_half_life,
                cfg.a_plus.min_pools_passed)
    logger.info("=" * 80)

    # ── Step 1: Load factor panel ─────────────────────────────────────
    logger.info("Step 1: Loading factor panel for years %s", cfg.years)
    try:
        full_fp, full_rp, full_cp = load_factor_panel(
            years=cfg.years,
            min_coverage=cfg.min_coverage,
            cache_to_parquet=cfg.cache_to_parquet,
        )
        logger.info("Loaded panel: %s, %d dates, %d symbols", full_fp.shape, full_fp.index.get_level_values(0).nunique(), full_fp.index.get_level_values(1).nunique())
    except Exception as e:
        logger.exception("Failed to load panel: %s", e)
        result.errors.append(f"panel_load: {e}")
        result.finished_at = datetime.now(timezone.utc).isoformat()
        result.elapsed_seconds = time.time() - t0
        return result

    # Optional: subsample to top N symbols by market_cap for speed
    if full_fp.shape[0] > 200_000 and "market_cap" in full_fp.columns:
        syms = full_fp.index.get_level_values(1).unique()
        cap_med = full_fp["market_cap"].groupby(level=1).median().reindex(syms).dropna()
        top_n = 800
        if len(cap_med) > top_n:
            top_syms = set(cap_med.sort_values(ascending=False).head(top_n).index)
            mask = full_fp.index.get_level_values(1).isin(top_syms)
            full_fp = full_fp.loc[mask]
            full_rp = full_rp.reindex(full_fp.index)
            if full_cp is not None:
                full_cp = full_cp.reindex(full_fp.index)
            logger.info("Subsampled to top %d symbols by market_cap", top_n)

    # ── Step 2: GA mining ─────────────────────────────────────────────
    logger.info("Step 2: Running multi-period GA mining")
    train_years = tuple(y for y in cfg.years if y <= max(cfg.train_years))
    train_mask = full_fp.index.get_level_values(0).year.isin(cfg.train_years)
    train_fp = full_fp.loc[train_mask]
    train_rp = full_rp.loc[train_mask]

    ga_result = run_multi_period_ga(
        factor_panel=train_fp,
        returns_panel=train_rp,
        base_factors=None,
        population_size=cfg.population_size,
        n_generations=cfg.n_generations,
        max_depth=cfg.max_depth,
        eval_sample_ratio=0.1,
        seed=cfg.seed,
        period_mode="year",
    )
    if ga_result.error:
        result.errors.append(f"ga: {ga_result.error}")
    result.ga_summary = {
        "period_names": ga_result.period_names,
        "n_generations_run": ga_result.n_generations_run,
        "early_stopped": ga_result.early_stopped,
        "n_best_factors": len(ga_result.best_factors),
        "panel_shapes": {k: list(v) for k, v in ga_result.panel_shapes.items()},
    }
    candidates = ga_result.best_factors[: cfg.top_k]
    if not candidates:
        result.errors.append("GA produced 0 candidates")
        result.finished_at = datetime.now(timezone.utc).isoformat()
        result.elapsed_seconds = time.time() - t0
        return result

    logger.info("GA produced %d candidates", len(candidates))

    # ── Step 3: IC dedup ──────────────────────────────────────────────
    logger.info("Step 3: IC correlation dedup (threshold=%.2f)", cfg.corr_threshold)
    ic_series_dict: dict[str, pd.Series] = {}
    for c in candidates:
        expr = c.get("expression", "")
        if not expr:
            continue
        ic_s = _safe_compute_ic_series(expr, full_fp, full_rp)
        if ic_s is not None and len(ic_s) > 20:
            ic_series_dict[expr] = ic_s
    deduped = _dedup_by_ic(candidates, ic_series_dict, threshold=cfg.corr_threshold)
    result.n_candidates_evaluated = len(candidates)
    result.n_after_dedup = len(deduped)
    logger.info("After dedup: %d / %d", len(deduped), len(candidates))

    # ── Step 4: A+ grading ────────────────────────────────────────────
    logger.info("Step 4: A+ grading for %d candidates", len(deduped))
    scores: list[Any] = []
    for i, c in enumerate(deduped):
        expr = c.get("expression", "")
        if not expr:
            continue
        name = f"al_candidate_{i + 1:03d}"
        complexity = count_expression_complexity(expr)
        try:
            score = grade_a_plus(
                name=name,
                expression=expr,
                factor_panel=full_fp,
                returns_panel=full_rp,
                complexity=complexity,
                years=cfg.years,
                pools=cfg.pools,
                panel_for_universe=full_fp,
                criteria=cfg.a_plus,
            )
            score_dict = score.to_dict()
            score_dict["ga_rank"] = c.get("rank", 0)
            score_dict["ga_fitness"] = c.get("fitness", 0.0)
            score_dict["ga_ic_ir"] = c.get("ic_ir", 0.0)
            scores.append(score)
            result.all_factor_scores.append(score_dict)
            if score.is_a_plus:
                result.a_plus_factors.append(score_dict)
                logger.info(
                    "  A+ candidate [%d/%d]: %s (score=%.1f)",
                    i + 1,
                    len(deduped),
                    expr[:50],
                    score.total_score,
                )
        except Exception as e:
            logger.exception("Grading failed for %s: %s", expr[:50], e)
            result.errors.append(f"grade[{i}]: {e}")

    result.n_a_plus = len(result.a_plus_factors)
    logger.info("Found %d A+ factors out of %d evaluated", result.n_a_plus, len(scores))

    if scores:
        grade_counts: dict[str, int] = {}
        for s in scores:
            grade_counts[s.grade] = grade_counts.get(s.grade, 0) + 1
        logger.info("Grade distribution: %s", grade_counts)

        top_score = max(scores, key=lambda s: s.total_score)
        logger.info("Top candidate: score=%.1f grade=%s irs=%s pools=%d/%d ao=%.0f hl=%.1f",
                    top_score.total_score, top_score.grade,
                    {p: f"{st.ic_ir:.2f}" for p, st in top_score.period_stats.items()},
                    sum(1 for ps in top_score.pool_scores.values() if ps.passed),
                    len(top_score.pool_scores),
                    top_score.anti_overfit.score if top_score.anti_overfit else 0,
                    top_score.ic_half_life)
        if top_score.reasons_fail:
            logger.info("Top candidate failures: %s", top_score.reasons_fail)

    # ── Step 5: Register to ALChampionRegistry ────────────────────────
    logger.info("Step 5: Registering to ALChampionRegistry")
    try:
        reg = ALChampionRegistry(storage_path=str(TEMP_ALPHA_LAB_CHAMPIONS_DIR))
        for i, s in enumerate(scores):
            cname = f"al_{run_id}_{i + 1:03d}"
            reg.register_a_plus(
                name=cname,
                expression=s.expression,
                score=s,
                generation=i,
            )
        result.n_registered = len(scores)
    except Exception as e:
        logger.exception("Registry failed: %s", e)
        result.errors.append(f"registry: {e}")

    # ── Step 6: Backtest top A+ ───────────────────────────────────────
    if result.n_a_plus > 0:
        logger.info("Step 6: Backtesting top A+ factors (n=%d)", min(result.n_a_plus, 10))
        top_a_plus_names = [s["name"] for s in result.a_plus_factors[:10]]
        for score_dict in result.a_plus_factors[:10]:
            expr = score_dict["expression"]
            name = score_dict["name"]
            try:
                f_w, r_w = _build_factor_wide(full_fp, full_rp, name)
                if full_cp is not None:
                    c_w = full_cp["close"].unstack(level=1)
                else:
                    c_w = r_w.shift(-1) * r_w.median().mean() * 100  # rough placeholder
                bt = run_backtest(name, expr, f_w, c_w, n_quantiles=5)
                bt_dict = bt.to_dict()
                result.backtest_results.append(bt_dict)
                logger.info(
                    "  BT %s: ann=%.3f sharpe=%.2f mdd=%.3f",
                    name,
                    bt.annual_return,
                    bt.sharpe_ratio,
                    bt.max_drawdown,
                )
            except Exception as e:
                logger.exception("Backtest %s failed: %s", name, e)
                result.errors.append(f"backtest[{name}]: {e}")

    result.top_factors = sorted(
        result.all_factor_scores,
        key=lambda s: s.get("total_score", 0.0),
        reverse=True,
    )[:20]

    result.finished_at = datetime.now(timezone.utc).isoformat()
    result.elapsed_seconds = time.time() - t0

    # ── Step 7: Save result JSON ───────────────────────────────────────
    try:
        (out_root / "result.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning("Failed to save result.json: %s", e)

    logger.info("=" * 80)
    logger.info(
        "alpha_lab run finished in %.1fs, %d A+ factors",
        result.elapsed_seconds,
        result.n_a_plus,
    )
    logger.info("=" * 80)
    return result


__all__ = ["AlphaLabResult", "run"]
