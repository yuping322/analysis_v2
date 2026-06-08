"""pipeline — alpha_lab 主流程编排。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.config import (
    TEMP_ALPHA_LAB_CHAMPIONS_DIR,
    TEMP_ALPHA_LAB_DIR,
)
from analysis_v2.core.ic_core import cross_sectional_ic as _cs_ic
from analysis_v2.ml.alpha_lab.config import AlphaLabConfig
from analysis_v2.ml.alpha_lab.data import load_factor_panel
from analysis_v2.ml.alpha_lab.evaluation.backtest_runner import run_backtest
from analysis_v2.ml.alpha_lab.evaluation.safe_eval import safe_eval_factor
from analysis_v2.ml.alpha_lab.grading.a_plus_grader import grade_a_plus
from analysis_v2.ml.alpha_lab.mining.complexity import count_expression_complexity
from analysis_v2.ml.alpha_lab.mining.multi_period_ga import run_multi_period_ga
from analysis_v2.ml.alpha_lab.registry import ALChampionRegistry

logger = logging.getLogger(__name__)


def _compute_avg_ic(period_stats: dict) -> float:
    """从 period_stats 计算平均 IC。

    缺失 ``ic_mean`` 字段的 period 会被跳过(不会被当成 0 计入均值,
    避免错误翻转方向判断)。空集返回 0.0。
    """
    ic_values = [
        s["ic_mean"]
        for s in period_stats.values()
        if s.get("ic_mean") is not None
    ]
    return float(np.mean(ic_values)) if ic_values else 0.0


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


def _safe_compute_ic_series(
    expression: str,
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    extra_panel: pd.DataFrame | None = None,
) -> pd.Series | None:
    """候选表达式的 IC 序列(仅在 alpha_lab 内部 dedup 用)。"""
    try:
        f_w = safe_eval_factor(expression, factor_panel, extra_panel=extra_panel)
        if f_w is None:
            return None
        r_w = returns_panel["future_return_1d"].unstack(level=1)
        common = f_w.index.intersection(r_w.index)
        common_syms = f_w.columns.intersection(r_w.columns)
        f_w = f_w.loc[common, common_syms]
        r_w = r_w.loc[common, common_syms]
        if f_w.shape[0] < 20:
            return None
        ic = _cs_ic(f_w, r_w).dropna()
        return ic if len(ic) > 20 else None
    except Exception as e:
        logger.debug("Compute IC for %s failed: %s", expression[:50], e)
        return None


def _dedup_by_ic(
    factors: list[dict[str, Any]],
    ic_series_dict: dict[str, pd.Series],
    threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """按 IC 时间序列相关性去重(优先保留 fitness 高的)。"""
    if not factors or len(factors) <= 1:
        return list(factors)

    sorted_factors = sorted(
        factors,
        key=lambda x: -float(x.get("fitness", 0.0)),
    )

    selected: list[dict[str, Any]] = []
    selected_series: list[pd.Series] = []
    for f in sorted_factors:
        expr = f.get("expression", "")
        if not expr or expr not in ic_series_dict:
            if expr and expr not in ic_series_dict:
                selected.append(f)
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


def _compute_wide(
    expression: str,
    factor_panel: pd.DataFrame,
    extra_panel: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """对 expression 求值,返回 (date × symbol) 宽面板(失败返回 None)。

    替代旧版 _build_factor_wide 的 fallback (取首列) 行为。
    """
    return safe_eval_factor(expression, factor_panel, extra_panel=extra_panel)


def run(
    config: AlphaLabConfig | None = None,
    output_dir: Path | None = None,
) -> AlphaLabResult:
    """alpha_lab 主流程:数据加载 → GA 挖掘 → 评估 → A+ 评级 → 注册 → 回测 → 报告。"""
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
    logger.info(
        "A+ thresholds: score>=%.0f |IR|>=%.1f AO>=%.0f HL>%.0f pools>=%d",
        cfg.a_plus.min_total_score, cfg.a_plus.min_ir_per_year,
        cfg.a_plus.min_anti_overfit_score, cfg.a_plus.min_ic_half_life,
        cfg.a_plus.min_pools_passed,
    )
    logger.info("=" * 80)

    # ── Step 1: Load factor panel ─────────────────────────────────────
    logger.info("Step 1: Loading factor panel for years %s", cfg.years)
    try:
        full_fp, full_rp, full_cp = load_factor_panel(
            years=cfg.years,
            min_coverage=cfg.min_coverage,
            cache_to_parquet=cfg.cache_to_parquet,
        )
        logger.info(
            "Loaded panel: %s, %d dates, %d symbols",
            full_fp.shape,
            full_fp.index.get_level_values(0).nunique(),
            full_fp.index.get_level_values(1).nunique(),
        )
    except Exception as e:
        logger.exception("Failed to load panel: %s", e)
        result.errors.append(f"panel_load: {e}")
        result.finished_at = datetime.now(timezone.utc).isoformat()
        result.elapsed_seconds = time.time() - t0
        return result

    # 取消旧版 subsample — 污染 pool 评级 (B5 修复)
    if cfg.subsample_top_n and cfg.subsample_top_n > 0 and "market_cap" in full_fp.columns:
        syms = full_fp.index.get_level_values(1).unique()
        cap_med = full_fp["market_cap"].groupby(level=1).median().reindex(syms).dropna()
        if len(cap_med) > cfg.subsample_top_n:
            top_syms = set(cap_med.sort_values(ascending=False).head(cfg.subsample_top_n).index)
            mask = full_fp.index.get_level_values(1).isin(top_syms)
            full_fp = full_fp.loc[mask]
            full_rp = full_rp.reindex(full_fp.index)
            if full_cp is not None:
                full_cp = full_cp.reindex(full_fp.index)
            logger.info(
                "Subsampled to top %d symbols by market_cap (opt-in via cfg.subsample_top_n)",
                cfg.subsample_top_n,
            )

    # ── Step 2a: Pre-screen base factors (optional) ────────────────────
    factor_cols = [
        c for c in full_fp.columns
        if c not in {"future_return_1d", "returns", "market_cap", "close"}
    ]
    ga_base_factors: list[str] | None = None
    if cfg.top_k_base_factors > 0 and len(factor_cols) > cfg.top_k_base_factors:
        logger.info("Pre-screening top %d base factors by IC IR...", cfg.top_k_base_factors)
        _r_w = full_rp["future_return_1d"].unstack(level=1)
        _scores: list[tuple[str, float]] = []
        for _c in factor_cols:
            try:
                _f_w = full_fp[_c].unstack(level=1)
                _d = _f_w.index.intersection(_r_w.index)
                _s = _f_w.columns.intersection(_r_w.columns)
                _ic = _cs_ic(_f_w.loc[_d, _s], _r_w.loc[_d, _s]).dropna()
                if len(_ic) > 20:
                    _scores.append(
                        (_c, abs(float(_ic.mean() / (_ic.std() + 1e-8))))
                    )
            except Exception:
                pass
        _scores.sort(key=lambda x: -x[1])
        ga_base_factors = [s[0] for s in _scores[: cfg.top_k_base_factors]]
        logger.info(
            "Using top %d base factors (best IR=%.3f, worst IR=%.3f)",
            len(ga_base_factors),
            _scores[0][1] if _scores else 0,
            _scores[-1][1] if _scores else 0,
        )

    # ── Step 2: GA mining (训练年) ────────────────────────────────────
    logger.info("Step 2: Running multi-period GA mining")
    train_mask = full_fp.index.get_level_values(0).year.isin(cfg.train_years)
    train_fp = full_fp.loc[train_mask]
    train_rp = full_rp.loc[train_mask]

    ga_result = run_multi_period_ga(
        factor_panel=train_fp,
        returns_panel=train_rp,
        base_factors=ga_base_factors,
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

    # ── Step 3: IC dedup (按 fitness 降序) ─────────────────────────────
    logger.info("Step 3: IC correlation dedup (threshold=%.2f)", cfg.corr_threshold)
    ic_series_dict: dict[str, pd.Series] = {}
    for c in candidates:
        expr = c.get("expression", "")
        if not expr:
            continue
        ic_s = _safe_compute_ic_series(expr, full_fp, full_rp, extra_panel=full_cp)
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
                extra_panel=full_cp,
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
                    i + 1, len(deduped), expr[:50], score.total_score,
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
        logger.info(
            "Top candidate: score=%.1f grade=%s irs=%s pools=%d/%d ao=%.0f hl=%.1f",
            top_score.total_score, top_score.grade,
            {p: f"{st.ic_ir:.2f}" for p, st in top_score.period_stats.items()},
            sum(1 for ps in top_score.pool_scores.values() if ps.passed),
            len(top_score.pool_scores),
            top_score.anti_overfit.score if top_score.anti_overfit else 0,
            top_score.ic_half_life,
        )
        if top_score.reasons_fail:
            logger.info("Top candidate failures: %s", top_score.reasons_fail)

    # ── Step 5: Register to ALChampionRegistry (仅 A+ 入选) ──────────
    logger.info("Step 5: Registering A+ factors to ALChampionRegistry")
    try:
        reg = ALChampionRegistry(storage_path=str(TEMP_ALPHA_LAB_CHAMPIONS_DIR))
        for i, s in enumerate(scores):
            if not s.is_a_plus:
                continue
            cname = f"al_{run_id}_{i + 1:03d}"
            reg.register_a_plus(
                name=cname,
                expression=s.expression,
                score=s,
                generation=i,
            )
            result.n_registered += 1
    except Exception as e:
        logger.exception("Registry failed: %s", e)
        result.errors.append(f"registry: {e}")

    # ── Step 6: Backtest top A+ (求值后取真实 close) ──────────────────
    if result.n_a_plus > 0:
        logger.info("Step 6: Backtesting top A+ factors (n=%d)", min(result.n_a_plus, 10))
        for score_dict in result.a_plus_factors[:10]:
            expr = score_dict["expression"]
            name = score_dict["name"]
            try:
                f_w = _compute_wide(expr, full_fp, extra_panel=full_cp)
                if f_w is None:
                    logger.warning("  skip backtest %s: cannot eval expression", name)
                    result.errors.append(f"backtest[{name}]: safe_eval failed")
                    continue
                if full_cp is None:
                    logger.warning("  skip backtest %s: no close panel", name)
                    result.errors.append(f"backtest[{name}]: no close panel")
                    continue
                c_w = full_cp["close"].unstack(level=1)
                common_dates = f_w.index.intersection(c_w.index)
                common_syms = f_w.columns.intersection(c_w.columns)
                f_w = f_w.loc[common_dates, common_syms]
                c_w = c_w.loc[common_dates, common_syms]
                period_stats = score_dict.get("period_stats", {})
                avg_ic = _compute_avg_ic(period_stats)
                if avg_ic < 0:
                    f_w = -f_w
                bt = run_backtest(name, expr, f_w, c_w, n_quantiles=5, direction="long")
                bt_dict = bt.to_dict()
                result.backtest_results.append(bt_dict)
                logger.info(
                    "  BT %s: ann=%.3f sharpe=%.2f mdd=%.3f",
                    name, bt.annual_return, bt.sharpe_ratio, bt.max_drawdown,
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
        "alpha_lab run finished in %.1fs, %d A+ factors, %d registered",
        result.elapsed_seconds, result.n_a_plus, result.n_registered,
    )
    logger.info("=" * 80)
    return result


__all__ = ["AlphaLabResult", "run"]
