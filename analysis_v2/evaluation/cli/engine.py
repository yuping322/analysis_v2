"""
EvaluationEngine — 评估引擎

执行单因子/批量因子评估，支持串行和多进程并行模式。
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from analysis_v2.evaluation import Evaluator

from .config import EvaluationConfig
from .loader import DataLoader

logger = logging.getLogger(__name__)

# 全局变量（用于多进程 Worker）
_CLOSE_PANEL: pd.DataFrame | None = None
_FACTOR_PANELS: dict[str, pd.DataFrame] | None = None
_CONFIG: EvaluationConfig | None = None


def _init_worker(close_panel: pd.DataFrame, factor_panels: dict[str, pd.DataFrame],
                 config: EvaluationConfig) -> None:
    """初始化多进程 Worker 的全局变量"""
    global _CLOSE_PANEL, _FACTOR_PANELS, _CONFIG
    _CLOSE_PANEL = close_panel
    _FACTOR_PANELS = factor_panels
    _CONFIG = config


def _evaluate_worker(factor_name: str) -> dict[str, Any] | None:
    """Worker 函数：评估单个因子（在多进程 Pool 中调用）"""
    global _CLOSE_PANEL, _FACTOR_PANELS, _CONFIG
    if _FACTOR_PANELS is None or _CLOSE_PANEL is None or _CONFIG is None:
        return None

    fp = _FACTOR_PANELS.get(factor_name)
    if fp is None or fp.empty:
        return None

    return _evaluate_single(
        factor_panel=fp,
        close_panel=_CLOSE_PANEL,
        factor_name=factor_name,
        config=_CONFIG,
    )


def _evaluate_single(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    factor_name: str,
    config: EvaluationConfig,
) -> dict[str, Any] | None:
    """
    评估单个因子并返回扁平化的结果字典。

    这是核心评估函数，被串行和并行两种模式共用。
    """
    from analysis_v2.evaluation import Evaluator

    # 对齐数据
    common_dates = factor_panel.index.intersection(close_panel.index)
    common_stocks = factor_panel.columns.intersection(close_panel.columns)

    if len(common_dates) < config.evaluation.min_dates or len(common_stocks) < config.evaluation.min_stocks:
        return None

    fp_aligned = factor_panel.loc[common_dates, common_stocks]
    cp_aligned = close_panel.loc[common_dates, common_stocks]

    try:
        evaluator = Evaluator(config=config.get_evaluator_config())
        result = evaluator.evaluate(
            fp_aligned, cp_aligned,
            factor_name=factor_name,
            periods=list(config.evaluation.periods),
        )
    except Exception as e:
        logger.error("%s evaluation failed: %s", factor_name, e)
        return None

    # 提取结果
    qg = result.quality_gate
    if qg is None:
        return None

    ic = qg.ic_analysis
    grp = qg.group_analysis
    stb = qg.stability_analysis
    cap = qg.capacity_analysis

    row: dict[str, Any] = {
        "factor": factor_name,
        "status": qg.status,
        "n_dates": len(fp_aligned),
        "n_stocks_avg": int(fp_aligned.notna().sum(axis=1).mean()),
        "ic_mean": ic.ic_mean,
        "ic_std": ic.ic_std,
        "ic_ir": ic.ic_ir,
        "ic_pos_ratio": ic.ic_positive_ratio,
        "ic_pvalue": ic.ic_significance,
        "ic_half_life": ic.ic_half_life,
        "ic_decay": ic.ic_decay,
        "q1_ret": grp.q1_return,
        "q5_ret": grp.q5_return,
        "spread_ret": grp.spread_return,
        "ann_spread": grp.annualized_spread,
        "spread_t": grp.spread_t_stat,
        "max_dd": grp.max_drawdown,
        "monotonicity": grp.monotonicity,
        "roll_ic_mean": stb.rolling_ic_mean,
        "roll_ic_std": stb.rolling_ic_std,
        "seasonality": stb.seasonality_score,
        "turnover": stb.turnover_ratio,
        "coverage": cap.coverage_ratio,
        "avg_stocks": cap.avg_effective_stocks,
    }

    if result.score:
        row["total_score"] = result.score.total_score
        row["grade"] = result.score.grade
        dims = result.score.dimension_scores
        row["score_ic"] = dims.get("ic", 0)
        row["score_ir"] = dims.get("ir", 0)
        row["score_spread"] = dims.get("spread", 0)
        row["score_stability"] = dims.get("stability", 0)
        row["score_capacity"] = dims.get("capacity", 0)

    if result.overfitting:
        of = result.overfitting
        pc = of.performance_comparison
        row["is_overfitted"] = of.is_overfitted
        row["oof_conf"] = of.confidence_level
        row["is_ic"] = pc.is_performance
        row["oos_ic"] = pc.oos_performance
        row["perf_ratio"] = pc.performance_ratio
        row["degradation"] = pc.degradation

    return row


class EvaluationEngine:
    """
    评估引擎。

    支持：
    - 单因子评估
    - 批量评估（串行）
    - 批量评估（多进程并行）
    - 快速评分模式（IC + 分组收益，不做过拟合检测）
    """

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.loader = DataLoader(
            factor_dir=config.data.factor_dir,
            market_dir=config.data.market_dir,
        )

    def run(
        self,
        factor_names: list[str] | None = None,
        close_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        执行完整评估流程。

        Args:
            factor_names: 要评估的因子名列表。None = 从 data_cache 自动发现。
            close_panel: 可选，预先加载的收盘价面板。None = 自动加载。

        Returns:
            按 total_score 降序排列的评估结果 DataFrame
        """
        # 1. 发现因子
        if factor_names is None:
            from .discovery import FactorDiscovery
            discovery = FactorDiscovery(self.config.data.factor_dir)
            factor_names = discovery.get_all_factor_names()
            logger.info("Discovered %d factors", len(factor_names))

        # 2. 加载数据
        t_start = time.time()
        if close_panel is None:
            logger.info("Loading close panel ...")
            close_panel = self.loader.load_close_panel()
            logger.info("Close panel: %s", close_panel.shape)

        start = getattr(self.config.data, "start_date", None)
        end = getattr(self.config.data, "end_date", None)

        logger.info("Loading %d factor panels ...", len(factor_names))
        factor_panels = self.loader.load_factor_panels(
            factor_names, start_date=start, end_date=end,
        )
        logger.info("Loaded %d factor panels", len(factor_panels))

        # 3. 执行评估
        valid_factors = [f for f in factor_names if f in factor_panels]
        logger.info("Evaluating %d factors ...", len(valid_factors))

        n_workers = self.config.parallel.effective_workers()
        if n_workers > 1 and len(valid_factors) > 1:
            results = self._run_parallel(factor_panels, close_panel, valid_factors, n_workers)
        else:
            results = self._run_sequential(factor_panels, close_panel, valid_factors)

        # 4. 整理结果
        rows = [r for r in results if r is not None]
        if not rows:
            logger.warning("No factors produced valid results")
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        if "total_score" in df.columns:
            df = df.sort_values("total_score", ascending=False).reset_index(drop=True)

        load_time = time.time() - t_start
        logger.info("Evaluation complete: %d/%d factors evaluated in %.0fs",
                     len(df), len(valid_factors), load_time)
        return df

    def run_quick(
        self,
        factor_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        快速评估模式：只计算 IC + 分组收益（不做过拟合、不生成评分）。

        Args:
            factor_names: 要评估的因子名列表

        Returns:
            评估结果 DataFrame
        """
        from .discovery import FactorDiscovery

        if factor_names is None:
            discovery = FactorDiscovery(self.config.data.factor_dir)
            factor_names = discovery.get_all_factor_names()

        close_panel = self.loader.load_close_panel()
        factor_panels = self.loader.load_factor_panels(factor_names)

        rows = []
        for fname in tqdm(factor_names, desc="Evaluating", unit="factor"):
            fp = factor_panels.get(fname)
            if fp is None or fp.empty:
                continue

            aligned = DataLoader.align_panels(
                fp, close_panel,
                min_dates=self.config.evaluation.min_dates,
                min_stocks=self.config.evaluation.min_stocks,
            )
            if aligned[0] is None:
                continue
            fp_a, cp_a = aligned

            try:
                evaluator = Evaluator(config=self.config.get_evaluator_config())
                qg = evaluator._quality_gate.validate_factor(
                    fp_a, {1: cp_a.pct_change().shift(-1).dropna(how="all")},
                    factor_name=fname,
                )
                rows.append({
                    "factor": fname,
                    "ic_mean": qg.ic_analysis.ic_mean,
                    "ic_ir": qg.ic_analysis.ic_ir,
                    "spread_ret": qg.group_analysis.spread_return,
                    "ann_spread": qg.group_analysis.annualized_spread,
                    "monotonicity": qg.group_analysis.monotonicity,
                    "n_dates": len(fp_a),
                })
            except Exception as e:
                logger.debug("Quick score failed for %s: %s", fname, e)
                continue

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        if "ann_spread" in df.columns:
            df = df.sort_values("ann_spread", ascending=False).reset_index(drop=True)
        return df

    def _run_sequential(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        factor_names: list[str],
    ) -> list[dict[str, Any] | None]:
        """串行执行评估"""
        results = []
        for fname in tqdm(factor_names, desc="Evaluating", unit="factor"):
            fp = factor_panels.get(fname)
            if fp is None or fp.empty:
                results.append(None)
                continue
            r = _evaluate_single(fp, close_panel, fname, self.config)
            results.append(r)
        return results

    def _run_parallel(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        factor_names: list[str],
        n_workers: int,
    ) -> list[dict[str, Any] | None]:
        """多进程并行执行评估"""
        from .discovery import FactorDiscovery

        logger.info("Using %d workers for parallel evaluation", n_workers)

        # 对于大数据量（因子面板很大），不分发全部面板，只分发 close_panel
        # Worker 在 _evaluate_worker_split 中按需加载
        total_factors = len(factor_names)

        # 如果因子面板数量少，直接分发全部
        if total_factors < 200:
            with Pool(
                n_workers,
                initializer=_init_worker,
                initargs=(close_panel, factor_panels, self.config),
            ) as pool:
                results = pool.map(_evaluate_worker, factor_names)
            return results

        # 因子数量大时（200+），分批并行，每批只分发该批的因子面板
        batch_size = self.config.parallel.batch_size
        all_results: list[dict[str, Any] | None] = []
        discovery = FactorDiscovery(self.config.data.factor_dir)

        for batch_start in range(0, total_factors, batch_size):
            batch_names = factor_names[batch_start:batch_start + batch_size]
            batch_panels = {n: factor_panels.get(n) for n in batch_names if n in factor_panels}
            batch_panels = {k: v for k, v in batch_panels.items() if v is not None and not v.empty}

            if not batch_panels:
                all_results.extend([None] * len(batch_names))
                continue

            with Pool(
                n_workers,
                initializer=_init_worker,
                initargs=(close_panel, batch_panels, self.config),
            ) as pool:
                batch_results = pool.map(_evaluate_worker, batch_names)
            all_results.extend(batch_results)

            logger.info("Batch progress: %d/%d", min(batch_start + batch_size, total_factors), total_factors)

        return all_results
