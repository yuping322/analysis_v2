"""
EvaluationEngine — 评估引擎

执行单因子/批量因子评估，支持串行和多进程并行模式。

多进程 worker 使用 fork 模式在内存中传递 close_panel，避免 parquet 中转。
"""

from __future__ import annotations

import gc
import logging
import time
from multiprocessing import get_context
from typing import Any

import pandas as pd
from tqdm import tqdm

from analysis_v2.evaluation.panel_utils import build_returns_panel
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.statistics.quality_gate import QualityGate
from analysis_v2.evaluation.statistics.scoring import FactorScorer
from analysis_v2.evaluation.unified_types import FactorSpec

from .config import EvaluationConfig
from .loader import DataLoader

logger = logging.getLogger(__name__)

# 全局变量（用于多进程 Worker）
_CLOSE_PANEL: pd.DataFrame | None = None
_FACTOR_PANELS: dict[str, pd.DataFrame] | None = None
_CONFIG_DICT: dict[str, Any] | None = None


def _init_worker(
    close_panel: pd.DataFrame,
    factor_panels: dict[str, pd.DataFrame],
    config_dict: dict[str, Any],
) -> None:
    """初始化多进程 Worker — fork 模式下 close_panel 在内存共享，无需 pickle"""
    global _CLOSE_PANEL, _FACTOR_PANELS, _CONFIG_DICT
    _CLOSE_PANEL = close_panel
    _FACTOR_PANELS = factor_panels
    _CONFIG_DICT = config_dict


def _evaluate_worker(factor_name: str) -> dict[str, Any] | None:
    """Worker 函数：评估单个因子（在多进程 Pool 中调用）"""
    global _CLOSE_PANEL, _FACTOR_PANELS, _CONFIG_DICT
    if _FACTOR_PANELS is None or _CLOSE_PANEL is None or _CONFIG_DICT is None:
        return None

    fp = _FACTOR_PANELS.get(factor_name)
    if fp is None or fp.empty:
        return None

    config = EvaluationConfig(**_CONFIG_DICT)
    return _evaluate_single(
        factor_panel=fp,
        close_panel=_CLOSE_PANEL,
        factor_name=factor_name,
        config=config,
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
    # 列名大小写归一化（factor panel 常为小写 000001.sz，close panel 常为大写 000001.SZ）
    # 不归一化会导致 intersection 返回 0 stocks，参见 Bug 23 / deep_dive 报告
    # 注：pandas 9 / Python 3.12 中字符串列 dtype 可能是 str 或 object，二者都需处理
    if str(factor_panel.columns.dtype) in {"object", "str"} and str(
        close_panel.columns.dtype
    ) in {"object", "str"}:
        factor_panel = factor_panel.copy()
        factor_panel.columns = factor_panel.columns.str.upper()
        close_panel = close_panel.copy()
        close_panel.columns = close_panel.columns.str.upper()

    # 对齐数据
    common_dates = factor_panel.index.intersection(close_panel.index)
    common_stocks = factor_panel.columns.intersection(close_panel.columns)

    if (
        len(common_dates) < config.quality_gate.ic.min_periods
        or len(common_stocks) < config.quality_gate.ic.min_stocks
    ):
        logger.warning(
            "%s: insufficient aligned data for evaluation — "
            "factor panel: %d dates (%s—%s), %d stocks; "
            "close panel: %d dates (%s—%s); "
            "common: %d dates, %d stocks "
            "(need min_dates=%d, min_stocks=%d)",
            factor_name,
            len(factor_panel),
            getattr(factor_panel.index, "min", lambda: "?")()
            if not factor_panel.empty
            else "empty",
            getattr(factor_panel.index, "max", lambda: "?")()
            if not factor_panel.empty
            else "empty",
            len(factor_panel.columns) if not factor_panel.empty else 0,
            len(close_panel),
            getattr(close_panel.index, "min", lambda: "?")()
            if not close_panel.empty
            else "empty",
            getattr(close_panel.index, "max", lambda: "?")()
            if not close_panel.empty
            else "empty",
            len(common_dates),
            len(common_stocks),
            config.quality_gate.ic.min_periods,
            config.quality_gate.ic.min_stocks,
        )
        return None

    fp_aligned = factor_panel.loc[common_dates, common_stocks]
    cp_aligned = close_panel.loc[common_dates, common_stocks]

    try:
        unified_config = config.to_unified_config()
        evaluator = UnifiedEvaluator(config=unified_config)
        spec = FactorSpec(name=factor_name, panel=fp_aligned)
        cert = evaluator.evaluate(spec, close_data=cp_aligned)
        quality = cert.quality_gate_result
        if quality is None:
            logger.warning(
                "%s: quality_gate result missing, using fallback", factor_name
            )
            from types import SimpleNamespace

            quality = SimpleNamespace(
                status="MISSING",
                ic_analysis=SimpleNamespace(
                    ic_mean=float("nan"),
                    ic_ir=float("nan"),
                    ic_std=float("nan"),
                    ic_skew=float("nan"),
                    ic_kurtosis=float("nan"),
                    ic_win_rate=float("nan"),
                    ic_cum=float("nan"),
                ),
                group_analysis=SimpleNamespace(
                    spread_return=float("nan"),
                    spread_tstat=float("nan"),
                    top_return=float("nan"),
                    bottom_return=float("nan"),
                    top_std=float("nan"),
                    bottom_std=float("nan"),
                ),
                stability_analysis=SimpleNamespace(
                    stability=float("nan"),
                    decay=float("nan"),
                    half_life=float("nan"),
                ),
                capacity_analysis=SimpleNamespace(
                    capacity=float("nan"),
                    turnover=float("nan"),
                ),
                warnings=["quality_gate_result was None"],
                recommendations=[],
            )
    except Exception as e:
        logger.exception("%s evaluation failed: %s", factor_name, e)
        return None

    ic = quality.ic_analysis
    grp = quality.group_analysis
    stb = quality.stability_analysis
    cap = quality.capacity_analysis

    row: dict[str, Any] = {
        "factor": factor_name,
        "status": quality.status,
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

    try:
        scorer = FactorScorer(weights=config.scoring.weights)
        score = scorer.score(
            quality,
            period=config.quality_gate.ic.return_horizons[0],
            factor_name=factor_name,
        )
        row["total_score"] = score.total_score
        row["grade"] = score.grade
        dims = score.dimension_scores
        row["score_ic"] = dims.get("ic", 0)
        row["score_ir"] = dims.get("ir", 0)
        row["score_spread"] = dims.get("spread", 0)
        row["score_stability"] = dims.get("stability", 0)
        row["score_capacity"] = dims.get("capacity", 0)
    except Exception:
        pass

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
        *,
        shadow_compare: bool = False,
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
        start = getattr(self.config.data, "start_date", None)
        end = getattr(self.config.data, "end_date", None)
        if close_panel is None:
            logger.info("Loading close panel ...")
            close_panel = self.loader.load_close_panel(
                start_date=start,
                end_date=end,
            )
            logger.info("Close panel: %s", close_panel.shape)

        logger.info("Loading %d factor panels ...", len(factor_names))
        factor_panels = self.loader.load_factor_panels(
            factor_names,
            start_date=start,
            end_date=end,
        )
        logger.info("Loaded %d factor panels", len(factor_panels))

        # 3. 执行评估
        valid_factors = [f for f in factor_names if f in factor_panels]
        logger.info("Evaluating %d factors ...", len(valid_factors))

        n_workers = self.config.parallel.effective_workers()
        if n_workers > 1 and len(valid_factors) > 1:
            results = self._run_parallel(
                factor_panels, close_panel, valid_factors, n_workers
            )
        else:
            results = self._run_sequential(factor_panels, close_panel, valid_factors)
        # 重置全局变量，释放内存
        global _CLOSE_PANEL, _FACTOR_PANELS, _CONFIG_DICT
        _CLOSE_PANEL = _FACTOR_PANELS = _CONFIG_DICT = None

        # 4. 整理结果
        rows = [r for r in results if r is not None]
        if not rows:
            logger.warning("No factors produced valid results")
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        if "total_score" in df.columns:
            df = df.sort_values("total_score", ascending=False).reset_index(drop=True)

        if shadow_compare and not df.empty:
            from analysis_v2.evaluation.migration._factor_eval_bridge import (
                shadow_batch_bhy,
                shadow_compare_enhanced_metrics,
            )

            shadow_df = shadow_compare_enhanced_metrics(
                factor_panels,
                close_panel,
                df,
                min_dates=int(self.config.quality_gate.ic.min_periods),
                min_stocks=int(self.config.quality_gate.ic.min_stocks),
            )
            df.attrs["factor_evaluation_shadow"] = shadow_df
            nw_pvals = {
                str(r["factor"]): float(r["nw_p_v1"])
                for _, r in shadow_df.iterrows()
                if pd.notna(r.get("nw_p_v1"))
            }
            df.attrs["factor_evaluation_batch_bhy"] = shadow_batch_bhy(nw_pvals)

        load_time = time.time() - t_start
        logger.info(
            "Evaluation complete: %d/%d factors evaluated in %.0fs",
            len(df),
            len(valid_factors),
            load_time,
        )
        return df

    def run_quick(
        self,
        factor_names: list[str] | None = None,
        *,
        shadow_compare: bool = False,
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

        start = getattr(self.config.data, "start_date", None)
        end = getattr(self.config.data, "end_date", None)

        close_panel = self.loader.load_close_panel(start_date=start, end_date=end)
        factor_panels = self.loader.load_factor_panels(
            factor_names, start_date=start, end_date=end
        )

        qg = QualityGate({"periods": list(self.config.quality_gate.ic.return_horizons)})

        rows = []
        for fname in tqdm(factor_names, desc="Evaluating", unit="factor"):
            fp = factor_panels.get(fname)
            if fp is None or fp.empty:
                continue

            aligned = DataLoader.align_panels(
                fp,
                close_panel,
                min_dates=self.config.quality_gate.ic.min_periods,
                min_stocks=self.config.quality_gate.ic.min_stocks,
            )
            if aligned[0] is None:
                continue
            fp_a, cp_a = aligned

            try:
                rp = build_returns_panel(cp_a, periods=[1])
                qg_result = qg.validate_factor(
                    fp_a,
                    rp,
                    factor_name=fname,
                )
                rows.append(
                    {
                        "factor": fname,
                        "ic_mean": qg_result.ic_analysis.ic_mean,
                        "ic_ir": qg_result.ic_analysis.ic_ir,
                        "spread_ret": qg_result.group_analysis.spread_return,
                        "ann_spread": qg_result.group_analysis.annualized_spread,
                        "monotonicity": qg_result.group_analysis.monotonicity,
                        "n_dates": len(fp_a),
                    }
                )
            except Exception as e:
                logger.debug("Quick score failed for %s: %s", fname, e)
                continue

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        if "ann_spread" in df.columns:
            df = df.sort_values("ann_spread", ascending=False).reset_index(drop=True)
        if shadow_compare and not df.empty:
            from analysis_v2.evaluation.migration._factor_eval_bridge import (
                shadow_batch_bhy,
                shadow_compare_enhanced_metrics,
            )

            shadow_df = shadow_compare_enhanced_metrics(
                factor_panels,
                close_panel,
                df,
                min_dates=int(self.config.quality_gate.ic.min_periods),
                min_stocks=int(self.config.quality_gate.ic.min_stocks),
            )
            df.attrs["factor_evaluation_shadow"] = shadow_df
            nw_pvals = {
                str(r["factor"]): float(r["nw_p_v1"])
                for _, r in shadow_df.iterrows()
                if pd.notna(r.get("nw_p_v1"))
            }
            df.attrs["factor_evaluation_batch_bhy"] = shadow_batch_bhy(nw_pvals)
        return df

    def run_chunked(
        self,
        factor_names: list[str] | None = None,
        chunk_days: int = 100,
    ) -> pd.DataFrame:
        """按日期分块评估，每块最多 chunk_days 天，依次评估后合并结果。

        Args:
            factor_names: 要评估的因子名列表。None = 从 data_cache 自动发现。
            chunk_days: 每块最多包含的天数，默认 100

        Returns:
            按 total_score 降序排列的评估结果 DataFrame
        """
        # 1. 发现因子
        if factor_names is None:
            from .discovery import FactorDiscovery

            discovery = FactorDiscovery(self.config.data.factor_dir)
            factor_names = discovery.get_all_factor_names()
            logger.info("Discovered %d factors", len(factor_names))

        if not factor_names:
            return pd.DataFrame()

        t_start = time.time()
        start = getattr(self.config.data, "start_date", None)
        end = getattr(self.config.data, "end_date", None)

        # 2. 分块加载评估
        all_rows: list[dict[str, Any]] = []
        window_idx = 0

        for factor_chunk in self.loader.load_factor_panels_chunked(
            factor_names,
            start_date=start,
            end_date=end,
            chunk_days=chunk_days,
        ):
            if not factor_chunk:
                continue

            # 从因子面板提取当前窗口的日期范围
            sample = next(iter(factor_chunk.values()))
            ws = str(sample.index.min().date())
            we = str(sample.index.max().date())
            window_idx += 1

            # 加载对应日期范围的收盘价
            close_chunk = self.loader.load_close_panel(start_date=ws, end_date=we)
            if close_chunk.empty:
                logger.warning(
                    "[Chunk %d] No close data for %s ~ %s, skipping", window_idx, ws, we
                )
                continue

            # 评估当前窗口内的因子
            valid = [f for f in factor_names if f in factor_chunk]
            logger.info(
                "[Chunk %d/%d] %s ~ %s: %d dates, %d factors",
                window_idx,
                None,
                ws,
                we,
                len(close_chunk),
                len(valid),
            )

            for fname in valid:
                fp = factor_chunk.get(fname)
                if fp is None or fp.empty:
                    continue
                row = _evaluate_single(fp, close_chunk, fname, self.config)
                if row is not None:
                    row["chunk_start"] = ws
                    row["chunk_end"] = we
                    all_rows.append(row)

            # 释放内存
            del close_chunk, factor_chunk
            gc.collect()

        if not all_rows:
            logger.warning("No factors produced valid results across all windows")
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        if "total_score" in df.columns:
            df = df.sort_values("total_score", ascending=False).reset_index(drop=True)

        elapsed = time.time() - t_start
        logger.info(
            "Chunked evaluation complete: %d rows from %d factors in %.0fs (windows=%d)",
            len(df),
            len(factor_names),
            elapsed,
            window_idx,
        )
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
        """多进程并行执行评估（fork 模式：close_panel 在内存中共享，无需 parquet 中转）"""
        logger.info("Using %d workers for parallel evaluation", n_workers)
        # fork 模式：子进程继承父进程内存，close_panel 不需要序列化或中转落盘
        # macOS / Linux 默认即可；Windows 不支持 fork，会自动 fallback 到 spawn
        try:
            ctx = get_context("fork")
        except ValueError:
            ctx = get_context()  # fallback 到默认上下文
        config_dict = self.config.model_dump()
        with ctx.Pool(
            n_workers,
            initializer=_init_worker,
            initargs=(close_panel, factor_panels, config_dict),
        ) as pool:
            return pool.map(_evaluate_worker, factor_names)
