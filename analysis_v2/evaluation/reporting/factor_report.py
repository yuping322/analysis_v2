"""FactorReport — 一站式单因子评估 + 回测 + 报告入口。

对标 AlphaPurify 的 FactorAnalyzer.run() + create_single_fac_full_sheet()。

Usage:
    report = FactorReport(
        factor_data=factor_panel,
        price_data=price_panel,
        factor_name="momentum_20d",
    )
    report.run()
    report.to_html("report.html")
    report.export_data("output_dir/")
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.evaluation.statistics.data_validation import (
    print_validation_report,
    validate_factor_data,
)
from analysis_v2.evaluation.statistics.trace import TraceResult, trace_snapshot
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.statistics import (
    EvaluationResult,
    FactorScore,
    QualityGateResult,
)
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

if TYPE_CHECKING:
    from analysis_v2.backtesting.types import (
        BacktestConfig,
        UnifiedBacktestResult,
    )

logger = logging.getLogger(__name__)


@dataclass
class FactorReportResult:
    """run() 的返回值，包含评估 + 回测 + 报告。"""

    factor_name: str
    factor_id: str
    evaluation: EvaluationResult | None
    backtest: UnifiedBacktestResult | None
    quality_gate: QualityGateResult | None
    score: FactorScore | None
    trace_snapshot: TraceResult | None = None

    def summary(self) -> pd.DataFrame:
        """返回一行关键指标 DataFrame。"""
        rows = {}
        if self.evaluation and self.evaluation.quality_gate:
            qg = self.evaluation.quality_gate
            if qg.ic_analysis:
                rows["ic_mean"] = qg.ic_analysis.ic_mean
                rows["ic_ir"] = qg.ic_analysis.ic_ir
            if qg.group_analysis:
                rows["spread_return"] = qg.group_analysis.spread_return
                rows["annualized_spread"] = qg.group_analysis.annualized_spread
                rows["monotonicity"] = qg.group_analysis.monotonicity
        if self.backtest:
            rows["sharpe_ratio"] = self.backtest.sharpe_ratio
            rows["max_drawdown"] = self.backtest.max_drawdown
        if self.score:
            rows["total_score"] = self.score.total_score
            rows["grade"] = self.score.grade
        return pd.DataFrame([rows])

    def to_dict(self) -> dict:
        """序列化为 dict（不含 Figure 对象）。"""
        from analysis_v2.evaluation.reporting.report_builder import export_metrics_json

        return export_metrics_json(self)


class FactorReport:
    """一站式单因子评估 + 回测 + 报告。

    Usage:
        report = FactorReport(factor_panel, price_panel, "momentum_20d")
        report.run()                # IC + quantile + backtest 全算
        report.create_full_sheet()  # Plotly HTML 仪表盘
        report.to_html("report.html")

    内部编排:
        Phase 1: UnifiedEvaluator.evaluate() → IC/分组/稳定性/Gate 全链路
        Phase 2: BacktestRunner.run() → 回测结果
        Phase 3: trace snapshot → cross-sectional 诊断 (可选)
    """

    def __init__(  # noqa: PLR0913
        self,
        factor_data: pd.DataFrame,
        price_data: pd.DataFrame,
        factor_name: str = "factor",
        factor_id: str | None = None,
        config: UnifiedConfig | None = None,
        backtest_config: BacktestConfig | None = None,
        run_id: str | None = None,
    ):
        self.factor_data = factor_data
        self.price_data = price_data
        self.factor_name = factor_name
        self.factor_id = factor_id or factor_name
        self.config = config or UnifiedConfig()
        if backtest_config is None:
            from analysis_v2.backtesting.types import BacktestConfig

            backtest_config = BacktestConfig()
        self.backtest_config = backtest_config
        self._result: FactorReportResult | None = None
        self._cache_dir: Path | None = None
        self.run_id = run_id

    def enable_cache(self, cache_dir: str | Path) -> None:
        """Enable Parquet-based caching of evaluation results.

        Args:
            cache_dir: Directory to store cached results.
        """
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self) -> str:
        """Generate a cache key from factor data hash + config."""
        data_hash = hashlib.md5(
            pd.util.hash_pandas_object(self.factor_data).values.tobytes()
        ).hexdigest()[:12]
        config_str = json.dumps(
            self.config.quality_gate.to_quality_gate_dict(), sort_keys=True
        )
        return f"{self.factor_name}_{data_hash}_{hashlib.md5(config_str.encode()).hexdigest()[:8]}"

    def _load_from_cache(self) -> FactorReportResult | None:
        """Try to load a cached result."""
        if self._cache_dir is None:
            return None
        cache_path = self._cache_dir / f"{self._cache_key()}.pkl"
        if cache_path.exists():
            try:
                import pickle

                with open(cache_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None
        return None

    def _save_to_cache(self, result: FactorReportResult) -> None:
        """Save result to cache."""
        if self._cache_dir is None:
            return
        try:
            import pickle

            cache_path = self._cache_dir / f"{self._cache_key()}.pkl"
            with open(cache_path, "wb") as f:
                pickle.dump(result, f)
        except Exception as exc:
            warnings.warn(f"Failed to cache result: {exc}", stacklevel=2)

    def run(
        self,
        *,
        run_backtest: bool = True,
        run_trace: bool = False,
        trace_date: str | None = None,
        skip_validation: bool = False,
        **kwargs: Any,
    ) -> FactorReportResult:
        """执行完整的评估流水线。

        Args:
            run_backtest: 是否运行回测
            run_trace: 是否运行 trace 诊断（需指定 trace_date）
            trace_date: trace 诊断的目标日期
            skip_validation: 跳过数据预检（默认执行）

        Returns:
            FactorReportResult 包含所有评估数据
        """
        # Phase 0: 数据预检
        if not skip_validation:
            returns_panel = self._build_returns_panel()
            val_result = validate_factor_data(
                factor_panel=self.factor_data,
                returns_panel=returns_panel,
                factor_name=self.factor_name,
                min_dates=self.config.quality_gate.ic.min_periods,
                min_stocks=self.config.quality_gate.ic.min_stocks,
            )
            if not val_result.passed:
                warnings.warn(
                    f"Data validation failed for {self.factor_name}:\n"
                    + print_validation_report(val_result),
                    stacklevel=2,
                )

        # Check cache
        cached = self._load_from_cache()
        if cached is not None:
            self._result = cached
            return cached

        # Phase 1: 因子评估 (UnifiedEvaluator)
        evaluation = self._eval_phase()

        # Phase 2: 回测
        backtest_result = None
        if run_backtest:
            try:
                backtest_result = self._backtest_phase(**kwargs)
            except Exception as e:
                warnings.warn(f"Backtest phase failed: {e}", stacklevel=2)

        # Phase 3: trace 诊断
        trace_result = None
        if run_trace and trace_date:
            try:
                trace_result = trace_snapshot(
                    factor_panel=self.factor_data,
                    price_panel=self.price_data,
                    date=trace_date,
                    n_quantiles=self.config.quality_gate.group.n_quantiles,
                )
            except Exception as e:
                warnings.warn(f"Trace phase failed: {e}", stacklevel=2)

        # Score (already computed by UnifiedEvaluator in _eval_phase)
        score = evaluation.score if evaluation else None

        self._result = FactorReportResult(
            factor_name=self.factor_name,
            factor_id=self.factor_id,
            evaluation=evaluation,
            backtest=backtest_result,
            quality_gate=evaluation.quality_gate if evaluation else None,
            score=score,
            trace_snapshot=trace_result,
        )
        self._save_to_cache(self._result)
        return self._result

    def _eval_phase(self) -> EvaluationResult | None:
        """Phase 1: 因子评估 — 委托 UnifiedEvaluator 统一管道。"""
        logger.info("Starting evaluation phase for '%s'", self.factor_name)

        try:
            uconfig = UnifiedConfig(
                do_backtest=False,
                quality_gate=self.config.quality_gate,
                enabled_gates=self.config.enabled_gates,
            )
            evaluator = UnifiedEvaluator(config=uconfig)

            spec = FactorSpec(
                name=self.factor_name,
                panel=self.factor_data,
            )
            cert = evaluator.evaluate(
                spec,
                close_data=self.price_data,
            )
            print("  [debug] EVAL: factor_shape=%s, price_shape=%s" % (self.factor_data.shape, self.price_data.shape if self.price_data is not None else "N/A"))
            print("  [debug] EVAL: factor_dates=%s - %s" % (self.factor_data.index[0], self.factor_data.index[-1]))
            print("  [debug] EVAL: factor_cols_sample=%s" % list(self.factor_data.columns[:3]))

            logger.info("Evaluation phase complete for '%s'", self.factor_name)

            return EvaluationResult(
                factor_name=self.factor_name,
                factor_id=self.factor_id,
                quality_gate=cert.quality_gate_result,
                score=cert.score_result,
                adversarial=cert.adversarial_result,
                anti_overfit_stats=cert.anti_overfit_result,
                fdr=None,
                overfitting=None,
                alerts=[],
            )
        except Exception as e:
            logger.error("Evaluation phase failed for '%s': %s", self.factor_name, e)
            import traceback; traceback.print_exc()
            return None

    def _backtest_phase(self, **kwargs: Any) -> "UnifiedBacktestResult":
        """Phase 2: 回测。"""
        logger.info("Starting backtest phase for '%s'", self.factor_name)
        from analysis_v2.backtesting.runner import BacktestRunner as _BacktestRunner

        runner = _BacktestRunner(config=self.backtest_config)
        return runner.run(
            ohlcv=self._build_ohlcv(),
            factor=self.factor_data,
            config=self.backtest_config,
            n_quantiles=self.config.quality_gate.group.n_quantiles,
            factor_name=self.factor_name,
        )

    def _build_returns_panel(self) -> pd.DataFrame:
        """从 price_data 构建收益面板。"""
        return self.price_data.pct_change(fill_method=None)

    def _build_ohlcv(self) -> pd.DataFrame:
        """从 price_data 构建 OHLCV 格式（至少包含 close 列）。

        BacktestRunner 的 prepare_close() 会处理宽表格式（date x symbol）
        作为 close 价格，所以直接返回 price_data 即可。
        """
        return self.price_data

    # ========== 报告生成 ==========

    def create_full_sheet(self) -> str:
        """生成完整 HTML 报告。"""
        if self._result is None:
            msg = "Must call run() before create_full_sheet()"
            raise RuntimeError(msg)
        from analysis_v2.evaluation.reporting.report_builder import build_full_html

        return build_full_html(self._result)

    def to_html(self, path: str) -> None:
        """导出完整报告为 HTML。"""
        html = self.create_full_sheet()
        Path(path).write_text(html, encoding="utf-8")

    def to_json(self, path: str) -> None:
        """导出结果为 JSON。"""
        if self._result:
            from analysis_v2.evaluation.reporting.report_builder import export_metrics_json

            Path(path).write_text(
                json.dumps(export_metrics_json(self._result), indent=2, default=str)
            )

    def export_data(self, output_dir: str) -> list[str]:
        """导出时序数据为 CSV。"""
        if self._result is None:
            msg = "Must call run() before export_data()"
            raise RuntimeError(msg)
        from analysis_v2.evaluation.reporting.report_builder import export_data_csvs

        return export_data_csvs(self._result, output_dir)

    def trace(
        self,
        date: str,
        n_quantiles: int = 5,
        position: str = "l",
        window: int = 3,
        holding_period: int = 5,
    ) -> TraceResult:
        """运行 cross-sectional 诊断。"""
        result = trace_snapshot(
            factor_panel=self.factor_data,
            price_panel=self.price_data,
            date=date,
            n_quantiles=n_quantiles,
            position=position,
            window=window,
            holding_period=holding_period,
        )
        if self._result:
            self._result.trace_snapshot = result
        return result
