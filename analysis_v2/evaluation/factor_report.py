"""FactorReport — 一站式单因子评估 + 回测 + 报告入口。

对标 AlphaPurify 的 FactorAnalyzer.run() + create_single_fac_full_sheet()。

Usage:
    report = FactorReport(
        factor_data=factor_panel,
        price_data=price_panel,
        factor_name="momentum_20d",
    )
    report.run()
    report.create_full_sheet()
    report.to_html("report.html")
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from analysis_v2.backtesting.runner import BacktestRunner as _BacktestRunner
from analysis_v2.backtesting.types import (
    BacktestConfig,
    UnifiedBacktestResult,
)
from analysis_v2.core.eval_config import (
    QualityGateConfig,
)
from analysis_v2.evaluation.fdr import FDRController
from analysis_v2.evaluation.overfitting import OverfittingDetector
from analysis_v2.evaluation.quality_gate import QualityGate
from analysis_v2.evaluation.scoring import FactorScorer
from analysis_v2.evaluation.trace import TraceResult, trace_snapshot
from analysis_v2.evaluation.types import (
    EvaluationResult,
    FactorScore,
    QualityGateResult,
)
from analysis_v2.visualization.plotly_charts import (
    make_single_col_layout,
    plot_cumulative_returns,
    plot_equity_drawdown,
    plot_ic_timeseries,
)


@dataclass
class FactorReportResult:
    """run() 的返回值，包含评估 + 回测 + 报告。"""

    factor_name: str
    factor_id: str
    evaluation: EvaluationResult | None
    backtest: UnifiedBacktestResult | None
    quality_gate: QualityGateResult | None
    score: FactorScore | None
    full_sheet: go.Figure | None = None
    ic_sheet: go.Figure | None = None
    return_sheet: go.Figure | None = None
    backtest_sheet: go.Figure | None = None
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
        return {
            "factor_name": self.factor_name,
            "factor_id": self.factor_id,
            "total_score": self.score.total_score if self.score else None,
            "grade": self.score.grade if self.score else None,
        }


class FactorReport:
    """一站式单因子评估 + 回测 + 报告。

    Usage:
        report = FactorReport(factor_panel, price_panel, "momentum_20d")
        report.run()                # IC + quantile + backtest 全算
        report.create_full_sheet()  # Plotly HTML 仪表盘
        report.to_html("report.html")

    内部编排:
        Phase 1: QualityGate.validate_factor() → IC/分组/稳定性/容量
        Phase 2: BacktestRunner.run() → 回测结果
        Phase 3: trace snapshot → cross-sectional 诊断 (可选)
    """

    def __init__(  # noqa: PLR0913
        self,
        factor_data: pd.DataFrame,
        price_data: pd.DataFrame,
        factor_name: str = "factor",
        factor_id: str | None = None,
        config: QualityGateConfig | None = None,
        backtest_config: BacktestConfig | None = None,
    ):
        self.factor_data = factor_data
        self.price_data = price_data
        self.factor_name = factor_name
        self.factor_id = factor_id or factor_name
        self.config = config or QualityGateConfig()
        self.backtest_config = backtest_config or BacktestConfig()
        self._result: FactorReportResult | None = None

    def run(
        self,
        *,
        run_backtest: bool = True,
        run_trace: bool = False,
        trace_date: str | None = None,
        **kwargs: Any,
    ) -> FactorReportResult:
        """执行完整的评估流水线。

        Args:
            run_backtest: 是否运行回测
            run_trace: 是否运行 trace 诊断（需指定 trace_date）
            trace_date: trace 诊断的目标日期

        Returns:
            FactorReportResult 包含所有评估数据
        """
        # Phase 1: 因子评估 (QualityGate)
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
                    n_quantiles=self.config.group.n_quantiles,
                )
            except Exception as e:
                warnings.warn(f"Trace phase failed: {e}", stacklevel=2)

        # Score
        score = None
        if evaluation and evaluation.quality_gate:
            try:
                scorer = FactorScorer()
                score = scorer.score(
                    qg_result=evaluation.quality_gate,
                    factor_name=self.factor_name,
                )
            except Exception:  # noqa: S110
                pass

        self._result = FactorReportResult(
            factor_name=self.factor_name,
            factor_id=self.factor_id,
            evaluation=evaluation,
            backtest=backtest_result,
            quality_gate=evaluation.quality_gate if evaluation else None,
            score=score,
            trace_snapshot=trace_result,
        )
        return self._result

    def _eval_phase(self) -> EvaluationResult | None:
        """Phase 1: 因子评估。"""
        returns_panel = self._build_returns_panel()

        try:
            # Run QualityGate with default config (custom config mapping
            # between Pydantic model and QualityGate's flat dict is
            # handled externally when needed)
            qg = QualityGate(config={})
            qg_result = qg.validate_factor(
                factor_panel=self.factor_data,
                returns_panel=returns_panel,
                factor_name=self.factor_name,
            )

            # FDR and overfitting detection (stubs for future integration)
            fdr = FDRController()
            of = OverfittingDetector()

            return EvaluationResult(
                factor_name=self.factor_name,
                factor_id=self.factor_id,
                quality_gate=qg_result,
                fdr=None,
                overfitting=None,
                alerts=[],
                score=None,
            )
        except Exception as e:
            warnings.warn(f"Evaluation phase failed: {e}", stacklevel=2)
            return None

    def _backtest_phase(self, **kwargs: Any) -> UnifiedBacktestResult:
        """Phase 2: 回测。"""
        runner = _BacktestRunner(config=self.backtest_config)
        return runner.run(
            ohlcv=self._build_ohlcv(),
            factor=self.factor_data,
            config=self.backtest_config,
            n_quantiles=self.config.group.n_quantiles,
        )

    def _build_returns_panel(self) -> pd.DataFrame:
        """从 price_data 构建收益面板。"""
        return self.price_data.pct_change().fillna(0)

    def _build_ohlcv(self) -> pd.DataFrame:
        """从 price_data 构建数据（单列 close）。"""
        return self.price_data

    # ========== 报告生成 ==========

    def create_full_sheet(self) -> go.Figure:
        """生成完整 3 面板报告。"""
        if self._result is None:
            msg = "Must call run() before create_full_sheet()"
            raise RuntimeError(msg)

        ic_fig = self.create_ic_sheet()
        ret_fig = self.create_return_sheet()
        bt_fig = self.create_backtest_sheet()

        fig = make_single_col_layout(
            n_rows=3,
            title=f"Factor Report — {self.factor_name}",
            subplot_titles=["IC Analysis", "Returns Analysis", "Backtest"],
        )

        if ic_fig:
            for trace in ic_fig.data:
                fig.add_trace(trace, row=1, col=1)

        if ret_fig:
            for trace in ret_fig.data:
                fig.add_trace(trace, row=2, col=1)

        if bt_fig:
            for trace in bt_fig.data:
                fig.add_trace(trace, row=3, col=1)

        if self._result:
            self._result.full_sheet = fig
        return fig

    def create_ic_sheet(self) -> go.Figure | None:
        """生成 IC 分析面板。"""
        if self._result is None or self._result.quality_gate is None:
            return None

        qg = self._result.quality_gate

        if qg.ic_analysis and qg.ic_analysis.rolling_ic is not None:
            ic_df = qg.ic_analysis.rolling_ic.to_frame(name="IC")
            fig = plot_ic_timeseries(ic_df)
        else:
            fig = plot_ic_timeseries(pd.DataFrame())

        if self._result:
            self._result.ic_sheet = fig
        return fig

    def create_return_sheet(self) -> go.Figure | None:
        """生成长短收益分析面板。"""
        if self._result is None or self._result.quality_gate is None:
            return None

        qg = self._result.quality_gate
        subplots = []

        if qg.group_analysis and qg.group_analysis.cumulative_returns is not None:
            subplots.append(
                plot_cumulative_returns(
                    qg.group_analysis.cumulative_returns,
                )
            )

        if subplots:
            fig = make_single_col_layout(
                n_rows=len(subplots),
                title=f"Returns — {self.factor_name}",
            )
            for i, sf in enumerate(subplots):
                for trace in sf.data:
                    fig.add_trace(trace, row=i + 1, col=1)
        else:
            fig = go.Figure()
            fig.add_annotation(
                text="No return data available", showarrow=False, x=0.5, y=0.5
            )

        if self._result:
            self._result.return_sheet = fig
        return fig

    def create_backtest_sheet(self) -> go.Figure | None:
        """生成回测分析面板。"""
        if self._result is None or self._result.backtest is None:
            return None

        bt = self._result.backtest
        equity = bt.equity_curve if not bt.equity_curve.empty else pd.Series([1.0])
        fig = plot_equity_drawdown(equity=equity)

        if self._result:
            self._result.backtest_sheet = fig
        return fig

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

    def to_html(self, path: str) -> None:
        """导出完整报告为 HTML。"""
        fig = self.create_full_sheet()
        fig.write_html(path)

    def to_json(self, path: str) -> None:
        """导出结果为 JSON。"""
        if self._result:
            Path(path).write_text(
                json.dumps(self._result.to_dict(), indent=2, default=str)
            )
