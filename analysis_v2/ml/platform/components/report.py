"""ReportPipelineComponent — aggregate evaluation + backtest + attribution → complete report.

Reads ``eval_result``, ``backtest_result``, and ``attribution_result`` from Context,
generates charts via FactorVisualizer, assembles them into an HTML report via
HTMLReporter, and writes the result to *output_dir*.

PERIPHERY lifecycle: no caching, errors silently skipped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.registry import registry

logger = logging.getLogger(__name__)


class ReportPipelineComponent(ComponentBase):
    """Aggregate downstream results → full report (IC chart + backtest equity + attribution).

    Reads these panels from Context:
        - ``eval_result``        — IC metrics and series from FactorEvalAdapter
        - ``backtest_result``    — portfolio equity / returns from BacktestAdapter
        - ``attribution_result`` — return decomposition from AttributionComponent

    Produces:
        - PNG charts in ``output_dir/charts/``
        - ``report.html`` in ``output_dir/``
        - Returns a DataFrame with the report path and chart paths.

    PERIPHERY: errors do not block the pipeline.
    """

    meta = ComponentMeta(
        name="report_pipeline",
        category="reporting",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=("backtest_result", "eval_result", "attribution_result"),
        description="Aggregate evaluation results → complete report (IC + backtest + attribution)",
    )

    def __init__(self, output_dir: str | None = None):
        self.output_dir = (
            Path(output_dir) if output_dir else Path("data_cache/temp/reports")
        )

        try:
            registry.register(self)
        except Exception:
            pass

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.visualization import FactorVisualizer
        from analysis_v2.visualization.reports import HTMLReporter

        charts_dir = self.output_dir / "charts"
        charts_dir.mkdir(parents=True, exist_ok=True)

        viz = FactorVisualizer(output_dir=str(charts_dir))
        reporter = HTMLReporter(output_dir=str(self.output_dir))

        eval_df = ctx.panel("eval_result") if ctx.has_panel("eval_result") else None
        bt_df = (
            ctx.panel("backtest_result") if ctx.has_panel("backtest_result") else None
        )
        attr_df = (
            ctx.panel("attribution_result")
            if ctx.has_panel("attribution_result")
            else None
        )

        ic_charts = self._plot_ic_charts(viz, charts_dir, eval_df)
        bt_charts = self._plot_backtest_charts(viz, charts_dir, bt_df)
        attribution_data = self._collect_attribution(attr_df)
        metrics = self._build_metrics(eval_df, bt_df, attribution_data)

        report_path = self._generate_html(reporter, metrics, ic_charts + bt_charts)

        return pd.DataFrame(
            [
                {
                    "report_path": str(report_path),
                    "ic_charts": ",".join(str(p) for p in ic_charts),
                    "bt_charts": ",".join(str(p) for p in bt_charts),
                    "n_metrics_groups": len(metrics),
                }
            ]
        )

    @staticmethod
    def _plot_ic_charts(
        viz: Any,
        charts_dir: Path,
        eval_df: pd.DataFrame | None,
    ) -> list[Path]:
        if eval_df is None or eval_df.empty:
            return []

        ic_series_raw: pd.Series | None = None
        if "ic_series" in eval_df.columns:
            candidate = eval_df["ic_series"].iloc[0]
            if isinstance(candidate, pd.Series):
                ic_series_raw = candidate

        if ic_series_raw is None or len(ic_series_raw) < 5:
            return []

        charts: list[Path] = []
        for method, fname in [
            ("plot_ic_timeseries", "ic_timeseries.png"),
            ("plot_ic_distribution", "ic_distribution.png"),
        ]:
            try:
                fig = getattr(viz, method)(ic_series_raw)
                path = charts_dir / fname
                fig.write_image(str(path))
                charts.append(path)
            except Exception as e:
                logger.debug("IC chart '%s' failed: %s", method, e)
        return charts

    @staticmethod
    def _plot_backtest_charts(
        viz: Any,
        charts_dir: Path,
        bt_df: pd.DataFrame | None,
    ) -> list[Path]:
        if bt_df is None or bt_df.empty:
            return []

        equity_col: str | None = None
        for col in bt_df.columns:
            low = col.lower()
            if "equity" in low or "cum_return" in low or "strategy" in low:
                equity_col = col
                break
        if equity_col is None:
            for col in bt_df.columns:
                if "return" in col.lower():
                    equity_col = col
                    break
        if equity_col is None:
            return []

        equity = bt_df[equity_col]
        if isinstance(equity, pd.DataFrame):
            equity = equity.iloc[:, 0]
        equity = equity.dropna()
        if equity.empty:
            return []

        charts: list[Path] = []
        for fn_name, fname in [
            ("plot_equity_curve", "equity_curve.png"),
            ("plot_drawdown", "drawdown.png"),
        ]:
            try:
                fig = getattr(viz, fn_name)(equity)
                path = charts_dir / fname
                fig.write_image(str(path))
                charts.append(path)
            except Exception as e:
                logger.debug("BT chart '%s' failed: %s", fn_name, e)
        return charts

    @staticmethod
    def _collect_attribution(attr_df: pd.DataFrame | None) -> dict[str, float]:
        if attr_df is None or attr_df.empty:
            return {}
        row = attr_df.iloc[0]
        if not isinstance(row, pd.Series):
            return {}
        result: dict[str, float] = {}
        for col in attr_df.columns:
            try:
                result[col] = float(row[col])
            except (TypeError, ValueError):
                continue
        return result

    @staticmethod
    def _row_to_float_dict(
        df: pd.DataFrame | None, skip_cols: set[str] | None = None
    ) -> dict[str, float]:
        if df is None or df.empty:
            return {}
        row = df.iloc[0]
        if not isinstance(row, pd.Series):
            return {}
        skip = skip_cols or set()
        result: dict[str, float] = {}
        for col in df.columns:
            if col in skip:
                continue
            try:
                result[col] = float(row[col])
            except (TypeError, ValueError):
                continue
        return result

    def _build_metrics(
        self,
        eval_df: pd.DataFrame | None,
        bt_df: pd.DataFrame | None,
        attribution_data: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        metrics: dict[str, dict[str, Any]] = {}

        eval_metrics = self._row_to_float_dict(eval_df, skip_cols={"ic_series"})
        if eval_metrics:
            metrics["Factor Eval"] = eval_metrics

        bt_metrics = self._row_to_float_dict(bt_df)
        if bt_metrics:
            metrics["Backtest"] = bt_metrics

        if attribution_data:
            metrics["Attribution"] = attribution_data

        return metrics

    def _generate_html(
        self,
        reporter: Any,
        metrics: dict[str, dict[str, Any]],
        all_charts: list[Path],
    ) -> Path:
        try:
            return reporter.generate(
                metrics=metrics,
                image_paths=all_charts,
                title="Pipeline Report",
                filename="report.html",
            )
        except Exception as e:
            logger.warning("HTML report generation failed: %s", e)
            path = self.output_dir / "report.html"
            path.write_text(
                "<html><body><p>Report generation failed.</p></body></html>",
                encoding="utf-8",
            )
            return path


__all__ = ["ReportPipelineComponent"]
