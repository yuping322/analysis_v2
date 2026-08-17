"""FactorVisualizer — unified entry point for all visualization.

Usage:
    viz = FactorVisualizer(output_dir="output/figures")

    # Single charts
    fig = viz.plot_ic_timeseries(ic_series)
    fig = viz.plot_backtest_report(backtest_result)

    # Bulk generation
    figs = viz.generate_all(data, preset="full")
    paths = viz.save_all(figs, fmt="png")
    html  = viz.to_html(figs, data)
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analysis_v2.visualization.theme import FONT_FAMILY


@dataclass
class FactorMetrics:
    """Standardized factor metrics for visualization."""

    name: str
    expression: str = ""
    category: str = ""
    grade: str = ""
    ic_mean: float = 0.0
    ic_ir: float = 0.0
    sharpe: float = 0.0
    ls_sharpe: float = 0.0
    max_drawdown: float = 0.0
    turnover: float = 0.0
    monotonicity: float = 0.0
    score: float = 0.0


@dataclass
class BacktestResult:
    """Backtest result container for visualization."""

    ls_returns: Any = None
    lo_returns: Any = None
    benchmark: Any = None
    ls_quintile: dict = field(default_factory=dict)
    ic: dict = field(default_factory=dict)
    dates: list = field(default_factory=list)


@dataclass
class AnalysisData:
    """Aggregated analysis data for bulk visualization."""

    factor_ic_series: Any = None
    factor_metrics: list = field(default_factory=list)
    backtest: Any = None
    correlation: Any = None
    strategies: list = field(default_factory=list)
    sentiment: dict = field(default_factory=dict)
    strategy_matrix: Any = None


class FactorVisualizer:
    """Unified visualization entry point delegating to charts submodules.

    Parameters
    ----------
    output_dir : str
        Directory to save generated figures into.
    engine : str
        Backend engine — ``"plotly"`` (default) or ``"matplotlib"``.
    theme : str
        Color scheme — ``"quantgpt"`` (default) or ``"default"``.
    """

    def __init__(
        self,
        output_dir: str = "output/figures",
        engine: str = "plotly",
        theme: str = "quantgpt",
    ):
        self.output_dir = Path(output_dir)
        self._engine = engine
        self._theme = theme

    # ------------------------------------------------------------------
    # IC Analysis
    # ------------------------------------------------------------------

    def plot_ic_timeseries(self, ic_series, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_ic_timeseries

        return plot_ic_timeseries(ic_series, engine=self._engine, **kwargs)

    def plot_ic_decay(self, ic_decay, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_ic_decay

        return plot_ic_decay(ic_decay, engine=self._engine, **kwargs)

    def plot_ic_distribution(self, ic_series, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_ic_distribution

        return plot_ic_distribution(ic_series, engine=self._engine, **kwargs)

    def plot_ic_heatmap(self, monthly_ic, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_ic_heatmap

        return plot_ic_heatmap(monthly_ic, engine=self._engine, **kwargs)

    def plot_ic_qq(self, ic_values, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_ic_qq

        return plot_ic_qq(ic_values, engine=self._engine, **kwargs)

    def plot_ic_autocorrelation(self, factor_ranks, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_ic_autocorrelation

        return plot_ic_autocorrelation(factor_ranks, engine=self._engine, **kwargs)

    def plot_rolling_ic_stability(self, rolling_ic, **kwargs):
        from analysis_v2.visualization.charts.factor_ic import plot_rolling_ic_stability

        return plot_rolling_ic_stability(rolling_ic, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Backtest Analysis
    # ------------------------------------------------------------------

    def plot_backtest_report(self, result, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_backtest_report

        return plot_backtest_report(result, engine=self._engine, **kwargs)

    def plot_equity_curve(self, equity, benchmark=None, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_equity_curve

        return plot_equity_curve(
            equity, benchmark=benchmark, engine=self._engine, **kwargs
        )

    def plot_drawdown(self, equity, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_drawdown

        return plot_drawdown(equity, engine=self._engine, **kwargs)

    def plot_quantile_returns(self, group_returns, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_quantile_returns

        return plot_quantile_returns(group_returns, engine=self._engine, **kwargs)

    def plot_monthly_returns(self, daily_rets, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_monthly_returns

        return plot_monthly_returns(daily_rets, engine=self._engine, **kwargs)

    def plot_rolling_metrics(self, returns, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_rolling_metrics

        return plot_rolling_metrics(returns, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def plot_correlation_heatmap(self, corr_matrix, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_correlation_heatmap

        return plot_correlation_heatmap(corr_matrix, engine=self._engine, **kwargs)

    def plot_factor_radar(self, scores, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_factor_radar

        return plot_factor_radar(scores, engine=self._engine, **kwargs)

    def plot_factor_radar_multi(self, factors_dict, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_factor_radar_multi

        return plot_factor_radar_multi(factors_dict, engine=self._engine, **kwargs)

    def plot_metrics_comparison(self, metrics, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_metrics_comparison

        return plot_metrics_comparison(metrics, engine=self._engine, **kwargs)

    def plot_industry_returns(self, industry_returns, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_industry_returns

        return plot_industry_returns(industry_returns, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Strategy Analysis
    # ------------------------------------------------------------------

    def plot_strategy_nav(self, strategies, **kwargs):
        from analysis_v2.visualization.charts.strategy import plot_strategy_nav

        return plot_strategy_nav(strategies, engine=self._engine, **kwargs)

    def plot_strategy_comparison(self, jq_data, jk2bt_data, **kwargs):
        from analysis_v2.visualization.charts.strategy import plot_strategy_comparison

        return plot_strategy_comparison(
            jq_data, jk2bt_data, engine=self._engine, **kwargs
        )

    def plot_strategy_metrics(self, metrics, **kwargs):
        from analysis_v2.visualization.charts.strategy import plot_strategy_metrics

        return plot_strategy_metrics(metrics, engine=self._engine, **kwargs)

    def plot_correlation_bar(self, correlations, **kwargs):
        from analysis_v2.visualization.charts.strategy import plot_correlation_bar

        return plot_correlation_bar(correlations, engine=self._engine, **kwargs)

    def plot_strategy_matrix(self, matrix_df, **kwargs):
        from analysis_v2.visualization.charts.strategy import plot_strategy_matrix

        return plot_strategy_matrix(matrix_df, engine=self._engine, **kwargs)

    def plot_market_sentiment(self, sentiment_data, **kwargs):
        from analysis_v2.visualization.charts.strategy import plot_market_sentiment

        return plot_market_sentiment(sentiment_data, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Research Reports
    # ------------------------------------------------------------------

    def plot_score_bar(self, factors, **kwargs):
        from analysis_v2.visualization.charts.research import plot_score_bar

        return plot_score_bar(factors, engine=self._engine, **kwargs)

    def plot_grade_pie(self, factors, **kwargs):
        from analysis_v2.visualization.charts.research import plot_grade_pie

        return plot_grade_pie(factors, engine=self._engine, **kwargs)

    def plot_sharpe_comparison(self, strategies, **kwargs):
        from analysis_v2.visualization.charts.research import plot_sharpe_comparison

        return plot_sharpe_comparison(strategies, engine=self._engine, **kwargs)

    def plot_ref_vs_actual(self, strategies, **kwargs):
        from analysis_v2.visualization.charts.research import plot_ref_vs_actual

        return plot_ref_vs_actual(strategies, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Trade Analysis
    # ------------------------------------------------------------------

    def plot_trade_pnl_distribution(self, pnls, **kwargs):
        from analysis_v2.visualization.charts.trade import plot_trade_pnl_distribution

        return plot_trade_pnl_distribution(pnls, engine=self._engine, **kwargs)

    def plot_duration_vs_pnl(self, durations, pnls, labels=None, **kwargs):
        from analysis_v2.visualization.charts.trade import plot_duration_vs_pnl

        return plot_duration_vs_pnl(
            durations, pnls, labels=labels, engine=self._engine, **kwargs
        )

    def plot_exit_reason_pie(self, exit_reasons, **kwargs):
        from analysis_v2.visualization.charts.trade import plot_exit_reason_pie

        return plot_exit_reason_pie(exit_reasons, engine=self._engine, **kwargs)

    def plot_returns_distribution(self, returns, **kwargs):
        from analysis_v2.visualization.charts.trade import plot_returns_distribution

        return plot_returns_distribution(returns, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Rolling Returns (Backtest)
    # ------------------------------------------------------------------

    def plot_rolling_returns(self, equity, **kwargs):
        from analysis_v2.visualization.charts.backtest import plot_rolling_returns

        return plot_rolling_returns(equity, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Comparison Overlays
    # ------------------------------------------------------------------

    def plot_turnover_comparison(self, df1, df2, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_turnover_comparison

        return plot_turnover_comparison(df1, df2, engine=self._engine, **kwargs)

    def plot_drawdown_comparison(self, df1, df2, **kwargs):
        from analysis_v2.visualization.charts.comparison import plot_drawdown_comparison

        return plot_drawdown_comparison(df1, df2, engine=self._engine, **kwargs)

    def plot_method_metrics_comparison(self, df1, df2, **kwargs):
        from analysis_v2.visualization.charts.comparison import (
            plot_method_metrics_comparison,
        )

        return plot_method_metrics_comparison(df1, df2, engine=self._engine, **kwargs)

    # ------------------------------------------------------------------
    # Batch Operations
    # ------------------------------------------------------------------

    # Preset definitions: mapping from preset name to list of method names
    _PRESETS: dict[str, list[str]] = {
        "full": [
            "ic_timeseries",
            "ic_decay",
            "ic_distribution",
            "ic_heatmap",
            "ic_qq",
            "ic_autocorrelation",
            "rolling_ic_stability",
            "equity_curve",
            "drawdown",
            "quantile_returns",
            "monthly_returns",
            "rolling_metrics",
            "correlation_heatmap",
            "factor_radar",
            "factor_radar_multi",
            "metrics_comparison",
            "industry_returns",
            "strategy_nav",
            "strategy_metrics",
            "score_bar",
            "grade_pie",
            "sharpe_comparison",
        ],
        "ic": [
            "ic_timeseries",
            "ic_decay",
            "ic_distribution",
            "ic_heatmap",
            "ic_qq",
            "ic_autocorrelation",
            "rolling_ic_stability",
        ],
        "backtest": [
            "equity_curve",
            "drawdown",
            "quantile_returns",
            "monthly_returns",
            "rolling_metrics",
        ],
        "comparison": [
            "correlation_heatmap",
            "factor_radar",
            "factor_radar_multi",
            "metrics_comparison",
            "industry_returns",
        ],
        "strategy": [
            "strategy_nav",
            "strategy_metrics",
            "correlation_bar",
            "strategy_matrix",
            "market_sentiment",
        ],
        "research": [
            "score_bar",
            "grade_pie",
            "sharpe_comparison",
            "ref_vs_actual",
        ],
        "quick": [
            "ic_timeseries",
            "equity_curve",
            "quantile_returns",
            "score_bar",
        ],
    }

    def _build_preset_charts(self, data: AnalysisData, preset: str) -> dict[str, Any]:
        """Build a dict mapping chart name -> Figure for the given preset.

        Parameters
        ----------
        data : AnalysisData
            Container with all input data.
        preset : str
            Preset name — one of ``"full"``, ``"ic"``, ``"backtest"``,
            ``"comparison"``, ``"strategy"``, ``"research"``, ``"quick"``.

        Returns
        -------
        dict[str, Figure]
            Mapping of chart name to plotly/matplotlib figure.
        """
        chart_names = self._PRESETS.get(preset, self._PRESETS["full"])
        figs: dict[str, Any] = {}

        # Build a lookup so we only import what is needed
        _IC_SERIES_NEEDED = any(
            n
            in (
                "ic_timeseries",
                "ic_decay",
                "ic_distribution",
                "ic_heatmap",
                "ic_qq",
                "ic_autocorrelation",
                "rolling_ic_stability",
            )
            for n in chart_names
        )
        _BACKTEST_NEEDED = any(
            n
            in (
                "backtest_report",
                "equity_curve",
                "drawdown",
                "quantile_returns",
                "monthly_returns",
                "rolling_metrics",
            )
            for n in chart_names
        )
        _COMPARISON_NEEDED = any(
            n
            in (
                "correlation_heatmap",
                "factor_radar",
                "factor_radar_multi",
                "metrics_comparison",
                "industry_returns",
            )
            for n in chart_names
        )
        _STRATEGY_NEEDED = any(
            n
            in (
                "strategy_nav",
                "strategy_comparison",
                "strategy_metrics",
                "correlation_bar",
                "strategy_matrix",
                "market_sentiment",
            )
            for n in chart_names
        )
        _RESEARCH_NEEDED = any(
            n in ("score_bar", "grade_pie", "sharpe_comparison", "ref_vs_actual")
            for n in chart_names
        )

        if _IC_SERIES_NEEDED and data.factor_ic_series is not None:
            from analysis_v2.visualization.charts.factor_ic import (
                plot_ic_autocorrelation as _ic_autocorr,
            )
            from analysis_v2.visualization.charts.factor_ic import (
                plot_ic_decay as _ic_decay,
            )
            from analysis_v2.visualization.charts.factor_ic import (
                plot_ic_distribution as _ic_dist,
            )
            from analysis_v2.visualization.charts.factor_ic import (
                plot_ic_heatmap as _ic_heatmap,
            )
            from analysis_v2.visualization.charts.factor_ic import (
                plot_ic_qq as _ic_qq,
            )
            from analysis_v2.visualization.charts.factor_ic import (
                plot_ic_timeseries as _ic_ts,
            )
            from analysis_v2.visualization.charts.factor_ic import (
                plot_rolling_ic_stability as _ic_stab,
            )

            _ic_fn_map = {
                "ic_timeseries": lambda eng=self._engine, d=data: _ic_ts(
                    d.factor_ic_series, engine=eng
                ),
                "ic_decay": lambda eng=self._engine, d=data: _ic_decay(
                    d.factor_ic_series, engine=eng
                ),
                "ic_distribution": lambda eng=self._engine, d=data: _ic_dist(
                    d.factor_ic_series, engine=eng
                ),
                "ic_heatmap": lambda eng=self._engine, d=data: _ic_heatmap(
                    d.factor_ic_series, engine=eng
                ),
                "ic_qq": lambda eng=self._engine, d=data: _ic_qq(
                    d.factor_ic_series, engine=eng
                ),
                "ic_autocorrelation": lambda eng=self._engine, d=data: _ic_autocorr(
                    d.factor_ic_series, engine=eng
                ),
                "rolling_ic_stability": lambda eng=self._engine, d=data: _ic_stab(
                    d.factor_ic_series, engine=eng
                ),
            }
            for name in chart_names:
                if name in _ic_fn_map and name not in figs:
                    try:
                        fig = _ic_fn_map[name]()
                        if fig is not None:
                            figs[name] = fig
                    except Exception:
                        pass

        if _BACKTEST_NEEDED and data.backtest is not None:
            from analysis_v2.visualization.charts.backtest import (
                plot_backtest_report as _bt_report,
            )
            from analysis_v2.visualization.charts.backtest import (
                plot_drawdown as _bt_dd,
            )
            from analysis_v2.visualization.charts.backtest import (
                plot_equity_curve as _bt_equity,
            )
            from analysis_v2.visualization.charts.backtest import (
                plot_monthly_returns as _bt_monthly,
            )
            from analysis_v2.visualization.charts.backtest import (
                plot_quantile_returns as _bt_quantile,
            )
            from analysis_v2.visualization.charts.backtest import (
                plot_rolling_metrics as _bt_rolling,
            )

            _bt_fn_map = {
                "backtest_report": lambda eng=self._engine, d=data: _bt_report(
                    d.backtest, engine=eng
                ),
                "equity_curve": lambda eng=self._engine, d=data: _bt_equity(
                    getattr(d.backtest, "ls_returns", None), engine=eng
                ),
                "drawdown": lambda eng=self._engine, d=data: _bt_dd(
                    getattr(d.backtest, "ls_returns", None), engine=eng
                ),
                "quantile_returns": lambda eng=self._engine, d=data: _bt_quantile(
                    getattr(d.backtest, "ls_quintile", None), engine=eng
                ),
                "monthly_returns": lambda eng=self._engine, d=data: _bt_monthly(
                    getattr(d.backtest, "ls_returns", None), engine=eng
                ),
                "rolling_metrics": lambda eng=self._engine, d=data: _bt_rolling(
                    getattr(d.backtest, "ls_returns", None), engine=eng
                ),
            }
            for name in chart_names:
                if name in _bt_fn_map and name not in figs:
                    try:
                        fig = _bt_fn_map[name]()
                        if fig is not None:
                            figs[name] = fig
                    except Exception:
                        pass

        if _COMPARISON_NEEDED and data.correlation is not None:
            from analysis_v2.visualization.charts.comparison import (
                plot_correlation_heatmap as _cmp_corr,
            )
            from analysis_v2.visualization.charts.comparison import (
                plot_factor_radar as _cmp_radar,
            )
            from analysis_v2.visualization.charts.comparison import (
                plot_factor_radar_multi as _cmp_radar_m,
            )
            from analysis_v2.visualization.charts.comparison import (
                plot_industry_returns as _cmp_ind,
            )
            from analysis_v2.visualization.charts.comparison import (
                plot_metrics_comparison as _cmp_metrics,
            )

            _cmp_fn_map = {
                "correlation_heatmap": lambda eng=self._engine, d=data: _cmp_corr(
                    d.correlation, engine=eng
                ),
                "factor_radar": lambda eng=self._engine, d=data: (
                    _cmp_radar(
                        d.factor_metrics[0].__dict__ if d.factor_metrics else {},
                        engine=eng,
                    )
                    if d.factor_metrics
                    else None
                ),
                "factor_radar_multi": lambda eng=self._engine, d=data: (
                    _cmp_radar_m(
                        {fm.name: fm.__dict__ for fm in d.factor_metrics}, engine=eng
                    )
                    if d.factor_metrics
                    else None
                ),
                "metrics_comparison": lambda eng=self._engine, d=data: (
                    _cmp_metrics(d.factor_metrics, engine=eng)
                    if d.factor_metrics
                    else None
                ),
                "industry_returns": lambda eng=self._engine, d=data: _cmp_ind(
                    d.correlation, engine=eng
                ),
            }
            for name in chart_names:
                if name in _cmp_fn_map and name not in figs:
                    try:
                        fig = _cmp_fn_map[name]()
                        if fig is not None:
                            figs[name] = fig
                    except Exception:
                        pass

        if _STRATEGY_NEEDED and data.strategies:
            from analysis_v2.visualization.charts.strategy import (
                plot_correlation_bar as _st_corr,
            )
            from analysis_v2.visualization.charts.strategy import (
                plot_market_sentiment as _st_sent,
            )
            from analysis_v2.visualization.charts.strategy import (
                plot_strategy_matrix as _st_matrix,
            )
            from analysis_v2.visualization.charts.strategy import (
                plot_strategy_metrics as _st_metrics,
            )
            from analysis_v2.visualization.charts.strategy import (
                plot_strategy_nav as _st_nav,
            )

            _st_fn_map = {
                "strategy_nav": lambda eng=self._engine, d=data: _st_nav(
                    d.strategies, engine=eng
                ),
                "strategy_metrics": lambda eng=self._engine, d=data: _st_metrics(
                    d.strategies, engine=eng
                ),
                "correlation_bar": lambda eng=self._engine, d=data: _st_corr(
                    d.strategies, engine=eng
                ),
                "market_sentiment": lambda eng=self._engine, d=data: _st_sent(
                    d.sentiment, engine=eng
                ),
                "strategy_matrix": lambda eng=self._engine, d=data: _st_matrix(
                    d.strategy_matrix, engine=eng
                ),
            }
            for name in chart_names:
                if name in _st_fn_map and name not in figs:
                    try:
                        fig = _st_fn_map[name]()
                        if fig is not None:
                            figs[name] = fig
                    except Exception:
                        pass

        if _RESEARCH_NEEDED and data.factor_metrics:
            from analysis_v2.visualization.charts.research import (
                plot_grade_pie as _res_pie,
            )
            from analysis_v2.visualization.charts.research import (
                plot_ref_vs_actual as _res_ref,
            )
            from analysis_v2.visualization.charts.research import (
                plot_score_bar as _res_score,
            )
            from analysis_v2.visualization.charts.research import (
                plot_sharpe_comparison as _res_sharpe,
            )

            _res_fn_map = {
                "score_bar": lambda eng=self._engine, d=data: _res_score(
                    d.factor_metrics, engine=eng
                ),
                "grade_pie": lambda eng=self._engine, d=data: _res_pie(
                    d.factor_metrics, engine=eng
                ),
                "sharpe_comparison": lambda eng=self._engine, d=data: _res_sharpe(
                    d.factor_metrics, engine=eng
                ),
                "ref_vs_actual": lambda eng=self._engine, d=data: _res_ref(
                    d.factor_metrics, engine=eng
                ),
            }
            for name in chart_names:
                if name in _res_fn_map and name not in figs:
                    try:
                        fig = _res_fn_map[name]()
                        if fig is not None:
                            figs[name] = fig
                    except Exception:
                        pass

        if "strategy_comparison" in chart_names and data.backtest is not None:
            from analysis_v2.visualization.charts.strategy import (
                plot_strategy_comparison as _st_comp,
            )

            try:
                fig = _st_comp(data.backtest, {}, engine=self._engine)
                if fig is not None:
                    figs["strategy_comparison"] = fig
            except Exception:
                pass

        return figs

    def generate_all(
        self,
        data: AnalysisData,
        preset: str = "full",
    ) -> dict[str, Any]:
        """Generate all charts for the given preset.

        Parameters
        ----------
        data : AnalysisData
            Container with all input data.
        preset : str
            Preset name. One of ``"full"``, ``"ic"``, ``"backtest"``,
            ``"comparison"``, ``"strategy"``, ``"research"``, ``"quick"``.

        Returns
        -------
        dict[str, Figure]
            Mapping of chart name to figure object.
        """
        return self._build_preset_charts(data, preset)

    def save_all(
        self,
        figures: dict[str, Any],
        fmt: str = "png",
    ) -> list[Path]:
        """Save all figures in *figures* to ``self.output_dir``.

        Parameters
        ----------
        figures : dict[str, Figure]
            Mapping of chart name to figure object.
        fmt : str
            Output format — ``"png"``, ``"html"`` (plotly only),
            ``"pdf"``, ``"svg"``.

        Returns
        -------
        list[Path]
            List of saved file paths.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []

        for name, fig in figures.items():
            if fig is None:
                continue
            path = self.output_dir / f"{name}.{fmt}"

            try:
                if fmt == "html":
                    self._save_fig_html(fig, path)
                else:
                    self._save_fig_image(fig, path, fmt)
                saved.append(path)
            except Exception:
                # If the primary engine fails, try falling back
                try:
                    path = self.output_dir / f"{name}_fallback.{fmt}"
                    self._save_fig_fallback(fig, path, fmt)
                    saved.append(path)
                except Exception:
                    pass

        return saved

    def _save_fig_html(self, fig: Any, path: Path) -> None:
        if hasattr(fig, "write_html"):
            fig.write_html(str(path))
        else:
            import matplotlib.pyplot as plt

            fig.savefig(path, format="png", dpi=100, bbox_inches="tight")
            plt.close(fig)

    def _save_fig_image(self, fig: Any, path: Path, fmt: str) -> None:
        if hasattr(fig, "write_image"):
            fig.write_image(str(path), format=fmt, width=1200, height=700, scale=2)
        else:
            import matplotlib.pyplot as plt

            fig.savefig(path, format=fmt, dpi=100, bbox_inches="tight")
            plt.close(fig)

    def _save_fig_fallback(self, fig: Any, path: Path, fmt: str) -> None:
        import matplotlib.pyplot as plt

        fig.savefig(path, format=fmt, dpi=100, bbox_inches="tight")
        plt.close(fig)

    def to_html(self, figures: dict[str, Any], data: AnalysisData | None = None) -> str:
        """Render all figures into a standalone HTML report.

        Parameters
        ----------
        figures : dict[str, Figure]
            Mapping of chart name to figure.
        data : AnalysisData | None
            Optional data container for summary tables.

        Returns
        -------
        str
            Complete HTML document as a string.
        """
        sections: list[str] = []

        sections.append(
            """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Factor Visualization Report</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { font-family:"""
             f" {FONT_FAMILY}, -apple-system, BlinkMacSystemFont, sans-serif;"
             """ background:#f5f5f5; color:#333; line-height:1.6; padding:20px; }
  .container { max-width:1400px; margin:0 auto; background:white; border-radius:8px; box-shadow:0 2px 10px rgba(0,0,0,0.1); padding:30px; }
  h1 { text-align:center; color:#2c3e50; margin-bottom:10px; font-size:28px; }
  .subtitle { text-align:center; color:#7f8c8d; margin-bottom:30px; font-size:14px; }
  .chart-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(600px,1fr)); gap:20px; margin-top:20px; }
  .chart-item { background:#fafafa; border-radius:6px; padding:15px; text-align:center; }
  .chart-item h3 { margin-bottom:10px; color:#2c3e50; font-size:14px; text-transform:capitalize; }
  .chart-item img, .chart-item svg { max-width:100%; height:auto; border-radius:4px; }
  table { width:100%; border-collapse:collapse; margin:16px 0; font-size:13px; }
  th { background:#3498db; color:white; padding:12px; text-align:left; font-weight:600; }
  td { padding:10px 12px; border-bottom:1px solid #ecf0f1; }
  tr:hover { background:#f8f9fa; }
  .summary-section { margin-bottom:30px; }
  .summary-section h2 { color:#34495e; margin-bottom:15px; padding-bottom:10px; border-bottom:2px solid #3498db; }
</style>
</head>
<body>
<div class="container">
<h1>Factor Visualization Report</h1>
"""
        )

        if data is not None and data.factor_metrics:
            sections.append(
                '<div class="summary-section"><h2>Factor Summary</h2><table>'
            )
            sections.append(
                "<tr><th>Name</th><th>Grade</th><th>IC Mean</th><th>IC IR</th>"
                "<th>Sharpe</th><th>Max DD</th><th>Score</th></tr>"
            )
            for fm in data.factor_metrics:
                sections.append(
                    f"<tr><td>{fm.name}</td><td>{fm.grade}</td>"
                    f"<td>{fm.ic_mean:.4f}</td><td>{fm.ic_ir:.4f}</td>"
                    f"<td>{fm.sharpe:.4f}</td><td>{fm.max_drawdown:.4f}</td>"
                    f"<td>{fm.score:.4f}</td></tr>"
                )
            sections.append("</table></div>")

        sections.append('<div class="chart-grid">')

        for name, fig in figures.items():
            if fig is None:
                continue
            display_name = name.replace("_", " ").title()
            sections.append(f'<div class="chart-item"><h3>{display_name}</h3>')

            try:
                html_str = self._fig_to_embed_html(fig)
                sections.append(html_str)
            except Exception:
                sections.append('<p style="color:red">Chart render error</p>')

            sections.append("</div>")

        sections.append("</div></div></body></html>")
        return "\n".join(sections)

    def _fig_to_embed_html(self, fig: Any) -> str:
        """Convert a figure to an embeddable HTML snippet.

        For plotly figures, embeds the full interactive HTML.
        For matplotlib figures, embeds a base64 PNG.
        """
        if hasattr(fig, "to_html"):
            return fig.to_html(
                include_plotlyjs=False,
                full_html=False,
                default_width="100%",
                default_height="500px",
            )
        buf = io.BytesIO()
        import matplotlib.pyplot as plt

        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return f'<img src="data:image/png;base64,{b64}" style="max-width:100%;">'

    def _resolve_engine(self) -> str:
        """Resolve the active engine, falling back if the preferred one is unavailable."""
        if self._engine == "plotly":
            try:
                import plotly  # noqa: F401

                return "plotly"
            except ImportError:
                return "matplotlib"
        return self._engine
