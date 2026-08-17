"""VisualizationAdapter — wraps analysis_v2.visualization as PERIPHERY Components.

Lifecycle.PERIPHERY: no caching, errors don't block pipeline, opt-in only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.config import TEMP_VIZ_DIR

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

logger = logging.getLogger(__name__)


class ICVisualizationComponent(ComponentBase):
    """Generate IC timeseries and distribution charts.

    Reads ``eval_result`` panel from Context (produced by FactorEvalAdapter),
    generates IC charts via analysis_v2.visualization.

    IC computation is NOT done here — that responsibility belongs to
    FactorEvalAdapter upstream.

    PERIPHERY: no caching, errors skipped silently.
    """

    meta = ComponentMeta(
        name="ic_visualization",
        category="visualization",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description="Generate IC analysis charts (PERIPHERY, opt-in)",
    )

    def __init__(self, output_dir: str | None = None):
        self.output_dir = Path(output_dir if output_dir is not None else TEMP_VIZ_DIR)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.visualization import FactorVisualizer

        self.output_dir.mkdir(parents=True, exist_ok=True)
        viz = FactorVisualizer(output_dir=str(self.output_dir))

        ic_series: pd.Series | None = None

        if ctx.has_panel("eval_result"):
            result = ctx.panel("eval_result")
            if result is not None and not result.empty:
                if "ic_series" in result.columns:
                    col = result["ic_series"]
                    ic_series = col if isinstance(col, pd.Series) else pd.Series(col)
                elif "ic" in result.columns:
                    ic_series = pd.Series(result["ic"])

        if ic_series is None or ic_series.empty:
            logger.warning(
                "ICVisualizationComponent: no eval_result with IC series — IC computation belongs to FactorEvalAdapter upstream"
            )
            return pd.DataFrame()

        if len(ic_series) < 5:
            return pd.DataFrame()

        charts: list[str] = []
        for plot_name, args, fname in [
            ("plot_ic_timeseries", (ic_series,), "ic_timeseries.png"),
            ("plot_ic_distribution", (ic_series,), "ic_distribution.png"),
        ]:
            try:
                fig = getattr(viz, plot_name)(*args)
                path = str(self.output_dir / fname)
                fig.write_image(path)
                charts.append(path)
            except Exception as e:
                logger.debug("%s failed: %s", plot_name, e)

        if not charts:
            return pd.DataFrame()

        return pd.DataFrame([{"ic_charts": ",".join(charts)}])


class BacktestVisualizationComponent(ComponentBase):
    """Generate backtest equity curve and drawdown charts.

    Reads ``backtest_result`` from Context.
    PERIPHERY: no caching, errors skipped silently.
    """

    meta = ComponentMeta(
        name="backtest_visualization",
        category="visualization",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=(),
        description="Generate backtest equity/drawdown charts (PERIPHERY)",
    )

    def __init__(self, output_dir: str | None = None):
        self.output_dir = Path(output_dir if output_dir is not None else TEMP_VIZ_DIR)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.visualization import plot_drawdown_curve, plot_equity_curve

        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not ctx.has_panel("backtest_result"):
            return pd.DataFrame()
        result = ctx.panel("backtest_result")
        if result is None or result.empty:
            return pd.DataFrame()

        equity_col: str | None = None
        for col in result.columns:
            low = col.lower()
            if "equity" in low or "cum_return" in low or "strategy" in low:
                equity_col = col
                break
        if equity_col is None:
            for col in result.columns:
                if "return" in col.lower():
                    equity_col = col
                    break

        if equity_col is None:
            return pd.DataFrame()

        equity = result[equity_col]
        if isinstance(equity, pd.DataFrame):
            equity = equity.iloc[:, 0]
        equity = equity.dropna()
        if equity.empty:
            return pd.DataFrame()

        charts: list[str] = []
        for fn, args, fname in [
            (plot_equity_curve, (equity,), "equity_curve.png"),
            (plot_drawdown_curve, (equity,), "drawdown_curve.png"),
        ]:
            try:
                fig = fn(*args)
                path = str(self.output_dir / fname)
                fig.write_image(path)
                charts.append(path)
            except Exception as e:
                logger.debug("%s failed: %s", fn.__name__, e)

        if not charts:
            return pd.DataFrame()

        return pd.DataFrame([{"charts": ",".join(charts)}])
