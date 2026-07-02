"""FactorBacktestComponent — A+ 因子分档回测 Component。

依赖面板: a_plus_scores, factor_panel, close_panel
产出面板: backtest_results (回测指标表)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.backtest_runner import run_backtest
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def _compute_avg_ic(score_row: pd.Series) -> float:
    """从平坦化的 a_plus_scores 行中提取各期 IC 均值后取平均。"""
    ic_values = []
    for col, val in score_row.items():
        if col.startswith("ic_mean_") and val is not None and val != "":
            try:
                ic_values.append(float(val))
            except (ValueError, TypeError):
                continue
    return float(pd.Series(ic_values).mean()) if ic_values else 0.0


class FactorBacktestComponent(ComponentBase):
    """对 A+ 因子做分档回测，求值后取真实 close 计算。"""

    meta = ComponentMeta(
        name="factor_backtest",
        category="backtesting",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("a_plus_scores", "factor_panel", "close_panel"),
        description="Backtest top A+ factors with quantile portfolios",
    )

    def __init__(self, top_k: int = 10, n_quantiles: int = 5):
        self.top_k = top_k
        self.n_quantiles = n_quantiles

    def __call__(self, ctx: Context) -> pd.DataFrame:
        scores = ctx.panel("a_plus_scores")
        fp = ctx.panel("factor_panel")
        cp = ctx.panel("close_panel")

        a_plus = scores[scores["is_a_plus"] == True].head(self.top_k)
        c_w = cp["close"].unstack(level=1)

        rows = []
        for _, row in a_plus.iterrows():
            expr = row.get("expression", "")
            name = row.get("name", "")
            f_w = safe_eval_factor(expr, fp)
            if f_w is None:
                continue
            avg_ic = _compute_avg_ic(row)
            if avg_ic < 0:
                f_w = -f_w
            bt = run_backtest(name, expr, f_w, c_w, n_quantiles=self.n_quantiles)
            rows.append(bt.to_dict())

        logger.info("Backtested %d A+ factors", len(rows))
        return pd.DataFrame(rows)
