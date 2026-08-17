"""ThresholdSignalComponent — pure threshold-based signal generator.

NOT an adapter: timing_engine.TimingEngine.scan() requires per-symbol
StrategyConfig + registered signals + tick/bar-level orchestration,
which cannot be driven by date×symbol factor panels from Context.

This component implements a simple percentile-threshold signal generator
that converts factor/synthesis scores into BUY/SELL/HOLD decisions.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

logger = logging.getLogger(__name__)


class ThresholdSignalComponent(ComponentBase):
    """Convert factor/synthesis scores into BUY/SELL/HOLD signals.

    Reads a ``scores`` panel (date×symbol) from Context and generates
    timing signals using cross-sectional percentile thresholds.

    For each date cross-section:
      - score > upper_threshold → BUY
      - score < lower_threshold → SELL
      - otherwise → HOLD

    Note: This is not an adapter for TimingEngine. See TimingEngineScanAdapter
    (back in timing_adapter.py) for a wrapper of ``TimingEngine.scan()``.
    """

    meta = ComponentMeta(
        name="threshold_signal",
        category="timing",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=(),
        description="Threshold-based BUY/SELL/HOLD signal from score percentiles",
    )

    def __init__(
        self,
        upper_threshold: float = 0.7,
        lower_threshold: float = 0.3,
        min_stocks: int = 10,
        output_panel_name: str = "timing_signals",
    ):
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.min_stocks = min_stocks
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        scores = None
        for name in ("scores", "alpha_linear", "composite_score", "factor_panel"):
            try:
                scores = ctx.panel(name)
                break
            except KeyError:
                continue

        if scores is None or (isinstance(scores, pd.DataFrame) and scores.empty):
            logger.warning("No score panel found in Context")
            return pd.DataFrame()

        if isinstance(scores.index, pd.DatetimeIndex):
            long_scores = scores.stack().reset_index()
            long_scores.columns = ["date", "symbol", "score"]
        else:
            long_scores = scores.reset_index()
            rename = {}
            for col in long_scores.columns:
                if col in ("level_0", "trade_date", "datetime"):
                    rename[col] = "date"
                if col in ("level_1", "instrument", "stock_id"):
                    rename[col] = "symbol"
            long_scores = long_scores.rename(columns=rename)

        if "score" not in long_scores.columns:
            numeric_cols = long_scores.select_dtypes(include=["number"]).columns
            if len(numeric_cols) >= 1:
                score_col = [c for c in numeric_cols if c not in ("date",)][0]
                long_scores = long_scores.rename(columns={score_col: "score"})

        long_scores["pct_rank"] = long_scores.groupby("date")["score"].rank(pct=True)

        signals = []
        for _date, group in long_scores.groupby("date"):
            valid = group.dropna(subset=["pct_rank"])
            if len(valid) < self.min_stocks:
                continue

            buy = valid[valid["pct_rank"] >= self.upper_threshold].copy()
            buy["action"] = "BUY"
            buy["confidence"] = buy["pct_rank"]

            sell = valid[valid["pct_rank"] <= self.lower_threshold].copy()
            sell["action"] = "SELL"
            sell["confidence"] = 1.0 - sell["pct_rank"]

            signals.append(buy)
            signals.append(sell)

        if not signals:
            return pd.DataFrame()

        result = pd.concat(signals, ignore_index=True)
        result = result[["date", "symbol", "action", "confidence", "score", "pct_rank"]]
        logger.info("ThresholdSignalComponent: %d signals generated", len(result))
        return result
