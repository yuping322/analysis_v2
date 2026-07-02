"""alpha_lab pipeline — GA mining → evaluation → A+ grading → backtest → report."""

from analysis_v2.ml.platform.pipeline.alpha_lab.runner import (
    AlphaLabPipeline,
    AlphaLabResult,
)

__all__ = ["AlphaLabPipeline", "AlphaLabResult"]
