"""analysis_v2.evaluation.market_assessment — 市场评估标准化程序"""
from __future__ import annotations

DIMENSION_8: list[str] = ["Defense", "Alpha", "SMB", "Theme",
                          "CashFlow", "Leverage", "Efficiency", "Liquidity"]
DIMENSION_13: list[str] = ["Defense", "Alpha", "SMB", "Theme", "Activity", "Oscillator",
                           "Growth", "Leverage", "Accounting", "Liquidity",
                           "Efficiency", "CashFlow", "Analyst"]
DIMENSION_DEPRECATED: list[str] = ["Activity", "Oscillator", "Growth", "Accounting", "Analyst"]

__all__ = ["DIMENSION_8", "DIMENSION_13", "DIMENSION_DEPRECATED"]
