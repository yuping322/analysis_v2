"""SignalGateAdapter — bridges analysis_v2.signals with platform GateConditions.

Converts SignalBase.detect() output into GateCondition objects usable by
GatedCompositeBuilder and the synthesis pipeline.

Use cases:
  1. Use a MACrossSignal as a regime gate: only apply momentum factor when signal is BUY
  2. Use RSRSSignal as a risk gate: reduce factor weights when signal warns
  3. Composite gates: require N-of-M signals to confirm before activating factors
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

logger = logging.getLogger(__name__)


@dataclass
class GateCondition:
    """A gate condition: factor is active only when condition is met."""

    signal_name: str
    operator: str  # "gt", "lt", "eq", "between"
    threshold: float | tuple[float, float]
    direction: str = "buy"  # "buy", "sell", "both"


class SignalGateBridge:
    """Convert SignalBase outputs to GateCondition evaluations.

    Usage:
        bridge = SignalGateBridge()
        macd_gate = GateCondition("macd_cross", "gt", 0, "buy")
        is_open = bridge.evaluate(macd_gate, signal_df)
    """

    @staticmethod
    def evaluate(
        condition: GateCondition,
        signal_df: pd.DataFrame,
    ) -> pd.Series:
        """Evaluate a GateCondition against a signal DataFrame.

        Args:
            condition: The gate condition to evaluate.
            signal_df: DataFrame from SignalBase.detect() with columns
                      [date, type, direction, strength, metadata].

        Returns:
            pd.Series(bool): True where gate is open.
        """
        if signal_df is None or signal_df.empty:
            return pd.Series(dtype=bool)

        filtered = signal_df
        if "type" in filtered.columns:
            filtered = filtered[
                filtered["type"].str.contains(
                    condition.signal_name, case=False, na=False
                )
            ]

        if "direction" in filtered.columns and condition.direction != "both":
            filtered = filtered[
                filtered["direction"].str.lower() == condition.direction.lower()
            ]

        if filtered.empty:
            return pd.Series(dtype=bool)

        strength = (
            filtered["strength"]
            if "strength" in filtered.columns
            else pd.Series(dtype=float)
        )

        if condition.operator == "gt":
            return strength > condition.threshold
        if condition.operator == "lt":
            return strength < condition.threshold
        if condition.operator == "eq":
            return strength == condition.threshold
        if condition.operator == "between":
            lo, hi = condition.threshold  # type: ignore[misc]
            return (strength >= lo) & (strength <= hi)
        logger.warning("Unknown operator: %s", condition.operator)
        return pd.Series(dtype=bool)


class SignalGateComponent(ComponentBase):
    """Evaluate signal-based gates and output gate status.

    Reads market_data from Context, runs registered SignalBase detectors,
    evaluates GateConditions, and outputs a gate_status panel.

    Configuration:
        gates: list of (GateCondition, signal_class) pairs.

    Usage:
        from analysis_v2.signals import MACrossSignal, RSRSSignal

        component = SignalGateComponent(gates=[
            (GateCondition("ma_cross", "gt", 0, "buy"), MACrossSignal(fast=5, slow=20)),
            (GateCondition("rsrs", "gt", 0.5, "buy"), RSRSSignal()),
        ])
        gate_status = component(ctx)
    """

    meta = ComponentMeta(
        name="signal_gate",
        category="rules",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("market_data",),
        description="Evaluate signal-based gate conditions from analysis_v2.signals",
    )

    def __init__(
        self,
        gates: list[tuple[GateCondition, Any]] | None = None,
        output_panel_name: str = "gate_status",
    ):
        self.gates = gates or []
        self.output_panel_name = output_panel_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        try:
            market_data = ctx.panel("market_data")
        except KeyError:
            logger.warning("SignalGateComponent needs market_data")
            return pd.DataFrame()

        results = {}
        for condition, signal_class in self.gates:
            try:
                signal = signal_class
                if isinstance(signal, type):
                    signal = signal()

                # detect() signature: detect(self, symbol, end_date=None)
                # For panel-wide evaluation, iterate over symbols in market_data
                symbol = (
                    market_data.index.get_level_values("symbol").unique()[0]
                    if isinstance(market_data.index, pd.MultiIndex)
                    and "symbol" in market_data.index.names
                    else market_data.columns[0]
                    if len(market_data.columns) > 0
                    else "000001.SZ"
                )

                signal_result = signal.detect(symbol)

                gate_open = SignalGateBridge.evaluate(condition, signal_result)
                results[condition.signal_name] = pd.Series(
                    gate_open.astype(float)
                    if not gate_open.empty
                    else pd.Series(dtype=float)
                )
            except Exception as e:
                logger.warning(
                    "Gate %s evaluation failed: %s", condition.signal_name, e
                )
                results[condition.signal_name] = pd.Series(dtype=float)

        if not results:
            return pd.DataFrame()

        return pd.DataFrame(results)
