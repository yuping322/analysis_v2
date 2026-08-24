"""Unified trading cost assumptions shared by all backtest engines.

Every backtest entry point in this package (``engine.single_factor_backtest``,
``factor_strategy.FactorStrategyConfig``, ``types.BacktestConfig``,
``unified_bt.run_backtest``) previously hardcoded its own default commission /
slippage / stamp-tax / risk-free-rate values, so the same strategy produced
different Sharpe ratios depending on which entry point ran it. ``DEFAULT_COSTS``
is now the single source of truth for those defaults; individual call sites can
still override any field explicitly.

``LiquidityAwareCosts`` (T7) extends this with a liquidity-tiered slippage /
market-impact model ported from ``short-alpha-admission``'s
``execution/simulator.py`` — see ``docs/plans/backend_tasks/T7_execution_cost.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TradingCosts:
    """Shared cost assumptions for A-share cash equity backtests."""

    commission: float = 0.0003  # 单边佣金 3bp
    slippage: float = 0.0005  # 单边滑点 5bp
    stamp_tax: float = 0.0005  # 卖出印花税 5bp（2023-08 起现行税率）
    stamp_tax_direction: str = "sell"
    risk_free_rate: float = 0.03

    @property
    def cost_bp(self) -> float:
        """Round-trip cost in basis points (commission + slippage, single side)."""
        return (self.commission + self.slippage) * 10000.0

    @classmethod
    def from_bps(cls, side_bps: float) -> TradingCosts:
        """Build costs from a single legacy bps scalar (no stamp tax split).

        For engines migrating from a bare ``cost_bp`` parameter: folds the
        whole assumption into ``commission`` so ``turnover * cost_bp`` math
        keeps working unchanged. Prefer ``DEFAULT_COSTS`` for new code.
        """
        return cls(commission=side_bps / 10000.0, slippage=0.0, stamp_tax=0.0)


DEFAULT_COSTS = TradingCosts()


# ── Liquidity-aware costs (T7): ADV-tier slippage + market impact ──────────
#
# Ported from ``short_alpha_admission.execution.simulator``:
#   - ``_estimate_slippage_bps`` -> ``_adv_tier_slippage_bps`` (the five-tier
#     table, unchanged bps values: >=0.9->15, >=0.7->25, >=0.5->35, >=0.3->50,
#     else->80).
#   - ``_next_bar``'s ADV20 computation -> ``compute_adv20`` (same
#     ``shift(1).rolling(20, min_periods=5).mean()``, guards against leaking
#     same-day liquidity into the fill cost).
#
# NOTE on units (found while porting, see task summary): short-alpha documents
# its table as *round-trip* bps and halves it per leg
# (``slippage_bps / 20000``), whereas analysis_v2's existing flat-cost formula
# applies ``costs.slippage`` directly, unhalved, to the (already per-leg)
# turnover series. Porting the table values verbatim (as T7's acceptance
# criteria require — the tier test asserts exactly 15bp/80bp) therefore yields
# a *larger* effective round-trip cost in analysis_v2 than the same table
# produced in short-alpha. This is intentional per the task's literal
# acceptance criteria, but is a real cross-repo unit mismatch worth knowing
# about before comparing numbers between the two projects.
_ADV_TIER_TABLE: tuple[tuple[float, float], ...] = (
    (0.9, 15.0),
    (0.7, 25.0),
    (0.5, 35.0),
    (0.3, 50.0),
)
_ADV_TIER_DEFAULT_BPS = 80.0

# Almgren-Chriss fallback daily volatility used when no per-symbol volatility
# panel is supplied (LiquidityAwareCosts has no such field yet — see task
# summary). almgren_chriss_impact_bps() itself is untouched/reused as-is.
_AC_DEFAULT_DAILY_VOL = 0.02


@dataclass(frozen=True)
class LiquidityAwareCosts(TradingCosts):
    """流动性感知成本模型（T7，移植自 short-alpha-admission）。

    传入 ``apply_costs``/``execute_weights`` 时，若 ``adv_panel`` 非空且
    ``impact_model != "none"``，滑点与冲击成本改为按逐股票 ADV 流动性分档计算
    （而不是 ``TradingCosts.slippage`` 常量）；``commission``/``stamp_tax`` 的
    计算方式不变。

    Attributes:
        adv_panel: date x symbol 的 ADV20（CNY），必须已经 lag 过（见
            ``compute_adv20``），否则会引入未来函数。
        impact_model: ``"adv_tier"`` 直接用 short-alpha 的五档表；
            ``"almgren_chriss"`` 复用 ``market_impact.py::almgren_chriss_impact_bps``；
            ``"none"`` 退化为与普通 ``TradingCosts`` 相同的行为（忽略 adv_panel）。
        participation_cap: 单笔交易占 ADV 的比例上限，仅在
            ``impact_model="almgren_chriss"`` 时用于封顶名义成交额；``None``
            表示不封顶。本任务不做批次/容量会计（那是 short-alpha 的事件模型），
            这里只是一个简单的成本封顶旋钮。
        capital_base: 把权重变化换算成 CNY 名义成交额的资金规模，仅
            ``impact_model="almgren_chriss"`` 需要（``adv_tier`` 模式只用
            ADV 的横截面百分位排名，不需要绝对金额）。
    """

    adv_panel: pd.DataFrame | None = None
    impact_model: Literal["none", "adv_tier", "almgren_chriss"] = "adv_tier"
    participation_cap: float | None = None
    capital_base: float = 1_000_000.0


def compute_adv20(
    amount_panel: pd.DataFrame, window: int = 20, min_periods: int = 5
) -> pd.DataFrame:
    """从逐日成交额面板计算 ADV20，显式 ``shift(1)`` 防止未来函数。

    移植自 short-alpha ``simulator._next_bar``：
    ``amount_cny.shift(1).rolling(window, min_periods=min_periods).mean()`` ——
    T 日的 ADV20 只使用 T-1 及更早的成交额，绝不包含当日数据。

    Args:
        amount_panel: date x symbol 逐日成交额（CNY）。
        window: 滚动窗口天数，默认 20。
        min_periods: 最小观测天数，默认 5（与 short-alpha 对齐）。

    Returns:
        date x symbol 的 ADV20 面板，index/columns 与输入一致。
    """
    return amount_panel.shift(1).rolling(window=window, min_periods=min_periods).mean()


def _adv_tier_slippage_bps(adv_percentile: np.ndarray) -> np.ndarray:
    """ADV 流动性百分位 -> 滑点 bps（移植自 short-alpha
    ``simulator._estimate_slippage_bps``）：>=0.9→15, >=0.7→25, >=0.5→35,
    >=0.3→50，其余 80。"""
    bps = np.full_like(adv_percentile, _ADV_TIER_DEFAULT_BPS, dtype=float)
    for threshold, value in reversed(_ADV_TIER_TABLE):
        bps = np.where(adv_percentile >= threshold, value, bps)
    return bps


def _almgren_chriss_impact_series(
    weight_diff: pd.DataFrame, adv: pd.DataFrame, costs: LiquidityAwareCosts
) -> pd.Series:
    """冲击成本：复用 ``market_impact.py::almgren_chriss_impact_bps``，不重写其数学。

    ``adv`` 单位为 CNY；用 ``costs.capital_base`` 把权重变化换算成名义成交额
    （详见 ``LiquidityAwareCosts.capital_base`` 的 docstring）。
    """
    from analysis_v2.backtesting.market_impact import almgren_chriss_impact_bps

    trade_value = weight_diff.to_numpy(dtype=float) * costs.capital_base
    adv_arr = adv.to_numpy(dtype=float)
    if costs.participation_cap is not None:
        cap_value = costs.participation_cap * np.where(
            np.isnan(adv_arr), np.inf, adv_arr
        )
        trade_value = np.minimum(trade_value, cap_value)
    impact_bps = np.vectorize(almgren_chriss_impact_bps, otypes=[float])(
        trade_value, np.nan_to_num(adv_arr, nan=0.0), _AC_DEFAULT_DAILY_VOL
    )
    impact_frac = pd.DataFrame(
        weight_diff.to_numpy(dtype=float) * impact_bps / 10000.0,
        index=weight_diff.index,
        columns=weight_diff.columns,
    )
    return impact_frac.sum(axis=1)


def _liquidity_aware_slippage_impact(
    weight_diff: pd.DataFrame, adv_panel: pd.DataFrame, costs: LiquidityAwareCosts
) -> tuple[pd.Series, pd.Series]:
    """按逐股票 ADV 流动性分档计算滑点/冲击成本（T7 §3.1）。"""
    adv = adv_panel.reindex(index=weight_diff.index, columns=weight_diff.columns)
    # 横截面百分位只用当日可观测的证券；缺失填 0.5（与 short-alpha 对齐，
    # 见风险表 §7：ADV 数据缺失导致大量 NaN 时的回落策略）。
    adv_percentile = adv.rank(axis=1, pct=True).fillna(0.5)

    if costs.impact_model == "adv_tier":
        bps = _adv_tier_slippage_bps(adv_percentile.to_numpy(dtype=float))
        slippage_frac = (
            pd.DataFrame(bps, index=weight_diff.index, columns=weight_diff.columns)
            / 10000.0
        )
        slippage = (weight_diff * slippage_frac).sum(axis=1)
        impact = pd.Series(0.0, index=weight_diff.index)
        return slippage, impact

    if costs.impact_model == "almgren_chriss":
        impact = _almgren_chriss_impact_series(weight_diff, adv, costs)
        slippage = weight_diff.sum(axis=1) * costs.slippage
        return slippage, impact

    raise ValueError(f"unsupported impact_model: {costs.impact_model!r}")


_VALID_STAMP_TAX_DIRECTIONS = frozenset({"sell", "buy", "both"})


def _stamp_tax_cost(
    turnover: pd.Series, stamp_tax: float, stamp_tax_direction: str
) -> pd.Series:
    """Stamp tax leg of the cost formula, honoring ``stamp_tax_direction``.

    ``turnover`` is the *unhalved* round-trip turnover (see ``apply_costs``
    docstring); a single side (sell or buy) is ``turnover / 2`` under the
    documented symmetric-turnover assumption.

    - ``"sell"`` (default, unchanged from the pre-fix formula so every
      existing caller relying on the implicit default keeps the same
      numbers): tax on the sell leg only, ``stamp_tax * turnover / 2``.
    - ``"buy"``: tax on the buy leg only. Test contract
      (``tests/test_edge_case_20260724.py::TestApplyCostsStampTaxDirection``)
      defines the buy-side tax amount as the *full* ``stamp_tax * turnover``
      rather than the halved leg — i.e. ``"buy"`` and ``"sell"`` are
      deliberately asymmetric here, not mirror images. That is a pre-existing
      test-authored contract (2026-07-24), not a convention this fix invents;
      kept as-is so ``"both" == "sell" + "buy"`` stays internally consistent.
    - ``"both"``: sell leg + buy leg, i.e. ``sell_cost + stamp_tax * turnover``.
    - anything else: not a silent no-op — raises ``ValueError`` so a typo'd
      direction can't quietly produce a cost identical to ``"sell"``.
    """
    if stamp_tax_direction not in _VALID_STAMP_TAX_DIRECTIONS:
        msg = (
            f"invalid stamp_tax_direction {stamp_tax_direction!r}; "
            f"must be one of {sorted(_VALID_STAMP_TAX_DIRECTIONS)}"
        )
        raise ValueError(msg)
    clipped = turnover.clip(lower=0.0)
    sell_leg = stamp_tax * clipped / 2.0
    if stamp_tax_direction == "sell":
        return sell_leg
    buy_leg = stamp_tax * clipped
    if stamp_tax_direction == "buy":
        return buy_leg
    return sell_leg + buy_leg


class CostBreakdown(NamedTuple):
    """``apply_costs_detailed`` 的四分项输出（T7 §3.2）。"""

    net_returns: pd.Series
    cost: pd.Series
    cost_commission: pd.Series
    cost_stamp_tax: pd.Series
    cost_slippage: pd.Series
    cost_impact: pd.Series


def apply_costs_detailed(
    gross_returns: pd.Series,
    turnover: pd.Series,
    costs: TradingCosts = DEFAULT_COSTS,
    *,
    weight_diff: pd.DataFrame | None = None,
) -> CostBreakdown:
    """``apply_costs`` 的四分项版本（commission / stamp_tax / slippage / impact）。

    当 ``costs`` 是 ``LiquidityAwareCosts`` 且带 ``adv_panel``（且
    ``impact_model != "none"``）时，需要额外传入 ``weight_diff``
    （executed weights 的逐股票逐日变动量，即 execute_weights 里未按列求和的
    turnover）才能算出按流动性分档的滑点/冲击成本；否则（普通
    ``TradingCosts``，或缺 ``weight_diff``）退化为原先的 flat-rate 公式，
    ``cost_impact`` 恒为 0 —— 这保证了向后兼容（T7 验收判据 2）。
    """
    commission_cost = turnover * costs.commission
    stamp_tax_cost = _stamp_tax_cost(
        turnover, costs.stamp_tax, costs.stamp_tax_direction
    )

    if (
        isinstance(costs, LiquidityAwareCosts)
        and costs.adv_panel is not None
        and costs.impact_model != "none"
        and weight_diff is not None
    ):
        slippage_cost, impact_cost = _liquidity_aware_slippage_impact(
            weight_diff, costs.adv_panel, costs
        )
    else:
        slippage_cost = turnover * costs.slippage
        impact_cost = pd.Series(0.0, index=turnover.index)

    cost = commission_cost + stamp_tax_cost + slippage_cost + impact_cost
    net_returns = gross_returns - cost
    return CostBreakdown(
        net_returns=net_returns,
        cost=cost,
        cost_commission=commission_cost,
        cost_stamp_tax=stamp_tax_cost,
        cost_slippage=slippage_cost,
        cost_impact=impact_cost,
    )


def apply_costs(
    gross_returns: pd.Series, turnover: pd.Series, costs: TradingCosts = DEFAULT_COSTS
) -> tuple[pd.Series, pd.Series]:
    """Apply the shared cost formula to a gross-return series.

    ``turnover`` is the *unhalved* sum of absolute weight changes (see
    ``strategy_runner.execute_weights``). Returns ``(net_returns, cost_series)``.

    This is a thin wrapper over ``apply_costs_detailed`` kept for backward
    compatibility (callers that only want the combined cost, not the
    four-way breakdown). It never sees ``weight_diff``, so it always uses the
    flat-rate formula even for ``LiquidityAwareCosts`` — use
    ``apply_costs_detailed`` directly for the liquidity-aware path.
    """
    breakdown = apply_costs_detailed(gross_returns, turnover, costs)
    return breakdown.net_returns, breakdown.cost


__all__ = [
    "DEFAULT_COSTS",
    "CostBreakdown",
    "LiquidityAwareCosts",
    "TradingCosts",
    "apply_costs",
    "apply_costs_detailed",
    "compute_adv20",
]
