"""Stable value objects for the ETF domain.

These objects deliberately contain no data-source or broker dependencies.  A
remote research project can serialize them into a manifest and reconstruct the
same decision context on another machine.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Literal

import numpy as np
import pandas as pd


class GateState(str, Enum):
    """Normalized market/asset gate state."""

    RISK_ON = "risk_on"
    NEUTRAL = "neutral"
    RISK_OFF = "risk_off"


@dataclass(frozen=True)
class DecisionContext:
    """Point-in-time context shared by every ETF component."""

    run_id: str
    as_of: pd.Timestamp
    decision_time: pd.Timestamp
    execution_time: pd.Timestamp
    frequency: str = "1d"
    mode: Literal["research", "backtest", "paper", "live"] = "research"
    calendar: str = "XSHG"
    data_version: str | None = None
    timezone: str = "Asia/Shanghai"
    seed: int = 42

    def __post_init__(self) -> None:
        as_of = pd.Timestamp(self.as_of)
        decision = pd.Timestamp(self.decision_time)
        execution = pd.Timestamp(self.execution_time)
        if decision > execution:
            msg = "decision_time must be <= execution_time"
            raise ValueError(msg)
        if as_of > decision:
            msg = "as_of must be <= decision_time"
            raise ValueError(msg)


@dataclass(frozen=True)
class ETFInstrument:
    """Point-in-time ETF master record."""

    symbol: str
    name: str
    exchange: Literal["XSHG", "XSHE"]
    listing_date: date
    delisting_date: date | None
    fund_type: str
    asset_class: Literal["equity", "bond", "commodity", "cash", "reit", "cross_border"]
    sleeve: Literal["broad", "style", "industry", "theme", "defensive", "diversifier"]
    category: str
    tracking_index: str | None
    exposure_key: str
    clone_group: str | None = None
    currency: str = "CNY"
    cross_border: bool = False
    cash_equivalent: bool = False
    lot_size: int = 100
    management_fee: float | None = None
    custodian_fee: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UniverseSpec:
    name: str
    sleeves: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    include_symbols: tuple[str, ...] = ()
    exclude_symbols: tuple[str, ...] = ()
    include_asset_classes: tuple[str, ...] = ()
    min_listing_days: int = 120
    min_adv_amount: float = 10_000_000.0
    adv_window: int = 20
    min_aum: float | None = None
    max_abs_premium: float | None = None
    require_tracking_index: bool = False
    required_history: int = 0
    dedup_key: Literal["none", "tracking_index", "exposure_key", "clone_group"] = (
        "exposure_key"
    )
    representative_policy: Literal["liquidity", "tracking", "cost", "composite"] = (
        "composite"
    )
    max_per_exposure: int = 1


@dataclass(frozen=True)
class UniverseSnapshot:
    as_of: pd.Timestamp
    instruments: tuple[ETFInstrument, ...]
    eligible_symbols: tuple[str, ...]
    exposure_to_symbol: Mapping[str, str]
    exclusions: pd.DataFrame
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MarketDataRequest:
    symbols: tuple[str, ...]
    fields: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    frequency: str = "1d"
    adjustment: Literal["none", "qfq", "hfq"] = "none"
    source: str = "auto"
    include_partial_bar: bool = False
    align_calendar: Literal["union", "intersection", "primary"] = "union"
    fill_policy: Literal["none", "ffill_price", "strict"] = "strict"

    def __post_init__(self) -> None:
        if pd.Timestamp(self.start) > pd.Timestamp(self.end):
            msg = "market-data request start must be <= end"
            raise ValueError(msg)
        if not self.symbols:
            msg = "market-data request requires at least one symbol"
            raise ValueError(msg)
        if not self.fields:
            msg = "market-data request requires at least one field"
            raise ValueError(msg)


@dataclass(frozen=True)
class MarketDataBundle:
    panels: Mapping[str, pd.DataFrame]
    availability: pd.DataFrame
    source_map: Mapping[str, str] = field(default_factory=dict)
    field_units: Mapping[str, str] = field(default_factory=dict)
    quality_report: pd.DataFrame = field(default_factory=pd.DataFrame)
    last_complete_bar: pd.Timestamp | None = None


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    scope: Literal["instrument", "cross_section", "sleeve", "global"] = "instrument"
    direction: Literal["higher", "lower", "neutral"] = "higher"
    normalization: Literal[
        "none", "rank", "percentile", "zscore", "robust_zscore", "winsor_zscore"
    ] = "none"
    normalize_within: Literal["all", "sleeve", "category", "exposure"] = "all"
    missing_policy: Literal["exclude", "neutral", "worst", "error"] = "exclude"
    min_history: int = 0
    lag_bars: int = 0
    version: str = "1"


@dataclass(frozen=True)
class FeatureBundle:
    values: Mapping[str, pd.DataFrame]
    effective_at: Mapping[str, pd.Timestamp]
    valid_mask: Mapping[str, pd.DataFrame]
    lineage: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class GateSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    scope: Literal["global", "sleeve", "instrument"] = "global"
    mode: Literal["filter", "scale", "state"] = "state"
    reference: str | None = None
    on_threshold: float | None = None
    off_threshold: float | None = None
    neutral_policy: Literal["hold", "allow", "block", "keep_scale"] = "hold"
    missing_policy: Literal["open", "closed", "neutral", "error"] = "neutral"
    lag_bars: int = 0
    priority: int = 100


@dataclass(frozen=True)
class GateDecision:
    state: GateState
    exposure_scale: float
    eligible_mask: pd.Series | None
    effective_at: pd.Timestamp
    reason_codes: tuple[str, ...] = ()
    values: Mapping[str, float] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.exposure_scale <= 1.0:
            msg = "exposure_scale must be in [0, 1]"
            raise ValueError(msg)


@dataclass(frozen=True)
class GateCompositionSpec:
    method: Literal["all", "any", "weighted", "veto", "min_scale"] = "veto"
    weights: Mapping[str, float] = field(default_factory=dict)
    veto_states: tuple[GateState, ...] = (GateState.RISK_OFF,)


@dataclass(frozen=True)
class ScoreComponent:
    feature: str
    weight: float = 1.0
    transform: Literal["identity", "rank", "zscore", "clip", "sign"] = "identity"
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoreSpec:
    components: tuple[ScoreComponent, ...]
    method: Literal[
        "weighted_sum",
        "weighted_rank",
        "multiplicative",
        "lexicographic",
        "ic_weighted",
        "regime_conditional",
    ] = "weighted_rank"
    group_by: Literal["all", "sleeve", "category"] = "sleeve"
    min_components: int = 1
    final_normalization: Literal["none", "rank", "percentile", "zscore"] = "rank"


@dataclass(frozen=True)
class RankingResult:
    scores: pd.Series
    ranks: pd.Series
    component_contributions: pd.DataFrame
    eligible_mask: pd.Series
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectionSpec:
    top_k: int = 3
    min_score: float | None = None
    require_positive: bool = False
    max_per_sleeve: int | None = None
    max_per_category: int | None = None
    max_per_exposure: int = 1
    correlation_cap: float | None = None
    correlation_lookback: int = 120


@dataclass(frozen=True)
class PortfolioConstraints:
    long_only: bool = True
    min_weight: float = 0.0
    max_weight: float = 1.0
    gross_exposure: float = 1.0
    max_turnover: float | None = None
    sleeve_budgets: Mapping[str, float] = field(default_factory=dict)
    category_caps: Mapping[str, float] = field(default_factory=dict)
    asset_class_caps: Mapping[str, float] = field(default_factory=dict)
    cash_min: float = 0.0
    cash_max: float = 1.0


@dataclass(frozen=True)
class AllocationSpec:
    method: Literal[
        "equal",
        "score",
        "linear_rank",
        "inverse_vol",
        "risk_parity",
        "min_variance",
        "max_diversification",
        "epo",
    ] = "equal"
    lookback: int = 120
    score_power: float = 1.0
    covariance_method: Literal["sample", "ledoit_wolf", "ewma"] = "sample"
    risk_aversion: float = 10.0
    shrinkage: float = 0.2
    anchor: Literal["equal", "inverse_variance", "previous"] = "inverse_variance"
    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)
    fallback: Literal["equal", "inverse_vol", "cash", "error"] = "equal"


@dataclass(frozen=True)
class PortfolioState:
    as_of: pd.Timestamp
    nav: float
    cash: float
    current_weights: pd.Series
    entry_prices: Mapping[str, float] = field(default_factory=dict)
    high_water_prices: Mapping[str, float] = field(default_factory=dict)
    entry_dates: Mapping[str, pd.Timestamp] = field(default_factory=dict)
    portfolio_peak_nav: float = 0.0
    last_rebalance_at: pd.Timestamp | None = None
    last_gate_states: Mapping[str, GateState] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskRuleSpec:
    name: Literal[
        "hard_stop",
        "trailing_stop",
        "profit_target",
        "portfolio_drawdown",
        "volatility_target",
        "correlation_spike",
        "premium_limit",
        "liquidity_exit",
        "cooldown",
    ]
    scope: Literal["instrument", "sleeve", "portfolio"]
    params: Mapping[str, Any]
    priority: int = 100
    reentry_cooldown_bars: int = 0


@dataclass(frozen=True)
class RiskSpec:
    rules: tuple[RiskRuleSpec, ...] = ()
    conflict_policy: Literal["most_defensive", "priority", "multiply"] = (
        "most_defensive"
    )
    residual_cash_policy: Literal["cash", "cash_etf", "renormalize"] = "cash_etf"
    cash_symbol: str | None = "511880.SH"


@dataclass(frozen=True)
class RiskDecision:
    target_weights: pd.Series
    blocked_symbols: tuple[str, ...] = ()
    exposure_scale: float = 1.0
    triggered_rules: pd.DataFrame = field(default_factory=pd.DataFrame)
    cooldown_until: Mapping[str, pd.Timestamp] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = self.target_weights.astype(float)
        if not np.isfinite(values.to_numpy()).all() or (values < 0).any():
            msg = "risk target weights must be finite and non-negative"
            raise ValueError(msg)
        if float(values.sum()) > 1.0 + 1e-8:
            msg = "risk target weights cannot exceed gross exposure 1"
            raise ValueError(msg)
        if not 0.0 <= self.exposure_scale <= 1.0:
            msg = "risk exposure_scale must be in [0, 1]"
            raise ValueError(msg)


@dataclass(frozen=True)
class RebalanceSpec:
    mode: Literal["fixed", "drift", "signal_change", "conditional", "hybrid"] = "fixed"
    frequency: Literal["daily", "weekly", "biweekly", "monthly", "quarterly"] = "weekly"
    trading_day: int = 1
    decision_time: str = "15:00"
    min_interval_bars: int = 1
    max_interval_bars: int | None = None
    weight_drift_threshold: float | None = None
    score_rank_change_threshold: int | None = None
    min_target_turnover: float = 0.0
    force_on_risk_event: bool = True


@dataclass(frozen=True)
class ExecutionSpec:
    signal_at: Literal["previous_close", "close", "bar"] = "close"
    execute_at: Literal["next_open", "next_close", "vwap", "bar"] = "next_open"
    lag_bars: int = 1
    price_field: str = "open"
    commission_bps: float = 3.0
    stamp_duty_bps: float = 0.0
    slippage_model: Literal["fixed_bps", "spread", "participation"] = "fixed_bps"
    slippage_bps: float = 5.0
    max_participation: float = 0.10
    min_trade_value: float = 1_000.0
    enforce_lot_size: bool = True
    limit_check: bool = True
    partial_fill: bool = True
    unfilled_policy: Literal["carry", "cancel", "retry_next_bar"] = "carry"

    def __post_init__(self) -> None:
        if self.lag_bars < 0:
            msg = "lag_bars must be non-negative"
            raise ValueError(msg)
        if self.commission_bps < 0 or self.stamp_duty_bps < 0:
            msg = "execution costs must be non-negative"
            raise ValueError(msg)
        if self.slippage_bps < 0:
            msg = "slippage_bps must be non-negative"
            raise ValueError(msg)
        if not 0.0 <= self.max_participation <= 1.0:
            msg = "max_participation must be in [0, 1]"
            raise ValueError(msg)
        if self.min_trade_value < 0:
            msg = "min_trade_value must be non-negative"
            raise ValueError(msg)


@dataclass(frozen=True)
class TargetPortfolio:
    effective_at: pd.Timestamp
    weights: pd.Series
    cash_weight: float
    source_scores: pd.Series
    decision_hash: str
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = self.weights.astype(float)
        if not np.isfinite(values.to_numpy()).all() or (values < 0).any():
            msg = "target weights must be finite and non-negative"
            raise ValueError(msg)
        if not 0.0 <= self.cash_weight <= 1.0:
            msg = "cash_weight must be in [0, 1]"
            raise ValueError(msg)
        residual = 1.0 - float(values.sum())
        if abs(residual - self.cash_weight) > 1e-8:
            msg = "cash_weight must equal residual target exposure"
            raise ValueError(msg)


@dataclass(frozen=True)
class TradePlan:
    execute_at: pd.Timestamp
    orders: pd.DataFrame
    expected_turnover: float
    expected_cost: float
    residual_cash: float
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
