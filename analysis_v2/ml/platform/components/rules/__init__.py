"""Platform rules components — absorbed from v3/rules and v2/rule_library."""

from __future__ import annotations

from analysis_v2.ml.platform.components.rules.tradability_rules import (
    TradabilityGateComponent,
    apply_enhanced_tradability_rules,
    apply_tradability_rules,
    liquidity_filter,
    price_filter,
    volatility_filter,
)
from analysis_v2.ml.platform.components.rules.risk_guard_rules import (
    RiskGuardComponent,
    apply_enhanced_risk_guard_rules,
    apply_risk_guard_rules,
    consecutive_limit_filter,
    financial_anomaly_filter,
    industry_blacklist_filter,
    market_cap_filter,
)
from analysis_v2.ml.platform.components.rules.regime_gating_rules import (
    RegimeGateComponent,
    STYLES,
    apply_regime_style_gate,
    compose_regime,
)
from analysis_v2.ml.platform.components.rules.event_trading_rules import (
    EventTradingComponent,
    apply_auction_weak_rule,
    apply_break_limit_replay_rule,
    apply_five_min_crash_rule,
    apply_limit_up_board_entry_rule,
    apply_max_drawdown_stop_rule,
    apply_tail_no_limitup_rule,
)
from analysis_v2.ml.platform.components.rules.rsrs_gate_rules import (
    RSRSGateComponent,
    apply_rsrs_gate,
    compute_rsrs,
)
from analysis_v2.ml.platform.components.rules.rule_diagnostics import (
    build_rule_report,
    compute_rule_ic_impact,
)
from analysis_v2.ml.platform.components.rules.constraint_rules import cap_weights
from analysis_v2.ml.platform.components.rules.rule_registry import (
    RuleChainComponent,
    apply_all_rules,
    get_rule_statistics,
)
from analysis_v2.ml.platform.components.rules.breadth_gate_rules import (
    HS300BreadthComponent,
    calc_hs300_breadth,
    get_target_hold_num,
    get_rolling_thresholds,
)
from analysis_v2.ml.platform.components.rules.stop_loss_rules import (
    IndividualStopLossComponent,
    PortfolioStopLossComponent,
    individual_stop_loss_mask,
    portfolio_stop_loss_triggered,
)
    calc_hs300_breadth,
    get_target_hold_num,
    get_rolling_thresholds,
)

__all__ = [
    "EventTradingComponent",
    "HS300BreadthComponent",
    "RSRSGateComponent",
    "RegimeGateComponent",
    "RiskGuardComponent",
    "RuleChainComponent",
    "STYLES",
    "TradabilityGateComponent",
    "apply_all_rules",
    "apply_auction_weak_rule",
    "apply_break_limit_replay_rule",
    "apply_enhanced_risk_guard_rules",
    "apply_enhanced_tradability_rules",
    "apply_five_min_crash_rule",
    "apply_limit_up_board_entry_rule",
    "apply_max_drawdown_stop_rule",
    "apply_regime_style_gate",
    "apply_risk_guard_rules",
    "apply_rsrs_gate",
    "apply_tail_no_limitup_rule",
    "apply_tradability_rules",
    "build_rule_report",
    "calc_hs300_breadth",
    "cap_weights",
    "compose_regime",
    "compute_rsrs",
    "compute_rule_ic_impact",
    "consecutive_limit_filter",
    "financial_anomaly_filter",
    "get_rule_statistics",
    "get_rolling_thresholds",
    "get_target_hold_num",
    "industry_blacklist_filter",
    "liquidity_filter",
    "market_cap_filter",
    "price_filter",
    "volatility_filter",

    "IndividualStopLossComponent",
    "PortfolioStopLossComponent",
    "individual_stop_loss_mask",
    "portfolio_stop_loss_triggered",
]
