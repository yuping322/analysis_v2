from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DailyConfig:
    execution_lag_days: int = 1
    rebalance_frequency: str = "daily"
    min_holding_days: int = 3
    turnover_cap_daily: float = 0.2
    transaction_cost_bps: float = 8.0
    max_position_weight: float = 0.05
    top_k: int = 50
    rule_budget_max_block_rate: float = 0.35
    ema_halflife: int = 5  # EMA 平滑半衰期，单位：交易日
    holding_decay_factor: float = 1.1  # 持仓衰减因子，>1 偏好持有以降低换手


DEFAULT_DAILY_CONFIG = DailyConfig()
