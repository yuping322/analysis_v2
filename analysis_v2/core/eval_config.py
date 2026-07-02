from pydantic import BaseModel, Field


class ICConfig(BaseModel):
    rank_ic: bool = True
    return_horizons: tuple[int, ...] = (1, 5, 10, 20)
    rolling_window: int = 20
    min_periods: int = 30
    min_stocks: int = 30


class GroupReturnConfig(BaseModel):
    n_quantiles: int = 5
    annual_factor: int = 252
    direction: str = "both"


class StabilityConfig(BaseModel):
    rolling_window: int = 60
    min_periods: int = 20
    regime_test: bool = True


class CapacityConfig(BaseModel):
    adv_multiple: float = 30.0
    participation_rate: float = 0.1
    min_coverage: float = 0.3


class QualityGateConfig(BaseModel):
    ic: ICConfig = Field(default_factory=ICConfig)
    group: GroupReturnConfig = Field(default_factory=GroupReturnConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    capacity: CapacityConfig = Field(default_factory=CapacityConfig)

    def to_quality_gate_dict(self) -> dict:
        """Convert this pydantic QualityGateConfig to the flat dict format
        expected by QualityGate.__init__() when a QualityGateConfig object
        is passed directly.

        QualityGateConfig is the single source of truth for quality-gate
        configuration. This bridge produces the flat dict the downstream
        QualityGate class consumes internally. The legacy _get_default_config()
        has been removed — all defaults come from this model.
        """
        return {
            "periods": list(self.ic.return_horizons),
            "groups": self.group.n_quantiles,
            "min_periods": self.ic.min_periods,
            "rolling_window": self.stability.rolling_window,
            "ic_threshold": 0.05,
            "ic_ir_threshold": 0.3,
            "spread_threshold": 0.02,
            "spread_t_threshold": 2.0,
            "capacity_buffer": 0.1,
            "avg_adv": 1_000_000,
            "capacity_min": 100_000,
            "seasonality_max": 0.5,
            "turnover_max": 1.0,
        }


class BacktestConfig(BaseModel):
    initial_capital: float = 1_000_000.0
    commission: float = 0.0003
    slippage: float = 0.0003
    stamp_tax: float = 0.001
    stamp_tax_direction: str = "sell"
    t_plus_1: bool = True
    rebalance_freq: str = "M"
