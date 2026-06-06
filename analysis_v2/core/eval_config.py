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
    rolling_window: int = 63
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


class BacktestConfig(BaseModel):
    initial_capital: float = 1_000_000.0
    commission: float = 0.0003
    slippage: float = 0.0003
    stamp_tax: float = 0.001
    stamp_tax_direction: str = "sell"
    t_plus_1: bool = True
    rebalance_freq: str = "M"
