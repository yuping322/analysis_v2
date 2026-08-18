from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

import pandas as pd

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS

Weights = dict[str, float]


@dataclass
class TradeRecord:
    date: datetime | str
    code: str
    action: str
    size: int
    price: float
    value: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> TradeRecord:
        return cls(
            date=d.get("date", ""),
            code=str(d.get("code", "")),
            action=str(d.get("action", "")).upper(),
            size=abs(int(d.get("size", 0))),
            price=float(d.get("price", 0.0)),
            value=float(abs(int(d.get("size", 0))) * float(d.get("price", 0.0))),
        )

    def to_dict(self) -> dict:
        return {
            "date": str(self.date)[:10]
            if hasattr(self.date, "strftime")
            else str(self.date),
            "code": self.code,
            "action": self.action,
            "size": self.size,
            "price": self.price,
            "value": self.value,
        }


@dataclass
class HoldingEntry:
    code: str
    weight: float
    shares: float = 0.0


@dataclass
class HoldingSnapshot:
    date: str
    holdings: list[HoldingEntry] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> HoldingSnapshot:
        raw_holdings = d.get("holdings", [])
        return cls(
            date=str(d.get("date", "")),
            holdings=[
                HoldingEntry(**h) if isinstance(h, dict) else h for h in raw_holdings
            ],
        )

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "holdings": [
                {"code": h.code, "weight": h.weight, "shares": h.shares}
                for h in self.holdings
            ],
        }


@runtime_checkable
class SignalGenerator(Protocol):
    def generate(
        self,
        factor_wide: pd.DataFrame,
        n_quantiles: int,
        direction: str,
    ) -> tuple[
        pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None
    ]: ...


class QuantileSignalGenerator:
    def generate(
        self,
        factor_wide: pd.DataFrame,
        n_quantiles: int,
        direction: str,
    ) -> tuple[
        pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None
    ]:
        returned = factor_wide.rank(axis=1, pct=True)
        if direction == "both":
            long_entries = returned >= (n_quantiles - 1) / n_quantiles
            long_exits = long_entries.shift(1, fill_value=False) & ~long_entries
            short_entries = returned <= 1.0 / n_quantiles
            short_exits = short_entries.shift(1, fill_value=False) & ~short_entries
            return long_entries, long_exits, short_entries, short_exits
        top = direction == "long"
        if top:
            entries = returned >= (n_quantiles - 1) / n_quantiles
        else:
            entries = returned <= 1.0 / n_quantiles
        exits = entries.shift(1, fill_value=False) & ~entries
        # Fallback: if no exits generated (rank stays in top quantile throughout),
        # fall back to time-based exits: exit after 5 days in position.
        if exits is not None and not exits.values.any():
            position_days = entries.cumsum() - entries.cumsum().shift(1, fill_value=0)
            exits = position_days >= 5
            exits = exits & entries.shift(1, fill_value=False)
        return entries, exits, None, None


@dataclass
class BacktestConfig:
    """回测配置"""

    initial_capital: float = 1_000_000.0
    commission: float = DEFAULT_COSTS.commission
    slippage: float = DEFAULT_COSTS.slippage
    stamp_tax: float = DEFAULT_COSTS.stamp_tax
    stamp_tax_direction: str = DEFAULT_COSTS.stamp_tax_direction
    t_plus_1: bool = True
    rebalance_freq: str = "M"
    annual_trading_days: int = 252
    risk_free_rate: float = DEFAULT_COSTS.risk_free_rate
    engine: str = "vectorbt"  # "vectorbt" | "sparse"
    industry_limit_pct: float = 0.05  # ±5% vs benchmark
    var_confidence: float = 0.95
    var_horizon_days: int = 5
    var_max_position_pct: float = 0.10
    var_budget_pct: float = 0.02


@dataclass
class BenchmarkComparison:
    """基准比较结果"""

    alpha: float = 0.0
    beta: float = 0.0
    information_ratio: float = 0.0
    tracking_error: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    treynor_ratio: float = 0.0
    relative_drawdown: float = 0.0
    rolling_beta: pd.Series | None = None


@dataclass
class TradeAnalysis:
    """交易分析结果"""

    total_trades: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate: float = 0.0
    avg_win_pnl_pct: float = 0.0
    avg_loss_pnl_pct: float = 0.0
    payoff_ratio: float = 0.0
    expectancy: float = 0.0
    avg_holding_days: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    commission_ratio: float = 0.0


@dataclass
class PeriodBreakdown:
    """周期分解结果"""

    monthly_returns: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    yearly_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    monthly_win_rate: float = 0.0
    yearly_win_rate: float = 0.0
    best_month: tuple[str, float] = ("", 0.0)
    worst_month: tuple[str, float] = ("", 0.0)
    best_year: tuple[str, float] = ("", 0.0)
    worst_year: tuple[str, float] = ("", 0.0)


@dataclass
class RollingMetrics:
    """滚动指标"""

    rolling_sharpe: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    rolling_volatility: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float)
    )
    rolling_drawdown: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    rolling_win_rate: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    window: int = 60


@dataclass
class UnifiedBacktestResult:
    """
    回测统一结果类型。

    语义约定:
    - win_rate = 组合日收益率 > 0 的比例
    - round-trip 胜率在 TradeAnalysis.win_rate
    - max_drawdown 为负数
    """

    equity_curve: pd.Series = field(default_factory=lambda: pd.Series([], dtype=float))
    daily_returns: pd.Series = field(default_factory=lambda: pd.Series([], dtype=float))
    total_return: float = 0.0
    annual_return: float = 0.0
    volatility: float = 0.0

    # 风险调整
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0

    # 风险
    max_drawdown: float = 0.0
    var_95: float = 0.0
    cvar_95: float = 0.0

    # 交易
    win_rate: float = 0.0
    profit_factor: float = 0.0
    turnover: float = 0.0

    # 扩展 (可选)
    benchmark: BenchmarkComparison | None = None
    trade_analysis: TradeAnalysis | None = None
    period_breakdown: PeriodBreakdown | None = None
    rolling: RollingMetrics | None = None

    # 元数据
    config: BacktestConfig | None = None
    n_dates: int = 0
    n_stocks: int = 0

    def summary(self) -> pd.DataFrame:
        """返回一行关键指标 DataFrame"""
        data = {
            "total_return": self.total_return,
            "annual_return": self.annual_return,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "max_drawdown": self.max_drawdown,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "turnover": self.turnover,
        }
        return pd.DataFrame([data])

    def to_dict(self) -> dict:
        """序列化为 dict"""
        return asdict(self)
