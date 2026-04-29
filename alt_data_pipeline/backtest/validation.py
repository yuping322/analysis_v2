"""
Layer 7: Backtesting Validation

Implements walk-forward backtesting with transaction costs
to validate factor performance in realistic trading conditions.
"""

from typing import Dict, List, Optional, Any, Tuple, Union
import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class TransactionCostModel:
    """Transaction cost model for backtesting"""
    commission_bps: float = 5.0          # Commission in basis points
    bid_ask_bps: float = 3.0             # Bid-ask spread
    market_impact_bps_per_pct: float = 10.0  # Market impact per % of ADV

    def estimate_cost(self, trade_size_usd: float, adv_usd: float) -> float:
        """
        Estimate total transaction cost for a trade

        Args:
            trade_size_usd: Trade size in USD
            adv_usd: Average daily volume in USD

        Returns:
            Total cost in basis points
        """
        if adv_usd <= 0:
            return self.commission_bps + self.bid_ask_bps

        participation_rate = trade_size_usd / adv_usd
        market_impact = self.market_impact_bps_per_pct * participation_rate * 100

        total_cost_bps = self.commission_bps + self.bid_ask_bps + market_impact
        return total_cost_bps

    def estimate_daily_cost(self, portfolio_turnover: float, avg_adv: float) -> float:
        """
        Estimate daily transaction cost for a strategy

        Args:
            portfolio_turnover: Daily turnover ratio (0-1)
            avg_adv: Average ADV in USD

        Returns:
            Daily cost in basis points
        """
        # Simplified: assume average trade size
        avg_trade_size = portfolio_turnover * avg_adv
        return self.estimate_cost(avg_trade_size, avg_adv)


@dataclass
class BacktestResult:
    """Results from backtesting"""
    sharpe_ratio: float
    annualized_return: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_return: float
    volatility: float
    cost_adjusted_sharpe: float
    turnover: float
    capacity_estimate: float


class WalkForwardBacktester:
    """
    Walk-forward backtesting framework.

    Uses expanding training windows with out-of-sample validation
    to avoid overfitting and provide realistic performance estimates.
    """

    def __init__(
        self,
        initial_train_months: int = 12,
        validation_months: int = 3,
        step_months: int = 1,
        transaction_costs: Optional[TransactionCostModel] = None
    ):
        """
        Initialize walk-forward backtester

        Args:
            initial_train_months: Initial training window in months
            validation_months: Validation period in months
            step_months: Step size for rolling window
            transaction_costs: Transaction cost model
        """
        self.initial_train_months = initial_train_months
        self.validation_months = validation_months
        self.step_months = step_months
        self.cost_model = transaction_costs or TransactionCostModel()

    def run_walk_forward(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        start_date: datetime,
        end_date: datetime,
        factor_weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Run walk-forward backtest

        Args:
            factor_panel: Factor values (entity_id, date, factor_value)
            returns_panel: Forward returns (entity_id, date, return)
            start_date: Backtest start date
            end_date: Backtest end date
            factor_weights: Factor weights for multi-factor portfolios

        Returns:
            Dictionary with backtest results and diagnostics
        """
        # Generate walk-forward windows
        windows = self._generate_walk_forward_windows(start_date, end_date)

        oos_returns = []
        turnover_estimates = []
        capacity_estimates = []

        for train_start, train_end, val_start, val_end in windows:
            try:
                # In-sample: fit model (simplified - just use factor as signal)
                train_factor = self._filter_data(factor_panel, train_start, train_end)
                train_returns = self._filter_data(returns_panel, train_start, train_end)

                # Out-of-sample: generate predictions and calculate returns
                oos_factor = self._filter_data(factor_panel, val_start, val_end)
                oos_returns_data = self._filter_data(returns_panel, val_start, val_end)

                if oos_factor.empty or oos_returns_data.empty:
                    continue

                # Generate portfolio returns (simplified quantile-based)
                period_returns, period_turnover = self._calculate_period_returns(
                    oos_factor, oos_returns_data
                )

                oos_returns.extend(period_returns)
                turnover_estimates.append(period_turnover)

                # Estimate capacity (simplified)
                capacity = self._estimate_capacity(oos_factor, period_turnover)
                capacity_estimates.append(capacity)

            except Exception as e:
                logger.warning(f"Walk-forward period failed: {e}")
                continue

        if not oos_returns:
            return {"error": "No valid walk-forward periods"}

        # Calculate overall statistics
        oos_returns_series = pd.Series(oos_returns)

        result = self._calculate_backtest_statistics(
            oos_returns_series,
            np.mean(turnover_estimates) if turnover_estimates else 0.0,
            np.mean(capacity_estimates) if capacity_estimates else 0.0
        )

        # Add walk-forward specific metrics
        result.update({
            "walk_forward_periods": len(windows),
            "training_months": self.initial_train_months,
            "validation_months": self.validation_months,
            "step_months": self.step_months,
            "oos_periods_completed": len([w for w in windows if True]),  # Simplified
        })

        return result

    def _generate_walk_forward_windows(
        self,
        start_date: datetime,
        end_date: datetime
    ) -> List[Tuple[datetime, datetime, datetime, datetime]]:
        """
        Generate walk-forward training/validation windows

        Returns:
            List of (train_start, train_end, val_start, val_end) tuples
        """
        windows = []
        current_train_end = start_date + timedelta(days=self.initial_train_months * 30)

        while current_train_end < end_date:
            train_start = current_train_end - timedelta(days=self.initial_train_months * 30)
            train_end = current_train_end
            val_start = current_train_end + timedelta(days=1)
            val_end = min(
                val_start + timedelta(days=self.validation_months * 30),
                end_date
            )

            if val_end > val_start:
                windows.append((train_start, train_end, val_start, val_end))

            current_train_end += timedelta(days=self.step_months * 30)

        return windows

    def _filter_data(
        self,
        data: pd.DataFrame,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Filter data by date range"""
        if 'date' in data.columns:
            date_col = 'date'
        elif isinstance(data.index, pd.DatetimeIndex):
            data = data.reset_index()
            date_col = data.columns[0]
        else:
            return pd.DataFrame()

        mask = (data[date_col] >= start_date) & (data[date_col] <= end_date)
        return data[mask].copy()

    def _calculate_period_returns(
        self,
        factor_data: pd.DataFrame,
        returns_data: pd.DataFrame
    ) -> Tuple[List[float], float]:
        """
        Calculate portfolio returns for a period (simplified)

        Returns:
            Tuple of (daily_returns_list, turnover_estimate)
        """
        daily_returns = []

        # Group by date and calculate daily portfolio returns
        for date, factor_slice in factor_data.groupby('date'):
            returns_slice = returns_data[returns_data['date'] == date]

            if returns_slice.empty:
                continue

            # Merge factor and returns
            merged = pd.merge(
                factor_slice[['entity_id', 'factor_value']],
                returns_slice[['entity_id', 'fwd_return']],
                on='entity_id',
                how='inner'
            )

            if len(merged) < 10:  # Need minimum stocks
                continue

            # Simple quantile-based portfolio: long top quintile, short bottom quintile
            merged = merged.sort_values('factor_value')
            n = len(merged)

            # Long top 20%, short bottom 20%
            long_returns = merged.iloc[-n//5:]['fwd_return']
            short_returns = merged.iloc[:n//5]['fwd_return']

            if len(long_returns) > 0 and len(short_returns) > 0:
                long_return = long_returns.mean()
                short_return = short_returns.mean()
                portfolio_return = long_return - short_return  # Long-short
                daily_returns.append(portfolio_return)

        # Estimate turnover (simplified)
        turnover = 0.2  # Assume 20% daily turnover for quantile strategy

        return daily_returns, turnover

    def _estimate_capacity(
        self,
        factor_data: pd.DataFrame,
        turnover: float
    ) -> float:
        """Estimate strategy capacity in USD (simplified)"""
        # Simplified capacity estimation
        # In practice, would consider ADV, market impact, etc.
        avg_stocks_per_day = factor_data.groupby('date')['entity_id'].count().mean()
        avg_adv_per_stock = 100e6  # Assume $100M average ADV per stock
        capacity_factor = 0.001  # Conservative capacity factor

        capacity = avg_stocks_per_day * avg_adv_per_stock * capacity_factor
        return capacity

    def _calculate_backtest_statistics(
        self,
        returns: pd.Series,
        avg_turnover: float,
        avg_capacity: float
    ) -> Dict[str, Any]:
        """Calculate comprehensive backtest statistics"""

        if returns.empty:
            return {"error": "No returns data"}

        # Basic return statistics
        total_return = (1 + returns).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(returns)) - 1 if len(returns) > 0 else 0
        volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0

        # Drawdown analysis
        cumulative = (1 + returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak
        max_drawdown = drawdown.min()

        # Win rate and profit factor
        winning_days = (returns > 0).sum()
        win_rate = winning_days / len(returns)

        avg_win = returns[returns > 0].mean() if winning_days > 0 else 0
        avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

        # Transaction costs
        daily_cost_bps = self.cost_model.estimate_daily_cost(avg_turnover, avg_capacity / 100)  # Rough ADV estimate
        daily_cost = daily_cost_bps / 10000  # Convert bps to decimal
        cost_adjusted_returns = returns - daily_cost
        cost_adjusted_sharpe = (
            cost_adjusted_returns.mean() / cost_adjusted_returns.std() * np.sqrt(252)
            if cost_adjusted_returns.std() > 0 else 0
        )

        return {
            "sharpe_ratio": sharpe_ratio,
            "annualized_return": annualized_return,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_return": total_return,
            "volatility": volatility,
            "cost_adjusted_sharpe": cost_adjusted_sharpe,
            "turnover": avg_turnover,
            "capacity_estimate": avg_capacity,
            "trading_days": len(returns),
            "daily_cost_bps": daily_cost_bps,
        }


class BacktestValidationPipeline:
    """
    End-to-end backtesting validation pipeline
    """

    def __init__(
        self,
        backtester: Optional[WalkForwardBacktester] = None,
        quality_gate_config: Optional[Dict[str, Any]] = None
    ):
        self.backtester = backtester or WalkForwardBacktester()
        self.quality_gate_config = quality_gate_config or {}

    def validate_factors(
        self,
        factors_data: Dict[str, pd.DataFrame],
        returns_data: pd.DataFrame,
        backtest_start: datetime,
        backtest_end: datetime
    ) -> Dict[str, Dict[str, Any]]:
        """
        Validate multiple factors through backtesting

        Args:
            factors_data: Dictionary of factor_name -> factor_panel
            returns_data: Forward returns panel
            backtest_start: Backtest start date
            backtest_end: Backtest end date

        Returns:
            Dictionary of factor_name -> validation_results
        """
        results = {}

        for factor_name, factor_panel in factors_data.items():
            try:
                logger.info(f"Backtesting factor: {factor_name}")

                backtest_result = self.backtester.run_walk_forward(
                    factor_panel, returns_data, backtest_start, backtest_end
                )

                # Apply quality thresholds
                quality_assessment = self._assess_quality(backtest_result)

                results[factor_name] = {
                    "backtest_result": backtest_result,
                    "quality_assessment": quality_assessment,
                    "recommendation": self._generate_recommendation(quality_assessment)
                }

            except Exception as e:
                logger.error(f"Backtesting failed for {factor_name}: {e}")
                results[factor_name] = {
                    "error": str(e),
                    "backtest_result": {},
                    "quality_assessment": "failed",
                    "recommendation": "debug_required"
                }

        return results

    def _assess_quality(self, backtest_result: Dict[str, Any]) -> str:
        """Assess overall quality of backtest results"""
        if "error" in backtest_result:
            return "error"

        sharpe = backtest_result.get("sharpe_ratio", 0)
        cost_adjusted_sharpe = backtest_result.get("cost_adjusted_sharpe", 0)
        max_dd = backtest_result.get("max_drawdown", 1)

        # Quality thresholds
        if cost_adjusted_sharpe > 1.0 and max_dd < 0.2:
            return "excellent"
        elif cost_adjusted_sharpe > 0.5 and max_dd < 0.3:
            return "good"
        elif sharpe > 0.3:
            return "acceptable"
        elif sharpe > 0:
            return "marginal"
        else:
            return "poor"

    def _generate_recommendation(self, quality: str) -> str:
        """Generate production recommendation based on quality"""
        recommendations = {
            "excellent": "production_ready",
            "good": "production_with_monitoring",
            "acceptable": "paper_trading",
            "marginal": "further_research",
            "poor": "reject",
            "error": "debug_required"
        }
        return recommendations.get(quality, "further_research")