"""
Layer 6: Quality Gate

Validates factor quality through statistical testing, IC analysis,
and multiple testing correction before allowing factors to proceed
to backtesting and production.
"""

from typing import Dict, List, Optional, Any, Tuple, Union
import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats.multitest import fdrcorrection
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class FactorStatus(Enum):
    """Factor validation status"""
    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    PENDING = "pending"


@dataclass
class QualityMetrics:
    """Quality metrics for factor evaluation"""
    ic_mean: float
    ic_std: float
    icir: float
    ic_positive_ratio: float
    rank_ic_t_stat: float
    q1_q5_spread_annualized: float
    coverage_ratio: float
    turnover_ratio: float
    max_drawdown: float
    sharpe_ratio: float
    fdr_adjusted_pvalue: Optional[float] = None


@dataclass
class QualityGateResult:
    """Result of quality gate validation"""
    factor_name: str
    status: FactorStatus
    metrics: QualityMetrics
    passed_checks: List[str]
    failed_checks: List[str]
    warnings: List[str]
    recommendations: List[str]


class QualityGate:
    """
    Quality gate for factor validation.

    Implements comprehensive statistical testing to ensure factors
    have sufficient predictive power and quality for production use.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize quality gate with validation thresholds

        Args:
            config: Configuration for quality thresholds
        """
        self.config = config or self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default quality thresholds"""
        return {
            "ic_mean_threshold": 0.03,  # Minimum |IC| for significance
            "icir_threshold": 0.5,      # Minimum IC Information Ratio
            "ic_positive_ratio_threshold": 0.55,  # Minimum positive IC ratio
            "q1_q5_tstat_threshold": 2.0,  # Minimum t-stat for spread
            "coverage_threshold": 0.6,  # Minimum coverage ratio
            "turnover_max": 0.4,       # Maximum daily turnover (40%)
            "turnover_min": 0.05,      # Minimum daily turnover (5%)
            "max_drawdown_threshold": 0.4,  # Maximum drawdown (40%)
            "sharpe_threshold": 0.0,   # Minimum Sharpe ratio
            "fdr_alpha": 0.05,         # FDR correction significance level
            "min_observations": 60,    # Minimum observations for testing
        }

    def validate_factor(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        factor_name: str,
        forward_periods: List[int] = None
    ) -> QualityGateResult:
        """
        Validate a single factor through quality gate

        Args:
            factor_panel: Factor values (entity_id, date, factor_value)
            returns_panel: Forward returns (entity_id, date, return)
            factor_name: Name of the factor
            forward_periods: Forward return periods to test (default: [1, 5, 21])

        Returns:
            QualityGateResult with validation outcome
        """
        if forward_periods is None:
            forward_periods = [1, 5, 21]  # 1-day, 1-week, 1-month

        if factor_panel.empty or returns_panel.empty:
            return QualityGateResult(
                factor_name=factor_name,
                status=FactorStatus.FAILED,
                metrics=QualityMetrics(
                    ic_mean=0.0, ic_std=0.0, icir=0.0, ic_positive_ratio=0.0,
                    rank_ic_t_stat=0.0, q1_q5_spread_annualized=0.0,
                    coverage_ratio=0.0, turnover_ratio=0.0, max_drawdown=0.0, sharpe_ratio=0.0
                ),
                passed_checks=[],
                failed_checks=["Empty data"],
                warnings=[],
                recommendations=["Provide valid factor and returns data"]
            )

        # Calculate IC for each forward period
        ic_results = {}
        for period in forward_periods:
            ic_series = self._compute_rank_ic(
                factor_panel, returns_panel, forward_period=period
            )
            if not ic_series.empty:
                ic_results[period] = ic_series

        if not ic_results:
            return QualityGateResult(
                factor_name=factor_name,
                status=FactorStatus.FAILED,
                metrics=QualityMetrics(
                    ic_mean=0.0, ic_std=0.0, icir=0.0, ic_positive_ratio=0.0,
                    rank_ic_t_stat=0.0, q1_q5_spread_annualized=0.0,
                    coverage_ratio=0.0, turnover_ratio=0.0, max_drawdown=0.0, sharpe_ratio=0.0
                ),
                passed_checks=[],
                failed_checks=["No valid IC calculations"],
                warnings=[],
                recommendations=["Check data alignment and coverage"]
            )

        # Use primary period (usually 1-day) for main metrics
        primary_period = min(forward_periods)
        primary_ic = ic_results.get(primary_period, pd.Series())

        # Calculate comprehensive quality metrics
        metrics = self._calculate_quality_metrics(
            primary_ic, factor_panel, returns_panel
        )

        # Run validation checks
        passed_checks, failed_checks, warnings, recommendations = self._run_quality_checks(metrics)

        # Determine overall status
        if not failed_checks:
            status = FactorStatus.PASSED
        elif len(failed_checks) <= 2 and warnings:
            status = FactorStatus.WARNING
        else:
            status = FactorStatus.FAILED

        return QualityGateResult(
            factor_name=factor_name,
            status=status,
            metrics=metrics,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            warnings=warnings,
            recommendations=recommendations
        )

    def _compute_rank_ic(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        forward_period: int = 1
    ) -> pd.Series:
        """
        Compute Rank IC for factor vs forward returns

        Args:
            factor_panel: Factor values
            returns_panel: Forward returns
            forward_period: Forward return period

        Returns:
            Series of IC values by date
        """
        # Merge factor and returns
        merged = pd.merge(
            factor_panel,
            returns_panel,
            on=['entity_id', 'date'],
            how='inner'
        )

        if merged.empty:
            return pd.Series()

        # Compute rank IC for each date
        ic_values = []
        dates = []

        for date, group in merged.groupby('date'):
            if len(group) < 10:  # Need minimum observations
                continue

            # Rank IC: Spearman correlation between factor rank and return rank
            ic = group['factor_value'].corr(group['fwd_return'], method='spearman')
            if not np.isnan(ic):
                ic_values.append(ic)
                dates.append(date)

        return pd.Series(ic_values, index=dates)

    def _calculate_quality_metrics(
        self,
        ic_series: pd.Series,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> QualityMetrics:
        """Calculate comprehensive quality metrics"""

        if ic_series.empty:
            return QualityMetrics(
                ic_mean=0.0, ic_std=0.0, icir=0.0, ic_positive_ratio=0.0,
                rank_ic_t_stat=0.0, q1_q5_spread_annualized=0.0,
                coverage_ratio=0.0, turnover_ratio=0.0, max_drawdown=0.0, sharpe_ratio=0.0
            )

        # IC statistics
        ic_mean = ic_series.mean()
        ic_std = ic_series.std()
        icir = abs(ic_mean) / ic_std if ic_std > 0 else 0.0
        ic_positive_ratio = (ic_series > 0).mean()

        # T-statistic for IC mean
        n = len(ic_series)
        ic_t_stat = ic_mean / (ic_std / np.sqrt(n)) if n > 0 and ic_std > 0 else 0.0

        # Quintile spread analysis
        q1_q5_spread = self._calculate_quintile_spread(factor_panel, returns_panel)

        # Coverage and turnover
        coverage_ratio = self._calculate_coverage(factor_panel)
        turnover_ratio = self._calculate_turnover(factor_panel)

        # Backtest statistics (simplified)
        max_drawdown, sharpe = self._calculate_backtest_stats(ic_series)

        return QualityMetrics(
            ic_mean=ic_mean,
            ic_std=ic_std,
            icir=icir,
            ic_positive_ratio=ic_positive_ratio,
            rank_ic_t_stat=ic_t_stat,
            q1_q5_spread_annualized=q1_q5_spread,
            coverage_ratio=coverage_ratio,
            turnover_ratio=turnover_ratio,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe
        )

    def _calculate_quintile_spread(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame
    ) -> float:
        """Calculate annualized Q1-Q5 spread with t-stat"""
        # Simplified implementation - in practice would do proper portfolio backtest
        try:
            # Merge data
            merged = pd.merge(
                factor_panel,
                returns_panel,
                on=['entity_id', 'date'],
                how='inner'
            )

            if merged.empty:
                return 0.0

            # Calculate quintile returns
            quintile_returns = []
            for date, group in merged.groupby('date'):
                if len(group) < 20:  # Need enough stocks
                    continue

                # Sort by factor and get quintile returns
                group = group.sort_values('factor_value')
                n = len(group)
                q1_returns = group.iloc[:n//5]['fwd_return'].mean()
                q5_returns = group.iloc[-n//5:]['fwd_return'].mean()

                spread = q5_returns - q1_returns
                quintile_returns.append(spread)

            if not quintile_returns:
                return 0.0

            # Annualize (assuming daily returns)
            avg_spread = np.mean(quintile_returns)
            annualized_spread = avg_spread * 252

            return annualized_spread

        except Exception as e:
            logger.warning(f"Quintile spread calculation failed: {e}")
            return 0.0

    def _calculate_coverage(self, factor_panel: pd.DataFrame) -> float:
        """Calculate factor coverage ratio"""
        if factor_panel.empty:
            return 0.0

        # Count non-null values per date
        coverage_per_date = factor_panel.groupby('date')['factor_value'].apply(
            lambda x: (~x.isnull()).mean()
        )

        return coverage_per_date.mean()

    def _calculate_turnover(self, factor_panel: pd.DataFrame) -> float:
        """Calculate factor turnover (simplified)"""
        if factor_panel.empty:
            return 0.0

        try:
            # Simple turnover estimate based on rank changes
            # In practice, would calculate actual portfolio turnover
            turnover_estimates = []

            for entity in factor_panel['entity_id'].unique():
                entity_data = factor_panel[factor_panel['entity_id'] == entity].copy()
                entity_data = entity_data.sort_values('date')

                if len(entity_data) < 2:
                    continue

                # Calculate rank changes (simplified)
                entity_data['factor_rank'] = entity_data.groupby('date')['factor_value'].rank()
                rank_changes = entity_data['factor_rank'].diff().abs()
                avg_turnover = rank_changes.mean() / len(entity_data)
                turnover_estimates.append(avg_turnover)

            return np.mean(turnover_estimates) if turnover_estimates else 0.0

        except Exception as e:
            logger.warning(f"Turnover calculation failed: {e}")
            return 0.0

    def _calculate_backtest_stats(self, ic_series: pd.Series) -> Tuple[float, float]:
        """Calculate simplified backtest statistics from IC series"""
        if ic_series.empty:
            return 0.0, 0.0

        # Simplified: assume IC series represents factor returns
        # In practice, would do proper portfolio backtest
        cumulative_returns = (1 + ic_series).cumprod()
        peak = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - peak) / peak
        max_drawdown = drawdown.min()

        # Sharpe ratio
        excess_returns = ic_series  # Assume risk-free rate = 0
        sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(252) if excess_returns.std() > 0 else 0.0

        return abs(max_drawdown), sharpe

    def _run_quality_checks(self, metrics: QualityMetrics) -> Tuple[List[str], List[str], List[str], List[str]]:
        """Run quality validation checks"""
        passed = []
        failed = []
        warnings = []
        recommendations = []

        # IC Mean check
        if abs(metrics.ic_mean) >= self.config["ic_mean_threshold"]:
            passed.append("IC Mean")
        else:
            failed.append("IC Mean")
            recommendations.append(f"IC Mean ({metrics.ic_mean:.3f}) below threshold ({self.config['ic_mean_threshold']})")

        # ICIR check
        if metrics.icir >= self.config["icir_threshold"]:
            passed.append("ICIR")
        else:
            failed.append("ICIR")
            recommendations.append(f"ICIR ({metrics.icir:.2f}) below threshold ({self.config['icir_threshold']})")

        # IC Positive Ratio check
        if metrics.ic_positive_ratio >= self.config["ic_positive_ratio_threshold"]:
            passed.append("IC Positive Ratio")
        else:
            failed.append("IC Positive Ratio")
            recommendations.append(f"IC Positive Ratio ({metrics.ic_positive_ratio:.1%}) below threshold ({self.config['ic_positive_ratio_threshold']:.1%})")

        # Q1-Q5 Spread check
        if abs(metrics.q1_q5_spread_annualized) >= self.config["q1_q5_tstat_threshold"]:
            passed.append("Q1-Q5 Spread")
        else:
            warnings.append("Q1-Q5 Spread")
            recommendations.append("Consider Q1-Q5 spread strength")

        # Coverage check
        if metrics.coverage_ratio >= self.config["coverage_threshold"]:
            passed.append("Coverage")
        else:
            failed.append("Coverage")
            recommendations.append(f"Coverage ({metrics.coverage_ratio:.1%}) below threshold ({self.config['coverage_threshold']:.1%})")

        # Turnover check
        if (self.config["turnover_min"] <= metrics.turnover_ratio <= self.config["turnover_max"]):
            passed.append("Turnover")
        else:
            warnings.append("Turnover")
            recommendations.append(f"Turnover ({metrics.turnover_ratio:.1%}) outside range [{self.config['turnover_min']:.1%}, {self.config['turnover_max']:.1%}]")

        # Max Drawdown check
        if metrics.max_drawdown <= self.config["max_drawdown_threshold"]:
            passed.append("Max Drawdown")
        else:
            warnings.append("Max Drawdown")
            recommendations.append(f"Max Drawdown ({metrics.max_drawdown:.1%}) above threshold ({self.config['max_drawdown_threshold']:.1%})")

        return passed, failed, warnings, recommendations

    def apply_fdr_correction(
        self,
        factor_results: List[QualityGateResult],
        alpha: Optional[float] = None
    ) -> List[QualityGateResult]:
        """
        Apply FDR correction for multiple testing

        Args:
            factor_results: List of quality gate results
            alpha: Significance level (default from config)

        Returns:
            Updated results with FDR-adjusted p-values
        """
        if alpha is None:
            alpha = self.config["fdr_alpha"]

        # Extract p-values (convert t-stats to p-values)
        p_values = []
        valid_results = []

        for result in factor_results:
            if result.metrics.rank_ic_t_stat != 0:
                # Convert t-stat to two-sided p-value
                p_val = 2 * (1 - stats.t.cdf(abs(result.metrics.rank_ic_t_stat), len(result.metrics.__dict__) - 1))
                p_values.append(p_val)
                valid_results.append(result)

        if not p_values:
            return factor_results

        # Apply FDR correction
        rejected, fdr_p_values = fdrcorrection(p_values, alpha=alpha)

        # Update results
        updated_results = []
        for i, result in enumerate(valid_results):
            updated_metrics = result.metrics.__dict__.copy()
            updated_metrics['fdr_adjusted_pvalue'] = fdr_p_values[i]

            updated_result = QualityGateResult(
                factor_name=result.factor_name,
                status=FactorStatus.FAILED if not rejected[i] and result.status == FactorStatus.PASSED else result.status,
                metrics=QualityMetrics(**updated_metrics),
                passed_checks=result.passed_checks,
                failed_checks=result.failed_checks + (["FDR Correction"] if not rejected[i] and result.status == FactorStatus.PASSED else []),
                warnings=result.warnings,
                recommendations=result.recommendations + (["Failed FDR correction"] if not rejected[i] else [])
            )
            updated_results.append(updated_result)

        return updated_results