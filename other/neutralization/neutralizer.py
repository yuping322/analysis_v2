"""
Layer 5: Factor Neutralization

Removes market, industry, and style factor exposures to isolate
pure alternative alpha signals.
"""

from typing import Dict, List, Optional, Any, Union, Tuple
import pandas as pd
import numpy as np
import statsmodels.api as sm
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class NeutralizationResult:
    """Result of factor neutralization"""
    neutralized_factor: pd.Series
    r_squared: float
    residuals: pd.Series
    coefficients: Dict[str, float]
    intercept: float


class FactorNeutralizer:
    """
    Neutralizes factors against market, industry, and style factors.

    The goal is to remove known sources of return to isolate the
    incremental alpha from alternative data.
    """

    def __init__(self, risk_model_config: Optional[Dict[str, Any]] = None):
        """
        Initialize neutralizer with risk model configuration

        Args:
            risk_model_config: Configuration for risk model factors
        """
        self.config = risk_model_config or self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default risk model configuration"""
        return {
            "market_factor": "market_return",
            "industry_factors": True,
            "style_factors": ["size", "value", "momentum", "quality", "volatility"],
            "newey_west_lags": 5,  # For autocorrelation correction
            "min_observations": 60,
            "max_r_squared": 0.95  # Alert if neutralization explains too much
        }

    def neutralize_factor(
        self,
        factor_values: pd.Series,
        market_caps: pd.Series,
        industry_dummies: pd.DataFrame,
        style_factors: Optional[pd.DataFrame] = None,
        entity_ids: Optional[List[str]] = None,
        dates: Optional[List[Any]] = None
    ) -> NeutralizationResult:
        """
        Neutralize a factor against market, industry, and style factors.

        Uses OLS regression to remove known factor exposures:
        factor_neutralized = factor - predicted_from_risk_factors

        Args:
            factor_values: Factor values to neutralize (index should be entity_id or multi-index)
            market_caps: Market capitalization for size factor
            industry_dummies: Industry classification dummies
            style_factors: Additional style factors (momentum, value, etc.)
            entity_ids: Entity identifiers (if not in index)
            dates: Dates for time-series neutralization (if applicable)

        Returns:
            NeutralizationResult with neutralized factor and diagnostics
        """
        # Prepare design matrix
        X = self._build_design_matrix(
            factor_values, market_caps, industry_dummies, style_factors
        )

        if X.empty or len(X) < self.config["min_observations"]:
            logger.warning("Insufficient data for neutralization")
            return NeutralizationResult(
                neutralized_factor=factor_values,
                r_squared=0.0,
                residuals=factor_values,
                coefficients={},
                intercept=0.0
            )

        # Run OLS regression
        try:
            # Add constant for intercept
            X_with_const = sm.add_constant(X)

            # Use Newey-West standard errors if configured
            if self.config.get("newey_west_lags", 0) > 0:
                model = sm.OLS(factor_values.loc[X.index], X_with_const).fit(
                    cov_type='HAC',
                    cov_kwds={'maxlags': self.config["newey_west_lags"]}
                )
            else:
                model = sm.OLS(factor_values.loc[X.index], X_with_const).fit()

            # Calculate neutralized factor (residuals)
            neutralized = model.resid

            # Align with original index
            neutralized_factor = factor_values.copy()
            neutralized_factor.loc[neutralized.index] = neutralized

            # Check for over-neutralization
            r_squared = model.rsquared
            if r_squared > self.config["max_r_squared"]:
                logger.warning(
                    f"High R² ({r_squared:.3f}) suggests over-neutralization. "
                    f"Factor may be proxy for known risk factors."
                )

            return NeutralizationResult(
                neutralized_factor=neutralized_factor,
                r_squared=r_squared,
                residuals=neutralized,
                coefficients=dict(model.params),
                intercept=model.params.get('const', 0.0)
            )

        except Exception as e:
            logger.error(f"Neutralization failed: {e}")
            return NeutralizationResult(
                neutralized_factor=factor_values,
                r_squared=0.0,
                residuals=factor_values,
                coefficients={},
                intercept=0.0
            )

    def _build_design_matrix(
        self,
        factor_values: pd.Series,
        market_caps: pd.Series,
        industry_dummies: pd.DataFrame,
        style_factors: Optional[pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Build the design matrix for regression

        Includes:
        - Log market cap (size factor)
        - Industry dummies
        - Style factors (if provided)
        """
        # Get common entities
        entities = factor_values.dropna().index
        if hasattr(entities, 'levels'):  # MultiIndex
            entities = entities.get_level_values(0).unique()

        # Size factor: log market cap
        size_factor = pd.Series(index=entities, dtype=float)
        if not market_caps.empty:
            # Assume market_caps is indexed by entity
            common_entities = entities.intersection(market_caps.index)
            size_factor.loc[common_entities] = np.log(market_caps.loc[common_entities])

        # Industry factors
        industry_factors = pd.DataFrame(index=entities)
        if not industry_dummies.empty:
            # Assume industry_dummies is entity × industry
            common_entities = entities.intersection(industry_dummies.index)
            industry_factors = industry_dummies.loc[common_entities]

        # Style factors
        style_factor_matrix = pd.DataFrame(index=entities)
        if style_factors is not None and not style_factors.empty:
            common_entities = entities.intersection(style_factors.index)
            style_factor_matrix = style_factors.loc[common_entities]

        # Combine all factors
        design_matrix = pd.concat([
            size_factor.rename("log_market_cap"),
            industry_factors,
            style_factor_matrix
        ], axis=1)

        # Remove columns with all NaN
        design_matrix = design_matrix.dropna(axis=1, how='all')

        # Forward fill missing values (conservative approach)
        design_matrix = design_matrix.fillna(method='ffill', limit=5)

        return design_matrix

    def neutralize_cross_section(
        self,
        factor_panel: pd.DataFrame,
        market_data: pd.DataFrame,
        neutralization_config: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """
        Neutralize factors across cross-sections (per date)

        Args:
            factor_panel: DataFrame with entity_id, date, factor_value columns
            market_data: DataFrame with market cap and industry data
            neutralization_config: Custom config for this neutralization

        Returns:
            DataFrame with neutralized factor values
        """
        if factor_panel.empty:
            return factor_panel

        config = neutralization_config or self.config
        neutralized_results = []

        # Group by date for cross-sectional neutralization
        for date, date_data in factor_panel.groupby('date'):
            try:
                # Get market data for this date
                date_market_data = market_data.get(date, pd.DataFrame())
                if date_market_data.empty:
                    logger.warning(f"No market data for {date}, skipping neutralization")
                    neutralized_results.append(date_data)
                    continue

                # Prepare factor values
                factor_values = date_data.set_index('entity_id')['factor_value']

                # Get market cap and industry data
                market_caps = date_market_data.get('market_cap', pd.Series())
                industry_dummies = date_market_data.get('industry_dummies', pd.DataFrame())

                # Neutralize
                result = self.neutralize_factor(
                    factor_values, market_caps, industry_dummies
                )

                # Add neutralized values back
                date_data = date_data.copy()
                date_data['factor_value_neutralized'] = result.neutralized_factor.loc[date_data['entity_id']].values
                date_data['neutralization_r_squared'] = result.r_squared

                neutralized_results.append(date_data)

            except Exception as e:
                logger.error(f"Cross-sectional neutralization failed for {date}: {e}")
                # Keep original values
                date_data = date_data.copy()
                date_data['factor_value_neutralized'] = date_data['factor_value']
                date_data['neutralization_r_squared'] = np.nan
                neutralized_results.append(date_data)

        return pd.concat(neutralized_results, ignore_index=True)

    def validate_neutralization(
        self,
        neutralized_factor: pd.Series,
        original_factor: pd.Series,
        market_caps: pd.Series,
        industry_dummies: pd.DataFrame,
        style_factors: Optional[pd.DataFrame] = None,
        threshold: float = 0.05
    ) -> Dict[str, Any]:
        """
        Validate that neutralization was effective

        Checks that the neutralized factor has low correlation
        with known risk factors.

        Args:
            neutralized_factor: The neutralized factor
            original_factor: Original factor before neutralization
            market_caps: Market cap data
            industry_dummies: Industry classification
            style_factors: Style factors
            threshold: Maximum allowed R² for validation

        Returns:
            Validation results dictionary
        """
        # Test neutralization effectiveness
        test_result = self.neutralize_factor(
            neutralized_factor, market_caps, industry_dummies, style_factors
        )

        validation = {
            "neutralization_effective": test_result.r_squared < threshold,
            "residual_r_squared": test_result.r_squared,
            "neutralization_removed_variance": 1 - (neutralized_factor.var() / original_factor.var()),
            "warnings": []
        }

        if not validation["neutralization_effective"]:
            validation["warnings"].append(
                f"Neutralized factor still explains {test_result.r_squared:.1%} "
                f"of risk factor variation (threshold: {threshold:.1%})"
            )

        if validation["neutralization_removed_variance"] < 0.1:
            validation["warnings"].append(
                "Neutralization removed less than 10% of original variance. "
                "Factor may not be correlated with known risk factors."
            )

        return validation


class StyleFactorLibrary:
    """
    Library of common style factors for neutralization
    """

    @staticmethod
    def momentum(prices: pd.DataFrame, window: int = 252) -> pd.Series:
        """Price momentum factor"""
        returns = prices.pct_change()
        momentum = returns.rolling(window).mean()
        return momentum.stack() if isinstance(momentum, pd.DataFrame) else momentum

    @staticmethod
    def value(
        market_caps: pd.Series,
        fundamentals: pd.DataFrame,
        value_measure: str = "book_to_market"
    ) -> pd.Series:
        """Value factor (B/M ratio or similar)"""
        if value_measure in fundamentals.columns:
            value = fundamentals[value_measure]
        else:
            # Fallback: use inverse of market cap as proxy
            value = 1.0 / market_caps
        return value

    @staticmethod
    def quality(
        fundamentals: pd.DataFrame,
        quality_measures: List[str] = None
    ) -> pd.Series:
        """Quality factor composite"""
        if quality_measures is None:
            quality_measures = ["roe", "roa", "profit_margin"]

        quality_scores = []
        for measure in quality_measures:
            if measure in fundamentals.columns:
                # Z-score normalize each measure
                measure_z = (fundamentals[measure] - fundamentals[measure].mean()) / fundamentals[measure].std()
                quality_scores.append(measure_z)

        if not quality_scores:
            return pd.Series(dtype=float)

        # Average quality measures
        quality_factor = pd.concat(quality_scores, axis=1).mean(axis=1)
        return quality_factor

    @staticmethod
    def volatility(returns: pd.DataFrame, window: int = 252) -> pd.Series:
        """Volatility factor"""
        vol = returns.rolling(window).std()
        return vol.stack() if isinstance(vol, pd.DataFrame) else vol