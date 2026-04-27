"""Macro data interfaces.

Provides validators for macro data related interfaces:
- get_bond_yield: Bond yield data
- get_market_spot: Market spot data
- get_money_flow: Money flow data
- get_north_money: North money flow data
- get_north_money_holdings: North money holdings data
"""

from .get_bond_yield import (
    validate_params as validate_get_bond_yield_params,
    validate_result as validate_get_bond_yield_result,
    validate_params_and_result as validate_get_bond_yield_params_and_result,
    BondYieldValidationError,
)

from .get_market_spot import (
    validate_params as validate_get_market_spot_params,
    validate_result as validate_get_market_spot_result,
    validate_params_and_result as validate_get_market_spot_params_and_result,
    MarketSpotValidationError,
)

from .get_money_flow import (
    validate_params as validate_get_money_flow_params,
    validate_result as validate_get_money_flow_result,
    validate_params_and_result as validate_get_money_flow_params_and_result,
    MoneyFlowValidationError,
)

from .get_north_money import (
    validate_params as validate_get_north_money_params,
    validate_result as validate_get_north_money_result,
    validate_params_and_result as validate_get_north_money_params_and_result,
    NorthMoneyValidationError,
)

from .get_north_money_holdings import (
    validate_params as validate_get_north_money_holdings_params,
    validate_result as validate_get_north_money_holdings_result,
    validate_params_and_result as validate_get_north_money_holdings_params_and_result,
    NorthMoneyHoldingsValidationError,
)

__all__ = [
    "validate_get_bond_yield_params",
    "validate_get_bond_yield_result",
    "validate_get_bond_yield_params_and_result",
    "BondYieldValidationError",
    "validate_get_market_spot_params",
    "validate_get_market_spot_result",
    "validate_get_market_spot_params_and_result",
    "MarketSpotValidationError",
    "validate_get_money_flow_params",
    "validate_get_money_flow_result",
    "validate_get_money_flow_params_and_result",
    "MoneyFlowValidationError",
    "validate_get_north_money_params",
    "validate_get_north_money_result",
    "validate_get_north_money_params_and_result",
    "NorthMoneyValidationError",
    "validate_get_north_money_holdings_params",
    "validate_get_north_money_holdings_result",
    "validate_get_north_money_holdings_params_and_result",
    "NorthMoneyHoldingsValidationError",
]