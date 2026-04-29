"""Type definitions for alt_data_pipeline."""

from typing import Dict, List, Optional, Union, Any, Literal
from datetime import datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel


# Basic data types
Symbol = str
DateStr = str
Timestamp = Union[str, datetime, pd.Timestamp]
Numeric = Union[int, float]

# Data structures
OHLCV = Dict[str, Union[str, Numeric]]  # Open, High, Low, Close, Volume

# Enums
AdjustType = Literal["qfq", "hfq", "none"]  # 前复权，后复权，不复权
ReportPeriod = Literal["annual", "quarterly", "monthly"]
MinuteFreq = Literal["1m", "5m", "15m", "30m", "60m"]
IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3", "zjw", "jq_l1", "jq_l2"]

# Financial data types
class FinancialData(BaseModel):
    """Financial statement data."""
    symbol: Symbol
    report_date: DateStr
    period: ReportPeriod
    revenue: Optional[Numeric] = None
    net_profit: Optional[Numeric] = None
    total_assets: Optional[Numeric] = None
    total_liabilities: Optional[Numeric] = None
    equity: Optional[Numeric] = None

class ValuationData(BaseModel):
    """Valuation data."""
    symbol: Symbol
    date: DateStr
    pe_ratio: Optional[Numeric] = None
    pb_ratio: Optional[Numeric] = None
    market_cap: Optional[Numeric] = None
    circulating_cap: Optional[Numeric] = None

# Indicator results
class IndicatorResult(BaseModel):
    """Technical indicator result."""
    name: str
    data: pd.Series
    params: Dict[str, Any] = {}

class Signal(BaseModel):
    """Trading signal."""
    symbol: Symbol
    signal_type: str
    direction: Literal["buy", "sell", "hold"]
    strength: Numeric
    timestamp: Timestamp
    metadata: Dict[str, Any] = {}

class FactorValue(BaseModel):
    """Factor value for a security."""
    symbol: Symbol
    factor_name: str
    value: Numeric
    date: DateStr
    neutralized: bool = False

# Risk metrics
class VolatilityResult(BaseModel):
    """Volatility calculation result."""
    symbol: Symbol
    volatility: Numeric
    period: str
    method: str = "std"

class DrawdownResult(BaseModel):
    """Drawdown calculation result."""
    symbol: Symbol
    max_drawdown: Numeric
    current_drawdown: Numeric
    peak_date: DateStr
    trough_date: DateStr

# API response types
class APIResponse(BaseModel):
    """Generic API response."""
    success: bool
    data: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = {}

# Configuration types
class DataSourceContext(BaseModel):
    """Data source context."""
    source_name: str
    config: Dict[str, Any]
    timeout: int = 30
    retries: int = 3

# Abstract base classes for type hints
class AbstractDataSource:
    """Abstract data source interface."""
    pass

FinancialTable = Literal[
    "income_statement",
    "balance_sheet",
    "cash_flow",
    "financial_indicators"
]

# Utility types
DataFrame = pd.DataFrame
Series = pd.Series
ArrayLike = Union[List[Numeric], pd.Series, pd.DataFrame]

# File path types
ConfigFile = Path
DataFile = Path
LogFile = Path

# Export all types
__all__ = [
    # Basic types
    "Symbol", "DateStr", "Timestamp", "Numeric", "OHLCV",
    # Enums
    "AdjustType", "ReportPeriod", "MinuteFreq", "IndustryLevel",
    # Models
    "FinancialData", "ValuationData", "IndicatorResult", "Signal",
    "FactorValue", "VolatilityResult", "DrawdownResult", "APIResponse",
    "DataSourceContext",
    # Abstract types
    "AbstractDataSource", "FinancialTable",
    # Utility types
    "DataFrame", "Series", "ArrayLike", "ConfigFile", "DataFile", "LogFile",
]