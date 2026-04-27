"""All interface-specific exception classes."""


class InterfaceError(Exception):
    """Base exception for all interface validation errors."""
    pass


# Market data
class StockDailyValidationError(InterfaceError):
    pass


class StockMinuteValidationError(InterfaceError):
    pass


class CallAuctionValidationError(InterfaceError):
    pass


class IndexDailyValidationError(InterfaceError):
    pass


class IndexComponentsValidationError(InterfaceError):
    pass


class IndustryDailyValidationError(InterfaceError):
    pass


class IndustryListValidationError(InterfaceError):
    pass


class IndustryClassificationValidationError(InterfaceError):
    pass


class StockDailyBatchValidationError(InterfaceError):
    pass


# Macro
class BondYieldValidationError(InterfaceError):
    pass


class MarketSpotValidationError(InterfaceError):
    pass


class MoneyFlowValidationError(InterfaceError):
    pass


class NorthMoneyValidationError(InterfaceError):
    pass


class NorthMoneyHoldingsValidationError(InterfaceError):
    pass


# Auxiliary
class TradingCalendarValidationError(InterfaceError):
    pass


class StockInfoValidationError(InterfaceError):
    pass


class MarginTradingValidationError(InterfaceError):
    pass


class AnalystForecastValidationError(InterfaceError):
    pass


class ShareholderDataValidationError(InterfaceError):
    pass


# Financial
class GetDividendValidationError(InterfaceError):
    pass


class GetFinanceIndicatorsValidationError(InterfaceError):
    pass


class GetFinancialValidationError(InterfaceError):
    pass


# Valuation
class GetIndexValuationValidationError(InterfaceError):
    pass


class GetValuationValidationError(InterfaceError):
    pass


class GetValuationBatchValidationError(InterfaceError):
    pass


# Sub-exceptions for specific interfaces

class AdjustTypeError(StockDailyValidationError):
    pass


class CountValueError(StockDailyValidationError):
    pass


class ParameterTypeError(StockMinuteValidationError):
    pass


class FrequencyError(StockMinuteValidationError):
    pass


class StockCodeError(StockMinuteValidationError):
    pass


class ColumnError(StockMinuteValidationError):
    pass


class MissingKeyError(StockInfoValidationError):
    pass


class TableTypeError(GetFinancialValidationError):
    pass


class PeriodTypeError(GetFinancialValidationError):
    pass


class SymbolsTypeError(StockDailyBatchValidationError):
    pass


class SymbolsEmptyError(StockDailyBatchValidationError):
    pass


class SymbolsItemError(StockDailyBatchValidationError):
    pass


class ReturnDictTypeError(StockDailyBatchValidationError):
    pass


class ReturnDictItemError(StockDailyBatchValidationError):
    pass


class SymbolsFormatError(GetValuationBatchValidationError):
    pass


class LevelError(IndustryClassificationValidationError):
    """Invalid industry classification level."""
    pass


class RequiredColumnsError(InterfaceError):
    """Missing required columns in result DataFrame."""
    pass


# Alias sub-exceptions that reference _shared exception types
class ReturnTypeError(InterfaceError):
    """Return type error (alias of _shared.ReturnTypeError for exception hierarchy)."""
    pass


# Market-data-specific EmptyDataError (different from _shared.EmptyDataError)
class EmptyDataError(StockMinuteValidationError):
    pass
