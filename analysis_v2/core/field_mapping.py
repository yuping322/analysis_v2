"""字段标准化映射配置

定义数据源列名到标准列名的映射，供数据适配器使用。
提供运行时列名校验，防止 KeyError 崩溃。
同时提供数据源校验清单模块，用于验证数据质量。

数据源字段说明:
- 新浪API: date, open, high, low, close, volume, amount (完整OHLCVA)
  - volume: 成交量(股)
  - amount: 成交额(元)

- 腾讯API: date, open, close, high, low, amount (无volume)
  - amount: 成交额(万元)，需要 * 10000 转换为元
  - volume: 通过 amount / close 推算
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
import pandas as pd


@dataclass(frozen=True)
class Constraint:
    name: str
    check: Callable[[pd.DataFrame, str], "CheckResult"]


@dataclass
class CheckResult:
    passed: bool
    check_type: str
    column: Optional[str]
    message: str

    def __post_init__(self):
        if self.passed and not self.message:
            self.message = f"{self.check_type} check passed" + (f" for column {self.column}" if self.column else "")


@dataclass
class ValidationReport:
    category: str
    method_name: str
    results: List[CheckResult]

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> str:
        if self.passed:
            return f"{self.category} ✓"
        errors = [r for r in self.results if not r.passed]
        error_parts = []
        missing = [r for r in errors if r.check_type == "column_exists"]
        if missing:
            cols = [r.column for r in missing if r.column]
            error_parts.append(f"missing [{', '.join(cols)}]")
        dtype_errors = [r for r in errors if r.check_type == "dtype"]
        if dtype_errors:
            cols = [r.column for r in dtype_errors if r.column]
            error_parts.append(f"type error in [{', '.join(cols)}]")
        other_errors = [r for r in errors if r.check_type not in ("column_exists", "dtype")]
        if other_errors:
            error_parts.extend([r.message for r in other_errors])
        return f"{self.category} ✗: {', '.join(error_parts)}"

    @property
    def errors(self) -> List[str]:
        return [r.message for r in self.results if not r.passed]


@dataclass
class DataSpec:
    name: str
    required_columns: Set[str]
    dtypes: Dict[str, str]
    index_type: Optional[str] = None
    constraints: List[Constraint] = field(default_factory=list)
    dtype_alternatives: Dict[str, Set[str]] = field(default_factory=dict)


def _check(spec: DataSpec, df: pd.DataFrame, method_name: str) -> ValidationReport:
    results: List[CheckResult] = []

    if df is None or (hasattr(df, 'empty') and df.empty):
        for col in spec.required_columns:
            results.append(CheckResult(
                passed=False,
                check_type="column_exists",
                column=col,
                message=f"DataFrame is empty or None"
            ))
        return ValidationReport(category=spec.name, method_name=method_name, results=results)

    df_cols = {col.lower() for col in df.columns}
    df_index_name = df.index.name.lower() if df.index.name else None

    for col in spec.required_columns:
        col_lower = col.lower()
        if col_lower not in df_cols:
            results.append(CheckResult(
                passed=False,
                check_type="column_exists",
                column=col,
                message=f"Missing required column: {col}"
            ))

    for col, expected_dtype in spec.dtypes.items():
        col_lower = col.lower()
        if col_lower in df_cols:
            actual_dtype = str(df[col_lower].dtype)
            allowed_dtypes = spec.dtype_alternatives.get(col, {expected_dtype})
            if actual_dtype not in allowed_dtypes:
                results.append(CheckResult(
                    passed=False,
                    check_type="dtype",
                    column=col,
                    message=f"Column {col} has dtype {actual_dtype}, expected one of {allowed_dtypes}"
                ))

    if spec.index_type is not None:
        expected_idx_type = spec.index_type
        index_passed = False
        if expected_idx_type == "DatetimeIndex":
            index_passed = isinstance(df.index, pd.DatetimeIndex)
        elif expected_idx_type == "object":
            index_passed = isinstance(df.index, pd.Index) and df.index.dtype == "object"
        elif expected_idx_type == "Int64Index" or expected_idx_type == "int64":
            index_passed = isinstance(df.index, pd.Index) and pd.api.types.is_integer_dtype(df.index)
        if not index_passed:
            results.append(CheckResult(
                passed=False,
                check_type="index_type",
                column=None,
                message=f"Index has type {type(df.index).__name__}, expected {expected_idx_type}"
            ))

    for constraint in spec.constraints:
        result = constraint.check(df, spec.name)
        if not result.passed or result.message:
            results.append(result)

    return ValidationReport(category=spec.name, method_name=method_name, results=results)


OHLCV_SPEC = DataSpec(
    name="ohlcv",
    required_columns={"open", "high", "low", "close", "volume", "amount"},
    dtypes={"open": "float64", "high": "float64", "low": "float64", "close": "float64", "volume": "float64", "amount": "float64"},
    dtype_alternatives={"volume": {"int64", "float64"}},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="price_non_negative",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool(all((df[col] >= 0).all() for col in ["open", "high", "low", "close"] if col in df.columns)),
                    check_type="value_positive",
                    column=None,
                    message="Price columns must be non-negative"
                ) if all(col in df.columns for col in ["open", "high", "low", "close"]) else CheckResult(passed=True, check_type="value_positive", column=None, message="skip")
            )
        ),
        Constraint(
            name="non_null",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool(df[["open", "high", "low", "close", "volume", "amount"]].notna().all().all()),
                    check_type="non_null",
                    column=None,
                    message="OHLCV columns contain null values"
                ) if all(col in df.columns for col in ["open", "high", "low", "close", "volume", "amount"]) else CheckResult(passed=True, check_type="non_null", column=None, message="skip")
            )
        ),
    ]
)

VALUATION_SPEC = DataSpec(
    name="valuation",
    required_columns={"pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"},
    dtypes={"pe_ratio": "float64", "pb_ratio": "float64", "ps_ratio": "float64", "pcf_ratio": "float64", "market_cap": "float64", "circulating_market_cap": "float64"},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="market_cap_positive",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool((df["market_cap"] > 0).all()),
                    check_type="value_positive",
                    column="market_cap",
                    message="market_cap must be positive" if not (df["market_cap"] > 0).all() else ""
                ) if "market_cap" in df.columns else CheckResult(passed=True, check_type="value_positive", column=None, message="skip")
            )
        ),
        Constraint(
            name="pe_positive",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool((df["pe_ratio"] > 0).all()),
                    check_type="value_positive",
                    column="pe_ratio",
                    message="pe_ratio must be positive" if not (df["pe_ratio"] > 0).all() else ""
                ) if "pe_ratio" in df.columns else CheckResult(passed=True, check_type="value_positive", column=None, message="skip")
            )
        ),
    ]
)

MONEY_FLOW_SPEC = DataSpec(
    name="money_flow",
    required_columns={"net_inflow", "net_inflow_small", "net_inflow_medium", "net_inflow_large", "net_inflow_super"},
    dtypes={"net_inflow": "float64", "net_inflow_small": "float64", "net_inflow_medium": "float64", "net_inflow_large": "float64", "net_inflow_super": "float64"},
    index_type="DatetimeIndex",
)

NORTH_MONEY_SPEC = DataSpec(
    name="north_money",
    required_columns={"net_inflow", "buy_amount", "sell_amount"},
    dtypes={"net_inflow": "float64", "buy_amount": "float64", "sell_amount": "float64"},
    index_type="DatetimeIndex",
)

NORTH_MONEY_HOLDINGS_SPEC = DataSpec(
    name="north_money_holdings",
    required_columns={"hold_shares", "hold_ratio", "hold_amount"},
    dtypes={"hold_shares": "float64", "hold_ratio": "float64", "hold_amount": "float64"},
    index_type="DatetimeIndex",
)

MARKET_SPOT_SPEC = DataSpec(
    name="market_spot",
    required_columns={"close", "change_pct", "volume", "amount", "market_cap"},
    dtypes={"close": "float64", "change_pct": "float64", "volume": "float64", "amount": "float64", "market_cap": "float64"},
    dtype_alternatives={"volume": {"int64", "float64"}},
    index_type="object",
)

FINANCIAL_SPEC = DataSpec(
    name="financial",
    required_columns={"roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset", "current_ratio", "quick_ratio", "asset_turnover", "inventory_turnover", "receivables_turnover"},
    dtypes={"roe": "float64", "roa": "float64", "gross_profit_margin": "float64", "net_profit_margin": "float64", "debt_to_asset": "float64", "current_ratio": "float64", "quick_ratio": "float64", "asset_turnover": "float64", "inventory_turnover": "float64", "receivables_turnover": "float64"},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="range_check",
            check=lambda df, cat: (
                CheckResult(
                    passed=all(((df[col] >= -100) & (df[col] <= 100)).all() for col in ["roe", "roa", "gross_profit_margin", "net_profit_margin"] if col in df.columns),
                    check_type="range",
                    column=None,
                    message="Financial ratios must be between -100 and 100" if not all(((df[col] >= -100) & (df[col] <= 100)).all() for col in ["roe", "roa", "gross_profit_margin", "net_profit_margin"] if col in df.columns) else ""
                ) if all(col in df.columns for col in ["roe", "roa", "gross_profit_margin", "net_profit_margin"]) else CheckResult(passed=True, check_type="range", column=None, message="skip")
            )
        ),
    ]
)


class DataSourceValidator:
    _SPECS = {
        "get_stock_daily": OHLCV_SPEC,
        "get_index_daily": OHLCV_SPEC,
        "get_industry_daily": OHLCV_SPEC,
        "get_stock_minute": OHLCV_SPEC,
        "get_valuation": VALUATION_SPEC,
        "get_finance_indicators": FINANCIAL_SPEC,
        "get_money_flow": MONEY_FLOW_SPEC,
        "get_north_money": NORTH_MONEY_SPEC,
        "get_north_money_holdings": NORTH_MONEY_HOLDINGS_SPEC,
        "get_market_spot": MARKET_SPOT_SPEC,
    }

    def validate_ohlcv(self, df: pd.DataFrame, name: str = "get_stock_daily") -> ValidationReport:
        return _check(OHLCV_SPEC, df, name)

    def validate_valuation(self, df: pd.DataFrame, name: str = "get_valuation") -> ValidationReport:
        return _check(VALUATION_SPEC, df, name)

    def validate_financial(self, df: pd.DataFrame, name: str = "get_finance_indicators") -> ValidationReport:
        return _check(FINANCIAL_SPEC, df, name)

    def validate_money_flow(self, df: pd.DataFrame, name: str = "get_money_flow") -> ValidationReport:
        return _check(MONEY_FLOW_SPEC, df, name)

    def validate_market_spot(self, df: pd.DataFrame, name: str = "get_market_spot") -> ValidationReport:
        return _check(MARKET_SPOT_SPEC, df, name)

    def validate_industry(self, df: pd.DataFrame, name: str = "get_industry_daily") -> ValidationReport:
        return _check(OHLCV_SPEC, df, name)

    def validate_north_money(self, df: pd.DataFrame, name: str = "get_north_money") -> ValidationReport:
        df_cols_lower = {col.lower() for col in df.columns}
        if "hold_shares" in df_cols_lower:
            return _check(NORTH_MONEY_HOLDINGS_SPEC, df, name)
        return _check(NORTH_MONEY_SPEC, df, name)

    def validate_all(self, method_results: Dict[str, pd.DataFrame]) -> Tuple[List[ValidationReport], List[str]]:
        reports = []
        warnings = []
        for method_name, df in method_results.items():
            spec = self._SPECS.get(method_name)
            if spec is not None:
                reports.append(_check(spec, df, method_name))
            else:
                warnings.append(f"Unknown method '{method_name}', no spec defined - skipped")
        return reports, warnings


STANDARD_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]

REQUIRED_OHLCV = {"open", "high", "low", "close", "amount"}
REQUIRED_OHLCVA = {"open", "high", "low", "close", "volume", "amount"}

FIELD_UNITS: Dict[str, str] = {
    "open": "元",
    "high": "元",
    "low": "元",
    "close": "元",
    "volume": "股",
    "amount": "元",
}

FIELD_TYPES: Dict[str, str] = {
    "date": "datetime",
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "int64",
    "amount": "float64",
}

TX_API_MAPPING: Dict[str, str] = {
    "date": "date",
    "open": "open",
    "close": "close",
    "high": "high",
    "low": "low",
    "amount": "amount",
}

SINA_API_MAPPING: Dict[str, str] = {
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "amount": "amount",
}

VOLUME_ALIASES = {"volume", "money"}
AMOUNT_ALIASES = {"amount", "money"}


def apply_field_mapping(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    rename_map = {k: v for k, v in mapping.items() if k in df.columns}
    return df.rename(columns=rename_map)


def get_df_column_set(df: pd.DataFrame) -> Set[str]:
    return {col.lower() for col in df.columns}


def require_columns(df: pd.DataFrame, *required: str) -> None:
    if df.empty:
        raise ValueError("DataFrame is empty, cannot validate required columns")
    df_cols = get_df_column_set(df)
    missing = [col for col in required if col.lower() not in df_cols]
    if missing:
        raise KeyError(f"Missing required columns: {missing}, available: {list(df.columns)}")


def get_missing_columns(df: pd.DataFrame, required: List[str]) -> List[str]:
    if df.empty:
        return required
    df_cols = get_df_column_set(df)
    return [col for col in required if col.lower() not in df_cols]


def get_optional_columns(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    if df.empty:
        return None
    df_cols = get_df_column_set(df)
    for col in candidates:
        if col.lower() in df_cols:
            return col
    return None


def resolve_volume_or_amount(df: pd.DataFrame) -> str:
    col = get_optional_columns(df, list(VOLUME_ALIASES))
    if col is None:
        raise KeyError(
            f"Neither volume nor money column found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )
    return col


def validate_ohlcva_columns(df: pd.DataFrame, require_volume: bool = True) -> bool:
    if df.empty:
        return False
    required = {"open", "high", "low", "close", "amount"}
    if require_volume:
        required.update({"volume"})
    df_cols = get_df_column_set(df)
    return required.issubset(df_cols)


def standardize_ohlcva(df: pd.DataFrame, require_volume: bool = True) -> pd.DataFrame:
    require_columns(df, "open", "high", "low", "close", "amount")
    df = df.copy()
    df.columns = df.columns.str.lower()
    if require_volume:
        vol_col = get_optional_columns(df, list(VOLUME_ALIASES))
        if vol_col is not None and vol_col != "volume":
            df = df.rename(columns={vol_col: "volume"})
        else:
            require_columns(df, "volume")
    return df
