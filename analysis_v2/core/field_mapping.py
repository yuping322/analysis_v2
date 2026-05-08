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
from __future__ import annotations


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


# =========================================================================
# Financial Statement Specs (get_financial)
# =========================================================================

FINANCIAL_INCOME_SPEC = DataSpec(
    name="financial_income",
    required_columns={
        "net_profit", "operating_revenue", "operating_cost", "operating_profit",
        "total_profit", "net_profit_parent", "sale_expense", "admin_expense",
        "financial_expense", "interest_expense", "income_tax_expense", "eps",
        "adjusted_net_profit",
    },
    dtypes={
        "net_profit": "float64", "operating_revenue": "float64", "operating_cost": "float64",
        "operating_profit": "float64", "total_profit": "float64", "net_profit_parent": "float64",
        "sale_expense": "float64", "admin_expense": "float64", "financial_expense": "float64",
        "interest_expense": "float64", "income_tax_expense": "float64", "eps": "float64",
        "adjusted_net_profit": "float64",
    },
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="revenue_non_negative",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool((df["operating_revenue"] >= 0).all()),
                    check_type="value_non_negative",
                    column="operating_revenue",
                    message="operating_revenue must be non-negative" if not (df["operating_revenue"] >= 0).all() else ""
                ) if "operating_revenue" in df.columns else CheckResult(passed=True, check_type="value_non_negative", column=None, message="skip")
            )
        ),
    ]
)

FINANCIAL_BALANCE_SPEC = DataSpec(
    name="financial_balance",
    required_columns={
        "total_assets", "total_liabilities", "total_equity", "current_assets",
        "current_liabilities", "inventory", "accounts_receivable", "accounts_payable",
        "notes_receivable", "notes_payable", "advance_receipts", "cash_equivalents",
        "fixed_assets", "total_shares", "long_term_debt", "bonds_payable",
        "intangible_assets", "goodwill", "non_current_liabilities", "prepayments",
        "monetary_fund", "construction_in_progress", "engineering_materials",
        "contract_liability",
    },
    dtypes={
        "total_assets": "float64", "total_liabilities": "float64", "total_equity": "float64",
        "current_assets": "float64", "current_liabilities": "float64", "inventory": "float64",
        "accounts_receivable": "float64", "accounts_payable": "float64",
        "notes_receivable": "float64", "notes_payable": "float64", "advance_receipts": "float64",
        "cash_equivalents": "float64", "fixed_assets": "float64", "total_shares": "float64",
        "long_term_debt": "float64", "bonds_payable": "float64", "intangible_assets": "float64",
        "goodwill": "float64", "non_current_liabilities": "float64", "prepayments": "float64",
        "monetary_fund": "float64", "construction_in_progress": "float64",
        "engineering_materials": "float64", "contract_liability": "float64",
    },
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="assets_positive",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool((df["total_assets"] > 0).all()),
                    check_type="value_positive",
                    column="total_assets",
                    message="total_assets must be positive" if not (df["total_assets"] > 0).all() else ""
                ) if "total_assets" in df.columns else CheckResult(passed=True, check_type="value_positive", column=None, message="skip")
            )
        ),
        Constraint(
            name="balance_check",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool(((df["total_assets"] - df["total_liabilities"] - df["total_equity"]).abs() < 1).all()),
                    check_type="balance_equation",
                    column=None,
                    message="total_assets != total_liabilities + total_equity" if not ((df["total_assets"] - df["total_liabilities"] - df["total_equity"]).abs() < 1).all() else ""
                ) if all(col in df.columns for col in ["total_assets", "total_liabilities", "total_equity"]) else CheckResult(passed=True, check_type="balance_equation", column=None, message="skip")
            )
        ),
    ]
)

FINANCIAL_CASHFLOW_SPEC = DataSpec(
    name="financial_cashflow",
    required_columns={"operating_cash_flow", "goods_sale_cash"},
    dtypes={"operating_cash_flow": "float64", "goods_sale_cash": "float64"},
    index_type="DatetimeIndex",
)

# =========================================================================
# Dividend Spec
# =========================================================================

DIVIDEND_SPEC = DataSpec(
    name="dividend",
    required_columns={"cash_dividend", "stock_dividend", "stock_split", "ex_date"},
    dtypes={"cash_dividend": "float64", "stock_dividend": "float64", "stock_split": "float64"},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="ex_date_type",
            check=lambda df, cat: (
                CheckResult(
                    passed=pd.api.types.is_datetime64_any_dtype(df["ex_date"]),
                    check_type="dtype",
                    column="ex_date",
                    message="ex_date must be datetime type" if not pd.api.types.is_datetime64_any_dtype(df["ex_date"]) else ""
                ) if "ex_date" in df.columns else CheckResult(passed=True, check_type="dtype", column=None, message="skip")
            )
        ),
    ]
)

# =========================================================================
# Index Valuation Spec
# =========================================================================

INDEX_VALUATION_SPEC = DataSpec(
    name="index_valuation",
    required_columns={"pe", "pb"},
    dtypes={"pe": "float64", "pb": "float64"},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="valuation_positive",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool((df["pe"] > 0).all()) and bool((df["pb"] > 0).all()),
                    check_type="value_positive",
                    column=None,
                    message="pe and pb must be positive" if not ((df["pe"] > 0).all() and (df["pb"] > 0).all()) else ""
                ) if all(col in df.columns for col in ["pe", "pb"]) else CheckResult(passed=True, check_type="value_positive", column=None, message="skip")
            )
        ),
    ]
)

# =========================================================================
# Analyst Forecast Spec
# =========================================================================

ANALYST_FORECAST_SPEC = DataSpec(
    name="analyst_forecast",
    required_columns={"year", "num_analysts", "eps_mean", "eps_min", "eps_max"},
    dtypes={"year": "int64", "num_analysts": "int64", "eps_mean": "float64", "eps_min": "float64", "eps_max": "float64"},
    index_type="DatetimeIndex",
    dtype_alternatives={"year": {"int64", "float64"}, "num_analysts": {"int64", "float64"}},
    constraints=[
        Constraint(
            name="eps_range",
            check=lambda df, cat: (
                CheckResult(
                    passed=bool((df["eps_min"] <= df["eps_mean"]).all()) and bool((df["eps_mean"] <= df["eps_max"]).all()),
                    check_type="range_order",
                    column=None,
                    message="eps_min <= eps_mean <= eps_max must hold" if not ((df["eps_min"] <= df["eps_mean"]).all() and (df["eps_mean"] <= df["eps_max"]).all()) else ""
                ) if all(col in df.columns for col in ["eps_min", "eps_mean", "eps_max"]) else CheckResult(passed=True, check_type="range_order", column=None, message="skip")
            )
        ),
    ]
)

# =========================================================================
# Margin Trading Spec
# =========================================================================

MARGIN_TRADING_SPEC = DataSpec(
    name="margin_trading",
    required_columns={"margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"},
    dtypes={"margin_balance": "float64", "margin_buy": "float64", "margin_repay": "float64", "short_balance": "float64", "short_sell": "float64"},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="non_negative",
            check=lambda df, cat: (
                CheckResult(
                    passed=all((df[col] >= 0).all() for col in ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"] if col in df.columns),
                    check_type="value_non_negative",
                    column=None,
                    message="All margin trading columns must be non-negative"
                ) if all(col in df.columns for col in ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"]) else CheckResult(passed=True, check_type="value_non_negative", column=None, message="skip")
            )
        ),
    ]
)

# =========================================================================
# Bond Yield Spec
# =========================================================================

BOND_YIELD_SPEC = DataSpec(
    name="bond_yield",
    required_columns={"yield_1y", "yield_5y", "yield_10y", "yield_30y"},
    dtypes={"yield_1y": "float64", "yield_5y": "float64", "yield_10y": "float64", "yield_30y": "float64"},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="yield_positive",
            check=lambda df, cat: (
                CheckResult(
                    passed=all((df[col] >= 0).all() for col in ["yield_1y", "yield_5y", "yield_10y", "yield_30y"] if col in df.columns),
                    check_type="value_non_negative",
                    column=None,
                    message="All yield columns must be non-negative"
                ) if all(col in df.columns for col in ["yield_1y", "yield_5y", "yield_10y", "yield_30y"]) else CheckResult(passed=True, check_type="value_non_negative", column=None, message="skip")
            )
        ),
    ]
)

# =========================================================================
# Macro Indicator Spec
# =========================================================================

MACRO_INDICATOR_SPEC = DataSpec(
    name="macro_indicator",
    required_columns={"value"},
    dtypes={"value": "float64"},
    index_type="DatetimeIndex",
)

# =========================================================================
# Trading Calendar Spec
# =========================================================================

TRADING_CALENDAR_SPEC = DataSpec(
    name="trading_calendar",
    required_columns=set(),
    dtypes={},
    index_type="DatetimeIndex",
    constraints=[
        Constraint(
            name="is_datetime_index",
            check=lambda df, cat: CheckResult(
                passed=isinstance(df.index, pd.DatetimeIndex),
                check_type="index_type",
                column=None,
                message="Trading calendar must return DatetimeIndex" if not isinstance(df.index, pd.DatetimeIndex) else ""
            )
        ),
    ]
)

# =========================================================================
# Stock Info Spec
# =========================================================================

STOCK_INFO_SPEC = DataSpec(
    name="stock_info",
    required_columns={"name", "industry", "list_date", "delist_date", "special_name"},
    dtypes={"name": "object", "industry": "object", "list_date": "object", "delist_date": "object", "special_name": "object"},
    index_type=None,
)

# =========================================================================
# Index Components Spec
# =========================================================================

INDEX_COMPONENTS_SPEC = DataSpec(
    name="index_components",
    required_columns=set(),
    dtypes={},
    index_type=None,
    constraints=[
        Constraint(
            name="is_list",
            check=lambda df, cat: CheckResult(
                passed=isinstance(df, list),
                check_type="return_type",
                column=None,
                message="Index components must return List[str]"
            )
        ),
    ]
)

# =========================================================================
# Industry Classification Spec
# =========================================================================

INDUSTRY_CLASSIFICATION_SPEC = DataSpec(
    name="industry_classification",
    required_columns={"symbol", "industry", "industry_code"},
    dtypes={"symbol": "object", "industry": "object", "industry_code": "object"},
    index_type=None,
)

# =========================================================================
# Shareholder Data Spec
# =========================================================================

SHAREHOLDER_DATA_SPEC = DataSpec(
    name="shareholder_data",
    required_columns={"num_shareholders", "num_shareholders_change", "avg_hold_shares"},
    dtypes={"num_shareholders": "float64", "num_shareholders_change": "float64", "avg_hold_shares": "float64"},
    index_type="DatetimeIndex",
    dtype_alternatives={"num_shareholders": {"int64", "float64"}},
)

# =========================================================================
# Trading Events Specs
# =========================================================================

DRAGON_TIGER_SPEC = DataSpec(
    name="dragon_tiger",
    required_columns={"symbol", "name", "reason", "close", "change_pct", "turnover_rate", "net_inflow", "buy_amount", "sell_amount", "date"},
    dtypes={
        "symbol": "object", "name": "object", "reason": "object",
        "close": "float64", "change_pct": "float64", "turnover_rate": "float64",
        "net_inflow": "float64", "buy_amount": "float64", "sell_amount": "float64",
    },
    index_type=None,
)

LIMIT_UP_POOL_SPEC = DataSpec(
    name="limit_up_pool",
    required_columns={"symbol", "name", "close", "change_pct", "limit_count", "limit_time", "turnover_rate", "amount", "market_cap", "date"},
    dtypes={
        "symbol": "object", "name": "object", "close": "float64", "change_pct": "float64",
        "limit_count": "int64", "limit_time": "object", "turnover_rate": "float64",
        "amount": "float64", "market_cap": "float64",
    },
    index_type=None,
    dtype_alternatives={"limit_count": {"int64", "float64"}},
)

LIMIT_DOWN_POOL_SPEC = DataSpec(
    name="limit_down_pool",
    required_columns={"symbol", "name", "close", "change_pct", "limit_count", "limit_time", "turnover_rate", "amount", "market_cap", "date"},
    dtypes={
        "symbol": "object", "name": "object", "close": "float64", "change_pct": "float64",
        "limit_count": "int64", "limit_time": "object", "turnover_rate": "float64",
        "amount": "float64", "market_cap": "float64",
    },
    index_type=None,
    dtype_alternatives={"limit_count": {"int64", "float64"}},
)

BLOCK_DEAL_SPEC = DataSpec(
    name="block_deal",
    required_columns={"symbol", "name", "date", "close", "deal_price", "deal_volume", "deal_amount", "premium_rate", "buyer", "seller"},
    dtypes={
        "symbol": "object", "name": "object", "close": "float64", "deal_price": "float64",
        "deal_volume": "float64", "deal_amount": "float64", "premium_rate": "float64",
        "buyer": "object", "seller": "object",
    },
    index_type=None,
)

# =========================================================================
# Corporate Events Specs
# =========================================================================

EQUITY_PLEDGE_SPEC = DataSpec(
    name="equity_pledge",
    required_columns={"symbol", "shareholder", "pledged_shares", "pledged_ratio", "start_date", "end_date", "pledgee", "is_released"},
    dtypes={
        "symbol": "object", "shareholder": "object", "pledged_shares": "float64",
        "pledged_ratio": "float64", "start_date": "object", "end_date": "object",
        "pledgee": "object", "is_released": "bool",
    },
    index_type=None,
)

REPURCHASE_SPEC = DataSpec(
    name="repurchase",
    required_columns={"symbol", "name", "date", "repurchase_amount", "repurchase_shares", "min_price", "max_price", "purpose"},
    dtypes={
        "symbol": "object", "name": "object", "repurchase_amount": "float64",
        "repurchase_shares": "float64", "min_price": "float64", "max_price": "float64",
        "purpose": "object",
    },
    index_type=None,
)

RESTRICTED_RELEASE_SPEC = DataSpec(
    name="restricted_release",
    required_columns={"symbol", "name", "date", "release_shares", "release_ratio", "shareholder", "share_type"},
    dtypes={
        "symbol": "object", "name": "object", "release_shares": "float64",
        "release_ratio": "float64", "shareholder": "object", "share_type": "object",
    },
    index_type=None,
)

INSTITUTIONAL_RESEARCH_SPEC = DataSpec(
    name="institutional_research",
    required_columns={"symbol", "name", "date", "institution_count", "researcher", "research_type", "location"},
    dtypes={
        "symbol": "object", "name": "object", "institution_count": "int64",
        "researcher": "object", "research_type": "object", "location": "object",
    },
    index_type=None,
    dtype_alternatives={"institution_count": {"int64", "float64"}},
)

PERFORMANCE_FORECAST_SPEC = DataSpec(
    name="performance_forecast",
    required_columns={"symbol", "name", "report_date", "forecast_type", "net_profit_min", "net_profit_max", "change_pct_min", "change_pct_max", "reason"},
    dtypes={
        "symbol": "object", "name": "object", "forecast_type": "object",
        "net_profit_min": "float64", "net_profit_max": "float64",
        "change_pct_min": "float64", "change_pct_max": "float64", "reason": "object",
    },
    index_type=None,
)

# =========================================================================
# Sectors & Concepts Specs
# =========================================================================

ETF_LIST_SPEC = DataSpec(
    name="etf_list",
    required_columns={"symbol", "name", "market", "manager", "inception_date", "benchmark", "aum", "expense_ratio"},
    dtypes={
        "symbol": "object", "name": "object", "market": "object", "manager": "object",
        "inception_date": "object", "benchmark": "object", "aum": "float64",
        "expense_ratio": "float64",
    },
    index_type=None,
)

CONCEPT_LIST_SPEC = DataSpec(
    name="concept_list",
    required_columns={"concept_code", "concept_name", "stock_count", "change_pct", "leader_symbol", "leader_name"},
    dtypes={
        "concept_code": "object", "concept_name": "object", "stock_count": "int64",
        "change_pct": "float64", "leader_symbol": "object", "leader_name": "object",
    },
    index_type=None,
    dtype_alternatives={"stock_count": {"int64", "float64"}},
)

CONVERT_BOND_LIST_SPEC = DataSpec(
    name="convert_bond_list",
    required_columns={"bond_code", "bond_name", "stock_code", "stock_name", "list_date", "maturity_date", "face_value", "coupon_rate", "conversion_price", "conversion_ratio"},
    dtypes={
        "bond_code": "object", "bond_name": "object", "stock_code": "object",
        "stock_name": "object", "list_date": "object", "maturity_date": "object",
        "face_value": "float64", "coupon_rate": "float64", "conversion_price": "float64",
        "conversion_ratio": "float64",
    },
    index_type=None,
)

CONCEPT_CONSTITUENTS_SPEC = DataSpec(
    name="concept_constituents",
    required_columns={"symbol", "name", "close", "change_pct", "volume", "amount", "market_cap"},
    dtypes={
        "symbol": "object", "name": "object", "close": "float64", "change_pct": "float64",
        "volume": "float64", "amount": "float64", "market_cap": "float64",
    },
    index_type=None,
)

# =========================================================================
# Macro Expansion Specs
# =========================================================================

CPI_DATA_SPEC = DataSpec(
    name="cpi_data",
    required_columns={"cpi", "cpi_yoy", "cpi_mom", "core_cpi", "food_cpi", "non_food_cpi"},
    dtypes={
        "cpi": "float64", "cpi_yoy": "float64", "cpi_mom": "float64",
        "core_cpi": "float64", "food_cpi": "float64", "non_food_cpi": "float64",
    },
    index_type="DatetimeIndex",
)

PPI_DATA_SPEC = DataSpec(
    name="ppi_data",
    required_columns={"ppi", "ppi_yoy", "ppi_mom", "ppi_rm", "ppi_rm_yoy"},
    dtypes={
        "ppi": "float64", "ppi_yoy": "float64", "ppi_mom": "float64",
        "ppi_rm": "float64", "ppi_rm_yoy": "float64",
    },
    index_type="DatetimeIndex",
)

M2_SUPPLY_SPEC = DataSpec(
    name="m2_supply",
    required_columns={"m2", "m1", "m0", "m2_yoy", "m1_yoy", "m0_yoy"},
    dtypes={
        "m2": "float64", "m1": "float64", "m0": "float64",
        "m2_yoy": "float64", "m1_yoy": "float64", "m0_yoy": "float64",
    },
    index_type="DatetimeIndex",
)

GDP_SPEC = DataSpec(
    name="gdp",
    required_columns={"gdp", "gdp_yoy", "primary_industry", "secondary_industry", "tertiary_industry"},
    dtypes={
        "gdp": "float64", "gdp_yoy": "float64", "primary_industry": "float64",
        "secondary_industry": "float64", "tertiary_industry": "float64",
    },
    index_type="DatetimeIndex",
)

SHIBOR_RATE_SPEC = DataSpec(
    name="shibor_rate",
    required_columns={"overnight", "1w", "2w", "1m", "3m", "6m", "9m", "1y"},
    dtypes={
        "overnight": "float64", "1w": "float64", "2w": "float64", "1m": "float64",
        "3m": "float64", "6m": "float64", "9m": "float64", "1y": "float64",
    },
    index_type="DatetimeIndex",
)

SOCIAL_FINANCING_SPEC = DataSpec(
    name="social_financing",
    required_columns={"total", "rmb_loan", "foreign_loan", "entrusted_loan", "acceptance", "bond", "equity", "insurance"},
    dtypes={
        "total": "float64", "rmb_loan": "float64", "foreign_loan": "float64",
        "entrusted_loan": "float64", "acceptance": "float64", "bond": "float64",
        "equity": "float64", "insurance": "float64",
    },
    index_type="DatetimeIndex",
)

# =========================================================================
# Shareholder Depth Specs
# =========================================================================

TOP_SHAREHOLDERS_SPEC = DataSpec(
    name="top_shareholders",
    required_columns={"symbol", "report_date", "holder_name", "holder_type", "hold_shares", "hold_ratio", "rank", "change_type", "change_shares"},
    dtypes={
        "symbol": "object", "report_date": "object", "holder_name": "object",
        "holder_type": "object", "hold_shares": "float64", "hold_ratio": "float64",
        "rank": "int64", "change_type": "object", "change_shares": "float64",
    },
    index_type=None,
    dtype_alternatives={"rank": {"int64", "float64"}, "hold_shares": {"int64", "float64"}},
)

INSTITUTION_HOLDINGS_SPEC = DataSpec(
    name="institution_holdings",
    required_columns={"symbol", "report_date", "institution_count", "hold_shares", "hold_ratio", "hold_amount", "institution_name", "institution_type"},
    dtypes={
        "symbol": "object", "report_date": "object", "institution_count": "int64",
        "hold_shares": "float64", "hold_ratio": "float64", "hold_amount": "float64",
        "institution_name": "object", "institution_type": "object",
    },
    index_type=None,
    dtype_alternatives={"institution_count": {"int64", "float64"}, "hold_shares": {"int64", "float64"}},
)

SHAREHOLDER_CHANGES_SPEC = DataSpec(
    name="shareholder_changes",
    required_columns={"symbol", "shareholder_name", "start_date", "end_date", "change_shares", "change_ratio", "change_type", "avg_price"},
    dtypes={
        "symbol": "object", "shareholder_name": "object", "start_date": "object",
        "end_date": "object", "change_shares": "float64", "change_ratio": "float64",
        "change_type": "object", "avg_price": "float64",
    },
    index_type=None,
)


class DataSourceValidator:
    _SPECS = {
        # Existing specs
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
        # Financial statements
        "get_financial_income": FINANCIAL_INCOME_SPEC,
        "get_financial_balance": FINANCIAL_BALANCE_SPEC,
        "get_financial_cashflow": FINANCIAL_CASHFLOW_SPEC,
        "get_dividend": DIVIDEND_SPEC,
        # Valuation & Forecast
        "get_index_valuation": INDEX_VALUATION_SPEC,
        "get_analyst_forecast": ANALYST_FORECAST_SPEC,
        # Trading & Margin
        "get_margin_trading": MARGIN_TRADING_SPEC,
        "get_bond_yield": BOND_YIELD_SPEC,
        "get_macro_indicator": MACRO_INDICATOR_SPEC,
        "get_trading_calendar": TRADING_CALENDAR_SPEC,
        "get_stock_info": STOCK_INFO_SPEC,
        # Auxiliary
        "get_index_components": INDEX_COMPONENTS_SPEC,
        "get_industry_classification": INDUSTRY_CLASSIFICATION_SPEC,
        "get_shareholder_data": SHAREHOLDER_DATA_SPEC,
        # Trading events
        "get_dragon_tiger_list": DRAGON_TIGER_SPEC,
        "get_limit_up_pool": LIMIT_UP_POOL_SPEC,
        "get_limit_down_pool": LIMIT_DOWN_POOL_SPEC,
        "get_block_deal": BLOCK_DEAL_SPEC,
        # Corporate events
        "get_equity_pledge": EQUITY_PLEDGE_SPEC,
        "get_repurchase_data": REPURCHASE_SPEC,
        "get_restricted_release": RESTRICTED_RELEASE_SPEC,
        "get_institutional_research": INSTITUTIONAL_RESEARCH_SPEC,
        "get_performance_forecast": PERFORMANCE_FORECAST_SPEC,
        # Sectors & Concepts
        "get_etf_list": ETF_LIST_SPEC,
        "get_concept_list": CONCEPT_LIST_SPEC,
        "get_convert_bond_list": CONVERT_BOND_LIST_SPEC,
        "get_concept_constituents": CONCEPT_CONSTITUENTS_SPEC,
        # Macro expansion
        "get_cpi_data": CPI_DATA_SPEC,
        "get_ppi_data": PPI_DATA_SPEC,
        "get_m2_supply": M2_SUPPLY_SPEC,
        "get_gdp": GDP_SPEC,
        "get_shibor_rate": SHIBOR_RATE_SPEC,
        "get_social_financing": SOCIAL_FINANCING_SPEC,
        # Shareholder depth
        "get_top_shareholders": TOP_SHAREHOLDERS_SPEC,
        "get_institution_holdings": INSTITUTION_HOLDINGS_SPEC,
        "get_shareholder_changes": SHAREHOLDER_CHANGES_SPEC,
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

    def validate_financial_income(self, df: pd.DataFrame, name: str = "get_financial_income") -> ValidationReport:
        return _check(FINANCIAL_INCOME_SPEC, df, name)

    def validate_financial_balance(self, df: pd.DataFrame, name: str = "get_financial_balance") -> ValidationReport:
        return _check(FINANCIAL_BALANCE_SPEC, df, name)

    def validate_financial_cashflow(self, df: pd.DataFrame, name: str = "get_financial_cashflow") -> ValidationReport:
        return _check(FINANCIAL_CASHFLOW_SPEC, df, name)

    def validate_dividend(self, df: pd.DataFrame, name: str = "get_dividend") -> ValidationReport:
        return _check(DIVIDEND_SPEC, df, name)

    def validate_index_valuation(self, df: pd.DataFrame, name: str = "get_index_valuation") -> ValidationReport:
        return _check(INDEX_VALUATION_SPEC, df, name)

    def validate_analyst_forecast(self, df: pd.DataFrame, name: str = "get_analyst_forecast") -> ValidationReport:
        return _check(ANALYST_FORECAST_SPEC, df, name)

    def validate_margin_trading(self, df: pd.DataFrame, name: str = "get_margin_trading") -> ValidationReport:
        return _check(MARGIN_TRADING_SPEC, df, name)

    def validate_bond_yield(self, df: pd.DataFrame, name: str = "get_bond_yield") -> ValidationReport:
        return _check(BOND_YIELD_SPEC, df, name)

    def validate_macro_indicator(self, df: pd.DataFrame, name: str = "get_macro_indicator") -> ValidationReport:
        return _check(MACRO_INDICATOR_SPEC, df, name)

    def validate_trading_calendar(self, df: pd.DataFrame, name: str = "get_trading_calendar") -> ValidationReport:
        return _check(TRADING_CALENDAR_SPEC, df, name)

    def validate_stock_info(self, df: pd.DataFrame, name: str = "get_stock_info") -> ValidationReport:
        return _check(STOCK_INFO_SPEC, df, name)

    def validate_index_components(self, result, name: str = "get_index_components") -> ValidationReport:
        return _check(INDEX_COMPONENTS_SPEC, result, name)

    def validate_industry_classification(self, df: pd.DataFrame, name: str = "get_industry_classification") -> ValidationReport:
        return _check(INDUSTRY_CLASSIFICATION_SPEC, df, name)

    def validate_shareholder_data(self, df: pd.DataFrame, name: str = "get_shareholder_data") -> ValidationReport:
        return _check(SHAREHOLDER_DATA_SPEC, df, name)

    def validate_dragon_tiger(self, df: pd.DataFrame, name: str = "get_dragon_tiger_list") -> ValidationReport:
        return _check(DRAGON_TIGER_SPEC, df, name)

    def validate_limit_up_pool(self, df: pd.DataFrame, name: str = "get_limit_up_pool") -> ValidationReport:
        return _check(LIMIT_UP_POOL_SPEC, df, name)

    def validate_limit_down_pool(self, df: pd.DataFrame, name: str = "get_limit_down_pool") -> ValidationReport:
        return _check(LIMIT_DOWN_POOL_SPEC, df, name)

    def validate_block_deal(self, df: pd.DataFrame, name: str = "get_block_deal") -> ValidationReport:
        return _check(BLOCK_DEAL_SPEC, df, name)

    def validate_equity_pledge(self, df: pd.DataFrame, name: str = "get_equity_pledge") -> ValidationReport:
        return _check(EQUITY_PLEDGE_SPEC, df, name)

    def validate_repurchase(self, df: pd.DataFrame, name: str = "get_repurchase_data") -> ValidationReport:
        return _check(REPURCHASE_SPEC, df, name)

    def validate_restricted_release(self, df: pd.DataFrame, name: str = "get_restricted_release") -> ValidationReport:
        return _check(RESTRICTED_RELEASE_SPEC, df, name)

    def validate_institutional_research(self, df: pd.DataFrame, name: str = "get_institutional_research") -> ValidationReport:
        return _check(INSTITUTIONAL_RESEARCH_SPEC, df, name)

    def validate_performance_forecast(self, df: pd.DataFrame, name: str = "get_performance_forecast") -> ValidationReport:
        return _check(PERFORMANCE_FORECAST_SPEC, df, name)

    def validate_etf_list(self, df: pd.DataFrame, name: str = "get_etf_list") -> ValidationReport:
        return _check(ETF_LIST_SPEC, df, name)

    def validate_concept_list(self, df: pd.DataFrame, name: str = "get_concept_list") -> ValidationReport:
        return _check(CONCEPT_LIST_SPEC, df, name)

    def validate_convert_bond_list(self, df: pd.DataFrame, name: str = "get_convert_bond_list") -> ValidationReport:
        return _check(CONVERT_BOND_LIST_SPEC, df, name)

    def validate_concept_constituents(self, df: pd.DataFrame, name: str = "get_concept_constituents") -> ValidationReport:
        return _check(CONCEPT_CONSTITUENTS_SPEC, df, name)

    def validate_cpi_data(self, df: pd.DataFrame, name: str = "get_cpi_data") -> ValidationReport:
        return _check(CPI_DATA_SPEC, df, name)

    def validate_ppi_data(self, df: pd.DataFrame, name: str = "get_ppi_data") -> ValidationReport:
        return _check(PPI_DATA_SPEC, df, name)

    def validate_m2_supply(self, df: pd.DataFrame, name: str = "get_m2_supply") -> ValidationReport:
        return _check(M2_SUPPLY_SPEC, df, name)

    def validate_gdp(self, df: pd.DataFrame, name: str = "get_gdp") -> ValidationReport:
        return _check(GDP_SPEC, df, name)

    def validate_shibor_rate(self, df: pd.DataFrame, name: str = "get_shibor_rate") -> ValidationReport:
        return _check(SHIBOR_RATE_SPEC, df, name)

    def validate_social_financing(self, df: pd.DataFrame, name: str = "get_social_financing") -> ValidationReport:
        return _check(SOCIAL_FINANCING_SPEC, df, name)

    def validate_top_shareholders(self, df: pd.DataFrame, name: str = "get_top_shareholders") -> ValidationReport:
        return _check(TOP_SHAREHOLDERS_SPEC, df, name)

    def validate_institution_holdings(self, df: pd.DataFrame, name: str = "get_institution_holdings") -> ValidationReport:
        return _check(INSTITUTION_HOLDINGS_SPEC, df, name)

    def validate_shareholder_changes(self, df: pd.DataFrame, name: str = "get_shareholder_changes") -> ValidationReport:
        return _check(SHAREHOLDER_CHANGES_SPEC, df, name)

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
