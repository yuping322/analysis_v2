"""基本面因子：盈利质量、成长性、估值、财务健康。

参考 v2/live/predictor.py 中的因子体系，适配 v3 标准列名。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.ml.v3.factors.factor_registry import FACTOR_REGISTRY, FactorMeta

# ── 盈利质量 ──────────────────────────────────────────────────────────────────


def compute_roe(df: pd.DataFrame) -> pd.Series:
    if "roe_ttm" in df.columns:
        return df["roe_ttm"]
    if "net_profit_ttm" in df.columns and "total_equity" in df.columns:
        return df["net_profit_ttm"] / df["total_equity"].replace(0, np.nan)
    return pd.Series(np.nan, index=df.index)


def compute_roa(df: pd.DataFrame) -> pd.Series:
    if "roa_ttm" in df.columns:
        return df["roa_ttm"]
    if "net_profit_ttm" in df.columns and "total_assets" in df.columns:
        return df["net_profit_ttm"] / df["total_assets"].replace(0, np.nan)
    return pd.Series(np.nan, index=df.index)


def compute_gross_margin(df: pd.DataFrame) -> pd.Series:
    if "gross_income_ratio" in df.columns:
        return df["gross_income_ratio"]
    if "gross_profit" in df.columns and "revenue" in df.columns:
        return df["gross_profit"] / df["revenue"].replace(0, np.nan)
    return pd.Series(np.nan, index=df.index)


def compute_profit_margin(df: pd.DataFrame) -> pd.Series:
    if "profit_margin_ttm" in df.columns:
        return df["profit_margin_ttm"]
    if "net_profit_ttm" in df.columns and "revenue_ttm" in df.columns:
        return df["net_profit_ttm"] / df["revenue_ttm"].replace(0, np.nan)
    return pd.Series(np.nan, index=df.index)


# ── 成长性 ────────────────────────────────────────────────────────────────────


def compute_revenue_growth(df: pd.DataFrame) -> pd.Series:
    if "operating_revenue_growth_rate" in df.columns:
        return df["operating_revenue_growth_rate"]
    return pd.Series(np.nan, index=df.index)


def compute_profit_growth(df: pd.DataFrame) -> pd.Series:
    if "net_profit_growth_rate" in df.columns:
        return df["net_profit_growth_rate"]
    return pd.Series(np.nan, index=df.index)


def compute_eps_growth(df: pd.DataFrame) -> pd.Series:
    if "eps_ttm_growth" in df.columns:
        return df["eps_ttm_growth"]
    if "earnings_growth" in df.columns:
        return df["earnings_growth"]
    return pd.Series(np.nan, index=df.index)


# ── 估值 ──────────────────────────────────────────────────────────────────────


def compute_earnings_yield(df: pd.DataFrame) -> pd.Series:
    """盈利收益率 E/P（PE 的倒数）。"""
    if "earnings_yield" in df.columns:
        return df["earnings_yield"]
    if "eps_ttm" in df.columns and "close" in df.columns:
        return df["eps_ttm"] / df["close"].replace(0, np.nan)
    return pd.Series(np.nan, index=df.index)


def compute_book_to_price(df: pd.DataFrame) -> pd.Series:
    if "book_to_price_ratio" in df.columns:
        return df["book_to_price_ratio"]
    if "book_value_per_share" in df.columns and "close" in df.columns:
        return df["book_value_per_share"] / df["close"].replace(0, np.nan)
    return pd.Series(np.nan, index=df.index)


def compute_sales_to_price(df: pd.DataFrame) -> pd.Series:
    if "sales_to_price_ratio" in df.columns:
        return df["sales_to_price_ratio"]
    return pd.Series(np.nan, index=df.index)


def compute_cash_flow_to_price(df: pd.DataFrame) -> pd.Series:
    if "cash_flow_to_price_ratio" in df.columns:
        return df["cash_flow_to_price_ratio"]
    if "cfo_to_ev" in df.columns:
        return df["cfo_to_ev"]
    return pd.Series(np.nan, index=df.index)


# ── 财务健康 ──────────────────────────────────────────────────────────────────


def compute_current_ratio(df: pd.DataFrame) -> pd.Series:
    if "current_ratio" in df.columns:
        return df["current_ratio"]
    return pd.Series(np.nan, index=df.index)


def compute_debt_to_asset(df: pd.DataFrame) -> pd.Series:
    if "debt_to_asset_ratio" in df.columns:
        return df["debt_to_asset_ratio"]
    return pd.Series(np.nan, index=df.index)


def compute_accrual(df: pd.DataFrame) -> pd.Series:
    """应计项目（盈利质量）：净利润 - 经营现金流，越小越好。"""
    if "net_profit_ttm" in df.columns and "net_operate_cash_flow_ttm" in df.columns:
        return -(df["net_profit_ttm"] - df["net_operate_cash_flow_ttm"])
    return pd.Series(np.nan, index=df.index)


# ── 注册 ──────────────────────────────────────────────────────────────────────

_FUNDAMENTAL_FACTORS = [
    # 盈利质量
    FactorMeta("feat_roe", "fundamental", "净资产收益率(TTM)", compute_roe),
    FactorMeta("feat_roa", "fundamental", "总资产收益率(TTM)", compute_roa),
    FactorMeta("feat_gross_margin", "fundamental", "毛利率", compute_gross_margin),
    FactorMeta("feat_profit_margin", "fundamental", "净利润率", compute_profit_margin),
    # 成长性
    FactorMeta(
        "feat_revenue_growth", "fundamental", "营收增速", compute_revenue_growth
    ),
    FactorMeta(
        "feat_profit_growth", "fundamental", "净利润增速", compute_profit_growth
    ),
    FactorMeta("feat_eps_growth", "fundamental", "EPS增速", compute_eps_growth),
    # 估值
    FactorMeta(
        "feat_earnings_yield", "fundamental", "盈利收益率(E/P)", compute_earnings_yield
    ),
    FactorMeta(
        "feat_book_to_price", "fundamental", "账面市值比(B/P)", compute_book_to_price
    ),
    FactorMeta(
        "feat_sales_to_price", "fundamental", "销售市值比(S/P)", compute_sales_to_price
    ),
    FactorMeta(
        "feat_cf_to_price", "fundamental", "现金流市值比", compute_cash_flow_to_price
    ),
    # 财务健康
    FactorMeta("feat_current_ratio", "fundamental", "流动比率", compute_current_ratio),
    FactorMeta(
        "feat_debt_to_asset",
        "fundamental",
        "资产负债率",
        compute_debt_to_asset,
        higher_is_better=False,
    ),
    FactorMeta("feat_accrual", "fundamental", "应计项目(盈利质量)", compute_accrual),
]

for _meta in _FUNDAMENTAL_FACTORS:
    FACTOR_REGISTRY.register(_meta)
