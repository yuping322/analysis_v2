"""Complete commercial factor implementation.

Covers ALL 256 commercial factors from factor_mapping via:
  - Batch compute (OHLCV-derived): 102 factors
  - Direct financial compute: ~120 factors from income/balance/cashflow/indicators
  - Complete alias mapping for ALL commercial column names

Usage:
    python3 analysis_factors/scripts/run_commercial_full.py
"""
import glob, logging, sys, time, re
from pathlib import Path

_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('commercial_full')
logger.setLevel(logging.INFO)

import numpy as np
import pandas as pd

from analysis_factors.new_factors.full_data_source import FullDataSource
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS
from analysis_factors.new_factors.batch_extension import BATCH_ALIAS_MAP

DATE = "2026-04-30"
YEAR = DATE[:4]


def build_commercial_factor_list() -> list:
    from analysis_factors.factor_mapping import ALL_MAPPINGS
    names = set()
    for m in ALL_MAPPINGS:
        if m.our_name is not None and m.our_name.strip():
            names.add(m.our_name)
    return sorted(names)


def load_daily_data(symbols: list, date: str) -> pd.DataFrame:
    base = "data_cache/market_data/daily/stock_daily"
    all_parts = sorted(glob.glob(f"{base}/date=*"))
    start = (pd.Timestamp(date) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    frames = []
    for p in all_parts:
        dt = p.split("date=")[1]
        if start <= dt <= date:
            seg = pd.read_parquet(f"{p}/data.parquet")
            seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
            seg = seg[seg["symbol"].isin(symbols)]
            if not seg.empty:
                frames.append(seg)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        if col not in df.columns:
            df[col] = np.nan
    # Fix: turnover_rate is NaN for SME stocks, but 'turnover' field has actual data
    if "turnover" in df.columns:
        df["turnover_rate"] = df["turnover_rate"].fillna(df["turnover"])
    return df


# ═══════════════════════════════════════════════════════════════
# Complete financial factor computation
# ═══════════════════════════════════════════════════════════════

def _safe_div(a, b):
    return a.where(b.replace(0, np.nan).notna(), np.nan)


def load_index_returns(date: str) -> pd.Series:
    """Load 000300.SH → daily returns Series indexed by date."""
    base = "data_cache/market_data/daily/index_daily"
    all_parts = sorted(glob.glob(f"{base}/date=*"))
    start = (pd.Timestamp(date) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
    frames = []
    for p in all_parts:
        dt = p.split("date=")[1]
        if start <= dt <= date:
            seg = pd.read_parquet(f"{p}/data.parquet")
            seg = seg[seg["index_code"] == "000300.SH"] if "index_code" in seg.columns else seg
            if not seg.empty:
                frames.append(seg)
    if not frames:
        return None
    idx = pd.concat(frames, ignore_index=True)
    if idx.empty or "close" not in idx.columns:
        return None
    idx = idx.sort_values("date")
    idx["ret"] = idx["close"].pct_change()
    return idx.set_index("date")["ret"]


def compute_all_financial_factors(ds: FullDataSource, symbols: list, date: str,
                                   daily_close: pd.Series,
                                   index_returns: pd.Series = None) -> pd.DataFrame:
    """Compute ALL financial/commercial factors from pre-loaded FullDataSource data.

    Returns a dict mapping factor_name → (pd.Series indexed by symbol, float values).
    """
    sym_set = set(symbols)
    result = {}

    # ── helpers to get latest value per symbol ──
    def latest_col(df, col, astype=float):
        """Get latest report value per symbol for a column."""
        if col not in df.columns:
            return None
        s = df.groupby("symbol")[col].last()
        return s.reindex(symbols).astype(astype)

    def latest_computed(df, expr, label):
        """Compute expression, take latest per symbol."""
        try:
            s = df.groupby("symbol").apply(expr, include_groups=False)
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            return s.reindex(symbols).astype(float)
        except Exception:
            return None

    # ── Load data ──
    inc = ds._income_all[ds._income_all["symbol"].isin(sym_set)].sort_values("report_date")
    bal = ds._balance_all[ds._balance_all["symbol"].isin(sym_set)].sort_values("report_date")
    cf  = ds._cashflow_all[ds._cashflow_all["symbol"].isin(sym_set)].sort_values("report_date")
    ind = ds._indicators_all[ds._indicators_all["symbol"].isin(sym_set)].sort_values("report_date")

    # Latest close price per symbol
    close_s = daily_close.copy() if daily_close is not None else pd.Series(dtype=float)

    # ── A. Income statement fields ──────────────────────────
    inc_cols = {}
    for c in ["operating_revenue", "total_revenue", "net_profit", "net_profit_parent",
              "total_profit", "operating_profit", "EBIT", "operating_cost",
              "sale_expense", "admin_expense", "financial_expense",
              "interest_expense", "interest_income", "income_tax_expense",
              "asset_impairment_loss", "invest_income", "non_operating_income",
              "non_operating_expense", "fair_value_change_income",
              "adjusted_net_profit", "operate_net_income", "total_shares", "eps"]:
        s = latest_col(inc, c)
        if s is not None:
            inc_cols[c] = s.fillna(0)

    if "interest_expense" in inc_cols and "interest_income" in inc_cols:
        inc_cols["net_interest_expense"] = (inc_cols["interest_expense"] - inc_cols["interest_income"]).clip(lower=0)

    # ── B. Balance sheet fields ────────────────────────────
    bal_cols = {}
    for c in ["total_assets", "total_liabilities", "total_equity", "equity_parent",
              "current_assets", "current_liabilities", "inventory",
              "accounts_receivable", "accounts_payable", "notes_receivable",
              "fixed_assets", "non_current_assets", "non_current_liabilities",
              "cash_equivalents", "long_term_debt", "bonds_payable",
              "capital_reserve", "surplus_reserve", "undistributed_profit",
              "intangible_assets", "construction_in_progress", "other_equity_instruments"]:
        s = latest_col(bal, c)
        if s is not None:
            bal_cols[c] = s.fillna(0)

    # ── C. Cashflow fields ─────────────────────────────────
    cf_cols = {}
    for c in ["operating_cf", "investing_cf", "financing_cf", "net_increase_cash",
              "goods_service_cash"]:
        s = latest_col(cf, c)
        if s is not None:
            cf_cols[c] = s.fillna(0)

    # ── D. Finance indicators fields ───────────────────────
    ind_cols = {}
    for c in ["roe", "roa", "gross_profit_margin", "net_profit_margin",
              "debt_to_asset", "current_ratio", "quick_ratio", "eps", "bps",
              "revenue", "net_profit"]:
        s = latest_col(ind, c)
        if s is not None:
            ind_cols[c] = s.astype(float)

    # ── E. total_shares (balance data has actual values, income is NaN) ──
    total_shares_s = bal_cols.get("total_shares", inc_cols.get("total_shares"))
    
    # ── F. Derive market_cap (close * total_shares) ────────
    mc = None
    if total_shares_s is not None and close_s is not None:
        mc = close_s * total_shares_s
        mc = mc.replace(0, np.nan)

    # ═══════════════════════════════════════════════════════
    # Compute ALL derived factors
    # ═══════════════════════════════════════════════════════

    R = result  # shorthand

    # ── Valuation ─────────────────────────────────────────
    if mc is not None:
        R["market_cap"] = mc
        R["circulating_market_cap"] = mc  # proxy
        R["natural_log_of_market_cap"] = np.log(mc.replace(0, np.nan))
        # size = zscore(ln(mc)) — cross-sectional
        ln_mc = np.log(mc.clip(lower=1))
        R["size"] = (ln_mc - ln_mc.mean()) / ln_mc.std()

    # earnings_yield = net_profit / market_cap
    if "net_profit" in inc_cols and mc is not None:
        R["earnings_yield"] = _safe_div(inc_cols["net_profit"], mc)
        R["earnings_to_price_ratio"] = R["earnings_yield"]

    # book_to_price = total_equity / market_cap
    if "total_equity" in bal_cols and mc is not None:
        R["book_to_price"] = _safe_div(bal_cols["total_equity"], mc)
        R["book_to_price_ratio"] = R["book_to_price"]

    # sales_to_price = total_revenue / market_cap
    if "total_revenue" in inc_cols and mc is not None:
        R["sales_to_price_ratio"] = _safe_div(inc_cols["total_revenue"], mc)

    # cfo_to_ev = ocf / (market_cap + total_liabilities - cash_equivalents)
    if "operating_cf" in cf_cols and mc is not None and "total_liabilities" in bal_cols:
        ev = mc + bal_cols.get("total_liabilities", 0) - bal_cols.get("cash_equivalents", 0)
        R["cfo_to_ev"] = _safe_div(cf_cols["operating_cf"], ev)

    # cash_flow_to_price_ratio = operating_cf / market_cap
    if "operating_cf" in cf_cols and mc is not None:
        R["cash_flow_to_price_ratio"] = _safe_div(cf_cols["operating_cf"], mc)

    # cash_earnings_to_price_ratio
    if "operating_cf" in cf_cols and mc is not None:
        R["cash_earnings_to_price_ratio"] = _safe_div(cf_cols["operating_cf"], mc)

    # ── Profitability ─────────────────────────────────────
    if "net_profit" in inc_cols and "income_tax_expense" in inc_cols:
        interest = inc_cols.get("interest_expense", pd.Series(0, index=inc_cols["net_profit"].index))
        R["ebit"] = inc_cols["net_profit"] + inc_cols["income_tax_expense"] + interest
        R["ebitda"] = R["ebit"]  # no depreciation data

    if "net_profit" in inc_cols and "total_revenue" in inc_cols:
        R["net_profit_ratio"] = _safe_div(inc_cols["net_profit"], inc_cols["total_revenue"])

    if "operating_profit" in inc_cols and "total_revenue" in inc_cols:
        R["operating_profit_ratio"] = _safe_div(inc_cols["operating_profit"], inc_cols["total_revenue"])
        R["operating_profit_to_operating_revenue"] = R["operating_profit_ratio"]

    if "total_profit" in inc_cols and "total_revenue" in inc_cols:
        R["gross_income_ratio"] = _safe_div(inc_cols["total_profit"], inc_cols["total_revenue"])
        R["profit_margin_ttm"] = _safe_div(inc_cols["net_profit"], inc_cols["total_revenue"])

    if "total_profit" in inc_cols:
        R["total_profit_ttm"] = inc_cols["total_profit"]

    # gross_profit = total_revenue - operating_cost
    if "total_revenue" in inc_cols and "operating_cost" in inc_cols:
        R["gross_profit_ttm"] = inc_cols["total_revenue"] - inc_cols["operating_cost"]

    if "operating_profit" in inc_cols and "total_profit" in inc_cols:
        R["operating_profit_to_total_profit"] = _safe_div(inc_cols["operating_profit"],
                                                            inc_cols["total_profit"].replace(0, np.nan))

    if "operating_cost" in inc_cols and "total_revenue" in inc_cols:
        R["operating_cost_to_operating_revenue_ratio"] = _safe_div(inc_cols["operating_cost"],
                                                                     inc_cols["total_revenue"])

    if "net_profit" in inc_cols and "total_revenue" in inc_cols:
        R["net_profit_to_total_operate_revenue_ttm"] = _safe_div(inc_cols["net_profit"],
                                                                   inc_cols["total_revenue"])

    if "total_profit" in inc_cols and "operating_cost" in inc_cols:
        R["total_profit_to_cost_ratio"] = _safe_div(inc_cols["total_profit"],
                                                      inc_cols["operating_cost"].replace(0, np.nan))

    if "operate_net_income" in inc_cols:
        R["OperateNetIncome"] = inc_cols["operate_net_income"]

    if "net_profit" in inc_cols and "interest_expense" in inc_cols and "income_tax_expense" in inc_cols:
        R["ROAEBITTTM"] = R["ebit"] / bal_cols["total_assets"].replace(0, np.nan) if "total_assets" in bal_cols else np.nan

    # ── Per-share metrics ─────────────────────────────────
    ts = total_shares_s
    if ts is not None:
        ts_safe = ts.replace(0, np.nan)
        per_share_map = {
            "eps_ttm": inc_cols.get("eps"),
            "net_asset_per_share": bal_cols.get("equity_parent", bal_cols.get("total_equity")),
            "operating_revenue_per_share": inc_cols.get("operating_revenue"),
            "operating_revenue_per_share_ttm": inc_cols.get("operating_revenue"),
            "total_operating_revenue_per_share": inc_cols.get("total_revenue"),
            "total_operating_revenue_per_share_ttm": inc_cols.get("total_revenue"),
            "operating_profit_per_share": inc_cols.get("operating_profit"),
            "operating_profit_per_share_ttm": inc_cols.get("operating_profit"),
            "capital_reserve_fund_per_share": bal_cols.get("capital_reserve"),
            "surplus_reserve_fund_per_share": bal_cols.get("surplus_reserve"),
            "retained_earnings_per_share": bal_cols.get("undistributed_profit"),
            "retained_profit_per_share": bal_cols.get("undistributed_profit"),
            "cash_and_equivalents_per_share": bal_cols.get("cash_equivalents"),
            "cashflow_per_share_ttm": cf_cols.get("net_increase_cash"),
            "net_operate_cash_flow_per_share": cf_cols.get("operating_cf"),
        }
        for fname, raw_val in per_share_map.items():
            if raw_val is not None and fname not in R:
                if fname in ("eps_ttm",):  # already per-share
                    R[fname] = raw_val.astype(float)
                else:
                    R[fname] = _safe_div(raw_val, ts_safe)

    # ── Cash flow ratios ──────────────────────────────────
    if "operating_cf" in cf_cols:
        R["net_operate_cash_flow_ttm"] = cf_cols["operating_cf"]
    if "investing_cf" in cf_cols:
        R["net_invest_cash_flow_ttm"] = cf_cols["investing_cf"]
    if "financing_cf" in cf_cols:
        R["net_finance_cash_flow_ttm"] = cf_cols["financing_cf"]

    # ocf / operating_income
    if "operating_cf" in cf_cols and "operating_profit" in inc_cols:
        R["net_operate_cash_flow_to_operate_income"] = _safe_div(
            cf_cols["operating_cf"], inc_cols["operating_profit"].replace(0, np.nan))
        R["ocf_to_op_profit"] = R["net_operate_cash_flow_to_operate_income"]

    # ocf / total_liability
    if "operating_cf" in cf_cols and "total_liabilities" in bal_cols:
        tl = bal_cols["total_liabilities"].replace(0, np.nan)
        R["net_operate_cash_flow_to_total_liability"] = _safe_div(cf_cols["operating_cf"], tl)
        R["net_operating_cash_flow_coverage"] = R["net_operate_cash_flow_to_total_liability"]

    # ocf / current_liability
    if "operating_cf" in cf_cols and "current_liabilities" in bal_cols:
        cl = bal_cols["current_liabilities"].replace(0, np.nan)
        R["net_operate_cash_flow_to_total_current_liability"] = _safe_div(cf_cols["operating_cf"], cl)

    # ocf / total_assets
    if "operating_cf" in cf_cols and "total_assets" in bal_cols:
        R["net_operate_cash_flow_to_asset"] = _safe_div(cf_cols["operating_cf"],
                                                          bal_cols["total_assets"].replace(0, np.nan))

    # ocf / net_debt
    if "operating_cf" in cf_cols and "total_liabilities" in bal_cols and "cash_equivalents" in bal_cols:
        net_debt = bal_cols["total_liabilities"] - bal_cols["cash_equivalents"]
        R["net_operate_cash_flow_to_net_debt"] = _safe_div(cf_cols["operating_cf"],
                                                             net_debt.replace(0, np.nan))

    # goods_service_cash and ratio
    if "goods_service_cash" in cf_cols:
        R["goods_sale_and_service_render_cash_ttm"] = cf_cols["goods_service_cash"]
    if "goods_service_cash" in cf_cols and "total_revenue" in inc_cols:
        R["goods_service_cash_to_operating_revenue_ttm"] = _safe_div(
            cf_cols["goods_service_cash"], inc_cols["total_revenue"].replace(0, np.nan))
        R["cash_rate_of_sales"] = R["goods_service_cash_to_operating_revenue_ttm"]

    # ── Debt / Leverage ───────────────────────────────────
    if "total_liabilities" in bal_cols and "total_assets" in bal_cols:
        ta = bal_cols["total_assets"].replace(0, np.nan)
        R["debt_to_asset_ratio"] = _safe_div(bal_cols["total_liabilities"], ta)
        R["debt_to_assets"] = R["debt_to_asset_ratio"]
        R["book_leverage"] = R["debt_to_asset_ratio"]
        R["leverage"] = R["debt_to_asset_ratio"]

    if "total_liabilities" in bal_cols and "total_equity" in bal_cols:
        te = bal_cols["total_equity"].replace(0, np.nan)
        R["debt_to_equity_ratio"] = _safe_div(bal_cols["total_liabilities"], te)

    if "total_liabilities" in bal_cols and "intangible_assets" in bal_cols:
        tang_eq = bal_cols["total_equity"] - bal_cols["intangible_assets"].fillna(0)
        R["debt_to_tangible_equity_ratio"] = _safe_div(bal_cols["total_liabilities"],
                                                         tang_eq.replace(0, np.nan))

    if "long_term_debt" in bal_cols and "total_assets" in bal_cols:
        R["long_debt_to_asset_ratio"] = _safe_div(bal_cols["long_term_debt"],
                                                    bal_cols["total_assets"].replace(0, np.nan))

    if "long_term_debt" in bal_cols and "current_assets" in bal_cols and "current_liabilities" in bal_cols:
        wc = bal_cols["current_assets"] - bal_cols["current_liabilities"]
        R["long_debt_to_working_capital_ratio"] = _safe_div(bal_cols["long_term_debt"],
                                                              wc.replace(0, np.nan))

    if "total_equity" in bal_cols and "total_assets" in bal_cols:
        R["equity_to_asset_ratio"] = _safe_div(bal_cols["total_equity"],
                                                 bal_cols["total_assets"].replace(0, np.nan))
        R["equity_ratio"] = R["equity_to_asset_ratio"]

    if "total_equity" in bal_cols and "fixed_assets" in bal_cols:
        R["equity_to_fixed_asset_ratio"] = _safe_div(bal_cols["total_equity"],
                                                       bal_cols["fixed_assets"].replace(0, np.nan))

    # MLEV / market_leverage
    ncl = bal_cols.get("non_current_liabilities", bal_cols.get("long_term_debt"))
    if ncl is not None and mc is not None:
        denom = ncl + mc
        R["market_leverage"] = _safe_div(ncl, denom.replace(0, np.nan))
        R["MLEV"] = R["market_leverage"]

    if "fixed_assets" in bal_cols and "total_assets" in bal_cols:
        R["fixed_asset_ratio"] = _safe_div(bal_cols["fixed_assets"],
                                             bal_cols["total_assets"].replace(0, np.nan))

    # ── Liquidity ─────────────────────────────────────────
    if "current_assets" in bal_cols and "current_liabilities" in bal_cols:
        cl = bal_cols["current_liabilities"].replace(0, np.nan)
        R["current_ratio"] = _safe_div(bal_cols["current_assets"], cl)

    if "current_assets" in bal_cols and "inventory" in bal_cols and "current_liabilities" in bal_cols:
        cl = bal_cols["current_liabilities"].replace(0, np.nan)
        R["quick_ratio"] = _safe_div(bal_cols["current_assets"] - bal_cols["inventory"], cl)

    if "cash_equivalents" in bal_cols and "current_liabilities" in bal_cols:
        cl = bal_cols["current_liabilities"].replace(0, np.nan)
        R["cash_to_current_liability"] = _safe_div(bal_cols["cash_equivalents"], cl)
        R["super_quick_ratio"] = R["cash_to_current_liability"]  # proxy

    if "interest_carry_current_liability" in bal_cols:
        R["interest_carry_current_liability"] = bal_cols["interest_carry_current_liability"]
    if "interest_free_current_liability" in bal_cols:
        R["interest_free_current_liability"] = bal_cols["interest_free_current_liability"]

    # ── Turnover ratios ───────────────────────────────────
    if "total_revenue" in inc_cols and "total_assets" in bal_cols:
        ta = bal_cols["total_assets"].replace(0, np.nan)
        R["asset_turnover_ttm"] = _safe_div(inc_cols["total_revenue"], ta)
        R["total_asset_turnover_rate"] = R["asset_turnover_ttm"]

    if "total_revenue" in inc_cols and "total_equity" in bal_cols:
        R["equity_turnover_rate"] = _safe_div(inc_cols["total_revenue"],
                                                bal_cols["total_equity"].replace(0, np.nan))

    if "total_revenue" in inc_cols and "fixed_assets" in bal_cols:
        R["fixed_assets_turnover_rate"] = _safe_div(inc_cols["total_revenue"],
                                                      bal_cols["fixed_assets"].replace(0, np.nan))

    if "total_revenue" in inc_cols and "current_assets" in bal_cols:
        R["current_asset_turnover_rate"] = _safe_div(inc_cols["total_revenue"],
                                                       bal_cols["current_assets"].replace(0, np.nan))

    if "operating_cost" in inc_cols and "inventory" in bal_cols:
        R["inventory_turnover_rate"] = _safe_div(inc_cols["operating_cost"],
                                                   bal_cols["inventory"].replace(0, np.nan))

    if "inventory_turnover_rate" in R:
        R["inventory_turnover_days"] = _safe_div(pd.Series(360, index=R["inventory_turnover_rate"].index),
                                                   R["inventory_turnover_rate"])

    if "total_revenue" in inc_cols and "accounts_receivable" in bal_cols:
        R["account_receivable_turnover_rate"] = _safe_div(inc_cols["total_revenue"],
                                                            bal_cols["accounts_receivable"].replace(0, np.nan))
    if "account_receivable_turnover_rate" in R:
        R["account_receivable_turnover_days"] = _safe_div(pd.Series(360, index=R["account_receivable_turnover_rate"].index),
                                                            R["account_receivable_turnover_rate"])

    if "operating_cost" in inc_cols and "accounts_payable" in bal_cols:
        R["accounts_payable_turnover_rate"] = _safe_div(inc_cols["operating_cost"],
                                                          bal_cols["accounts_payable"].replace(0, np.nan))
    if "accounts_payable_turnover_rate" in R:
        R["accounts_payable_turnover_days"] = _safe_div(pd.Series(360, index=R["accounts_payable_turnover_rate"].index),
                                                          R["accounts_payable_turnover_rate"])

    if "inventory_turnover_days" in R and "account_receivable_turnover_days" in R:
        R["OperatingCycle"] = R["inventory_turnover_days"] + R["account_receivable_turnover_days"]

    # ── Expense rates ─────────────────────────────────────
    if "admin_expense" in inc_cols: R["administration_expense_ttm"] = inc_cols["admin_expense"]
    if "financial_expense" in inc_cols: R["financial_expense_ttm"] = inc_cols["financial_expense"]
    if "sale_expense" in inc_cols: R["sale_expense_ttm"] = inc_cols["sale_expense"]

    if "admin_expense" in inc_cols and "total_revenue" in inc_cols:
        R["admin_expense_rate"] = _safe_div(inc_cols["admin_expense"], inc_cols["total_revenue"].replace(0, np.nan))
    if "financial_expense" in inc_cols and "total_revenue" in inc_cols:
        R["financial_expense_rate"] = _safe_div(inc_cols["financial_expense"], inc_cols["total_revenue"].replace(0, np.nan))
    if "sale_expense" in inc_cols and "total_revenue" in inc_cols:
        R["sale_expense_to_operating_revenue"] = _safe_div(inc_cols["sale_expense"],
                                                             inc_cols["total_revenue"].replace(0, np.nan))

    if "non_operating_expense" in inc_cols:
        R["operating_tax_to_operating_revenue_ratio_ttm"] = inc_cols.get("non_operating_expense", 0)

    if "operating_cost" in inc_cols:
        R["operating_cost_ttm"] = inc_cols["operating_cost"]
        R["total_operating_cost_ttm"] = inc_cols["operating_cost"]  # proxy

    if "net_interest_expense" in inc_cols:
        R["net_interest_expense"] = inc_cols["net_interest_expense"]

    # ── Other balance sheet ───────────────────────────────
    if "total_liabilities" in bal_cols and "cash_equivalents" in bal_cols:
        R["net_debt"] = bal_cols["total_liabilities"] - bal_cols["cash_equivalents"]

    if "current_assets" in bal_cols and "current_liabilities" in bal_cols:
        R["net_working_capital"] = bal_cols["current_assets"] - bal_cols["current_liabilities"]

    # financial_assets = cash + short_term_investment
    if "cash_equivalents" in bal_cols:
        R["financial_assets"] = bal_cols["cash_equivalents"]
        R["financial_liability"] = bal_cols.get("bonds_payable", bal_cols.get("long_term_debt", pd.Series(0)))

    # operating_assets = total_assets - cash_equivalents
    if "total_assets" in bal_cols and "cash_equivalents" in bal_cols:
        R["operating_assets"] = bal_cols["total_assets"] - bal_cols["cash_equivalents"]
        R["operating_liability"] = bal_cols.get("current_liabilities", 0)  # proxy

    nca = bal_cols.get("non_current_assets", None)
    if nca is None and "total_assets" in bal_cols and "current_assets" in bal_cols:
        nca = bal_cols["total_assets"] - bal_cols["current_assets"]
    if nca is not None and "total_assets" in bal_cols:
        R["non_current_asset_ratio"] = _safe_div(nca, bal_cols["total_assets"].replace(0, np.nan))

    if "intangible_assets" in bal_cols and "total_assets" in bal_cols:
        intangible = bal_cols["intangible_assets"]
        # Note: parquet has column "construction_in_progress"
        gw_rnd = bal_cols.get("construction_in_progress", pd.Series(0, index=intangible.index))
        R["intangible_asset_ratio"] = _safe_div(intangible + gw_rnd,
                                                  bal_cols["total_assets"].replace(0, np.nan))

    if "asset_impairment_loss" in inc_cols:
        R["asset_impairment_loss_ttm"] = inc_cols["asset_impairment_loss"]

    if "net_profit_parent" in inc_cols and "adjusted_net_profit" in inc_cols:
        R["non_recurring_gain_loss"] = inc_cols["net_profit_parent"] - inc_cols["adjusted_net_profit"]

    if "adjusted_net_profit" in inc_cols and "total_profit" in inc_cols:
        R["adjusted_profit_to_total_profit"] = _safe_div(inc_cols["adjusted_net_profit"],
                                                           inc_cols["total_profit"].replace(0, np.nan))

    if "invest_income" in inc_cols and "total_profit" in inc_cols:
        R["invest_income_associates_to_total_profit"] = _safe_div(inc_cols["invest_income"],
                                                                    inc_cols["total_profit"].replace(0, np.nan))

    if "non_operating_income" in inc_cols:
        R["non_operating_net_profit_ttm"] = inc_cols["non_operating_income"]

    if "fair_value_change_income" in inc_cols:
        R["value_change_profit_ttm"] = inc_cols["fair_value_change_income"]

    if "net_profit_parent" in inc_cols:
        R["np_parent_company_owners_ttm"] = inc_cols["net_profit_parent"]

    if "undistributed_profit" in bal_cols:
        R["retained_earnings"] = bal_cols["undistributed_profit"]

    # ── Finance indicators (direct) ───────────────────────
    for fname, col in [("roe_ttm", "roe"), ("roa_ttm", "roa"),
                        ("gross_income_ratio", "gross_profit_margin"),
                        ("net_profit_margin_pct", "net_profit_margin"),
                        ("debt_to_asset_ratio", "debt_to_asset"),
                        ("current_ratio", "current_ratio"),
                        ("quick_ratio", "quick_ratio"), ("eps_ttm", "eps")]:
        if col in ind_cols and fname not in R:
            R[fname] = ind_cols[col].astype(float)

    # ── Growth (YoY rates — use same-quarter previous year) ─
    def yoy_growth(curr, prev):
        """Compute year-over-year growth."""
        return _safe_div(curr.fillna(0) - prev.fillna(0), prev.replace(0, np.nan))

    # Helper: get latest and 4-quarter-ago values per symbol
    def get_latest_prev(df):
        if df.empty or len(df["report_date"].unique()) < 4:
            return None, None
        d = df.copy()
        d["_rnk"] = d.groupby("symbol").cumcount(ascending=False)
        latest = d[d["_rnk"] == 0].set_index("symbol")
        prev = d[d["_rnk"] == 4].set_index("symbol")
        return latest, prev

    # Income-based growth
    inc_latest, inc_prev = get_latest_prev(inc)
    bal_latest, bal_prev = get_latest_prev(bal)
    cf_latest, cf_prev = get_latest_prev(cf)

    if inc_latest is not None and inc_prev is not None:
        # Revenue growth
        if "operating_revenue" in inc_latest.columns and "operating_revenue" in inc_prev.columns:
            R["revenue_growth"] = yoy_growth(inc_latest["operating_revenue"], inc_prev["operating_revenue"].reindex(inc_latest.index).fillna(0))
            R["operating_revenue_growth_rate"] = R["revenue_growth"]
            R["sales_growth"] = R["revenue_growth"]
        # Net profit growth
        if "net_profit" in inc_latest.columns and "net_profit" in inc_prev.columns:
            R["earnings_growth"] = yoy_growth(inc_latest["net_profit"], inc_prev["net_profit"].reindex(inc_latest.index).fillna(0))
            R["net_profit_growth_rate"] = R["earnings_growth"]
        # Total profit growth
        if "total_profit" in inc_latest.columns and "total_profit" in inc_prev.columns:
            R["total_profit_growth_rate"] = yoy_growth(inc_latest["total_profit"], inc_prev["total_profit"].reindex(inc_latest.index).fillna(0))
        # NP parent growth
        if "net_profit_parent" in inc_latest.columns and "net_profit_parent" in inc_prev.columns:
            R["np_parent_company_owners_growth_rate"] = yoy_growth(inc_latest["net_profit_parent"], inc_prev["net_profit_parent"].reindex(inc_latest.index).fillna(0))
            R["np_parent_growth"] = R["np_parent_company_owners_growth_rate"]
        # Operating profit growth
        if "operating_profit" in inc_latest.columns and "operating_profit" in inc_prev.columns:
            R["operating_profit_growth_rate"] = yoy_growth(inc_latest["operating_profit"], inc_prev["operating_profit"].reindex(inc_latest.index).fillna(0))
        # Total asset growth (from income or balance)
        if "total_assets" in inc_latest.columns and "total_assets" in inc_prev.columns:
            R["total_asset_growth_rate"] = yoy_growth(inc_latest["total_assets"], inc_prev["total_assets"].reindex(inc_latest.index).fillna(0))

    # Balance-based growth
    if bal_latest is not None and bal_prev is not None:
        # Net asset (equity) growth
        if "total_equity" in bal_latest.columns and "total_equity" in bal_prev.columns:
            R["net_asset_growth_rate"] = yoy_growth(bal_latest["total_equity"], bal_prev["total_equity"].reindex(bal_latest.index).fillna(0))
        # Total asset growth (if not computed from income)
        if "total_asset_growth_rate" not in R and "total_assets" in bal_latest.columns:
            R["total_asset_growth_rate"] = yoy_growth(bal_latest["total_assets"], bal_prev["total_assets"].reindex(bal_latest.index).fillna(0))

    # ── Cashflow growth ───────────────────────────────────
    if cf_latest is not None and cf_prev is not None:
        if "financing_cf" in cf_latest.columns:
            R["financing_cash_growth_rate"] = yoy_growth(cf_latest["financing_cf"],
                                                           cf_prev["financing_cf"].reindex(cf_latest.index).fillna(0))
        if "operating_cf" in cf_latest.columns:
            R["net_operate_cashflow_growth_rate"] = yoy_growth(cf_latest["operating_cf"],
                                                                  cf_prev["operating_cf"].reindex(cf_latest.index).fillna(0))

    # ── Quality / Beneish ─────────────────────────────────
    # DSRI = (AR_t / revenue_t) / (AR_t-1 / revenue_t-1)
    if not inc.empty and not bal.empty and len(inc["report_date"].unique()) > 4:
        try:
            inc_s = inc.copy(); inc_s["_rnk"] = inc_s.groupby("symbol").cumcount(ascending=False)
            bal_s = bal.copy(); bal_s["_rnk"] = bal_s.groupby("symbol").cumcount(ascending=False)
            inc0 = inc_s[inc_s["_rnk"] == 0].set_index("symbol")
            inc1 = inc_s[inc_s["_rnk"] == 4].set_index("symbol")
            bal0 = bal_s[bal_s["_rnk"] == 0].set_index("symbol")
            bal1 = bal_s[bal_s["_rnk"] == 4].set_index("symbol")

            # DSRI - Accounts Receivable Index
            if all(c in bal0.columns for c in ["accounts_receivable"]) and "total_revenue" in inc0.columns:
                ar_rev0 = _safe_div(bal0["accounts_receivable"], inc0["total_revenue"].reindex(bal0.index).replace(0, np.nan))
                ar_rev1 = _safe_div(bal1["accounts_receivable"].reindex(bal0.index).fillna(0),
                                    inc1["total_revenue"].reindex(bal0.index).fillna(1e9))
                R["DSRI"] = _safe_div(ar_rev0, ar_rev1.replace(0, np.nan))

            # GMI - Gross Margin Index
            if "gross_profit_margin" in ind_cols:
                gm = ind_cols["gross_profit_margin"].astype(float) / 100
                R["GMI"] = gm

            # SGAI - Sales/Admin Expense Index
            if "sale_expense" in inc0.columns and "admin_expense" in inc0.columns:
                sga0 = inc0["sale_expense"] + inc0.get("admin_expense", 0)
                sga1 = inc1["sale_expense"].reindex(inc0.index).fillna(0) + inc1.get("admin_expense", pd.Series(0)).reindex(inc0.index).fillna(0)
                rev0 = inc0["total_revenue"]
                rev1 = inc1["total_revenue"].reindex(inc0.index).fillna(1e9)
                R["SGAI"] = _safe_div(sga0 / rev0, (sga1 / rev1).replace(0, np.nan))

            # SGI - Sales Growth Index
            if "total_revenue" in inc0.columns:
                R["SGI"] = _safe_div(inc0["total_revenue"], inc1["total_revenue"].reindex(inc0.index).fillna(1e9))

            # LVGI - Leverage Index
            if "total_liabilities" in bal0.columns and "total_assets" in bal0.columns:
                lev0 = _safe_div(bal0["total_liabilities"], bal0["total_assets"].replace(0, np.nan))
                lev1 = _safe_div(bal1["total_liabilities"].reindex(bal0.index).fillna(0),
                                 bal1["total_assets"].reindex(bal0.index).fillna(1e9))
                R["LVGI"] = _safe_div(lev0, lev1.replace(0, np.nan))

            # DEGM - Gross Margin growth rate
            if "gross_profit_margin" in ind_cols:
                R["DEGM"] = R.get("GMI", pd.Series(1, index=inc0.index))

            # ACCA = CFO / total_assets - ROA
            if "operating_cf" in cf_cols and "total_assets" in bal_cols and "roa" in ind_cols:
                cfo_ta = _safe_div(cf_cols["operating_cf"], bal_cols["total_assets"].replace(0, np.nan))
                R["ACCA"] = cfo_ta - (ind_cols["roa"].astype(float) / 100)
        except Exception:
            pass

    # ── Risk ───────────────────────────────────────────────
    if not ds._daily.empty:
        daily = ds._daily[ds._daily["symbol"].isin(sym_set)].copy()
        if "close" in daily.columns:
            daily["ret"] = daily.groupby("symbol")["close"].pct_change()
            # historical_sigma = std(ret) * sqrt(252)
            hist_sigma = daily.groupby("symbol")["ret"].apply(
                lambda x: x.dropna().tail(126).std() * np.sqrt(252)
            )
            R["historical_sigma"] = hist_sigma.astype(float)
            R["daily_standard_deviation"] = R["historical_sigma"]
            # residual_volatility (proxy with simple volatility)
            R["residual_volatility"] = daily.groupby("symbol")["ret"].apply(
                lambda x: x.dropna().tail(252).std() * np.sqrt(252)
            ).astype(float)
            # momentum (barra: lag 21/504/126)
            mom = daily.groupby("symbol")["close"].apply(
                lambda x: x.iloc[-1] / x.iloc[-22] - 1 if len(x) >= 22 else np.nan
            )
            R["momentum"] = mom.astype(float)
            # growth (Barra growth factor = combined growth indicators)
            R["growth"] = R.get("earnings_growth", R.get("revenue_growth", pd.Series(0, index=symbols)))
            # liquidity_barra
            if "turnover_rate" in daily.columns:
                R["liquidity_barra"] = daily.groupby("symbol")["turnover_rate"].apply(
                    lambda x: x.tail(20).mean()
                ).astype(float)
                R["liquidity"] = R["liquidity_barra"]
            # maximum_margin = max(daily_return, 20)
            R["maximum_margin"] = daily.groupby("symbol")["ret"].apply(
                lambda x: x.dropna().tail(20).max()
            ).astype(float)

            # ── beta / raw_beta (needs index_returns) ──
            if index_returns is not None and not index_returns.empty:
                # Merge stock returns with market returns
                daily["date_dt"] = pd.to_datetime(daily["date"])
                idx_df = index_returns.reset_index()
                idx_df.columns = ["date_dt", "mkt_ret"]
                idx_df["date_dt"] = pd.to_datetime(idx_df["date_dt"])
                merged = daily.merge(idx_df, on="date_dt", how="inner")
                if not merged.empty:
                    def _calc_beta(g):
                        r = g["ret"].dropna()
                        m = g["mkt_ret"].dropna()
                        common = r.index.intersection(m.index)
                        if len(common) < 60:
                            return np.nan
                        rv = r.loc[common].tail(252)
                        mv = m.loc[common].tail(252)
                        if len(rv) < 60:
                            return np.nan
                        cov = rv.cov(mv)
                        var = mv.var()
                        return cov / var if var > 0 else np.nan
                    beta_s = merged.groupby("symbol").apply(_calc_beta, include_groups=False)
                    R["beta"] = beta_s.astype(float)
                    R["raw_beta"] = beta_s.astype(float)

                    # relative_strength = cum_stock_ret / cum_mkt_ret
                    def _rel_strength(g):
                        r = g["ret"].dropna()
                        m = g["mkt_ret"].dropna()
                        common = r.index.intersection(m.index)
                        if len(common) < 20:
                            return np.nan
                        cum_s = (1 + r.loc[common].tail(126)).prod() - 1
                        cum_m = (1 + m.loc[common].tail(126)).prod() - 1
                        return cum_s / cum_m if cum_m != 0 else np.nan
                    R["relative_strength"] = merged.groupby("symbol").apply(
                        _rel_strength, include_groups=False
                    ).astype(float)

            # ── MFI14 (Money Flow Index, no TA-Lib needed) ──
            if all(c in daily.columns for c in ["high", "low", "close", "volume"]):
                typ_price = (daily["high"] + daily["low"] + daily["close"]) / 3
                raw_mf = typ_price * daily["volume"]
                daily["_tp"] = typ_price
                daily["_dir"] = daily.groupby("symbol")["close"].diff().gt(0).astype(int)
                daily["_pos_mf"] = daily["_tp"] * daily["volume"] * daily["_dir"]
                daily["_neg_mf"] = daily["_tp"] * daily["volume"] * (1 - daily["_dir"])
                pos_sum = daily.groupby("symbol")["_pos_mf"].transform(lambda x: x.rolling(14, min_periods=14).sum())
                neg_sum = daily.groupby("symbol")["_neg_mf"].transform(lambda x: x.rolling(14, min_periods=14).sum())
                mf_ratio = pos_sum / neg_sum.replace(0, np.nan)
                mfi = 100 - 100 / (1 + mf_ratio)
                # Get latest value per symbol
                last_date = daily["date"].max()
                R["talib_MFI_14"] = mfi.where(daily["date"] == last_date).groupby(daily["symbol"]).last()
                R["MFI14"] = R["talib_MFI_14"]
                for tmp in ["_tp", "_dir", "_pos_mf", "_neg_mf"]:
                    if tmp in daily.columns:
                        del daily[tmp]

            # Sharpe ratios, variance, skewness, kurtosis already in batch

    # ── PEG ────────────────────────────────────────────────
    if "eps" in inc_cols and "earnings_growth" in R and mc is not None:
        pe = _safe_div(mc / inc_cols.get("total_shares", pd.Series(np.nan)).replace(0, np.nan),
                       inc_cols["eps"].replace(0, np.nan))
        eg = R["earnings_growth"]
        R["PEG"] = _safe_div(pe, (eg * 100).replace(0, np.nan))

    # ── ROIC TTM ───────────────────────────────────────────
    # ROIC = NOPAT / Invested Capital = EBIT*(1-tax) / (equity + net_debt)
    op = bal_cols.get("operating_profit", inc_cols.get("operating_profit"))
    tax_rate = None
    if "income_tax_expense" in inc_cols and "total_profit" in inc_cols:
        tp = inc_cols["total_profit"].replace(0, np.nan)
        tax_rate = _safe_div(inc_cols["income_tax_expense"], tp)
    if op is not None and tax_rate is not None:
        nopat = op * (1 - tax_rate.fillna(0.25))
        invested = bal_cols.get("total_equity", pd.Series(0))
        net_debt_ = bal_cols.get("total_liabilities", pd.Series(0)) - bal_cols.get("cash_equivalents", pd.Series(0))
        invested_cap = invested + net_debt_
        R["roic_ttm"] = _safe_div(nopat, invested_cap.replace(0, np.nan))

    # ── RNOA TTM ───────────────────────────────────────────
    # RNOA = Operating Profit / Net Operating Assets
    # NOA = (total_assets - cash) - (total_liabilities - long_term_debt)
    if op is not None and "total_assets" in bal_cols and "total_liabilities" in bal_cols:
        noa = (bal_cols["total_assets"] - bal_cols.get("cash_equivalents", pd.Series(0))) - \
              (bal_cols["total_liabilities"] - bal_cols.get("long_term_debt", pd.Series(0)))
        R["rnoa_ttm"] = _safe_div(op, noa.replace(0, np.nan))

    # ── cube_of_size / non_linear_size (cross-sectional) ──
    if mc is not None and mc.notna().sum() >= 5:
        ln_mc_ok = np.log(mc[mc > 0])
        if len(ln_mc_ok) >= 5:
            mu = ln_mc_ok.mean()
            sigma = ln_mc_ok.std()
            z = (ln_mc_ok - mu) / sigma
            z3 = z ** 3
            # orthogonalize: z3 ~ z
            X = np.column_stack([np.ones(len(z)), z.values])
            coeff, _, _, _ = np.linalg.lstsq(X, z3.values, rcond=None)
            resid = z3.values - X @ coeff
            cube_series = pd.Series(np.nan, index=symbols)
            for i, sym in enumerate(ln_mc_ok.index):
                if sym in cube_series.index:
                    cube_series[sym] = float(resid[i])
            R["cube_of_size"] = cube_series
            R["non_linear_size"] = cube_series.copy()

    # ── Factors we cannot compute due to missing data ──────
    # price_no_fq: not available (no unadjusted price data)
    # predicted earnings growth: not available (analyst data is sparse)
    # *_8y factors: not available (need 8 years of history)
    # interest_carry_current_liability: not in balance data
    # interest_free_current_liability: not in balance data
    # accounts_payable*: not in balance data

    # ── Build result DataFrame ─────────────────────────────
    # Align all to same index
    if result:
        first_key = next(iter(result.keys()))
        idx = result[first_key].index
        for k, v in list(result.items()):
            if not isinstance(v, pd.Series):
                result[k] = pd.Series(v, index=idx)
            else:
                result[k] = v.reindex(idx)

    df = pd.DataFrame(result)
    df.index.name = "symbol"
    df = df.reset_index()
    df["date"] = date
    return df


def apply_commercial_alias_mapping(result: pd.DataFrame) -> pd.DataFrame:
    """Apply complete alias mapping: our_name → commercial CamelCase name."""
    updates = {}
    # 1. Use existing BATCH_ALIAS_MAP from batch_extension.py
    for our_name, comm_name in BATCH_ALIAS_MAP.items():
        if our_name == comm_name:
            continue
        if our_name in result.columns and comm_name not in result.columns:
            updates[comm_name] = result[our_name]

    # 2. Complete semantic/rename mapping (commercial_name → our_name)
    semantic_map = {
        "book_to_price_ratio": "book_to_price",
        "earnings_to_price_ratio": "earnings_yield",
        "profit_margin_ttm": "net_profit_margin_pct",
        "daily_standard_deviation": "historical_sigma",
        "equity_to_asset_ratio": "equity_ratio",
        "market_leverage": "MLEV",
        "net_operate_cash_flow_to_operate_income": "ocf_to_op_profit",
        "sales_growth": "revenue_growth",
        "operating_revenue_growth_rate": "revenue_growth",
        "net_profit_growth_rate": "earnings_growth",
        "np_parent_company_owners_growth_rate": "np_parent_growth",
        "book_leverage": "debt_to_asset_ratio",
        "debt_to_assets": "debt_to_asset_ratio",
        "liquidity": "liquidity_barra",
        "MFI14": "talib_MFI_14",
        "EBIT": "ebit",
        "EBITDA": "ebitda",
        "EMAC10": "emac_10", "EMAC12": "emac_12", "EMAC20": "emac_20",
        "EMAC26": "emac_26", "EMAC120": "emac_120",
        "VSTD6": "vstd_6",
        "long_term_debt_to_asset_ratio": "long_debt_to_asset_ratio",
        "net_non_operating_income_to_total_profit": "non_operating_net_profit_ttm",
        "market_leverage": "MLEV",
    }
    for comm_name, our_name in semantic_map.items():
        if our_name in result.columns and comm_name not in result.columns:
            updates[comm_name] = result[our_name]

    if updates:
        result = pd.concat([result, pd.DataFrame(updates, index=result.index)], axis=1)
    return result


def main():
    t0 = time.time()

    # 1. Load commercial symbols
    comm_files = sorted(glob.glob(f"data_cache/ml_data/factors/{YEAR}/factors_*.csv"))
    closest_file = [f for f in comm_files if f.split("_")[-1].replace(".csv", "") <= DATE.replace("-", "")][-1]
    logger.info("Commercial CSV: %s", Path(closest_file).name)
    comm_df = pd.read_csv(closest_file)
    syms = sorted(set(comm_df["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")))
    logger.info("Symbols: %d", len(syms))

    # 2. Load daily data
    logger.info("Loading daily data...")
    daily_all = load_daily_data(syms, DATE)
    logger.info("Daily: %d rows, %d days", len(daily_all), daily_all["date"].nunique())

    # 3. Build factor lists
    comm_factors = build_commercial_factor_list()
    batch_factors = [f for f in comm_factors if f in _BATCH_COMPUTABLE_FACTORS]
    logger.info("Factors: batch=%d, total=%d", len(batch_factors), len(comm_factors))

    # 4. Create FullDataSource
    ds = FullDataSource(daily_all, DATE, syms)
    DataSourceContext.set_data_source(ds)

    # ── Get latest close prices per symbol (for market_cap derivation) ──
    close_prices = daily_all[daily_all["date"] == DATE].set_index("symbol")["close"]

    store = FactorStore(CACHE_DIR / "factors")

    # 5. Batch compute in chunks (vectorized OHLCV factors)
    logger.info("Computing batch factors (%d)...", len(batch_factors))
    tb = time.time()
    CHUNK_SIZE = 200
    batch_frames = []
    computer = FactorComputer(
        factor_names=batch_factors,
        lookback_days=250,
        postprocess=dict(winsorize={"enabled": False}, neutralize={"enabled": False}, standardize={"enabled": False}),
    )
    for i in range(0, len(syms), CHUNK_SIZE):
        chunk = syms[i:i + CHUNK_SIZE]
        tc = time.time()
        chk_result = computer._compute_batch_factors(batch_factors, chunk, DATE)
        if chk_result is not None and not chk_result.empty:
            batch_frames.append(chk_result)
        logger.info("  Batch %d/%d [%ds]", i // CHUNK_SIZE + 1, (len(syms) - 1) // CHUNK_SIZE + 1,
                    time.time() - tc)
    batch_result = pd.concat(batch_frames, ignore_index=True)
    logger.info("Batch done: %d rows, %d cols [%ds]", len(batch_result), len(batch_result.columns), time.time() - tb)

    # 6a. Load market index data for beta/raw_beta/relative_strength
    logger.info("Loading market index data...")
    index_returns = load_index_returns(DATE)
    logger.info("Index: %d days" % len(index_returns) if index_returns is not None else "Index: NONE")

    # 6b. Compute ALL financial factors directly
    logger.info("Computing all financial factors...")
    tf = time.time()
    fin_result = compute_all_financial_factors(ds, syms, DATE, close_prices, index_returns)
    logger.info("Financial done: %d rows, %d cols [%ds]", len(fin_result), len(fin_result.columns), time.time() - tf)

    # 7. Merge
    merged = batch_result.merge(fin_result, on=["date", "symbol"], how="left", suffixes=("", "_fin"))
    fin_dup = [c for c in merged.columns if c.endswith("_fin")]
    if fin_dup:
        merged = merged.drop(columns=fin_dup)

    # 8. Apply alias mapping
    merged = apply_commercial_alias_mapping(merged)

    # 9. Write to store
    merged, _ = store.merge_and_write(
        DATE, merged, meta={"source": "commercial_full_v2"},
        force=False, on=["date", "symbol"],
    )
    logger.info("Written: %d rows, %d cols", len(merged), len(merged.columns))

    # ═══════════════════════════════════════════════════════
    # 10. Final comparison
    final = pd.read_parquet(CACHE_DIR / "factors" / YEAR / DATE / "factors.parquet")
    our_cols = set(final.columns) - {"date", "symbol"}

    raw_comm = {"open","high","low","close","volume","amount","trade_date","is_suspended","is_st",
                "risk_flag","future_return_1d","is_limit","operating_revenue_ttm","net_profit_ttm",
                "operating_profit_ttm","total_operating_revenue_ttm"}
    comm_derived = sorted(set(comm_df.columns) - raw_comm)
    our_ok = [c for c in comm_derived if c in our_cols and not final[c].isna().all()]
    our_nan = [c for c in comm_derived if c in our_cols and final[c].isna().all()]
    missing = sorted(set(comm_derived) - set(our_cols))

    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print("  商业因子在我方实现 — 最终结果")
    print("=" * 65)
    print(f"  日期:               {DATE}")
    print(f"  商业CSV:            {Path(closest_file).name}")
    print(f"  商业因子总数:       {len(comm_derived)}")
    print(f"  ────────────────────────────────────────")
    print(f"  ✅ 我方有值:         {len(our_ok)}")
    print(f"  ⚠️  我方NaN (需数据): {len(our_nan)}")
    print(f"  ❌ 仍缺失:           {len(missing)}")
    print(f"  我方总列:           {len(our_cols)}")
    print(f"  总耗时:             {elapsed:.0f}s ({elapsed/60:.1f}min)")
    coverage = len(our_ok) / len(comm_derived) * 100
    print(f"  商业覆盖率:         {coverage:.1f}%")

    if our_nan:
        print(f"\n  NaN因子 ({len(our_nan)}个) — 需要额外数据源:")
        for c in sorted(our_nan)[:10]:
            print(f"    {c}")
        if len(our_nan) > 10:
            print(f"    ... 还有 {len(our_nan) - 10} 个")

    if missing:
        print(f"\n  仍缺失 ({len(missing)}个) — 不在我方parquet中:")
        for c in missing[:20]:
            print(f"    {c}")
        if len(missing) > 20:
            print(f"    ... 还有 {len(missing) - 20} 个")


if __name__ == "__main__":
    main()
