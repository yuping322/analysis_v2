"""
基础财务因子模块
"""

from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import pandas as pd

from analysis_v2.core.fin_cache import (
    _col_cache,
    _df_key,
    _norm_balance_cache,
    _norm_cashflow_cache,
    _norm_income_cache,
    _ttm_cache,
)
from analysis_v2.core.utils import calc_ttm, safe_divide

from .base import DataContext, Factor, FactorBase, FactorRegistry
from .financial_cube_bases import (
    FinancialCashflowCubeTTM,
    FinancialCubePanelYieldFactor,
    FinancialCubePassthroughFactor,
    FinancialCubePassthroughPerShareDualFallbackFactor,
    FinancialCubePassthroughPerShareFactor,
    FinancialCubeTTMOverBalanceAvgFactor,
    FinancialCubeTTMPerShareDualFallbackFactor,
    FinancialCubeYoYGrowthFactor,
    FinancialIncomeCubeTTM,
    FinancialIncomeCubeTTMDualFallback,
    FinancialIncomeCubeTTMPerShareFactor,
    FinancialIncomeCubeYoYGrowthDualFallback,
)

logger = logging.getLogger(__name__)

_NS = "fin"


def _ttm(series: pd.Series) -> pd.Series:
    """计算TTM值（使用核心工具类的去累计逻辑）。"""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    key = (_NS, _df_key(series), len(series))
    cached = _ttm_cache.get(key)
    if cached is not None:
        return cached
    result = calc_ttm(series)
    _ttm_cache[key] = result
    return result


def _get_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty:
        return None
    key = (_NS, _df_key(df), len(df), tuple(candidates))
    cached = _col_cache.get(key)
    if cached is not None:
        return cached
    for col in candidates:
        if col in df.columns:
            result = df[col].astype(float)
            _col_cache[key] = result
            return result
    return None


def _get_revenue(income: pd.DataFrame) -> pd.Series | None:
    """获取营业收入，优先 total_revenue (营业总收入)，回退 operating_revenue。"""
    return _get_col(
        income, ["total_revenue", "operating_revenue", "营业总收入", "营业收入"]
    )


# ── Batch compute helpers ──────────────────────────────────────────


def _batch_financial_factor(
    symbols: list[str],
    data_source,
    tables: list[str],
    extract_fn,
    end_date: str | None = None,
    count: int | None = None,
) -> pd.DataFrame:
    _NORM = {
        "income": _normalize_income,
        "balance": _normalize_balance,
        "cashflow": _normalize_cashflow,
    }
    table_data = {}
    for tbl in tables:
        table_data[tbl] = data_source.get_financial_batch(symbols, table=tbl)

    results = {}
    for sym in symbols:
        norm = {}
        ok = True
        for tbl in tables:
            raw = table_data[tbl].get(sym)
            if raw is None or raw.empty:
                ok = False
                break
            norm[tbl] = _NORM[tbl](raw)
        if not ok:
            continue

        series = extract_fn(norm)
        if series is None or series.empty:
            continue

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            series = series.tail(count)
        results[sym] = series

    if not results:
        return pd.DataFrame()
    return pd.concat(results, axis=1, join="outer")


def _batch_single_ttm(column: str):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income"],
            lambda d: (
                _ttm(d["income"][column].astype(float))
                if column in d["income"].columns
                else None
            ),
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_single_ttm_abs(column: str):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income"],
            lambda d: (
                _ttm(d["income"][column].astype(float).abs())
                if column in d["income"].columns
                else None
            ),
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_single_ttm_choose(columns: list[str]):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        def _extract(d):
            for col in columns:
                if col in d["income"].columns:
                    return _ttm(d["income"][col].astype(float))
            return None

        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income"],
            _extract,
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_ttm_diff(plus_col: str, minus_col: str):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        def _extract(d):
            inc = d["income"]
            if plus_col not in inc.columns or minus_col not in inc.columns:
                return None
            return _ttm(inc[plus_col].astype(float) - inc[minus_col].astype(float))

        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income"],
            _extract,
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_cashflow_ttm(column: str):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["cashflow"],
            lambda d: (
                _ttm(d["cashflow"][column].astype(float))
                if column in d["cashflow"].columns
                else None
            ),
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_single_value(column: str):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income"],
            lambda d: (
                d["income"][column].astype(float)
                if column in d["income"].columns
                else None
            ),
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_balance_value(column: str):
    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["balance"],
            lambda d: (
                d["balance"][column].astype(float)
                if column in d["balance"].columns
                else None
            ),
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_per_share_ttm(value_columns: list[str]):
    """Factory: income col → _ttm → ÷ total_shares (needs income+balance)."""

    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        def _extract(d):
            inc, bal = d["income"], d["balance"]
            for col in value_columns:
                if col in inc.columns:
                    v = _ttm(inc[col].astype(float))
                    ts = _get_total_shares(inc, bal)
                    if ts is None:
                        return None
                    common = v.index.intersection(ts.index)
                    if len(common) == 0:
                        return None
                    return safe_divide(v.loc[common], ts.loc[common])
            return None

        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income", "balance"],
            _extract,
            end_date,
            kwargs.get("count"),
        )

    return _batch


def _batch_cashflow_per_share_ttm(cashflow_columns: list[list[str]]):
    """Factory: cashflow col (with fallbacks) → _ttm → ÷ total_shares."""

    def _batch(self, symbols, end_date=None, serial=False, **kwargs):
        def _extract(d):
            cf = d["cashflow"]
            v = None
            for cols in cashflow_columns:
                for col in cols:
                    if col in cf.columns:
                        v = cf[col].astype(float)
                        break
                if v is not None:
                    break
            if v is None:
                return None
            v_ttm = _ttm(v)
            ts = _get_total_shares(
                d.get("income", pd.DataFrame()), d.get("balance", pd.DataFrame())
            )
            if ts is None:
                return None
            common = v_ttm.index.intersection(ts.index)
            if len(common) == 0:
                return None
            return safe_divide(v_ttm.loc[common], ts.loc[common])

        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["cashflow", "income", "balance"],
            _extract,
            end_date,
            kwargs.get("count"),
        )

    return _batch


_FIN_INCOME_EN_COLS = {
    "total_revenue",
    "operating_revenue",
    "operating_profit",
    "net_profit",
    "total_profit",
    "operating_cost",
    "total_operating_cost",
    "sale_expense",
    "admin_expense",
    "financial_expense",
    "research_expense",
    "interest_expense",
    "asset_impairment_loss",
    "income_tax_expense",
    "eps",
    "adjusted_net_profit",
    "net_profit_parent",
    "minority_interest",
    "interest_income",
    "non_operating_income",
    "non_operating_expense",
    "diluted_eps",
    "fair_value_change_income",
    "invest_income",
    "operate_net_income",
    "total_shares",
    "net_interest_expense",
}

_FIN_BALANCE_EN_COLS = {
    "total_assets",
    "total_liabilities",
    "total_equity",
    "current_assets",
    "current_liabilities",
    "inventory",
    "accounts_receivable",
    "accounts_payable",
    "long_term_debt",
    "fixed_assets",
    "cash_equivalents",
    "notes_payable",
    "notes_receivable",
    "advance_receipts",
    "contract_liability",
    "non_current_liabilities",
    "non_current_assets",
    "prepayments",
    "bonds_payable",
    "equity_parent",
    "capital_reserve",
    "surplus_reserve",
    "undistributed_profit",
    "total_shares",
    "short_term_loan",
    "construction_in_progress",
    "intangible_assets",
    "other_equity_instruments",
    "total_current_assets",
    "total_non_current_assets",
    "total_current_liabilities",
    "total_non_current_liabilities",
}


def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    """标准化利润表字段。"""
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_income_cache.get(key)
    if cached is not None:
        return cached
    df = df.copy()
    field_map = {
        "净利润": "net_profit",
        "归属于母公司股东的净利润": "net_profit_parent",
        "归母净利润": "net_profit_parent",
        "营业总收入": "total_revenue",
        "营业收入": "operating_revenue",
        "利润总额": "total_profit",
        "营业利润": "operating_profit",
        "营业成本": "operating_cost",
        "营业总成本": "total_operating_cost",
        "销售费用": "sale_expense",
        "管理费用": "admin_expense",
        "财务费用": "financial_expense",
        "研发费用": "research_expense",
        "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense",
        "利息支出": "interest_expense",
        "每股收益": "eps",
        "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "营业外收入": "non_operating_income",
        "营业外支出": "non_operating_expense",
        "利息净支出": "net_interest_expense",
        "少数股东损益": "minority_interest",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(
                    mapped
                )  # prefer English data, fill gaps from Chinese
            else:
                df[new] = mapped
    for col in _FIN_INCOME_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(
            set(field_map.values())
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Fill NaN for expense fields (they're often 0, not truly missing)
    for col in [
        "interest_expense",
        "income_tax_expense",
        "sale_expense",
        "admin_expense",
        "financial_expense",
        "non_operating_income",
        "non_operating_expense",
        "asset_impairment_loss",
        "fair_value_change_income",
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    result = df.sort_index()
    _norm_income_cache[key] = result
    return result


def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    """标准化资产负债表字段。"""
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_balance_cache.get(key)
    if cached is not None:
        return cached
    df = df.copy()
    field_map = {
        "资产总计": "total_assets",
        "负债合计": "total_liabilities",
        "股东权益": "total_equity",
        "股东权益合计": "total_equity",
        "所有者权益合计": "total_equity",
        "归属于母公司股东权益合计": "equity_parent",
        "归属于母公司股东的权益": "equity_parent",
        "流动资产合计": "current_assets",
        "流动资产": "current_assets",
        "流动负债合计": "current_liabilities",
        "流动负债": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable",
        "应付账款": "accounts_payable",
        "应收票据": "notes_receivable",
        "应付票据": "notes_payable",
        "预收账款": "advance_receipts",
        "合同负债": "contract_liability",
        "非流动负债合计": "non_current_liabilities",
        "非流动负债": "non_current_liabilities",
        "非流动资产合计": "non_current_assets",
        "预付账款": "prepayments",
        "预付款项": "prepayments",
        "长期借款": "long_term_debt",
        "应付债券": "bonds_payable",
        "货币资金": "cash_equivalents",
        "固定资产": "fixed_assets",
        "总股本": "total_shares",
        "资本公积金": "capital_reserve",
        "盈余公积金": "surplus_reserve",
        "未分配利润": "undistributed_profit",
        "应付职工薪酬": "employee_payable",
        "应交税费": "tax_payable",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    for col in _FIN_BALANCE_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(
            set(field_map.values())
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    result = df.sort_index()
    _norm_balance_cache[key] = result
    return result


_FIN_CASHFLOW_MAP = {
    "operating_cf": "operating_cash_flow",
    "investing_cf": "invest_cash_flow",
    "financing_cf": "financing_cash_flow",
    "net_increase_cash": "net_increase_cash",
    "goods_service_cash": "goods_sale_cash",
    "employee_cash": "employee_cash",
    "tax_cash": "tax_cash",
}
_FIN_CASHFLOW_EN_COLS = set(_FIN_CASHFLOW_MAP.keys())


def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    """标准化现金流量表字段。"""
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_cashflow_cache.get(key)
    if cached is not None:
        return cached
    df = df.copy()
    field_map = {
        "经营活动产生的现金流量净额": "operating_cash_flow",
        "销售商品、提供劳务收到的现金": "goods_sale_cash",
        "支付给职工以及为职工支付的现金": "employee_cash",
        "支付的各项税费": "tax_cash",
        "投资活动产生的现金流量净额": "invest_cash_flow",
        "筹资活动产生的现金流量净额": "financing_cash_flow",
        "现金及现金等价物净增加额": "net_increase_cash",
    }
    for old, new in field_map.items():
        if old in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")
    for en_col, norm_col in _FIN_CASHFLOW_MAP.items():
        if en_col in df.columns and norm_col not in df.columns:
            df[norm_col] = pd.to_numeric(df[en_col], errors="coerce")
    result = df.sort_index()
    _norm_cashflow_cache[key] = result
    return result


def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> pd.Series | None:
    """Get total shares from income or balance sheet."""
    col = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    col = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    return None


def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """Calculate year-over-year growth rate for quarterly data."""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return safe_divide(series - series.shift(4), series.shift(4).abs())


@FactorRegistry.register("OperateNetIncome", aliases=["经营活动净收益"])
class OperateNetIncomeFactor(FinancialCubePassthroughFactor):
    _financial_field = "income_operate_net_income"
    name = "OperateNetIncome"
    category = "financial"
    description = "经营活动净收益"
    detail = (
        "数据来源：利润表 (income)，字段 operate_net_income / 经营活动净收益\n"
        "构造/计算方法：\n1. 经营活动净收益 = 利润表直接取值（单季值）\n2. 该指标为直接引用字段，非计算得出\n"
        "经济含义：反映企业主营业务经营活动产生的净收益，区别于包含非经常性项目的净利润\n"
        "符号处理/解读：正值表示经营活动盈利，负值表示经营活动亏损\n"
        "缺失处理：字段不存在时返回空序列\n"
        "使用场景/局限：用于分析核心业务盈利能力，需结合扣非净利润综合判断"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        oni = _get_col(income, ["operate_net_income", "经营活动净收益"])
        if oni is None:
            return pd.Series(dtype=float)

        series = oni

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("PEG", aliases=["市盈率相对盈利增长比率"])
class PEGFactor(FactorBase):
    name = "PEG"
    category = "financial"
    description = "市盈率相对盈利增长比率 = PE / (归母公司净利润TTM增长率 * 100)"
    detail = (
        "数据来源：估值表 (pe_ratio)、归母净利润TTM因子 (np_parent_company_owners_ttm)\n"
        "构造/计算方法：\n1. PEG = PE / (归母净利润TTM同比增长率 × 100)\n2. 归母净利润TTM同比增长率 = (本期归母净利润TTM / 4季度前归母净利润TTM) - 1\n3. 当PE>0且增长率>0时直接计算，否则用替代参数（增长率取绝对值）\n"
        "经济含义：市盈率相对盈利增长比率，衡量估值与成长性的匹配程度，PEG<1通常表示低估\n"
        "符号处理/解读：PEG越低说明成长性相对估值越便宜；PE或增长率为负时结果可能失真\n"
        "缺失处理：PE或归母净利润TTM缺失时返回空序列\n"
        "使用场景/局限：适用于净利润持续增长的公司，不适用于亏损或周期性强且波动大的公司"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty or "pe_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pe = valuation["pe_ratio"].astype(float)

        np_parent_ttm_factor = FactorRegistry.get("np_parent_company_owners_ttm")
        if np_parent_ttm_factor is None:
            return pd.Series(dtype=float)

        np_parent_ttm = np_parent_ttm_factor.compute(
            symbol, end_date=end_date, **kwargs
        )
        if np_parent_ttm.empty:
            return pd.Series(dtype=float)

        np_growth = safe_divide(np_parent_ttm, np_parent_ttm.shift(4)) - 1

        common_idx = pe.index.intersection(np_growth.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        pe_aligned = pe.loc[common_idx]
        growth_aligned = np_growth.loc[common_idx]

        series = pd.Series(dtype=float, index=common_idx)
        valid = (pe_aligned > 0) & (growth_aligned > 0)
        series[valid] = safe_divide(pe_aligned[valid], growth_aligned[valid] * 100)
        invalid = ~valid
        if invalid.any():
            safe_growth = growth_aligned.replace(0, 0.001).abs()
            safe_growth = safe_growth.where(growth_aligned > 0, 0.001)
            series[invalid] = safe_divide(
                pe_aligned[invalid], safe_growth[invalid] * 100
            )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


# ============================================================================
# 每股因子扩展
# ============================================================================


@FactorRegistry.register(
    "account_receivable_turnover",
    aliases=["account_receivable_turnover", "应收账款周转率"],
)
class AccountReceivableTurnoverFactor(Factor):
    name = "account_receivable_turnover"
    category = "financial"
    description = "应收账款周转率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_total_revenue", "quarterly"), "bal": ("financial", "accounts_receivable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)



@FactorRegistry.register(
    "accounts_payable_turnover_days",
    aliases=["accounts_payable_turnover_days", "应付账款周转天数"],
)
class AccountsPayableTurnoverDaysFactor(Factor):
    name = "accounts_payable_turnover_days"
    category = "financial"
    description = "应付账款周转天数"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_operating_cost", "quarterly"), "bal": ("financial", "accounts_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"])
        return np.asarray(np.where(np.isfinite(r) & (r != 0), 360/r, np.nan), dtype=np.float32)



@FactorRegistry.register("adjusted_profit", aliases=["adjusted_profit", "扣非净利润"])
class AdjustedProfitFactor(FinancialCubePassthroughFactor):
    _financial_field = "income_adjusted_net_profit"
    name = "adjusted_profit"
    category = "financial"
    description = "扣非净利润（扣除非经常性损益后的净利润）"
    detail = (
        "数据来源：利润表 (income)，字段 adjusted_net_profit / 扣除非经常性损益后的净利润\n"
        "构造/计算方法：\n1. 扣非净利润 = 直接取自利润表该字段\n2. 若不存在则取普通净利润并返回NaN\n"
        "经济含义：反映企业核心经营业务的净利润，排除资产处置、政府补贴等一次性损益干扰\n"
        "符号处理/解读：正值表示核心业务盈利，负值表示核心业务亏损\n"
        "缺失处理：扣非净利润字段不存在时返回普通净利润对应NaN，并记录警告\n"
        "使用场景/局限：用于评估企业可持续盈利能力，是利润质量分析的核心指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        adjusted = _get_col(
            income,
            [
                "adjusted_net_profit",
                "扣除非经常性损益后的净利润",
                "deducted_net_profit",
                "扣非净利润",
                "净利润(扣除非经常性损益)",
            ],
        )

        if adjusted is None:
            logger.warning(
                "adjusted_profit: 扣非净利润数据缺失，返回NaN。symbol=%s", symbol
            )
            net_profit = _get_col(income, ["net_profit", "净利润"])
            if net_profit is None:
                return pd.Series(dtype=float)
            return pd.Series(np.nan, index=net_profit.index)

        if end_date:
            adjusted = adjusted[adjusted.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            adjusted = adjusted.tail(count)

        return adjusted


@FactorRegistry.register(
    "adjusted_profit_per_share", aliases=["adjusted_profit_per_share", "每股扣非净利润"]
)
class AdjustedProfitPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):
    _primary_field = "income_adjusted_net_profit"
    _fallback_field = "income_net_profit"
    name = "adjusted_profit_per_share"
    category = "financial"
    description = "每股扣非净利润 = 扣非净利润 / 总股本"
    detail = (
        "数据来源：利润表 (income: 扣非净利润)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股扣非净利润 = 扣非净利润 / 总股本\n2. 若扣非净利润缺失，则使用净利润代替\n"
        "经济含义：每股扣除非经常性损益后的净利润，衡量每股核心盈利能力\n"
        "符号处理/解读：正值表示每股核心盈利为正\n"
        "缺失处理：财务数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估核心盈利能力，消除股本变动影响"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        adjusted = _get_col(
            income_df,
            [
                "扣除非经常性损益后的净利润",
                "deducted_net_profit",
                "扣非净利润",
                "净利润(扣除非经常性损益)",
            ],
        )
        if adjusted is None:
            adjusted = _get_col(income_df, ["net_profit", "净利润"])

        total_shares = _get_total_shares(income_df, balance_df)

        if adjusted is None or total_shares is None:
            return pd.Series(dtype=float)

        common_idx = adjusted.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(adjusted.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "administration_expense_ttm",
    aliases=["administration_expense_ttm", "管理费用TTM"],
)
class AdministrationExpenseTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "admin_expense"
    name = "administration_expense_ttm"
    category = "financial"
    description = "管理费用TTM = 最近4个季度管理费用之和"
    detail = (
        "数据来源：利润表 (income: admin_expense)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM管理费用 = Q1管理费用 + Q2管理费用 + Q3管理费用 + Q4管理费用\n2. 通过calc_ttm去累计逻辑实现滚动12个月求和\n"
        "经济含义：滚动12个月管理费用总额，反映企业管理性支出规模\n"
        "符号处理/解读：正值表示费用支出；金额过高可能侵蚀利润\n"
        "缺失处理：管理费用字段不存在时返回空序列\n"
        "使用场景/局限：用于费用控制和期间费用率分析，需结合营收规模判断合理性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "admin_expense" not in income.columns:
            return pd.Series(dtype=float)

        expense = income["admin_expense"].astype(float)
        result = _ttm(expense)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm("admin_expense")


@FactorRegistry.register(
    "asset_impairment_loss_ttm",
    aliases=["asset_impairment_loss_ttm", "资产减值损失TTM"],
)
class AssetImpairmentLossTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "asset_impairment_loss"
    _ttm_abs = True
    name = "asset_impairment_loss_ttm"
    category = "financial"
    description = "资产减值损失TTM = 最近4个季度资产减值损失之和"
    detail = (
        "数据来源：利润表 (income: asset_impairment_loss)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. |资产减值损失| = 资产减值损失取绝对值\n2. TTM资产减值损失 = Σ(最近4个季度|资产减值损失|)\n注：原始数据正负号不统一，统一取绝对值\n"
        "经济含义：滚动12个月资产减值损失总额，反映企业资产质量变化\n"
        "符号处理/解读：绝对值越大说明资产减值越多，资产质量可能恶化。原始数据正负号不统一，统一取绝对值\n"
        "缺失处理：资产减值损失字段不存在时返回空序列\n"
        "使用场景/局限：用于分析企业资产质量变化趋势，警惕巨额减值风险"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "asset_impairment_loss" not in income.columns:
            return pd.Series(dtype=float)

        loss = income["asset_impairment_loss"].astype(float)
        # 商业源 asset_impairment_loss 为正，我提供的数据为负
        # 取绝对值对齐
        loss = loss.abs()
        result = _ttm(loss)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm_abs("asset_impairment_loss")


@FactorRegistry.register("capital_reserve_fund_per_share", aliases=["每股资本公积金"])
class CapitalReserveFundPerShareFactor(FinancialCubePassthroughPerShareFactor):
    _financial_field = "capital_reserve_fund"
    name = "capital_reserve_fund_per_share"
    category = "financial"
    description = "每股资本公积金 = 资本公积金 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: capital_reserve/capital_reserve_fund/资本公积金/资本公积)、利润表或资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股资本公积金 = 资本公积金 / 总股本\n"
        "经济含义：每股资本公积金，反映股本溢价、接受捐赠等形成的资本积累\n"
        "符号处理/解读：值越高资本公积越充裕，企业转增股本潜力越大\n"
        "缺失处理：资本公积金或总股本数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业股本扩张（转增股本）潜力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        capital_reserve = _get_col(
            balance,
            ["capital_reserve", "capital_reserve_fund", "资本公积金", "资本公积"],
        )
        if capital_reserve is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = capital_reserve.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            capital_reserve.loc[common_idx], total_shares.loc[common_idx]
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "cash_and_equivalents_per_share", aliases=["每股现金及现金等价物余额"]
)
class CashAndEquivalentsPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):
    _primary_field = "cash_equivalents"
    _fallback_field = "monetary_fund"
    name = "cash_and_equivalents_per_share"
    category = "financial"
    description = "每股现金及现金等价物余额 = 期末现金及现金等价物余额 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: cash_equivalents/cash_and_equivalents/货币资金)\n"
        "构造/计算方法：\n1. 每股现金及现金等价物 = 期末现金及现金等价物余额 / 总股本\n2. 优先取cash_equivalents字段，回退到货币资金\n"
        "经济含义：每股持有的现金及现金等价物\n"
        "符号处理/解读：值越高每股现金储备越充足，安全边际越大\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业现金充裕度和短期偿债能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        cash = _get_col(
            balance,
            ["cash_equivalents", "cash_and_equivalents", "期末现金及现金等价物余额"],
        )
        if cash is None:
            cash = _get_col(balance, ["cash_equivalents", "monetary_fund", "货币资金"])
        if cash is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = cash.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(cash.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("cash_flow_to_price_ratio", aliases=["现金流市值比"])
class CashFlowToPriceRatioFactor(FactorBase):
    name = "cash_flow_to_price_ratio"
    category = "financial"
    description = "现金流市值比 = 1 / pcf_ratio(ttm)"
    detail = (
        "数据来源：估值表 (valuation: pcf_ratio)\n"
        "构造/计算方法：\n1. 现金流市值比 = 1 / 市现率(PCF, TTM)\n2. 即 现金流市值比 = 经营活动现金流(TTM) / 总市值\n"
        "经济含义：单位市值对应的现金流，即现金流收益率（earnings yield的现金流版本）\n"
        "符号处理/解读：值越高说明现金流相对市价越充裕，估值越有吸引力\n"
        "缺失处理：PCF数据缺失时返回空序列\n"
        "使用场景/局限：用于现金流角度估值，比PE更难被操纵，但PCF数据可得性可能有限"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty:
            return pd.Series(dtype=float)

        if "pcf_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        pcf = valuation["pcf_ratio"].astype(float)
        series = safe_divide(1.0, pcf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("cashflow_per_share_ttm", aliases=["每股现金流量净额"])
class CashflowPerShareTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):
    _field_primary = "cf_net_increase_cash"
    _field_fallback = "cf_operating_cash_flow"
    name = "cashflow_per_share_ttm"
    category = "financial"
    description = "每股现金流量净额 = 现金流量净额(TTM) / 总股本"
    detail = (
        "数据来源：现金流量表 (cashflow: net_increase_cash/operating_cash_flow)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM现金流量净额 = Σ(最近4个季度现金流量净额)\n2. 每股现金流量净额 = TTM现金流量净额 / 总股本\n3. 优先取净增加额(net_increase_cash)，回退到经营活动现金流(operating_cash_flow)\n"
        "经济含义：每股现金流量净额（TTM），衡量每股的现金创造能力\n"
        "符号处理/解读：正值表示每股现金净流入\n"
        "缺失处理：现金流或总股本数据缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估现金流水平，结合经营现金流更准确"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if cashflow.empty:
            return pd.Series(dtype=float)

        net_cashflow = _get_col(
            cashflow, ["net_increase_cash", "现金及现金等价物净增加额", "现金流量净额"]
        )
        if net_cashflow is None:
            net_cashflow = _get_col(
                cashflow,
                [
                    "operating_cash_flow",
                    "net_operate_cash_flow",
                    "经营活动产生的现金流量净额",
                    "经营活动现金流量净额",
                ],
            )
        if net_cashflow is None:
            return pd.Series(dtype=float)

        net_cashflow_ttm = _ttm(net_cashflow)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = net_cashflow_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            net_cashflow_ttm.loc[common_idx], total_shares.loc[common_idx]
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_cashflow_per_share_ttm(
        [["net_increase_cash"], ["operating_cash_flow"]]
    )


@FactorRegistry.register(
    "ebit",
    aliases=["ebit", "EBIT", "息税前利润"],
)
class EBITFactor(Factor):
    name = "ebit"
    category = "financial"
    description = "EBIT = 净利润 + 所得税 + 利息"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit", "quarterly"), "tax": ("financial", "income_income_tax_expense", "quarterly"), "int": ("financial", "income_interest_expense", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        np_val = np.asarray(ctx["np"], dtype=np.float64)
        if np.isnan(np_val).all(): return np.full_like(np_val, np.nan, dtype=np.float32)
        return np.asarray(np_val + np.nan_to_num(np.asarray(ctx["tax"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["int"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register(
    "ebitda",
    aliases=["ebitda", "EBITDA", "息税折旧摊销前利润"],
)
class EBITDAFactor(Factor):
    name = "ebitda"
    category = "financial"
    description = "EBITDA = EBIT + 折旧 + 摊销"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit", "quarterly"), "tax": ("financial", "income_income_tax_expense", "quarterly"), "int": ("financial", "income_interest_expense", "quarterly"), "dep": ("financial", "income_depreciation", "quarterly"), "amor": ("financial", "income_amortization", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        np_val = np.asarray(ctx["np"], dtype=np.float64)
        if np.isnan(np_val).all(): return np.full_like(np_val, np.nan, dtype=np.float32)
        return np.asarray(np_val + np.nan_to_num(np.asarray(ctx["tax"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["int"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["dep"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["amor"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register("eps", aliases=["EPS", "每股收益"])
class EPSFactor(FactorBase):
    name = "eps"
    category = "financial"
    description = "每股收益（净利润 / 总股本）"
    detail = (
        "数据来源：财务指标表 (finance_indicators: eps)，回退到利润表 (income: eps/basic_eps/每股收益)，再回退到净利润/总股本计算\n"
        "构造/计算方法：\n1. EPS = 基本每股收益 = 净利润 / 总股本\n2. 优先取财务指标表eps字段\n3. 其次取利润表eps/basic_eps字段\n4. 最后手动计算：EPS = 净利润 / 总股本\n"
        "经济含义：每股净利润（基本每股收益）\n"
        "符号处理/解读：正值表示每股盈利，负值表示每股亏损\n"
        "缺失处理：三级数据源依次回退，全部缺失时返回空序列\n"
        "使用场景/局限：核心估值指标，用于计算市盈率(PE)，是投资者最关注的盈利指标之一"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "eps" in indicators.columns:
            series = indicators["eps"].astype(float)
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        eps_col = _get_col(income, ["eps", "basic_eps", "每股收益"])
        if eps_col is not None:
            series = eps_col
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        net_profit = _get_col(income, ["net_profit", "净利润"])
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        total_shares = _get_total_shares(income, balance)

        if net_profit is None or total_shares is None:
            return pd.Series(dtype=float)

        series = safe_divide(net_profit, total_shares)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("eps_ttm", aliases=["每股收益TTM"])
class EPSTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):
    _field_primary = "income_net_profit_parent"
    _field_fallback = "income_net_profit"
    name = "eps_ttm"
    category = "financial"
    description = "每股收益TTM = 过去12个月归母净利润(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: net_profit_parent/net_profit)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM归母净利润 = Σ(最近4个季度归母净利润)\n2. EPS_TTM = TTM归母净利润 / 总股本\n3. 优先取归母净利润(net_profit_parent)，回退到净利润(net_profit)\n"
        "经济含义：滚动12个月每股收益，消除季节性因素\n"
        "符号处理/解读：正值表示过去12个月每股盈利\n"
        "缺失处理：利润数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于计算TTM市盈率(PE TTM)，比单季EPS更稳定"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(
            income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
        )
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])
        if np_parent is None:
            return pd.Series(dtype=float)

        np_parent_ttm = _ttm(np_parent)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = np_parent_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            np_parent_ttm.loc[common_idx], total_shares.loc[common_idx]
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_per_share_ttm(["net_profit_parent", "net_profit"])


@FactorRegistry.register("financial_assets", aliases=["金融资产"])
class FinancialAssetsFactor(Factor):
    name = "financial_assets"
    category = "financial"
    description = "金融资产"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"c1": ("financial", "cash_equivalents", "quarterly"), "c2": ("financial", "trading_financial_assets", "quarterly"), "c3": ("financial", "notes_receivable", "quarterly"), "c4": ("financial", "interest_receivable", "quarterly"), "c5": ("financial", "dividends_receivable", "quarterly"), "c6": ("financial", "available_for_sale_financial_assets", "quarterly"), "c7": ("financial", "held_to_maturity_investments", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        comp = [np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("c1","c2","c3","c4","c5","c6","c7") if not np.isnan(np.asarray(ctx[k], dtype=np.float64)).all()]
        if not comp: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = comp[0]
        for c in comp[1:]: r += c
        return np.asarray(r, dtype=np.float32)



@FactorRegistry.register(
    "financial_expense_ttm",
    aliases=["financial_expense_ttm", "财务费用TTM"],
)
class FinancialExpenseTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "financial_expense"
    name = "financial_expense_ttm"
    category = "financial"
    description = "财务费用TTM = 最近4个季度财务费用之和"
    detail = (
        "数据来源：利润表 (income: financial_expense)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM财务费用 = Σ(最近4个季度财务费用)\n"
        "经济含义：滚动12个月财务费用总额，反映企业融资成本\n"
        "符号处理/解读：正值表示净融资成本支出；负值表示利息收入大于支出（如现金充裕企业）\n"
        "缺失处理：财务费用字段不存在时返回空序列\n"
        "使用场景/局限：用于分析企业融资成本和财务杠杆负担"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "financial_expense" not in income.columns:
            return pd.Series(dtype=float)

        expense = income["financial_expense"].astype(float)
        result = _ttm(expense)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm("financial_expense")


@FactorRegistry.register("financial_liability", aliases=["金融负债"])
class FinancialLiabilityFactor(Factor):
    name = "financial_liability"
    category = "financial"
    description = "金融负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cl": ("financial", "current_liabilities", "quarterly"), "ltd": ("financial", "long_term_debt", "quarterly"), "bp": ("financial", "bonds_payable", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly"), "tp": ("financial", "tax_payable", "quarterly"), "op": ("financial", "other_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        if np.isnan(cl).all(): return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ifc = sum(np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("ap","tp","op"))
        return np.asarray(cl + np.nan_to_num(np.asarray(ctx["ltd"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["bp"], dtype=np.float64)) - ifc, dtype=np.float32)



@FactorRegistry.register(
    "financing_cash_growth_rate", aliases=["筹资活动现金流量净额增长率"]
)
class FinancingCashGrowthRateFactor(Factor):
    name = "financing_cash_growth_rate"
    category = "financial"
    description = "筹资现金流TTM增长率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "cf_financing_cash_flow", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)



@FactorRegistry.register(
    "goods_sale_and_service_render_cash_ttm",
    aliases=["goods_sale_and_service_render_cash_ttm", "销售商品提供劳务收到的现金TTM"],
)
class GoodsSaleCashTTMFactor(FinancialCashflowCubeTTM):
    _cf_suffix = "goods_sale_cash"
    name = "goods_sale_and_service_render_cash_ttm"
    category = "financial"
    description = (
        "销售商品提供劳务收到的现金TTM = 最近4个季度销售商品提供劳务收到的现金之和"
    )
    detail = (
        "数据来源：现金流量表 (cashflow: goods_sale_cash)，经_normalize_cashflow标准化\n"
        "构造/计算方法：\n1. TTM销售商品提供劳务收到的现金 = Σ(最近4个季度销售商品提供劳务收到的现金)\n"
        "经济含义：滚动12个月销售商品收到的现金总额，反映企业现金收入规模\n"
        "符号处理/解读：正值表示现金流入，值越高销售回款能力越强\n"
        "缺失处理：字段不存在时返回空序列\n"
        "使用场景/局限：用于分析销售现金回收情况，与营业收入对比可评估收入现金含量"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)

        if cashflow.empty or "goods_sale_cash" not in cashflow.columns:
            return pd.Series(dtype=float)

        cash = cashflow["goods_sale_cash"].astype(float)
        result = _ttm(cash)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_cashflow_ttm("goods_sale_cash")


@FactorRegistry.register(
    "gross_income_ratio",
    aliases=["毛利率"],
)
class GrossIncomeRatioFactor(Factor):
    name = "gross_income_ratio"
    category = "financial"
    description = "毛利率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"rev": ("financial", "income_operating_revenue", "quarterly"), "cost": ("financial", "income_operating_cost", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        rev = np.asarray(ctx["rev"], dtype=np.float64)
        cost = np.asarray(ctx["cost"], dtype=np.float64)
        return np.asarray(np.where(rev != 0, (rev - cost) / rev, np.nan), dtype=np.float32)



@FactorRegistry.register(
    "gross_profit_margin_pct", aliases=["gross_profit_margin_pct", "毛利率%"]
)
class GrossProfitMarginPctFactor(FactorBase):
    name = "gross_profit_margin_pct"
    category = "financial"
    description = "销售毛利率%（(营业收入 - 营业成本) / 营业收入 * 100）"
    detail = (
        "数据来源：财务指标表 (gross_profit_margin)，回退到利润表手动计算\n"
        "构造/计算方法：\n1. 毛利率 = (营业收入 - 营业成本) / 营业收入\n2. 毛利率% = 毛利率 × 100\n3. 优先取财务指标表gross_profit_margin字段，回退手动计算\n"
        "经济含义：毛利率的百分比表示\n"
        "符号处理/解读：值越高产品盈利能力越强；负值表示成本倒挂\n"
        "缺失处理：优先取财务指标，不可用时回退利润表计算\n"
        "使用场景/局限：毛利率分析是盈利能力分析的核心"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "gross_profit_margin" in indicators.columns:
            series = (
                pd.to_numeric(indicators["gross_profit_margin"], errors="coerce") * 100
            )
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        cost = _get_col(income, ["operating_cost", "营业成本"])

        if revenue is None or cost is None:
            return pd.Series(dtype=float)

        series = safe_divide(revenue - cost, revenue) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("gross_profit_ttm", aliases=["毛利TTM"])
class GrossProfitTTMFactor(Factor):
    name = "gross_profit_ttm"
    category = "financial"
    description = "毛利TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"rev": ("financial", "income_operating_revenue", "quarterly"), "cost": ("financial", "income_operating_cost", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_aligned_to_panel(dn, sy, np.asarray(ctx["rev"], dtype=np.float64) - np.asarray(ctx["cost"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register(
    "inc_net_profit_yoy", aliases=["inc_net_profit_year_on_year", "净利润同比增长%"]
)
class IncNetProfitYOYFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_net_profit"
    name = "inc_net_profit_yoy"
    category = "financial"
    description = (
        "净利润同比增长%（(本期净利润 - 去年同期净利润) / |去年同期净利润| * 100）"
    )
    detail = (
        "数据来源：利润表 (income: net_profit/净利润)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期净利润 - 去年同期净利润) / |去年同期净利润| × 100%\n2. 实现方式：(net_profit - net_profit.shift(4)) / |net_profit.shift(4)| × 100\n"
        "经济含义：净利润同比增长率（百分比）\n"
        "符号处理/解读：正值表示同比增长，负值表示同比下降；分母取绝对值确保正负方向正确\n"
        "缺失处理：净利润数据不足4个季度时返回空序列\n"
        "使用场景/局限：核心成长性指标，用于分析企业盈利增长趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(net_profit) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "inc_op_profit_yoy",
    aliases=["inc_operation_profit_year_on_year", "营业利润同比增长%"],
)
class IncOpProfitYOYFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_operating_profit"
    name = "inc_op_profit_yoy"
    category = "financial"
    description = "营业利润同比增长%"
    detail = (
        "数据来源：利润表 (income: operating_profit/营业利润)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期营业利润 - 去年同期营业利润) / |去年同期营业利润| × 100%\n2. 实现方式：(operating_profit - operating_profit.shift(4)) / |operating_profit.shift(4)| × 100\n"
        "经济含义：营业利润同比增长率（百分比）\n"
        "符号处理/解读：正值表示同比增长，负值表示同比下降\n"
        "缺失处理：营业利润数据不足时返回空序列\n"
        "使用场景/局限：用于分析主营业务盈利增长趋势，比净利润增长更聚焦核心业务"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(op_profit) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("inc_return", aliases=["inc_return", "ROE变化"])
class IncReturnFactor(Factor):
    name = "inc_return"
    category = "financial"
    description = "ROE变化 = 当期ROE - 去年同期ROE"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit_parent", "quarterly"), "eq": ("financial", "equity_parent", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.asarray(ctx["np"], dtype=np.float64) / np.asarray(ctx["eq"], dtype=np.float64), dtype=np.float32)



@FactorRegistry.register(
    "inc_revenue_yoy", aliases=["inc_revenue_year_on_year", "营收同比增长%"]
)
class IncRevenueYOYFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_operating_revenue"
    name = "inc_revenue_yoy"
    category = "financial"
    description = (
        "营业收入同比增长%（(本期营收 - 去年同期营收) / |去年同期营收| * 100）"
    )
    detail = (
        "数据来源：利润表 (income: operating_revenue/营业收入)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期营业收入 - 去年同期营业收入) / |去年同期营业收入| × 100%\n2. 实现方式：(revenue - revenue.shift(4)) / |revenue.shift(4)| × 100\n"
        "经济含义：营业收入同比增长率（百分比）\n"
        "符号处理/解读：正值表示营收增长，负值表示营收下降\n"
        "缺失处理：营收数据不足时返回空序列\n"
        "使用场景/局限：核心成长性指标，衡量企业市场扩张速度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(revenue) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "inc_total_revenue_yoy", aliases=["inc_total_revenue_year_on_year"]
)
class IncTotalRevenueYOYFactor(FinancialIncomeCubeYoYGrowthDualFallback):
    _growth_suffix_primary = "total_revenue"
    _growth_suffix_fallback = "operating_revenue"
    name = "inc_total_revenue_yoy"
    category = "financial"
    description = "营业总收入同比增长%"
    detail = (
        "数据来源：利润表 (income: total_revenue/营业总收入)\n"
        "构造/计算方法：\n1. YoY增长率 = (本期营业总收入 - 去年同期营业总收入) / |去年同期营业总收入| × 100%\n2. 实现方式：(total_revenue - total_revenue.shift(4)) / |total_revenue.shift(4)| × 100\n"
        "经济含义：营业总收入同比增长率（百分比），包含主营业务和其他业务收入\n"
        "符号处理/解读：正值表示总营收增长，负值表示下降\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：用于分析企业整体收入增长趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        total_revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if total_revenue is None:
            total_revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if total_revenue is None:
            return pd.Series(dtype=float)

        series = _calc_yoy_growth(total_revenue) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])
class InterestCarryCurrentLiabilityFactor(Factor):
    name = "interest_carry_current_liability"
    category = "financial"
    description = "带息流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cl": ("financial", "current_liabilities", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly"), "tp": ("financial", "tax_payable", "quarterly"), "op": ("financial", "other_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        if np.isnan(cl).all(): return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cl - sum(np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("ap","tp","op")), dtype=np.float32)



@FactorRegistry.register("interest_free_current_liability", aliases=["无息流动负债"])
class InterestFreeCurrentLiabilityFactor(Factor):
    name = "interest_free_current_liability"
    category = "financial"
    description = "无息流动负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "notes_payable", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly"), "tp": ("financial", "tax_payable", "quarterly"), "op": ("financial", "other_payable", "quarterly"), "ocl": ("financial", "other_current_liability", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        r = np.zeros(len(ctx.group_labels), dtype=np.float64)
        for k in ("np","ap","tp","op","ocl"): r += np.nan_to_num(np.asarray(ctx[k], dtype=np.float64))
        return np.asarray(r, dtype=np.float32)



@FactorRegistry.register(
    "inventory_turnover",
    aliases=["inventory_turnover", "存货周转率"],
)
class InventoryTurnoverFactor(Factor):
    name = "inventory_turnover"
    category = "financial"
    description = "存货周转率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_operating_cost", "quarterly"), "bal": ("financial", "inventory", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)



@FactorRegistry.register(
    "inventory_turnover_days_q",
    aliases=["inventory_turnover_days_q", "存货周转天数"],
)
class InventoryTurnoverDaysFactor(Factor):
    name = "inventory_turnover_days_q"
    category = "financial"
    description = "存货周转天数"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_operating_cost", "quarterly"), "bal": ("financial", "inventory", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        r = cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"])
        return np.asarray(np.where(np.isfinite(r) & (r != 0), 365/r, np.nan), dtype=np.float32)



@FactorRegistry.register("net_asset_growth_rate", aliases=["净资产增长率"])
class NetAssetGrowthRateFactor(Factor):
    name = "net_asset_growth_rate"
    category = "financial"
    description = "净资产增长率(shift=3)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"v": ("financial", "equity_parent", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(panel_yoy_shift_to_panel(dn, sy, ctx["v"], shift_periods=3, multiply_100=False), dtype=np.float32)



@FactorRegistry.register("net_asset_per_share", aliases=["每股净资产_pershare"])
class NetAssetPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):
    _primary_field = "equity_parent"
    _fallback_field = "total_equity"
    name = "net_asset_per_share"
    category = "financial"
    description = "每股净资产 = 归属母公司所有者权益合计 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: equity_parent)、利润表或资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 归母净资产 = 归属母公司所有者权益合计\n2. 每股净资产 = 归母净资产 / 总股本\n3. 归属母公司所有者权益合计已扣除其他权益工具，无需二次扣除\n"
        "经济含义：每股归属于母公司的净资产\n"
        "符号处理/解读：值越高每股净资产越厚实，是股价的安全垫\n"
        "缺失处理：归属母公司所有者权益或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估企业每股内含价值，是市净率(PB)的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        parent_equity = _get_col(
            balance,
            [
                "TOTAL_PARENT_EQUITY",
                "equity_parent",
                "total_parent_equity",
                "parent_company_owners_equity",
                "归属母公司所有者权益合计",
            ],
        )

        if parent_equity is None:
            parent_equity = _get_col(
                balance, ["total_equity", "股东权益合计", "净资产"]
            )
        if parent_equity is None:
            return pd.Series(dtype=float)

        nav = parent_equity.copy()

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = nav.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(nav.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "net_assets_per_share", aliases=["net_assets", "每股净资产", "BPS"]
)
class NetAssetsPerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):
    _primary_field = "net_assets_per_share"
    _fallback_field = "total_equity"
    _primary_is_ratio = True
    name = "net_assets_per_share"
    category = "financial"
    description = "每股净资产（净资产 / 总股本）"
    detail = (
        "数据来源：资产负债表 (balance: net_assets_per_share/每股净资产，或 total_equity + total_shares 手动计算)\n"
        "构造/计算方法：\n1. 每股净资产 = 股东权益 / 总股本\n2. 优先直接取资产负债表net_assets_per_share字段\n3. 若无此字段则手动计算：BPS = total_equity / total_shares\n"
        "经济含义：每股净资产（BPS），即每股对应的账面权益价值\n"
        "符号处理/解读：值越高每股账面价值越高\n"
        "缺失处理：所有数据源均缺失时返回空序列\n"
        "使用场景/局限：用于计算市净率(PB)，适合银行、保险等重资产行业估值"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        nav = _get_col(balance, ["net_assets_per_share", "每股净资产"])
        if nav is not None:
            if end_date:
                nav = nav[nav.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                nav = nav.tail(count)
            return nav

        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        total_shares = _get_col(balance, ["total_shares", "总股本", "期末总股本"])

        if total_equity is None or total_shares is None:
            return pd.Series(dtype=float)

        # Note: Assumes total_equity and total_shares are in consistent units.
        # If total_equity is in 亿元 and total_shares is in 亿股, the result is in 元/股.
        series = safe_divide(total_equity, total_shares)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_debt", aliases=["净债务"])
class NetDebtFactor(Factor):
    name = "net_debt"
    category = "financial"
    description = "净债务"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"c1": ("financial", "short_term_loan", "quarterly"), "c2": ("financial", "long_term_debt", "quarterly"), "c3": ("financial", "bonds_payable", "quarterly"), "cash": ("financial", "cash_equivalents", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["c1"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["c2"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["c3"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["cash"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register(
    "net_finance_cash_flow_ttm", aliases=["筹资活动现金流量净额TTM"]
)
class NetFinanceCashFlowTTMFactor(FinancialCashflowCubeTTM):
    _cf_suffix = "financing_cash_flow"
    name = "net_finance_cash_flow_ttm"
    category = "financial"
    description = "筹资活动现金流量净额TTM（过去4季度求和）"
    detail = (
        "数据来源：现金流量表 (cashflow: financing_cash_flow/筹资活动产生的现金流量净额)\n"
        "构造/计算方法：\n1. TTM筹资现金流 = Σ(最近4个季度筹资活动现金流量净额)\n"
        "经济含义：滚动12个月筹资活动产生的现金流量净额，反映企业外部融资净额\n"
        "符号处理/解读：正值表示净融资流入（借款/增发），负值表示净偿还债务/分红\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业融资活动对现金流的贡献"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if cashflow.empty:
            return pd.Series(dtype=float)

        fcf = _get_col(
            cashflow,
            [
                "筹资活动产生的现金流量净额",
                "net_finance_cash_flow",
                "筹资活动现金流量净额",
                "financing_cash_flow",
                "financing_cf",
            ],
        )
        if fcf is None:
            return pd.Series(dtype=float)

        series = _ttm(fcf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_cashflow_ttm("financing_cash_flow")


@FactorRegistry.register(
    "short_term_predicted_earnings_growth",
    aliases=["短期预测盈利增长率", "short_term_eps_growth"],
)
class ShortTermPredictedEarningsGrowthFactor(FactorBase):
    name = "short_term_predicted_earnings_growth"
    category = "financial"
    description = "短期预测盈利增长率 = (当年预测EPS - 上年实际EPS) / |上年实际EPS|"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps_mean)、财务指标表 (eps)\n"
        "构造/计算方法：\n1. 短期预测盈利增长率 = (当年预测EPS - 上年实际EPS) / |上年实际EPS|\n"
        "经济含义：分析师对当年EPS增长的预测幅度\n"
        "符号处理/解读：正值表示市场预期盈利增长，负值表示预期下滑\n"
        "缺失处理：预测或实际数据缺失时返回空序列；上年EPS过小（<1e-10）时返回NaN\n"
        "使用场景/局限：用于衡量市场短期盈利预期，辅助判断业绩拐点"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        actual = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if actual.empty or "eps" not in actual.columns:
            return pd.Series(dtype=float)

        actual_eps = actual["eps"].dropna()
        if actual_eps.empty:
            return pd.Series(dtype=float)

        last_actual = actual_eps.iloc[-1] if not actual_eps.empty else np.nan
        if pd.isna(last_actual) or abs(last_actual) < 1e-10:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        forecast_cols = [
            c for c in forecast.columns if "eps" in c.lower() and "mean" in c.lower()
        ]
        if not forecast_cols:
            # try first numeric column
            numeric_cols = forecast.select_dtypes(include="number").columns
            if len(numeric_cols) >= 2:
                forecast_cols = [numeric_cols[0]]
            else:
                return pd.Series(dtype=float)

        forecast_eps = forecast[forecast_cols[0]].dropna()
        if forecast_eps.empty:
            return pd.Series(dtype=float)

        forecast_val = forecast_eps.iloc[-1]
        growth = safe_divide(forecast_val - last_actual, abs(last_actual))
        idx = (
            pd.DatetimeIndex([pd.Timestamp(end_date)])
            if end_date
            else pd.DatetimeIndex([pd.Timestamp.now()])
        )
        return pd.Series(growth, index=idx)


@FactorRegistry.register(
    "long_term_predicted_earnings_growth",
    aliases=["长期预测盈利增长率", "long_term_eps_growth"],
)
class LongTermPredictedEarningsGrowthFactor(FactorBase):
    name = "long_term_predicted_earnings_growth"
    category = "financial"
    description = "长期预测盈利增长率 = (下年预测EPS - 当年预测EPS) / |当年预测EPS|"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps相关字段)\n"
        "构造/计算方法：\n1. 长期预测盈利增长率 = (下年预测EPS - 当年预测EPS) / |当年预测EPS|\n"
        "经济含义：分析师对未来一年EPS增长的预测幅度（两年预测值之间的增长率）\n"
        "符号处理/解读：正值表示预期增长，负值表示预期下降\n"
        "缺失处理：预测数据不足两期时返回空序列\n"
        "使用场景/局限：用于衡量市场长期盈利预期，关注分析师一致预期的变化趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        numeric_cols = forecast.select_dtypes(include="number").columns.tolist()
        eps_cols = [
            c for c in numeric_cols if "eps" in c.lower() or "mean" in c.lower()
        ]
        if not eps_cols:
            eps_cols = numeric_cols
        if len(eps_cols) < 2:
            return pd.Series(dtype=float)

        forecast_vals = forecast[eps_cols].dropna(how="all").iloc[-1]
        if len(forecast_vals) < 2:
            return pd.Series(dtype=float)

        vals = forecast_vals.values[:2]
        if pd.isna(vals[0]) or abs(vals[0]) < 1e-10:
            return pd.Series(dtype=float)

        growth = safe_divide(vals[1] - vals[0], abs(vals[0]))
        idx = (
            pd.DatetimeIndex([pd.Timestamp(end_date)])
            if end_date
            else pd.DatetimeIndex([pd.Timestamp.now()])
        )
        return pd.Series(growth, index=idx)


@FactorRegistry.register(
    "predicted_earnings_to_price_ratio",
    aliases=["预测市盈率倒数", "forward_earnings_yield"],
)
class PredictedEarningsToPriceRatioFactor(FactorBase):
    name = "predicted_earnings_to_price_ratio"
    category = "financial"
    description = "预测市盈率倒数 = 当年预测EPS / 最新收盘价"
    detail = (
        "数据来源：分析师预测 (analyst_forecast: eps_mean)、日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n1. 预测市盈率倒数 = 当年预测EPS / 最新收盘价\n2. 即前瞻性盈利收益率 = 1 / 预测PE\n"
        "经济含义：预测市盈率的倒数，即前瞻性盈利收益率（forward earnings yield）\n"
        "符号处理/解读：值越高前瞻盈利收益率越高，估值越有吸引力\n"
        "缺失处理：预测数据或收盘价缺失时返回空序列\n"
        "使用场景/局限：用于前瞻性估值分析，比历史PE更具时效性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        af = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if af is None or af.empty:
            return pd.Series(dtype=float)

        forecast = af.sort_index()
        numeric_cols = forecast.select_dtypes(include="number").columns.tolist()
        eps_cols = [
            c for c in numeric_cols if "eps" in c.lower() or "mean" in c.lower()
        ]
        if not eps_cols:
            eps_cols = numeric_cols
        if not eps_cols:
            return pd.Series(dtype=float)

        forecast_eps = forecast[eps_cols[0]].dropna()
        if forecast_eps.empty:
            return pd.Series(dtype=float)

        eps_val = forecast_eps.iloc[-1]

        daily = self.data_source.get_stock_daily(symbol, end_date=end_date, count=1)
        if daily is None or daily.empty or "close" not in daily.columns:
            return pd.Series(dtype=float)
        close = daily["close"].iloc[-1]
        if pd.isna(close) or close < 1e-10:
            return pd.Series(dtype=float)

        ep = eps_val / close
        idx = (
            pd.DatetimeIndex([pd.Timestamp(end_date)])
            if end_date
            else pd.DatetimeIndex([pd.Timestamp.now()])
        )
        return pd.Series(ep, index=idx)


@FactorRegistry.register("net_interest_expense", aliases=["净利息费用"])
class NetInterestExpenseFactor(Factor):
    name = "net_interest_expense"
    category = "financial"
    description = "净利息费用"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"ie": ("financial", "income_interest_expense", "quarterly"), "ii": ("financial", "income_interest_income", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["ie"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["ii"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register(
    "net_invest_cash_flow_ttm", aliases=["投资活动现金流量净额TTM"]
)
class NetInvestCashFlowTTMFactor(FinancialCashflowCubeTTM):
    _cf_suffix = "investing_cash_flow"
    name = "net_invest_cash_flow_ttm"
    category = "financial"
    description = "投资活动现金流量净额TTM（过去4季度求和）"
    detail = (
        "数据来源：现金流量表 (cashflow: investing_cash_flow/投资活动产生的现金流量净额)\n"
        "构造/计算方法：\n1. TTM投资现金流 = Σ(最近4个季度投资活动现金流量净额)\n"
        "经济含义：滚动12个月投资活动产生的现金流量净额，反映企业投资扩张或收缩\n"
        "符号处理/解读：负值通常表示资本开支大于资产处置（扩张），正值表示处置资产>投资（收缩）\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业投资活动现金流向和扩张战略"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if cashflow.empty:
            return pd.Series(dtype=float)

        icf = _get_col(
            cashflow,
            [
                "投资活动产生的现金流量净额",
                "net_invest_cash_flow",
                "投资活动现金流量净额",
                "investing_cash_flow",
                "investing_cf",
            ],
        )
        if icf is None:
            return pd.Series(dtype=float)

        series = _ttm(icf)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_cashflow_ttm("invest_cash_flow")


@FactorRegistry.register(
    "net_operate_cash_flow_per_share",
    aliases=["net_operate_cash_flow_per_share", "每股经营现金流"],
)
class NetOperateCashFlowPerShareFactor(FinancialCubePassthroughPerShareFactor):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动现金流净额"
    _financial_field = "cf_operating_cash_flow"



@FactorRegistry.register(
    "net_operate_cash_flow_ttm",
    aliases=["net_operate_cash_flow_ttm", "经营活动净现金流TTM"],
)
class NetOperateCashFlowTTMFactor(FinancialCashflowCubeTTM):
    _cf_suffix = "operating_cash_flow"
    name = "net_operate_cash_flow_ttm"
    category = "financial"
    description = "经营活动净现金流TTM = 最近4个季度经营活动净现金流之和"
    detail = (
        "数据来源：现金流量表 (cashflow: operating_cash_flow)，经_normalize_cashflow标准化\n"
        "构造/计算方法：\n1. TTM经营活动现金流 = Σ(最近4个季度经营活动现金流量净额)\n2. 通过calc_ttm去累计逻辑实现\n"
        "经济含义：滚动12个月经营活动现金流量净额，反映企业年度经营现金净流入\n"
        "符号处理/解读：正值表示经营现金净流入，持续正值说明造血能力强\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：消除季节性因素，反映年度经营现金流的真实水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)

        if cashflow.empty or "operating_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        cash_flow = cashflow["operating_cash_flow"].astype(float)
        result = _ttm(cash_flow)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_cashflow_ttm("operating_cash_flow")


@FactorRegistry.register(
    "net_operate_cashflow_growth_rate", aliases=["经营活动现金流量净额增长率"]
)
class NetOperateCashflowGrowthRateFactor(Factor):
    name = "net_operate_cashflow_growth_rate"
    category = "financial"
    description = "经营现金流TTM增长率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "cf_operating_cash_flow", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)



@FactorRegistry.register(
    "net_profit_margin_pct", aliases=["net_profit_margin_pct", "净利率%"]
)
class NetProfitMarginPctFactor(FactorBase):
    name = "net_profit_margin_pct"
    category = "financial"
    description = "净利润率%（净利润 / 营业收入 * 100）"
    detail = (
        "数据来源：财务指标表 (net_profit_margin)，回退到利润表手动计算\n"
        "构造/计算方法：\n1. 净利润率 = 净利润 / 营业收入\n2. 净利润率% = 净利润率 × 100\n3. 优先取财务指标表net_profit_margin字段，回退手动计算\n"
        "经济含义：净利润率（百分比），衡量企业最终盈利能力\n"
        "符号处理/解读：值越高净利润率越高，综合盈利能力越强\n"
        "缺失处理：优先取财务指标，不可用时回退利润表计算\n"
        "使用场景/局限：核心盈利指标，反映企业成本费用控制综合效果"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "net_profit_margin" in indicators.columns:
            series = (
                pd.to_numeric(indicators["net_profit_margin"], errors="coerce") * 100
            )
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])

        if net_profit is None or revenue is None:
            return pd.Series(dtype=float)

        series = safe_divide(net_profit, revenue) * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "net_profit_margin_q",
    aliases=["net_profit_margin_q", "净利率(单季)"],
)
class NetProfitRatioFactor(FinancialCubePanelYieldFactor):
    _num_field = "income_net_profit"
    _den_field = "income_total_revenue"
    _multiply_100 = True
    name = "net_profit_margin_q"
    category = "financial"
    description = "净利润率(单季) = 净利润 / 营业收入"
    detail = (
        "数据来源：利润表 (income: net_profit, operating_revenue/total_revenue)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. 净利润率(单季) = 净利润 / 营业收入\n2. 单季计算，非TTM口径\n"
        "经济含义：净利润率（单季），衡量企业当季净利润占营收的比例\n"
        "符号处理/解读：值越高单季盈利能力越强\n"
        "缺失处理：净利润或营收缺失时返回空序列\n"
        "使用场景/局限：用于分析单季盈利能力变化，观察季节性波动"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)

        result = safe_divide(net_profit, revenue)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register(
    "net_profit_ttm",
    aliases=["net_profit_ttm", "净利润TTM"],
)
class NetProfitTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "net_profit"
    name = "net_profit_ttm"
    category = "financial"
    description = "净利润TTM = 最近4个季度净利润之和"
    detail = (
        "数据来源：利润表 (income: adjusted_net_profit -> net_profit_parent -> net_profit)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM净利润 = Σ(最近4个季度净利润)\n2. 优先级：扣非净利润 > 归母净利润 > 净利润\n"
        "经济含义：滚动12个月净利润总额，优先使用核心利润口径\n"
        "符号处理/解读：正值表示盈利，负值表示亏损\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：消除季节性影响，反映年度盈利水平的核心指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        col = (
            "adjusted_net_profit"
            if "adjusted_net_profit" in income.columns
            else "net_profit_parent"
            if "net_profit_parent" in income.columns
            else "net_profit"
        )
        if col not in income.columns:
            return pd.Series(dtype=float)

        net_profit = income[col].astype(float)
        result = _ttm(net_profit)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm_choose(
        ["adjusted_net_profit", "net_profit_parent", "net_profit"]
    )


@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])
class NetWorkingCapitalFactor(Factor):
    name = "net_working_capital"
    category = "financial"
    description = "净运营资本"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"ca": ("financial", "total_current_assets", "quarterly"), "cl": ("financial", "current_liabilities", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ca = np.nan_to_num(np.asarray(ctx["ca"], dtype=np.float64))
        cl = np.nan_to_num(np.asarray(ctx["cl"], dtype=np.float64))
        return np.asarray(ca - cl, dtype=np.float32)



@FactorRegistry.register("non_operating_net_profit_ttm", aliases=["营业外收支净额TTM"])
class NonOperatingNetProfitTTMFactor(Factor):
    name = "non_operating_net_profit_ttm"
    category = "financial"
    description = "营业外收支净额TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"noi": ("financial", "income_non_operating_income", "quarterly"), "noe": ("financial", "income_non_operating_expense", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_aligned_to_panel(dn, sy, np.nan_to_num(np.asarray(ctx["noi"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["noe"], dtype=np.float64))), dtype=np.float32)



@FactorRegistry.register("non_recurring_gain_loss", aliases=["非经常性损益"])
class NonRecurringGainLossFactor(Factor):
    name = "non_recurring_gain_loss"
    category = "financial"
    description = "非经常性损益"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"noi": ("financial", "income_non_operating_income", "quarterly"), "noe": ("financial", "income_non_operating_expense", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["noi"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["noe"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register(
    "np_parent_company_owners_ttm", aliases=["归属于母公司股东的净利润TTM"]
)
class NpParentCompanyOwnersTTMFactor(FinancialIncomeCubeTTMDualFallback):
    _suffix_primary = "net_profit_parent"
    _suffix_fallback = "net_profit"
    name = "np_parent_company_owners_ttm"
    category = "financial"
    description = "归属于母公司股东的净利润TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: net_profit_parent/归属于母公司股东的净利润/归母净利润，回退到 net_profit/净利润)\n"
        "构造/计算方法：\n1. TTM归母净利润 = Σ(最近4个季度归母净利润)\n2. 通过calc_ttm去累计逻辑实现\n"
        "经济含义：滚动12个月归属于母公司股东的净利润\n"
        "符号处理/解读：正值表示归母净利润盈利\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：核心盈利指标，用于计算归母EPS和PEG等衍生因子"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        np_parent = _get_col(
            income, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"]
        )
        if np_parent is None:
            np_parent = _get_col(income, ["net_profit", "净利润"])
        if np_parent is None:
            return pd.Series(dtype=float)

        series = _ttm(np_parent)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_single_ttm("net_profit_parent")


@FactorRegistry.register(
    "ocf_to_op_profit", aliases=["ocf_to_operating_profit", "经营现金流/营业利润"]
)
class OCFTOOpProfitFactor(Factor):
    name = "o_c_f_t_o_op_profit"
    category = "financial"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "num": ("financial", "cf_operating_cash_flow", "quarterly"),
        "den": ("financial", "income_operating_profit", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_over_ttm_to_panel(dn, sy, ctx["num"], ctx["den"])
        return np.asarray(raw, dtype=np.float32)
@FactorRegistry.register(
    "ocf_to_revenue", aliases=["ocf_to_revenue", "经营现金流/营收"]
)
class OCFTORevenueFactor(Factor):
    name = "o_c_f_t_o_revenue"
    category = "financial"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "num": ("financial", "cf_operating_cash_flow", "quarterly"),
        "den": ("financial", "income_operating_revenue", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_over_ttm_to_panel(dn, sy, ctx["num"], ctx["den"])
        return np.asarray(raw, dtype=np.float32)
@FactorRegistry.register("operating_assets", aliases=["经营性资产"])
class OperatingAssetsFactor(Factor):
    name = "operating_assets"
    category = "financial"
    description = "经营性资产 = 总资产 - 金融资产"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"ta": ("financial", "total_assets", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ta = np.asarray(ctx["ta"], dtype=np.float64)
        return np.asarray(ta, dtype=np.float32)  # placeholder



@FactorRegistry.register("operating_cost_ttm", aliases=["营业成本TTM"])
class OperatingCostTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "operating_cost"
    name = "operating_cost_ttm"
    category = "financial"
    description = "营业成本TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: operating_cost/营业成本)\n"
        "构造/计算方法：\n1. TTM营业成本 = Σ(最近4个季度营业成本)\n"
        "经济含义：滚动12个月营业成本总额\n"
        "符号处理/解读：正值表示成本支出规模\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于成本分析和毛利率计算"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        cost = _get_col(income, ["operating_cost", "营业成本"])
        if cost is None:
            return pd.Series(dtype=float)

        series = _ttm(cost)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_single_ttm("operating_cost")


@FactorRegistry.register(
    "operating_cycle",
    aliases=["营业周期"],
)
class OperatingCycleFactor(Factor):
    name = "operating_cycle"
    category = "financial"
    description = "营业周期 = 存货周转天数 + 应收账款周转天数"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)



@FactorRegistry.register("operating_liability", aliases=["经营性负债"])
class OperatingLiabilityFactor(Factor):
    name = "operating_liability"
    category = "financial"
    description = "经营性负债"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"tl": ("financial", "total_liabilities", "quarterly"), "fl": ("financial", "financial_liability", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        tl = np.asarray(ctx["tl"], dtype=np.float64)
        fl = np.asarray(ctx["fl"], dtype=np.float64)
        return np.asarray(tl - fl, dtype=np.float32)



@FactorRegistry.register("operating_profit_per_share", aliases=["每股营业利润"])
class OperatingProfitPerShareFactor(FinancialCubePassthroughPerShareFactor):
    _financial_field = "income_operating_profit"
    name = "operating_profit_per_share"
    category = "financial"
    description = "每股营业利润 = 营业利润 / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_profit/营业利润)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业利润 = 营业利润 / 总股本\n"
        "经济含义：每股营业利润，衡量每股的主营业务盈利能力\n"
        "符号处理/解读：正值表示每股营业利润为正\n"
        "缺失处理：营业利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估主营业务盈利能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = op_profit.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(op_profit.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["每股营业利润TTM"])
class OperatingProfitPerShareTTMFactor(FinancialIncomeCubeTTMPerShareFactor):
    _income_suffix = "operating_profit"
    name = "operating_profit_per_share_ttm"
    category = "financial"
    description = "每股营业利润TTM = 营业利润(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_profit)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业利润 = Σ(最近4个季度营业利润)\n2. 每股营业利润TTM = TTM营业利润 / 总股本\n"
        "经济含义：每股营业利润（TTM），滚动12个月每股主营业务盈利\n"
        "符号处理/解读：正值表示每股持续盈利\n"
        "缺失处理：营业利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用滚动口径评估每股主营业务盈利能力，消除季节性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        op_profit_ttm = _ttm(op_profit)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = op_profit_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            op_profit_ttm.loc[common_idx], total_shares.loc[common_idx]
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_per_share_ttm(["operating_profit"])


@FactorRegistry.register(
    "operating_profit_ttm",
    aliases=["operating_profit_ttm", "营业利润TTM"],
)
class OperatingProfitTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "operating_profit"
    name = "operating_profit_ttm"
    category = "financial"
    description = "营业利润TTM = 最近4个季度营业利润之和"
    detail = (
        "数据来源：利润表 (income: operating_profit)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM营业利润 = Σ(最近4个季度营业利润)\n"
        "经济含义：滚动12个月营业利润总额，反映企业核心业务的年度盈利水平\n"
        "符号处理/解读：正值表示主营业务盈利\n"
        "缺失处理：营业利润字段不存在时返回空序列\n"
        "使用场景/局限：用于分析核心业务年度盈利水平，消除季节性波动"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        operating_profit = income["operating_profit"].astype(float)
        result = _ttm(operating_profit)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm("operating_profit")


@FactorRegistry.register(
    "operating_revenue_per_share", aliases=["operating_revenue_per_share", "每股营收"]
)
class OperatingRevenuePerShareFactor(FinancialCubePassthroughPerShareDualFallbackFactor):
    _primary_field = "income_operating_revenue"
    _fallback_field = "income_total_revenue"
    name = "operating_revenue_per_share"
    category = "financial"
    description = "每股营业收入 = 营业收入 / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业收入 = 营业收入 / 总股本\n"
        "经济含义：每股营业收入\n"
        "符号处理/解读：值越高每股营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income_df.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income_df, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income_df, ["total_revenue", "营业总收入"])

        total_shares = _get_total_shares(income_df, balance_df)

        if revenue is None or total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("operating_revenue_per_share_ttm", aliases=["每股营业收入TTM"])
class OperatingRevenuePerShareTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):
    _field_primary = "income_operating_revenue"
    _field_fallback = "income_total_revenue"
    name = "operating_revenue_per_share_ttm"
    category = "financial"
    description = "每股营业收入TTM = 营业收入(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业收入 = Σ(最近4个季度营业收入)\n2. 每股营业收入TTM = TTM营业收入 / 总股本\n"
        "经济含义：每股营业收入（TTM）\n"
        "符号处理/解读：值越高每股滚动营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估滚动营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        revenue_ttm = _ttm(revenue)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue_ttm.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_per_share_ttm(["operating_revenue", "total_revenue"])


@FactorRegistry.register(
    "operating_revenue_ttm",
    aliases=["operating_revenue_ttm", "营业收入TTM"],
)
class OperatingRevenueTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "operating_revenue"
    name = "operating_revenue_ttm"
    category = "financial"
    description = "营业收入TTM = 最近4个季度营业收入之和"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM营业收入 = Σ(最近4个季度营业收入)\n2. 优先取operating_revenue，回退到total_revenue\n"
        "经济含义：滚动12个月营业收入总额\n"
        "符号处理/解读：正值表示营收规模\n"
        "缺失处理：营收字段不存在时返回空序列\n"
        "使用场景/局限：核心营收指标，用于计算营收增长率和各类比率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        if "operating_revenue" in income.columns:
            revenue = income["operating_revenue"].astype(float)
        elif "total_revenue" in income.columns:
            revenue = income["total_revenue"].astype(float)
        else:
            return pd.Series(dtype=float)

        result = _ttm(revenue)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm("operating_revenue")


@FactorRegistry.register("retained_earnings", aliases=["留存收益"])
class RetainedEarningsFactor(Factor):
    name = "retained_earnings"
    category = "financial"
    description = "留存收益"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"sr": ("financial", "surplus_reserve", "quarterly"), "up": ("financial", "undistributed_profit", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(np.nan_to_num(np.asarray(ctx["sr"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["up"], dtype=np.float64)), dtype=np.float32)



@FactorRegistry.register("retained_earnings_per_share", aliases=["每股留存收益"])
class RetainedEarningsPerShareFactor(Factor):
    name = "retained_earnings_per_share"
    category = "financial"
    description = "每股留存收益"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"sr": ("financial", "surplus_reserve", "quarterly"), "up": ("financial", "undistributed_profit", "quarterly"), "sh": ("financial", "income_total_shares", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        sr = np.nan_to_num(np.asarray(ctx["sr"], dtype=np.float64))
        up = np.nan_to_num(np.asarray(ctx["up"], dtype=np.float64))
        sh = np.asarray(ctx["sh"], dtype=np.float64)
        return np.asarray(np.where(sh != 0, (sr + up) / sh, np.nan), dtype=np.float32)



@FactorRegistry.register("retained_profit_per_share", aliases=["每股未分配利润"])
class RetainedProfitPerShareFactor(FinancialCubePassthroughPerShareFactor):
    _financial_field = "retained_profit"
    name = "retained_profit_per_share"
    category = "financial"
    description = "每股未分配利润 = 未分配利润 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: undistributed_profit/UNASSIGN_RPOFIT/未分配利润)、利润表/资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股未分配利润 = 未分配利润 / 总股本\n"
        "经济含义：每股未分配利润，反映可用于分配或再投资的留存利润\n"
        "符号处理/解读：正值表示有可分配利润，值越高分红潜力越大\n"
        "缺失处理：未分配利润或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估企业分红能力和内生积累"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        undistributed = _get_col(
            balance, ["undistributed_profit", "UNASSIGN_RPOFIT", "未分配利润"]
        )
        if undistributed is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = undistributed.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            undistributed.loc[common_idx], total_shares.loc[common_idx]
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "rnoa_ttm",
    aliases=["rnoa_ttm", "RNOA"],
)
class RNOATTMFactor(Factor):
    name = "rnoa_ttm"
    category = "financial"
    description = "RNOA TTM = TTM(operating_profit) / avg(NOA, 4Q)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"op": ("financial", "income_operating_profit", "quarterly"), "ta": ("financial", "total_assets", "quarterly"), "cl": ("financial", "current_liabilities", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm_op = ttm_aligned_to_panel(dn, sy, ctx["op"])
        noa = np.asarray(ctx["ta"], dtype=np.float64) - np.nan_to_num(np.asarray(ctx["cl"], dtype=np.float64))
        avg = quarterly_shift1_avg_to_panel(dn, sy, noa, shift_periods=4)
        return np.asarray(np.where(avg != 0, ttm_op / avg, np.nan), dtype=np.float32)



@FactorRegistry.register(
    "roa_ebit_ttm",
)
class ROAEBITTTMFactor(FinancialCubeTTMOverBalanceAvgFactor):
    _income_suffix = "operating_profit"
    _balance_field = "total_assets"
    name = "roa_ebit_ttm"
    category = "financial"
    description = "总资产收益率(TTM, EBIT口径) = TTM息税前利润 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: total_profit)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. EBIT(TTM) = 利润总额(TTM)\n2. 平均总资产 = (本期总资产 + 4季度前总资产) / 2\n3. ROA(EBIT_TTM) = TTM利润总额 / 平均总资产\n"
        "经济含义：总资产收益率(EBIT口径)，衡量企业所有资产（不考虑资本结构）的回报率\n"
        "符号处理/解读：值越高总资产盈利效率越好\n"
        "缺失处理：利润或资产数据不足4个季度时返回空序列\n"
        "使用场景/局限：用于比较不同资本结构企业的资产回报水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if (
            "total_profit" not in income.columns
            or "total_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ebit = income["total_profit"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = ebit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ebit = ebit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_ebit = ebit.rolling(window=4, min_periods=4).sum()
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_ebit, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(self, symbols, end_date=None, serial=False, **kwargs):
        def _extract(d):
            if (
                "total_profit" not in d["income"].columns
                or "total_assets" not in d["balance"].columns
            ):
                return None
            tp = d["income"]["total_profit"].astype(float)
            ta = d["balance"]["total_assets"].astype(float)
            common = tp.index.intersection(ta.index)
            if len(common) < 4:
                return None
            tp = tp.loc[common]
            ta = ta.loc[common]
            ttm = tp.rolling(4, min_periods=4).sum()
            avg = (ta + ta.shift(4)) / 2
            return safe_divide(ttm, avg)

        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income", "balance"],
            _extract,
            end_date,
            kwargs.get("count"),
        )


@FactorRegistry.register("roa_pct", aliases=["roa_percentage", "ROA%", "总资产收益率%"])
class ROAPctFactor(FactorBase):
    name = "roa_pct"
    category = "financial"
    description = "总资产收益率%（净利润 / 总资产 * 100）"
    detail = (
        "数据来源：财务指标表 (roa)，回退到利润表+资产负债表手动计算\n"
        "构造/计算方法：\n1. 平均总资产 = (本期总资产 + 上期总资产) / 2\n2. 单季ROA = 净利润 / 平均总资产\n3. 年化ROA% = 单季ROA × 4 × 100\n4. 优先取财务指标表roa字段，回退手动计算\n"
        "经济含义：总资产收益率（百分比年化）\n"
        "符号处理/解读：值越高总资产回报率越高\n"
        "缺失处理：优先取财务指标，不可用时回退手动计算\n"
        "使用场景/局限：衡量企业整体资产利用效率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roa" in indicators.columns:
            series = pd.to_numeric(indicators["roa"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])

        if net_profit is None or total_assets is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        avg_assets = (
            total_assets.loc[common_idx] + total_assets.loc[common_idx].shift(1)
        ) / 2
        # Annualize quarterly ROA to match indicator path
        series = safe_divide(net_profit.loc[common_idx], avg_assets) * 4 * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "roa_ttm",
    aliases=["roa_ttm", "ROA", "总资产收益率"],
)
class ROATTMFactor(FinancialCubeTTMOverBalanceAvgFactor):
    _income_suffix = "net_profit"
    _balance_field = "total_assets"
    name = "roa_ttm"
    category = "financial"
    description = "总资产收益率(TTM) = TTM净利润 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: net_profit)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. TTM净利润 = Σ(最近4个季度净利润)\n2. 平均总资产 = (本期总资产 + 4季度前总资产) / 2\n3. ROA_TTM = TTM净利润 / 平均总资产\n"
        "经济含义：总资产收益率(TTM)，衡量年度总资产回报率\n"
        "符号处理/解读：值越高资产回报越好\n"
        "缺失处理：利润或资产数据不足4个季度时返回空序列\n"
        "使用场景/局限：核心盈利指标，用于评估企业整体资产回报能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        income = _normalize_income(income_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_profit = net_profit.rolling(window=4, min_periods=4).sum()
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_profit, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(self, symbols, end_date=None, serial=False, **kwargs):
        def _extract(d):
            if (
                "net_profit" not in d["income"].columns
                or "total_assets" not in d["balance"].columns
            ):
                return None
            np_ = d["income"]["net_profit"].astype(float)
            ta = d["balance"]["total_assets"].astype(float)
            common = np_.index.intersection(ta.index)
            if len(common) < 4:
                return None
            np_ = np_.loc[common]
            ta = ta.loc[common]
            ttm = np_.rolling(4, min_periods=4).sum()
            avg = (ta + ta.shift(4)) / 2
            return safe_divide(ttm, avg)

        return _batch_financial_factor(
            symbols,
            self.data_source,
            ["income", "balance"],
            _extract,
            end_date,
            kwargs.get("count"),
        )


@FactorRegistry.register(
    "roe",
    aliases=["roe", "ROE", "净资产收益率"],
)
class ROEFactor(Factor):
    name = "roe"
    category = "financial"
    description = "ROE = TTM(np) / avg(equity, 4Q)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"np": ("financial", "income_net_profit_parent", "quarterly"), "eq": ("financial", "equity_parent", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm_np = ttm_aligned_to_panel(dn, sy, ctx["np"])
        avg_eq = quarterly_shift1_avg_to_panel(dn, sy, ctx["eq"], shift_periods=4)
        return np.asarray(np.where(avg_eq != 0, ttm_np / avg_eq, np.nan), dtype=np.float32)



@FactorRegistry.register("roe_pct", aliases=["roe_percentage", "ROE%", "净资产收益率%"])
class ROEPctFactor(FactorBase):
    name = "roe_pct"
    category = "financial"
    description = "净资产收益率%（净利润 / 净资产 * 100）"
    detail = (
        "数据来源：财务指标表 (roe)，回退到利润表+资产负债表手动计算\n"
        "构造/计算方法：\n1. 平均净资产 = (本期净资产 + 上期净资产) / 2\n2. 单季ROE = 净利润 / 平均净资产\n3. 年化ROE% = 单季ROE × 4 × 100\n4. 优先取财务指标表roe字段，回退手动计算\n"
        "经济含义：净资产收益率（百分比年化）\n"
        "符号处理/解读：值越高股东回报率越高\n"
        "缺失处理：优先取财务指标，不可用时回退手动计算\n"
        "使用场景/局限：核心盈利指标，杜邦分析的核心"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        indicators = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        if not indicators.empty and "roe" in indicators.columns:
            series = pd.to_numeric(indicators["roe"], errors="coerce") * 100
            if end_date:
                series = series[series.index <= pd.Timestamp(end_date)]
            count = kwargs.get("count")
            if count is not None and count > 0:
                series = series.tail(count)
            return series

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty or balance.empty:
            return pd.Series(dtype=float)

        net_profit = _get_col(income, ["net_profit", "净利润"])
        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])

        if net_profit is None or total_equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        avg_equity = (
            total_equity.loc[common_idx] + total_equity.loc[common_idx].shift(1)
        ) / 2
        # Annualize quarterly ROE to match indicator path
        series = safe_divide(net_profit.loc[common_idx], avg_equity) * 4 * 100

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "roic_ttm",
    aliases=["roic_ttm", "ROIC", "投入资本回报率"],
)
class ROICTTMFactor(Factor):
    name = "roic_ttm"
    category = "financial"
    description = "ROIC TTM"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"tp": ("financial", "income_total_profit", "quarterly"), "te": ("financial", "total_equity", "quarterly"), "tl": ("financial", "total_liabilities", "quarterly"), "ap": ("financial", "accounts_payable", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm_tp = ttm_aligned_to_panel(dn, sy, ctx["tp"])
        ic = np.nan_to_num(np.asarray(ctx["te"], dtype=np.float64)) + np.nan_to_num(np.asarray(ctx["tl"], dtype=np.float64)) - np.nan_to_num(np.asarray(ctx["ap"], dtype=np.float64))
        avg_ic = quarterly_shift1_avg_to_panel(dn, sy, ic, shift_periods=4)
        return np.asarray(np.where(avg_ic != 0, ttm_tp / avg_ic, np.nan), dtype=np.float32)



@FactorRegistry.register("sale_expense_ttm", aliases=["销售费用TTM"])
class SaleExpenseTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "sale_expense"
    name = "sale_expense_ttm"
    category = "financial"
    description = "销售费用TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: sale_expense/销售费用)\n"
        "构造/计算方法：\n1. TTM销售费用 = Σ(最近4个季度销售费用)\n"
        "经济含义：滚动12个月销售费用总额，反映企业销售投入规模\n"
        "符号处理/解读：正值表示销售费用支出\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于费用分析和销售费用率计算"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(income, ["sale_expense", "销售费用"])
        if expense is None:
            return pd.Series(dtype=float)

        series = _ttm(expense)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_single_ttm("sale_expense")


@FactorRegistry.register("sales_to_price_ratio", aliases=["营收市值比"])
class SalesToPriceRatioFactor(FactorBase):
    name = "sales_to_price_ratio"
    category = "financial"
    description = "营收市值比 = 1 / ps_ratio(ttm)"
    detail = (
        "数据来源：估值表 (valuation: ps_ratio)\n"
        "构造/计算方法：\n1. 营收市值比 = 1 / 市销率(PS, TTM)\n2. 即 营收市值比 = 营业收入(TTM) / 总市值\n"
        "经济含义：单位市值对应的营业收入，即营收收益率（sales yield）\n"
        "符号处理/解读：值越高营收相对市价越充裕，估值越有吸引力\n"
        "缺失处理：PS数据缺失时返回空序列\n"
        "使用场景/局限：用于营收角度估值，适合成长初期尚未盈利的公司"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        valuation = self.data_source.get_valuation(symbol, end_date=end_date)
        if valuation.empty:
            return pd.Series(dtype=float)

        if "ps_ratio" not in valuation.columns:
            return pd.Series(dtype=float)

        ps = valuation["ps_ratio"].astype(float)
        series = safe_divide(1.0, ps)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


# ============================================================================
# 成长因子扩展
# ============================================================================


@FactorRegistry.register("surplus_reserve_fund_per_share", aliases=["每股盈余公积金"])
class SurplusReserveFundPerShareFactor(FinancialCubePassthroughPerShareFactor):
    _financial_field = "surplus_reserve_fund"
    name = "surplus_reserve_fund_per_share"
    category = "financial"
    description = "每股盈余公积金 = 盈余公积金 / 总股本"
    detail = (
        "数据来源：资产负债表 (balance: surplus_reserve/surplus_reserve_fund/盈余公积金)、利润表/资产负债表 (total_shares)\n"
        "构造/计算方法：\n1. 每股盈余公积金 = 盈余公积金 / 总股本\n"
        "经济含义：每股盈余公积金，反映从税后利润中提取的积累资金\n"
        "符号处理/解读：值越高盈余积累越充裕\n"
        "缺失处理：盈余公积金或总股本缺失时返回空序列\n"
        "使用场景/局限：用于分析企业利润留存和资本积累情况"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )

        if balance.empty:
            return pd.Series(dtype=float)

        surplus = _get_col(
            balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"]
        )
        if surplus is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = surplus.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(surplus.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("total_asset_growth_rate", aliases=["总资产增长率"])
class TotalAssetGrowthRateFactor(Factor):
    name = "total_asset_growth_rate"
    category = "financial"
    description = "总资产增长率(shift=4)"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"v": ("financial", "total_assets", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(panel_yoy_shift_to_panel(dn, sy, ctx["v"], shift_periods=4, multiply_100=False), dtype=np.float32)



@FactorRegistry.register(
    "total_asset_turnover",
    aliases=["total_asset_turnover", "总资产周转率"],
)
class TotalAssetTurnoverFactor(Factor):
    name = "total_asset_turnover"
    category = "financial"
    description = "总资产周转率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_total_revenue", "quarterly"), "bal": ("financial", "total_assets", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(cum_over_avg_to_panel(dn, sy, ctx["cum"], ctx["bal"]), dtype=np.float32)



@FactorRegistry.register(
    "total_operating_cost_per_share",
    aliases=["total_operating_cost_per_share", "每股营业总成本"],
)
class TotalOperatingCostPerShareFactor(Factor):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"tc": ("financial", "income_total_operating_cost", "quarterly"), "oc": ("financial", "income_operating_cost", "quarterly"), "se": ("financial", "income_sale_expense", "quarterly"), "ae": ("financial", "income_admin_expense", "quarterly"), "fe": ("financial", "income_financial_expense", "quarterly"), "sh": ("financial", "income_total_shares", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        sh = np.asarray(ctx["sh"], dtype=np.float64)
        tc = np.asarray(ctx["tc"], dtype=np.float64)
        if np.isnan(tc).all(): tc = sum(np.nan_to_num(np.asarray(ctx[k], dtype=np.float64)) for k in ("oc","se","ae","fe"))
        return np.asarray(np.where(sh != 0, tc / sh, np.nan), dtype=np.float32)



@FactorRegistry.register(
    "total_operating_cost_ttm",
    aliases=["total_operating_cost_ttm", "营业总成本TTM"],
)
class TotalOperatingCostTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "total_operating_cost"
    name = "total_operating_cost_ttm"
    category = "financial"
    description = "营业总成本TTM = 最近4个季度营业总成本之和"
    detail = (
        "数据来源：利润表 (income: total_operating_cost)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. TTM营业总成本 = Σ(最近4个季度营业总成本)\n"
        "经济含义：滚动12个月营业总成本总额\n"
        "符号处理/解读：正值表示成本支出规模\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于成本分析，与营收TTM对比计算利润率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty or "total_operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["total_operating_cost"].astype(float)
        result = _ttm(cost)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    compute_batch = _batch_single_ttm("total_operating_cost")


@FactorRegistry.register(
    "total_operating_revenue_per_share", aliases=["每股营业总收入"]
)
class TotalOperatingRevenuePerShareFactor(FinancialCubePassthroughPerShareFactor):
    _financial_field = "income_total_revenue"
    name = "total_operating_revenue_per_share"
    category = "financial"
    description = "每股营业总收入 = 营业总收入 / 总股本"
    detail = (
        "数据来源：利润表 (income: total_revenue/营业总收入，回退到 operating_revenue/营业收入)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业总收入 = 营业总收入 / 总股本\n2. 优先取total_revenue，回退到operating_revenue\n"
        "经济含义：每股营业总收入\n"
        "符号处理/解读：值越高每股总营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估总营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register(
    "total_operating_revenue_per_share_ttm", aliases=["每股营业总收入TTM"]
)
class TotalOperatingRevenuePerShareTTMFactor(FinancialCubeTTMPerShareDualFallbackFactor):
    _field_primary = "income_total_revenue"
    _field_fallback = "income_operating_revenue"
    name = "total_operating_revenue_per_share_ttm"
    category = "financial"
    description = "每股营业总收入TTM = 营业总收入(TTM) / 总股本"
    detail = (
        "数据来源：利润表 (income: total_revenue/营业总收入，回退到 operating_revenue/营业收入)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. TTM营业总收入 = Σ(最近4个季度营业总收入)\n2. 每股营业总收入TTM = TTM营业总收入 / 总股本\n"
        "经济含义：每股营业总收入（TTM）\n"
        "符号处理/解读：值越高每股滚动总营收规模越大\n"
        "缺失处理：营收或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估滚动总营收规模"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        revenue_ttm = _ttm(revenue)
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = revenue_ttm.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(revenue_ttm.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_per_share_ttm(["total_revenue", "operating_revenue"])


@FactorRegistry.register("total_operating_revenue_ttm", aliases=["营业总收入TTM"])
class TotalOperatingRevenueTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "total_revenue"
    name = "total_operating_revenue_ttm"
    category = "financial"
    description = "营业总收入TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: total_revenue/营业总收入，回退到 operating_revenue/营业收入)\n"
        "构造/计算方法：\n1. TTM营业总收入 = Σ(最近4个季度营业总收入)\n2. 通过calc_ttm去累计逻辑实现\n"
        "经济含义：滚动12个月营业总收入总额\n"
        "符号处理/解读：正值表示总营收规模\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：核心营收指标，用于计算总营收增长率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(income, ["total_revenue", "营业总收入"])
        if revenue is None:
            revenue = _get_col(income, ["operating_revenue", "营业收入"])
        if revenue is None:
            return pd.Series(dtype=float)

        series = _ttm(revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_single_ttm("total_operating_revenue")


@FactorRegistry.register("total_profit_growth_rate", aliases=["利润总额增长率"])
class TotalProfitGrowthRateFactor(Factor):
    name = "total_profit_growth_rate"
    category = "financial"
    description = "利润总额TTM增长率"
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {"cum": ("financial", "income_total_profit", "quarterly")}
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__"); sy = ctx.get_field("__symbol__")
        if dn is None or sy is None: return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(ttm_yoy_growth_to_panel(dn, sy, ctx["cum"]), dtype=np.float32)



@FactorRegistry.register("total_profit_ttm", aliases=["利润总额TTM"])
class TotalProfitTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "total_profit"
    name = "total_profit_ttm"
    category = "financial"
    description = "利润总额TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: total_profit/利润总额)\n"
        "构造/计算方法：\n1. TTM利润总额 = Σ(最近4个季度利润总额)\n"
        "经济含义：滚动12个月利润总额（税前利润）\n"
        "符号处理/解读：正值表示税前盈利\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景/局限：用于分析税前利润水平和计算有效税率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        total_profit = _get_col(income, ["total_profit", "利润总额"])
        if total_profit is None:
            return pd.Series(dtype=float)

        series = _ttm(total_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_single_ttm("total_profit")


@FactorRegistry.register("value_change_profit_ttm", aliases=["价值变动净收益TTM"])
class ValueChangeProfitTTMFactor(FinancialIncomeCubeTTM):
    _income_suffix = "fair_value_change_income"
    name = "value_change_profit_ttm"
    category = "financial"
    description = "价值变动净收益TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: fair_value_change_income/公允价值变动收益/value_change_profit/价值变动净收益)\n"
        "构造/计算方法：\n1. TTM公允价值变动净收益 = Σ(最近4个季度公允价值变动净收益)\n"
        "经济含义：滚动12个月公允价值变动净收益，反映金融资产/负债估值变动对利润的影响\n"
        "符号处理/解读：正值表示公允价值上升带来收益，负值表示下跌带来损失\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于分析金融资产估值变动对利润的影响，非经常性项目"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        vcp = _get_col(
            income,
            [
                "fair_value_change_income",
                "FAIRVALUE_CHANGE_INCOME",
                "value_change_profit",
                "价值变动净收益",
                "公允价值变动收益",
            ],
        )
        if vcp is None:
            return pd.Series(dtype=float)

        series = _ttm(vcp)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    compute_batch = _batch_single_ttm_choose(
        [
            "fair_value_change_income",
            "value_change_profit",
            "价值变动净收益",
            "公允价值变动收益",
        ]
    )


__all__ = [
    # 周转率类
    "AccountReceivableTurnoverFactor",
    "AccountsPayableTurnoverDaysFactor",
    "AdjustedProfitFactor",
    "AdjustedProfitPerShareFactor",
    "AdministrationExpenseTTMFactor",
    "AssetImpairmentLossTTMFactor",
    "CapitalReserveFundPerShareFactor",
    "CashAndEquivalentsPerShareFactor",
    # 估值比率类
    "CashFlowToPriceRatioFactor",
    "CashflowPerShareTTMFactor",
    "EBITDAFactor",
    "EBITFactor",
    # EPS
    "EPSFactor",
    "EPSTTMFactor",
    "FinancialAssetsFactor",
    "FinancialExpenseTTMFactor",
    "FinancialLiabilityFactor",
    "FinancingCashGrowthRateFactor",
    "GoodsSaleCashTTMFactor",
    # 利润率类
    "GrossIncomeRatioFactor",
    "GrossProfitMarginPctFactor",
    "GrossProfitTTMFactor",
    "IncNetProfitYOYFactor",
    "IncOpProfitYOYFactor",
    "IncReturnFactor",
    "IncRevenueYOYFactor",
    "IncTotalRevenueYOYFactor",
    "InterestCarryCurrentLiabilityFactor",
    # 资产负债类
    "InterestFreeCurrentLiabilityFactor",
    "InventoryTurnoverDaysFactor",
    "InventoryTurnoverFactor",
    "LongTermPredictedEarningsGrowthFactor",
    "NetAssetGrowthRateFactor",
    "NetAssetPerShareFactor",
    "NetAssetsPerShareFactor",
    "NetDebtFactor",
    "NetFinanceCashFlowTTMFactor",
    "NetInterestExpenseFactor",
    "NetInvestCashFlowTTMFactor",
    "NetOperateCashFlowPerShareFactor",
    "NetOperateCashFlowTTMFactor",
    "NetOperateCashflowGrowthRateFactor",
    "NetProfitMarginPctFactor",
    "NetProfitRatioFactor",
    "NetProfitTTMFactor",
    # TTM 类基础因子
    "NetWorkingCapitalFactor",
    "NonOperatingNetProfitTTMFactor",
    "NonRecurringGainLossFactor",
    "NpParentCompanyOwnersTTMFactor",
    # 现金流比率
    "OCFTOOpProfitFactor",
    "OCFTORevenueFactor",
    "OperateNetIncomeFactor",
    "OperatingAssetsFactor",
    "OperatingCostTTMFactor",
    "OperatingCycleFactor",
    "OperatingLiabilityFactor",
    "OperatingProfitPerShareFactor",
    "OperatingProfitPerShareTTMFactor",
    "OperatingProfitTTMFactor",
    "OperatingRevenuePerShareFactor",
    "OperatingRevenuePerShareTTMFactor",
    "OperatingRevenueTTMFactor",
    "PEGFactor",
    "PredictedEarningsToPriceRatioFactor",
    "RNOATTMFactor",
    "ROAEBITTTMFactor",
    "ROAPctFactor",
    "ROATTMFactor",
    # ROE/ROA/ROIC
    "ROEFactor",
    "ROEPctFactor",
    "ROICTTMFactor",
    "RetainedEarningsFactor",
    "RetainedEarningsPerShareFactor",
    "RetainedProfitPerShareFactor",
    "SaleExpenseTTMFactor",
    "SalesToPriceRatioFactor",
    # 预测类
    "ShortTermPredictedEarningsGrowthFactor",
    "SurplusReserveFundPerShareFactor",
    # 成长因子扩展
    "TotalAssetGrowthRateFactor",
    "TotalAssetTurnoverFactor",
    "TotalOperatingCostPerShareFactor",
    "TotalOperatingCostTTMFactor",
    "TotalOperatingRevenuePerShareFactor",
    # 每股因子扩展
    "TotalOperatingRevenuePerShareTTMFactor",
    "TotalOperatingRevenueTTMFactor",
    "TotalProfitGrowthRateFactor",
    "TotalProfitTTMFactor",
    "ValueChangeProfitTTMFactor",
]
