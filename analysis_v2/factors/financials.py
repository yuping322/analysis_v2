"""
基础财务因子模块
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.fin_cache import (
    _col_cache,
    _df_key,
    _norm_balance_cache,
    _norm_cashflow_cache,
    _norm_income_cache,
    _ttm_cache,
)
from typing import ClassVar

from ..core.utils import calc_ttm, safe_divide
from ..data._error import API_EXCEPTIONS
from .base import FactorBase, FactorComputeError, FactorRegistry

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


class _SerialComputeBatchMixin:
    """串行 compute_batch + 逐股票日志 + 超时，用于定位卡住的股票。"""

    _symbol_timeout = 120

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from concurrent.futures import ThreadPoolExecutor
        from concurrent.futures import TimeoutError as FutureTimeoutError

        total = len(symbols)
        logger.debug("  [%s] serial compute %d symbols [debug mode]", self.name, total)

        results = {}
        errors = []

        for i, sym in enumerate(symbols, 1):
            logger.debug("    [%s] computing '%s' (%d/%d)", self.name, sym, i, total)
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(self.compute, sym, end_date=end_date, **kwargs)
                try:
                    results[sym] = fut.result(timeout=self._symbol_timeout)
                except API_EXCEPTIONS as e:
                    logger.warning("    [%s] '%s' FAILED: %s", self.name, sym, e)
                    results[sym] = pd.Series(dtype=float)
                    errors.append({"symbol": sym, "error": str(e)})
                except FutureTimeoutError:
                    logger.error(
                        "    [%s] '%s' TIMEOUT after %ds",
                        self.name,
                        sym,
                        self._symbol_timeout,
                    )
                    fut.cancel()
                    results[sym] = pd.Series(dtype=float)
                    errors.append({"symbol": sym, "error": "TIMEOUT"})
                except Exception as e:
                    logger.error("    [%s] '%s' ERROR: %s", self.name, sym, e)
                    results[sym] = pd.Series(dtype=float)
                    errors.append({"symbol": sym, "error": str(e)})

        if self.error_policy == "strict" and errors:
            raise FactorComputeError(
                f"Factor '{self.name}' compute failed: {errors[0]['error']}"
            )
        if errors and self.error_policy == "tolerant":
            logger.warning(
                "  [%s] %d/%d errors (tolerant). First: %s",
                self.name,
                len(errors),
                total,
                errors[:3],
            )

        series_list = []
        for symbol, series in results.items():
            if isinstance(series, pd.Series):
                s = series.rename(symbol)
            else:
                s = pd.Series(series, name=symbol)
            dups = s.index.duplicated(keep="last")
            if dups.any():
                s = s[~dups]
            series_list.append(s)

        if not series_list:
            return pd.DataFrame()

        concatenated = pd.concat(series_list, axis=1, sort=False)
        dups = concatenated.index.duplicated(keep="last")
        if dups.any():
            concatenated = concatenated.loc[~dups]
        try:
            concatenated = concatenated.sort_index()
        except TypeError:
            pass

        if start_date:
            try:
                start_ts = pd.Timestamp(start_date)
                concatenated = concatenated.loc[concatenated.index >= start_ts]
            except Exception:
                pass

        return concatenated


@FactorRegistry.register("OperateNetIncome", aliases=["经营活动净收益"])
class OperateNetIncomeFactor(_SerialComputeBatchMixin, FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin("operate_net_income")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factor_batch._group_rolling import group_shift_n
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            include_financial=True,
            **kwargs,
        )

        pe = ctx.val("pe_ratio")
        np_ttm = ctx.fin_ttm("net_profit_parent")

        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        np_lag4 = group_shift_n(np_ttm, gl, ng, 4).to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            growth = np.where(np.abs(np_lag4) > 1e-12, np_ttm / np_lag4 - 1, np.nan)

            valid = (pe > 0) & np.isfinite(growth) & (growth > 0)
            peg = np.full_like(pe, np.nan, dtype=float)
            peg[valid] = pe[valid] / (growth[valid] * 100)

            invalid = ~valid & np.isfinite(pe)
            if np.any(invalid):
                safe = np.where(
                    np.isfinite(growth) & (growth > 0),
                    np.where(np.abs(growth) < 1e-12, 0.001, np.abs(growth)),
                    0.001,
                )
                peg[invalid] = pe[invalid] / (safe[invalid] * 100)

        return vec_to_wide(peg, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 每股因子扩展
# ============================================================================


@FactorRegistry.register(
    "account_receivable_turnover",
    aliases=["account_receivable_turnover", "应收账款周转率"],
)
class AccountReceivableTurnoverFactor(_SerialComputeBatchMixin, FactorBase):
    name = "account_receivable_turnover"
    category = "financial"
    description = "应收账款周转率 = 营业收入 / 平均应收账款"
    detail = (
        "数据来源：利润表 (income: operating_revenue)、资产负债表 (balance: accounts_receivable)\n"
        "构造/计算方法：\n1. 平均应收账款 = (本期应收账款 + 上期应收账款) / 2\n2. 应收账款周转率 = 营业收入 / 平均应收账款\n"
        "经济含义：衡量企业收回应收账款的效率，反映信用政策和回款能力\n"
        "符号处理/解读：值越高说明回款速度越快，营运能力越强；需结合行业特征判断\n"
        "缺失处理：营业收入或应收账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业应收账款管理效率，不同行业差异较大"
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

        revenue = _get_revenue(income)
        if revenue is None or "accounts_receivable" not in balance.columns:
            return pd.Series(dtype=float)

        ar = balance["accounts_receivable"].astype(float)

        common_idx = revenue.index.intersection(ar.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        ar = ar.loc[common_idx]

        avg_ar = (ar + ar.shift(1)) / 2
        result = safe_divide(revenue, avg_ar)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        ar = ctx.fin("accounts_receivable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        ar_lag1 = group_shift_n(ar, gl, ng, 1).to_numpy(dtype=float)
        avg_ar = np.where(np.isnan(ar_lag1), ar, (ar + ar_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ar) > 1e-12, revenue / avg_ar, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "accounts_payable_turnover_days",
    aliases=["accounts_payable_turnover_days", "应付账款周转天数"],
)
class AccountsPayableTurnoverDaysFactor(_SerialComputeBatchMixin, FactorBase):
    name = "accounts_payable_turnover_days"
    category = "financial"
    description = "应付账款周转天数 = 360 / (营业成本 / 平均应付账款)"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: accounts_payable)\n"
        "构造/计算方法：\n1. 平均应付账款 = (本期应付账款 + 上期应付账款) / 2\n2. 应付账款周转率 = 营业成本 / 平均应付账款\n3. 应付账款周转天数 = 360 / 应付账款周转率\n"
        "经济含义：衡量企业支付供应商款项的平均天数\n"
        "符号处理/解读：天数越长说明企业占用供应商资金能力越强，但过长可能影响供应链关系\n"
        "缺失处理：营业成本或应付账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业应付账款管理能力和供应链议价能力"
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
            "operating_cost" not in income.columns
            or "accounts_payable" not in balance.columns
        ):
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        ap = balance["accounts_payable"].astype(float)

        common_idx = cost.index.intersection(ap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        ap = ap.loc[common_idx]

        avg_ap = (ap + ap.shift(1)) / 2
        turnover = safe_divide(cost, avg_ap)
        result = safe_divide(360, turnover)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        ap = ctx.fin("accounts_payable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        ap_lag1 = group_shift_n(ap, gl, ng, 1).to_numpy(dtype=float)
        avg_ap = np.where(np.isnan(ap_lag1), ap, (ap + ap_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover = np.where(np.abs(avg_ap) > 1e-12, cost / avg_ap, np.nan)
            result = np.where(np.abs(turnover) > 1e-12, 360 / turnover, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("adjusted_profit", aliases=["adjusted_profit", "扣非净利润"])
class AdjustedProfitFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        adjusted = ctx.fin("adjusted_net_profit")
        result = np.where(np.isnan(adjusted), ctx.fin("net_profit"), adjusted)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "adjusted_profit_per_share", aliases=["adjusted_profit_per_share", "每股扣非净利润"]
)
class AdjustedProfitPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        adjusted = ctx.fin("adjusted_net_profit")
        if np.all(np.isnan(adjusted)):
            adjusted = ctx.fin("net_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, adjusted / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "administration_expense_ttm",
    aliases=["administration_expense_ttm", "管理费用TTM"],
)
class AdministrationExpenseTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("admin_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "asset_impairment_loss_ttm",
    aliases=["asset_impairment_loss_ttm", "资产减值损失TTM"],
)
class AssetImpairmentLossTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        loss = ctx.fin_ttm("asset_impairment_loss")
        result = np.abs(loss)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("capital_reserve_fund_per_share", aliases=["每股资本公积金"])
class CapitalReserveFundPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        capital_reserve = ctx.fin("capital_reserve")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, capital_reserve / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "cash_and_equivalents_per_share", aliases=["每股现金及现金等价物余额"]
)
class CashAndEquivalentsPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cash = ctx.fin("cash_equivalents")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(total_shares) > 1e-12, cash / total_shares, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        pcf = ctx.val("pcf_ratio")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(pcf) > 1e-12, 1.0 / pcf, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("cashflow_per_share_ttm", aliases=["每股现金流量净额"])
class CashflowPerShareTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_cashflow = ctx.fin_ttm("net_increase_cash")
        if np.all(np.isnan(net_cashflow)):
            net_cashflow = ctx.fin_ttm("operating_cash_flow")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, net_cashflow / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ebit",
    aliases=["ebit", "EBIT", "息税前利润"],
)
class EBITFactor(FactorBase):
    name = "ebit"
    category = "financial"
    description = "息税前利润 = 净利润 + 所得税费用 + 利息支出"
    detail = (
        "数据来源：利润表 (income: net_profit, income_tax_expense, interest_expense)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. EBIT = 净利润 + 所得税费用 + 利息支出\n2. 当所得税或利息支出缺失时，默认取0\n"
        "经济含义：息税前利润，衡量企业不考虑资本结构和税负的盈利能力\n"
        "符号处理/解读：正值表示经营盈利足以覆盖利息和税负；负值表示经营亏损\n"
        "缺失处理：净利润缺失时返回空序列；利息支出和所得税费用默认为0\n"
        "使用场景/局限：用于比较不同资本结构企业的盈利能力，是计算利息覆盖倍数的基础"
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

        net_profit = income["net_profit"].astype(float)

        tax = (
            income["income_tax_expense"].astype(float)
            if "income_tax_expense" in income.columns
            else 0
        )
        interest = (
            income["interest_expense"].astype(float)
            if "interest_expense" in income.columns
            else 0
        )

        result = net_profit + tax + interest

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        tax = ctx.fin("income_tax_expense")
        interest = ctx.fin("interest_expense")
        result = (
            net_profit + np.nan_to_num(tax, nan=0.0) + np.nan_to_num(interest, nan=0.0)
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ebitda",
    aliases=["ebitda", "EBITDA", "息税折旧摊销前利润"],
)
class EBITDAFactor(FactorBase):
    name = "ebitda"
    category = "financial"
    description = "息税折旧摊销前利润 = 息税前利润(EBIT) + 折旧 + 摊销"
    detail = (
        "数据来源：利润表 (income: net_profit, income_tax_expense, interest_expense, depreciation, amortization)\n"
        "构造/计算方法：\n1. EBIT = 净利润 + 所得税费用 + 利息支出\n2. EBITDA = EBIT + 折旧 + 摊销\n3. 折旧/摊销缺失时取0\n"
        "经济含义：息税折旧摊销前利润，近似于经营活动产生的现金流\n"
        "符号处理/解读：正值表示企业产生正向经营现金流潜力\n"
        "缺失处理：净利润缺失时返回空序列；折旧/摊销数据可能不完整，缺失时默认为0\n"
        "使用场景/局限：广泛用于企业估值（EV/EBITDA），适用于资本密集型行业"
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

        net_profit = income["net_profit"].astype(float)
        tax = (
            income["income_tax_expense"].astype(float)
            if "income_tax_expense" in income.columns
            else 0
        )
        interest = (
            income["interest_expense"].astype(float)
            if "interest_expense" in income.columns
            else 0
        )

        ebit = net_profit + tax + interest

        depreciation = 0
        if "depreciation" in income.columns:
            depreciation = income["depreciation"].astype(float)
        elif "fixed_assets_depreciation" in income.columns:
            depreciation = income["fixed_assets_depreciation"].astype(float)

        amortization = 0
        if "amortization" in income.columns:
            amortization = income["amortization"].astype(float)
        elif "long_term_deferred_expense" in income.columns:
            amortization = income["long_term_deferred_expense"].astype(float)

        result = ebit + depreciation + amortization

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        tax = ctx.fin("income_tax_expense")
        interest = ctx.fin("interest_expense")
        ebit = (
            net_profit + np.nan_to_num(tax, nan=0.0) + np.nan_to_num(interest, nan=0.0)
        )
        depreciation = ctx.fin("depreciation")
        if np.all(np.isnan(depreciation)):
            depreciation = ctx.fin("fixed_assets_depreciation")
        amortization = ctx.fin("amortization")
        if np.all(np.isnan(amortization)):
            amortization = ctx.fin("long_term_deferred_expense")
        result = (
            ebit
            + np.nan_to_num(depreciation, nan=0.0)
            + np.nan_to_num(amortization, nan=0.0)
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        eps = ctx.fin("eps")
        net_profit = ctx.fin("net_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            eps_calc = np.where(
                np.abs(total_shares) > 1e-12, net_profit / total_shares, np.nan
            )
        result = np.where(np.isnan(eps), eps_calc, eps)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("eps_ttm", aliases=["每股收益TTM"])
class EPSTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        np_parent_ttm = ctx.fin_ttm("net_profit_parent")
        if np.all(np.isnan(np_parent_ttm)):
            np_parent_ttm = ctx.fin_ttm("net_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, np_parent_ttm / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("financial_assets", aliases=["金融资产"])
class FinancialAssetsFactor(FactorBase):
    name = "financial_assets"
    category = "financial"
    description = "金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资"
    detail = (
        "数据来源：资产负债表 (balance: cash_equivalents, trading_financial_assets, notes_receivable, interest_receivable, dividends_receivable, available_for_sale_financial_assets, held_to_maturity_investments)\n"
        "构造/计算方法：\n1. 金融资产 = 货币资金 + 交易性金融资产 + 应收票据 + 应收利息 + 应收股利 + 可供出售金融资产 + 持有至到期投资\n2. 各字段逐一查找累加，缺失的字段不纳入\n"
        "经济含义：企业持有的金融类资产总额，区别于生产经营用资产\n"
        "符号处理/解读：值越高金融资产配置越多，需结合企业性质判断合理性\n"
        "缺失处理：无任何可用字段时返回空序列；部分字段缺失时不纳入累加\n"
        "使用场景/局限：用于区分经营资产与金融资产，是计算净经营资产(NOA)的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["cash_equivalents", "MONETARYFUNDS", "monetary_fund", "货币资金"],
            ["trading_financial_assets", "TRADE_FINASSET", "交易性金融资产"],
            ["notes_receivable", "NOTE_RECE", "应收票据"],
            ["interest_receivable", "INTEREST_RECE", "应收利息"],
            ["dividends_receivable", "DIVIDEND_RECE", "应收股利"],
            [
                "available_for_sale_financial_assets",
                "AVAILABLE_SALE_FINASSET",
                "可供出售金融资产",
            ],
            ["held_to_maturity_investments", "HOLD_MATURITY_INVEST", "持有至到期投资"],
        ]:
            col = _get_col(balance, candidates)
            if col is not None:
                components.append(col)

        if not components:
            return pd.Series(dtype=float)

        series = pd.concat(components, axis=1).sum(axis=1)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = (
            np.nan_to_num(ctx.fin("cash_equivalents"), nan=0.0)
            + np.nan_to_num(ctx.fin("trading_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("notes_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("interest_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("dividends_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("available_for_sale_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("held_to_maturity_investments"), nan=0.0)
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "financial_expense_ttm",
    aliases=["financial_expense_ttm", "财务费用TTM"],
)
class FinancialExpenseTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("financial_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("financial_liability", aliases=["金融负债"])
class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability"
    category = "financial"
    description = "金融负债 = (流动负债合计-无息流动负债)+(长期借款+应付债券)"
    detail = (
        "数据来源：资产负债表 (balance: current_liabilities, long_term_debt, bonds_payable)、无息流动负债因子\n"
        "构造/计算方法：\n1. 带息流动负债 = 流动负债合计 - 无息流动负债\n2. 长期借款 = 长期借款字段（若有）\n3. 应付债券 = 应付债券字段（若有）\n4. 金融负债 = 带息流动负债 + 长期借款 + 应付债券\n"
        "经济含义：企业带息负债总额（金融负债），即需要支付利息的负债部分\n"
        "符号处理/解读：值越高财务杠杆越大，偿债压力越大\n"
        "缺失处理：流动负债或无息流动负债数据缺失时返回空序列\n"
        "使用场景/局限：用于区分经营负债与金融负债，计算净金融负债"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(
            balance,
            [
                "current_liabilities",
                "total_current_liabilities",
                "流动负债合计",
                "流动负债",
            ],
        )
        if current_liability is None:
            return pd.Series(dtype=float)

        ifcl_factor = FactorRegistry.get("interest_free_current_liability")
        if ifcl_factor is None:
            return pd.Series(dtype=float)

        ifcl = ifcl_factor.compute(symbol, end_date=None, **kwargs)

        long_term_loan = _get_col(
            balance, ["long_term_debt", "LONG_LOAN", "long_term_loan", "长期借款"]
        )
        bonds_payable = _get_col(balance, ["bonds_payable", "BOND_PAYABLE", "应付债券"])

        interest_debt = current_liability.copy()
        if not ifcl.empty:
            common_idx1 = current_liability.index.intersection(ifcl.index)
            if len(common_idx1) > 0:
                interest_debt.loc[common_idx1] = (
                    current_liability.loc[common_idx1] - ifcl.loc[common_idx1]
                )

        long_term_debt = pd.Series(dtype=float, index=current_liability.index)
        if long_term_loan is not None:
            long_term_debt = long_term_debt.add(long_term_loan, fill_value=0)
        if bonds_payable is not None:
            long_term_debt = long_term_debt.add(bonds_payable, fill_value=0)

        series = interest_debt.add(long_term_debt, fill_value=0)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        current_liab = ctx.fin("current_liabilities")
        ifcl = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        interest_debt = current_liab - ifcl
        long_term_debt = np.nan_to_num(
            ctx.fin("long_term_debt"), nan=0.0
        ) + np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        result = interest_debt + long_term_debt
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "financing_cash_growth_rate", aliases=["筹资活动现金流量净额增长率"]
)
class FinancingCashGrowthRateFactor(FactorBase):
    name = "financing_cash_growth_rate"
    category = "financial"
    description = "筹资活动现金流量净额增长率 = 过去12个月筹资现金流量净额 / 4季度前的12个月筹资现金流量净额 - 1"
    detail = (
        "数据来源：筹资活动现金流量净额TTM因子 (net_finance_cash_flow_ttm)\n"
        "构造/计算方法：\n1. 筹资现金流TTM同比增长率 = (本期筹资现金流TTM / 4季度前筹资现金流TTM) - 1\n"
        "经济含义：筹资活动现金流的年度增长率\n"
        "符号处理/解读：正值表示筹资现金流增长，可能意味着外部融资增加\n"
        "缺失处理：依赖因子数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业外部融资活动的变化趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        fcf_ttm_factor = FactorRegistry.get("net_finance_cash_flow_ttm")
        if fcf_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        fcf_ttm = fcf_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if fcf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(fcf_ttm, fcf_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        fcf_ttm_factor = FactorRegistry.get("net_finance_cash_flow_ttm")
        result_df = fcf_ttm_factor.compute_batch(
            symbols, end_date=end_date, _ctx=ctx, **kwargs
        )
        daily = ctx.daily
        dates = pd.to_datetime(daily["date"])
        syms = daily["symbol"].to_numpy()
        out = {}
        for sym in symbols:
            mask = syms == sym
            if mask.any():
                sym_dates = dates[mask]
                if sym in result_df.columns:
                    fcf_series = result_df[sym].reindex(sym_dates)
                else:
                    fcf_series = pd.Series(np.full(mask.sum(), np.nan), index=sym_dates)
                growth = safe_divide(fcf_series, fcf_series.shift(4)) - 1
                out[sym] = growth
            else:
                out[sym] = pd.Series(dtype=float)
        frame = pd.DataFrame(out)
        _start = start_date or (ctx.start_date if hasattr(ctx, "start_date") else None)
        if _start and not frame.empty:
            frame = frame.loc[frame.index >= pd.Timestamp(_start)]
        _count = kwargs.get("count") or (ctx.count if hasattr(ctx, "count") else None)
        if _count and not frame.empty:
            frame = frame.tail(int(_count))
        return frame


@FactorRegistry.register(
    "goods_sale_and_service_render_cash_ttm",
    aliases=["goods_sale_and_service_render_cash_ttm", "销售商品提供劳务收到的现金TTM"],
)
class GoodsSaleCashTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("goods_sale_cash")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "gross_income_ratio",
    aliases=["毛利率"],
)
class GrossIncomeRatioFactor(FactorBase):
    name = "gross_income_ratio"
    category = "financial"
    description = "销售毛利率 = (营业收入 - 营业成本) / 营业收入"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue, operating_cost)，经_normalize_income标准化\n"
        "构造/计算方法：\n1. 毛利 = 营业收入 - 营业成本\n2. 毛利率 = (营业收入 - 营业成本) / 营业收入\n3. 单季计算，非TTM\n"
        "经济含义：销售毛利率，衡量企业产品/服务的初始盈利能力\n"
        "符号处理/解读：值在0-1之间，越高越好；负值表示成本倒挂\n"
        "缺失处理：营收或成本数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业定价能力和成本控制，行业间差异较大"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None or "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)

        result = safe_divide(revenue - cost, revenue)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        cost = ctx.fin("operating_cost")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12, (revenue - cost) / revenue, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        cost = ctx.fin("operating_cost")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12, (revenue - cost) / revenue * 100, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("gross_profit_ttm", aliases=["毛利TTM"])
class GrossProfitTTMFactor(FactorBase):
    name = "gross_profit_ttm"
    category = "financial"
    description = "毛利TTM = (营业收入 - 营业成本) 过去4季度求和"
    detail = (
        "数据来源：利润表 (income: total_revenue/operating_revenue, operating_cost)\n"
        "构造/计算方法：\n1. 单季毛利 = 营业收入 - 营业成本\n2. 毛利TTM = Σ(最近4个季度毛利)\n"
        "经济含义：滚动12个月毛利总额\n"
        "符号处理/解读：正值表示有正的毛利，越高盈利能力越强\n"
        "缺失处理：营收或成本数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业年度盈利规模，消除季节性波动"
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
        cost = _get_col(income, ["operating_cost", "营业成本"])

        if revenue is None or cost is None:
            return pd.Series(dtype=float)

        gross_profit = revenue - cost
        series = _ttm(gross_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin_ttm("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin_ttm("operating_revenue")
        cost_ttm = ctx.fin_ttm("operating_cost")
        result = revenue - cost_ttm
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_net_profit_yoy", aliases=["inc_net_profit_year_on_year", "净利润同比增长%"]
)
class IncNetProfitYOYFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_yoy("net_profit") * 100
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_op_profit_yoy",
    aliases=["inc_operation_profit_year_on_year", "营业利润同比增长%"],
)
class IncOpProfitYOYFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_yoy("operating_profit") * 100
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("inc_return", aliases=["inc_return", "ROE变化"])
class IncReturnFactor(FactorBase):
    name = "inc_return"
    category = "financial"
    description = "ROE变化（本期ROE - 去年同期ROE）"
    detail = (
        "数据来源：ROE_Pct因子 (roe_pct)\n"
        "构造/计算方法：\n1. ROE变化 = 本期ROE% - 去年同期ROE%\n2. 实现方式：roe_pct - roe_pct.shift(4)\n"
        "经济含义：ROE的变化幅度（百分点），衡量盈利能力改善或恶化\n"
        "符号处理/解读：正值表示ROE上升（盈利改善），负值表示ROE下降（盈利恶化）\n"
        "缺失处理：ROE数据不足时返回空序列\n"
        "使用场景/局限：用于分析企业盈利能力变化趋势，杜邦分析辅助指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roe_factor = FactorRegistry.get("roe_pct")
        if roe_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        fetch_count = max(count or 8, 12) + 4
        roe = roe_factor.compute(symbol, end_date=None, count=fetch_count)
        if roe.empty:
            return pd.Series(dtype=float)

        series = roe - roe.shift(4)
        series = series.dropna()

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        np_profit = ctx.fin("net_profit")
        te = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum_np = _decumulate_quarterly(np_profit, gl, ng, ctx.report_months, np.nan)
        te_lag1 = group_shift_n(te, gl, ng, 1).to_numpy(dtype=float)
        avg_eq = np.where(np.isnan(te_lag1), te, (te + te_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            roe_q = np.where(
                np.abs(avg_eq) > 1e-12, decum_np / avg_eq * 4 * 100, np.nan
            )
        roe_lag4 = group_shift_n(roe_q, gl, ng, 4).to_numpy(dtype=float)
        result = roe_q - roe_lag4
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_revenue_yoy", aliases=["inc_revenue_year_on_year", "营收同比增长%"]
)
class IncRevenueYOYFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_yoy("operating_revenue") * 100
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inc_total_revenue_yoy", aliases=["inc_total_revenue_year_on_year"]
)
class IncTotalRevenueYOYFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum = _decumulate_quarterly(revenue, gl, ng, ctx.report_months, np.nan)
        lagged = group_shift_n(decum, gl, ng, 4).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(lagged) > 1e-12,
                (decum - lagged) / np.abs(lagged) * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("interest_carry_current_liability", aliases=["带息流动负债"])
class InterestCarryCurrentLiabilityFactor(FactorBase):
    name = "interest_carry_current_liability"
    category = "financial"
    description = "带息流动负债 = 流动负债合计 - 无息流动负债"
    detail = (
        "数据来源：资产负债表 (balance: current_liabilities)、无息流动负债因子\n"
        "构造/计算方法：\n1. 带息流动负债 = 流动负债合计 - 无息流动负债\n"
        "经济含义：带息流动负债，即短期负债中需要支付利息的部分\n"
        "符号处理/解读：值越高短期有息负债越多，短期偿债压力越大\n"
        "缺失处理：流动负债或无息流动负债数据缺失时返回空序列\n"
        "使用场景/局限：用于短期偿债能力分析和有息负债结构分析"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        current_liability = _get_col(
            balance,
            [
                "current_liabilities",
                "total_current_liabilities",
                "流动负债合计",
                "流动负债",
            ],
        )
        if current_liability is None:
            return pd.Series(dtype=float)

        ifcl_factor = FactorRegistry.get("interest_free_current_liability")
        if ifcl_factor is None:
            return pd.Series(dtype=float)

        ifcl = ifcl_factor.compute(symbol, end_date=None, **kwargs)
        if ifcl.empty:
            return pd.Series(dtype=float)

        common_idx = current_liability.index.intersection(ifcl.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = current_liability.loc[common_idx] - ifcl.loc[common_idx]

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        current_liab = ctx.fin("current_liabilities")
        ifcl = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        result = current_liab - ifcl
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("interest_free_current_liability", aliases=["无息流动负债"])
class InterestFreeCurrentLiabilityFactor(FactorBase):
    name = "interest_free_current_liability"
    category = "financial"
    description = "无息流动负债 = 应付票据+应付账款+预收账款+应交税费+应付利息+其他应付款+其他流动负债"
    detail = (
        "数据来源：资产负债表 (balance: notes_payable, accounts_payable, advance_receipts/contract_liability, tax_payable, interest_payable, other_payable, other_current_liability)\n"
        "构造/计算方法：\n1. 无息流动负债 = 应付票据 + 应付账款 + 预收账款/合同负债 + 应交税费 + 应付利息 + 其他应付款 + 其他流动负债\n2. 各字段逐一查找累加\n"
        "经济含义：企业无须支付利息的流动负债总额（经营负债），主要来自供应链占款\n"
        "符号处理/解读：值越高无息负债占用资金越多，说明企业对上下游议价能力强\n"
        "缺失处理：无任何可用字段时返回空序列\n"
        "使用场景/局限：用于分析企业营运资金管理和供应链议价能力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        components = []
        for candidates in [
            ["notes_payable", "NOTE_PAYABLE", "应付票据"],
            ["accounts_payable", "ACCOUNTS_PAYABLE", "应付账款"],
            [
                "advance_receipts",
                "contract_liability",
                "CONTRACT_LIAB",
                "预收账款",
                "合同负债",
            ],
            ["tax_payable", "TAX_PAYABLE", "应交税费"],
            ["interest_payable", "应付利息"],
            ["other_payable", "其他应付款"],
            ["other_current_liability", "其他流动负债"],
        ]:
            col = _get_col(balance, candidates)
            if col is not None:
                components.append(col)

        if not components:
            return pd.Series(dtype=float)

        series = pd.concat(components, axis=1).sum(axis=1)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inventory_turnover",
    aliases=["inventory_turnover", "存货周转率"],
)
class InventoryTurnoverFactor(FactorBase):
    name = "inventory_turnover"
    category = "financial"
    description = "存货周转率 = 营业成本 / 平均存货(两期简单平均)"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: inventory)\n"
        "构造/计算方法：\n1. 平均存货 = (本期存货 + 上期存货) / 2\n2. 存货周转率 = 营业成本 / 平均存货\n"
        "经济含义：存货周转率，衡量企业存货管理效率\n"
        "符号处理/解读：值越高存货周转越快，意味着存货变现能力强；过高可能暗示缺货风险\n"
        "缺失处理：营业成本或存货数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业存货管理效率，不同行业差异大（如零售业高周转）"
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

        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        result = safe_divide(cost, avg_inventory)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        inventory = ctx.fin("inventory")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        inv_lag1 = group_shift_n(inventory, gl, ng, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inventory_turnover_days_q",
    aliases=["inventory_turnover_days_q", "存货周转天数"],
)
class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days_q"
    category = "financial"
    description = "存货周转天数(单季) = 365 / 存货周转率"
    detail = (
        "数据来源：利润表 (income: operating_cost)、资产负债表 (balance: inventory)\n"
        "构造/计算方法：\n1. 平均存货 = (本期存货 + 上期存货) / 2\n2. 存货周转率 = 营业成本 / 平均存货\n3. 存货周转天数 = 365 / 存货周转率\n"
        "经济含义：存货周转天数，衡量存货从入库到销售的平均天数\n"
        "符号处理/解读：天数越短存货周转越快；不同行业差异显著\n"
        "缺失处理：营业成本或存货数据缺失时返回空序列\n"
        "使用场景/局限：用于分析存货变现速度和资金占用效率"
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

        if "operating_cost" not in income.columns or "inventory" not in balance.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        turnover = safe_divide(cost, avg_inventory)
        result = safe_divide(365, turnover)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        inventory = ctx.fin("inventory")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        inv_lag1 = group_shift_n(inventory, gl, ng, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            turnover = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
            result = np.where(np.abs(turnover) > 1e-12, 365 / turnover, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_asset_growth_rate", aliases=["净资产增长率"])
class NetAssetGrowthRateFactor(FactorBase):
    name = "net_asset_growth_rate"
    category = "financial"
    description = "净资产增长率 = (当季股东权益 / 3季度前股东权益) - 1"
    detail = (
        "数据来源：资产负债表 (balance: total_equity/股东权益合计)\n"
        "构造/计算方法：\n1. 净资产增长率 = (本期股东权益 / 3季度前股东权益) - 1\n2. 实现方式：total_equity / total_equity.shift(3) - 1\n"
        "经济含义：净资产的季度环比增长率（滚动3季度），反映企业净资产积累速度\n"
        "符号处理/解读：正值表示净资产增长，负值表示净资产下降\n"
        "缺失处理：净资产数据不足3个季度时返回空序列\n"
        "使用场景/局限：用于分析企业内生积累和资本充实度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        total_equity = _get_col(balance, ["total_equity", "股东权益合计", "净资产"])
        if total_equity is None:
            return pd.Series(dtype=float)

        series = safe_divide(total_equity, total_equity.shift(3)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("net_asset_per_share", aliases=["每股净资产_pershare"])
class NetAssetPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        parent_equity = ctx.fin("equity_parent")
        if np.all(np.isnan(parent_equity)):
            parent_equity = ctx.fin("total_equity")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, parent_equity / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_assets_per_share", aliases=["net_assets", "每股净资产", "BPS"]
)
class NetAssetsPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        total_equity = ctx.fin("total_equity")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                total_equity / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_debt", aliases=["净债务"])
class NetDebtFactor(FactorBase):
    name = "net_debt"
    category = "financial"
    description = "净债务 = 总债务 - 期末现金及现金等价物余额"
    detail = (
        "数据来源：资产负债表 (balance: short_term_loan, long_term_debt, bonds_payable, cash_equivalents)\n"
        "构造/计算方法：\n1. 总债务 = 短期借款 + 长期借款 + 应付债券\n2. 净债务 = 总债务 - 货币资金\n"
        "经济含义：企业净负债，即带息债务扣除现金后的净额\n"
        "符号处理/解读：正值表示净负债状态，负值表示净现金状态（现金充裕覆盖全部债务）\n"
        "缺失处理：债务或现金数据缺失时返回空序列\n"
        "使用场景/局限：用于评估企业真实偿债能力和财务弹性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        short_term_loan = _get_col(balance, ["short_term_loan", "短期借款"])
        long_term_loan = _get_col(
            balance, ["long_term_debt", "LONG_LOAN", "long_term_loan", "长期借款"]
        )
        bonds_payable = _get_col(balance, ["bonds_payable", "BOND_PAYABLE", "应付债券"])

        components = []
        if short_term_loan is not None:
            components.append(short_term_loan)
        if long_term_loan is not None:
            components.append(long_term_loan)
        if bonds_payable is not None:
            components.append(bonds_payable)

        if not components:
            return pd.Series(dtype=float)

        total_debt = pd.concat(components, axis=1).sum(axis=1)

        cash = _get_col(
            balance,
            ["cash_equivalents", "cash_and_equivalents", "monetary_fund", "货币资金"],
        )
        if cash is None:
            return pd.Series(dtype=float)

        common_idx = total_debt.index.intersection(cash.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = total_debt.loc[common_idx] - cash.loc[common_idx]

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        short_term_loan = np.nan_to_num(ctx.fin("short_term_loan"), nan=0.0)
        long_term_loan = np.nan_to_num(ctx.fin("long_term_debt"), nan=0.0)
        bonds_payable = np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        cash = ctx.fin("cash_equivalents")
        result = short_term_loan + long_term_loan + bonds_payable - cash
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_finance_cash_flow_ttm", aliases=["筹资活动现金流量净额TTM"]
)
class NetFinanceCashFlowTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("financing_cash_flow")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            include_analyst=True,
            **kwargs,
        )
        f_eps = ctx.analyst("eps_mean")
        a_eps = ctx.fin("eps")
        last_actual_valid = a_eps.copy()
        growth = np.full_like(f_eps, np.nan, dtype=float)
        valid = (
            ~np.isnan(f_eps)
            & ~np.isnan(last_actual_valid)
            & (np.abs(last_actual_valid) > 1e-10)
        )
        growth[valid] = (f_eps[valid] - last_actual_valid[valid]) / np.abs(
            last_actual_valid[valid]
        )
        return vec_to_wide(growth, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        f_eps_current = ctx.analyst("eps_mean")
        f_eps_next = ctx.analyst("eps_max")
        growth = np.full_like(f_eps_current, np.nan, dtype=float)
        valid = (
            ~np.isnan(f_eps_current)
            & ~np.isnan(f_eps_next)
            & (np.abs(f_eps_current) > 1e-10)
        )
        growth[valid] = (f_eps_next[valid] - f_eps_current[valid]) / np.abs(
            f_eps_current[valid]
        )
        return vec_to_wide(growth, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        f_eps = ctx.analyst("eps_mean")
        result = np.where(ctx.close > 1e-10, f_eps / ctx.close, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_interest_expense", aliases=["净利息费用"])
class NetInterestExpenseFactor(FactorBase):
    name = "net_interest_expense"
    category = "financial"
    description = "净利息费用 = 利息支出 - 利息收入"
    detail = (
        "数据来源：利润表 (income: interest_expense/利息支出, interest_income/利息收入)\n"
        "构造/计算方法：\n1. 净利息费用 = 利息支出 - 利息收入\n"
        "经济含义：企业净利息费用，反映了融资成本减去利息收入后的净额\n"
        "符号处理/解读：正值表示净利息支出（融资成本为主），负值表示净利息收入（现金充裕型）\n"
        "缺失处理：利息支出或利息收入字段缺失时返回空序列\n"
        "使用场景/局限：用于分析企业融资成本和现金管理效益"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        interest_expense = _get_col(income, ["interest_expense", "利息支出"])
        interest_income = _get_col(income, ["interest_income", "利息收入"])

        if interest_expense is None or interest_income is None:
            return pd.Series(dtype=float)

        series = interest_expense - interest_income

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        interest_expense = ctx.fin("interest_expense")
        interest_income = ctx.fin("interest_income")
        result = interest_expense - interest_income
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_invest_cash_flow_ttm", aliases=["投资活动现金流量净额TTM"]
)
class NetInvestCashFlowTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("invest_cash_flow")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_per_share",
    aliases=["net_operate_cash_flow_per_share", "每股经营现金流"],
)
class NetOperateCashFlowPerShareFactor(FactorBase):
    name = "net_operate_cash_flow_per_share"
    category = "financial"
    description = "每股经营活动净现金流 = 经营活动产生的现金流量净额 / 总股本"
    detail = (
        "数据来源：现金流量表 (cashflow: operating_cash_flow)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股经营活动净现金流 = 经营活动现金流量净额 / 总股本\n"
        "经济含义：每股经营活动净现金流，衡量每股的现金创造能力\n"
        "符号处理/解读：正值表示每股经营现金流为正，持续正值说明造血能力强\n"
        "缺失处理：经营现金流或总股本缺失时返回空序列\n"
        "使用场景/局限：用于评估每股现金流质量，是利润质量的验证指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )

        ocf = None
        cashflow_df = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        if not cashflow_df.empty:
            ocf = _get_col(
                cashflow_df,
                [
                    "经营活动产生的现金流量净额",
                    "net_operate_cash_flow",
                    "经营活动现金流量净额",
                    "operating_cash_flow",
                    "operating_cf",
                ],
            )

        if ocf is None:
            return pd.Series(dtype=float)

        total_shares = _get_total_shares(income_df, balance_df)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = ocf.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(ocf.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        ocf = ctx.fin("operating_cash_flow")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                ocf / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_ttm",
    aliases=["net_operate_cash_flow_ttm", "经营活动净现金流TTM"],
)
class NetOperateCashFlowTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("operating_cash_flow")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cashflow_growth_rate", aliases=["经营活动现金流量净额增长率"]
)
class NetOperateCashflowGrowthRateFactor(FactorBase):
    name = "net_operate_cashflow_growth_rate"
    category = "financial"
    description = "经营活动现金流量净额增长率 = (今年OCF_TTM / 去年OCF_TTM) - 1"
    detail = (
        "数据来源：经营活动净现金流TTM因子 (net_operate_cash_flow_ttm)\n"
        "构造/计算方法：\n1. OCF_TTM同比增长率 = (本期经营现金流TTM / 4季度前经营现金流TTM) - 1\n"
        "经济含义：经营活动现金流的年度增长率\n"
        "符号处理/解读：正值表示经营现金流增长，企业造血能力增强\n"
        "缺失处理：依赖因子数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业现金流成长性，是盈利增长质量的验证指标"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ocf_ttm_factor = FactorRegistry.get("net_operate_cash_flow_ttm")
        if ocf_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        ocf_ttm = ocf_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if ocf_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(ocf_ttm, ocf_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        ocf_ttm = ctx.fin_ttm("operating_cash_flow")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        ocf_lag4 = group_shift_n(ocf_ttm, gl, ng, 4).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(ocf_lag4) > 1e-12,
                ocf_ttm / ocf_lag4 - 1,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12,
                net_profit / revenue * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_profit_margin_q",
    aliases=["net_profit_margin_q", "净利率(单季)"],
)
class NetProfitRatioFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12,
                net_profit / revenue,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_profit_ttm",
    aliases=["net_profit_ttm", "净利润TTM"],
)
class NetProfitTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        adjusted_np = ctx.fin_ttm("adjusted_net_profit")
        parent_np = ctx.fin_ttm("net_profit_parent")
        net_profit = ctx.fin_ttm("net_profit")
        result = np.where(np.isnan(adjusted_np), parent_np, adjusted_np)
        result = np.where(np.isnan(result), net_profit, result)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("net_working_capital", aliases=["净运营资本"])
class NetWorkingCapitalFactor(FactorBase):
    name = "net_working_capital"
    category = "financial"
    description = "净运营资本 = 流动资产 - 流动负债"
    detail = (
        "数据来源：资产负债表 (balance: current_assets, current_liabilities)\n"
        "构造/计算方法：\n1. 净运营资本 = 流动资产合计 - 流动负债合计\n"
        "经济含义：净营运资本，衡量企业短期偿债能力和运营资金充裕度\n"
        "符号处理/解读：正值表示营运资金充裕，短期偿债能力强；负值可能面临流动性压力\n"
        "缺失处理：流动资产或流动负债数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业短期偿债能力和流动性风险"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        current_assets = _get_col(
            balance,
            ["total_current_assets", "current_assets", "流动资产合计", "流动资产"],
        )
        current_liabilities = _get_col(
            balance,
            [
                "current_liabilities",
                "total_current_liabilities",
                "流动负债合计",
                "流动负债",
            ],
        )

        if current_assets is None or current_liabilities is None:
            return pd.Series(dtype=float)

        common_idx = current_assets.index.intersection(current_liabilities.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = current_assets.loc[common_idx] - current_liabilities.loc[common_idx]

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        current_assets = ctx.fin("total_current_assets")
        current_liabilities = ctx.fin("current_liabilities")
        result = current_assets - current_liabilities
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("non_operating_net_profit_ttm", aliases=["营业外收支净额TTM"])
class NonOperatingNetProfitTTMFactor(FactorBase):
    name = "non_operating_net_profit_ttm"
    category = "financial"
    description = "营业外收支净额TTM（过去4季度求和）"
    detail = (
        "数据来源：利润表 (income: non_operating_net_profit/营业外收支净额，或 non_operating_income - non_operating_expense)\n"
        "构造/计算方法：\n1. 营业外收支净额 = 营业外收入 - 营业外支出\n2. TTM营业外收支净额 = Σ(最近4个季度营业外收支净额)\n3. 优先取净额字段，否则手动计算\n"
        "经济含义：滚动12个月营业外收支净额，反映非经常性项目对利润的影响\n"
        "符号处理/解读：正值表示营业外净收益，负值表示营业外净损失\n"
        "缺失处理：所有相关字段均缺失时返回空序列\n"
        "使用场景/局限：用于分析非经常性项目对利润的影响规模和持续性"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        non_op = _get_col(income, ["non_operating_net_profit", "营业外收支净额"])
        if non_op is None:
            non_op_income = _get_col(income, ["non_operating_income", "营业外收入"])
            non_op_expense = _get_col(income, ["non_operating_expense", "营业外支出"])
            if non_op_income is not None and non_op_expense is not None:
                non_op = non_op_income - non_op_expense
        if non_op is None:
            return pd.Series(dtype=float)

        series = _ttm(non_op)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        non_op = ctx.fin("non_operating_net_profit")
        non_op_income = ctx.fin("non_operating_income")
        non_op_expense = ctx.fin("non_operating_expense")
        non_op_calc = non_op_income - non_op_expense
        non_op_combined = np.where(np.isnan(non_op), non_op_calc, non_op)
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import (
            _decumulate_quarterly,
        )
        from analysis_v2.factor_batch._group_rolling import (
            rolling_sum as _rsum,
        )

        decum = _decumulate_quarterly(
            non_op_combined, gl, ng, ctx.report_months, np.nan
        )
        result = _rsum(decum, gl, 4, 4)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("non_recurring_gain_loss", aliases=["非经常性损益"])
class NonRecurringGainLossFactor(FactorBase):
    name = "non_recurring_gain_loss"
    category = "financial"
    description = "非经常性损益 = 归母净利润 - 扣非净利润"
    detail = (
        "数据来源：利润表 (income: net_profit_parent, adjusted_net_profit)\n"
        "构造/计算方法：\n1. 非经常性损益 = 归母净利润 - 扣非净利润\n"
        "经济含义：非经常性损益金额，即归母净利润中非核心业务产生的部分\n"
        "符号处理/解读：正值表示非经常性收益增加了利润，负值表示非经常性损失减少了利润\n"
        "缺失处理：归母净利润或扣非净利润缺失时返回空序列\n"
        "使用场景/局限：用于分析利润质量，非经常性损益过高说明利润质量差"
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

        deducted = _get_col(
            income,
            [
                "adjusted_net_profit",
                "扣除非经常性损益后的净利润",
                "扣非净利润",
            ],
        )

        if np_parent is None or deducted is None:
            return pd.Series(dtype=float)

        common_idx = np_parent.index.intersection(deducted.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = np_parent.loc[common_idx] - deducted.loc[common_idx]

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        np_parent = ctx.fin("net_profit_parent")
        deducted = ctx.fin("adjusted_net_profit")
        result = np_parent - deducted
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "np_parent_company_owners_ttm", aliases=["归属于母公司股东的净利润TTM"]
)
class NpParentCompanyOwnersTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("net_profit_parent")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ocf_to_op_profit", aliases=["ocf_to_operating_profit", "经营现金流/营业利润"]
)
class OCFTOOpProfitFactor(FactorBase):
    name = "ocf_to_op_profit"
    category = "financial"
    description = "经营现金流/营业利润"
    detail = (
        "数据来源：利润表 (income: operating_profit)、现金流量表 (cashflow: operating_cash_flow)\n"
        "构造/计算方法：\n1. 经营现金流/营业利润 = 经营活动现金流 / 营业利润\n2. 当营业利润缺失时回退到净利润\n"
        "经济含义：经营现金流对营业利润的覆盖倍数，衡量利润的现金保障程度\n"
        "符号处理/解读：值>1表示利润有足额现金支撑，利润质量高；<1表示利润含金量差\n"
        "缺失处理：营业利润/净利润缺失时返回空序列；经营现金流不可用时返回NaN\n"
        "使用场景/局限：用于评估利润质量，甄别有利润无现金的情况"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        op_profit = _get_col(income, ["operating_profit", "营业利润"])
        if op_profit is None:
            op_profit = _get_col(income, ["net_profit", "净利润"])
        if op_profit is None:
            return pd.Series(dtype=float)

        ocf = None
        try:
            cashflow = self.data_source.get_financial(
                symbol, table="cashflow", period="quarterly"
            )
            if not cashflow.empty:
                ocf = _get_col(
                    cashflow,
                    [
                        "经营活动产生的现金流量净额",
                        "net_operate_cash_flow",
                        "经营活动现金流量净额",
                        "operating_cash_flow",
                    ],
                )
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=op_profit.index)

        series = safe_divide(ocf, op_profit)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        ocf = ctx.fin("operating_cash_flow")
        op_profit = ctx.fin("operating_profit")
        op_profit = np.where(np.isnan(op_profit), ctx.fin("net_profit"), op_profit)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(op_profit) > 1e-12,
                ocf / op_profit,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ocf_to_revenue", aliases=["ocf_to_revenue", "经营现金流/营收"]
)
class OCFTORevenueFactor(FactorBase):
    name = "ocf_to_revenue"
    category = "financial"
    description = "经营现金流/营业收入"
    detail = (
        "数据来源：利润表 (income: revenue)、现金流量表 (cashflow: operating_cash_flow)\n"
        "构造/计算方法：\n1. 经营现金流/营收 = 经营活动现金流 / 营业收入\n"
        "经济含义：经营现金流占营收比例，衡量单位营收的现金回收能力\n"
        "符号处理/解读：值越高营收转化为现金的能力越强；负值意味着营收未产生正向现金流\n"
        "缺失处理：营收数据缺失时返回空序列；经营现金流不可用时返回NaN\n"
        "使用场景/局限：用于分析营收的现金质量，辅助判断应收账款管理效率"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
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

        ocf = None
        try:
            cashflow = self.data_source.get_financial(
                symbol, table="cashflow", period="quarterly"
            )
            if not cashflow.empty:
                ocf = _get_col(
                    cashflow,
                    [
                        "经营活动产生的现金流量净额",
                        "net_operate_cash_flow",
                        "经营活动现金流量净额",
                        "operating_cash_flow",
                    ],
                )
        except Exception as e:
            logger.warning(f"cashflow fetch failed: {e}")

        if ocf is None:
            ocf = pd.Series(np.nan, index=revenue.index)

        series = safe_divide(ocf, revenue)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        ocf = ctx.fin("operating_cash_flow")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue) > 1e-12,
                ocf / revenue,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_assets", aliases=["经营性资产"])
class OperatingAssetsFactor(FactorBase):
    name = "operating_assets"
    category = "financial"
    description = "经营性资产 = 总资产 - 金融资产"
    detail = (
        "数据来源：资产负债表 (balance: total_assets)、金融资产因子 (financial_assets)\n"
        "构造/计算方法：\n1. 经营性资产 = 总资产 - 金融资产\n"
        "经济含义：经营性资产，企业从事生产经营活动所需的资产总额\n"
        "符号处理/解读：值越高经营资产规模越大，反映实体经营投入\n"
        "缺失处理：总资产或金融资产因子缺失时返回空序列\n"
        "使用场景/局限：用于区分经营资产与金融资产，是计算净经营资产的基础"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])
        if total_assets is None:
            return pd.Series(dtype=float)

        fa_factor = FactorRegistry.get("financial_assets")
        if fa_factor is None:
            return pd.Series(dtype=float)

        financial_assets = fa_factor.compute(symbol, end_date=None, **kwargs)
        if financial_assets.empty:
            return pd.Series(dtype=float)

        common_idx = total_assets.index.intersection(financial_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = total_assets.loc[common_idx] - financial_assets.loc[common_idx]

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        total_assets = ctx.fin("total_assets")
        financial_assets = (
            np.nan_to_num(ctx.fin("cash_equivalents"), nan=0.0)
            + np.nan_to_num(ctx.fin("trading_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("notes_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("interest_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("dividends_receivable"), nan=0.0)
            + np.nan_to_num(ctx.fin("available_for_sale_financial_assets"), nan=0.0)
            + np.nan_to_num(ctx.fin("held_to_maturity_investments"), nan=0.0)
        )
        result = total_assets - financial_assets
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_cost_ttm", aliases=["营业成本TTM"])
class OperatingCostTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("operating_cost")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_cycle",
    aliases=["营业周期"],
)
class OperatingCycleFactor(FactorBase):
    name = "operating_cycle"
    category = "financial"
    description = "营业周期 = 存货周转天数 + 应收账款周转天数"
    detail = (
        "数据来源：利润表 (income: operating_cost, revenue)、资产负债表 (balance: inventory, accounts_receivable)\n"
        "构造/计算方法：\n1. 存货周转率 = 营业成本 / 平均存货\n2. 存货周转天数 = 365 / 存货周转率\n3. 应收账款周转率 = 营业收入 / 平均应收账款\n4. 应收账款周转天数 = 365 / 应收账款周转率\n5. 营业周期 = 存货周转天数 + 应收账款周转天数\n"
        "经济含义：营业周期，企业从采购存货到销售回款的平均天数\n"
        "符号处理/解读：天数越短资金周转越快，营运效率越高；天数越长资金占用越久\n"
        "缺失处理：营业成本、存货或应收账款数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业营运资金管理效率，不同行业差异大"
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

        required_income = {"operating_cost"}
        required_balance = {"inventory", "accounts_receivable"}
        if not required_income.issubset(set(income.columns)):
            return pd.Series(dtype=float)
        if not required_balance.issubset(set(balance.columns)):
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        inventory = balance["inventory"].astype(float)
        ar = balance["accounts_receivable"].astype(float)

        common_idx = cost.index.intersection(inventory.index).intersection(ar.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        revenue = revenue.loc[common_idx]
        inventory = inventory.loc[common_idx]
        ar = ar.loc[common_idx]

        avg_inventory = (inventory + inventory.shift(1)) / 2
        avg_ar = (ar + ar.shift(1)) / 2

        inv_turnover = safe_divide(cost, avg_inventory)
        ar_turnover = safe_divide(revenue, avg_ar)

        inv_days = safe_divide(365, inv_turnover)
        ar_days = safe_divide(365, ar_turnover)

        result = inv_days + ar_days

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        cost = ctx.fin("operating_cost")
        revenue = ctx.fin("total_revenue")
        if np.all(np.isnan(revenue)):
            revenue = ctx.fin("operating_revenue")
        inventory = ctx.fin("inventory")
        ar = ctx.fin("accounts_receivable")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        inv_lag1 = group_shift_n(inventory, gl, ng, 1).to_numpy(dtype=float)
        ar_lag1 = group_shift_n(ar, gl, ng, 1).to_numpy(dtype=float)
        avg_inv = np.where(np.isnan(inv_lag1), inventory, (inventory + inv_lag1) / 2)
        avg_ar = np.where(np.isnan(ar_lag1), ar, (ar + ar_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_turnover = np.where(np.abs(avg_inv) > 1e-12, cost / avg_inv, np.nan)
            ar_turnover = np.where(np.abs(avg_ar) > 1e-12, revenue / avg_ar, np.nan)
            inv_days = np.where(
                np.abs(inv_turnover) > 1e-12, 365 / inv_turnover, np.nan
            )
            ar_days = np.where(np.abs(ar_turnover) > 1e-12, 365 / ar_turnover, np.nan)
            result = inv_days + ar_days
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_liability", aliases=["经营性负债"])
class OperatingLiabilityFactor(FactorBase):
    name = "operating_liability"
    category = "financial"
    description = "经营性负债 = 总负债 - 金融负债"
    detail = (
        "数据来源：资产负债表 (balance: total_liability)、金融负债因子 (financial_liability)\n"
        "构造/计算方法：\n1. 经营性负债 = 总负债 - 金融负债\n"
        "经济含义：经营性负债，企业经营活动中自然形成的负债（如应付账款、预收款项）\n"
        "符号处理/解读：值越高经营性负债越多，说明企业占用上下游资金能力强\n"
        "缺失处理：总负债或金融负债因子缺失时返回空序列\n"
        "使用场景/局限：用于区分经营负债与金融负债，评估企业真实杠杆水平"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        total_liability = _get_col(balance, ["total_liability", "负债合计", "总负债"])
        if total_liability is None:
            return pd.Series(dtype=float)

        fl_factor = FactorRegistry.get("financial_liability")
        if fl_factor is None:
            return pd.Series(dtype=float)

        financial_liability = fl_factor.compute(symbol, end_date=None, **kwargs)
        if financial_liability.empty:
            return pd.Series(dtype=float)

        common_idx = total_liability.index.intersection(financial_liability.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = total_liability.loc[common_idx] - financial_liability.loc[common_idx]

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        total_liability = ctx.fin("total_liabilities")
        current_liab = ctx.fin("current_liabilities")
        ifcl = (
            ctx.fin("notes_payable")
            + ctx.fin("accounts_payable")
            + ctx.fin("advance_receipts")
            + ctx.fin("contract_liability")
            + ctx.fin("tax_payable")
            + ctx.fin("interest_payable")
            + ctx.fin("other_payable")
            + ctx.fin("other_current_liability")
        )
        interest_debt = current_liab - ifcl
        long_term_debt = np.nan_to_num(
            ctx.fin("long_term_debt"), nan=0.0
        ) + np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        financial_liability = interest_debt + long_term_debt
        result = total_liability - financial_liability
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 估值比率类因子
# ============================================================================


@FactorRegistry.register("operating_profit_per_share", aliases=["每股营业利润"])
class OperatingProfitPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        op_profit = ctx.fin("operating_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                op_profit / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_profit_per_share_ttm", aliases=["每股营业利润TTM"])
class OperatingProfitPerShareTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        op_profit_ttm = ctx.fin_ttm("operating_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, op_profit_ttm / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_profit_ttm",
    aliases=["operating_profit_ttm", "营业利润TTM"],
)
class OperatingProfitTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("operating_profit")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_revenue_per_share", aliases=["operating_revenue_per_share", "每股营收"]
)
class OperatingRevenuePerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("operating_revenue")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                np.where(
                    np.isnan(revenue),
                    ctx.fin("total_revenue") / total_shares,
                    revenue / total_shares,
                ),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("operating_revenue_per_share_ttm", aliases=["每股营业收入TTM"])
class OperatingRevenuePerShareTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue_ttm = ctx.fin_ttm("operating_revenue")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                np.where(
                    np.isnan(revenue_ttm),
                    ctx.fin_ttm("total_revenue") / total_shares,
                    revenue_ttm / total_shares,
                ),
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_revenue_ttm",
    aliases=["operating_revenue_ttm", "营业收入TTM"],
)
class OperatingRevenueTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin_ttm("operating_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.isnan(revenue), ctx.fin_ttm("total_revenue"), revenue)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("retained_earnings", aliases=["留存收益"])
class RetainedEarningsFactor(FactorBase):
    name = "retained_earnings"
    category = "financial"
    description = "留存收益 = 盈余公积金 + 未分配利润"
    detail = (
        "数据来源：资产负债表 (balance: surplus_reserve/surplus_reserve_fund/盈余公积金, undistributed_profit/UNASSIGN_RPOFIT/未分配利润)\n"
        "构造/计算方法：\n1. 留存收益 = 盈余公积金 + 未分配利润\n"
        "经济含义：企业历年累计留存收益总额（来自利润的累积）\n"
        "符号处理/解读：正值表示累计盈利留存，是分红的基础\n"
        "缺失处理：两个字段均缺失时返回空序列；单个字段缺失时另一个单独纳入\n"
        "使用场景/局限：用于评估企业内生积累和分红潜力"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if balance.empty:
            return pd.Series(dtype=float)

        surplus_reserve = _get_col(
            balance, ["surplus_reserve", "surplus_reserve_fund", "盈余公积金"]
        )
        undistributed_profit = _get_col(
            balance, ["undistributed_profit", "UNASSIGN_RPOFIT", "未分配利润"]
        )

        if surplus_reserve is None and undistributed_profit is None:
            return pd.Series(dtype=float)

        components = []
        if surplus_reserve is not None:
            components.append(surplus_reserve)
        if undistributed_profit is not None:
            components.append(undistributed_profit)

        series = pd.concat(components, axis=1).sum(axis=1)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        surplus_reserve = ctx.fin("surplus_reserve")
        undistributed_profit = ctx.fin("undistributed_profit")
        result = np.nansum([surplus_reserve, undistributed_profit], axis=0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("retained_earnings_per_share", aliases=["每股留存收益"])
class RetainedEarningsPerShareFactor(FactorBase):
    name = "retained_earnings_per_share"
    category = "financial"
    description = "每股留存收益 = 留存收益 / 总股本"
    detail = (
        "数据来源：留存收益因子 (retained_earnings)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股留存收益 = 留存收益 / 总股本\n"
        "经济含义：每股留存收益\n"
        "符号处理/解读：值越高每股留存积累越多\n"
        "缺失处理：留存收益因子或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估企业内生积累"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        re_factor = FactorRegistry.get("retained_earnings")
        if re_factor is None:
            return pd.Series(dtype=float)

        retained_earnings = re_factor.compute(symbol, end_date=None, **kwargs)
        if retained_earnings.empty:
            return pd.Series(dtype=float)

        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        total_shares = _get_total_shares(income, balance)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = retained_earnings.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(
            retained_earnings.loc[common_idx], total_shares.loc[common_idx]
        )

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        surplus_reserve = ctx.fin("surplus_reserve")
        undistributed_profit = ctx.fin("undistributed_profit")
        total_shares = ctx.fin("total_shares")
        retained_earnings = np.nansum([surplus_reserve, undistributed_profit], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12, retained_earnings / total_shares, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("retained_profit_per_share", aliases=["每股未分配利润"])
class RetainedProfitPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        undistributed_profit = ctx.fin("undistributed_profit")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                undistributed_profit / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "rnoa_ttm",
    aliases=["rnoa_ttm", "RNOA"],
)
class RNOATTMFactor(FactorBase):
    name = "rnoa_ttm"
    category = "financial"
    description = "净经营资产收益率(TTM) = TTM经营利润 / 平均净经营资产"
    detail = (
        "数据来源：利润表 (income: total_profit/net_profit)、资产负债表 (balance: total_assets, current_liabilities)\n"
        "构造/计算方法：\n1. 净经营资产(NOA) ≈ 总资产 - 流动负债\n2. TTM经营利润 = Σ(最近4个季度经营利润)\n3. 平均NOA = (本期NOA + 4季度前NOA) / 2\n4. RNOA = TTM经营利润 / 平均NOA\n"
        "经济含义：净经营资产收益率(RNOA)，衡量经营资产创造利润的效率\n"
        "符号处理/解读：值越高经营资产盈利效率越高\n"
        "缺失处理：利润或资产数据不足4个季度时返回空序列\n"
        "使用场景/局限：用于分析经营活动盈利效率，杜邦分析核心指标"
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

        if "total_profit" in income.columns:
            operating_profit = income["total_profit"].astype(float)
        elif "net_profit" in income.columns:
            operating_profit = income["net_profit"].astype(float)
        else:
            return pd.Series(dtype=float)

        if (
            "total_assets" not in balance.columns
            or "current_liabilities" not in balance.columns
        ):
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        current_liabilities = balance["current_liabilities"].astype(float)

        common_idx = operating_profit.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        operating_profit = operating_profit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]
        current_liabilities = current_liabilities.loc[common_idx]

        # Standard approximation: NOA ≈ Total Assets - Current Liabilities
        net_operating_assets = total_assets - current_liabilities

        ttm_op_profit = _ttm(operating_profit)
        avg_noa = (net_operating_assets + net_operating_assets.shift(4)) / 2
        result = safe_divide(ttm_op_profit, avg_noa)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        total_assets = ctx.fin("total_assets")
        current_liabilities = ctx.fin("current_liabilities")
        net_operating_assets = total_assets - current_liabilities
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import (
            group_shift_n,
        )

        ttm_op_profit = ctx.fin_ttm("total_profit")
        noa_lag4 = group_shift_n(net_operating_assets, gl, ng, 4).to_numpy(dtype=float)
        avg_noa = np.where(
            np.isnan(noa_lag4),
            net_operating_assets,
            (net_operating_assets + noa_lag4) / 2,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_noa) > 1e-12, ttm_op_profit / avg_noa, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roa_ebit_ttm",
)
class ROAEBITTTMFactor(FactorBase):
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

        ttm_ebit = _ttm(ebit)
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_ebit, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        ttm_ebit = ctx.fin_ttm("total_profit")
        assets_lag4 = group_shift_n(total_assets, gl, ng, 4).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag4), total_assets, (total_assets + assets_lag4) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_assets) > 1e-12, ttm_ebit / avg_assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        assets_lag1 = group_shift_n(total_assets, gl, ng, 1).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag1), total_assets, (total_assets + assets_lag1) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_assets) > 1e-12,
                net_profit / avg_assets * 4 * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roa_ttm",
    aliases=["roa_ttm", "ROA", "总资产收益率"],
)
class ROATTMFactor(FactorBase):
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

        ttm_profit = _ttm(net_profit)
        avg_assets = (total_assets + total_assets.shift(4)) / 2
        result = safe_divide(ttm_profit, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        ttm_profit = ctx.fin_ttm("net_profit")
        assets_lag4 = group_shift_n(total_assets, gl, ng, 4).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag4), total_assets, (total_assets + assets_lag4) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_assets) > 1e-12, ttm_profit / avg_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roe",
    aliases=["roe", "ROE", "净资产收益率"],
)
class ROEFactor(FactorBase):
    name = "roe"
    category = "financial"
    description = "净资产收益率 = 净利润 / 平均净资产"
    detail = (
        "数据来源：利润表 (income: net_profit)、资产负债表 (balance: total_equity/equity_parent)\n"
        "构造/计算方法：\n1. 平均净资产 = (本期净资产 + 上期净资产) / 2\n2. ROE = 净利润 / 平均净资产\n"
        "经济含义：净资产收益率，衡量股东权益的回报水平\n"
        "符号处理/解读：值越高股东回报越好，是巴菲特最看重的指标之一\n"
        "缺失处理：净利润或净资产缺失时返回空序列\n"
        "使用场景/局限：核心盈利指标，用于衡量企业为股东创造价值的能力"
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

        net_profit = _get_col(income, ["net_profit", "净利润"])
        if net_profit is None:
            return pd.Series(dtype=float)

        equity = _get_col(
            balance, ["total_equity", "equity_parent", "归属于母公司股东的权益"]
        )
        if equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        equity = equity.loc[common_idx]

        avg_equity = (equity + equity.shift(1)) / 2
        result = safe_divide(net_profit, avg_equity)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        equity = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        equity_lag1 = group_shift_n(equity, gl, ng, 1).to_numpy(dtype=float)
        avg_equity = np.where(np.isnan(equity_lag1), equity, (equity + equity_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_equity) > 1e-12, net_profit / avg_equity, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        equity = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        equity_lag1 = group_shift_n(equity, gl, ng, 1).to_numpy(dtype=float)
        avg_equity = np.where(np.isnan(equity_lag1), equity, (equity + equity_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_equity) > 1e-12,
                net_profit / avg_equity * 4 * 100,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("roe_q", aliases=["roe_q", "ROE_Q", "季度ROE"])
class ROEQFactor(FactorBase):
    name = "roe_q"
    category = "financial"
    description = "季度ROE（年化）= 单季归母净利润 * 4 / 平均净资产"
    detail = (
        "数据来源：利润表 (income: net_profit_parent)、资产负债表 (balance: total_equity/equity_parent)\n"
        "构造/计算方法：\n"
        "1. 单季归母净利润 = 去累计化处理（Q1直接取值，Q2/Q3/Q4 = 当期累计值 - 上期累计值）\n"
        "2. 平均净资产 = (本期净资产 + 上期净资产) / 2\n"
        "3. ROE_Q = 单季归母净利润 × 4 / 平均净资产（年化）\n"
        "经济含义：季度净资产收益率（年化），反映单季度股东权益回报水平\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景：用于分析季度盈利波动，较TTM指标更灵敏"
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

        net_profit = _get_col(
            income,
            [
                "net_profit_parent",
                "归属于母公司股东的净利润",
                "归母净利润",
                "net_profit",
                "净利润",
            ],
        )
        if net_profit is None:
            return pd.Series(dtype=float)

        equity = _get_col(
            balance, ["total_equity", "equity_parent", "归属于母公司股东的权益"]
        )
        if equity is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(equity.index)
        if len(common_idx) < 1:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        equity = equity.loc[common_idx]

        is_q1 = net_profit.index.month == 3
        single_q_np = net_profit.diff()
        single_q_np[is_q1] = net_profit[is_q1]

        avg_equity = (equity + equity.shift(1)) / 2
        result = safe_divide(single_q_np, avg_equity) * 4

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        np_profit = ctx.fin("net_profit_parent")
        te = ctx.fin("total_equity")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum_np = _decumulate_quarterly(np_profit, gl, ng, ctx.report_months, np.nan)
        te_lag1 = group_shift_n(te, gl, ng, 1).to_numpy(dtype=float)
        avg_eq = np.where(np.isnan(te_lag1), te, (te + te_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_eq) > 1e-12, decum_np / avg_eq * 4, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("roa_q", aliases=["roa_q", "ROA_Q", "季度ROA"])
class ROAQFactor(FactorBase):
    name = "roa_q"
    category = "financial"
    description = "季度ROA（年化）= 单季净利润 * 4 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: net_profit)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n"
        "1. 单季净利润 = 去累计化处理（Q1直接取值，Q2/Q3/Q4 = 当期累计值 - 上期累计值）\n"
        "2. 平均总资产 = (本期总资产 + 上期总资产) / 2\n"
        "3. ROA_Q = 单季净利润 × 4 / 平均总资产（年化）\n"
        "经济含义：季度总资产收益率（年化），反映单季度资产回报水平\n"
        "缺失处理：数据不足时返回空序列\n"
        "使用场景：用于分析季度盈利波动，较TTM指标更灵敏"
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

        net_profit = _get_col(
            income,
            ["net_profit", "净利润", "net_profit_parent", "归属于母公司股东的净利润"],
        )
        if net_profit is None:
            return pd.Series(dtype=float)

        total_assets = _get_col(balance, ["total_assets", "资产总计", "总资产"])
        if total_assets is None:
            return pd.Series(dtype=float)

        common_idx = net_profit.index.intersection(total_assets.index)
        if len(common_idx) < 1:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        is_q1 = net_profit.index.month == 3
        single_q_np = net_profit.diff()
        single_q_np[is_q1] = net_profit[is_q1]

        avg_assets = (total_assets + total_assets.shift(1)) / 2
        result = safe_divide(single_q_np, avg_assets) * 4

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        np_profit = ctx.fin("net_profit")
        ta = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import (
            _decumulate_quarterly,
            group_shift_n,
        )

        decum_np = _decumulate_quarterly(np_profit, gl, ng, ctx.report_months, np.nan)
        ta_lag1 = group_shift_n(ta, gl, ng, 1).to_numpy(dtype=float)
        avg_ta = np.where(np.isnan(ta_lag1), ta, (ta + ta_lag1) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ta) > 1e-12, decum_np / avg_ta * 4, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roic_ttm",
    aliases=["roic_ttm", "ROIC", "投入资本回报率"],
)
class ROICTTMFactor(FactorBase):
    name = "roic_ttm"
    category = "financial"
    description = "投入资本回报率(TTM) = TTM息前税后利润 / 平均投入资本"
    detail = (
        "数据来源：利润表 (income: total_profit)、资产负债表 (balance: total_equity, total_liabilities, accounts_payable)\n"
        "构造/计算方法：\n1. 投入资本 = 净资产 + 总负债 - 应付账款\n2. 平均投入资本 = (本期投入资本 + 4季度前投入资本) / 2\n3. TTM息前税后利润 = Σ(最近4个季度利润总额)\n4. ROIC_TTM = TTM利润总额 / 平均投入资本\n"
        "经济含义：投入资本回报率(TTM)，衡量企业全部投入资本的回报效率\n"
        "符号处理/解读：值越高资本使用效率越好，通常>WACC表示创造价值\n"
        "缺失处理：利润或资本数据不足4个季度时返回空序列\n"
        "使用场景/局限：用于评估企业真实价值创造能力，是衡量护城河的重要指标"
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
            or "total_equity" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ebit = income["total_profit"].astype(float)
        total_equity = balance["total_equity"].astype(float)
        total_liabilities = balance.get(
            "total_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        accounts_payable = balance.get(
            "accounts_payable", pd.Series(0.0, index=balance.index)
        ).astype(float)

        common_idx = ebit.index.intersection(total_equity.index).intersection(
            total_liabilities.index
        )
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ebit = ebit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]
        total_liabilities = total_liabilities.loc[common_idx]
        accounts_payable = accounts_payable.loc[common_idx]

        invested_capital = total_equity + total_liabilities - accounts_payable
        avg_invested_capital = (invested_capital + invested_capital.shift(4)) / 2

        ttm_ebit = _ttm(ebit)
        result = safe_divide(ttm_ebit, avg_invested_capital)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        equity = ctx.fin("total_equity")
        liabilities = ctx.fin("total_liabilities")
        accounts_payable = ctx.fin("accounts_payable")
        invested_capital = equity + liabilities - accounts_payable
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        ttm_ebit = ctx.fin_ttm("total_profit")
        ic_lag4 = group_shift_n(invested_capital, gl, ng, 4).to_numpy(dtype=float)
        avg_ic = np.where(
            np.isnan(ic_lag4), invested_capital, (invested_capital + ic_lag4) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ic) > 1e-12, ttm_ebit / avg_ic, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("sale_expense_ttm", aliases=["销售费用TTM"])
class SaleExpenseTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("sale_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "development_expenditure",
    aliases=["development_expenditure", "研发支出"],
)
class DevelopmentExpenditureTTMFactor(FactorBase):
    name = "development_expenditure"
    category = "financial"
    description = "研发支出TTM = 最近4个季度研发支出之和"
    detail = (
        "数据来源：利润表 (income: research_expense/研发费用/rd_expense/开发支出)\n"
        "构造/计算方法：\n1. TTM研发支出 = Σ(最近4个季度研发支出)\n"
        "经济含义：滚动12个月研发支出总额，反映企业研发投入规模\n"
        "符号处理/解读：正值表示研发支出，值越高研发投入越大\n"
        "缺失处理：数据缺失时返回空序列\n"
        "使用场景/局限：用于费用分析和研发投入评估"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if income.empty:
            return pd.Series(dtype=float)

        expense = _get_col(
            income, ["research_expense", "研发费用", "rd_expense", "开发支出"]
        )
        if expense is None:
            return pd.Series(dtype=float)

        series = _ttm(expense)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("research_expense")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 成长因子扩展
# ============================================================================


@FactorRegistry.register("surplus_reserve_fund_per_share", aliases=["每股盈余公积金"])
class SurplusReserveFundPerShareFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        surplus = ctx.fin("surplus_reserve")
        total_shares = ctx.fin("total_shares")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_shares) > 1e-12,
                surplus / total_shares,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "total_asset_turnover",
    aliases=["total_asset_turnover", "总资产周转率"],
)
class TotalAssetTurnoverFactor(FactorBase):
    name = "total_asset_turnover"
    category = "financial"
    description = "总资产周转率 = 营业收入 / 平均总资产"
    detail = (
        "数据来源：利润表 (income: operating_revenue/total_revenue)、资产负债表 (balance: total_assets)\n"
        "构造/计算方法：\n1. 平均总资产 = (本期总资产 + 上期总资产) / 2\n2. 总资产周转率 = 营业收入 / 平均总资产\n"
        "经济含义：总资产周转率，衡量企业每元资产产生收入的能力\n"
        "符号处理/解读：值越高资产运营效率越高；不同行业差异显著\n"
        "缺失处理：营收或总资产数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业整体运营效率，杜邦分析组成部分"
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

        revenue = _get_revenue(income)
        if revenue is None or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        assets = balance["total_assets"].astype(float)

        common_idx = revenue.index.intersection(assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        assets = assets.loc[common_idx]

        avg_assets = (assets + assets.shift(1)) / 2
        result = safe_divide(revenue, avg_assets)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        revenue = ctx.fin("operating_revenue")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        assets_lag1 = group_shift_n(total_assets, gl, ng, 1).to_numpy(dtype=float)
        avg_assets = np.where(
            np.isnan(assets_lag1), total_assets, (total_assets + assets_lag1) / 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_assets) > 1e-12, revenue / avg_assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "total_operating_cost_per_share",
    aliases=["total_operating_cost_per_share", "每股营业总成本"],
)
class TotalOperatingCostPerShareFactor(FactorBase):
    name = "total_operating_cost_per_share"
    category = "financial"
    description = "每股营业总成本 = 营业总成本 / 总股本"
    detail = (
        "数据来源：利润表 (income: total_operating_cost/营业总成本，或 operating_cost+sale_expense+admin_expense+financial_expense 手动加总)、资产负债表/利润表 (total_shares)\n"
        "构造/计算方法：\n1. 每股营业总成本 = 营业总成本 / 总股本\n2. 若无总成本字段，则手动加总：营业总成本 = 营业成本 + 销售费用 + 管理费用 + 财务费用\n"
        "经济含义：每股营业总成本\n"
        "符号处理/解读：值越高每股成本负担越重\n"
        "缺失处理：成本数据或总股本缺失时返回空序列\n"
        "使用场景/局限：用于按股数评估成本结构"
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

        total_cost = _get_col(
            income_df,
            [
                "营业总成本",
                "total_operating_cost",
            ],
        )
        if total_cost is None:
            operating_cost = _get_col(income_df, ["operating_cost", "营业成本"])
            sale_expense = _get_col(income_df, ["sale_expense", "销售费用"])
            admin_expense = _get_col(income_df, ["admin_expense", "管理费用"])
            financial_expense = _get_col(income_df, ["financial_expense", "财务费用"])

            components = []
            if operating_cost is not None:
                components.append(operating_cost)
            if sale_expense is not None:
                components.append(sale_expense)
            if admin_expense is not None:
                components.append(admin_expense)
            if financial_expense is not None:
                components.append(financial_expense)

            if not components:
                return pd.Series(dtype=float)

            total_cost = pd.concat(components, axis=1).sum(axis=1)

        total_shares = _get_total_shares(income_df, balance_df)
        if total_shares is None:
            return pd.Series(dtype=float)

        common_idx = total_cost.index.intersection(total_shares.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        series = safe_divide(total_cost.loc[common_idx], total_shares.loc[common_idx])

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("total_operating_revenue_ttm", aliases=["营业总收入TTM"])
class TotalOperatingRevenueTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.isnan(total_revenue_ttm),
                ctx.fin_ttm("operating_revenue"),
                total_revenue_ttm,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("total_profit_growth_rate", aliases=["利润总额增长率"])
class TotalProfitGrowthRateFactor(FactorBase):
    name = "total_profit_growth_rate"
    category = "financial"
    description = "利润总额增长率 = (今年利润总额TTM / 去年利润总额TTM) - 1"
    detail = (
        "数据来源：利润总额TTM因子 (total_profit_ttm)\n"
        "构造/计算方法：\n1. 利润总额TTM同比增长率 = (本期利润总额TTM / 4季度前利润总额TTM) - 1\n"
        "经济含义：利润总额的年度增长率\n"
        "符号处理/解读：正值表示利润增长\n"
        "缺失处理：依赖因子数据缺失时返回空序列\n"
        "使用场景/局限：用于分析企业税前利润增长趋势"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        tp_ttm_factor = FactorRegistry.get("total_profit_ttm")
        if tp_ttm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        tp_ttm = tp_ttm_factor.compute(symbol, end_date=None, **sub_kwargs)
        if tp_ttm.empty:
            return pd.Series(dtype=float)

        series = safe_divide(tp_ttm, tp_ttm.shift(4)) - 1

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        tp_ttm = ctx.fin_ttm("total_profit")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.factor_batch._group_rolling import group_shift_n

        tp_ttm_lag4 = group_shift_n(tp_ttm, gl, ng, 4).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(tp_ttm_lag4) > 1e-12,
                tp_ttm / tp_ttm_lag4 - 1,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("total_profit_ttm", aliases=["利润总额TTM"])
class TotalProfitTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = ctx.fin_ttm("total_profit")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("value_change_profit_ttm", aliases=["价值变动净收益TTM"])
class ValueChangeProfitTTMFactor(FactorBase):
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        vcp = ctx.fin_ttm("fair_value_change_income")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.isnan(vcp),
                ctx.fin_ttm("value_change_profit"),
                vcp,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("altman_z", aliases=["ALTMAN_Z", "AltmanZ", "Z-Score"])
class AltmanZFactor(FactorBase):
    name = "altman_z"
    category = "quality"
    description = "Altman Z-Score 破产风险评分"
    detail = (
        "数据来源：从 FactorRegistry 获取 5 个 Z-Score 子因子\n"
        "构造/计算方法：\n"
        "1. A = WorkingCapital / TotalAssets\n"
        "2. B = RetainedEarnings / TotalAssets\n"
        "3. C = EBIT / TotalAssets\n"
        "4. D = MarketCap / TotalLiabilities\n"
        "5. E = Sales / TotalAssets\n"
        "Z = 1.2*A + 1.4*B + 3.3*C + 0.6*D + 0.999*E\n"
        "经济含义：Z-Score < 1.8 表示破产风险高，> 3.0 表示安全\n"
        "缺失处理：任一子因子缺失时该时间点置为NaN\n"
    )

    _SUB_FACTOR_KEYS: ClassVar[list[str]] = [
        "net_working_capital",
        "retained_earnings",
        "ebit",
    ]
    _WEIGHTS: ClassVar[dict[str, float]] = {
        "net_working_capital": 1.2,
        "retained_earnings": 1.4,
        "ebit": 3.3,
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        series_list = []
        for key in self._SUB_FACTOR_KEYS:
            factor = FactorRegistry.get(key)
            if factor is None:
                continue
            s = factor.compute(symbol, end_date=end_date, **kwargs)
            if s.empty:
                continue
            s = s * self._WEIGHTS[key]
            series_list.append(s)

        if not series_list:
            return pd.Series(dtype=float)

        result = pd.concat(series_list, axis=1).sum(axis=1, min_count=1)

        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if not balance_raw.empty:
            balance = _normalize_balance(balance_raw)
            if (
                "total_liabilities" in balance.columns
                and "total_assets" in balance.columns
            ):
                tl = balance["total_liabilities"].astype(float)
                ta = balance["total_assets"].astype(float)

                val_df = self.data_source.get_valuation(symbol, end_date=end_date)
                if (
                    val_df is not None
                    and not val_df.empty
                    and "market_cap" in val_df.columns
                ):
                    mc = val_df["market_cap"]
                    common = mc.index.intersection(tl.index)
                    d_ratio = safe_divide(mc.loc[common], tl.loc[common]) * 0.6
                    result = result.add(d_ratio, fill_value=0)

                rev_factor = FactorRegistry.get("total_operating_revenue_ttm")
                if rev_factor is not None:
                    rev = rev_factor.compute(symbol, end_date=end_date, **kwargs)
                    if not rev.empty:
                        common = rev.index.intersection(ta.index)
                        e_ratio = safe_divide(rev.loc[common], ta.loc[common]) * 0.999
                        result = result.add(e_ratio, fill_value=0)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        df_list = []
        for key in self._SUB_FACTOR_KEYS:
            factor = FactorRegistry.get(key)
            if factor is None:
                continue
            df = factor.compute_batch(
                symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
            )
            if df.empty:
                continue
            df = df * self._WEIGHTS[key]
            df_list.append(df)

        if not df_list:
            return pd.DataFrame()

        result = pd.concat(df_list).groupby(level=0).sum(min_count=1)

        try:
            from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

            ctx = get_or_create_ctx(
                _ctx,
                symbols,
                end_date,
                start_date,
                self.data_source,
                self.min_history,
                include_financial=True,
                include_valuation=True,
                **kwargs,
            )

            if ctx.daily is not None and not ctx.daily.empty:
                mc = ctx.val("market_cap")
                tl = ctx.fin("total_liabilities")
                ta = ctx.fin("total_assets")
                rev = ctx.fin("total_revenue")

                if mc is not None and tl is not None:
                    d_part = safe_divide(mc, tl) * 0.6
                    d_df = vec_to_wide(d_part, ctx, symbols, start_date, "_d_component")
                    if d_df is not None and not d_df.empty:
                        result = result.add(d_df, fill_value=0)

                if rev is not None and ta is not None:
                    e_part = safe_divide(rev, ta) * 0.999
                    e_df = vec_to_wide(e_part, ctx, symbols, start_date, "_e_component")
                    if e_df is not None and not e_df.empty:
                        result = result.add(e_df, fill_value=0)
        except Exception:
            pass

        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date) :]
        return result


__all__ = [
    # 综合评分
    "AltmanZFactor",
    # TTM 类基础因子
    "NetWorkingCapitalFactor",
    "TotalOperatingRevenueTTMFactor",
    "OperatingProfitTTMFactor",
    "NetOperateCashFlowTTMFactor",
    "OperatingRevenueTTMFactor",
    "SaleExpenseTTMFactor",
    "DevelopmentExpenditureTTMFactor",
    "GrossProfitTTMFactor",
    "NonOperatingNetProfitTTMFactor",
    "NetInvestCashFlowTTMFactor",
    "FinancialExpenseTTMFactor",
    "AdministrationExpenseTTMFactor",
    "NetInterestExpenseFactor",
    "ValueChangeProfitTTMFactor",
    "TotalProfitTTMFactor",
    "NetFinanceCashFlowTTMFactor",
    "NetProfitTTMFactor",
    "OperateNetIncomeFactor",
    "EBITDAFactor",
    "AssetImpairmentLossTTMFactor",
    "NpParentCompanyOwnersTTMFactor",
    "OperatingCostTTMFactor",
    "NonRecurringGainLossFactor",
    "GoodsSaleCashTTMFactor",
    # 资产负债类
    "InterestFreeCurrentLiabilityFactor",
    "InterestCarryCurrentLiabilityFactor",
    "EBITFactor",
    "NetDebtFactor",
    "RetainedEarningsFactor",
    "FinancialAssetsFactor",
    "OperatingAssetsFactor",
    "FinancialLiabilityFactor",
    "OperatingLiabilityFactor",
    # 估值比率类
    "CashFlowToPriceRatioFactor",
    # 成长因子扩展
    "NetOperateCashflowGrowthRateFactor",
    "TotalProfitGrowthRateFactor",
    "FinancingCashGrowthRateFactor",
    "NetAssetGrowthRateFactor",
    "PEGFactor",
    "IncNetProfitYOYFactor",
    "IncOpProfitYOYFactor",
    "IncReturnFactor",
    "IncRevenueYOYFactor",
    "IncTotalRevenueYOYFactor",
    # 每股因子扩展
    "CashAndEquivalentsPerShareFactor",
    "SurplusReserveFundPerShareFactor",
    "RetainedProfitPerShareFactor",
    "OperatingRevenuePerShareTTMFactor",
    "NetAssetPerShareFactor",
    "RetainedEarningsPerShareFactor",
    "OperatingProfitPerShareTTMFactor",
    "EPSTTMFactor",
    "CashflowPerShareTTMFactor",
    "OperatingProfitPerShareFactor",
    "CapitalReserveFundPerShareFactor",
    "AdjustedProfitFactor",
    "AdjustedProfitPerShareFactor",
    "NetOperateCashFlowPerShareFactor",
    "OperatingRevenuePerShareFactor",
    "TotalOperatingCostPerShareFactor",
    "NetAssetsPerShareFactor",
    # 周转率类
    "AccountReceivableTurnoverFactor",
    "AccountsPayableTurnoverDaysFactor",
    "InventoryTurnoverFactor",
    "InventoryTurnoverDaysFactor",
    "TotalAssetTurnoverFactor",
    "OperatingCycleFactor",
    # 利润率类
    "GrossIncomeRatioFactor",
    "GrossProfitMarginPctFactor",
    "NetProfitMarginPctFactor",
    "NetProfitRatioFactor",
    # ROE/ROA/ROIC
    "ROEFactor",
    "ROEPctFactor",
    "ROATTMFactor",
    "ROAPctFactor",
    "ROAEBITTTMFactor",
    "ROICTTMFactor",
    "RNOATTMFactor",
    "ROEQFactor",
    "ROAQFactor",
    # 现金流比率
    "OCFTOOpProfitFactor",
    "OCFTORevenueFactor",
    # EPS
    "EPSFactor",
    # 预测类
    "ShortTermPredictedEarningsGrowthFactor",
    "LongTermPredictedEarningsGrowthFactor",
    "PredictedEarningsToPriceRatioFactor",
]
