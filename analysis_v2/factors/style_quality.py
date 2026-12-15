"""
质量因子模块 (Quality Style)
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
from ..core.utils import calc_ttm, safe_divide
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_NS = "sq"


def _calc_ttm(series: pd.Series) -> pd.Series:
    """计算TTM：使用核心工具类的去累计逻辑"""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    key = (_NS, _df_key(series), len(series))
    cached = _ttm_cache.get(key)
    if cached is not None:
        return cached
    result = calc_ttm(series)
    _ttm_cache[key] = result
    return result


def _calc_avg_q(series: pd.Series, window: int = 4) -> pd.Series:
    """计算AvgQ：过去4个季度平均"""
    if series is None or series.empty:
        return series
    return series.rolling(window=window, min_periods=window).mean()


def _apply_filter(
    result: pd.Series, end_date: str | None = None, **kwargs
) -> pd.Series:
    """应用 end_date 和 count 过滤"""
    if result.empty:
        return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result


def _get_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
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


_KNOWN_INCOME_EN_COLS = {
    "total_revenue",
    "operating_revenue",
    "operating_profit",
    "net_profit",
    "total_profit",
    "operating_cost",
    "sale_expense",
    "admin_expense",
    "financial_expense",
    "interest_expense",
    "asset_impairment_loss",
    "income_tax_expense",
    "eps",
    "adjusted_net_profit",
    "net_profit_parent",
    "invest_income_associates",
    "net_operate_income",
    "operating_tax",
    "interest_income",
    "non_operating_income",
    "non_operating_expense",
    "diluted_eps",
    "fair_value_change_income",
    "invest_income",
    "operate_net_income",
    "total_shares",
}

_KNOWN_BALANCE_EN_COLS = {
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
}


def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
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
        "净利润(归属母公司股东的净利润)": "net_profit_parent",
        "归母净利润": "net_profit_parent",
        "营业总收入": "total_revenue",
        "营业收入": "operating_revenue",
        "营业利润": "operating_profit",
        "营业成本": "operating_cost",
        "利润总额": "total_profit",
        "销售费用": "sale_expense",
        "管理费用": "admin_expense",
        "财务费用": "financial_expense",
        "利息支出": "interest_expense",
        "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense",
        "每股收益": "eps",
        "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "投资收益": "invest_income_associates",
        "营业净收益": "net_operate_income",
        "营业税金及附加": "operating_tax",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    for col in _KNOWN_INCOME_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(
            set(field_map.values())
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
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
        "股东权益合计": "total_equity",
        "流动资产合计": "current_assets",
        "流动负债合计": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable",
        "应付账款": "accounts_payable",
        "长期借款": "long_term_debt",
        "固定资产": "fixed_assets",
        "货币资金": "cash_equivalents",
        "应付票据": "notes_payable",
        "应收票据": "notes_receivable",
        "预收账款": "advance_receipts",
        "合同负债": "contract_liability",
        "非流动负债合计": "non_current_liabilities",
        "非流动资产合计": "non_current_assets",
        "预付账款": "prepayments",
        "应付债券": "bonds_payable",
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns:
                df[new] = df[new].fillna(mapped)
            else:
                df[new] = mapped
    for col in _KNOWN_BALANCE_EN_COLS:
        if col in df.columns and col not in df.columns.intersection(
            set(field_map.values())
        ):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    result = df.sort_index()
    _norm_balance_cache[key] = result
    return result


_SQ_CASHFLOW_MAP = {
    "operating_cf": "net_operate_cash_flow",
    "investing_cf": "net_invest_cash_flow",
    "financing_cf": "net_financing_cash_flow",
    "goods_service_cash": "goods_service_cash",
}


def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    key = (_NS, _df_key(df), len(df))
    cached = _norm_cashflow_cache.get(key)
    if cached is not None:
        return cached
    df = df.copy()
    field_map = {
        "经营活动产生的现金流量净额": "net_operate_cash_flow",
        "销售商品、提供劳务收到的现金": "goods_service_cash",
    }
    for old, new in field_map.items():
        if old in df.columns:
            df[new] = pd.to_numeric(df[old], errors="coerce")
    for en_col, norm_col in _SQ_CASHFLOW_MAP.items():
        if en_col in df.columns and norm_col not in df.columns:
            df[norm_col] = pd.to_numeric(df[en_col], errors="coerce")
    result = df.sort_index()
    _norm_cashflow_cache[key] = result
    return result


def _get_revenue(income: pd.DataFrame) -> pd.Series | None:
    return _get_col(
        income, ["total_revenue", "operating_revenue", "营业总收入", "营业收入"]
    )


@FactorRegistry.register(
    "ACCA",
    aliases=["ACCA", "现金流资产比和资产回报率之差"],
)
class ACCAFactor(FactorBase):
    name = "ACCA"
    category = "quality"
    description = "现金流资产比和资产回报率之差 = 现金流资产比 - 资产回报率"
    detail = (
        "数据来源：从 self.data_source 获取利润表、资产负债表和现金流表数据，通过 FactorRegistry 调用 net_operate_cash_flow_to_asset 和 roa_ttm 因子\n"
        "构造/计算方法：\n"
        "1. CFO/A = 经营活动现金流量净额(TTM) / 总资产\n"
        "2. ROA = 净利润(TTM) / 总资产\n"
        "3. ACCA = CFO/A - ROA\n"
        "其中TTM为过去4个季度滚动求和（去累计处理）\n"
        "经济含义：反映企业盈利的现金实现程度，差值越大说明利润的现金支撑越弱，盈利质量越低\n"
        "符号处理/解读：正值表示现金流回报低于会计回报，可能预示利润质量不佳；负值相反\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于检测盈余操纵风险，是Beneish M-Score模型的组成部分\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cfo_to_asset = FactorRegistry.get("net_operate_cash_flow_to_asset")
        roa = FactorRegistry.get("roa_ttm")

        if cfo_to_asset is None or roa is None:
            return pd.Series(dtype=float)

        cfa = cfo_to_asset.compute(symbol, end_date=end_date, **kwargs)
        roa_val = roa.compute(symbol, end_date=end_date, **kwargs)

        common_idx = cfa.index.intersection(roa_val.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = cfa.loc[common_idx] - roa_val.loc[common_idx]
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        net_profit = FactorRegistry.get("net_profit_ttm")
        net_operate_cf = FactorRegistry.get("net_operate_cash_flow_ttm")
        if net_profit is None or net_operate_cf is None:
            return pd.DataFrame()
        series_list = []
        for sym in symbols:
            np_series = net_profit.compute(sym, end_date=end_date, **kwargs)
            cf_series = net_operate_cf.compute(sym, end_date=end_date, **kwargs)
            if np_series.empty or cf_series.empty:
                continue
            common_idx = np_series.index.intersection(cf_series.index)
            if len(common_idx) == 0:
                continue
            accrual = np_series.loc[common_idx] - cf_series.loc[common_idx]
            result = pd.Series(0, index=accrual.index, dtype=float)
            result[accrual <= 0] = 1.0
            series_list.append(result.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


# ============================================================================
# 资产结构类 (37-45)
# ============================================================================


# 注意: 商业版 DEGM 在 commercial/financial_ratios_3.py, 使用 finance_indicators 单期毛利率
# 此版本使用 TTM 毛利率，注册为 degm_ttm 以避免冲突
@FactorRegistry.register(
    "degm_ttm",
    aliases=["degm_ttm", "毛利率增长(TTM)"],
)
class DEGMFactor(FactorBase):
    name = "degm_ttm"
    category = "quality"
    description = "毛利率增长率(DEGM) = (今年毛利率(TTM) / 去年毛利率(TTM)) - 1"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 去累计处理：季度值 = 累计值.diff()（Q1直接用累计值，Q2=Q2累计-Q1累计，Q3=Q3累计-Q2累计，Q4=Q4累计-Q3累计）\n"
        "2. TTM毛利率 = (Σ季度营业收入 - Σ季度营业成本) / Σ季度营业收入，最近4个季度滚动求和\n"
        "3. DEGM = 毛利率(TTM) / 毛利率(TTM).shift(4) - 1\n"
        "4. 截断处理：结果.clip(lower=-10, upper=10)\n"
        "公式：DEGM = (Revenue_TTM - Cost_TTM) / Revenue_TTM ÷ (Revenue_TTM_YoY - Cost_TTM_YoY) / Revenue_TTM_YoY - 1\n"
        "经济含义：衡量企业核心盈利能力的同比变化趋势，正值表示毛利率改善\n"
        "符号处理/解读：正值说明毛利率同比提升，企业经营效率或定价能力增强；负值则相反\n"
        "缺失处理：数据不足8个季度时返回空 float Series\n"
        "使用场景/局限：适用于分析企业盈利趋势，短期波动可能受季节性因素影响\n"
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
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) < 8:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        ttm_cost = _calc_ttm(cost)
        gross_margin = safe_divide(ttm_revenue - ttm_cost, ttm_revenue)

        gross_margin_last_year = gross_margin.shift(4)
        # 处理近零毛利率情况，避免巨大值
        gm_ratio = safe_divide(gross_margin, gross_margin_last_year.replace(0, np.nan))
        result = gm_ratio - 1
        result = result.clip(lower=-10, upper=10)
        return _apply_filter(result, end_date, **kwargs)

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
        revenue_ttm = ctx.fin_ttm("total_revenue")
        cost_ttm = ctx.fin_ttm("operating_cost")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            group_shift_n_periods,
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            gm = np.where(
                revenue_ttm != 0, (revenue_ttm - cost_ttm) / revenue_ttm, np.nan
            )
            # gm 是按 daily_ref 广播过的日频数组（同一份 TTM 报告在多个交易日
            # 重复出现），np.roll(gm, 4) 只是把整个数组滚动 4 行/4 个交易日，
            # 不是"4 个报告期前"——跟 group_shift_n 直接用在日频广播数组上
            # 是同一类 bug（shift n 行 != shift n 个报告期），改用按报告期
            # 边界 shift 的 group_shift_n_periods。
            gm_lag = group_shift_n_periods(gm, gl, ng, ctx.report_months, 4).to_numpy(
                dtype=float
            )
            gm_ratio = np.where(gm_lag != 0, gm / gm_lag, np.nan)
            result = np.clip(gm_ratio - 1, -10, 10)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "degm_ttm_8y",
    aliases=["degm_ttm_8y", "长期毛利率增长(TTM)"],
)
class DEGM8YFactor(FactorBase):
    name = "degm_ttm_8y"
    category = "quality"
    description = "长期毛利率增长 = 过去8年(1+DEGM)的累乘 ^ (1/8) - 1"
    detail = (
        "数据来源：依赖 DEGM 因子计算结果（DEGM 因子从利润表获取收入与成本数据）\n"
        "构造/计算方法：\n"
        "1. 获取DEGM序列：DEGM = 毛利率(TTM) / 毛利率(TTM).shift(4) - 1\n"
        "2. 滚动窗口：window=8（32个季度 = 8年）\n"
        "3. 累乘计算：∏(1+DEGMₜ) for t in [i-7, i]（窗口内8个季度）\n"
        "4. 年化复合增长率：((1+DEGM₁)×(1+DEGM₂)×...×(1+DEGM₈))^(1/8) - 1\n"
        "5. min_periods=4，允许至少2年数据即可计算\n"
        "公式：CAGR₈ = (∏ᵢ⁼₁⁸(1+DEGMᵢ))^(1/8) - 1\n"
        "经济含义：反映企业毛利率在长达8年周期内的年化复合增长率，衡量长期盈利能力的稳定性\n"
        "符号处理/解读：正值表示长期毛利率呈上升趋势；负值表示长期趋势向下\n"
        "缺失处理：数据不足4个季度时返回空 float Series\n"
        "使用场景/局限：适用于长期价值投资分析，对短期波动不敏感\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        degm_factor = FactorRegistry.get("degm_ttm")
        if degm_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        degm = degm_factor.compute(symbol, end_date=end_date, **sub_kwargs)
        if len(degm) < 8:
            return pd.Series(dtype=float)

        one_plus_degm = 1 + degm
        cumulative_product = one_plus_degm.rolling(window=8, min_periods=4).apply(
            lambda x: np.prod(x), raw=True
        )
        result = cumulative_product ** (1.0 / 8) - 1
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        # 不能直接对 degm_ttm 的（日频广播）wide 输出做行维度 sliding_window_
        # view(window=8)——那是"8 行/8 个交易日"而不是"8 个报告期"，跟
        # group_shift_n 直接用在日频数组上是同一类 bug（见 fin_avgq 的
        # 说明）。这里改用 ctx.gl/report_months 在"按报告期去重"的口径上
        # 滚动求积，再广播回日频网格。
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import (
            _period_id_within_group,
            group_shift_n_periods,
        )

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
        revenue_ttm = ctx.fin_ttm("total_revenue")
        cost_ttm = ctx.fin_ttm("operating_cost")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        with np.errstate(divide="ignore", invalid="ignore"):
            gm = np.where(
                revenue_ttm != 0, (revenue_ttm - cost_ttm) / revenue_ttm, np.nan
            )
            gm_lag = group_shift_n_periods(gm, gl, ng, ctx.report_months, 4).to_numpy(
                dtype=float
            )
            gm_ratio = np.where(gm_lag != 0, gm / gm_lag, np.nan)
            degm = np.clip(gm_ratio - 1, -10, 10)

        window, min_periods = 8, 4
        pid = _period_id_within_group(ctx.report_months, gl)
        df = pd.DataFrame({"v": 1 + degm, "g": gl, "pid": pid})
        valid = df["pid"] >= 0
        if not valid.any():
            result = np.full(len(df), np.nan, dtype=float)
        else:
            period_first = df[valid].groupby(["g", "pid"], sort=False)["v"].first()
            rolled = period_first.groupby(level="g").transform(
                lambda s: s.rolling(window=window, min_periods=min_periods).apply(
                    np.prod, raw=True
                )
            )
            cagr = rolled ** (1.0 / window) - 1
            cagr_df = cagr.reset_index().rename(columns={"v": "_cagr"})
            merged = df.merge(cagr_df, on=["g", "pid"], how="left")
            result = merged["_cagr"].to_numpy(dtype=float)

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "DSRI",
    aliases=["DSRI", "应收账款指数"],
)
class DSRIFactor(FactorBase):
    name = "DSRI"
    category = "quality"
    description = (
        "应收账款指数 = 本期应收账款占营业收入比例 / 上期应收账款占营业收入比例"
    )
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 应收/营收比例 = 应收账款 / 营业收入\n"
        "2. DSRI = (应收/营收)ₜ / (应收/营收)ₜ₋₄\n"
        "其中.t表示当期，.shift(4)表示4个季度前（去年同期）\n"
        "注：DSRI衡量应收占营收比例的变化，反映应收账款管理效率；大于1表示应收账款增速快于收入增速\n"
        "经济含义：衡量应收账款相对于营业收入的变化，比值大于1表示应收账款增长快于收入增长\n"
        "符号处理/解读：大于1可能预示信用销售增加或回款困难，是Beneish M-Score的组成指标之一\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于识别盈余操纵风险，需结合行业特点综合判断\n"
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

        ar_ratio = safe_divide(ar, revenue)
        ar_ratio_prev = ar_ratio.shift(4)
        result = safe_divide(ar_ratio, ar_ratio_prev)
        return _apply_filter(result, end_date, **kwargs)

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
        ar = ctx.fin("accounts_receivable")
        revenue = ctx.fin("total_revenue")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(revenue != 0, ar / revenue, np.nan)
            ratio_lag = group_shift_n(ratio, gl, ng, 4)
            result = np.where(ratio_lag != 0, ratio / ratio_lag, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "GMI",
    aliases=["GMI", "毛利率指数"],
)
class GMIFactor(FactorBase):
    name = "GMI"
    category = "quality"
    description = "毛利率指数 = 上期(年报)毛利率 / 本期(年报)毛利率"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 毛利率 = (营业收入 - 营业成本) / 营业收入\n"
        "2. 毛利率(本期) = Revenueₜ / (Revenueₜ - Costₜ)\n"
        "3. 毛利率(上期) = Revenueₜ₋₄ / (Revenueₜ₋₄ - Costₜ₋₄)\n"
        "4. GMI = 毛利率(上期) / 毛利率(本期)\n"
        "注：GMI = 上期毛利率 / 本期毛利率，若毛利率下降则GMI>1\n"
        "公式：GMI = (Revenueₜ₋₄ - Costₜ₋₄) / Revenueₜ₋₄ ÷ (Revenueₜ - Costₜ) / Revenueₜ\n"
        "经济含义：衡量毛利率的恶化程度，数值越大表示毛利率下降越严重\n"
        "符号处理/解读：大于1表示本期毛利率较上期下降，企业盈利能力恶化；小于1表示毛利率改善\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：Beneish M-Score的组成指标，用于盈余操纵检测\n"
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
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        gross_margin = safe_divide(revenue - cost, revenue)
        gross_margin_prev = gross_margin.shift(4)
        result = safe_divide(gross_margin_prev, gross_margin)
        return _apply_filter(result, end_date, **kwargs)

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
        cost = ctx.fin("operating_cost")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            group_shift_n_periods,
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            gm = np.where(revenue != 0, (revenue - cost) / revenue, np.nan)
            gm_prev = group_shift_n_periods(gm, gl, ng, ctx.report_months, 4)
            result = np.where(gm != 0, gm_prev / gm, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "LVGI",
    aliases=["LVGI", "财务杠杆指数"],
)
class LVGIFactor(FactorBase):
    name = "LVGI"
    category = "quality"
    description = "财务杠杆指数 = 本期(年报)资产负债率 / 上期(年报)资产负债率"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 资产负债率(D/A) = 总负债 / 总资产 = TotalLiabilities / TotalAssets\n"
        "2. LVGI = (D/A)ₜ / (D/A)ₜ₋₄\n"
        "其中.t表示当期，.shift(4)表示4个季度前（去年同期）\n"
        "注：LVGI>1表示杠杆率同比上升，财务风险增加\n"
        "经济含义：衡量企业财务杠杆的同比变化趋势，大于1表示杠杆率上升\n"
        "符号处理/解读：大于1意味着负债比例增加，财务风险上升；小于1表示杠杆下降\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：Beneish M-Score的组成指标，需结合行业负债水平分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if (
            "total_liabilities" not in balance.columns
            or "total_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        dar = safe_divide(total_liab, total_assets)
        dar_prev = dar.shift(4)
        result = safe_divide(dar, dar_prev)
        return _apply_filter(result, end_date, **kwargs)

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
        total_liab = ctx.fin("total_liabilities")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        with np.errstate(divide="ignore", invalid="ignore"):
            dar = np.where(total_assets != 0, total_liab / total_assets, np.nan)
            dar_prev = group_shift_n(dar, gl, ng, 4)
            dar_prev = np.where(np.isnan(dar_prev), np.nan, dar_prev)
            result = np.where(dar_prev != 0, dar / dar_prev, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "MLEV",
    aliases=["MLEV"],
)
class MLEVFactor(FactorBase):
    name = "MLEV"
    category = "quality"
    description = "市场杠杆 = 非流动负债合计 / (非流动负债合计 + 总市值)"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表 (table='balance') 季度数据和估值数据 (get_valuation)\n"
        "构造/计算方法：\n"
        "1. 非流动负债 = 非流动负债合计 (NonCurrentLiabilities)\n"
        "2. 市值 = market_cap\n"
        "3. MLEV = 非流动负债 / (非流动负债 + 市值)\n"
        "公式：MLEV = NonCurrentLiabilities / (NonCurrentLiabilities + MarketCap)\n"
        "经济含义：衡量企业基于市场价值的杠杆水平，结合账面负债与市场估值\n"
        "符号处理/解读：值越高表示相对于市值的非流动负债越重，财务风险越大\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于上市公司杠杆分析，市值波动会直接影响指标值\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        non_current_liab = balance.get(
            "non_current_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        valuation = self.data_source.get_valuation(symbol)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)
        market_cap = valuation["market_cap"].astype(float)

        market_cap_aligned = market_cap.reindex(
            non_current_liab.index, method="ffill"
        ).astype(float)
        denominator = non_current_liab + market_cap_aligned
        result = safe_divide(non_current_liab, denominator)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register("OperatingCycle")
class OperatingCycleFactor(FactorBase):
    name = "OperatingCycle"
    category = "quality"
    description = "营业周期 = 应收账款周转天数 + 存货周转天数"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 account_receivable_turnover_days 和 inventory_turnover_days 因子\n"
        "构造/计算方法：\n"
        "1. 应收账款周转天数 = 365 / 应收账款周转率\n"
        "2. 存货周转天数 = 365 / 存货周转率\n"
        "3. 营业周期 = 应收账款周转天数 + 存货周转天数\n"
        "公式：OC = AR_Days + Inventory_Days = 365 × (1/AR_Rate + 1/Inventory_Rate)\n"
        "经济含义：反映企业从采购到销售回款所需的平均天数，衡量运营效率\n"
        "符号处理/解读：天数越短说明资金周转越快，运营效率越高；天数越长则资金占用越久\n"
        "缺失处理：任一上游因子返回空时，使用另一个因子的结果；两者均为空时返回空\n"
        "使用场景/局限：适用于同行业对比，不同行业间差异较大\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ar_days_factor = FactorRegistry.get("account_receivable_turnover_days")
        inv_days_factor = FactorRegistry.get("inventory_turnover_days")
        if ar_days_factor is None or inv_days_factor is None:
            return pd.Series(dtype=float)

        ar_days = ar_days_factor.compute(symbol, end_date=end_date, **kwargs)
        inv_days = inv_days_factor.compute(symbol, end_date=end_date, **kwargs)

        if ar_days.empty and inv_days.empty:
            logger.debug("OperatingCycle: 两个上游因子均返回空, symbol=%s", symbol)
            return pd.Series(dtype=float)

        if ar_days.empty:
            logger.debug(
                "OperatingCycle: account_receivable_turnover_days为空, 仅返回inventory_turnover_days, symbol=%s",
                symbol,
            )
            return _apply_filter(inv_days, end_date, **kwargs)
        if inv_days.empty:
            logger.debug(
                "OperatingCycle: inventory_turnover_days为空, 仅返回account_receivable_turnover_days, symbol=%s",
                symbol,
            )
            return _apply_filter(ar_days, end_date, **kwargs)

        common_idx = ar_days.index.intersection(inv_days.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = ar_days.loc[common_idx] + inv_days.loc[common_idx]
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ar_days_factor = FactorRegistry.get("account_receivable_turnover_days")
        inv_days_factor = FactorRegistry.get("inventory_turnover_days")
        if ar_days_factor is None or inv_days_factor is None:
            return pd.DataFrame()
        ar_days = ar_days_factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        inv_days = inv_days_factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        if ar_days.empty and inv_days.empty:
            return pd.DataFrame()
        if ar_days.empty:
            if start_date:
                inv_days = inv_days[inv_days.index >= pd.Timestamp(start_date)]
            return inv_days
        if inv_days.empty:
            if start_date:
                ar_days = ar_days[ar_days.index >= pd.Timestamp(start_date)]
            return ar_days

        common_cols = ar_days.columns.intersection(inv_days.columns)
        if len(common_cols) == 0:
            return pd.DataFrame()
        result = ar_days[common_cols] + inv_days[common_cols]
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register("ROAEBITTTM")
class ROAEBITTTMFactor(FactorBase):
    name = "ROAEBITTTM"
    category = "quality"
    description = (
        "总资产报酬率 = (利润总额(TTM) + 利息支出(TTM)) / 总资产在过去12个月的平均"
    )
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. EBIT(TTM) = Σ(季度利润总额 + 季度利息支出)，滚动4期求和\n"
        "2. 总资产均值 = AvgQ(总资产) = (Aₜ + Aₜ₋₁ + Aₜ₋₂ + Aₜ₋₃) / 4\n"
        "3. ROAEBIT = EBIT(TTM) / 总资产均值\n"
        "注：ROAEBIT 使用息税前利润(EBIT)而非净利润，剔除了资本结构和税负影响\n"
        "公式：ROAEBIT = (TotalProfit_TTM + InterestExpense_TTM) / AvgQ(TotalAssets, 4)\n"
        "经济含义：衡量企业运用全部资产创造息税前利润的能力，反映资产的综合回报水平\n"
        "符号处理/解读：值越高说明资产利用效率越好，盈利能力越强\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于跨企业盈利能力对比，排除了资本结构和税负差异\n"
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
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        interest_exp = income.get(
            "interest_expense", pd.Series(0.0, index=income.index)
        ).astype(float)

        total_assets = balance.get(
            "total_assets", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        common_idx = total_profit.index.intersection(interest_exp.index).intersection(
            total_assets.index
        )
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        total_profit = total_profit.loc[common_idx]
        interest_exp = interest_exp.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_ebit = _calc_ttm(total_profit) + _calc_ttm(interest_exp)
        avg_assets = _calc_avg_q(total_assets)
        result = safe_divide(ttm_ebit, avg_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        total_profit_ttm = ctx.fin_ttm("total_profit")
        interest_exp_ttm = ctx.fin_ttm("interest_expense")
        ebit_ttm = total_profit_ttm + interest_exp_ttm
        avg_assets = ctx.fin_avgq("total_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_assets) > 1e-12, ebit_ttm / avg_assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 现金流类 (28-36)
# ============================================================================


@FactorRegistry.register(
    "SGAI",
    aliases=["SGAI", "销售管理费用指数"],
)
class SGAIFactor(FactorBase):
    name = "SGAI"
    category = "quality"
    description = "销售管理费用指数 = 本期销售管理费用占营业收入比例 / 上期销售管理费用占营业收入比例"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. SGA/营收 = (销售费用 + 管理费用) / 营业收入\n"
        "2. SGAI = (SGA/营收)ₜ / (SGA/营收)ₜ₋₄\n"
        "其中.t表示当期，.shift(4)表示4个季度前（去年同期）\n"
        "注：SGAI>1表示费用率上升，可能预示费用控制恶化\n"
        "公式：SGAI = (SaleExpₜ + AdminExpₜ) / Revenueₜ ÷ (SaleExpₜ₋₄ + AdminExpₜ₋₄) / Revenueₜ₋₄\n"
        "经济含义：衡量销售与管理费用相对营业收入的变化趋势\n"
        "符号处理/解读：大于1表示费用增长快于收入增长，可能预示费用控制恶化；是Beneish M-Score的组成指标\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于盈余操纵检测，费用率变化需结合业务扩张阶段判断\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        sale_exp = income.get(
            "sale_expense", pd.Series(0.0, index=income.index)
        ).astype(float)
        admin_exp = income.get(
            "admin_expense", pd.Series(0.0, index=income.index)
        ).astype(float)

        sga = sale_exp + admin_exp
        common_idx = revenue.index.intersection(sga.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        sga = sga.loc[common_idx]

        sga_ratio = safe_divide(sga, revenue)
        sga_ratio_prev = sga_ratio.shift(4)
        result = safe_divide(sga_ratio, sga_ratio_prev)
        return _apply_filter(result, end_date, **kwargs)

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
        sale_exp = ctx.fin("sale_expense")
        admin_exp = ctx.fin("admin_expense")
        revenue = ctx.fin("total_revenue")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            group_shift_n_periods,
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            sga = sale_exp + admin_exp
            ratio = np.where(revenue != 0, sga / revenue, np.nan)
            ratio_lag = group_shift_n_periods(
                ratio, gl, ng, ctx.report_months, 4
            ).to_numpy(dtype=float)
            result = np.where(ratio_lag != 0, ratio / ratio_lag, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "SGI",
    aliases=["SGI", "营业收入指数"],
)
class SGIFactor(FactorBase):
    name = "SGI"
    category = "quality"
    description = "营业收入指数 = 本期(年报)营业收入 / 上期(年报)营业收入"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. SGI = 营业收入ₜ / 营业收入ₜ₋₄\n"
        "其中.t表示当期，.shift(4)表示4个季度前（去年同期）\n"
        "注：SGI衡量营业收入的同比增长率，反映企业成长性\n"
        "公式：SGI = Revenueₜ / Revenueₜ₋₄\n"
        "经济含义：衡量营业收入的同比变化，反映企业的成长性\n"
        "符号处理/解读：大于1表示收入同比增长，小于1表示收入同比下滑\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：Beneish M-Score的组成指标，需结合行业增速判断是否异常\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        revenue_prev = revenue.shift(4)
        result = safe_divide(revenue, revenue_prev)
        return _apply_filter(result, end_date, **kwargs)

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
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            group_shift_n_periods,
        )

        revenue_lag = group_shift_n_periods(
            revenue, gl, ng, ctx.report_months, 4
        ).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(revenue_lag != 0, revenue / revenue_lag, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "account_receivable_turnover_days",
    aliases=["account_receivable_turnover_days", "应收账款周转天数"],
)
class AccountReceivableTurnoverDaysFactor(FactorBase):
    name = "account_receivable_turnover_days"
    category = "quality"
    description = "应收账款周转天数 = 360 / 应收账款周转率"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 account_receivable_turnover_rate 因子\n"
        "构造/计算方法：\n"
        "1. 应收账款周转率 = TTM(营业收入) / AvgQ(应收账款+应收票据+预收账款+合同负债, 4)\n"
        "2. 应收账款周转天数 = 360 / 应收账款周转率\n"
        "公式：AR_Days = 360 ÷ (Revenue_TTM / AvgQ(AR_Total, 4))\n"
        "经济含义：反映企业从赊销到收到现金的平均天数，衡量应收账款回收效率\n"
        "符号处理/解读：天数越短说明回款越快，信用管理越有效；天数越长说明资金被客户占用越久\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：适用于同行业企业对比，不同行业信用政策差异较大\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        turnover_rate = FactorRegistry.get("account_receivable_turnover")
        if turnover_rate is None:
            return pd.Series(dtype=float)
        rate = turnover_rate.compute(symbol, end_date=end_date, **kwargs)
        result = safe_divide(360, rate)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        turnover_rate = FactorRegistry.get("account_receivable_turnover")
        if turnover_rate is None:
            return pd.DataFrame()
        df_rate = turnover_rate.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (360.0 / df_rate).where(df_rate != 0, np.nan)
        if start_date:
            result = result.loc[df_rate.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "quality_accounts_payable_turnover_days",
    aliases=["quality_accounts_payable_turnover_days"],
)
class QualityAccountsPayableTurnoverDaysFactor(FactorBase):
    name = "quality_accounts_payable_turnover_days"
    category = "quality"
    description = "应付账款周转天数 = 360 / 应付账款周转率"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 accounts_payable_turnover_rate 因子\n"
        "构造/计算方法：\n"
        "1. 应付账款周转率 = TTM(营业成本) / AvgQ(应付账款+应付票据+预付款项, 4)\n"
        "2. 应付账款周转天数 = 360 / 应付账款周转率\n"
        "公式：AP_Days = 360 ÷ (Cost_TTM / AvgQ(AP_Total, 4))\n"
        "经济含义：反映企业支付供应商货款的平均天数，衡量对供应商资金的占用能力\n"
        "符号处理/解读：天数越长说明企业占用供应商资金的时间越久，短期资金压力越小\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：需结合行业惯例和供应链关系分析，过长可能影响供应商关系\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        turnover_rate = FactorRegistry.get("accounts_payable_turnover_rate")
        if turnover_rate is None:
            return pd.Series(dtype=float)
        rate = turnover_rate.compute(symbol, end_date=end_date, **kwargs)
        result = safe_divide(360, rate)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        turnover_rate = FactorRegistry.get("accounts_payable_turnover_rate")
        if turnover_rate is None:
            return pd.DataFrame()
        df_rate = turnover_rate.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (360.0 / df_rate).where(df_rate != 0, np.nan)
        if start_date:
            result = result.loc[df_rate.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "accounts_payable_turnover_rate",
    aliases=["accounts_payable_turnover_rate", "应付账款周转率"],
)
class AccountsPayableTurnoverRateFactor(FactorBase):
    name = "accounts_payable_turnover_rate"
    category = "quality"
    description = (
        "应付账款周转率 = TTM(营业成本) / AvgQ(应付账款+应付票据+预付款项, 4, 0)"
    )
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 应付总额 = 应付账款 + 应付票据 + 预付款项\n"
        "2. TTM营业成本 = Σ最近4个季度营业成本，滚动求和\n"
        "3. 平均应付 = AvgQ(应付总额) = (APₜ + APₜ₋₁ + APₜ₋₂ + APₜ₋₃) / 4\n"
        "4. 应付账款周转率 = TTM营业成本 / 平均应付\n"
        "公式：AP_Rate = Cost_TTM / AvgQ(AP_Total, 4)\n"
        "经济含义：衡量企业支付供应商款项的速度和议价能力\n"
        "符号处理/解读：值越低说明企业付款越慢，占用供应商资金越久；值越高说明付款越快\n"
        "缺失处理：应付/预付相关字段全部缺失时返回空 float Series\n"
        "使用场景/局限：需结合行业信用期和供应链管理策略分析\n"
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
        if "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)

        has_ap = "accounts_payable" in balance.columns
        has_npay = "notes_payable" in balance.columns
        has_prep = "prepayments" in balance.columns

        if not has_ap and not has_npay and not has_prep:
            logger.debug(
                "accounts_payable_turnover_rate: 无应付/预付相关字段, symbol=%s", symbol
            )
            return pd.Series(dtype=float)

        ap = (
            balance["accounts_payable"].astype(float)
            if has_ap
            else pd.Series(0.0, index=balance.index)
        )
        npay = (
            balance["notes_payable"].astype(float)
            if has_npay
            else pd.Series(0.0, index=balance.index)
        )
        prep = (
            balance["prepayments"].astype(float)
            if has_prep
            else pd.Series(0.0, index=balance.index)
        )

        total_ap = ap + npay + prep

        if (total_ap == 0).all():
            logger.debug(
                "accounts_payable_turnover_rate: 应付账款合计全为0, symbol=%s", symbol
            )
            return pd.Series(dtype=float)

        common_idx = cost.index.intersection(total_ap.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        total_ap = total_ap.loc[common_idx]

        ttm_cost = _calc_ttm(cost)
        avg_ap = _calc_avg_q(total_ap)
        result = safe_divide(ttm_cost, avg_ap)
        return _apply_filter(result, end_date, **kwargs)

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
        from analysis_v2.indicators.kernels.group_rolling import (
            group_rolling_sum_n_periods,
        )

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
        cost_ttm = ctx.fin_ttm("operating_cost")
        ap = np.nan_to_num(ctx.fin("accounts_payable"), nan=0.0)
        npay = np.nan_to_num(ctx.fin("notes_payable"), nan=0.0)
        prep = np.nan_to_num(ctx.fin("prepayments"), nan=0.0)
        total_ap = ap + npay + prep
        # 按报告期滚动 4 期均值（不是按行/按天，见 fin_avgq 的说明）。
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        avg_ap = (
            group_rolling_sum_n_periods(
                total_ap, gl, ng, ctx.report_months, 4, 4
            ).to_numpy(dtype=float)
            / 4
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ap) > 1e-12, cost_ttm / avg_ap, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "adjusted_profit_to_total_profit",
    aliases=["adjusted_profit_to_total_profit"],
)
class AdjustedProfitToTotalProfitFactor(FactorBase):
    name = "adjusted_profit_to_total_profit"
    category = "quality"
    description = "扣除非经常损益后的净利润 / 利润总额"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 扣除非经常性损益后的净利润 = adjusted_net_profit\n"
        "2. 利润总额 = total_profit\n"
        "3. Adjusted_Profit_Ratio = 扣除非经常性损益后的净利润 / 利润总额\n"
        "公式：AdjustedRatio = AdjustedNetProfit / TotalProfit\n"
        "经济含义：衡量企业核心经营利润在总利润中的占比，反映利润的持续性和质量\n"
        "符号处理/解读：值越接近1说明利润越依赖主营业务，盈利质量越高；值越低说明非经常性损益占比大\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估企业盈利的可持续性，避免一次性损益的干扰\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        adjusted_profit = income.get(
            "adjusted_net_profit", pd.Series(np.nan, index=income.index)
        ).astype(float)

        result = safe_divide(adjusted_profit, total_profit)
        return _apply_filter(result, end_date, **kwargs)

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
        total_profit = ctx.fin("total_profit")
        adjusted_profit = ctx.fin("adjusted_net_profit")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(total_profit != 0, adjusted_profit / total_profit, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "admin_expense_rate",
    aliases=["admin_expense_rate", "管理费用与营业总收入之比"],
)
class AdminExpenseRateFactor(FactorBase):
    name = "admin_expense_rate"
    category = "quality"
    description = "管理费用与营业总收入之比 = 管理费用(TTM) / 营业总收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM管理费用 = Σ最近4个季度管理费用，滚动求和\n"
        "2. TTM营业总收入 = Σ最近4个季度营业总收入，滚动求和\n"
        "3. 管理费用率 = TTM管理费用 / TTM营业总收入\n"
        "公式：AdminExpRate = AdminExp_TTM / Revenue_TTM\n"
        "经济含义：衡量企业管理效率，反映每单位收入所需的管理费用支出\n"
        "符号处理/解读：值越低说明管理效率越高，费用控制能力越强\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于同行业对比分析，不同行业管理费用率差异较大\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "admin_expense" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        admin_exp = income["admin_expense"].astype(float)
        common_idx = admin_exp.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        admin_exp = admin_exp.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_admin = _calc_ttm(admin_exp)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_admin, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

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
        admin_exp_ttm = ctx.fin_ttm("admin_expense")
        revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(revenue_ttm != 0, admin_exp_ttm / revenue_ttm, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "cash_rate_of_sales",
    aliases=["cash_rate_of_sales", "经营活动产生的现金流量净额与营业收入之比"],
)
class CashRateOfSalesFactor(FactorBase):
    name = "cash_rate_of_sales"
    category = "quality"
    description = "经营活动产生的现金流量净额与营业收入之比 = 经营活动现金流量净额(TTM) / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和利润表 (table='income') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM经营活动现金流量净额 = Σ最近4个季度经营活动现金流量净额，滚动求和\n"
        "2. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "3. 现金销售率 = TTM经营活动现金流量净额 / TTM营业收入\n"
        "公式：CashRate = NOCF_TTM / Revenue_TTM\n"
        "经济含义：衡量企业销售收入的现金实现程度，反映收入质量\n"
        "符号处理/解读：值越高说明收入现金回收越好，盈利质量越高；负值说明经营现金流为负\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于分析盈利质量和现金流健康状况\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)

        common_idx = nocf.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_nocf, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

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
        nocf_ttm = ctx.fin_ttm("net_operate_cash_flow")
        revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue_ttm) > 1e-12, nocf_ttm / revenue_ttm, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "cash_to_current_liability",
    aliases=["cash_to_current_liability", "现金比率"],
)
class CashToCurrentLiabilityFactor(FactorBase):
    name = "cash_to_current_liability"
    category = "quality"
    description = "现金比率 = 期末现金及现金等价物余额 / 流动负债合计的12个月均值"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 期末现金及现金等价物余额\n"
        "2. 流动负债均值 = AvgQ(流动负债合计) = (CLₜ + CLₜ₋₁ + CLₜ₋₂ + CLₜ₋₃) / 4\n"
        "3. 现金比率 = 期末现金及现金等价物 / 流动负债均值\n"
        "公式：CashRatio = CashEquivalents / AvgQ(CurrentLiabilities, 4)\n"
        "经济含义：衡量企业用现金及现金等价物偿还短期债务的能力，是最保守的短期偿债能力指标\n"
        "符号处理/解读：值越高说明企业短期偿债能力越强，但过高可能说明资金利用效率不足\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于评估企业短期流动性风险\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if "current_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        cash_eq = balance.get(
            "cash_equivalents", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        current_liab = balance["current_liabilities"].astype(float)

        common_idx = cash_eq.index.intersection(current_liab.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cash_eq = cash_eq.loc[common_idx]
        current_liab = current_liab.loc[common_idx]

        avg_cl = _calc_avg_q(current_liab)
        result = safe_divide(cash_eq, avg_cl)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = {}
        for sym in symbols:
            results[sym] = self.compute(sym, end_date=end_date, **kwargs)
        series_list = []
        for symbol, series in results.items():
            if isinstance(series, pd.Series) and not series.empty:
                s = series.rename(symbol)
                dups = s.index.duplicated(keep="last")
                if dups.any():
                    s = s[~dups]
                series_list.append(s)
        if not series_list:
            return pd.DataFrame()
        frame = pd.concat(series_list, axis=1, sort=False)
        dup_idx = frame.index.duplicated(keep="last")
        if dup_idx.any():
            frame = frame.loc[~dup_idx]
        try:
            frame = frame.sort_index()
        except TypeError:
            pass
        if start_date:
            try:
                frame = frame.loc[frame.index >= pd.Timestamp(start_date)]
            except Exception:
                pass
        _count = kwargs.get("count")
        if _count and not frame.empty:
            frame = frame.tail(int(_count))
        return frame


@FactorRegistry.register(
    "cfo_to_ev",
    aliases=["cfo_to_ev", "经营活动产生的现金流量净额与企业价值之比TTM"],
)
class CFOToEVFactor(FactorBase):
    name = "cfo_to_ev"
    category = "quality"
    description = "经营活动产生的现金流量净额与企业价值之比TTM = 经营活动现金流量净额TTM / 企业价值"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow')、资产负债表 (table='balance') 季度数据及估值数据 (get_valuation)\n"
        "构造/计算方法：\n"
        "1. TTM经营活动现金流量净额 = Σ最近4个季度经营活动现金流量净额\n"
        "2. 企业价值(EV) = 市值 + 总负债 - 货币资金\n"
        "3. CFO/EV = TTM经营活动现金流量净额 / 企业价值\n"
        "公式：CFOtoEV = NOCF_TTM / (MarketCap + TotalLiabilities - MonetaryFund)\n"
        "经济含义：衡量企业经营现金流相对于企业整体价值的回报率，类似现金流版的EV/EBITDA\n"
        "符号处理/解读：值越高说明每单位企业价值产生的经营现金流越多，投资价值越高\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于上市公司估值分析，可与市盈率等指标结合使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)

        total_liab = balance.get(
            "total_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        monetary = balance.get(
            "monetary_fund", pd.Series(0.0, index=balance.index)
        ).astype(float)

        valuation = self.data_source.get_valuation(symbol)
        if valuation.empty or "market_cap" not in valuation.columns:
            return pd.Series(dtype=float)
        market_cap = valuation["market_cap"].astype(float)

        common_idx = nocf.index.intersection(total_liab.index).intersection(
            monetary.index
        )
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        total_liab = total_liab.loc[common_idx]
        monetary = monetary.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)

        market_cap_aligned = market_cap.reindex(common_idx).astype(float)
        ev = market_cap_aligned + total_liab - monetary

        result = safe_divide(ttm_nocf, ev)
        return _apply_filter(result, end_date, **kwargs)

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
            include_valuation=True,
            **kwargs,
        )
        nocf_ttm = ctx.fin_ttm("net_operate_cash_flow")
        total_liab = ctx.fin("total_liabilities")
        monetary = np.nan_to_num(ctx.fin("monetary_fund"))
        market_cap = ctx.val("market_cap")
        ev = market_cap + total_liab - monetary
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(ev) > 1e-12, nocf_ttm / ev, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "current_asset_turnover_rate",
    aliases=["current_asset_turnover_rate", "流动资产周转率TTM"],
)
class CurrentAssetTurnoverRateFactor(FactorBase):
    name = "current_asset_turnover_rate"
    category = "quality"
    description = "流动资产周转率TTM = 过去12个月营业收入 / 过去12个月平均流动资产"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "2. 流动资产均值 = AvgQ(流动资产) = (CAₜ + CAₜ₋₁ + CAₜ₋₂ + CAₜ₋₃) / 4\n"
        "3. 流动资产周转率 = TTM营业收入 / 流动资产均值\n"
        "公式：CA_Turnover = Revenue_TTM / AvgQ(CurrentAssets, 4)\n"
        "经济含义：衡量企业流动资产的使用效率，反映每单位流动资产创造的收入\n"
        "符号处理/解读：值越高说明流动资产周转越快，运营效率越高\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于同行业对比分析，不同行业流动资产结构差异大\n"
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
        if revenue is None or "current_assets" not in balance.columns:
            return pd.Series(dtype=float)

        current_assets = balance["current_assets"].astype(float)
        common_idx = revenue.index.intersection(current_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        current_assets = current_assets.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        avg_ca = _calc_avg_q(current_assets)
        result = safe_divide(ttm_revenue, avg_ca)
        return _apply_filter(result, end_date, **kwargs)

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
        revenue_ttm = ctx.fin_ttm("total_revenue")
        avg_ca = ctx.fin_avgq("current_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(avg_ca) > 1e-12, revenue_ttm / avg_ca, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "current_ratio",
    aliases=["current_ratio", "流动比率"],
)
class CurrentRatioFactor(FactorBase):
    name = "current_ratio"
    category = "quality"
    description = "流动比率 = 流动资产 / 流动负债"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 流动资产 = 流动资产合计 (CurrentAssets)\n"
        "2. 流动负债 = 流动负债合计 (CurrentLiabilities)\n"
        "3. 流动比率 = 流动资产 / 流动负债\n"
        "公式：CR = CurrentAssets / CurrentLiabilities\n"
        "经济含义：衡量企业用流动资产偿还短期债务的能力，是最常用的短期偿债能力指标\n"
        "符号处理/解读：通常认为大于2较安全，大于1可覆盖短期债务；低于1可能面临流动性风险\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于评估企业短期偿债能力，但存货变现能力可能影响实际偿付能力\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)
        if balance.empty:
            return pd.Series(dtype=float)

        if (
            "current_assets" not in balance.columns
            or "current_liabilities" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ratio = safe_divide(
            balance["current_assets"].astype(float),
            balance["current_liabilities"].astype(float),
        )

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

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
        ca = ctx.fin("current_assets")
        cl = ctx.fin("current_liabilities")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(cl) > 1e-12, ca / cl, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "debt_to_asset_ratio",
    aliases=["debt_to_asset_ratio", "debt_to_asset", "债务总资产比"],
)
class DebtToAssetRatioQualityFactor(FactorBase):
    name = "debt_to_asset_ratio"
    category = "quality"
    description = "债务总资产比 = 负债合计 / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 总负债 = 负债合计 (TotalLiabilities)\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 资产负债率 = 总负债 / 总资产\n"
        "公式：D/A = TotalLiabilities / TotalAssets\n"
        "经济含义：衡量企业总资产中由债务融资的比例，是核心财务杠杆指标\n"
        "符号处理/解读：值越高说明财务杠杆越大，偿债风险越高；值越低说明财务结构越稳健\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：广泛应用于企业财务风险分析，不同行业合理负债水平不同\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if (
            balance.empty
            or "total_liabilities" not in balance.columns
            or "total_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        result = safe_divide(total_liab, total_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        total_liab = ctx.fin("total_liabilities")
        total_assets = ctx.fin("total_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, total_liab / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "debt_to_equity_ratio",
    aliases=["debt_to_equity_ratio", "产权比率"],
)
class DebtToEquityRatioFactor(FactorBase):
    name = "debt_to_equity_ratio"
    category = "quality"
    description = "产权比率 = 总负债 / 总权益"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 总负债 = 负债合计 (TotalLiabilities)\n"
        "2. 总权益 = 股东权益合计 (TotalEquity)\n"
        "3. 产权比率 = 总负债 / 总权益\n"
        "公式：D/E = TotalLiabilities / TotalEquity\n"
        "经济含义：衡量企业财务杠杆水平，反映债权人和股东权益的比例关系\n"
        "符号处理/解读：值越高说明财务杠杆越大，债权人风险越高；值越低说明财务结构越保守\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估企业长期偿债能力和资本结构合理性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_liabilities" not in df.columns or "total_equity" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(
            df["total_liabilities"].astype(float), df["total_equity"].astype(float)
        )

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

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
        total_liab = ctx.fin("total_liabilities")
        total_equity = ctx.fin("total_equity")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_equity) > 1e-12, total_liab / total_equity, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "debt_to_tangible_equity_ratio",
    aliases=["debt_to_tangible_equity_ratio", "有形净值债务率"],
)
class DebtToTangibleEquityRatioFactor(FactorBase):
    name = "debt_to_tangible_equity_ratio"
    category = "quality"
    description = "有形净值债务率 = 负债合计 / 有形净值"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 总负债 = 负债合计 (TotalLiabilities)\n"
        "2. 有形净值 = 总权益 - 无形资产 - 商誉 = TotalEquity - IntangibleAssets - Goodwill\n"
        "3. 有形净值债务率 = 总负债 / 有形净值\n"
        "公式：D/TE = TotalLiabilities / (TotalEquity - IntangibleAssets - Goodwill)\n"
        "经济含义：衡量排除无形资产和商誉后的核心有形资产对债务的保障程度\n"
        "符号处理/解读：值越高说明有形资产对债务保障越弱，财务风险越大；值越低说明偿债能力越强\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于轻资产或商誉较大的企业，比产权比率更保守\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_liabilities" not in balance.columns:
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_equity = balance.get(
            "total_equity", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        intangible_assets = balance.get(
            "intangible_assets", pd.Series(0.0, index=balance.index)
        ).astype(float)
        goodwill = balance.get("goodwill", pd.Series(0.0, index=balance.index)).astype(
            float
        )

        tangible_equity = total_equity - intangible_assets - goodwill
        result = safe_divide(total_liab, tangible_equity)
        return _apply_filter(result, end_date, **kwargs)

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
        total_liab = ctx.fin("total_liabilities")
        total_equity = ctx.fin("total_equity")
        intangible = np.nan_to_num(ctx.fin("intangible_assets"))
        goodwill = np.nan_to_num(ctx.fin("goodwill"))
        te = total_equity - intangible - goodwill
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(te) > 1e-12, total_liab / te, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 其他质量指标 (49-67)
# ============================================================================


@FactorRegistry.register(
    "equity_ratio",
    aliases=["equity_to_asset_ratio"],
)
class EquityToAssetRatioFactor(FactorBase):
    name = "equity_ratio"
    category = "quality"
    description = "权益资产比 = 所有者权益 / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 所有者权益 = 股东权益合计 (TotalEquity)\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 权益资产比 = 所有者权益 / 总资产\n"
        "公式：E/A = TotalEquity / TotalAssets\n"
        "经济含义：衡量企业资产中由股东投入的比例，反映财务稳健程度\n"
        "符号处理/解读：值越高说明财务杠杆越低，偿债能力越强；值越低说明负债比例越高\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：与资产负债率互补，两者之和为1\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_equity" not in df.columns or "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(
            df["total_equity"].astype(float), df["total_assets"].astype(float)
        )

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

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
        total_assets = ctx.fin("total_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, total_equity / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "equity_to_fixed_asset_ratio",
    aliases=["equity_to_fixed_asset_ratio", "股东权益与固定资产比率"],
)
class EquityToFixedAssetRatioFactor(FactorBase):
    name = "equity_to_fixed_asset_ratio"
    category = "quality"
    description = "股东权益与固定资产比率 = 股东权益 / (固定资产+工程物资+在建工程)"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 股东权益 = 股东权益合计 (TotalEquity)\n"
        "2. 固定资产总额 = 固定资产 + 工程物资 + 在建工程\n"
        "3. 股东权益与固定资产比率 = 股东权益 / 固定资产总额\n"
        "公式：E/FA = TotalEquity / (FixedAssets + EngineeringMaterials + CIP)\n"
        "经济含义：衡量股东权益对固定资产等长期资产的覆盖程度\n"
        "符号处理/解读：值大于1说明股东权益足以覆盖固定资产，无需依赖负债购置长期资产\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于重资产企业的财务稳健性分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        total_equity = balance["total_equity"].astype(float)
        fa = balance.get("fixed_assets", pd.Series(0.0, index=balance.index)).astype(
            float
        )
        em = balance.get(
            "engineering_materials", pd.Series(0.0, index=balance.index)
        ).astype(float)
        cip = balance.get(
            "construction_in_progress", pd.Series(0.0, index=balance.index)
        ).astype(float)

        fixed_total = fa + em + cip
        result = safe_divide(total_equity, fixed_total)
        return _apply_filter(result, end_date, **kwargs)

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
        fa = np.nan_to_num(ctx.fin("fixed_assets"))
        em = np.nan_to_num(ctx.fin("engineering_materials"))
        cip = np.nan_to_num(ctx.fin("construction_in_progress"))
        fixed_total = fa + em + cip
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(fixed_total) > 1e-12, total_equity / fixed_total, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "equity_turnover_rate",
    aliases=["equity_turnover_rate", "股东权益周转率"],
)
class EquityTurnoverRateFactor(FactorBase):
    name = "equity_turnover_rate"
    category = "quality"
    description = "股东权益周转率 = 股东权益 / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "2. 股东权益 = 股东权益合计 (TotalEquity)\n"
        "3. 股东权益周转率 = 股东权益 / TTM营业收入\n"
        "公式：EquityTurnover = TotalEquity / Revenue_TTM\n"
        "经济含义：衡量每单位营收所需的权益投入（商业数据源定义，与标准财务定义 Revenue/Equity 相反）\n"
        "符号处理/解读：值越低说明股东权益运用效率越高\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于对齐商业数据源的权益周转率定义，结合ROE使用效果更佳\n"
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
        if revenue is None or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        total_equity = balance["total_equity"].astype(float)
        common_idx = revenue.index.intersection(total_equity.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        total_equity = total_equity.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(total_equity, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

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
        revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue_ttm) > 1e-12, total_equity / revenue_ttm, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 利润率类 (12-22)
# ============================================================================


@FactorRegistry.register(
    "financial_expense_rate",
    aliases=["financial_expense_rate", "财务费用与营业总收入之比"],
)
class FinancialExpenseRateFactor(FactorBase):
    name = "financial_expense_rate"
    category = "quality"
    description = "财务费用与营业总收入之比 = 财务费用(TTM) / 营业总收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM财务费用 = Σ最近4个季度财务费用，滚动求和\n"
        "2. TTM营业总收入 = Σ最近4个季度营业总收入，滚动求和\n"
        "3. 财务费用率 = TTM财务费用 / TTM营业总收入\n"
        "公式：FinExpRate = FinancialExpense_TTM / Revenue_TTM\n"
        "经济含义：衡量企业融资成本占收入的比例，反映债务融资负担\n"
        "符号处理/解读：值越高说明财务负担越重，利息支出占收入比例越大；负值说明利息收入大于利息支出\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于评估企业融资成本和债务压力\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "financial_expense" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        fin_exp = income["financial_expense"].astype(float)
        common_idx = fin_exp.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        fin_exp = fin_exp.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_fin = _calc_ttm(fin_exp)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_fin, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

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
        fin_exp_ttm = ctx.fin_ttm("financial_expense")
        revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue_ttm) > 1e-12, fin_exp_ttm / revenue_ttm, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "financial_liability_ratio",
    aliases=["financial_liability_ratio"],
)
class FinancialLiabilityFactor(FactorBase):
    name = "financial_liability_ratio"
    category = "quality"
    description = "财务负债率 = (总负债 - 应付账款) / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 融资性负债 = 总负债 - 应付账款 = TotalLiabilities - AccountsPayable\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 财务负债率 = 融资性负债 / 总资产\n"
        "公式：FinLiabRatio = (TotalLiabilities - AccountsPayable) / TotalAssets\n"
        "经济含义：排除经营性负债后的融资性负债占比，衡量真正的融资杠杆\n"
        "符号处理/解读：值越高说明融资性负债越多，财务风险越大\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：比简单资产负债率更准确反映融资风险\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        total_assets = df["total_assets"].astype(float)
        total_liab = df.get(
            "total_liabilities", pd.Series(np.nan, index=df.index)
        ).astype(float)
        accounts_payable = df.get(
            "accounts_payable", pd.Series(0.0, index=df.index)
        ).astype(float)

        financial_liab = total_liab - accounts_payable
        ratio = safe_divide(financial_liab, total_assets)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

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
        total_liab = ctx.fin("total_liabilities")
        ap = np.nan_to_num(ctx.fin("accounts_payable"))
        total_assets = ctx.fin("total_assets")
        fin_liab = total_liab - ap
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, fin_liab / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "fixed_asset_ratio",
    aliases=["fixed_asset_ratio", "固定资产比率"],
)
class FixedAssetRatioFactor(FactorBase):
    name = "fixed_asset_ratio"
    category = "quality"
    description = "固定资产比率 = (固定资产 + 工程物资 + 在建工程) / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 固定资产总额 = 固定资产 + 工程物资 + 在建工程\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 固定资产比率 = 固定资产总额 / 总资产\n"
        "公式：FA_Ratio = (FixedAssets + EngineeringMaterials + CIP) / TotalAssets\n"
        "经济含义：衡量企业资产中固定资产及长期工程资产的比重，反映资产结构的重资产程度\n"
        "符号处理/解读：值越高说明资产越重，折旧压力越大，流动性越差\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于分析企业资产结构的重资产/轻资产特征\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        fa = balance.get("fixed_assets", pd.Series(0.0, index=balance.index)).astype(
            float
        )
        em = balance.get(
            "engineering_materials", pd.Series(0.0, index=balance.index)
        ).astype(float)
        cip = balance.get(
            "construction_in_progress", pd.Series(0.0, index=balance.index)
        ).astype(float)

        fixed_total = fa + em + cip
        result = safe_divide(fixed_total, total_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        fa = np.nan_to_num(ctx.fin("fixed_assets"))
        em = np.nan_to_num(ctx.fin("engineering_materials"))
        cip = np.nan_to_num(ctx.fin("construction_in_progress"))
        total_assets = ctx.fin("total_assets")
        fixed_total = fa + em + cip
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, fixed_total / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "fixed_assets_turnover_rate",
    aliases=["fixed_assets_turnover_rate", "固定资产周转率"],
)
class FixedAssetsTurnoverRateFactor(FactorBase):
    name = "fixed_assets_turnover_rate"
    category = "quality"
    description = "固定资产周转率 = 过去12个月营业收入 / 过去12个月平均(固定资产+工程物资+在建工程)"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "2. 固定资产总额 = 固定资产 + 工程物资 + 在建工程\n"
        "3. 固定资产均值 = AvgQ(固定资产总额) = (FAₜ + FAₜ₋₁ + FAₜ₋₂ + FAₜ₋₃) / 4\n"
        "4. 固定资产周转率 = TTM营业收入 / 固定资产均值\n"
        "公式：FA_Turnover = Revenue_TTM / AvgQ(FixedAssets_Total, 4)\n"
        "经济含义：衡量企业固定资产的使用效率，反映每单位固定资产创造的收入\n"
        "符号处理/解读：值越高说明固定资产利用效率越高，投资效益越好\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于重资产行业的企业效率对比\n"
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
        if revenue is None:
            return pd.Series(dtype=float)

        fa = balance.get("fixed_assets", pd.Series(0.0, index=balance.index)).astype(
            float
        )
        em = balance.get(
            "engineering_materials", pd.Series(0.0, index=balance.index)
        ).astype(float)
        cip = balance.get(
            "construction_in_progress", pd.Series(0.0, index=balance.index)
        ).astype(float)

        fixed_total = fa + em + cip

        common_idx = revenue.index.intersection(fixed_total.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        fixed_total = fixed_total.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        avg_fixed = _calc_avg_q(fixed_total)
        result = safe_divide(ttm_revenue, avg_fixed)
        return _apply_filter(result, end_date, **kwargs)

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
        revenue_ttm = ctx.fin_ttm("total_revenue")
        fa_avg = np.nan_to_num(ctx.fin_avgq("fixed_assets"))
        em_avg = np.nan_to_num(ctx.fin_avgq("engineering_materials"))
        cip_avg = np.nan_to_num(ctx.fin_avgq("construction_in_progress"))
        avg_fixed = fa_avg + em_avg + cip_avg
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(avg_fixed) > 1e-12, revenue_ttm / avg_fixed, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "goods_service_cash_to_operating_revenue_ttm",
    aliases=["goods_service_cash_to_operating_revenue_ttm"],
)
class GoodsServiceCashToOperatingRevenueTTMFactor(FactorBase):
    name = "goods_service_cash_to_operating_revenue_ttm"
    category = "quality"
    description = "销售商品提供劳务收到的现金与营业收入之比"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和利润表 (table='income') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM销售商品提供劳务收到的现金 = Σ最近4个季度销售商品提供劳务收到的现金，滚动求和\n"
        "2. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "3. 现金营收比 = TTM销售现金 / TTM营业收入\n"
        "公式：GSC_Ratio = GoodsServiceCash_TTM / Revenue_TTM\n"
        "经济含义：衡量企业销售收入的现金回收程度，反映收入质量\n"
        "符号处理/解读：值越接近1说明收入现金实现程度越高；明显小于1说明存在大量赊销\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估盈利质量，结合应收账款周转率分析效果更佳\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "goods_service_cash" not in cashflow.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        gsc = cashflow["goods_service_cash"].astype(float)

        common_idx = gsc.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        gsc = gsc.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_gsc = _calc_ttm(gsc)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_gsc, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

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
        gsc_ttm = ctx.fin_ttm("goods_service_cash")
        revenue_ttm = ctx.fin_ttm("total_revenue")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue_ttm) > 1e-12, gsc_ttm / revenue_ttm, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "gross_income_ratio_ttm",
    aliases=["销售毛利率TTM"],
)
class GrossIncomeRatioTTMQualityFactor(FactorBase):
    name = "gross_income_ratio_ttm"
    category = "quality"
    description = "销售毛利率TTM = (营业收入(TTM) - 营业成本(TTM)) / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "2. TTM营业成本 = Σ最近4个季度营业成本，滚动求和\n"
        "3. 销售毛利率 = (TTM营业收入 - TTM营业成本) / TTM营业收入\n"
        "公式：GrossMargin = (Revenue_TTM - Cost_TTM) / Revenue_TTM\n"
        "经济含义：衡量企业核心业务的盈利空间，反映产品定价能力和成本控制水平\n"
        "符号处理/解读：值越高说明产品或服务的附加值越高，盈利能力越强\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：广泛用于同行业盈利能力对比和定价能力分析\n"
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
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        ttm_cost = _calc_ttm(cost)
        result = safe_divide(ttm_revenue - ttm_cost, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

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
        revenue_ttm = ctx.fin_ttm("total_revenue")
        cost_ttm = ctx.fin_ttm("operating_cost")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(revenue_ttm) > 1e-12,
                (revenue_ttm - cost_ttm) / revenue_ttm,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "intangible_asset_ratio",
    aliases=["intangible_asset_ratio", "无形资产比率"],
)
class IntangibleAssetRatioFactor(FactorBase):
    name = "intangible_asset_ratio"
    category = "quality"
    description = "无形资产比率 = (无形资产 + 研发支出 + 商誉) / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表 (table='balance') 和利润表 (table='income') 季度数据\n"
        "构造/计算方法：\n"
        "1. 无形资产总额 = 无形资产 + 研发支出 + 商誉\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 无形资产比率 = 无形资产总额 / 总资产\n"
        "公式：Intang_Ratio = (IntangibleAssets + RD_Expense + Goodwill) / TotalAssets\n"
        "经济含义：衡量企业资产中无形资产的比重，反映企业的轻资产程度和知识资本密集度\n"
        "符号处理/解读：值越高说明资产结构中无形资产占比越大，资产重置价值可能被高估\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于科技、医药等知识密集型企业分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)
        income = _normalize_income(income_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        ia = balance.get(
            "intangible_assets", pd.Series(0.0, index=balance.index)
        ).astype(float)
        gw = balance.get("goodwill", pd.Series(0.0, index=balance.index)).astype(float)

        rd = pd.Series(0.0, index=balance.index)
        if not income.empty and "rd_expense" in income.columns:
            rd = income["rd_expense"].astype(float).reindex(balance.index).fillna(0.0)

        intangible_total = ia + gw + rd
        result = safe_divide(intangible_total, total_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        ia = np.nan_to_num(ctx.fin("intangible_assets"))
        gw = np.nan_to_num(ctx.fin("goodwill"))
        rd = np.nan_to_num(ctx.fin("rd_expense"))
        intangible_total = ia + gw + rd
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, intangible_total / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "inventory_turnover_days",
    aliases=["inventory_turnover_days"],
)
class InventoryTurnoverDaysFactor(FactorBase):
    name = "inventory_turnover_days"
    category = "quality"
    description = "存货周转天数 = 365 / 存货周转率"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 inventory_turnover_rate 因子\n"
        "构造/计算方法：\n"
        "1. 存货周转率 = TTM(营业成本) / 存货\n"
        "2. 存货周转天数 = 365 / 存货周转率\n"
        "公式：Inventory_Days = 365 / (Cost_TTM / Inventory)\n"
        "经济含义：反映企业从购入存货到销售的平均天数，衡量存货管理效率\n"
        "符号处理/解读：天数越短说明存货变现越快，管理效率越高；天数越长说明存货积压\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：适用于同行业对比分析，不同行业存货周转特性差异大\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        turnover_rate = FactorRegistry.get("inventory_turnover_rate")
        if turnover_rate is None:
            return pd.Series(dtype=float)
        rate = turnover_rate.compute(symbol, end_date=end_date, **kwargs)
        result = safe_divide(365, rate)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        target = FactorRegistry.get("inventory_turnover_rate")
        if target is None:
            return pd.DataFrame()
        df = target.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        return safe_divide(365, df)


@FactorRegistry.register(
    "inventory_turnover_rate",
    aliases=["inventory_turnover_rate"],
)
class InventoryTurnoverRateFactor(FactorBase):
    name = "inventory_turnover_rate"
    category = "quality"
    description = "存货周转率 = 营业成本(TTM) / 存货"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM营业成本 = Σ最近4个季度营业成本，滚动求和\n"
        "2. 存货 = 存货 (Inventory)\n"
        "3. 存货周转率 = TTM营业成本 / 存货\n"
        "公式：Inventory_Rate = Cost_TTM / Inventory\n"
        "经济含义：衡量企业存货的周转速度，反映存货管理效率\n"
        "符号处理/解读：值越高说明存货周转越快，资金占用越少；值越低说明存货积压可能越大\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于同行业对比和存货管理效率分析\n"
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
            logger.debug(
                "inventory_turnover_rate: 缺少operating_cost或inventory字段, symbol=%s",
                symbol,
            )
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        inventory = balance["inventory"].astype(float)

        common_idx = cost.index.intersection(inventory.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        inventory = inventory.loc[common_idx]

        ttm_cost = _calc_ttm(cost)
        result = safe_divide(ttm_cost, inventory)
        return _apply_filter(result, end_date, **kwargs)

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
        cost_ttm = ctx.fin_ttm("operating_cost")
        inventory = ctx.fin("inventory")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(inventory) > 1e-12, cost_ttm / inventory, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "invest_income_associates_to_total_profit",
    aliases=["invest_income_associates_to_total_profit"],
)
class InvestIncomeAssociatesToTotalProfitFactor(FactorBase):
    name = "invest_income_associates_to_total_profit"
    category = "quality"
    description = "对联营和合营公司投资收益 / 利润总额"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 对联营和合营公司投资收益 = invest_income_associates\n"
        "2. 利润总额 = total_profit\n"
        "3. 投资占比 = 对联营合营投资收益 / 利润总额\n"
        "公式：InvestIncome_Ratio = InvestIncomeAssociates / TotalProfit\n"
        "经济含义：衡量对联营/合营企业的投资收益在利润总额中的占比\n"
        "符号处理/解读：值越高说明利润对联营/合营投资收益的依赖越大，盈利可持续性可能较差\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估盈利质量，投资收益占比过高可能降低利润稳定性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        invest_income = income.get(
            "invest_income_associates", pd.Series(np.nan, index=income.index)
        ).astype(float)

        result = safe_divide(invest_income, total_profit)
        return _apply_filter(result, end_date, **kwargs)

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
        invest_income = ctx.fin("invest_income_associates")
        total_profit = ctx.fin("total_profit")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_profit) > 1e-12,
                invest_income / total_profit,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "leverage_quality",
    aliases=["leverage_quality", "杠杆率"],
)
class LeverageQualityFactor(FactorBase):
    name = "leverage_quality"
    category = "quality"
    description = "杠杆率 = 总资产 / 净资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 总资产 = 资产总计 (TotalAssets)\n"
        "2. 净资产 = 股东权益合计 (TotalEquity)\n"
        "3. 杠杆率 = 总资产 / 净资产\n"
        "公式：Leverage = TotalAssets / TotalEquity\n"
        "经济含义：衡量企业的财务杠杆倍数，反映资产对净资产的放大倍数\n"
        "符号处理/解读：值越高说明财务杠杆越大，财务风险越高；值越低说明财务结构越稳健\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：广泛用于评估企业财务风险和资本结构\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns or "total_equity" not in df.columns:
            return pd.Series(dtype=float)

        ratio = safe_divide(
            df["total_assets"].astype(float), df["total_equity"].astype(float)
        )

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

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
        total_equity = ctx.fin("total_equity")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_equity) > 1e-12, total_assets / total_equity, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("liquidity")
class LiquidityFactor(FactorBase):
    name = "liquidity"
    category = "quality"
    description = "流动性 (同流动比率)"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 current_ratio 因子\n"
        "构造/计算方法：\n"
        "1. 流动资产 = 流动资产合计 (CurrentAssets)\n"
        "2. 流动负债 = 流动负债合计 (CurrentLiabilities)\n"
        "3. 流动性 = 流动资产 / 流动负债 = CurrentRatio\n"
        "公式：Liquidity = CurrentAssets / CurrentLiabilities\n"
        "经济含义：与流动比率相同，衡量企业短期偿债能力\n"
        "符号处理/解读：同流动比率，通常大于2较安全，大于1可覆盖短期债务\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：与 current_ratio 为同一指标的别名\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        factor = FactorRegistry.get("current_ratio")
        if factor is None:
            return pd.Series(dtype=float)
        return factor.compute(symbol, end_date=end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        target = FactorRegistry.get("current_ratio")
        if target is None:
            return pd.DataFrame()
        return target.compute_batch(symbols, end_date=end_date, _ctx=_ctx, **kwargs)


@FactorRegistry.register(
    "long_debt_to_asset_ratio",
    aliases=["long_debt_to_asset_ratio", "长期借款与资产总计之比"],
)
class LongDebtToAssetRatioFactor(FactorBase):
    name = "long_debt_to_asset_ratio"
    category = "quality"
    description = "长期借款与资产总计之比 = 长期借款 / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 长期借款 = 长期借款 (LongTermDebt)\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 长期借款与资产总计之比 = 长期借款 / 总资产\n"
        "公式：LongDebt_Asset = LongTermDebt / TotalAssets\n"
        "经济含义：衡量企业资产中有多少来自长期借款融资\n"
        "符号处理/解读：值越高说明长期借款依赖越大，长期偿债压力越大\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于分析企业长期融资结构和偿债风险\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        long_term_debt = balance.get(
            "long_term_debt", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        result = safe_divide(long_term_debt, total_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        long_term_debt = ctx.fin("long_term_debt")
        total_assets = ctx.fin("total_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12,
                long_term_debt / total_assets,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "long_debt_to_working_capital_ratio",
    aliases=["long_debt_to_working_capital_ratio", "长期负债与营运资金比率"],
)
class LongDebtToWorkingCapitalRatioFactor(FactorBase):
    name = "long_debt_to_working_capital_ratio"
    category = "quality"
    description = (
        "长期负债与营运资金比率 = 非流动负债合计 / (流动资产合计 - 流动负债合计)"
    )
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 非流动负债 = 非流动负债合计 (NonCurrentLiabilities)\n"
        "2. 营运资金 = 流动资产 - 流动负债 = CurrentAssets - CurrentLiabilities\n"
        "3. 长期负债与营运资金比率 = 非流动负债 / 营运资金\n"
        "公式：LongDebt_WC = NonCurrentLiabilities / (CurrentAssets - CurrentLiabilities)\n"
        "经济含义：衡量长期负债与营运资金的比例关系，反映长期偿债能力\n"
        "符号处理/解读：值越低说明营运资金对长期负债的覆盖越充分，偿债能力越强\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于评估企业长期偿债风险\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if (
            "current_assets" not in balance.columns
            or "current_liabilities" not in balance.columns
        ):
            return pd.Series(dtype=float)

        current_assets = balance["current_assets"].astype(float)
        current_liabilities = balance["current_liabilities"].astype(float)
        non_current_liab = balance.get(
            "non_current_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        working_capital = current_assets - current_liabilities
        result = safe_divide(non_current_liab, working_capital)
        return _apply_filter(result, end_date, **kwargs)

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
        non_current_liab = ctx.fin("non_current_liabilities")
        current_assets = ctx.fin("current_assets")
        current_liabilities = ctx.fin("current_liabilities")
        working_capital = current_assets - current_liabilities
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(working_capital) > 1e-12,
                non_current_liab / working_capital,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 杠杆类 (46-48)
# ============================================================================


@FactorRegistry.register(
    "long_term_debt_ratio",
    aliases=["long_term_debt_to_asset_ratio"],
)
class LongTermDebtRatioFactor(FactorBase):
    name = "long_term_debt_ratio"
    category = "quality"
    description = "长期负债率 = 长期负债 / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 长期负债 = 长期借款 (LongTermDebt)，若缺失则用 TotalLiabilities - CurrentLiabilities 估算\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 长期负债率 = 长期负债 / 总资产\n"
        "公式：LTDebt_Ratio = LongTermDebt / TotalAssets\n"
        "经济含义：衡量企业资产中长期负债融资的比例\n"
        "符号处理/解读：值越高说明长期融资依赖越大，长期偿债压力越大\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估企业长期资本结构和债务期限结构\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        if "total_assets" not in df.columns:
            return pd.Series(dtype=float)

        total_assets = df["total_assets"].astype(float)

        long_term_debt = df.get("long_term_debt")
        if long_term_debt is None:
            total_liab = df.get("total_liabilities", pd.Series(np.nan, index=df.index))
            current_liab = df.get("current_liabilities", pd.Series(0.0, index=df.index))
            long_term_debt = total_liab.astype(float) - current_liab.astype(float)
        else:
            long_term_debt = long_term_debt.astype(float)

        ratio = safe_divide(long_term_debt, total_assets)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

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
        long_term_debt = ctx.fin("long_term_debt")
        total_assets = ctx.fin("total_assets")
        total_liab = ctx.fin("total_liabilities")
        current_liab = ctx.fin("current_liabilities")
        lt_debt_computed = total_liab - current_liab
        lt_debt = np.where(np.isnan(long_term_debt), lt_debt_computed, long_term_debt)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, lt_debt / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "long_term_debt_to_asset_ratio",
    aliases=["long_term_debt_to_asset_ratio"],
)
class LongTermDebtToAssetRatioQualityFactor(FactorBase):
    name = "long_term_debt_to_asset_ratio"
    category = "quality"
    description = "长期负债与资产总计之比 = 非流动负债合计 / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 非流动负债合计 = NonCurrentLiabilities\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 长期负债与资产总计之比 = 非流动负债合计 / 总资产\n"
        "公式：LTDebt_Asset = NonCurrentLiabilities / TotalAssets\n"
        "经济含义：衡量总资产中由非流动负债(长期债务)融资的比例\n"
        "符号处理/解读：值越高说明长期债务占比越大，长期财务风险越高\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于评估企业长期偿债能力和资本结构\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        non_current_liab = balance.get(
            "non_current_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        result = safe_divide(non_current_liab, total_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        non_current_liab = ctx.fin("non_current_liabilities")
        total_assets = ctx.fin("total_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12,
                non_current_liab / total_assets,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "maximum_margin",
    aliases=["maximum_margin", "最大盈利水平"],
)
class MaximumMarginFactor(FactorBase):
    name = "maximum_margin"
    category = "quality"
    description = "最大盈利水平 = max(margin_stability, DEGM_8y)"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 margin_stability 和 DEGM_8y 因子\n"
        "构造/计算方法：\n"
        "1. Margin_Stability = mean(GM_TTM) / std(GM_TTM)，滚动32期\n"
        "2. DEGM_8y = ((1+DEGM₁)×(1+DEGM₂)×...×(1+DEGM₈))^(1/8) - 1\n"
        "3. Maximum_Margin = max(Margin_Stability, DEGM_8y)\n"
        "公式：MaxMargin = max(Mean(GM)/Std(GM), CAGR₈(DEGM))\n"
        "经济含义：从盈利稳定性和毛利率增长两个维度取最优值，综合衡量盈利水平\n"
        "符号处理/解读：值越高说明企业在盈利稳定性或毛利率增长方面表现越优\n"
        "缺失处理：任一上游因子返回空时返回空 float Series\n"
        "使用场景/局限：用于综合评估企业长期盈利表现\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ms_factor = FactorRegistry.get("margin_stability")
        degm_8y_factor = FactorRegistry.get("degm_ttm_8y")

        if ms_factor is None or degm_8y_factor is None:
            return pd.Series(dtype=float)

        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        ms = ms_factor.compute(symbol, end_date=end_date, **sub_kwargs)
        degm_8y = degm_8y_factor.compute(symbol, end_date=end_date, **sub_kwargs)

        common_idx = ms.index.intersection(degm_8y.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = pd.DataFrame(
            {"ms": ms.loc[common_idx], "degm_8y": degm_8y.loc[common_idx]}
        ).max(axis=1)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ms_factor = FactorRegistry.get("margin_stability")
        degm_8y_factor = FactorRegistry.get("degm_ttm_8y")
        if ms_factor is None or degm_8y_factor is None:
            return pd.DataFrame()
        sub_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
        series_list = []
        for sym in symbols:
            ms = ms_factor.compute(sym, end_date=end_date, **sub_kwargs)
            degm_8y = degm_8y_factor.compute(sym, end_date=end_date, **sub_kwargs)
            if ms.empty and degm_8y.empty:
                continue
            common_idx = ms.index.intersection(degm_8y.index)
            if len(common_idx) == 0:
                result = ms if not ms.empty else degm_8y
            else:
                result = pd.DataFrame(
                    {"ms": ms.loc[common_idx], "degm_8y": degm_8y.loc[common_idx]}
                ).max(axis=1)
            if not result.empty:
                series_list.append(result.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


# (已删除) net_asset_growth_rate 与 financials.py 的版本代码完全相同，统一使用 financials.py 版本
# @FactorRegistry.register(
#     "net_asset_growth_rate",
#     aliases=["net_asset_growth_rate"],
# )
# class NetAssetGrowthRateFactor(FactorBase):
#     name = "net_asset_growth_rate"
#     category = "quality"
#     description = "净资产增长率 = (当季股东权益 / 三季度前股东权益) - 1"
#
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
#         balance = _normalize_balance(balance_raw)
#
#         if balance.empty or "total_equity" not in balance.columns:
#             return pd.Series(dtype=float)
#
#         total_equity = balance["total_equity"].astype(float)
#         if len(total_equity) < 4:
#             return pd.Series(dtype=float)
#
#         equity_prev = total_equity.shift(3)
#         result = safe_divide(total_equity, equity_prev) - 1
#         return _apply_filter(result, end_date, **kwargs)


@FactorRegistry.register(
    "net_non_operating_income_to_total_profit",
    aliases=["net_non_operating_income_to_total_profit"],
)
class NetNonOperatingIncomeToTotalProfitFactor(FactorBase):
    name = "net_non_operating_income_to_total_profit"
    category = "quality"
    description = "营业外收支利润净额 / 利润总额"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 营业外收支净额 = 非经常性收入 - 非经常性支出 = NonOperatingIncome - NonOperatingExpense\n"
        "2. 利润总额 = total_profit\n"
        "3. 营业外收支占比 = 营业外收支净额 / 利润总额\n"
        "公式：NOI_Ratio = (NonOperatingIncome - NonOperatingExpense) / TotalProfit\n"
        "经济含义：衡量非经常性损益在利润总额中的占比\n"
        "符号处理/解读：值越高说明利润中非经常性部分占比越大，盈利质量可能越低\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估盈利的可持续性和质量\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        noi = income.get(
            "non_operating_income", pd.Series(0.0, index=income.index)
        ).astype(float)
        noe = income.get(
            "non_operating_expense", pd.Series(0.0, index=income.index)
        ).astype(float)

        net_noi = noi - noe
        result = safe_divide(net_noi, total_profit)
        return _apply_filter(result, end_date, **kwargs)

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
        total_profit = ctx.fin("total_profit")
        noi = ctx.fin("non_operating_income")
        noe = ctx.fin("non_operating_expense")
        net_noi = noi - noe
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_profit) > 1e-12,
                net_noi / total_profit,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_to_asset",
    aliases=["net_operate_cash_flow_to_asset", "总资产现金回收率"],
)
class NetOperateCashFlowToAssetFactor(FactorBase):
    name = "net_operate_cash_flow_to_asset"
    category = "quality"
    description = "总资产现金回收率 = 经营活动产生的现金流量净额(ttm) / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM经营活动现金流量净额 = Σ最近4个季度经营活动现金流量净额，滚动求和\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 总资产现金回收率 = TTM经营活动现金流量净额 / 总资产\n"
        "公式：CFO_A = NOCF_TTM / TotalAssets\n"
        "经济含义：衡量企业总资产创造经营现金的能力，是现金流维度的资产回报率\n"
        "符号处理/解读：值越高说明资产产生现金的能力越强，盈利质量越好\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：与ROA结合使用可判断盈利的现金实现程度\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if (
            "net_operate_cash_flow" not in cashflow.columns
            or "total_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        common_idx = nocf.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)
        result = safe_divide(ttm_nocf, total_assets)
        return _apply_filter(result, end_date, **kwargs)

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
        nocf_ttm = ctx.fin_ttm("net_operate_cash_flow")
        total_assets = ctx.fin("total_assets")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(total_assets) > 1e-12, nocf_ttm / total_assets, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_to_net_debt",
    aliases=["net_operate_cash_flow_to_net_debt"],
)
class NetOperateCashFlowToNetDebtFactor(FactorBase):
    name = "net_operate_cash_flow_to_net_debt"
    category = "quality"
    description = "经营活动产生现金流量净额 / 净债务"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 经营活动现金流量净额 = net_operate_cash_flow\n"
        "2. 净债务 = 总负债 - 货币资金 = TotalLiabilities - MonetaryFund\n"
        "3. 现金净债务比 = 经营活动现金流量净额 / 净债务\n"
        "公式：CFO_ND = NOCF / (TotalLiabilities - MonetaryFund)\n"
        "经济含义：衡量企业经营现金流覆盖净债务的能力\n"
        "符号处理/解读：值越高说明经营现金流对净债务的覆盖能力越强，偿债能力越好\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估企业用经营现金流偿还债务的能力\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        total_liab = balance.get(
            "total_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        monetary = balance.get(
            "monetary_fund", pd.Series(0.0, index=balance.index)
        ).astype(float)

        net_debt = total_liab - monetary

        common_idx = nocf.index.intersection(net_debt.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        net_debt = net_debt.loc[common_idx]

        result = safe_divide(nocf, net_debt)
        return _apply_filter(result, end_date, **kwargs)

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
        nocf = ctx.fin("net_operate_cash_flow")
        total_liab = ctx.fin("total_liabilities")
        monetary = ctx.fin("monetary_fund")
        net_debt = total_liab - monetary
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(net_debt) > 1e-12, nocf / net_debt, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_to_operate_income",
    aliases=["net_operate_cash_flow_to_operate_income"],
)
class NetOperateCashFlowToOperateIncomeFactor(FactorBase):
    name = "net_operate_cash_flow_to_operate_income"
    category = "quality"
    description = "经营活动产生的现金流量净额与经营活动净收益之比"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和利润表 (table='income') 季度数据\n"
        "构造/计算方法：\n"
        "1. 经营活动现金流量净额 = net_operate_cash_flow\n"
        "2. 经营活动净收益 = net_operate_income\n"
        "3. 现金-operate比率 = 经营活动现金流量净额 / 经营活动净收益\n"
        "公式：CFO_NOI = NOCF / NetOperateIncome\n"
        "经济含义：衡量经营活动净收益的现金实现程度，反映核心业务盈利质量\n"
        "符号处理/解读：大于1说明收益现金实现充分，盈利质量高；小于1说明收益未完全变现\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估核心业务的盈利质量\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        income = _normalize_income(income_raw)

        if cashflow.empty or income.empty:
            return pd.Series(dtype=float)
        if "net_operate_cash_flow" not in cashflow.columns:
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        net_operate_income = income.get(
            "net_operate_income", pd.Series(np.nan, index=income.index)
        ).astype(float)

        common_idx = nocf.index.intersection(net_operate_income.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        net_operate_income = net_operate_income.loc[common_idx]

        result = safe_divide(nocf, net_operate_income)
        return _apply_filter(result, end_date, **kwargs)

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
        nocf = ctx.fin("net_operate_cash_flow")
        net_operate_income = ctx.fin("net_operate_income")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(net_operate_income) > 1e-12,
                nocf / net_operate_income,
                np.nan,
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_to_total_current_liability",
    aliases=["net_operate_cash_flow_to_total_current_liability", "现金流动负债比"],
)
class NetOperateCashFlowToTotalCurrentLiabilityFactor(FactorBase):
    name = "net_operate_cash_flow_to_total_current_liability"
    category = "quality"
    description = "现金流动负债比 = 经营活动产生的现金流量净额(TTM) / 流动负债合计"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM经营活动现金流量净额 = Σ最近4个季度经营活动现金流量净额，滚动求和\n"
        "2. 流动负债合计 = CurrentLiabilities\n"
        "3. 现金流动负债比 = TTM经营活动现金流量净额 / 流动负债合计\n"
        "公式：CFO_CL = NOCF_TTM / CurrentLiabilities\n"
        "经济含义：衡量企业用经营现金流偿还短期债务的能力\n"
        "符号处理/解读：值越高说明短期偿债能力越强，流动性风险越低\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估企业短期偿债能力和流动性风险\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)
        if (
            "net_operate_cash_flow" not in cashflow.columns
            or "current_liabilities" not in balance.columns
        ):
            return pd.Series(dtype=float)

        nocf = cashflow["net_operate_cash_flow"].astype(float)
        current_liab = balance["current_liabilities"].astype(float)

        common_idx = nocf.index.intersection(current_liab.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        nocf = nocf.loc[common_idx]
        current_liab = current_liab.loc[common_idx]

        ttm_nocf = _calc_ttm(nocf)
        result = safe_divide(ttm_nocf, current_liab)
        return _apply_filter(result, end_date, **kwargs)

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
        nocf_ttm = ctx.fin_ttm("net_operate_cash_flow")
        current_liab = ctx.fin("current_liabilities")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(current_liab) > 1e-12, nocf_ttm / current_liab, np.nan
            )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_operate_cash_flow_to_total_liability",
    aliases=["net_operate_cash_flow_to_total_liability"],
)
class NetOperateCashFlowToTotalLiabilityFactor(FactorBase):
    name = "net_operate_cash_flow_to_total_liability"
    category = "quality"
    description = "经营活动产生的现金流量净额 / 负债合计"
    detail = (
        "数据来源：从 self.data_source 获取现金流量表 (table='cashflow') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 经营活动现金流量净额 = net_operate_cash_flow\n"
        "2. 总负债 = 负债合计 (TotalLiabilities)\n"
        "3. 现金总负债比 = 经营活动现金流量净额 / 总负债\n"
        "公式：CFO_TL = NOCF / TotalLiabilities\n"
        "经济含义：衡量企业经营现金流偿还全部债务的能力\n"
        "符号处理/解读：值越高说明偿债能力越强，经营现金流对债务覆盖越好\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于综合评估企业的偿债能力和现金流健康状况\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)

        depreciation = _get_col(
            cashflow,
            ["depreciation_amortization", "depreciation", "fixed_assets_depreciation"],
        )
        if depreciation is None or depreciation.dropna().empty:
            return pd.Series(1.0, index=cashflow.index, name="DEPI")

        if (
            "total_assets" not in balance.columns
            or "current_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ta = balance["total_assets"].astype(float)
        ca = balance["current_assets"].astype(float)
        nca = ta - ca

        common_idx = depreciation.index.intersection(nca.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        depreciation = depreciation.loc[common_idx]
        nca = nca.loc[common_idx]

        dep_ratio = safe_divide(depreciation, depreciation + nca)
        dep_ratio_prev = dep_ratio.shift(4)
        result = safe_divide(dep_ratio_prev, dep_ratio)
        return _apply_filter(result, end_date, **kwargs)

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
        nocf = ctx.fin("net_operate_cash_flow")
        total_liab = ctx.fin("total_liabilities")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(np.abs(total_liab) > 1e-12, nocf / total_liab, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "net_profit_ratio",
    aliases=["net_profit_ratio", "net_profit_margin"],
)
class NetProfitRatioQualityFactor(FactorBase):
    name = "net_profit_ratio"
    category = "quality"
    description = "销售净利率 = 净利润(TTM) / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM净利润 = Σ最近4个季度净利润，滚动求和\n"
        "2. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "3. 销售净利率 = TTM净利润 / TTM营业收入\n"
        "公式：NetProfitRatio = NetProfit_TTM / Revenue_TTM\n"
        "经济含义：衡量企业每单位收入最终转化为净利润的能力，反映综合盈利水平\n"
        "符号处理/解读：值越高说明盈利能力越强，但需考虑行业特征\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：是核心盈利指标，广泛用于同行业对比分析\n"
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
        common_idx = net_profit.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_profit = _calc_ttm(net_profit)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_profit, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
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
        net_profit_ttm = ctx.fin_ttm("net_profit")
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        operating_revenue_ttm = ctx.fin_ttm("operating_revenue")
        revenue_ttm = np.where(
            np.isnan(total_revenue_ttm), operating_revenue_ttm, total_revenue_ttm
        )
        result = safe_divide(net_profit_ttm, revenue_ttm)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "non_current_asset_ratio",
    aliases=["non_current_asset_ratio", "非流动资产比率"],
)
class NonCurrentAssetRatioFactor(FactorBase):
    name = "non_current_asset_ratio"
    category = "quality"
    description = "非流动资产比率 = 非流动资产合计 / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 非流动资产合计 = NonCurrentAssets\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 非流动资产比率 = 非流动资产合计 / 总资产\n"
        "公式：NCA_Ratio = NonCurrentAssets / TotalAssets\n"
        "经济含义：衡量企业资产中长期资产的比重，反映资产的流动性结构\n"
        "符号处理/解读：值越高说明资产流动性越差，资产变现能力越弱\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于分析企业资产结构和流动性特征\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        total_assets = balance["total_assets"].astype(float)
        nca = balance.get(
            "non_current_assets", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        result = safe_divide(nca, total_assets)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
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
        non_current_assets = ctx.fin("non_current_assets")
        total_assets = ctx.fin("total_assets")
        result = safe_divide(non_current_assets, total_assets)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_cost_to_operating_revenue_ratio",
    aliases=["operating_cost_to_operating_revenue_ratio", "销售成本率"],
)
class OperatingCostToOperatingRevenueRatioFactor(FactorBase):
    name = "operating_cost_to_operating_revenue_ratio"
    category = "quality"
    description = "销售成本率 = 营业成本(TTM) / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM营业成本 = Σ最近4个季度营业成本，滚动求和\n"
        "2. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "3. 销售成本率 = TTM营业成本 / TTM营业收入\n"
        "公式：CostRatio = Cost_TTM / Revenue_TTM\n"
        "经济含义：衡量企业每单位收入中成本所占比例，是毛利率的互补指标\n"
        "符号处理/解读：值越低说明成本控制越好，盈利空间越大；毛利率 = 1 - 销售成本率\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：与毛利率配合使用分析成本控制水平\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_cost" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        cost = income["operating_cost"].astype(float)
        common_idx = cost.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        cost = cost.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_cost = _calc_ttm(cost)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_cost, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        import numpy as np

        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        operating_cost_ttm = ctx.fin_ttm("operating_cost")
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        operating_revenue_ttm = ctx.fin_ttm("operating_revenue")
        revenue_ttm = np.where(
            np.isnan(total_revenue_ttm), operating_revenue_ttm, total_revenue_ttm
        )
        result = safe_divide(operating_cost_ttm, revenue_ttm)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_profit_ratio",
    aliases=["operating_profit_ratio", "营业利润率"],
)
class OperatingProfitRatioFactor(FactorBase):
    name = "operating_profit_ratio"
    category = "quality"
    description = "营业利润率 = 营业利润(TTM) / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM营业利润 = Σ最近4个季度营业利润，滚动求和\n"
        "2. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "3. 营业利润率 = TTM营业利润 / TTM营业收入\n"
        "公式：OP_Ratio = OperatingProfit_TTM / Revenue_TTM\n"
        "经济含义：衡量企业核心经营活动的盈利能力，排除非经常性损益和财务费用的影响\n"
        "符号处理/解读：值越高说明核心业务盈利能力越强，经营效率越高\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于同行业核心盈利能力的对比分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        common_idx = op.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        op = op.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_op = _calc_ttm(op)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_op, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        operating_profit_ttm = ctx.fin_ttm("operating_profit")
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        operating_revenue_ttm = ctx.fin_ttm("operating_revenue")
        revenue_ttm = np.where(
            np.isnan(total_revenue_ttm), operating_revenue_ttm, total_revenue_ttm
        )
        result = safe_divide(operating_profit_ttm, revenue_ttm)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_profit_to_operating_revenue",
    aliases=["operating_profit_to_operating_revenue", "营业利润与营业总收入之比"],
)
class OperatingProfitToOperatingRevenueFactor(FactorBase):
    name = "operating_profit_to_operating_revenue"
    category = "quality"
    description = "营业利润与营业总收入之比 = 营业利润(TTM) / 营业总收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM营业利润 = Σ最近4个季度营业利润，滚动求和\n"
        "2. TTM营业总收入 = Σ最近4个季度营业总收入，滚动求和\n"
        "3. 营业利润与营业总收入之比 = TTM营业利润 / TTM营业总收入\n"
        "公式：OP_Revenue = OperatingProfit_TTM / TotalRevenue_TTM\n"
        "经济含义：衡量核心经营活动利润占收入的比例，反映主业盈利能力\n"
        "符号处理/解读：值越高说明主业盈利能力越强，经营效率越高\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于分析企业核心业务的盈利质量\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        common_idx = op.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        op = op.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_op = _calc_ttm(op)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_op, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        operating_profit_ttm = ctx.fin_ttm("operating_profit")
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        result = safe_divide(operating_profit_ttm, total_revenue_ttm)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_profit_to_total_profit",
    aliases=["operating_profit_to_total_profit"],
)
class OperatingProfitToTotalProfitFactor(FactorBase):
    name = "operating_profit_to_total_profit"
    category = "quality"
    description = "经营活动净收益 / 利润总额"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 经营活动净收益 = net_operate_income\n"
        "2. 利润总额 = total_profit\n"
        "3. 经营利润占比 = 经营活动净收益 / 利润总额\n"
        "公式：OP_TP = NetOperateIncome / TotalProfit\n"
        "经济含义：衡量利润总额中经营活动净收益的占比\n"
        "符号处理/解读：值越高说明利润越依赖经营活动，盈利质量越高\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于评估盈利质量，判断利润的可持续性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        net_operate_income = income.get(
            "net_operate_income", pd.Series(np.nan, index=income.index)
        ).astype(float)

        result = safe_divide(net_operate_income, total_profit)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        net_operate_income = ctx.fin("net_operate_income")
        total_profit = ctx.fin("total_profit")
        result = safe_divide(net_operate_income, total_profit)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "operating_tax_to_operating_revenue_ratio_ttm",
    aliases=["operating_tax_to_operating_revenue_ratio_ttm", "销售税金率"],
)
class OperatingTaxToOperatingRevenueRatioTTMFactor(FactorBase):
    name = "operating_tax_to_operating_revenue_ratio_ttm"
    category = "quality"
    description = "销售税金率 = 营业税金及附加(TTM) / 营业收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM营业税金及附加 = Σ最近4个季度营业税金及附加，滚动求和\n"
        "2. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "3. 销售税金率 = TTM营业税金及附加 / TTM营业收入\n"
        "公式：TaxRatio = OperatingTax_TTM / Revenue_TTM\n"
        "经济含义：衡量企业每单位收入所承担的税费负担\n"
        "符号处理/解读：值越高说明税负越重，不同行业和地区差异较大\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于分析企业税负水平及其变动趋势\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_tax" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op_tax = income["operating_tax"].astype(float)
        common_idx = op_tax.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        op_tax = op_tax.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_tax = _calc_ttm(op_tax)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_tax, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        operating_tax_ttm = ctx.fin_ttm("operating_tax")
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        operating_revenue_ttm = ctx.fin_ttm("operating_revenue")
        revenue_ttm = np.where(
            np.isnan(total_revenue_ttm), operating_revenue_ttm, total_revenue_ttm
        )
        result = safe_divide(operating_tax_ttm, revenue_ttm)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "profit_margin_ttm",
    aliases=["profit_margin_ttm", "销售利润率TTM"],
)
class ProfitMarginTTMFactor(FactorBase):
    name = "profit_margin_ttm"
    category = "quality"
    description = "销售利润率（单季度）= 营业利润 / 营业收入"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 营业利润 = operating_profit（当期单季度值，非TTM）\n"
        "2. 营业收入 = operating_revenue（当期单季度值，非TTM）\n"
        "3. 销售利润率 = 营业利润 / 营业收入\n"
        "公式：ProfitMargin = OperatingProfit / OperatingRevenue\n"
        "经济含义：衡量企业当期经营活动的利润率（使用当期单季度值，非滚动TTM）\n"
        "符号处理/解读：值越高说明当期经营效率越高，盈利能力越强\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于短期盈利能力的对比分析\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "operating_profit" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        op = income["operating_profit"].astype(float)
        common_idx = op.index.intersection(revenue.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        op = op.loc[common_idx]
        revenue = revenue.loc[common_idx]

        result = safe_divide(op, revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        operating_profit = ctx.fin("operating_profit")
        total_revenue = ctx.fin("total_revenue")
        operating_revenue = ctx.fin("operating_revenue")
        revenue = np.where(np.isnan(total_revenue), operating_revenue, total_revenue)
        result = safe_divide(operating_profit, revenue)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================================
# 回报率类 (23-27)
# ============================================================================


@FactorRegistry.register(
    "quick_ratio",
    aliases=["quick_ratio", "速动比率"],
)
class QuickRatioFactor(FactorBase):
    name = "quick_ratio"
    category = "quality"
    description = "速动比率 = (流动资产 - 存货) / 流动负债"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 速动资产 = 流动资产 - 存货 = CurrentAssets - Inventory\n"
        "2. 流动负债 = 流动负债合计 (CurrentLiabilities)\n"
        "3. 速动比率 = 速动资产 / 流动负债\n"
        "公式：QuickRatio = (CurrentAssets - Inventory) / CurrentLiabilities\n"
        "经济含义：衡量企业用快速可变现资产偿还短期债务的能力，比流动比率更保守\n"
        "符号处理/解读：通常认为大于1较安全，说明即使存货无法变现也有足够速动资产偿债\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于评估企业短期偿债能力，排除了存货变现不确定性\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        required = ["current_assets", "current_liabilities", "inventory"]
        if not all(c in df.columns for c in required):
            return pd.Series(dtype=float)

        current_assets = df["current_assets"].astype(float)
        current_liabilities = df["current_liabilities"].astype(float)
        inventory = df["inventory"].astype(float)

        quick_assets = current_assets - inventory
        ratio = safe_divide(quick_assets, current_liabilities)

        if end_date:
            ratio = ratio[ratio.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            ratio = ratio.tail(count)

        return ratio

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        current_assets = ctx.fin("current_assets")
        current_liabilities = ctx.fin("current_liabilities")
        inventory = ctx.fin("inventory")
        quick_assets = current_assets - inventory
        result = safe_divide(quick_assets, current_liabilities)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# (已删除) rnoa_ttm 与 financials.py 的 rnoa_ttm 同名但公式不同。financials.py 使用直接法（NOA = total_assets - current_liab）更可靠，保留该版本
# @FactorRegistry.register(
#     "rnoa_ttm",
#     aliases=["rnoa_ttm"],
# )
# class RNOATTMQualityFactor(FactorBase):
#     name = "rnoa_ttm"
#     category = "quality"
#     description = "经营资产回报率TTM = 销售利润率 * 经营资产周转率"
#
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
#         balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
#         income = _normalize_income(income_raw)
#         balance = _normalize_balance(balance_raw)
#
#         if income.empty or balance.empty:
#             return pd.Series(dtype=float)
#
#         revenue = _get_revenue(income)
#         if revenue is None:
#             return pd.Series(dtype=float)
#
#         if "operating_profit" in income.columns:
#             op_profit = income["operating_profit"].astype(float)
#         elif "total_profit" in income.columns:
#             op_profit = income["total_profit"].astype(float)
#         else:
#             return pd.Series(dtype=float)
#
#         total_assets = balance.get("total_assets", pd.Series(np.nan, index=balance.index)).astype(float)
#
#         common_idx = revenue.index.intersection(op_profit.index).intersection(total_assets.index)
#         if len(common_idx) < 4:
#             return pd.Series(dtype=float)
#
#         revenue = revenue.loc[common_idx]
#         op_profit = op_profit.loc[common_idx]
#         total_assets = total_assets.loc[common_idx]
#
#         ttm_revenue = _calc_ttm(revenue)
#         ttm_op_profit = _calc_ttm(op_profit)
#
#         profit_margin = safe_divide(ttm_op_profit, ttm_revenue)
#         asset_turnover = safe_divide(ttm_revenue, total_assets)
#
#         result = profit_margin * asset_turnover
#         return _apply_filter(result, end_date, **kwargs)


@FactorRegistry.register(
    "roa_ttm_eop",
    aliases=["roa_ttm_eop", "资产回报率TTM(期末)"],
)
class ROATTMQualityFactor(FactorBase):
    name = "roa_ttm_eop"
    category = "quality"
    description = "资产回报率TTM(EOP) = 净利润(TTM) / 期末总资产 (区别于 financials.py roa_ttm 使用平均资产)"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM净利润 = Σ最近4个季度净利润，滚动求和\n"
        "2. 期末总资产 = TotalAssets（当期值，非均值）\n"
        "3. ROA(期末) = TTM净利润 / 期末总资产\n"
        "公式：ROA_EOP = NetProfit_TTM / TotalAssets_EOP\n"
        "经济含义：衡量企业利用全部资产创造净利润的效率，使用期末资产而非平均资产\n"
        "符号处理/解读：值越高说明资产利用效率越好，盈利能力越强\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：与使用平均资产的roa_ttm互为补充，对资产变动较大的企业更为敏感\n"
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

        ttm_profit = _calc_ttm(net_profit)
        result = safe_divide(ttm_profit, total_assets)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import (
            get_or_create_ctx,
            vec_to_wide,
        )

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
        net_profit_ttm = ctx.fin_ttm("net_profit")
        total_assets = ctx.fin("total_assets")
        result = safe_divide(net_profit_ttm, total_assets)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "roa_ttm_8y",
    aliases=["roa_ttm_8y", "长期资产回报率TTM"],
)
class ROATTM8YFactor(FactorBase):
    name = "roa_ttm_8y"
    category = "quality"
    description = (
        "长期资产回报率TTM = 8年(1+roa_ttm)的乘积 ^ (1/8) - 1，至少要有近4年数据"
    )
    detail = (
        "数据来源：依赖 FactorRegistry 中的 roa_ttm 因子\n"
        "构造/计算方法：\n"
        "1. 获取ROA_TTM序列：ROA = NetProfit_TTM / AvgQ(TotalAssets, 4)\n"
        "2. 滚动窗口 = 32期（8年）\n"
        "3. 累乘计算：∏(1+ROAₜ) for t in [i-31, i]（窗口内32个季度）\n"
        "4. 年化复合增长率：((1+ROA₁)×(1+ROA₂)×...×(1+ROA₃₂))^(1/8) - 1\n"
        "5. min_periods=16，至少需要4年数据即可计算\n"
        "公式：CAGR₈(ROA) = (∏ᵢ⁼₁³²(1+ROAᵢ))^(1/8) - 1\n"
        "经济含义：衡量ROA在长达8年周期内的年化复合增长率，反映长期资产回报水平\n"
        "符号处理/解读：正值表示长期资产回报呈上升趋势；负值表示长期趋势向下\n"
        "缺失处理：数据不足16个季度时返回空 float Series\n"
        "使用场景/局限：适用于长期投资分析，对短期波动不敏感\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roa_factor = FactorRegistry.get("roa_ttm")
        if roa_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        internal_count = (count + 32) if count else 70

        kwargs_internal = kwargs.copy()
        kwargs_internal["count"] = internal_count
        kwargs_internal.pop("end_date", None)

        roa = roa_factor.compute(symbol, **kwargs_internal)
        if len(roa) < 16:
            return pd.Series(dtype=float)

        one_plus_roa = 1 + roa
        cumulative_product = one_plus_roa.rolling(window=32, min_periods=16).apply(
            lambda x: np.nanprod(x), raw=True
        )
        result = cumulative_product ** (1.0 / 8) - 1
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        roa_factor = FactorRegistry.get("roa_ttm")
        if roa_factor is None:
            return pd.DataFrame()
        kwargs_internal = kwargs.copy()
        count = kwargs.get("count")
        kwargs_internal["count"] = (count + 32) if count else 70
        kwargs_internal.pop("end_date", None)
        kwargs_internal.pop("_ctx", None)
        results = {}
        for sym in symbols:
            roa = roa_factor.compute(sym, end_date=end_date, **kwargs_internal)
            if len(roa) < 16:
                results[sym] = pd.Series(dtype=float)
                continue
            one_plus_roa = 1 + roa
            cumulative_product = one_plus_roa.rolling(window=32, min_periods=16).apply(
                lambda x: np.nanprod(x), raw=True
            )
            results[sym] = cumulative_product ** (1.0 / 8) - 1
        if not results:
            return pd.DataFrame()
        series_list = []
        for sym, series in results.items():
            s = series.rename(sym)
            series_list.append(s)
        concatenated = pd.concat(series_list, axis=1, sort=False)
        try:
            if start_date:
                concatenated = concatenated.loc[
                    concatenated.index >= pd.Timestamp(start_date)
                ]
            if end_date:
                concatenated = concatenated.loc[
                    concatenated.index <= pd.Timestamp(end_date)
                ]
        except (TypeError, ValueError):
            return pd.DataFrame()
        if not isinstance(concatenated.index, pd.DatetimeIndex):
            return pd.DataFrame()
        return concatenated


@FactorRegistry.register(
    "roe_ttm_ni",
    aliases=["roe_ttm_ni", "净利口径ROE_TTM"],
)
class ROETTMNIFactor(FactorBase):
    name = "roe_ttm_ni"
    category = "quality"
    description = "权益回报率TTM(净利口径) = 净利润(TTM) / 平均股东权益"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM净利润 = Σ最近4个季度净利润，滚动求和\n"
        "2. 平均股东权益 = (Eₜ + Eₜ₋₁) / 2，当期与上期平均值\n"
        "3. ROE(TTM) = TTM净利润 / 平均股东权益\n"
        "公式：ROE_TTM = NetProfit_TTM / ((Equityₜ + Equityₜ₋₁) / 2)\n"
        "经济含义：衡量企业为股东创造净利润的能力，是核心盈利指标\n"
        "符号处理/解读：值越高说明股东资本回报率越高，企业盈利能力越强\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：是衡量企业盈利能力的核心指标，广泛应用于杜邦分析\n"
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
        if "net_profit" not in income.columns or "total_equity" not in balance.columns:
            return pd.Series(dtype=float)

        net_profit = income["net_profit"].astype(float)
        total_equity = balance["total_equity"].astype(float)

        common_idx = net_profit.index.intersection(total_equity.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]

        avg_equity = (total_equity + total_equity.shift(1)) / 2
        ttm_profit = _calc_ttm(net_profit)
        result = safe_divide(ttm_profit, avg_equity)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        roe_factor = FactorRegistry.get("roe_ttm_ni")
        if roe_factor is None:
            return pd.DataFrame()
        results = {}
        for sym in symbols:
            results[sym] = roe_factor.compute(sym, end_date=end_date, **kwargs)
        if not results:
            return pd.DataFrame()
        series_list = []
        for sym, series in results.items():
            s = series.rename(sym)
            series_list.append(s)
        concatenated = pd.concat(series_list, axis=1, sort=False)
        try:
            if start_date:
                concatenated = concatenated.loc[
                    concatenated.index >= pd.Timestamp(start_date)
                ]
            if end_date:
                concatenated = concatenated.loc[
                    concatenated.index <= pd.Timestamp(end_date)
                ]
        except (TypeError, ValueError):
            return pd.DataFrame()
        if not isinstance(concatenated.index, pd.DatetimeIndex):
            return pd.DataFrame()
        return concatenated


@FactorRegistry.register(
    "roe_ttm_8y",
    aliases=["roe_ttm_8y", "长期权益回报率TTM"],
)
class ROETTM8YFactor(FactorBase):
    name = "roe_ttm_8y"
    category = "quality"
    description = (
        "长期权益回报率TTM = 8年(1+roe_ttm)的累乘 ^ (1/8) - 1，至少要有近4年数据"
    )
    detail = (
        "数据来源：依赖 FactorRegistry 中的 roe_ttm 因子\n"
        "构造/计算方法：\n"
        "1. 获取ROE_TTM序列：ROE = NetProfit_TTM / AvgQ(TotalEquity, 4)\n"
        "2. 滚动窗口 = 32期（8年）\n"
        "3. 累乘计算：∏(1+ROEₜ) for t in [i-31, i]（窗口内32个季度）\n"
        "4. 年化复合增长率：((1+ROE₁)×(1+ROE₂)×...×(1+ROE₃₂))^(1/8) - 1\n"
        "5. min_periods=16，至少需要4年数据即可计算\n"
        "公式：CAGR₈(ROE) = (∏ᵢ⁼₁³²(1+ROEᵢ))^(1/8) - 1\n"
        "经济含义：衡量ROE在长达8年周期内的年化复合增长率，反映长期股东回报水平\n"
        "符号处理/解读：正值表示长期ROE呈上升趋势；负值表示长期趋势向下\n"
        "缺失处理：数据不足16个季度时返回空 float Series\n"
        "使用场景/局限：适用于长期投资分析，对短期波动不敏感\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roe_factor = FactorRegistry.get("roe_ttm_ni")
        if roe_factor is None:
            return pd.Series(dtype=float)

        count = kwargs.get("count")
        internal_count = (count + 32) if count else 70

        kwargs_internal = kwargs.copy()
        kwargs_internal["count"] = internal_count
        kwargs_internal.pop("end_date", None)

        roe = roe_factor.compute(symbol, **kwargs_internal)
        if len(roe) < 16:
            return pd.Series(dtype=float)

        one_plus_roe = 1 + roe
        cumulative_product = one_plus_roe.rolling(window=32, min_periods=16).apply(
            lambda x: np.nanprod(x), raw=True
        )
        result = cumulative_product ** (1.0 / 8) - 1
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        roe_factor = FactorRegistry.get("roe_ttm_ni")
        if roe_factor is None:
            return pd.DataFrame()
        kwargs_internal = kwargs.copy()
        count = kwargs.get("count")
        kwargs_internal["count"] = (count + 32) if count else 70
        kwargs_internal.pop("end_date", None)
        kwargs_internal.pop("_ctx", None)
        results: dict[str, pd.Series] = {}
        for sym in symbols:
            roe = roe_factor.compute(sym, end_date=end_date, **kwargs_internal)
            if len(roe) < 16:
                results[sym] = pd.Series(dtype=float)
                continue
            one_plus_roe = 1 + roe
            cumulative_product = one_plus_roe.rolling(window=32, min_periods=16).apply(
                lambda x: np.nanprod(x), raw=True
            )
            results[sym] = cumulative_product ** (1.0 / 8) - 1
        if not results:
            return pd.DataFrame()
        series_list = []
        for sym, series in results.items():
            s = series.rename(sym)
            series_list.append(s)
        concatenated = pd.concat(series_list, axis=1, sort=False)
        try:
            if start_date:
                concatenated = concatenated.loc[
                    concatenated.index >= pd.Timestamp(start_date)
                ]
            if end_date:
                concatenated = concatenated.loc[
                    concatenated.index <= pd.Timestamp(end_date)
                ]
        except (TypeError, ValueError):
            return pd.DataFrame()
        if not isinstance(concatenated.index, pd.DatetimeIndex):
            return pd.DataFrame()
        return concatenated


@FactorRegistry.register(
    "quality_roic_ttm",
    aliases=["quality_roic_ttm", "投资资本回报率TTM"],
)
class ROICTTMQualityFactor(FactorBase):
    name = "quality_roic_ttm"
    category = "quality"
    description = "投资资本回报率TTM = 归母股东净利润(TTM) / 前4季度投资资本均值"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM归母净利润 = Σ最近4个季度归母净利润，滚动求和\n"
        "2. 投资资本 = 权益 + 总负债 - 无息流动负债 - 无息非流动负债\n"
        "   其中：无息流动负债 = 应付账款 + 预收款项 + 应付职工薪酬 + 应交税费 + 其他应付款 + 递延收益 + 其他流动负债\n"
        "   无息非流动负债 = 非流动负债 - 长期借款 - 应付债券\n"
        "3. 投资资本均值 = AvgQ(投资资本) = (ICₜ + ICₜ₋₁ + ICₜ₋₂ + ICₜ₋₃) / 4\n"
        "4. ROIC = TTM归母净利润 / 投资资本均值\n"
        "公式：ROIC = NetProfitParent_TTM / AvgQ(InvestedCapital, 4)\n"
        "经济含义：衡量企业投入资本(包括股权和债权)的回报率，排除无息负债的影响\n"
        "符号处理/解读：值越高说明资本运用效率越高，投资价值越大\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：是衡量企业真实盈利能力的重要指标，比ROE更全面\n"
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
        if "net_profit_parent" not in income.columns:
            return pd.Series(dtype=float)

        net_profit_parent = income["net_profit_parent"].astype(float)

        equity = balance.get(
            "total_equity", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        total_liab = balance.get(
            "total_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)

        ap = balance.get(
            "accounts_payable", pd.Series(0.0, index=balance.index)
        ).astype(float)
        adv = balance.get(
            "advance_receipts", pd.Series(0.0, index=balance.index)
        ).astype(float)
        emp_pay = balance.get(
            "employee_payables", pd.Series(0.0, index=balance.index)
        ).astype(float)
        tax_pay = balance.get(
            "tax_payables", pd.Series(0.0, index=balance.index)
        ).astype(float)
        other_pay = balance.get(
            "other_payables", pd.Series(0.0, index=balance.index)
        ).astype(float)
        def_inc = balance.get(
            "deferred_income", pd.Series(0.0, index=balance.index)
        ).astype(float)
        other_cl = balance.get(
            "other_current_liabilities", pd.Series(0.0, index=balance.index)
        ).astype(float)

        non_current_liab = balance.get(
            "non_current_liabilities", pd.Series(np.nan, index=balance.index)
        ).astype(float)
        long_term_debt = balance.get(
            "long_term_debt", pd.Series(0.0, index=balance.index)
        ).astype(float)
        bonds_payable = balance.get(
            "bonds_payable", pd.Series(0.0, index=balance.index)
        ).astype(float)

        interest_free_current = (
            ap + adv + emp_pay + tax_pay + other_pay + def_inc + other_cl
        )
        interest_free_non_current = non_current_liab - long_term_debt - bonds_payable

        invested_capital = (
            equity + total_liab - interest_free_current - interest_free_non_current
        )

        common_idx = net_profit_parent.index.intersection(invested_capital.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        net_profit_parent = net_profit_parent.loc[common_idx]
        invested_capital = invested_capital.loc[common_idx]

        ttm_profit = _calc_ttm(net_profit_parent)
        avg_ic = _calc_avg_q(invested_capital)
        result = safe_divide(ttm_profit, avg_ic)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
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
        net_profit_parent_ttm = ctx.fin_ttm("net_profit_parent")
        equity = ctx.fin("total_equity")
        total_liab = ctx.fin("total_liabilities")
        ap = np.nan_to_num(ctx.fin("accounts_payable"), nan=0.0)
        adv = np.nan_to_num(ctx.fin("advance_receipts"), nan=0.0)
        emp_pay = np.nan_to_num(ctx.fin("employee_payables"), nan=0.0)
        tax_pay = np.nan_to_num(ctx.fin("tax_payables"), nan=0.0)
        other_pay = np.nan_to_num(ctx.fin("other_payables"), nan=0.0)
        def_inc = np.nan_to_num(ctx.fin("deferred_income"), nan=0.0)
        other_cl = np.nan_to_num(ctx.fin("other_current_liabilities"), nan=0.0)
        non_current_liab = ctx.fin("non_current_liabilities")
        lt_debt = np.nan_to_num(ctx.fin("long_term_debt"), nan=0.0)
        bonds_pay = np.nan_to_num(ctx.fin("bonds_payable"), nan=0.0)
        interest_free_current = (
            ap + adv + emp_pay + tax_pay + other_pay + def_inc + other_cl
        )
        interest_free_non_current = non_current_liab - lt_debt - bonds_pay
        invested_capital = (
            equity + total_liab - interest_free_current - interest_free_non_current
        )
        # compute() 侧用的是 AvgQ(4) 后的投资资本，不是当期原始值——见
        # _calc_avg_q(invested_capital) 与 fin_avgq 的说明。
        from analysis_v2.indicators.kernels.group_rolling import (
            group_rolling_sum_n_periods,
        )

        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        avg_ic = (
            group_rolling_sum_n_periods(
                invested_capital, gl, ng, ctx.report_months, 4, 4
            ).to_numpy(dtype=float)
            / 4
        )
        result = safe_divide(net_profit_parent_ttm, avg_ic)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "sale_expense_to_operating_revenue",
    aliases=["sale_expense_to_operating_revenue", "营业费用与营业总收入之比"],
)
class SaleExpenseToOperatingRevenueFactor(FactorBase):
    name = "sale_expense_to_operating_revenue"
    category = "quality"
    description = "营业费用与营业总收入之比 = 销售费用(TTM) / 营业总收入(TTM)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. TTM销售费用 = Σ最近4个季度销售费用，滚动求和\n"
        "2. TTM营业总收入 = Σ最近4个季度营业总收入，滚动求和\n"
        "3. 营业费用率 = TTM销售费用 / TTM营业总收入\n"
        "公式：SaleExpRate = SaleExpense_TTM / TotalRevenue_TTM\n"
        "经济含义：衡量企业为获取收入所需投入的销售费用比例\n"
        "符号处理/解读：值越高说明销售成本越高，产品或服务的市场推广成本越大\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：适用于分析企业的营销效率和销售策略\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "sale_expense" not in income.columns:
            return pd.Series(dtype=float)

        revenue = _get_revenue(income)
        if revenue is None:
            return pd.Series(dtype=float)

        sale_exp = income["sale_expense"].astype(float)
        common_idx = sale_exp.index.intersection(revenue.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        sale_exp = sale_exp.loc[common_idx]
        revenue = revenue.loc[common_idx]

        ttm_sale = _calc_ttm(sale_exp)
        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_sale, ttm_revenue)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        import numpy as np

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
        sale_expense_ttm = ctx.fin_ttm("sale_expense")
        total_revenue_ttm = ctx.fin_ttm("total_revenue")
        operating_revenue_ttm = ctx.fin_ttm("operating_revenue")
        revenue_ttm = np.where(
            np.isnan(total_revenue_ttm), operating_revenue_ttm, total_revenue_ttm
        )
        result = safe_divide(sale_expense_ttm, revenue_ttm)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# (已删除) super_quick_ratio 与 quick_ratio 完全重复（公式相同），统一使用 quick_ratio
# @FactorRegistry.register(
#     "super_quick_ratio",
#     aliases=["super_quick_ratio", "超速动比率"],
# )
# class SuperQuickRatioFactor(FactorBase):
#     name = "super_quick_ratio"
#     category = "quality"
#     description = "超速动比率 = (流动资产 - 存货) / 流动负债"
#
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
#         if df.empty:
#             return pd.Series(dtype=float)
#
#         required = ["current_assets", "current_liabilities"]
#         if not all(c in df.columns for c in required):
#             return pd.Series(dtype=float)
#
#         current_assets = df["current_assets"].astype(float)
#         current_liabilities = df["current_liabilities"].astype(float)
#
#         if "inventory" not in df.columns:
#             return pd.Series(dtype=float)
#
#         inventory = df["inventory"].astype(float)
#
#         quick_assets = current_assets - inventory
#         ratio = safe_divide(quick_assets, current_liabilities)
#
#         if end_date:
#             ratio = ratio[ratio.index <= pd.Timestamp(end_date)]
#
#         count = kwargs.get("count")
#         if count is not None and count > 0:
#             ratio = ratio.tail(count)
#
#         return ratio


@FactorRegistry.register(
    "total_asset_turnover_rate",
    aliases=["asset_turnover"],
)
class TotalAssetTurnoverRateFactor(FactorBase):
    name = "total_asset_turnover_rate"
    category = "quality"
    description = "总资产周转率 = 营业收入(ttm) / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. TTM营业收入 = Σ最近4个季度营业收入，滚动求和\n"
        "2. 总资产 = 资产总计 (TotalAssets)\n"
        "3. 总资产周转率 = TTM营业收入 / 总资产\n"
        "公式：AssetTurnover = Revenue_TTM / TotalAssets\n"
        "经济含义：衡量企业总资产的周转速度和运用效率，反映每单位资产创造的收入\n"
        "符号处理/解读：值越高说明资产利用效率越高，运营能力越强\n"
        "缺失处理：数据不足4个季度或财务字段不足时返回空 float Series\n"
        "使用场景/局限：是杜邦分析的核心分解指标之一\n"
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

        total_assets = balance["total_assets"].astype(float)
        common_idx = revenue.index.intersection(total_assets.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        result = safe_divide(ttm_revenue, total_assets)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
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
        operating_revenue_ttm = ctx.fin_ttm("operating_revenue")
        revenue_ttm = np.where(
            np.isnan(total_revenue_ttm), operating_revenue_ttm, total_revenue_ttm
        )
        total_assets = ctx.fin("total_assets")
        result = safe_divide(revenue_ttm, total_assets)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "total_profit_to_cost_ratio",
    aliases=["total_profit_to_cost_ratio", "成本费用利润率"],
)
class TotalProfitToCostRatioFactor(FactorBase):
    name = "total_profit_to_cost_ratio"
    category = "quality"
    description = "成本费用利润率 = 利润总额 / (营业成本+财务费用+销售费用+管理费用)"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 利润总额 = total_profit\n"
        "2. 总成本费用 = 营业成本 + 财务费用 + 销售费用 + 管理费用\n"
        "           = operating_cost + financial_expense + sale_expense + admin_expense\n"
        "3. 成本费用利润率 = 利润总额 / 总成本费用\n"
        "公式：Profit_Cost = TotalProfit / (OpCost + FinExp + SaleExp + AdminExp)\n"
        "经济含义：衡量企业每单位成本费用所创造的利润水平\n"
        "符号处理/解读：值越高说明成本费用控制越好，盈利能力越强\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于综合评估企业的成本费用控制能力\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        if income.empty:
            return pd.Series(dtype=float)
        if "total_profit" not in income.columns:
            return pd.Series(dtype=float)

        total_profit = income["total_profit"].astype(float)
        op_cost = income.get(
            "operating_cost", pd.Series(0.0, index=income.index)
        ).astype(float)
        fin_exp = income.get(
            "financial_expense", pd.Series(0.0, index=income.index)
        ).astype(float)
        sale_exp = income.get(
            "sale_expense", pd.Series(0.0, index=income.index)
        ).astype(float)
        admin_exp = income.get(
            "admin_expense", pd.Series(0.0, index=income.index)
        ).astype(float)

        total_cost = op_cost + fin_exp + sale_exp + admin_exp
        result = safe_divide(total_profit, total_cost)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        import numpy as np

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
        total_profit = ctx.fin("total_profit")
        op_cost = np.nan_to_num(ctx.fin("operating_cost"), nan=0.0)
        fin_exp = np.nan_to_num(ctx.fin("financial_expense"), nan=0.0)
        sale_exp = np.nan_to_num(ctx.fin("sale_expense"), nan=0.0)
        admin_exp = np.nan_to_num(ctx.fin("admin_expense"), nan=0.0)
        total_cost = op_cost + fin_exp + sale_exp + admin_exp
        result = safe_divide(total_profit, total_cost)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "ROA1",
    aliases=["ROA1", "资产回报率_FScore"],
)
class ROA1Factor(FactorBase):
    name = "ROA1"
    category = "quality"
    description = "资产回报率_FScore = ROA > 0 得1分，否则0分"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 roa_ttm 因子\n"
        "构造/计算方法：\n"
        "1. 获取 ROA = 净利润(TTM) / 总资产\n"
        "2. F-Score 布尔化评分：ROA > 0 → 1, ROA <= 0 → 0\n"
        "公式：ROA1 = 1 if ROA_TTM > 0 else 0\n"
        "经济含义：Piotroski F-Score 的盈利维度指标，衡量企业是否盈利\n"
        "符号处理/解读：1表示资产回报率为正，0表示亏损\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，需结合其他指标使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roa_factor = FactorRegistry.get("roa_ttm")
        if roa_factor is None:
            return pd.Series(dtype=float)
        result = roa_factor.compute(symbol, end_date=end_date, **kwargs)
        if result.empty:
            return pd.Series(dtype=float)
        binary = result.where(result > 0, 0).where(result <= 0, 1)
        return _apply_filter(binary, end_date, **kwargs)


@FactorRegistry.register(
    "ROA2",
    aliases=["ROA2", "调整资产回报率_FScore"],
)
class ROA2Factor(FactorBase):
    name = "ROA2"
    category = "quality"
    description = "调整资产回报率_FScore = 经营活动现金流/总资产 > 0 得1分，否则0分"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 net_operate_cash_flow_to_asset 因子\n"
        "构造/计算方法：\n"
        "1. 获取CFO/A = 经营活动现金流量净额(TTM) / 总资产\n"
        "2. F-Score 布尔化评分：CFO/A > 0 → 1, CFO/A <= 0 → 0\n"
        "公式：ROA2 = 1 if CFO/A > 0 else 0\n"
        "经济含义：Piotroski F-Score 的盈利维度指标，衡量企业经营现金流是否为正\n"
        "符号处理/解读：1表示经营现金流资产回报率为正，0表示为负\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，与 ROA1 互补\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cfo_to_asset = FactorRegistry.get("net_operate_cash_flow_to_asset")
        if cfo_to_asset is None:
            return pd.Series(dtype=float)
        result = cfo_to_asset.compute(symbol, end_date=end_date, **kwargs)
        if result.empty:
            return pd.Series(dtype=float)
        binary = result.where(result > 0, 0).where(result <= 0, 1)
        return _apply_filter(binary, end_date, **kwargs)


@FactorRegistry.register(
    "DELTA_MARGIN",
    aliases=["DELTA_MARGIN", "毛利率变化_FScore"],
)
class DeltaMarginFactor(FactorBase):
    name = "DELTA_MARGIN"
    category = "quality"
    description = "毛利率变化_FScore = 当前毛利率 - 4季度前毛利率，提升→1，下降→0"
    detail = (
        "数据来源：从 self.data_source 获取利润表季度数据 (table='income', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 毛利率 = (营业收入 - 营业成本) / 营业收入\n"
        "2. 毛利率变化 = 毛利率ₜ - 毛利率ₜ₋₄\n"
        "3. F-Score 布尔化评分：毛利率变化 > 0 → 1, 毛利率变化 <= 0 → 0\n"
        "公式：DELTA_MARGIN = 1 if GMₜ - GMₜ₋₄ > 0 else 0\n"
        "经济含义：Piotroski F-Score 的盈利维度指标，衡量毛利率是否同比提升\n"
        "符号处理/解读：1表示毛利率同比提升，0表示毛利率持平或下降\n"
        "缺失处理：数据不足时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，用于评估企业盈利能力变化\n"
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
        common_idx = revenue.index.intersection(cost.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]

        gross_margin = safe_divide(revenue - cost, revenue)
        diff = gross_margin - gross_margin.shift(4)
        binary = diff.where(diff > 0, 0).where(diff <= 0, 1)
        return _apply_filter(binary, end_date, **kwargs)


@FactorRegistry.register(
    "EQ_OFFSER",
    aliases=["EQ_OFFSER", "股权融资变化_FScore"],
)
class EqOffserFactor(FactorBase):
    name = "EQ_OFFSER"
    category = "quality"
    description = "股权融资变化_FScore = 总股本未增加→1(无稀释)，总股本增加→0(有稀释)"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 或资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 获取总股本（优先从利润表 total_shares 获取，其次从资产负债表 total_shares）\n"
        "2. 股本变化 = total_sharesₜ - total_sharesₜ₋₄\n"
        "3. F-Score 反向评分：股本变化 <= 0 → 1(无稀释), 股本变化 > 0 → 0(有稀释)\n"
        "公式：EQ_OFFSER = 1 if ΔShares <= 0 else 0\n"
        "经济含义：Piotroski F-Score 的杠杆/流动性维度指标，衡量企业是否增发股票稀释股权\n"
        "符号处理/解读：1表示未增发(无稀释)，0表示增发了股票(稀释了现有股东权益)\n"
        "缺失处理：数据不足或总股本字段缺失时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，用于检测股权融资行为\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        income = _normalize_income(income_raw)

        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        total_shares = None
        if not income.empty and "total_shares" in income.columns:
            total_shares = income["total_shares"].astype(float)
        if (
            total_shares is None
            and not balance.empty
            and "total_shares" in balance.columns
        ):
            total_shares = balance["total_shares"].astype(float)

        if total_shares is None or total_shares.empty:
            return pd.Series(dtype=float)

        diff = total_shares - total_shares.shift(4)
        binary = diff.where(diff <= 0, 0).where(diff > 0, 1)
        return _apply_filter(binary, end_date, **kwargs)


@FactorRegistry.register(
    "DELTA_CATURN",
    aliases=["DELTA_CATURN", "流动资产周转率变化_FScore"],
)
class DeltaCATurnFactor(FactorBase):
    name = "DELTA_CATURN"
    category = "quality"
    description = (
        "流动资产周转率变化_FScore = 当前流动资产周转率 - 4季度前，提升→1，下降→0"
    )
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 流动资产周转率 = 营业收入 / 流动资产合计\n"
        "2. 流动资产周转率变化 = 周转率ₜ - 周转率ₜ₋₄\n"
        "3. F-Score 布尔化评分：周转率变化 > 0 → 1, 周转率变化 <= 0 → 0\n"
        "公式：DELTA_CATURN = 1 if CA_Turnoverₜ - CA_Turnoverₜ₋₄ > 0 else 0\n"
        "经济含义：Piotroski F-Score 的运营效率维度指标，衡量流动资产运营效率是否提升\n"
        "符号处理/解读：1表示流动资产周转率同比提升，0表示下降或持平\n"
        "缺失处理：数据不足或财务字段不足时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，用于评估企业运营效率变化\n"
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
        if revenue is None or "current_assets" not in balance.columns:
            return pd.Series(dtype=float)

        current_assets = balance["current_assets"].astype(float)
        common_idx = revenue.index.intersection(current_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        current_assets = current_assets.loc[common_idx]

        turnover = safe_divide(revenue, current_assets)
        diff = turnover - turnover.shift(4)
        binary = diff.where(diff > 0, 0).where(diff <= 0, 1)
        return _apply_filter(binary, end_date, **kwargs)


@FactorRegistry.register(
    "DELTA_TURN",
    aliases=["DELTA_TURN", "总资产周转率变化_FScore"],
)
class DeltaTurnFactor(FactorBase):
    name = "DELTA_TURN"
    category = "quality"
    description = "总资产周转率变化_FScore = 当前总资产周转率 - 4季度前，提升→1，下降→0"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 总资产周转率 = 营业收入 / 总资产\n"
        "2. 总资产周转率变化 = 周转率ₜ - 周转率ₜ₋₄\n"
        "3. F-Score 布尔化评分：周转率变化 > 0 → 1, 周转率变化 <= 0 → 0\n"
        "公式：DELTA_TURN = 1 if Turnoverₜ - Turnoverₜ₋₄ > 0 else 0\n"
        "经济含义：Piotroski F-Score 的运营效率维度指标，衡量总资产运营效率是否提升\n"
        "符号处理/解读：1表示总资产周转率同比提升，0表示下降或持平\n"
        "缺失处理：数据不足或财务字段不足时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，用于评估企业整体资产运营效率变化\n"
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

        total_assets = balance["total_assets"].astype(float)
        common_idx = revenue.index.intersection(total_assets.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        turnover = safe_divide(revenue, total_assets)
        diff = turnover - turnover.shift(4)
        binary = diff.where(diff > 0, 0).where(diff <= 0, 1)
        return _apply_filter(binary, end_date, **kwargs)


@FactorRegistry.register(
    "ACCRUAL",
    aliases=["ACCRUAL", "应计项目_FScore"],
)
class AccrualFactor(FactorBase):
    name = "ACCRUAL"
    category = "quality"
    description = "应计项目(ACCRUAL) = 净利润TTM - 经营活动现金流TTM (F-Score: 应计低=1, 应计高=0)"
    detail = (
        "数据来源：通过 FactorRegistry 调用 net_profit_ttm 和 net_operate_cash_flow_ttm 因子\n"
        "构造/计算方法：\n"
        "1. ACCRUAL = 净利润TTM - 经营活动现金流TTM\n"
        "2. Binary: 1 if ACCRUAL <= 0 else 0\n"
        "经济含义：应计项目越低说明利润的现金实现程度越高，盈利质量越好\n"
        "符号处理/解读：返回0或1的binary值\n"
        "缺失处理：任一因子缺失时返回空 float Series\n"
        "使用场景/局限：F-Score体系的组成部分，衡量盈余质量\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        net_profit = FactorRegistry.get("net_profit_ttm")
        net_operate_cf = FactorRegistry.get("net_operate_cash_flow_ttm")

        if net_profit is None or net_operate_cf is None:
            return pd.Series(dtype=float)

        np_series = net_profit.compute(symbol, end_date=end_date, **kwargs)
        cf_series = net_operate_cf.compute(symbol, end_date=end_date, **kwargs)

        common_idx = np_series.index.intersection(cf_series.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        accrual = np_series.loc[common_idx] - cf_series.loc[common_idx]
        result = pd.Series(0, index=accrual.index, dtype=float)
        result[accrual <= 0] = 1.0
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        net_profit = FactorRegistry.get("net_profit_ttm")
        net_operate_cf = FactorRegistry.get("net_operate_cash_flow_ttm")
        if net_profit is None or net_operate_cf is None:
            return pd.DataFrame()
        series_list = []
        for sym in symbols:
            np_series = net_profit.compute(sym, end_date=end_date, **kwargs)
            cf_series = net_operate_cf.compute(sym, end_date=end_date, **kwargs)
            if np_series.empty or cf_series.empty:
                continue
            common_idx = np_series.index.intersection(cf_series.index)
            if len(common_idx) == 0:
                continue
            accrual = np_series.loc[common_idx] - cf_series.loc[common_idx]
            result = pd.Series(0, index=accrual.index, dtype=float)
            result[accrual <= 0] = 1.0
            series_list.append(result.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result


@FactorRegistry.register(
    "DELTA_LEVER",
    aliases=["DELTA_LEVER", "杠杆变化_FScore"],
)
class DeltaLeverFactor(FactorBase):
    name = "DELTA_LEVER"
    category = "quality"
    description = "杠杆变化 = 当期资产负债率 - 4季度前资产负债率 (F-Score: 杠杆下降=1, 杠杆上升=0)"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 资产负债率(D/A) = 总负债 / 总资产\n"
        "2. DELTA_LEVER = D/Aₜ - D/Aₜ₋₄\n"
        "3. Binary: 1 if DELTA_LEVER < 0 else 0\n"
        "经济含义：衡量企业财务杠杆的变化方向，杠杆下降为积极信号\n"
        "符号处理/解读：返回0或1的binary值\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：F-Score体系的组成部分\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if (
            "total_liabilities" not in balance.columns
            or "total_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        total_liab = balance["total_liabilities"].astype(float)
        total_assets = balance["total_assets"].astype(float)

        dar = safe_divide(total_liab, total_assets)
        dar_prev = dar.shift(4)
        delta = dar - dar_prev
        result = pd.Series(0, index=delta.index, dtype=float)
        result[delta < 0] = 1.0
        return _apply_filter(result, end_date, **kwargs)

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
        total_liab = ctx.fin("total_liabilities")
        total_assets = ctx.fin("total_assets")
        gl = ctx.gl
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        from analysis_v2.indicators.kernels.group_rolling import (
            group_shift_n_periods,
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            dar = np.where(total_assets != 0, total_liab / total_assets, np.nan)
            dar_prev = group_shift_n_periods(
                dar, gl, ng, ctx.report_months, 4
            ).to_numpy(dtype=float)
            delta = dar - dar_prev
            result = np.where(delta < 0, 1.0, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "DLTA_LIQUID",
    aliases=["DLTA_LIQUID", "流动性变化_FScore"],
)
class DeltaLiquidFactor(FactorBase):
    name = "DLTA_LIQUID"
    category = "quality"
    description = (
        "流动性变化 = 当期流动比率 - 4季度前流动比率 (F-Score: 流动性提升=1, 下降=0)"
    )
    detail = (
        "数据来源：从 self.data_source 获取资产负债表季度数据 (table='balance', period='quarterly')\n"
        "构造/计算方法：\n"
        "1. 流动比率 = 流动资产 / 流动负债\n"
        "2. DLTA_LIQUID = 流动比率ₜ - 流动比率ₜ₋₄\n"
        "3. Binary: 1 if DLTA_LIQUID > 0 else 0\n"
        "经济含义：衡量企业短期偿债能力的变化方向，流动性提升为积极信号\n"
        "符号处理/解读：返回0或1的binary值\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：F-Score体系的组成部分\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)
        if (
            "current_assets" not in balance.columns
            or "current_liabilities" not in balance.columns
        ):
            return pd.Series(dtype=float)

        ca = balance["current_assets"].astype(float)
        cl = balance["current_liabilities"].astype(float)

        cr = safe_divide(ca, cl)
        cr_prev = cr.shift(4)
        delta = cr - cr_prev
        result = pd.Series(0, index=delta.index, dtype=float)
        result[delta > 0] = 1.0
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result


@FactorRegistry.register(
    "DELTA_ROE",
    aliases=["DELTA_ROE", "ROE变化_FScore"],
)
class DeltaROEFactor(FactorBase):
    name = "DELTA_ROE"
    category = "quality"
    description = "ROE变化_FScore = (本期ROE - 上期ROE) ≥ 0 得1分，否则0分"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 roe_ttm 因子\n"
        "构造/计算方法：\n"
        "1. 获取 ROE_TTM\n"
        "2. ΔROE = ROE_TTM - ROE_TTM.shift(4)\n"
        "3. F-Score 布尔化评分：ΔROE ≥ 0 → 1, ΔROE < 0 → 0\n"
        "公式：DELTA_ROE = 1 if ROE_TTM - ROE_TTM(4季度前) >= 0 else 0\n"
        "经济含义：Piotroski F-Score 的盈利维度指标，衡量企业盈利能力是否改善\n"
        "符号处理/解读：1表示ROE同比改善，0表示ROE同比下滑\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，反映盈利趋势变化\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roe_factor = FactorRegistry.get("roe_ttm")
        if roe_factor is None:
            return pd.Series(dtype=float)
        s = roe_factor.compute(symbol, end_date=end_date, **kwargs)
        if s.empty:
            return pd.Series(dtype=float)
        delta = s - s.shift(4)
        binary = delta.where(delta >= 0, 0).where(delta < 0, 1)
        return _apply_filter(binary, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        roe_factor = FactorRegistry.get("roe_ttm")
        if roe_factor is None:
            return pd.DataFrame()
        series_list = []
        for sym in symbols:
            s = roe_factor.compute(sym, end_date=end_date, **kwargs)
            if s.empty:
                continue
            delta = s - s.shift(4)
            binary = delta.where(delta >= 0, 0).where(delta < 0, 1)
            series_list.append(binary.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result


@FactorRegistry.register(
    "DELTA_ROA1",
    aliases=["DELTA_ROA1", "资产回报率变化_FScore"],
)
class DeltaROA1Factor(FactorBase):
    name = "DELTA_ROA1"
    category = "quality"
    description = "资产回报率变化_FScore = (本期ROA - 上期ROA) ≥ 0 得1分，否则0分"
    detail = (
        "数据来源：依赖 FactorRegistry 中的 roa_ttm 因子\n"
        "构造/计算方法：\n"
        "1. 获取 ROA_TTM\n"
        "2. ΔROA1 = ROA_TTM - ROA_TTM.shift(4)\n"
        "3. F-Score 布尔化评分：ΔROA1 ≥ 0 → 1, ΔROA1 < 0 → 0\n"
        "公式：DELTA_ROA1 = 1 if ROA_TTM - ROA_TTM(4季度前) >= 0 else 0\n"
        "经济含义：Piotroski F-Score 的盈利维度指标，衡量资产回报率是否改善\n"
        "符号处理/解读：1表示ROA同比改善，0表示ROA同比下滑\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，反映盈利趋势变化\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        roa_factor = FactorRegistry.get("roa_ttm")
        if roa_factor is None:
            return pd.Series(dtype=float)
        s = roa_factor.compute(symbol, end_date=end_date, **kwargs)
        if s.empty:
            return pd.Series(dtype=float)
        delta = s - s.shift(4)
        binary = delta.where(delta >= 0, 0).where(delta < 0, 1)
        return _apply_filter(binary, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        roa_factor = FactorRegistry.get("roa_ttm")
        if roa_factor is None:
            return pd.DataFrame()
        series_list = []
        for sym in symbols:
            s = roa_factor.compute(sym, end_date=end_date, **kwargs)
            if s.empty:
                continue
            delta = s - s.shift(4)
            binary = delta.where(delta >= 0, 0).where(delta < 0, 1)
            series_list.append(binary.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result


@FactorRegistry.register(
    "DELTA_ROA2",
    aliases=["DELTA_ROA2", "调整资产回报率变化_FScore"],
)
class DeltaROA2Factor(FactorBase):
    name = "DELTA_ROA2"
    category = "quality"
    description = (
        "调整资产回报率变化_FScore = (本期CFO/A - 上期CFO/A) ≥ 0 得1分，否则0分"
    )
    detail = (
        "数据来源：依赖 FactorRegistry 中的 net_operate_cash_flow_to_asset 因子\n"
        "构造/计算方法：\n"
        "1. 获取 CFO/A = 经营活动现金流量净额(TTM) / 总资产\n"
        "2. ΔROA2 = CFO/A - CFO/A.shift(4)\n"
        "3. F-Score 布尔化评分：ΔROA2 ≥ 0 → 1, ΔROA2 < 0 → 0\n"
        "公式：DELTA_ROA2 = 1 if CFO/A - CFO/A(4季度前) >= 0 else 0\n"
        "经济含义：Piotroski F-Score 的盈利维度指标，衡量现金流资产回报率是否改善\n"
        "符号处理/解读：1表示CFO/A同比改善，0表示CFO/A同比下滑\n"
        "缺失处理：上游因子返回空时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，反映现金流盈利趋势变化\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cfo_factor = FactorRegistry.get("net_operate_cash_flow_to_asset")
        if cfo_factor is None:
            return pd.Series(dtype=float)
        s = cfo_factor.compute(symbol, end_date=end_date, **kwargs)
        if s.empty:
            return pd.Series(dtype=float)
        delta = s - s.shift(4)
        binary = delta.where(delta >= 0, 0).where(delta < 0, 1)
        return _apply_filter(binary, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cfo_factor = FactorRegistry.get("net_operate_cash_flow_to_asset")
        if cfo_factor is None:
            return pd.DataFrame()
        series_list = []
        for sym in symbols:
            s = cfo_factor.compute(sym, end_date=end_date, **kwargs)
            if s.empty:
                continue
            delta = s - s.shift(4)
            binary = delta.where(delta >= 0, 0).where(delta < 0, 1)
            series_list.append(binary.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result


@FactorRegistry.register(
    "PBRATIO",
    aliases=["PBRATIO", "市净率_FScore"],
)
class PBRatioFScoreFactor(FactorBase):
    name = "PBRATIO"
    category = "quality"
    description = "市净率_FScore = PB < 1 得1分(破净可能低估)，否则0分"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pb_ratio 列\n"
        "构造/计算方法：\n"
        "1. 获取 pb_ratio（市净率）\n"
        "2. F-Score 布尔化评分：PB < 1 → 1, PB >= 1 → 0\n"
        "公式：PB_RATIO = 1 if pb_ratio < 1 else 0\n"
        "经济含义：Piotroski F-Score 的估值维度指标，PB<1表示破净可能被低估\n"
        "符号处理/解读：1表示PB<1(破净估值)，0表示PB>=1\n"
        "缺失处理：估值数据缺失时返回空 float Series\n"
        "使用场景/局限：F-Score 评分体系的组成部分，适用于重资产行业估值判断\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty or "pb_ratio" not in df.columns:
            return pd.Series(dtype=float)
        series = df["pb_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)
        return series.where(series < 1, 0).where(series >= 1, 1)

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
        vals = ctx.val("pb_ratio")
        result = np.where(vals < 1, 1.0, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "F_SCORE",
    aliases=["F_SCORE", "FScore", "Piotroski_FScore"],
)
class FScoreCompositeFactor(FactorBase):
    name = "F_SCORE"
    category = "quality"
    description = "Piotroski F-Score (0-13)"
    detail = (
        "数据来源：从 FactorRegistry 获取 13 个 F-Score 子因子\n"
        "构造/计算方法：\n"
        "1. 获取13个F-Score子因子（均为binary 0/1）：\n"
        "   ROA1, ROA2, DELTA_ROE, DELTA_ROA1, DELTA_ROA2, ACCRUAL,\n"
        "   DELTA_LEVER, DLTA_LIQUID, DELTA_MARGIN, EQ_OFFSER,\n"
        "   DELTA_CATURN, DELTA_TURN, PBRATIO\n"
        "2. F_Score = Σ 所有子因子得分\n"
        "3. 使用 pd.concat 对齐索引后求和\n"
        "公式：F_Score = ROA1 + ROA2 + DELTA_ROE + DELTA_ROA1 + DELTA_ROA2\n"
        "         + ACCRUAL + DELTA_LEVER + DLTA_LIQUID + DELTA_MARGIN\n"
        "         + EQ_OFFSER + DELTA_CATURN + DELTA_TURN + PBRATIO\n"
        "经济含义：Piotroski F-Score 综合评分，衡量企业基本面质量\n"
        "符号处理/解读：取值范围0-13，越高表示基本面越好\n"
        "缺失处理：任一子因子缺失时该时间点置为NaN\n"
        "使用场景/局限：用于价值投资选股，过滤基本面薄弱股票。通常 F_Score >= 7 为合格\n"
    )

    _SUB_FACTOR_KEYS = [
        "ROA1",
        "ROA2",
        "DELTA_ROE",
        "DELTA_ROA1",
        "DELTA_ROA2",
        "ACCRUAL",
        "DELTA_LEVER",
        "DLTA_LIQUID",
        "DELTA_MARGIN",
        "EQ_OFFSER",
        "DELTA_CATURN",
        "DELTA_TURN",
        "PBRATIO",
    ]

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        series_list = []
        for key in self._SUB_FACTOR_KEYS:
            factor = FactorRegistry.get(key)
            if factor is None:
                logger.warning(
                    "FScoreCompositeFactor: sub-factor %s not found in registry", key
                )
                continue
            s = factor.compute(symbol, end_date=end_date, **kwargs)
            if s.empty:
                continue
            series_list.append(s)

        if not series_list:
            return pd.Series(dtype=float)

        result = pd.concat(series_list, axis=1).sum(axis=1, min_count=1)
        return _apply_filter(result, end_date, **kwargs)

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
                logger.warning(
                    "FScoreCompositeFactor: sub-factor %s not found in registry", key
                )
                continue
            df = factor.compute_batch(
                symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
            )
            if df.empty:
                continue
            df_list.append(df)

        if not df_list:
            return pd.DataFrame()

        result = pd.concat(df_list).groupby(level=0).sum(min_count=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "AQI",
    aliases=["AQI", "资产质量指数"],
)
class AQIFactor(FactorBase):
    name = "AQI"
    category = "quality"
    description = "资产质量指数 = (非流动资产/总资产)ₜ₋₄ / (非流动资产/总资产)ₜ"
    detail = (
        "数据来源：从 self.data_source 获取资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 非流动资占比 = 1 - 流动资产 / 总资产\n"
        "2. AQI = 非流动资占比ₜ₋₄ / 非流动资占比ₜ\n"
        "经济含义：衡量资产质量恶化的程度，大于1表示非流动资占比下降（资产质量恶化）\n"
        "符号处理/解读：大于1表示非流动资占比上升，Beneish M-Score组成指标\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：用于盈余操纵检测，需结合行业特征判断\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        balance = _normalize_balance(balance_raw)

        if balance.empty:
            return pd.Series(dtype=float)

        required_cols = ["current_assets", "total_assets"]
        if any(col not in balance.columns for col in required_cols):
            return pd.Series(dtype=float)

        ca = balance["current_assets"].astype(float)
        ta = balance["total_assets"].astype(float)

        non_current_ratio = 1 - safe_divide(ca, ta)
        non_current_ratio_prev = non_current_ratio.shift(4)
        result = safe_divide(non_current_ratio_prev, non_current_ratio)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "DEPI",
    aliases=["DEPI", "折旧指数"],
)
class DEPIFactor(FactorBase):
    name = "DEPI"
    category = "quality"
    description = "折旧指数 = (折旧ₜ₋₄ / (折旧ₜ₋₄ + 非流动资产ₜ₋₄)) / (折旧ₜ / (折旧ₜ + 非流动资产ₜ))"
    detail = (
        "数据来源：从 self.data_source 获取现金流表 (table='cashflow') 和资产负债表"
        " (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 折旧占比 = 折旧 / (折旧 + 非流动资产)\n"
        "2. DEPI = 折旧占比ₜ₋₄ / 折旧占比ₜ\n"
        "经济含义：衡量折旧率变化，大于1表示折旧计提速度放缓，可能预示企业减少折旧以提高利润\n"
        "符号处理/解读：大于1表示本期折旧比例同比下降，盈利质量可能下降\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：Beneish M-Score的组成指标，用于盈余操纵检测\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if cashflow.empty or balance.empty:
            return pd.Series(dtype=float)

        if (
            "total_assets" not in balance.columns
            or "current_assets" not in balance.columns
        ):
            return pd.Series(dtype=float)

        depreciation = _get_col(
            cashflow,
            ["depreciation_amortization", "depreciation", "fixed_assets_depreciation"],
        )
        if depreciation is None or depreciation.dropna().empty:
            return _apply_filter(
                pd.Series(1.0, index=cashflow.index, name="DEPI"), end_date, **kwargs
            )

        ca = balance["current_assets"].astype(float)
        ta = balance["total_assets"].astype(float)
        nca = ta - ca
        common_idx = depreciation.index.intersection(nca.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        depreciation = depreciation.loc[common_idx]
        nca = nca.loc[common_idx]

        dep_ratio = safe_divide(depreciation, depreciation + nca)
        dep_ratio_prev = dep_ratio.shift(4)
        result = safe_divide(dep_ratio_prev, dep_ratio)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "TATA",
    aliases=["TATA", "总应计利润/总资产"],
)
class TATAFactor(FactorBase):
    name = "TATA"
    category = "quality"
    description = "总应计利润/总资产 = (净利润 - 经营活动现金流量净额) / 总资产"
    detail = (
        "数据来源：从 self.data_source 获取利润表 (table='income')、现金流量表"
        " (table='cashflow') 和资产负债表 (table='balance') 季度数据\n"
        "构造/计算方法：\n"
        "1. 总应计利润 = 净利润(TTM) - 经营活动现金流量净额(TTM)\n"
        "2. TATA = 总应计利润 / 总资产\n"
        "经济含义：衡量应计利润占总资产的比例，反映利润的现金实现程度\n"
        "符号处理/解读：正值表示净利润高于经营现金流，盈利质量可能不佳；绝对值越大风险越高\n"
        "缺失处理：数据缺失或财务字段不足时返回空 float Series\n"
        "使用场景/局限：Beneish M-Score的组成指标，用于盈余操纵检测\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_raw = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        cashflow_raw = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        balance_raw = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        income = _normalize_income(income_raw)
        cashflow = _normalize_cashflow(cashflow_raw)
        balance = _normalize_balance(balance_raw)

        if income.empty or cashflow.empty or balance.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in income.columns or "total_assets" not in balance.columns:
            return pd.Series(dtype=float)

        ni = income["net_profit"].astype(float)
        cfo = cashflow.get("net_operate_cash_flow", pd.Series(dtype=float))
        ta = balance["total_assets"].astype(float)

        if cfo.empty:
            return pd.Series(dtype=float)

        common_idx = ni.index.intersection(cfo.index).intersection(ta.index)
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        ni = ni.loc[common_idx]
        cfo = cfo.loc[common_idx]
        ta = ta.loc[common_idx]

        ttm_ni = _calc_ttm(ni)
        ttm_cfo = _calc_ttm(cfo)
        total_accruals = ttm_ni - ttm_cfo
        result = safe_divide(total_accruals, ta)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "M_SCORE",
    aliases=["M_SCORE", "Beneish_MScore", "BeneishMScore"],
)
class MScoreCompositeFactor(FactorBase):
    name = "M_SCORE"
    category = "quality"
    description = "Beneish M-Score 盈余操纵检测综合指标"
    detail = (
        "数据来源：从 FactorRegistry 获取 8 个 Beneish M-Score 子因子\n"
        "构造/计算方法：\n"
        "1. 获取8个子因子：DSRI, GMI, AQI, SGI, DEPI, SGAI, TATA, LVGI\n"
        "2. M-Score = -4.84 + 0.92*DSRI + 0.528*GMI + 0.404*AQI + 0.892*SGI\n"
        "            + 0.115*DEPI - 0.172*SGAI + 4.679*TATA - 0.327*LVGI\n"
        "经济含义：Beneish M-Score 综合评分，衡量企业盈余操纵概率\n"
        "符号处理/解读：M-Score < -2.22 表示企业不太可能是操纵者；> -2.22 表示有可能\n"
        "缺失处理：任一子因子缺失时该时间点置为NaN\n"
        "使用场景/局限：用于检测财务报告操纵风险，阈值-2.22为经验值\n"
    )

    _SUB_FACTOR_KEYS = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"]
    _WEIGHTS = {
        "DSRI": 0.92,
        "GMI": 0.528,
        "AQI": 0.404,
        "SGI": 0.892,
        "DEPI": 0.115,
        "SGAI": -0.172,
        "TATA": 4.679,
        "LVGI": -0.327,
    }
    _INTERCEPT = -4.84

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        series_dict = {}
        for key in self._SUB_FACTOR_KEYS:
            factor = FactorRegistry.get(key)
            if factor is None:
                logger.warning(
                    "MScoreCompositeFactor: sub-factor %s not found in registry", key
                )
                continue
            s = factor.compute(symbol, end_date=end_date, **kwargs)
            if s.empty:
                continue
            series_dict[key] = s

        if not series_dict:
            return pd.Series(dtype=float)

        weighted = [s * self._WEIGHTS[k] for k, s in series_dict.items()]
        result = pd.concat(weighted, axis=1).sum(axis=1, min_count=1) + self._INTERCEPT
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "gross_profitability",
    aliases=["gross_profitability", "GP_A", "毛利总资产比", "GrossProfit", "GPO"],
)
class GrossProfitabilityFactor(FactorBase):
    name = "gross_profitability"
    category = "quality"
    description = "毛利润/总资产 (GP/A) = (营业总收入 - 营业成本) / 总资产"
    detail = (
        "数据来源：从 self.data_source.get_financial 获取利润表和资产负债表的季度数据\n"
        "构造/计算方法：\n"
        "1. 从利润表获取营业总收入（total_revenue/operating_revenue）和营业成本（operating_cost）\n"
        "2. 从资产负债表获取总资产（total_assets）\n"
        "3. 计算TTM毛利润：GP_TTM = Σ(总收入 - 营业成本) 过去4个季度\n"
        "4. GP/A = GP_TTM / 总资产（最近一期）\n"
        "公式：GP/A = (TotalRevenue_TTM - OperatingCost_TTM) / TotalAssets\n"
        "经济含义：Novy-Marx (2013) 提出的核心盈利质量因子，衡量企业"
        "每单位总资产产生的毛利。学术研究表明 GP/A 对横截面收益的预测能力"
        "优于 ROA 和 ROE。\n"
        "符号处理/解读：正值越高表示单位资产创造毛利的能力越强。"
        "与传统的 ROA 相比，GP/A 不受折旧摊销政策、非经常性损益的影响。\n"
        "缺失处理：财务数据不足（缺少收入、成本或总资产）时返回空 Series\n"
        "使用场景/局限：用于价值投资选股（高 GP/A 倾向 outperform），"
        "与低估值因子结合效果更佳。数据依赖定期财报，更新频率为季度。\n"
    )
    min_history = 0
    error_policy = "tolerant"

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
        cost = _get_col(income, ["operating_cost", "营业成本"])
        total_assets = _get_col(balance, ["total_assets", "资产总计"])

        if revenue is None or cost is None or total_assets is None:
            return pd.Series(dtype=float)

        common_idx = revenue.index.intersection(cost.index).intersection(
            total_assets.index
        )
        if len(common_idx) < 4:
            return pd.Series(dtype=float)

        revenue = revenue.loc[common_idx]
        cost = cost.loc[common_idx]
        total_assets = total_assets.loc[common_idx]

        ttm_revenue = _calc_ttm(revenue)
        ttm_cost = _calc_ttm(cost)
        gross_profit_ttm = ttm_revenue - ttm_cost

        # GP/A，总资产取同一季度值
        result = safe_divide(gross_profit_ttm, total_assets)
        # 截断极端值
        result = result.clip(lower=-10, upper=10)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


__all__ = [
    # 周转率类
    "QualityAccountsPayableTurnoverDaysFactor",
    "AccountReceivableTurnoverDaysFactor",
    "InventoryTurnoverDaysFactor",
    "InventoryTurnoverRateFactor",
    "AccountsPayableTurnoverRateFactor",
    "OperatingCycleFactor",
    "TotalAssetTurnoverRateFactor",
    "CurrentAssetTurnoverRateFactor",
    "FixedAssetsTurnoverRateFactor",
    "EquityTurnoverRateFactor",
    # 利润率类
    "NetProfitRatioQualityFactor",
    "GrossIncomeRatioTTMQualityFactor",
    "OperatingProfitRatioFactor",
    "OperatingProfitToOperatingRevenueFactor",
    "SaleExpenseToOperatingRevenueFactor",
    "AdminExpenseRateFactor",
    "FinancialExpenseRateFactor",
    "OperatingTaxToOperatingRevenueRatioTTMFactor",
    "OperatingCostToOperatingRevenueRatioFactor",
    "DEGMFactor",
    "ProfitMarginTTMFactor",
    # 回报率类
    "ROATTMQualityFactor",
    "ROETTMNIFactor",
    "ROICTTMQualityFactor",
    "ROAEBITTTMFactor",
    # 现金流类
    "CFOToEVFactor",
    "NetOperateCashFlowToOperateIncomeFactor",
    "NetOperateCashFlowToNetDebtFactor",
    "NetOperateCashFlowToAssetFactor",
    "NetOperateCashFlowToTotalLiabilityFactor",
    "NetOperateCashFlowToTotalCurrentLiabilityFactor",
    "CashRateOfSalesFactor",
    "ACCAFactor",
    # 资产结构类
    "FixedAssetRatioFactor",
    "IntangibleAssetRatioFactor",
    "NonCurrentAssetRatioFactor",
    "DebtToAssetRatioQualityFactor",
    "EquityToFixedAssetRatioFactor",
    "LongDebtToAssetRatioFactor",
    "LongTermDebtToAssetRatioQualityFactor",
    "LongDebtToWorkingCapitalRatioFactor",
    # 杠杆类
    "MLEVFactor",
    "DebtToEquityRatioFactor",
    "DebtToTangibleEquityRatioFactor",
    "EquityToAssetRatioFactor",
    "LeverageQualityFactor",
    "CurrentRatioFactor",
    "LiquidityFactor",
    "LongTermDebtRatioFactor",
    "FinancialLiabilityFactor",
    "QuickRatioFactor",
    # 其他质量指标
    "NetNonOperatingIncomeToTotalProfitFactor",
    "OperatingProfitToTotalProfitFactor",
    "AdjustedProfitToTotalProfitFactor",
    "TotalProfitToCostRatioFactor",
    "GoodsServiceCashToOperatingRevenueTTMFactor",
    "CashToCurrentLiabilityFactor",
    "InvestIncomeAssociatesToTotalProfitFactor",
    "LVGIFactor",
    "SGIFactor",
    "GMIFactor",
    "DSRIFactor",
    "SGAIFactor",
    "ROETTM8YFactor",
    "ROATTM8YFactor",
    "DEGM8YFactor",
    "MaximumMarginFactor",
    # F-Score 体系
    "ROA1Factor",
    "ROA2Factor",
    "DeltaROEFactor",
    "DeltaROA1Factor",
    "DeltaROA2Factor",
    "AccrualFactor",
    "DeltaLeverFactor",
    "DeltaLiquidFactor",
    "DeltaMarginFactor",
    "EqOffserFactor",
    "DeltaCATurnFactor",
    "DeltaTurnFactor",
    "PBRatioFScoreFactor",
    "FScoreCompositeFactor",
    # Beneish M-Score 体系
    "AQIFactor",
    "DEPIFactor",
    "TATAFactor",
    "MScoreCompositeFactor",
    "GrossProfitabilityFactor",
]
