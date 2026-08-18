"""学术困境/估值长尾因子 — 托宾Q / O-Score / Campbell困境 / KZ融资约束 / CAPE / EVA / WACC

覆盖 docs/factors/fundamental_factors_mapping.md 中标记为"❌缺失"的长尾学术因子。
所有因子仅使用系统本地已有的财务/估值字段（``PanelContext.fin`` / ``.val`` /
``.bcast``），不引入新数据源。部分因子受限于本地字段颗粒度做了显式近似，
近似之处均在各因子 ``detail`` 中注明。

因子:
    - tobin_q: 托宾Q值（简化版，无无形资产字段时退化为 市值/总资产）
    - o_score: Ohlson(1980) O-Score 财务困境评分
    - campbell_distress: Campbell/CHS(2008) 财务困境评分（单期简化版）
    - kz_index: KZ融资约束指数（总资产口径简化版，缺股息字段故略去该项）
    - cape_ratio: 周期调整市盈率（10期可比EPS均值，未做CPI平减，见detail）
    - wacc_estimate: 加权平均资本成本估计（CAPM口径，含显式假设常数）
    - eva: 经济增加值 = NOPAT - WACC×投入资本
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._vectorize import get_or_create_ctx, panel_to_row_array, vec_to_wide
from .base import FactorBase, FactorRegistry

# ── 显式假设常数（EVA/WACC 需要，见各自 detail 说明）──
_RISK_FREE_FALLBACK = 0.03  # 无风险利率兜底值（十年期国债收益率不可用时）
_EQUITY_RISK_PREMIUM = 0.06  # 股权风险溢价，A股常用经验值
_TAX_RATE = 0.25  # 企业所得税法定税率


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, np.nan)


class _DistressBatchFactor(FactorBase):
    """本模块因子的共享基类 — compute() 委托给 compute_batch([symbol])。

    这些都是个股静态比率因子，单股计算与批量计算数学上等价；
    仅 campbell_distress 的 RSIZE 分量在单股模式下会退化为常数(见其 detail)。
    """

    category = "distress_valuation"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol].dropna(how="all") if df[symbol].ndim > 1 else df[symbol]


# =====================================================================
# 托宾Q
# =====================================================================


@FactorRegistry.register("tobin_q", aliases=["TOBIN_Q", "托宾Q", "托宾Q值"])
class TobinQFactor(_DistressBatchFactor):
    """托宾Q值 — 市场价值/资产重置成本代理。"""

    name = "tobin_q"
    description = "托宾Q值 = 总市值 / 总资产（简化版，本地无无形资产净额字段）"
    min_history = 20
    detail = (
        "数据来源：get_valuation(market_cap)，get_financial(balance表，total_assets)\n"
        "构造/计算方法：TobinQ = 总市值 / 总资产\n"
        "近似说明：标准定义为 市值/(总资产-无形资产净额)，本地财务字段规范化层"
        "（core/fin_normalize.py）未暴露无形资产净额，故退化为总资产口径；"
        "Q值会略微偏低，但截面排序方向不变\n"
        "经济含义：Q>1表示市场对企业的估值高于其重置成本（成长/稀缺性溢价）\n"
        "缺失处理：市值或总资产缺失/非正时返回 NaN"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        market_cap = ctx.val("market_cap")
        total_assets = ctx.fin("total_assets")
        result = _safe_div(market_cap, total_assets)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# Ohlson O-Score
# =====================================================================


@FactorRegistry.register("o_score", aliases=["O_SCORE", "OScore", "奥尔森困境评分"])
class OScoreFactor(_DistressBatchFactor):
    """Ohlson(1980) O-Score 财务困境评分 — 分值越高破产概率越大。"""

    name = "o_score"
    description = "Ohlson O-Score财务困境评分（9项线性组合）"
    min_history = 20
    detail = (
        "数据来源：get_financial(balance: total_assets/total_liabilities/"
        "current_assets/current_liabilities；income: net_profit；"
        "cashflow: operating_cash_flow)\n"
        "构造/计算方法（Ohlson 1980 原始系数）：\n"
        "SIZE=ln(总资产)；TLTA=总负债/总资产；WCTA=(流动资产-流动负债)/总资产；\n"
        "CLCA=流动负债/流动资产；OENEG=1{总负债>总资产}；NITA=净利润/总资产；\n"
        "FUTL=经营现金流/总负债；INTWO=1{本期与去年同期净利润均为负}；\n"
        "CHIN=(本期净利润-去年同期净利润)/(|本期|+|去年同期|)\n"
        "O = -1.32-0.407·SIZE+6.03·TLTA-1.43·WCTA+0.076·CLCA-1.72·OENEG"
        "-2.37·NITA-1.83·FUTL+0.285·INTWO-0.521·CHIN\n"
        "近似说明：CHIN/INTWO 使用同口径滞后4个报告期（fin_lag(name,4)）对比，"
        "即与去年同期累计数比较（与系统内 yoy_* 因子口径一致），"
        "而非严格的整年净利润对比\n"
        "经济含义：O-Score越高，企业财务困境/破产概率越大\n"
        "缺失处理：任一分量所需字段缺失时对应项为 NaN，最终分值随之为 NaN"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        total_liab = ctx.fin("total_liabilities")
        current_assets = ctx.fin("current_assets")
        current_liab = ctx.fin("current_liabilities")
        net_profit = ctx.fin("net_profit")
        ocf = ctx.fin("operating_cash_flow")
        ni_lag4 = ctx.fin_lag("net_profit", 4)

        size = np.where(
            total_assets > 0,
            np.log(np.where(total_assets > 0, total_assets, np.nan)),
            np.nan,
        )
        tlta = _safe_div(total_liab, total_assets)
        wcta = _safe_div(current_assets - current_liab, total_assets)
        clca = _safe_div(current_liab, current_assets)
        oeneg = np.where(total_liab > total_assets, 1.0, 0.0)
        nita = _safe_div(net_profit, total_assets)
        futl = _safe_div(ocf, total_liab)
        intwo = np.where((net_profit < 0) & (ni_lag4 < 0), 1.0, 0.0)
        chin = _safe_div(net_profit - ni_lag4, np.abs(net_profit) + np.abs(ni_lag4))

        result = (
            -1.32
            - 0.407 * size
            + 6.03 * tlta
            - 1.43 * wcta
            + 0.076 * clca
            - 1.72 * oeneg
            - 2.37 * nita
            - 1.83 * futl
            + 0.285 * intwo
            - 0.521 * chin
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# Campbell / CHS(2008) 财务困境
# =====================================================================


@FactorRegistry.register(
    "campbell_distress", aliases=["CAMPBELL_DISTRESS", "Campbell财务困境"]
)
class CampbellDistressFactor(_DistressBatchFactor):
    """Campbell-Hilscher-Szilagyi(2008) 财务困境评分 — 单期简化版。"""

    name = "campbell_distress"
    description = "Campbell/CHS财务困境评分（单期简化版，分值越高违约风险越大）"
    min_history = 70

    detail = (
        "数据来源：get_valuation(market_cap)，get_financial(balance: "
        "total_liabilities/total_equity/cash_equivalents；income: net_profit)，"
        "get_index_daily(基准指数收盘价，用于超额收益)\n"
        "构造/计算方法（CHS 2008 已发表系数，分量简化为单期而非指数加权滚动均值）：\n"
        "NIMTA=净利润/(市值+总负债)；TLMTA=总负债/(市值+总负债)；\n"
        "EXRET=个股日收益-基准指数日收益；SIGMA=60日年化收益波动率；\n"
        "RSIZE=ln(市值/本次计算批次内当日总市值合计)；CASHMTA=货币资金/(市值+总负债)；\n"
        "MB=市值/max(净资产, 1%×市值)（净资产过小/为负时下限处理，避免比值爆炸）；\n"
        "PRICE=ln(max(收盘价,0.01))\n"
        "score = -9.164-20.264·NIMTA+1.416·TLMTA-7.129·EXRET+1.411·SIGMA"
        "-0.045·RSIZE-2.132·CASHMTA+0.075·MB-0.058·PRICE\n"
        "近似说明：\n"
        "1) 原论文 NIMTA/EXRET 为过去3年指数衰减加权滚动均值，此处用当期值代替；\n"
        "2) RSIZE 的分母是 compute_batch 传入股票池当日市值合计，"
        "而非全市场总市值——因此绝对数值依赖调用时传入的股票池，"
        "跨不同股票池调用结果不可直接比较，仅同一批次内截面排序有意义；\n"
        "3) 单股模式(compute())下 RSIZE 退化为 ln(1)=0（常数），"
        "建议始终通过 compute_batch() 传入完整股票池调用\n"
        "经济含义：分值越高，未来12个月违约/财务困境概率越大\n"
        "缺失处理：任一分量所需字段缺失时对应项为 NaN"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            include_financial=True,
            include_broadcast=True,
            **kwargs,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rstd,
        )

        market_cap = ctx.val("market_cap")
        total_liab = ctx.fin("total_liabilities")
        total_equity = ctx.fin("total_equity")
        net_profit = ctx.fin("net_profit")
        cash = ctx.fin("cash_equivalents")

        mv_plus_liab = market_cap + total_liab
        nimta = _safe_div(net_profit, mv_plus_liab)
        tlmta = _safe_div(total_liab, mv_plus_liab)
        cashmta = _safe_div(cash, mv_plus_liab)
        book_floor = np.maximum(total_equity, 0.01 * market_cap)
        mb = _safe_div(market_cap, book_floor)

        stock_ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        index_ret = _rpct(ctx.bcast("index_close"), ctx.gl, 1).to_numpy(dtype=float)
        exret = stock_ret - index_ret
        sigma = _rstd(stock_ret, ctx.gl, 60, 5).to_numpy(dtype=float) * np.sqrt(252.0)

        price = np.log(np.maximum(ctx.close, 0.01))

        if (
            ctx.daily is not None
            and not ctx.daily.empty
            and len(market_cap) == len(ctx.daily)
        ):
            mc_df = pd.DataFrame({"date": ctx.daily["date"].values, "mc": market_cap})
            date_total = (
                mc_df.groupby("date")["mc"].transform("sum").to_numpy(dtype=float)
            )
        else:
            date_total = market_cap
        rsize = np.log(
            _safe_div(market_cap, np.where(date_total > 0, date_total, np.nan))
        )
        rsize = np.where(np.isfinite(rsize), rsize, 0.0)

        result = (
            -9.164
            - 20.264 * nimta
            + 1.416 * tlmta
            - 7.129 * exret
            + 1.411 * sigma
            - 0.045 * rsize
            - 2.132 * cashmta
            + 0.075 * mb
            - 0.058 * price
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# KZ 融资约束指数
# =====================================================================


@FactorRegistry.register("kz_index", aliases=["KZ_INDEX", "KZ融资约束指数"])
class KZIndexFactor(_DistressBatchFactor):
    """Kaplan-Zingales 融资约束指数 — 总资产口径简化版（缺股息项）。"""

    name = "kz_index"
    description = "KZ融资约束指数（总资产口径简化版），值越高融资约束越强"
    min_history = 20
    detail = (
        "数据来源：get_financial(balance: total_assets/total_liabilities/"
        "cash_equivalents；cashflow: operating_cash_flow)，get_valuation(market_cap)\n"
        "构造/计算方法（Kaplan & Zingales 1997 已发表系数，分母改用总资产而非"
        "期初固定资本，为A股文献中常见简化口径）：\n"
        "CFO_K=经营现金流/总资产；TobinQ=市值/总资产；Debt_TC=总负债/总资产；"
        "Cash_K=货币资金/总资产\n"
        "KZ = -1.001909·CFO_K + 0.2826389·TobinQ + 3.139193·Debt_TC "
        "- 1.314759·Cash_K\n"
        "近似说明：原始公式还含 -39.3678×(现金分红/资本) 一项，"
        "本地财务字段规范化层未暴露分红/现金流量表中的分红支付字段，"
        "该项已显式略去（不是置零参与求和，是从公式中删除该项）\n"
        "经济含义：KZ指数越高，企业外部融资约束越强（更依赖内部现金流）\n"
        "缺失处理：任一分量所需字段缺失时对应项为 NaN"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        total_assets = ctx.fin("total_assets")
        total_liab = ctx.fin("total_liabilities")
        cash = ctx.fin("cash_equivalents")
        ocf = ctx.fin("operating_cash_flow")
        market_cap = ctx.val("market_cap")

        cfo_k = _safe_div(ocf, total_assets)
        tobin_q = _safe_div(market_cap, total_assets)
        debt_tc = _safe_div(total_liab, total_assets)
        cash_k = _safe_div(cash, total_assets)

        result = (
            -1.001909 * cfo_k
            + 0.2826389 * tobin_q
            + 3.139193 * debt_tc
            - 1.314759 * cash_k
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 周期调整市盈率 (CAPE)
# =====================================================================


@FactorRegistry.register("cape_ratio", aliases=["CAPE_RATIO", "CAPE", "周期调整市盈率"])
class CapeRatioFactor(_DistressBatchFactor):
    """周期调整市盈率(CAPE/Shiller PE) — 10期可比EPS均值版，未做CPI平减。"""

    name = "cape_ratio"
    description = "周期调整市盈率 = 总市值 / 过去10年TTM净利润均值（未做通胀调整）"
    min_history = 2520
    detail = (
        "数据来源：get_valuation(market_cap)，get_financial(income: net_profit)\n"
        "构造/计算方法：\n"
        "1. 用系统 TTM 机理算滚动12个月净利润 ttm_np = fin_ttm('net_profit')"
        "（无论最新报告期是一季/半年/三季/年报，始终是完整12个月口径）；\n"
        "2. 对 k=0..9，把 ttm_np 按 252×k 个交易日回溯（≈每年一个采样点），"
        "取10个采样点的算数平均 E10（忽略缺失期）；\n"
        "3. CAPE = 总市值 / E10\n"
        "口径说明：用 TTM 净利润（而非利润表'每股收益'字段）是刻意为之——A股利润表"
        "的'每股收益'常为年初至今累计口径，在非年报期会低估全年盈利，"
        "直接按报告期滞后会把一季/半年 EPS 和全年 EPS 混在一起；改用 TTM 净利润后"
        "每个采样点都是完整12个月，避免该偏差。用总市值/盈利等价于经典 P/E10"
        "（分子分母同乘总股本），且规避了历史股本变动对每股口径的干扰\n"
        "近似说明：经典CAPE需把历史盈利按CPI平减到当前价格水平后再取均值，"
        '本因子未做通胀平减，是CAPE的"名义版"，通胀平稳区间对排序影响有限\n'
        "经济含义：以多年平均盈利平滑单期波动后的估值水平，判断周期性错杀/高估\n"
        "缺失处理：不足约10年历史（10个年度采样点全缺）或市值缺失时返回 NaN"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ttm_np = ctx.fin_ttm("net_profit")
        snapshots = [
            _rshift(ttm_np, ctx.gl, 252 * k).to_numpy(dtype=float) if k > 0 else ttm_np
            for k in range(10)
        ]
        stacked = np.vstack(snapshots)
        with np.errstate(invalid="ignore"):
            earnings_avg = np.nanmean(stacked, axis=0)
        result = _safe_div(ctx.val("market_cap"), earnings_avg)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 加权平均资本成本 (WACC) — EVA 所需假设
# =====================================================================


@FactorRegistry.register(
    "wacc_estimate", aliases=["WACC_ESTIMATE", "WACC", "加权平均资本成本"]
)
class WaccEstimateFactor(_DistressBatchFactor):
    """加权平均资本成本估计 — CAPM口径，含显式假设常数。"""

    name = "wacc_estimate"
    description = "加权平均资本成本估计（CAPM口径，无风险利率/风险溢价/税率为显式假设）"
    min_history = 70
    detail = (
        f"数据来源：FactorRegistry.get('beta') 的批量计算结果（复用系统既有Beta，"
        "不重复实现）；get_financial(balance: long_term_debt/bonds_payable；"
        "income: interest_expense)；get_valuation(market_cap)\n"
        "构造/计算方法（显式假设，非从数据估计）：\n"
        f"股权成本 = 无风险利率 + Beta×股权风险溢价，"
        f"无风险利率取 {_RISK_FREE_FALLBACK:.0%}（十年期国债收益率的固定兜底值，"
        "本模块未直接接入 macro.bond_yield_10y 时序，做法上属简化），"
        f"股权风险溢价固定取 {_EQUITY_RISK_PREMIUM:.0%}（A股常用经验值）\n"
        "有息负债 = 长期借款+应付债券（本地字段无短期借款/一年内到期非流动负债，"
        "该口径会低估有息负债规模，WACC因此可能偏向权益成本一侧）\n"
        f"债务成本 = 利息费用/有息负债，税后债务成本 = 债务成本×(1-{_TAX_RATE:.0%})"
        "（企业所得税法定税率，非个股实际有效税率）\n"
        "WACC = 权益权重×股权成本 + 债务权重×税后债务成本，"
        "权重按 市值/(市值+有息负债) 与 有息负债/(市值+有息负债) 计算\n"
        "经济含义：EVA 计算所需的资本机会成本；本身也可作为个股/行业资本成本的横截面比较\n"
        "局限：所有假设常数均为模块级常量，非动态估计——用于研究/横截面比较，"
        "不建议作为精确的公司金融估值输入"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            include_financial=True,
            include_broadcast=True,
            **kwargs,
        )
        beta_factor = FactorRegistry.get("beta")
        beta_df = beta_factor.compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        beta_arr = panel_to_row_array(beta_df, ctx)

        long_term_debt = ctx.fin("long_term_debt")
        bonds_payable = ctx.fin("bonds_payable")
        interest_expense = ctx.fin("interest_expense")
        market_cap = ctx.val("market_cap")

        interest_bearing_debt = np.nan_to_num(long_term_debt) + np.nan_to_num(
            bonds_payable
        )
        cost_of_equity = _RISK_FREE_FALLBACK + beta_arr * _EQUITY_RISK_PREMIUM
        cost_of_debt_pretax = _safe_div(interest_expense, interest_bearing_debt)
        cost_of_debt_after_tax = cost_of_debt_pretax * (1 - _TAX_RATE)

        total_capital = market_cap + interest_bearing_debt
        weight_equity = _safe_div(market_cap, total_capital)
        weight_debt = _safe_div(interest_bearing_debt, total_capital)

        result = weight_equity * cost_of_equity + weight_debt * np.nan_to_num(
            cost_of_debt_after_tax
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 经济增加值 (EVA)
# =====================================================================


@FactorRegistry.register("eva", aliases=["EVA", "经济增加值"])
class EvaFactor(_DistressBatchFactor):
    """经济增加值 = 税后经营净利润(NOPAT) - WACC×投入资本。"""

    name = "eva"
    description = "经济增加值(EVA) = NOPAT - WACC×投入资本"
    min_history = 70
    detail = (
        "数据来源：get_financial(income: net_profit/income_tax_expense/interest_expense；"
        "balance: total_equity/total_liabilities/accounts_payable)，"
        "复用本模块 wacc_estimate 因子\n"
        "构造/计算方法：\n"
        "EBIT = 净利润 + 所得税费用 + 利息支出（与系统 ebit 因子"
        "financials.py::EbitFactor 完全一致的口径，税/息缺失时取0）\n"
        "投入资本(IC) = 股东权益 + 负债合计 - 应付账款"
        "（与 financials/profitability.py 中 ROIC 计算使用的口径保持一致，"
        "避免同一概念在系统内出现两个不同定义）\n"
        "有效税率 = 所得税费用/利润总额，裁剪到 [0, 0.33] 避免利润总额接近0时的极端值；\n"
        "NOPAT = EBIT×(1-有效税率)（用税前息前的 EBIT 做税后调整，"
        "避免用含息的利润总额导致 EVA 对债务成本重复扣减）\n"
        "EVA = NOPAT - WACC × IC（WACC 见 wacc_estimate 因子的假设与局限）\n"
        "经济含义：扣除资本机会成本后的真实经济利润，EVA>0表示为股东创造增量价值\n"
        "局限：继承 wacc_estimate 的显式假设（固定无风险利率/风险溢价/税率、"
        "有息负债口径不含短期借款），仅适用于横截面比较/研究，非精确公司金融估值"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            include_financial=True,
            include_broadcast=True,
            **kwargs,
        )
        net_profit = ctx.fin("net_profit")
        total_profit = ctx.fin("total_profit")
        income_tax = ctx.fin("income_tax_expense")
        interest_expense = ctx.fin("interest_expense")
        total_equity = ctx.fin("total_equity")
        total_liab = ctx.fin("total_liabilities")
        accounts_payable = ctx.fin("accounts_payable")

        # EBIT = 净利润 + 所得税 + 利息支出（同 financials.py::EbitFactor 口径，缺失取0）
        ebit = net_profit + np.nan_to_num(income_tax) + np.nan_to_num(interest_expense)
        effective_tax_rate = np.clip(_safe_div(income_tax, total_profit), 0.0, 0.33)
        effective_tax_rate = np.nan_to_num(effective_tax_rate, nan=_TAX_RATE)
        nopat = ebit * (1 - effective_tax_rate)
        invested_capital = total_equity + total_liab - np.nan_to_num(accounts_payable)

        wacc_factor = FactorRegistry.get("wacc_estimate")
        wacc_df = wacc_factor.compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        wacc_arr = panel_to_row_array(wacc_df, ctx)

        result = nopat - wacc_arr * invested_capital
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)
