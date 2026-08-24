"""
事件驱动与公司行为因子（category=events）

本文件汇总与「可公告或可推断的公司行为」相关的截面/时序特征，目前包括：
- 股东户数变动：刻画筹码在散户与相对集中持有者之间的迁移，常与情绪与博弈相关。
- 滚动股息率：用过去约一年的现金分红与当前市值对比，衡量静态收益回报预期。

共性数据与使用注意：
- 事件类字段通常披露频率低、非每日连续，回测/训练时常需前向填充或按公告日对齐；
- 与市值、行业混在一起时，部分因子可能隐含规模或板块暴露，横截面建模时按需中性化；
- 具体口径（字段单位、复权、报告期）以各因子 detail 与 data_source 实现为准。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "AuditOpinionScoreFactor",
    "DividendYieldTrailingFactor",
    "PerformanceSurpriseFactor",
    "PledgeRiskScoreFactor",
    "RepurchaseIntensityFactor",
    "RestrictedUnlockImpactFactor",
    "SUEFactor",
    "ShareholderCountChangeFactor",
]


@FactorRegistry.register(
    "shareholder_count_change", aliases=["shareholder_count_change", "股东人数变化"]
)
class ShareholderCountChangeFactor(FactorBase):
    """股东人数变化因子：人数减少通常被视为筹码趋于集中，利好价格。"""

    name = "shareholder_count_change"
    category = "events"
    description = "股东人数较上期变化比例（取负值，正值代表人数减少）"
    detail = (
        "数据来源：股东名册类接口 `get_shareholder_data`，列 `num_shareholders_change` 表示相对上一报告期的"
        "股东人数变化比例（具体为百分比数值还是小数需与数据源约定；本实现按百分比口径除以 100 转为小数变化率）。"
        "经济含义：户数减少常解读为筹码向较少股东集中，市场往往给予正向价格预期；人数增加则相反。"
        "符号处理：实现中对原变化率取负号，使「人数减少」对应因子值为正、「人数增加」为负，便于统一按"
        "「高因子值偏利好」的方向与其他因子组合。"
        "缺失：`num_shareholders_change` 不存在或行为空序列时返回空 float Series；可通过 kwargs 中的 `count` 截断尾部窗口。"
        "局限：披露低频、且可能滞后；不宜单独作为高频择时信号，宜配合流动性、市值与行业等因素使用。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_shareholder_data(symbol, end_date=end_date)
        if df is None or df.empty or "num_shareholders_change" not in df.columns:
            return pd.Series(dtype=float)

        result = -df["num_shareholders_change"] / 100.0

        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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
            **kwargs,
        )

        shareholder_change = ctx.evt("events_shareholder_num_shareholders_change")
        result = -shareholder_change / 100.0

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "dividend_yield_trailing", aliases=["dividend_yield_trailing", "股息率"]
)
class DividendYieldTrailingFactor(FactorBase):
    """滚动股息率因子：过去12个月分红额 / 当前市值。"""

    name = "dividend_yield_trailing"
    category = "events"
    # compute_batch() 里 252 交易日滚动求和要求满窗（min_periods=window），
    # 不声明 min_history 时 get_or_create_ctx 只给 WARMUP_MARGIN=50 个交易日
    # 边际，窗口头 ~200 个交易日会被错误地判定为"数据不够"而给 NaN——
    # compute() 用全量历史不受此限制，两边在窗口起点附近系统性不一致
    # （见 test_equivalence_barra_events.py::dividend_yield_trailing）。
    min_history = 252
    description = "过去12个月累计现金分红 / 当前市值"
    detail = (
        "构造：对 `get_dividend` 返回的 `cash_dividend` 按自然日展铺为日频（非分红日填 0），"
        "对 `365D` 滚动窗口求和得到近似「过去十二个月累计每股（或每单位）现金分红」序列，再与 `get_valuation` "
        "中的 `market_cap` 按日期对齐（优先交集索引，否则将分红序列按市值交易日向前填充）后相除得到股息率。"
        "经济含义：数值越高表示静态现金回报相对市值越厚，偏价值/红利风格；极低或为零可能为成长或未稳定分红阶段。"
        "注意：分红与市值的时间对齐、除权除息处理依赖数据源；本实现未显式做税后或分红再投资假设。"
        "缺失：分红或市值任一缺失则链条薄弱，可能得到空或稀疏序列；`end_date` 会截断市值侧索引。"
        "局限：Trailing 窗口对一次性大额特别分红敏感；高股息可能伴随盈利下滑或陷阱，需结合盈利质量。"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        div_df = self.data_source.get_dividend(symbol)
        if div_df is None or div_df.empty or "cash_dividend" not in div_df.columns:
            return pd.Series(dtype=float)

        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df is None or val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        cash_div = div_df["cash_dividend"]
        cash_div_daily = cash_div.reindex(
            pd.date_range(cash_div.index.min(), cash_div.index.max(), freq="B")
        ).fillna(0)
        trailing_div = cash_div_daily.rolling(window="365D").sum()

        common_idx = trailing_div.index.intersection(val_df.index)
        if len(common_idx) == 0:
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")
        else:
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")

        market_cap = val_df["market_cap"]
        dy = trailing_div / market_cap

        if end_date:
            dy = dy[dy.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            dy = dy.tail(count)
        return dy

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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

        cash_div = ctx.evt("events_dividend_cash_dividend")
        market_cap = ctx.val("market_cap")

        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_sum,
        )

        cash_div_filled = np.where(np.isnan(cash_div), 0.0, cash_div)

        window = 252
        trailing = rolling_sum(
            cash_div_filled, ctx.gl, window=window, min_periods=window
        ).to_numpy(dtype=float)

        result = np.where(market_cap > 0, trailing / market_cap, np.nan)

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("pledge_risk_score", aliases=["PLEDGE_RISK"])
class PledgeRiskScoreFactor(FactorBase):
    name = "pledge_risk_score"
    category = "events"
    description = "股权质押风险评分"
    detail = (
        "基于总质押比例评估风险：\n"
        "  score = min(1.0, pledge_ratio / 0.5)  # 50%以上为高风险\n"
        "值越高，质押风险越大"
    )
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_equity_pledge(symbol)
            if df is None or df.empty or "total_pledge_ratio" not in df.columns:
                return pd.Series(dtype=float)

            pledge = df["total_pledge_ratio"]
            if "announce_date" in df.columns:
                pledge.index = pd.to_datetime(df["announce_date"])
            score = pledge.apply(lambda x: min(1.0, x / 0.5))
            return score.sort_index().astype(float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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
            **kwargs,
        )

        pledge_ratio = ctx.evt("events_pledge_total_pledge_ratio")
        score = np.minimum(1.0, np.where(pledge_ratio >= 0, pledge_ratio / 0.5, np.nan))

        return vec_to_wide(score, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("restricted_unlock_impact", aliases=["UNLOCK_IMPACT"])
class RestrictedUnlockImpactFactor(FactorBase):
    name = "restricted_unlock_impact"
    category = "events"
    description = "限售解禁冲击度: 解禁市值 / 流通市值"
    detail = "值越高，潜在减持压力越大"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_restricted_release(symbol)
            if df is None or df.empty or "symbol" not in df.columns:
                return pd.Series(dtype=float)
            df = df[df["symbol"] == symbol]
            if df.empty or "release_market_value" not in df.columns:
                return pd.Series(dtype=float)
            val = df.set_index("release_date")["release_market_value"]
            try:
                val_df = self.data_source.get_valuation(symbol, end_date=end_date)
                if (
                    val_df is not None
                    and not val_df.empty
                    and "circulating_market_cap" in val_df.columns
                ):
                    circ_cap = val_df["circulating_market_cap"].iloc[-1]
                    if circ_cap > 0:
                        val = val / circ_cap
            except Exception:
                pass
            return val.sort_index().astype(float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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

        release_mv = ctx.evt("events_restricted_release_market_value")
        circ_cap = ctx.val("circulating_market_cap")

        result = np.where(circ_cap > 0, release_mv / circ_cap, np.nan)

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("performance_surprise", aliases=["PERF_SURPRISE"])
class PerformanceSurpriseFactor(FactorBase):
    name = "performance_surprise"
    category = "events"
    description = "业绩超预期: (实际增速 - 预告上限) / 预告范围"
    detail = "正值=超预期，负值=不及预期"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_performance_forecast(symbol)
            if df is None or df.empty:
                return pd.Series(dtype=float)

            if (
                "change_ratio_lower" in df.columns
                and "change_ratio_upper" in df.columns
            ):
                df["_surprise"] = (
                    df["change_ratio_upper"] + df["change_ratio_lower"]
                ) / 2
                if "announce_date" in df.columns:
                    df["announce_date"] = pd.to_datetime(df["announce_date"])
                    result = df.set_index("announce_date")["_surprise"]
                    return result.sort_index().astype(float)
            return pd.Series(dtype=float)
        except Exception as e:
            logger.debug("pledge_risk_score: compute failed: %s", e)
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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
            **kwargs,
        )

        upper = ctx.evt("events_forecast_change_ratio_upper")
        lower = ctx.evt("events_forecast_change_ratio_lower")
        result = (upper + lower) / 2.0

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("repurchase_intensity", aliases=["REPO_INTENSITY"])
class RepurchaseIntensityFactor(FactorBase):
    name = "repurchase_intensity"
    category = "events"
    description = "回购力度: 回购金额 / 流通市值"
    detail = "值越高，公司对自身信心越强"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_repurchase_data(symbol)
            if df is None or df.empty:
                return pd.Series(dtype=float)

            if "repurchase_amount" in df.columns:
                amount = df["repurchase_amount"]
                if "announce_date" in df.columns:
                    amount.index = pd.to_datetime(df["announce_date"])
                try:
                    val_df = self.data_source.get_valuation(symbol, end_date=end_date)
                    if (
                        val_df is not None
                        and not val_df.empty
                        and "circulating_market_cap" in val_df.columns
                    ):
                        circ_cap = val_df["circulating_market_cap"].iloc[-1]
                        if circ_cap > 0:
                            amount = amount / circ_cap
                except Exception as e:
                    logger.debug("repurchase_intensity: valuation fetch failed: %s", e)
                return amount.sort_index().astype(float)
            return pd.Series(dtype=float)
        except Exception as e:
            logger.debug("repurchase_intensity: compute failed: %s", e)
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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

        repurchase_amt = ctx.evt("events_repurchase_repurchase_amount")
        circ_cap = ctx.val("circulating_market_cap")

        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_sum,
        )

        repurchase_filled = np.where(np.isnan(repurchase_amt), 0.0, repurchase_amt)

        window = 252
        trailing = rolling_sum(
            repurchase_filled, ctx.gl, window=window, min_periods=window
        ).to_numpy(dtype=float)

        result = np.where(circ_cap > 0, trailing / circ_cap, np.nan)

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("audit_opinion_score", aliases=["AUDIT_OPINION"])
class AuditOpinionScoreFactor(FactorBase):
    name = "audit_opinion_score"
    category = "events"
    description = "审计意见评分: 标准无保留=1, 保留=0, 否定/无法表示=-1"
    detail = "衡量财务报告质量"
    error_policy = "tolerant"

    _OPINION_MAP = {
        "标准无保留意见": 1.0,
        "标准无保留": 1.0,
        "无保留意见": 1.0,
        "无保留": 1.0,
        "保留意见": 0.0,
        "保留": 0.0,
        "否定意见": -1.0,
        "否定": -1.0,
        "无法表示意见": -1.0,
        "无法表示": -1.0,
        "拒绝表示": -1.0,
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_audit_opinion(symbol)
            if df is None or df.empty or "opinion_type" not in df.columns:
                return pd.Series(dtype=float)

            df["_score"] = df["opinion_type"].map(self._OPINION_MAP).fillna(0.0)
            if "report_date" in df.columns:
                result = df.set_index("report_date")["_score"]
                if end_date:
                    result = result[result.index <= pd.Timestamp(end_date)]
                return result.sort_index().astype(float)
            return pd.Series(dtype=float)
        except Exception as e:
            logger.debug("audit_opinion_score: compute failed: %s", e)
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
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
            **kwargs,
        )

        opinion_type = ctx.evt("events_audit_opinion_type")

        opinion_map = {
            "标准无保留意见": 1.0,
            "标准无保留": 1.0,
            "无保留意见": 1.0,
            "无保留": 1.0,
            "保留意见": 0.0,
            "保留": 0.0,
            "否定意见": -1.0,
            "否定": -1.0,
            "无法表示意见": -1.0,
            "无法表示": -1.0,
            "拒绝表示": -1.0,
        }

        result = np.full(len(opinion_type), np.nan, dtype=float)
        for opinion_str, score_val in opinion_map.items():
            mask = opinion_type == opinion_str
            result[mask] = score_val

        # nan already represents missing data, no fill needed

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("sue", aliases=["SUE", "standardized_unexpected_earnings"])
class SUEFactor(FactorBase):
    name = "sue"
    category = "financial"
    description = "标准意外盈余 (Standardized Unexpected Earnings, 季节性随机游走)"
    detail = (
        "数据来源：通过 FactorRegistry 代理到 eps 因子（每股收益季度数据）\n"
        "构造/计算方法：\n"
        "1. 季节性随机游走模型：E[EPSₜ] = EPSₜ₋₄ + drift\n"
        "2. drift = rolling mean of (EPSₜ - EPSₜ₋₄) over 8 quarters\n"
        "3. sigma = rolling std of (EPSₜ - EPSₜ₋₄) over 8 quarters\n"
        "4. SUE = (EPSₜ - E[EPSₜ]) / sigma\n"
        "经济含义：SUE 衡量实际盈余相对于季节性随机游走预期的偏离程度\n"
        "符号处理/解读：正值表示正向意外（超预期），负值表示负向意外（不及预期）\n"
        "缺失处理：EPS 数据不足 12 个季度时返回空 float Series\n"
        "使用场景/局限：经典盈余公告后漂移(PEAD)因子，A股市场 3-6 个月有效\n"
        "PIT 说明：优先用 data_source.get_disclosure_date() 把 EPS 索引从财报期末日\n"
        "       (report_date) 换成实际披露日 (ann_date/actual_date)，消除约 30 天\n"
        "       的前视窗口。若数据源未实现该可选接口（如 MockDataSource、部分\n"
        "       akshare/baostock 适配器）或返回为空，回退到 report_date 对齐并记录\n"
        "       一次 warning——回退路径仍带前视风险，不应用于最终的可信度校准，\n"
        "       只保证不因缺少该接口的老数据源而直接报错。\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        eps_factor = FactorRegistry.get("eps")
        if eps_factor is None:
            return pd.Series(dtype=float)
        eps_series = eps_factor.compute(symbol, end_date=end_date, **kwargs)
        if eps_series.empty or len(eps_series) < 8:
            return pd.Series(dtype=float)

        eps_series = self._align_to_disclosure_date(symbol, eps_series, end_date)
        if eps_series.empty or len(eps_series) < 8:
            return pd.Series(dtype=float)

        seasonal_diff = eps_series.diff(4)
        drift = seasonal_diff.rolling(8, min_periods=4).mean()
        sigma = seasonal_diff.rolling(8, min_periods=4).std(ddof=1)
        expected = eps_series.shift(4) + drift

        from ..core.utils import safe_divide

        result = safe_divide(eps_series - expected, sigma)
        return result.dropna()

    def _align_to_disclosure_date(
        self, symbol: str, eps_series: pd.Series, end_date: str | None
    ) -> pd.Series:
        """把 eps_series 的索引从财报期末日(report_date)换成实际披露日(ann_date)。

        eps_series 的索引是财报所属期间的期末日，但市场直到披露日才知道这个
        数字——用 report_date 直接对齐等于假设"财报一结束市场就知道了"，是
        约 30 天的前视偏差（详见 class docstring）。

        用 data_source.get_disclosure_date(symbol) 取得
        report_date -> 实际披露日 的映射，重建索引。该接口是 AbstractDataSource
        上的可选实现（多数数据源未实现，含测试用 MockDataSource），未实现或
        返回结果里找不到可用的期末日/披露日列时，记录一次 warning 并原样返回
        输入序列——保留旧行为，不让缺少该接口的数据源直接报错，但也不会
        静默假装已经做了 PIT 对齐。
        """
        try:
            disclosure_df = self.data_source.get_disclosure_date(
                symbol, end_date=end_date
            )
        except NotImplementedError:
            disclosure_df = pd.DataFrame()
        except Exception:
            logger.warning(
                "SUEFactor(%s): get_disclosure_date raised an error; falling back "
                "to report_date alignment (has ~30d lookahead window).",
                symbol,
                exc_info=True,
            )
            disclosure_df = pd.DataFrame()

        if disclosure_df.empty:
            logger.warning(
                "SUEFactor(%s): data source has no disclosure-date data; falling "
                "back to report_date alignment (has ~30d lookahead window). Do not "
                "trust this symbol's SUE for point-in-time-sensitive evaluation.",
                symbol,
            )
            return eps_series

        report_col = next(
            (c for c in ("report_date", "end_date") if c in disclosure_df.columns),
            None,
        )
        ann_col = next(
            (
                c
                for c in ("actual_date", "disclosure_date", "ann_date")
                if c in disclosure_df.columns
            ),
            None,
        )
        if report_col is None or ann_col is None:
            logger.warning(
                "SUEFactor(%s): get_disclosure_date returned an unrecognized "
                "schema (columns=%s); falling back to report_date alignment "
                "(has ~30d lookahead window).",
                symbol,
                list(disclosure_df.columns),
            )
            return eps_series

        mapping = (
            disclosure_df[[report_col, ann_col]]
            .dropna()
            .assign(**{report_col: lambda d: pd.to_datetime(d[report_col])})
            .assign(**{ann_col: lambda d: pd.to_datetime(d[ann_col])})
            .drop_duplicates(subset=[report_col], keep="last")
            .set_index(report_col)[ann_col]
        )
        if mapping.empty:
            return eps_series

        aligned_index = eps_series.index.to_series().map(mapping)
        aligned = pd.Series(
            eps_series.to_numpy(), index=pd.DatetimeIndex(aligned_index)
        )
        aligned = aligned[aligned.index.notna()].sort_index()
        return aligned if len(aligned) >= 8 else eps_series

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
