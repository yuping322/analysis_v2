"""短线题材 — 板块联动因子（3 个）

子因子列表:
- theme_persistence_20            所属行业日均成交额 / 全市场日均成交额（20 日）
- sector_relative_strength_20     所属行业 20 日收益在 28 个申万一级行业中的 rank 分位
- baker_wurgler_sentiment         Baker-Wurgler 风格综合情绪指数（换手 + 新高新低 +
                                  涨停占比 + 行业成交集中度，截面 z-score 等权合成）

数据来源约定:
- get_industry_daily(amount)  行业成交额
- get_stock_daily(amount, close)  个股成交额、收盘价
- get_limit_list(symbol)  个股涨跌停事件流
- get_industry_classification  申万一级行业映射
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry
from .industry import SHENWAN_L1_INDUSTRIES, normalize_industry_name

logger = logging.getLogger(__name__)

__all__ = [
    "BakerWurglerSentimentFactor",
    "SectorRelativeStrength20Factor",
    "ThemePersistence20Factor",
]


# ── 共享缓存：行业成交额 / 行业收益 / 行业映射 ──────────────────


@lru_cache(maxsize=4)
def _industry_amount_panel(end_date: str | None) -> pd.DataFrame | None:
    """所有申万一级行业的日级成交额面板 (date × industry)。"""
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is None or not hasattr(ds, "get_industry_daily"):
        return None
    cols: dict[str, pd.Series] = {}
    for ind in SHENWAN_L1_INDUSTRIES:
        try:
            df = ds.get_industry_daily(ind, end_date=end_date)
        except Exception as exc:
            logger.debug("get_industry_daily %s: %s", ind, exc)
            continue
        if df is None or df.empty or "amount" not in df.columns:
            continue
        cols[ind] = df["amount"].astype(float)
    if not cols:
        return None
    panel = pd.DataFrame(cols).sort_index()
    return panel


@lru_cache(maxsize=4)
def _industry_classification_map(level: str = "sw_l1") -> dict[str, str]:
    """symbol -> 申万一级行业中文名（LRU 缓存）。"""
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is None or not hasattr(ds, "get_industry_classification"):
        return {}
    try:
        all_syms: list[str] = []
        if hasattr(ds, "list_symbols"):
            try:
                all_syms = ds.list_symbols() or []
            except Exception:
                all_syms = []
        if not all_syms:
            return {}
        df = ds.get_industry_classification(all_syms, level=level)
        if df is None or df.empty or "industry" not in df.columns:
            return {}
        col = "symbol" if "symbol" in df.columns else df.columns[0]
        return {
            str(row[col]): normalize_industry_name(str(row["industry"]))
            for _, row in df.iterrows()
        }
    except Exception as exc:
        logger.debug("_industry_classification_map: %s", exc)
        return {}


def _get_industry(symbol: str) -> str:
    cached = _industry_classification_map().get(str(symbol))
    if cached:
        return cached
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is None or not hasattr(ds, "get_industry_classification"):
        return ""
    try:
        df = ds.get_industry_classification([symbol])
        if df is None or df.empty or "industry" not in df.columns:
            return ""
        return normalize_industry_name(str(df.iloc[0]["industry"]))
    except Exception as exc:
        logger.debug("_get_industry %s: %s", symbol, exc)
        return ""


# ── theme_persistence_20 ──────────────────────────────────────────


@FactorRegistry.register("theme_persistence_20", aliases=["题材持续性20", "tpers_20"])
class ThemePersistence20Factor(FactorBase):
    """所属行业 20 日日均成交额 / 全市场日均成交额。"""

    name = "theme_persistence_20"
    category = "portfolio_theme"
    description = "个股所属行业 20 日日均成交额 / 全市场日均成交额"
    detail = (
        "数据来源：get_industry_daily(amount) + get_industry_classification\n"
        "构造/计算方法：\n"
        "1. 行业成交额 20 日均值：industry_amount.rolling(20, min_periods=10).mean()\n"
        "2. 全市场（行业合计）日均成交额 20 日均值：sum(industries).rolling(20).mean()\n"
        "3. theme_persistence = 行业 / 市场（= 行业成交额占比）\n"
        "经济含义：行业成交额占全市场比重的 20 日均值。资金扎堆流入的板块占比"
        "上升 = 题材正在被市场关注。短线题材子维度的资金流量分量。\n"
        "符号处理：取值约 [0, 0.2]（单行业很难超过 20%），越高越代表该行业"
        "在吸纳市场资金。\n"
        "缺失：行业映射缺失 / 行业成交额数据为空时返回空 Series。\n"
        "使用场景/局限：短线题材子维度的关键因子之一；与 sector_relative_strength "
        "互补，前者看「资金是否扎堆」，后者看「行业是否强势」。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        industry = _get_industry(symbol)
        if not industry:
            return pd.Series(dtype=float)
        panel = _industry_amount_panel(end_date)
        if panel is None or panel.empty or industry not in panel.columns:
            return pd.Series(dtype=float)
        industry_20 = panel[industry].rolling(20, min_periods=10).mean()
        market_20 = panel.sum(axis=1).rolling(20, min_periods=10).mean()
        result = safe_divide(industry_20, market_20)
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.dropna()

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        panel = _industry_amount_panel(end_date)
        if panel is None or panel.empty:
            return pd.DataFrame()
        industry_20 = panel.rolling(20, min_periods=10).mean()
        market_20 = panel.sum(axis=1).rolling(20, min_periods=10).mean()
        share = industry_20.div(market_20, axis=0)
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            ind = _get_industry(sym)
            if not ind or ind not in share.columns:
                continue
            cols[sym] = share[ind]
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── sector_relative_strength_20 ───────────────────────────────────


@FactorRegistry.register(
    "sector_relative_strength_20", aliases=["板块相对强度20", "srs_20"]
)
class SectorRelativeStrength20Factor(FactorBase):
    """所属行业 20 日收益在所有申万一级行业中的截面 rank 分位。"""

    name = "sector_relative_strength_20"
    category = "portfolio_theme"
    description = "所属行业 20 日收益在 28 个申万一级行业中的 rank 分位"
    detail = (
        "数据来源：get_industry_daily(close) + get_industry_classification\n"
        "构造/计算方法：\n"
        "1. 对每个交易日 t 收集 28 个行业的 20 日收益 matrix\n"
        "2. 截面 rank pct：srs = rank(industry_ret_20) / N_industries\n"
        "3. 个股取所属行业的 srs\n"
        "经济含义：行业相对强度 = 该股所在行业当下是不是热点。短线题材子维度"
        "的“板块动量”分量。\n"
        "符号处理：取值 [0, 1]，1 代表所在行业最强。\n"
        "缺失：行业映射缺失 / 行业指数数据不足时返回空 Series。\n"
        "使用场景/局限：与 theme_persistence 一起识别「强势 + 资金扎堆」的最热板块；"
        "与 industry_relative_momentum_20 区别是：本因子不减去个股自身动量，"
        "纯看行业层面。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        industry = _get_industry(symbol)
        if not industry:
            return pd.Series(dtype=float)
        return self._srs_series(industry, 20, end_date)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        ret_mat = self._industry_return_matrix(20, end_date)
        if ret_mat is None or ret_mat.empty:
            return pd.DataFrame()
        rank_mat = ret_mat.rank(axis=1, pct=True)
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            ind = _get_industry(sym)
            if not ind or ind not in rank_mat.columns:
                continue
            cols[sym] = rank_mat[ind]
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df

    @staticmethod
    def _srs_series(industry: str, lookback: int, end_date: str | None) -> pd.Series:
        ret_mat = SectorRelativeStrength20Factor._industry_return_matrix(
            lookback, end_date
        )
        if ret_mat is None or ret_mat.empty or industry not in ret_mat.columns:
            return pd.Series(dtype=float)
        rank_mat = ret_mat.rank(axis=1, pct=True)
        return rank_mat[industry]

    @staticmethod
    def _industry_return_matrix(
        lookback: int, end_date: str | None
    ) -> pd.DataFrame | None:
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None or not hasattr(ds, "get_industry_daily"):
            return None
        cols: dict[str, pd.Series] = {}
        for ind in SHENWAN_L1_INDUSTRIES:
            try:
                df = ds.get_industry_daily(ind, end_date=end_date)
            except Exception as exc:
                logger.debug("get_industry_daily %s: %s", ind, exc)
                continue
            if (
                df is None
                or df.empty
                or "close" not in df.columns
                or len(df) < lookback + 1
            ):
                continue
            cols[ind] = df["close"].pct_change(lookback)
        if not cols:
            return None
        return pd.DataFrame(cols).sort_index()


# ── baker_wurgler_sentiment ───────────────────────────────────────


@FactorRegistry.register("baker_wurgler_sentiment", aliases=["散户情绪综合", "bw_sent"])
class BakerWurglerSentimentFactor(FactorBase):
    """Baker-Wurgler 风格综合情绪指数。

    4 个代理变量（按 A 股可得性调整）：
    1. turnover_pct        个股换手率截面分位
    2. new_highs_lows_diff 行业内 20 日新高 - 新低家数占比
    3. limit_up_ratio      行业内近 5 日涨停家数 / 行业家数
    4. industry_concentration 个股所属行业 20 日成交额占比（与 theme_persistence 同源）
    各分项截面 z-score 后等权合成。
    """

    name = "baker_wurgler_sentiment"
    category = "portfolio_theme"
    description = "换手率分位 + 新高新低差 + 涨停占比 + 行业成交集中度，z-score 等权"
    detail = (
        "数据来源：get_stock_daily(volume, close, amount) + "
        "get_industry_daily(amount) + get_industry_classification + get_limit_list\n"
        "构造/计算方法：\n"
        "1. turnover_pct: 个股 volume / volume.rolling(20).mean()，截面 rank pct\n"
        "2. new_highs_lows_diff: 行业内 close == close.rolling(20).max() 家数 - "
        "close == close.rolling(20).min() 家数，再 / 行业家数\n"
        "3. limit_up_ratio: 行业 symbol 在 get_limit_list 5 日窗口内涨停次数 / 行业家数\n"
        "4. industry_concentration: 同 theme_persistence_20\n"
        "5. 各分项截面 z-score 后等权合成（缺失分项降权）\n"
        "经济含义：Baker-Wurgler(2006) 论文证明散户情绪对横截面收益有显著反向预测力。"
        "A 股市场无法获得封闭式基金折价和 IPO 数等原始变量，这里用 4 个代理变量"
        "近似。\n"
        "符号处理：z-score 化后均值 0、std 1；高值代表散户情绪高胀。\n"
        "缺失：行业映射缺失 / 行业成交额数据缺失时返回空 Series。\n"
        "使用场景/局限：短线题材子维度的综合情绪分量，建议配合 OFI/PIN 一起使用。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        industry = _get_industry(symbol)
        if not industry:
            return pd.Series(dtype=float)
        return self._bw_score(symbol, industry, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.DataFrame()

        # 1) turnover_pct
        from analysis_v2.factors.api.core import FactorAPI  # noqa: PLC0415

        api = FactorAPI()
        count = kwargs.get("count") or 252
        try:
            turnover_res = api.get_factors(
                securities=list(symbols),
                factors=["turnover_ratio"],
                end_date=end_date,
                count=count,
            )
        except Exception as exc:
            logger.debug("bw turnover fetch: %s", exc)
            return pd.DataFrame()
        if (
            not hasattr(turnover_res, "data")
            or "turnover_ratio" not in turnover_res.data
        ):
            return pd.DataFrame()
        turnover_pct = turnover_res.data["turnover_ratio"].rank(axis=1, pct=True)

        # 2) industry_concentration
        amt_panel = _industry_amount_panel(end_date)
        if amt_panel is None or amt_panel.empty:
            return pd.DataFrame()
        industry_20 = amt_panel.rolling(20, min_periods=10).mean()
        market_20 = amt_panel.sum(axis=1).rolling(20, min_periods=10).mean()
        conc = industry_20.div(market_20, axis=0)

        # 3) new_highs_lows_diff
        nh_nl = self._industry_nh_nl(end_date, count)

        # 4) limit_up_ratio
        lu_ratio = self._limit_up_ratio(end_date, count)

        # 按 symbol 所属行业 z-score 后等权合成
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            ind = _get_industry(sym)
            if not ind:
                continue
            parts: list[pd.Series] = []
            if sym in turnover_pct.columns:
                parts.append(turnover_pct[sym])
            if ind in conc.columns:
                parts.append(conc[ind])
            if ind in nh_nl.columns:
                parts.append(nh_nl[ind])
            if ind in lu_ratio.columns:
                parts.append(lu_ratio[ind])
            if not parts:
                continue
            df = pd.concat(parts, axis=1)
            df.columns = range(df.shape[1])
            z = (df - df.mean(axis=0)) / (df.std(axis=0) + 1e-12)
            cols[sym] = z.mean(axis=1)

        if not cols:
            return pd.DataFrame()
        out = pd.DataFrame(cols)
        if start_date:
            out = out.loc[out.index >= pd.Timestamp(start_date)]
        return out

    @staticmethod
    def _bw_score(
        symbol: str, industry: str, end_date: str | None, **kwargs: object
    ) -> pd.Series:
        # 单 symbol 路径：复用 batch 的 4 个分项拼接
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.Series(dtype=float)
        count = kwargs.get("count") or 252
        stock_df = ds.get_stock_daily(
            symbol, end_date=end_date, count=max(count, 60), adjust="qfq"
        )
        if stock_df is None or stock_df.empty:
            return pd.Series(dtype=float)
        turnover = (
            stock_df["volume"] / stock_df["volume"].rolling(20, min_periods=10).mean()
        )
        turnover_pct = turnover.rank(pct=True)

        amt_panel = _industry_amount_panel(end_date)
        if amt_panel is None or industry not in amt_panel.columns:
            return pd.Series(dtype=float)
        industry_20 = amt_panel[industry].rolling(20, min_periods=10).mean()
        market_20 = amt_panel.sum(axis=1).rolling(20, min_periods=10).mean()
        conc = safe_divide(industry_20, market_20)

        nh_nl_panel = BakerWurglerSentimentFactor._industry_nh_nl(end_date, count)
        nh_nl = (
            nh_nl_panel[industry]
            if industry in nh_nl_panel.columns
            else pd.Series(np.nan, index=stock_df.index)
        )

        lu_panel = BakerWurglerSentimentFactor._limit_up_ratio(end_date, count)
        lu = (
            lu_panel[industry]
            if industry in lu_panel.columns
            else pd.Series(np.nan, index=stock_df.index)
        )

        parts = pd.concat(
            [
                turnover_pct.rename("t"),
                conc.reindex(stock_df.index, method="ffill").rename("c"),
                nh_nl.reindex(stock_df.index, method="ffill").rename("n"),
                lu.reindex(stock_df.index, method="ffill").rename("l"),
            ],
            axis=1,
        )
        z = (parts - parts.mean()) / (parts.std() + 1e-12)
        return z.mean(axis=1).dropna()

    @staticmethod
    def _industry_nh_nl(end_date: str | None, count: int) -> pd.DataFrame:
        """行业内 20 日新高家数占比 - 新低家数占比（按行业聚合）。"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.DataFrame()
        sym_to_ind = _industry_classification_map()
        if not sym_to_ind:
            return pd.DataFrame()
        # 抽样避免一次性拉全市场，按行业聚合的话需要 1 次全市场 close
        try:
            symbols = list(sym_to_ind.keys())[:3000]  # 上限保护
            closes: dict[str, pd.Series] = {}
            for sym in symbols:
                df = ds.get_stock_daily(
                    sym, end_date=end_date, count=max(count, 60), adjust="qfq"
                )
                if df is None or df.empty or "close" not in df.columns:
                    continue
                closes[sym] = df["close"]
            if not closes:
                return pd.DataFrame()
            close_df = pd.DataFrame(closes).sort_index()
            hh = close_df.rolling(20, min_periods=10).max()
            ll = close_df.rolling(20, min_periods=10).min()
            nh_mask = close_df >= hh
            nl_mask = close_df <= ll
            ind_map = pd.Series(sym_to_ind)
            # 按行业聚合
            nh_by_ind = nh_mask.groupby(ind_map, axis=1).sum()
            nl_by_ind = nl_mask.groupby(ind_map, axis=1).sum()
            cnt_by_ind = close_df.groupby(ind_map, axis=1).count()
            nh_pct = nh_by_ind.div(cnt_by_ind.replace(0, np.nan))
            nl_pct = nl_by_ind.div(cnt_by_ind.replace(0, np.nan))
            return (nh_pct - nl_pct).sort_index()
        except Exception as exc:
            logger.debug("_industry_nh_nl: %s", exc)
            return pd.DataFrame()

    @staticmethod
    def _limit_up_ratio(end_date: str | None, count: int) -> pd.DataFrame:
        """行业近 5 日涨停次数 / 行业家数（占位：用 get_limit_list 扫一遍）。"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None or not hasattr(ds, "get_limit_list"):
            return pd.DataFrame()
        sym_to_ind = _industry_classification_map()
        if not sym_to_ind:
            return pd.DataFrame()
        try:
            ratios: dict[str, pd.Series] = {}
            for sym in list(sym_to_ind.keys())[:2000]:
                try:
                    df = ds.get_limit_list(sym, end_date=end_date)
                except Exception:
                    continue
                if df is None or df.empty:
                    continue
                ind = sym_to_ind.get(sym)
                if not ind:
                    continue
                # limit_list 的 "limit" 列或 "is_limit_up" 列 0/1
                col = next(
                    (
                        c
                        for c in ("is_limit_up", "limit_up", "upper_limit")
                        if c in df.columns
                    ),
                    None,
                )
                if not col:
                    continue
                series = df[col].astype(int).resample("5B").sum()
                ratios.setdefault(ind, series)
            if not ratios:
                return pd.DataFrame()
            # 每个行业 -> 5 日滚动涨停次数 / 行业家数
            ind_size = pd.Series(sym_to_ind).value_counts().to_dict()
            out: dict[str, pd.Series] = {}
            for ind, s in ratios.items():
                denom = max(ind_size.get(ind, 1), 1)
                out[ind] = s / denom
            return pd.DataFrame(out).sort_index()
        except Exception as exc:
            logger.debug("_limit_up_ratio: %s", exc)
            return pd.DataFrame()
