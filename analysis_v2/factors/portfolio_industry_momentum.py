"""进攻 alpha — 行业动量因子（3 个）

子因子列表:
- industry_relative_momentum_20   个股 20 日收益 - 所属行业 20 日收益
- industry_relative_momentum_60   同上，60 日窗口
- industry_rotation_score         个股所属行业 20 日收益在 31 个申万一级行业中的分位数

数据来源约定:
- get_industry_classification(symbols) -> [symbol, industry, industry_code]
- get_industry_daily(industry, start, end) -> [open, high, low, close, volume, amount]
- get_stock_daily(symbol) -> [close]（用于个股动量）
- SHENWAN_L1_INDUSTRIES: 28 个申万一级行业中文名（industry.py 导出）

实现要点:
- 个股 / 行业对齐按交易日索引交集裁剪
- 行业 20 日收益在所有行业中按截面 rank 取分位（0~1）
- compute_batch 退化为单股循环，因为行业映射是 per-symbol 查询
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .industry import SHENWAN_L1_INDUSTRIES, normalize_industry_name

logger = logging.getLogger(__name__)

__all__ = [
    "IndustryRelativeMomentum20Factor",
    "IndustryRelativeMomentum60Factor",
    "IndustryRotationScoreFactor",
]


# ── 共享缓存 ───────────────────────────────────────────────────────


@lru_cache(maxsize=4)
def _industry_classification_map(level: str = "sw_l1") -> dict[str, str]:
    """所有 A 股的 symbol -> 申万一级行业中文名（带 LRU 缓存）。"""
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is None or not hasattr(ds, "get_industry_classification"):
        return {}
    try:
        # 退而求其次：仅基于 get_industry_list 和外部列表拿不到逐股映射
        # 这里只回退到空 dict，调用方需处理
        all_syms = []
        if hasattr(ds, "list_symbols"):
            try:
                all_syms = ds.list_symbols() or []
            except Exception:
                all_syms = []
        if not all_syms:
            return {}
        df = ds.get_industry_classification(all_syms, level=level)  # type: ignore[arg-type]
        if df is None or df.empty:
            return {}
        if "industry" not in df.columns:
            return {}
        col = "symbol" if "symbol" in df.columns else df.columns[0]
        return {
            str(row[col]): normalize_industry_name(str(row["industry"]))
            for _, row in df.iterrows()
        }
    except Exception as exc:  # noqa: BLE001
        logger.debug("_industry_classification_map failed: %s", exc)
        return {}


def _get_industry_for_symbol(symbol: str) -> str:
    """单只股票的行业映射（优先用共享 cache，回退到单股 API）。"""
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
        col = "symbol" if "symbol" in df.columns else df.columns[0]
        return normalize_industry_name(str(df.iloc[0]["industry"]))
    except Exception as exc:  # noqa: BLE001
        logger.debug("_get_industry_for_symbol %s: %s", symbol, exc)
        return ""


def _industry_return(industry: str, lookback: int, end_date: str | None) -> pd.Series | None:
    """取行业 N 日收益（按 close pct_change(N)），返回日级序列。"""
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    if ds is None or not hasattr(ds, "get_industry_daily"):
        return None
    try:
        df = ds.get_industry_daily(industry, end_date=end_date)
    except Exception as exc:  # noqa: BLE001
        logger.debug("get_industry_daily %s: %s", industry, exc)
        return None
    if df is None or df.empty or "close" not in df.columns or len(df) < lookback + 1:
        return None
    return df["close"].pct_change(lookback)


# ── industry_relative_momentum_20 ─────────────────────────────────


@FactorRegistry.register(
    "industry_relative_momentum_20", aliases=["行业相对动量20", "irm_20"]
)
class IndustryRelativeMomentum20Factor(FactorBase):
    """个股 20 日动量 - 所属行业 20 日动量。"""

    name = "industry_relative_momentum_20"
    category = "portfolio_industry_momentum"
    description = "个股 20 日收益 - 所属行业 20 日收益"
    detail = (
        "数据来源：get_stock_daily(close) + get_industry_classification + "
        "get_industry_daily(close)\n"
        "构造/计算方法：\n"
        "1. 个股 N 日收益：close.pct_change(N)\n"
        "2. 所属行业 N 日收益：行业指数 close.pct_change(N)\n"
        "3. relative = 个股收益 - 行业收益（按日期对齐取交集）\n"
        "经济含义：超额行业表现的个股动量。去除行业 beta 后能更纯粹地识别个股的"
        "相对强度，常作为「强者恒强」逻辑的截面因子。\n"
        "符号处理：正值代表跑赢行业；负值代表跑输行业。\n"
        "缺失：行业映射缺失 / 行业指数数据不足时返回空 Series。\n"
        "使用场景/局限：进攻 alpha 子维度的核心因子；和 raw 动量相比更稳健，"
        "但需注意申万一级行业在样本期内分类调整可能造成跳变。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        return self._compute_relative(symbol, 20, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self._compute_relative(sym, 20, end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:  # noqa: BLE001
                logger.debug("industry_relative_momentum_20 %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df

    @staticmethod
    def _compute_relative(
        symbol: str, lookback: int, end_date: str | None, **kwargs: object
    ) -> pd.Series:
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return pd.Series(dtype=float)
        count = kwargs.get("count") or max(lookback * 3, 252)
        stock_df = ds.get_stock_daily(symbol, end_date=end_date, count=count, adjust="qfq")
        if stock_df is None or stock_df.empty or "close" not in stock_df.columns:
            return pd.Series(dtype=float)

        industry = _get_industry_for_symbol(symbol)
        if not industry:
            return pd.Series(dtype=float)
        ind_ret = _industry_return(industry, lookback, end_date)
        if ind_ret is None or ind_ret.empty:
            return pd.Series(dtype=float)

        stock_ret = stock_df["close"].pct_change(lookback)
        common_idx = stock_ret.index.intersection(ind_ret.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)
        result = stock_ret.loc[common_idx] - ind_ret.loc[common_idx]
        result = result.replace([np.inf, -np.inf], np.nan).dropna()
        return result


# ── industry_relative_momentum_60 ─────────────────────────────────


@FactorRegistry.register(
    "industry_relative_momentum_60", aliases=["行业相对动量60", "irm_60"]
)
class IndustryRelativeMomentum60Factor(IndustryRelativeMomentum20Factor):
    """个股 60 日动量 - 所属行业 60 日动量。"""

    name = "industry_relative_momentum_60"
    category = "portfolio_industry_momentum"
    description = "个股 60 日收益 - 所属行业 60 日收益"
    detail = (
        "数据来源：get_stock_daily(close) + get_industry_classification + "
        "get_industry_daily(close)\n"
        "构造/计算方法：与 industry_relative_momentum_20 一致，窗口改为 60 日。\n"
        "经济含义：60 日窗口反映中期（季度）相对强度，趋势更稳健但反应更慢，"
        "适合作为进攻 alpha 子维度的稳定器。\n"
        "符号处理/缺失/局限：与 irm_20 相同。"
    )
    min_history = 90

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        return self._compute_relative(symbol, 60, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self._compute_relative(sym, 60, end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:  # noqa: BLE001
                logger.debug("industry_relative_momentum_60 %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── industry_rotation_score ───────────────────────────────────────


@FactorRegistry.register(
    "industry_rotation_score", aliases=["行业轮动分位", "irs"]
)
class IndustryRotationScoreFactor(FactorBase):
    """个股所属行业 20 日收益在 31 个申万一级行业中的截面分位数。"""

    name = "industry_rotation_score"
    category = "portfolio_industry_momentum"
    description = "所属行业 20 日收益在申万一级行业中的 rank 分位"
    detail = (
        "数据来源：get_industry_classification + get_industry_daily(close) × N 行业\n"
        "构造/计算方法：\n"
        "1. 对每个交易日 t 收集全部行业的 20 日收益 ret_industry_t\n"
        "2. 截面 rank：irscore = rank(ret_industry_t) / N_industries\n"
        "3. 个股取所属行业的 irscore 作为该日因子值\n"
        "经济含义：衡量「资金是否在流向该股所属行业」。当个股所在行业是当下热点时，"
        "即使个股本身表现一般，也容易获得板块动量 β。\n"
        "符号处理：取值 [0, 1]，1 表示所在行业是当下最热。\n"
        "缺失：行业映射缺失时返回空 Series；行业指数数据缺失的日期 NaN。\n"
        "使用场景/局限：进攻 alpha 子维度的辅助因子；与 irm_20 互补，"
        "irm_20 看个股超额，irs 看行业超额。"
    )
    min_history = 60

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        industry = _get_industry_for_symbol(symbol)
        if not industry:
            return pd.Series(dtype=float)
        return self._rotation_series(industry, 20, end_date)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        # 一次取出所有行业的 20 日收益矩阵，再按 symbol 所属行业做映射
        ret_mat = self._industry_return_matrix(20, end_date)
        if ret_mat is None or ret_mat.empty:
            return pd.DataFrame()
        # 行业名归一化（数据源返回的列名可能是申万中文名或同花顺/证监会名）
        rank_mat = ret_mat.rank(axis=1, pct=True)
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            ind = _get_industry_for_symbol(sym)
            if not ind or ind not in rank_mat.columns:
                continue
            cols[sym] = rank_mat[ind].rename(sym)
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df

    @staticmethod
    def _rotation_series(industry: str, lookback: int, end_date: str | None) -> pd.Series:
        mat = IndustryRotationScoreFactor._industry_return_matrix(lookback, end_date)
        if mat is None or mat.empty or industry not in mat.columns:
            return pd.Series(dtype=float)
        rank_mat = mat.rank(axis=1, pct=True)
        return rank_mat[industry]

    @staticmethod
    def _industry_return_matrix(lookback: int, end_date: str | None) -> pd.DataFrame | None:
        """所有申万一级行业的 N 日收益矩阵（行业 × 日期 → 转置为日期 × 行业）。"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None or not hasattr(ds, "get_industry_daily"):
            return None
        cols: dict[str, pd.Series] = {}
        for ind in SHENWAN_L1_INDUSTRIES:
            try:
                df = ds.get_industry_daily(ind, end_date=end_date)
            except Exception as exc:  # noqa: BLE001
                logger.debug("get_industry_daily %s: %s", ind, exc)
                continue
            if df is None or df.empty or "close" not in df.columns or len(df) < lookback + 1:
                continue
            cols[ind] = df["close"].pct_change(lookback)
        if not cols:
            return None
        mat = pd.DataFrame(cols).sort_index()
        # 归一化列名：数据源可能返回中文名，但 SHENWAN_L1_INDUSTRIES 的 key 已是中文
        return mat
