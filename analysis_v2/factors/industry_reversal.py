"""
Industry Reversal 行业反转效应因子

基于聚宽策略《行业反转效应（年化32%/回撤8%）》复现。

核心思想：行业层面的短期反转效应。在过去 1-3 个月内表现最差的行业，
后续往往迎来反弹。因子值为行业近期的负收益，值越大表示反转可能性越高。

Reference:
- silent storm 聚宽社区策略
- 行业反转效应（年化32%，回撤8%）
"""

from __future__ import annotations

import pandas as pd

from ..core import FactorCache
from .base import FactorBase, FactorRegistry
from .industry import normalize_industry_name

logger = __import__("logging").getLogger(__name__)


def _industry_classification_map(level: str = "sw_l1") -> dict[str, str]:
    """Build symbol → industry name mapping from FactorCache.

    Returns {symbol: industry_name} where industry_name is Chinese
    (e.g., "银行I", "医药生物I").
    """
    cache = FactorCache()
    meta = cache.load_meta_panel("industry")
    if meta is None or meta.empty:
        logger.warning("Industry meta not available via FactorCache")
        return {}
    meta = meta.copy()
    meta["symbol"] = meta["symbol"].str.lower()
    # Map l2 code to industry name using SHENWAN_L1_INDUSTRIES lookup
    if "industry_l2" in meta.columns:
        raw_ind = meta["industry_l2"].astype(str)
        meta["industry_name"] = raw_ind.map(
            lambda c: normalize_industry_name(c)
        )
    else:
        meta["industry_name"] = "OTHER"
    return dict(zip(meta["symbol"], meta["industry_name"], strict=True))


class BaseIndustryReversalFactor(FactorBase):
    """行业反转效应基类。

    核心逻辑：
    1. 获取个股所属行业的日收益率
    2. 计算行业过去 N 日的累计收益
    3. 对行业进行截面排序（收益越低 = 反转越强）
    4. 将行业反转得分分配给个股
    """

    lookback_window: int = 20
    category = "industry_reversal"
    error_policy = "tolerant"
    min_history = 30

    def _get_industry_map(self) -> dict[str, str]:
        ind_map = _industry_classification_map()
        if ind_map:
            return ind_map
        try:
            ind_df = self.data_source.get_industry()
        except Exception:
            return {}
        if ind_df is None or ind_df.empty or "symbol" not in ind_df.columns:
            return {}
        col = next(
            (c for c in ("industry_l1", "industry_l2", "industry") if c in ind_df.columns),
            None,
        )
        if col is None:
            return {}
        syms = ind_df["symbol"].astype(str).str.lower()
        names = ind_df[col].astype(str).map(lambda c: normalize_industry_name(c))
        return dict(zip(syms, names, strict=True))

    def _compute_industry_reversal(
        self, symbol: str, window: int, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """Compute industry reversal signal for a single stock.

        Returns: time series of industry reversal scores for this stock.
        A higher score means the industry has performed worse (better reversal opp).
        """
        # Get stock's daily data
        count = kwargs.get("count", 250)
        fetch_count = max(count + window + 10, 260)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        if "close" not in df.columns:
            return pd.Series(dtype=float)

        dates = (
            pd.to_datetime(df["date"])
            if "date" in df.columns
            else pd.to_datetime(df.index)
        )

        # Get industry classification
        ind_map = self._get_industry_map()
        sym_lower = symbol.lower()
        industry = ind_map.get(sym_lower)
        if industry is None:
            logger.debug("IndustryReversal: no industry for %s", symbol)
            return pd.Series(dtype=float)

        # Get industry index daily data
        try:
            # Compute start_date from count for adequate lookback
            if end_date:
                end = pd.Timestamp(end_date)
            else:
                end = pd.Timestamp.today()
            start = end - pd.Timedelta(
                days=(count + window + 10) * 2
            )  # buffer for non-trading days
            ind_df = self.data_source.get_industry_daily(
                industry, start_date=start.strftime("%Y-%m-%d"), end_date=end_date
            )
        except (AttributeError, TypeError):
            logger.debug("IndustryReversal: get_industry_daily not available")
            return pd.Series(dtype=float)

        if ind_df.empty:
            return pd.Series(dtype=float)

        ind_close = ind_df["close"].astype(float)
        ind_ret = ind_close.pct_change(window)

        # Align dates
        common_dates = dates[dates.isin(ind_ret.index)]
        if len(common_dates) == 0:
            return pd.Series(dtype=float)

        aligned_ind_ret = ind_ret.reindex(common_dates)

        # Reversal signal: negative industry return (the more negative, the higher score)
        # We flip the sign so that a positive score = good reversal opportunity
        reversal = -aligned_ind_ret

        # Trim
        if count is not None and len(reversal) > count:
            reversal = reversal.iloc[-count:]

        return reversal

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return self._compute_industry_reversal(
            symbol, self.lookback_window, end_date=end_date, **kwargs
        )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self._compute_industry_reversal(
                    sym, self.lookback_window, end_date=end_date, **kwargs
                )
                if not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug(
                    "industry_reversal_%dd %s: %s", self.lookback_window, sym, exc
                )
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


@FactorRegistry.register(
    "industry_reversal_20d",
    aliases=["行业反转20日", "ind_rev_20", "INDUSTRY_REVERSAL_20"],
)
class IndustryReversal20dFactor(BaseIndustryReversalFactor):
    """20 日行业反转效应因子。

    个股所属行业过去 20 日收益的负值。
    行业表现越差（收益越负），反转得分越高。
    """

    name = "industry_reversal_20d"
    lookback_window = 20
    description = "20日行业反转效应"
    detail = (
        "数据来源：get_stock_daily(close) + get_industry_daily + "
        "industry classification\n"
        "构造/计算方法：\n"
        "1. 获取个股行业分类（申万一级）\n"
        "2. 获取行业指数 20 日收益\n"
        "3. 因子值 = -行业收益（正数=反转机会）\n"
        "经济含义：短期（月频）行业反转效应。\n"
        "过去一个月最差的行业预期反弹。\n"
        "符号处理：因子值越大（行业跌越惨）= 反转信号越强\n"
        "缺失处理：行业映射缺失或行业指数数据不足时返回空\n"
    )


@FactorRegistry.register(
    "industry_reversal_60d",
    aliases=["行业反转60日", "ind_rev_60", "INDUSTRY_REVERSAL_60"],
)
class IndustryReversal60dFactor(BaseIndustryReversalFactor):
    """60 日行业反转效应因子。

    个股所属行业过去 60 日收益的负值。
    比 20 日版本更关注中期反转，对短期噪音不敏感。
    """

    name = "industry_reversal_60d"
    lookback_window = 60
    description = "60日行业反转效应"
    detail = (
        "数据来源：get_stock_daily(close) + get_industry_daily + "
        "industry classification\n"
        "构造/计算方法：与 industry_reversal_20d 一致，窗口改为 60 日\n"
        "经济含义：中期（季度）行业反转效应。\n"
        "过去一个季度最差的行业预期中期反弹。\n"
        "符号处理：因子值越大=反转信号越强\n"
        "缺失处理：与 20d 相同，窗口更长需要更多数据\n"
    )
    min_history = 90


__all__ = [
    "IndustryReversal20dFactor",
    "IndustryReversal60dFactor",
]
