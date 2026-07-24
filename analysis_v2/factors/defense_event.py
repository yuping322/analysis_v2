"""
事件因子 — 大宗交易、龙虎榜、涨跌停、融资融券
来自 evaluate_defense_alpha_theme.py add_blocktrade/dragontiger/limitup_factors

<<<<<<< Updated upstream
数据源：
  * 11 类事件表（block_trade / dragon_tiger / limit_*_pool …）→ analysis_v2.data.event_live.fetch_event()
  * 融资融券 (margin_trading) → FactorCache.load_meta_panel()（非事件表，走稳定数据层）

AGENTS.md "事件驱动数据按需实时拉" 规范：事件表全部 fetch_event() 实时拉取。
=======
使用 load_event_panel 统一访问缓存（替代直接 pd.read_parquet）
>>>>>>> Stashed changes
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

<<<<<<< Updated upstream
from ..core.utils import trim_result as _trim_result
from ..data.event_live import fetch as _fetch_event
=======
from analysis_v2.core.utils import trim_result as _trim_result
from analysis_v2.data.event_live import load_event_panel

>>>>>>> Stashed changes
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _build_event_panel(
    subdir: str,
    end_date: str | None = None,
    count: int = 250,
    agg_col: str | None = None,
    agg_func: str = "sum",
    write_cache: bool = False,
) -> pd.DataFrame | None:
    """逐日 fetch_event() 构建 date×symbol 面板（事件驱动统一入口）。"""
    if end_date is None:
        end_dt = pd.Timestamp.today()
    else:
        end_dt = pd.Timestamp(end_date)
    start_dt = end_dt - pd.Timedelta(days=int(count * 2) + 60)
    start_date = start_dt.strftime("%Y-%m-%d")
    end_date_str = end_dt.strftime("%Y-%m-%d")

    target_col = agg_col or "symbol"
    rows: list[pd.DataFrame] = []
    for dt in pd.date_range(start_date, end_date_str, freq="B"):
        ds = dt.strftime("%Y-%m-%d")
        try:
            df = _fetch_event(subdir, date=ds, write_cache=write_cache)
        except Exception as e:
            logger.debug("_fetch_event(%s, %s) failed: %s", subdir, ds, e)
            continue
        if df is None or df.empty:
            continue
        if target_col not in df.columns or "symbol" not in df.columns:
            continue
        sub = df[["symbol", target_col]].copy()
        if agg_col is None:
            sub = sub.assign(_v=1).groupby("symbol", as_index=False)["_v"].sum()
            sub = sub.rename(columns={"_v": target_col})
        else:
            sub = sub.groupby("symbol", as_index=False)[target_col].agg(agg_func)
        sub["date"] = ds
        rows.append(sub)
    if not rows:
        return None
    all_df = pd.concat(rows, ignore_index=True)
    all_df["symbol"] = all_df["symbol"].str.lower().str.strip()
    panel = all_df.pivot_table(
        index="date",
        columns="symbol",
        values=target_col,
        aggfunc=agg_func,
    ).sort_index()
    panel = panel.astype(float)
    panel.index = pd.to_datetime(panel.index)
    return panel


def _fetch_event_series(
    subdir: str,
    symbol: str,
    end_date: str | None = None,
    count: int = 250,
    columns: list[str] | None = None,  # noqa: ARG001 - 兼容旧调用
    agg_col: str | None = None,
    agg_func: str = "sum",
) -> pd.Series | None:
<<<<<<< Updated upstream
    """单 symbol 时序：经 _build_event_panel → fetch_event() 拉取后切片。"""
    panel = _build_event_panel(
        subdir,
        end_date=end_date,
        count=count,
        agg_col=agg_col,
        agg_func=agg_func,
    )
    if panel is None or panel.empty:
        return None
    sym = symbol.lower().strip()
    if sym not in panel.columns:
        return None
    result = panel[sym].dropna()
    if count and len(result) > count:
        result = result.iloc[-count:]
    return result
=======
    """通过 load_event_panel 加载单个 symbol 的事件时序。"""
    all_columns = list(columns) if columns else []
    if agg_col and agg_col not in all_columns:
        all_columns.append(agg_col)
    cols_for_panel = all_columns or None

    panel = load_event_panel(
        subdir, start_date=None, end_date=end_date, columns=cols_for_panel
    )
    if panel is None or panel.empty:
        return None

    dates = sorted(panel["date"].unique())
    if len(dates) > count:
        panel = panel[panel["date"] >= dates[-count]]

    sym = symbol.lower().strip()
    sub = panel[panel["symbol"] == sym]
    if sub.empty:
        return None

    if agg_col:
        grp = sub.groupby("date")[agg_col].agg(agg_func)
    else:
        grp = sub.groupby("date").size().astype(float)

    return _trim_result(grp.sort_index(), count)
>>>>>>> Stashed changes


# ── Block Trade 大宗交易 ─────────────────────────────────────


@FactorRegistry.register("block_premium_rate", aliases=["BLOCK_PREMIUM_RATE"])
class BlockPremiumRateFactor(FactorBase):
    """大宗交易溢价率 — 平均溢价率。"""

    name = "block_premium_rate"
    category = "defense_event"
    description = "大宗交易 — 溢价率"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "block_trade",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "premium_rate"],
            agg_col="premium_rate",
            agg_func="mean",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


@FactorRegistry.register("block_amount", aliases=["BLOCK_AMOUNT"])
class BlockAmountFactor(FactorBase):
    """大宗交易成交额。"""

    name = "block_amount"
    category = "defense_event"
    description = "大宗交易 — 成交额"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "block_trade",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "amount"],
            agg_col="amount",
            agg_func="sum",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


@FactorRegistry.register("block_volume", aliases=["BLOCK_VOLUME"])
class BlockVolumeFactor(FactorBase):
    """大宗交易成交量。"""

    name = "block_volume"
    category = "defense_event"
    description = "大宗交易 — 成交量"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "block_trade",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "volume"],
            agg_col="volume",
            agg_func="sum",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


@FactorRegistry.register("block_count", aliases=["BLOCK_COUNT"])
class BlockCountFactor(FactorBase):
    """大宗交易笔数。"""

    name = "block_count"
    category = "defense_event"
    description = "大宗交易 — 笔数"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        s = _fetch_event_series("block_trade", symbol, end_date, count or 250)
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


# ── Dragon Tiger 龙虎榜 ──────────────────────────────────────


@FactorRegistry.register("dt_buy_amount", aliases=["DT_BUY_AMOUNT"])
class DtBuyAmountFactor(FactorBase):
    """龙虎榜买入额。"""

    name = "dt_buy_amount"
    category = "defense_event"
    description = "龙虎榜 — 买入额"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "buy_amount"],
            agg_col="buy_amount",
            agg_func="sum",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


@FactorRegistry.register("dt_sell_amount", aliases=["DT_SELL_AMOUNT"])
class DtSellAmountFactor(FactorBase):
    """龙虎榜卖出额。"""

    name = "dt_sell_amount"
    category = "defense_event"
    description = "龙虎榜 — 卖出额"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "sell_amount"],
            agg_col="sell_amount",
            agg_func="sum",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


@FactorRegistry.register("dt_net_amount", aliases=["DT_NET_AMOUNT"])
class DtNetAmountFactor(FactorBase):
    """龙虎榜净额。"""

    name = "dt_net_amount"
    category = "defense_event"
    description = "龙虎榜 — 净额"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "net_amount"],
            agg_col="net_amount",
            agg_func="sum",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


@FactorRegistry.register("dt_appearances", aliases=["DT_APPEARANCES"])
class DtAppearancesFactor(FactorBase):
    """龙虎榜出现次数。"""

    name = "dt_appearances"
    category = "defense_event"
    description = "龙虎榜 — 出现次数"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        s = _fetch_event_series("dragon_tiger", symbol, end_date, count or 250)
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)


# ── Limit Up/Down 涨跌停 ──────────────────────────────────────


@FactorRegistry.register("limit_up_flag", aliases=["LIMIT_UP_FLAG"])
class LimitUpFlagFactor(FactorBase):
    """涨停标记。"""

    name = "limit_up_flag"
    category = "defense_event"
    description = "涨停 — 当日涨停"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        s = _fetch_event_series("limit_up_pool", symbol, end_date, count or 250)
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s.clip(0, 1), count)


@FactorRegistry.register("limit_down_flag", aliases=["LIMIT_DOWN_FLAG"])
class LimitDownFlagFactor(FactorBase):
    """跌停标记。"""

    name = "limit_down_flag"
    category = "defense_event"
    description = "跌停 — 当日跌停"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        s = _fetch_event_series("limit_down_pool", symbol, end_date, count or 250)
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s.clip(0, 1), count)


@FactorRegistry.register("limit_down_times", aliases=["LIMIT_DOWN_TIMES"])
class LimitDownTimesFactor(FactorBase):
    """跌停次数。"""

    name = "limit_down_times"
    category = "defense_event"
    description = "跌停 — 连板次数"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        return _read_event_parquet(
>>>>>>> Stashed changes
            "limit_down_pool",
            symbol,
            end_date,
            count or 250,
<<<<<<< Updated upstream
            columns=["symbol", "limit_times"],
            agg_col="limit_times",
            agg_func="max",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)
=======
            columns=["limit_times"],
            agg_col="limit_times",
            agg_func="max",
        )
>>>>>>> Stashed changes


@FactorRegistry.register("limit_up_times", aliases=["LIMIT_UP_TIMES"])
class LimitUpTimesFactor(FactorBase):
    """涨停次数。"""

    name = "limit_up_times"
    category = "defense_event"
    description = "涨停 — 连板次数"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        return _read_event_parquet(
>>>>>>> Stashed changes
            "limit_up_pool",
            symbol,
            end_date,
            count or 250,
<<<<<<< Updated upstream
            columns=["symbol", "limit_times"],
            agg_col="limit_times",
            agg_func="max",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)
=======
            columns=["limit_times"],
            agg_col="limit_times",
            agg_func="max",
        )
>>>>>>> Stashed changes


@FactorRegistry.register("limit_up_20d_count", aliases=["LIMIT_UP_20D_COUNT"])
class LimitUp20dCountFactor(FactorBase):
    """20天累计涨停次数。"""

    name = "limit_up_20d_count"
    category = "defense_event"
    description = "涨停 — 20日累计涨停次数"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        flag = LimitUpFlagFactor(
            name="limit_up_flag", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if flag.empty:
            return pd.Series(dtype=float)
        result = flag.rolling(20, min_periods=5).sum()
        return _trim_result(result, count)


@FactorRegistry.register("limit_down_20d_count", aliases=["LIMIT_DOWN_20D_COUNT"])
class LimitDown20dCountFactor(FactorBase):
    """20天累计跌停次数。"""

    name = "limit_down_20d_count"
    category = "defense_event"
    description = "跌停 — 20日累计跌停次数"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        flag = LimitDownFlagFactor(
            name="limit_down_flag", data_source=self.data_source
        ).compute(symbol, end_date=end_date, count=count)
        if flag.empty:
            return pd.Series(dtype=float)
        result = flag.rolling(20, min_periods=5).sum()
        return _trim_result(result, count)


# ── Block Trade Composite 大宗交易复合因子 ────────────────────


@FactorRegistry.register("block_volume_ratio", aliases=["BLOCK_VOLUME_RATIO"])
class BlockVolumeRatioFactor(FactorBase):
    """大宗交易成交量占比: block_volume / total_volume.

    匹配 evaluate_defense_alpha_theme.py:
        vol_ratio = panels["block_volume"].fillna(0) / v.replace(0, np.nan)
    """

    name = "block_volume_ratio"
    category = "defense_event"
    description = "大宗交易 — 成交量占日成交量比"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        block_vol = _fetch_event_series(
=======
        block_vol = _read_event_parquet(
>>>>>>> Stashed changes
            "block_trade",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "volume"],
            agg_col="volume",
            agg_func="sum",
        )
        if block_vol is None:
            return pd.Series(dtype=float)
        fetch_count = max((count or 250) + 60, 250)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        total_vol = df["volume"]
        ratio = block_vol / total_vol.reindex(block_vol.index).replace(0, float("nan"))
        return _trim_result(ratio, count)


@FactorRegistry.register("block_signal", aliases=["BLOCK_SIGNAL"])
class BlockSignalFactor(FactorBase):
    """大宗交易综合信号: -premium_rate (仅在有交易的日期).

    匹配 evaluate_defense_alpha_theme.py:
        panels["block_signal"] = (-panels["block_premium_rate"].where(
            panels["block_count"] > 0)).fillna(0)
    注意: 仅在有大宗交易日期的才返回值，无交易的日期返回 NaN。
    """

    name = "block_signal"
    category = "defense_event"
    description = "大宗交易 — 综合信号（折价为正）"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        pr = _fetch_event_series(
=======
        pr = _read_event_parquet(
>>>>>>> Stashed changes
            "block_trade",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "premium_rate"],
            agg_col="premium_rate",
            agg_func="mean",
        )
        if pr is None:
            return pd.Series(dtype=float)
        return _trim_result(-pr, count)


# ── Dragon Tiger Composite 龙虎榜复合因子 ────────────────────


@FactorRegistry.register("dt_buy_sell_ratio", aliases=["DT_BUY_SELL_RATIO"])
class DtBuySellRatioFactor(FactorBase):
    """龙虎榜买卖比: buy_amount / sell_amount.

    匹配 evaluate_defense_alpha_theme.py:
        panels["dt_buy_sell_ratio"] = safe_div(buy, sell.replace(0, np.nan))
    """

    name = "dt_buy_sell_ratio"
    category = "defense_event"
    description = "龙虎榜 — 买入额/卖出额比"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        buy = _fetch_event_series(
=======
        buy = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "buy_amount"],
            agg_col="buy_amount",
            agg_func="sum",
        )
<<<<<<< Updated upstream
        sell = _fetch_event_series(
=======
        sell = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "sell_amount"],
            agg_col="sell_amount",
            agg_func="sum",
        )
        if buy is None or sell is None:
            return pd.Series(dtype=float)
        combined = pd.concat({"buy": buy, "sell": sell}, axis=1)
        ratio = combined["buy"] / combined["sell"].replace(0, float("nan"))
        return _trim_result(ratio, count)


@FactorRegistry.register("dt_strength", aliases=["DT_STRENGTH"])
class DtStrengthFactor(FactorBase):
    """龙虎榜综合强度: net_amount / buy_amount.

    匹配 evaluate_defense_alpha_theme.py:
        panels["dt_strength"] = safe_div(net, buy.replace(0, np.nan))
    """

    name = "dt_strength"
    category = "defense_event"
    description = "龙虎榜 — 净额/买入额比"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        net = _fetch_event_series(
=======
        net = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "net_amount"],
            agg_col="net_amount",
            agg_func="sum",
        )
<<<<<<< Updated upstream
        buy = _fetch_event_series(
=======
        buy = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "buy_amount"],
            agg_col="buy_amount",
            agg_func="sum",
        )
        if net is None or buy is None:
            return pd.Series(dtype=float)
        combined = pd.concat({"net": net, "buy": buy}, axis=1)
        ratio = combined["net"] / combined["buy"].replace(0, float("nan"))
        return _trim_result(ratio, count)


@FactorRegistry.register("dt_appearances_20d", aliases=["DT_APPEARANCES_20D"])
class DtAppearances20dFactor(FactorBase):
    """龙虎榜20日累计出现次数.

    匹配 evaluate_defense_alpha_theme.py:
        panels["dt_appearances_20d"] = panels["dt_appearances"].rolling(20, min_periods=5).sum()
    """

    name = "dt_appearances_20d"
    category = "defense_event"
    description = "龙虎榜 — 20日累计出现次数"
    min_history = 40

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        appearances = _fetch_event_series(
=======
        appearances = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
        )
        if appearances is None:
            return pd.Series(dtype=float)
        result = appearances.rolling(20, min_periods=5).sum()
        return _trim_result(result, count)


# ── Margin Trading (融资融券) ─────────────────────────────────


def _load_margin_panel(
    symbol: str,
    end_date: str | None = None,
    count: int = 250,
) -> pd.DataFrame | None:
<<<<<<< Updated upstream
    """加载单只股票的融资融券时序。

    margin_trading 不属于 AGENTS.md 11 类事件表，按日期分区落本地 parquet。
    走 FactorCache.load_meta_panel 统一入口读取（不走 pd.read_parquet 遍历分区）。
    """
    from ..core.factor_cache import FactorCache

    if end_date is None:
        end_dt = pd.Timestamp.today()
    else:
        end_dt = pd.Timestamp(end_date)
    start_dt = end_dt - pd.Timedelta(days=int(count * 2) + 60)
    start_date = start_dt.strftime("%Y-%m-%d")
    end_date_str = end_dt.strftime("%Y-%m-%d")

    sym = symbol.lower().strip()
    parts = FactorCache().load_meta_panel(
        "margin_trading",
        start_date,
        end_date_str,
        ignore_partition=True,
    )
    if not isinstance(parts, dict) or not parts:
        return None

    rows: list[pd.DataFrame] = []
    for date_str, df in parts.items():
        if df is None or df.empty or "symbol" not in df.columns:
            continue
        sub = df[df["symbol"].str.lower().str.strip() == sym].copy()
        if sub.empty:
            continue
        sub["date"] = date_str
        rows.append(sub)
    if not rows:
        return None
    all_df = pd.concat(rows, ignore_index=True)
    all_df["date"] = pd.to_datetime(all_df["date"])
    result = pd.DataFrame(index=sorted(all_df["date"].unique()))
    if "margin_balance" in all_df.columns:
        s = all_df.groupby("date")["margin_balance"].mean()
        result["margin_balance"] = s.reindex(result.index).astype(float)
    if "margin_buy" in all_df.columns:
        s = all_df.groupby("date")["margin_buy"].sum()
        result["margin_buy"] = s.reindex(result.index).astype(float)
    if "margin_repay" in all_df.columns:
        s = all_df.groupby("date")["margin_repay"].sum()
        result["margin_repay"] = s.reindex(result.index).astype(float)

    if result.empty:
        return None
    return result.astype(float)
=======
    """通过 load_event_panel 加载融资融券数据。"""
    panel = load_event_panel(
        "margin_trading",
        start_date=None,
        end_date=end_date,
        columns=["margin_balance", "margin_buy", "margin_repay"],
    )
    if panel is None or panel.empty:
        return None

    dates = sorted(panel["date"].unique())
    if len(dates) > count:
        panel = panel[panel["date"] >= dates[-count]]

    sym = symbol.lower().strip()
    sub = panel[panel["symbol"] == sym]
    if sub.empty:
        return None

    result = sub.set_index("date")[["margin_balance", "margin_buy", "margin_repay"]]
    return result.sort_index().astype(float)
>>>>>>> Stashed changes


@FactorRegistry.register("mt_balance_chg_1d", aliases=["MT_BALANCE_CHG_1D"])
class MtBalanceChg1dFactor(FactorBase):
    """融资余额日变化率: margin_balance.pct_change().

    数据来源: margin_trading parquet 分区，仅融资标的股。
    数据区间: 2025-05-08 ~ 至今（约 280 个交易日）。
    注意: 数据量较少，IC 不显著（~0.001），需更多数据积累后再下结论。
    """

    name = "mt_balance_chg_1d"
    category = "defense_event"
    description = "融资融券 — 融资余额日变化率"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _load_margin_panel(symbol, end_date, count or 250)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        chg = df["margin_balance"].pct_change().replace([np.inf, -np.inf], np.nan)
        return _trim_result(chg, count)


@FactorRegistry.register("mt_buy_ratio", aliases=["MT_BUY_RATIO"])
class MtBuyRatioFactor(FactorBase):
    """融资买入强度: margin_buy / prev_margin_balance.

    反映融资买入的相对力度，数值高说明当日加杠杆意愿强。
    """

    name = "mt_buy_ratio"
    category = "defense_event"
    description = "融资融券 — 融资买入强度"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _load_margin_panel(symbol, end_date, count or 250)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        ratio = df["margin_buy"] / df["margin_balance"].shift(1).replace(
            0, float("nan")
        )
        ratio = ratio.replace([np.inf, -np.inf], np.nan)
        return _trim_result(ratio, count)


@FactorRegistry.register("mt_net_buy_ratio", aliases=["MT_NET_BUY_RATIO"])
class MtNetBuyRatioFactor(FactorBase):
    """净融资买入率: (margin_buy - margin_repay) / prev_margin_balance.

    正值 = 资金净流入（融资买入 > 偿还），负值 = 资金净流出。
    跨期可比（除以余额归一化）。
    """

    name = "mt_net_buy_ratio"
    category = "defense_event"
    description = "融资融券 — 净融资买入率"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _load_margin_panel(symbol, end_date, count or 250)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        net = (df["margin_buy"] - df["margin_repay"]) / df["margin_balance"].shift(
            1
        ).replace(0, float("nan"))
        net = net.replace([np.inf, -np.inf], np.nan)
        return _trim_result(net, count)


# ── Dragon Tiger Cross-Sectional 龙虎榜截面因子 ──────────────


@FactorRegistry.register("dt_net_amount_rank", aliases=["DT_NET_AMOUNT_RANK"])
class DtNetAmountRankFactor(FactorBase):
    """龙虎榜净额截面分位: 每个交易日对全市场龙虎榜净额做排名。

    rank = (ascending_rank - 1) / (n - 1)，取值 [0, 1]。
    净额最大 = 1.0，净额最小（负值最大）= 0.0。
    未上榜股票 = NaN（不参与截面排名）。

    注意: 绝对值高不代表信号强，截面分位才能跨日可比。
    原始 dt_net_amount 的 IC=+0.0285(1d) 显著，但单边做多 Top20 年化 -38%，
    因上榜股票整体跑输大盘。建议用于多空组合而非纯多头。
    参考: data_cache/temp/research/alt_data_eval_20260709.md（验证报告）
    """

    name = "dt_net_amount_rank"
    category = "defense_event"
    description = "龙虎榜 — 净额截面分位"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
<<<<<<< Updated upstream
        s = _fetch_event_series(
=======
        s = _read_event_parquet(
>>>>>>> Stashed changes
            "dragon_tiger",
            symbol,
            end_date,
            count or 250,
            columns=["symbol", "net_amount"],
            agg_col="net_amount",
            agg_func="sum",
        )
        if s is None:
            return pd.Series(dtype=float)
        return _trim_result(s, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
<<<<<<< Updated upstream
        """批量计算: 通过 _build_event_panel 拉 dragon_tiger 截面 rank。"""
        ed = end_date or start_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        end_dt = pd.Timestamp(ed)
        start_dt = end_dt - pd.Timedelta(days=250 * 2 + 60)
        panel = _build_event_panel(
            "dragon_tiger",
            end_date=end_dt.strftime("%Y-%m-%d"),
            count=250,
            agg_col="net_amount",
            agg_func="sum",
=======
        """批量计算: 全量读 dragon_tiger 分区做截面 rank。"""
        panel = load_event_panel(
            "dragon_tiger",
            start_date=None,
            end_date=end_date,
            columns=["net_amount"],
>>>>>>> Stashed changes
        )
        if panel is None or panel.empty:
            return pd.DataFrame(columns=["date", "symbol", self.name])

<<<<<<< Updated upstream
        # rank [0, 1] cross-sectionally
        ranks = panel.rank(axis=1, method="average")
        normalized = (
            (ranks - 1) / (len(panel.columns) - 1)
            if len(panel.columns) > 1
            else ranks * 0.0
        )

        result = normalized.stack().reset_index()
        result.columns = ["date", "symbol", self.name]
        result["date"] = pd.to_datetime(result["date"])
=======
        records = []
        for dt, grp in panel.groupby("date"):
            aggr = grp.groupby("symbol")["net_amount"].sum()
            if aggr.empty:
                continue
            ranks = aggr.rank(method="average")
            normalized = (
                (ranks - 1) / (len(ranks) - 1) if len(ranks) > 1 else ranks * 0.0
            )
            for sym, val in normalized.items():
                records.append({"date": dt, "symbol": sym, self.name: float(val)})

        if not records:
            return pd.DataFrame(columns=["date", "symbol", self.name])
        result = pd.DataFrame(records)
>>>>>>> Stashed changes
        result = result[result["symbol"].isin(symbols)]
        return result
