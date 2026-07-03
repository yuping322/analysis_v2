"""
事件因子 — 大宗交易、龙虎榜、涨跌停
来自 evaluate_defense_alpha_theme.py add_blocktrade/dragontiger/limitup_factors

依赖:
    data_cache/market_data/daily/{block_trade,dragon_tiger,limit_up_pool,limit_down_pool}/
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR, WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _read_event_parquet(
    subdir: str,
    symbol: str,
    end_date: str | None = None,
    count: int = 250,
    columns: list[str] | None = None,
    agg_col: str | None = None,
    agg_func: str = "sum",
) -> pd.Series | None:
    """从事件 parquet 分区加载单个 symbol 的时序。"""
    from pathlib import Path
    base = Path(FACTOR_CACHE_DIR.parent) / "market_data" / "daily" / subdir
    if not base.exists():
        return None
    dirs = sorted([d for d in base.glob("date=*")])
    if end_date:
        dirs = [d for d in dirs if d.name.split("=")[1] <= end_date]
    dirs = dirs[-count:] if len(dirs) > count else dirs
    if not dirs:
        return None
    rows = []
    sym = symbol.lower().strip()
    for d in dirs:
        date_str = d.name.split("=")[1]
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fpath = d / fn
            if fpath.exists():
                try:
                    cols = columns or ["symbol"]
                    if agg_col and agg_col not in cols:
                        cols = list(cols) + [agg_col] if cols else [agg_col]
                    df = pd.read_parquet(fpath, columns=cols)
                    sub = df[df["symbol"].str.lower().str.strip() == sym]
                    if not sub.empty:
                        if agg_col:
                            val = sub[agg_col].agg(agg_func)
                        else:
                            val = len(sub)
                        rows.append({"date": date_str, "val": float(val)})
                except Exception:
                    pass
                break
    if not rows:
        return None
    result = pd.DataFrame(rows).set_index("date").sort_index()["val"]
    result.index = pd.to_datetime(result.index)
    return result


# ── Block Trade 大宗交易 ─────────────────────────────────────


@FactorRegistry.register("block_premium_rate", aliases=["BLOCK_PREMIUM_RATE"])
class BlockPremiumRateFactor(FactorBase):
    """大宗交易溢价率 — 平均溢价率。"""

    name = "block_premium_rate"
    category = "defense_event"
    description = "大宗交易 — 溢价率"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("block_trade", symbol, end_date, count or 250,
                                 columns=["symbol", "premium_rate"],
                                 agg_col="premium_rate", agg_func="mean")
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("block_trade", symbol, end_date, count or 250,
                                 columns=["symbol", "amount"],
                                 agg_col="amount", agg_func="sum")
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("block_trade", symbol, end_date, count or 250,
                                 columns=["symbol", "volume"],
                                 agg_col="volume", agg_func="sum")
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("block_trade", symbol, end_date, count or 250)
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("dragon_tiger", symbol, end_date, count or 250,
                                 columns=["symbol", "buy_amount"],
                                 agg_col="buy_amount", agg_func="sum")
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("dragon_tiger", symbol, end_date, count or 250,
                                 columns=["symbol", "sell_amount"],
                                 agg_col="sell_amount", agg_func="sum")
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("dragon_tiger", symbol, end_date, count or 250,
                                 columns=["symbol", "net_amount"],
                                 agg_col="net_amount", agg_func="sum")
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("dragon_tiger", symbol, end_date, count or 250)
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("limit_up_pool", symbol, end_date, count or 250)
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        s = _read_event_parquet("limit_down_pool", symbol, end_date, count or 250)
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        from pathlib import Path
        base = Path(FACTOR_CACHE_DIR.parent) / "market_data" / "daily" / "limit_down_pool"
        if not base.exists():
            return pd.Series(dtype=float)
        dirs = sorted([d for d in base.glob("date=*")])
        if end_date:
            dirs = [d for d in dirs if d.name.split("=")[1] <= end_date]
        dirs = dirs[-min((count or 250), len(dirs)):] if dirs else dirs
        rows = []
        sym = symbol.lower().strip()
        for d in dirs:
            date_str = d.name.split("=")[1]
            for fn in ("data.parquet", "part_0000.parquet"):
                fpath = d / fn
                if fpath.exists():
                    try:
                        df = pd.read_parquet(fpath)
                        sub = df[df["symbol"].str.lower().str.strip() == sym]
                        if not sub.empty and "limit_times" in sub.columns:
                            rows.append({"date": date_str, "val": float(sub["limit_times"].max())})
                    except Exception:
                        pass
                    break
        if not rows:
            return pd.Series(dtype=float)
        result = pd.DataFrame(rows).set_index("date").sort_index()["val"]
        result.index = pd.to_datetime(result.index)
        return _trim_result(result, count)


@FactorRegistry.register("limit_up_times", aliases=["LIMIT_UP_TIMES"])
class LimitUpTimesFactor(FactorBase):
    """涨停次数。"""

    name = "limit_up_times"
    category = "defense_event"
    description = "涨停 — 连板次数"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        from pathlib import Path
        base = Path(FACTOR_CACHE_DIR.parent) / "market_data" / "daily" / "limit_up_pool"
        if not base.exists():
            return pd.Series(dtype=float)
        dirs = sorted([d for d in base.glob("date=*")])
        if end_date:
            dirs = [d for d in dirs if d.name.split("=")[1] <= end_date]
        dirs = dirs[-min((count or 250), len(dirs)):] if dirs else dirs
        rows = []
        sym = symbol.lower().strip()
        for d in dirs:
            date_str = d.name.split("=")[1]
            for fn in ("data.parquet", "part_0000.parquet"):
                fpath = d / fn
                if fpath.exists():
                    try:
                        df = pd.read_parquet(fpath)
                        sub = df[df["symbol"].str.lower().str.strip() == sym]
                        if not sub.empty and "limit_times" in sub.columns:
                            rows.append({"date": date_str, "val": float(sub["limit_times"].max())})
                    except Exception:
                        pass
                    break
        if not rows:
            return pd.Series(dtype=float)
        result = pd.DataFrame(rows).set_index("date").sort_index()["val"]
        result.index = pd.to_datetime(result.index)
        return _trim_result(result, count)


@FactorRegistry.register("limit_up_20d_count", aliases=["LIMIT_UP_20D_COUNT"])
class LimitUp20dCountFactor(FactorBase):
    """20天累计涨停次数。"""

    name = "limit_up_20d_count"
    category = "defense_event"
    description = "涨停 — 20日累计涨停次数"
    min_history = 40

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        flag = LimitUpFlagFactor(name="limit_up_flag", data_source=self.data_source).compute(
            symbol, end_date=end_date, count=count
        )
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

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        flag = LimitDownFlagFactor(name="limit_down_flag", data_source=self.data_source).compute(
            symbol, end_date=end_date, count=count
        )
        if flag.empty:
            return pd.Series(dtype=float)
        result = flag.rolling(20, min_periods=5).sum()
        return _trim_result(result, count)


