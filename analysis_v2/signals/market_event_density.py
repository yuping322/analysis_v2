"""
Market Event Density Signal — 基于事件密度的市场择时信号

核心逻辑:
  - 检测全市场/指定池中触发 W 底形态的个股数
  - 聚合为日度事件密度
  - 当密度超过阈值 + 趋势向上时发出看多信号

不是个股信号, 而是市场级择时信号。
Symbol 参数用于指定股票池名称（如 "CSI500"、"HS300"、"CSI1000"）。

用法:
    signal = MarketEventDensitySignal(pool="csi500")
    result = signal.detect("CSI500", end_date="2026-06-30")
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

from ..core.types import DataSourceLike as AbstractDataSource
from ..indicators.pattern_detection import WPatternParams, detect_w_pattern
from .base import SignalBase


class MarketEventDensitySignal(SignalBase):
    """基于 W 底形态事件密度的市场择时信号。

    参数:
        pool: 股票池名称, 可选 "csi500"/"hs300"/"csi1000"/"union"
        consolidation_window: 横盘检测窗口
        range_pct: 横盘幅度阈值
        no_vol_expand: 是否跳过波动率扩张条件
        entry_mode: 入场模式
        wave2_low_tolerance: 二浪容差
        density_threshold: 密度阈值（density_5d >= 此值触发信号）
        trend_filter: 是否要求大盘 10 日涨幅 > 0
        surge_threshold: density_surge 阈值（>= 此值触发加速信号）
        max_lookback: 回溯天数
    """

    name = "market_event_density"
    signal_type = "timing"
    description = "基于 W 底形态事件密度的市场择时信号"
    timeframe: str = "daily"
    tags: ClassVar[list[str]] = ["pattern", "event_density", "timing", "market_level"]
    param_grid: ClassVar[dict[str, list]] = {
        "pool": ["csi500", "hs300", "csi1000", "union"],
        "density_threshold": [12, 16, 20],
        "trend_filter": [True, False],
        "surge_threshold": [0.5, 1.0],
    }

    _POOL_CODES = {
        "csi500": "000905.SH",
        "hs300": "000300.SH",
        "csi1000": "000852.SH",
    }

    def __init__(
        self,
        data_source: AbstractDataSource | None = None,
        pool: str = "csi500",
        consolidation_window: int = 60,
        range_pct: float = 0.20,
        no_vol_expand: bool = True,
        entry_mode: str = "pullback",
        wave2_low_tolerance: float = 0.010,
        min_listing_days: int = 60,
        density_threshold: int = 16,
        trend_filter: bool = True,
        surge_threshold: float = 1.0,
        max_lookback: int = 120,
    ):
        super().__init__(data_source)
        self.pool_name = pool
        self.pool_code = self._POOL_CODES.get(pool, "000905.SH")
        self.density_threshold = density_threshold
        self.trend_filter = trend_filter
        self.surge_threshold = surge_threshold
        self.max_lookback = max_lookback

        self._w_params = WPatternParams(
            consolidation_window=consolidation_window,
            range_pct=range_pct,
            vol_short=5,
            vol_long=60,
            vol_ratio=1.5,
            swing_lookback=10,
            wave1_rebound_min=0.05,
            wave2_low_tolerance=wave2_low_tolerance,
            wave2_to_entry_max=30,
            entry_mode=entry_mode,
            entry_buffer=0.0,
            max_waves=2,
            no_vol_expand=no_vol_expand,
            min_listing_days=min_listing_days,
        )

    def detect(
        self, symbol: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        """计算截至 end_date 的全市场事件密度。

        Args:
            symbol: 被忽略（市场级信号）, 但为兼容 SignalBase 保留
            end_date: 截止日期

        Returns:
            DataFrame 包含日均密度序列, 含 density_5d / density_surge /
            hi_density / hi_surge 等列。如 end_date 有值则只返回当日
            判断结果。
        """
        # --- Resolve pool ---
        pool = self.pool_name
        if symbol and symbol.upper() in ("CSI500", "HS300", "CSI1000", "UNION"):
            pool = symbol.lower()
            self.pool_code = self._POOL_CODES.get(pool, "000905.SH")

        pool_code = self.pool_code
        ds = self.data_source

        try:
            syms = ds.get_index_components(pool_code, end_date or "2026-06-22")
        except Exception:
            syms = ds.get_index_components(pool_code, "2026-06-22")
        syms = [s.lower() for s in syms]

        if not syms:
            return self._empty_result()

        # --- Fetch data ---
        from datetime import timedelta

        dt_end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        start = (dt_end - timedelta(days=self.max_lookback + 120)).strftime("%Y-%m-%d")
        end = end_date or dt_end.strftime("%Y-%m-%d")

        df_dict = ds.get_stock_daily(syms, start_date=start, end_date=end)
        if not isinstance(df_dict, dict):
            return self._empty_result()

        # --- Detect W-pattern per stock ---
        all_sigs = []
        for sym, df in df_dict.items():
            if df is None or df.empty or len(df) < 100:
                continue
            df2 = df.sort_index()
            df2.attrs["symbol"] = sym
            sigs = detect_w_pattern(df2, self._w_params)
            if sigs is not None and not sigs.empty:
                sigs["symbol"] = sym
                all_sigs.append(sigs[["date", "symbol"]])

        if not all_sigs:
            return self._empty_result()

        sigs_all = pd.concat(all_sigs, ignore_index=True)
        sigs_all["date"] = pd.to_datetime(sigs_all["date"])

        # --- Aggregate to daily density ---
        daily = sigs_all.groupby("date").size()
        daily.name = "n_signals"
        daily = daily.to_frame()
        daily["density_5d"] = daily["n_signals"].rolling(5, min_periods=1).sum()
        daily["density_10d"] = daily["n_signals"].rolling(10, min_periods=1).sum()
        daily["density_surge"] = daily["density_5d"].pct_change(5)
        daily["density_surge_10d"] = daily["density_10d"].pct_change(5)

        # --- Add trend context ---
        try:
            idx_df = self._load_index(end_date or "2026-06-30")
            if not idx_df.empty:
                daily = daily.join(
                    idx_df[["ret_10d", "fwd_10d", "fwd_20d"]], how="left"
                )
        except Exception:
            pass

        # --- Compute signal columns ---
        daily["hi_density"] = daily["density_5d"] >= self.density_threshold
        daily["hi_surge"] = daily["density_surge"] >= self.surge_threshold
        if "ret_10d" in daily.columns:
            daily["trend_up"] = daily["ret_10d"] > 0
            daily["signal_long"] = daily["hi_density"] & daily["trend_up"]
            daily["signal_surge"] = daily["hi_surge"] & daily["trend_up"]
        else:
            daily["signal_long"] = daily["hi_density"]
            daily["signal_surge"] = daily["hi_surge"]

        # --- Strength (z-score based) ---
        den5 = daily["density_5d"].replace(0, np.nan)
        if len(den5.dropna()) > 10:
            z = (den5 - den5.mean()) / den5.std()
            daily["strength"] = z.clip(0, 3) / 3.0
        else:
            daily["strength"] = daily["hi_density"].astype(float)

        # --- Format for SignalBase protocol ---
        result = daily[
            [
                "n_signals",
                "density_5d",
                "density_surge",
                "hi_density",
                "hi_surge",
                "signal_long",
                "signal_surge",
                "strength",
            ]
        ].copy()
        result["type"] = "market_event_density"
        result["direction"] = "long"
        result = result.reset_index()  # make date a column, not index
        result = (
            result.rename(columns={"index": "date"})
            if "index" in result.columns
            else result
        )
        # Keep extra columns for rich output; signal protocol uses date/type/direction/strength/metadata
        result["metadata"] = [
            {
                "pool": pool,
                "density_threshold": self.density_threshold,
                "trend_filter": self.trend_filter,
                "surge_threshold": self.surge_threshold,
                "n_signals": int(r["n_signals"]),
                "density_5d": int(r["density_5d"]),
                "density_surge": float(r["density_surge"])
                if not pd.isna(r["density_surge"])
                else 0.0,
                "p90_density": float(
                    daily["density_5d"]
                    .rolling(60, min_periods=30)
                    .quantile(0.90)
                    .iloc[-1]
                )
                if len(daily) > 30
                else 0,
            }
            for _, r in result.iterrows()
        ]

        return result

    def _load_index(self, end_date: str) -> pd.DataFrame:
        """从 parquet 直接加载指数日线。"""
        from datetime import timedelta

        # 通过 FactorCache 加载 index_daily 指数面板
        start = (pd.Timestamp(end_date) - timedelta(days=400)).strftime("%Y-%m-%d")
        panels = FactorCache().load_meta_panel(
            "index_daily",
            start,
            end_date,
            ignore_partition=True,
        )
        if not isinstance(panels, dict):
            return pd.DataFrame()
        rows: list[pd.DataFrame] = []
        for dt, df in panels.items():
            if "index_code" not in df.columns:
                continue
            sub = df[df["index_code"] == "000905.SH"]
            if not sub.empty:
                rows.append(sub.assign(date=pd.to_datetime(dt)))
        if not rows:
            return pd.DataFrame()
        idx = pd.concat(rows, ignore_index=True)
        idx = idx.sort_values("date").set_index("date")
        idx = idx.loc[idx.index <= pd.Timestamp(end_date)].copy()
        close = idx["close"]
        idx["ret_5d"] = close.pct_change(5)
        idx["ret_10d"] = close.pct_change(10)
        for p in [10, 20, 60]:
            idx[f"fwd_{p}d"] = close.pct_change(p).shift(-p)
        return idx

    def compute_factor(
        self, symbol: str | None = None, end_date: str | None = None
    ) -> dict[str, Any]:
        """计算当日因子值（轻量化, 返回 dict）。"""
        df = self.detect(symbol, end_date)
        if df.empty:
            return {
                "date": end_date,
                "pool": self.pool_name,
                "density_5d": 0,
                "hi_density": False,
                "signal_long": False,
            }
        last = df.iloc[-1]
        return {
            "date": str(last.name.date())
            if hasattr(last.name, "date")
            else str(last.name),
            "pool": self.pool_name,
            "n_signals": int(last["n_signals"]),
            "density_5d": int(last["density_5d"]),
            "density_surge": float(last["density_surge"])
            if not pd.isna(last["density_surge"])
            else 0.0,
            "hi_density": bool(last["hi_density"]),
            "hi_surge": bool(last["hi_surge"]),
            "signal_long": bool(last["signal_long"]),
            "signal_surge": bool(last["signal_surge"]),
            "strength": float(last["strength"]),
        }

    def _empty_result(self) -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "n_signals",
                "density_5d",
                "density_surge",
                "hi_density",
                "hi_surge",
                "signal_long",
                "signal_surge",
                "strength",
                "type",
                "direction",
                "metadata",
            ]
        )


__all__ = ["MarketEventDensitySignal"]
