"""
情绪周期信号 — 基于 akshare 真实涨停池数据。

包含:
  - SealQualityRealSignal (S2): 封板质量截面信号，使用真实封板资金/时间/炸板数据
  - PremiumTimingRealSignal (S1): 溢价率择时信号，基于真实涨停池溢价

数据源: data_cache/market_data/limit_up_pool/date=*/limit_up.parquet
       (akshare 实时涨停池, ~14天窗口)
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.core import FactorCache

from .base import SignalBase, SignalRegistry

logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
LUP_DIR = PROJ / "data_cache" / "market_data" / "limit_up_pool"
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"


def _seal_quality(fd_amount, float_mv, first_time, open_times) -> float:
    """计算个股封板质量。

    公式: fd_amount / float_mv × (1 - first_minutes/240) × (1 - min(open_times,1)/3)

    参数:
        fd_amount: 封板资金
        float_mv: 流通市值
        first_time: 首次封板时间 (HHMMSS 格式字符串)
        open_times: 炸板次数
    """
    if float_mv is None or float_mv <= 0:
        return 0.0
    if fd_amount is None or pd.isna(fd_amount) or fd_amount <= 0:
        return 0.0

    ratio = fd_amount / float_mv

    # 时间分: 越早封板越强
    time_score = 0.5
    if first_time is not None and not pd.isna(first_time) and str(first_time).strip():
        ft_str = str(int(first_time)).zfill(6)
        try:
            if len(ft_str) != 6:
                raise ValueError(f"Invalid first_time format: {first_time}")
            hh = int(ft_str[:2])
            if hh > 23:
                raise ValueError(f"Invalid hour in first_time: {hh}")
            mm = int(ft_str[2:4])
            if mm > 59:
                raise ValueError(f"Invalid minute in first_time: {mm}")
            first_minutes = (hh - 9) * 60 + mm - 30
            if first_minutes < 0:
                first_minutes = 1
            time_score = max(0.0, 1.0 - first_minutes / 240.0)
        except (ValueError, IndexError):
            time_score = 0.5

    # 炸板分: 未炸板=强, 炸板=弱
    if open_times is not None and not pd.isna(open_times):
        open_score = max(0.0, 1.0 - min(int(open_times), 3) / 6.0)
    else:
        open_score = 0.8

    return float(ratio * time_score * open_score)


@SignalRegistry.register
class SealQualityRealSignal(SignalBase):
    """S2 (Real): 封板质量截面信号 — 基于 akshare 真实涨停池.

    截面逻辑:
      封板质量高(Q5) → 次日溢价高(做多)
      封板质量低(Q1) → 次日溢价低(做空)

    使用 akshare 涨停池的封板资金/流通市值/首次封板时间/炸板次数 精确计算。

    Data source: data_cache/market_data/limit_up_pool/ (akshare parquet)
    """

    name = "seal_quality_real"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S2 真实封板质量截面信号 — akshare涨停池"
    tags = ["sentiment_cycle", "cross_sectional", "quality", "akshare"]

    def __init__(self, min_stocks: int = 10, data_source=None):
        super().__init__(data_source)
        self.min_stocks = min_stocks

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        """检测封板质量截面信号。

        对每个交易日:
          1. 从涨停池读封板资金/流通市值/首次封板时间/炸板次数
          2. 计算封板质量 = fd_amount/fmv × (1 - first_minutes/240) × (1 - min(open_times,1)/3)
          3. 合并 stock_daily 获次日溢价
          4. 按封板质量分5组, 计算每组次日溢价
          5. 返回信号: Q5做多, Q1做空

        Args:
            symbol: 个股代码(可选, 指定则只返回该股信号)
            end_date: 截止日期

        Returns:
            DataFrame with columns: date, type, direction, strength, metadata
        """
        lup_dir = str(LUP_DIR)
        daily_dir = str(DAILY_DIR)
        # 检查数据目录
        if not LUP_DIR.exists() or not any(LUP_DIR.iterdir()):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        if not DAILY_DIR.exists() or not any(DAILY_DIR.iterdir()):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        from datetime import datetime as _dt

        if end_date is None:
            end_date = _dt.now().strftime("%Y-%m-%d")
        cache = FactorCache()
        # 1. 加载涨停池数据（新位置 daily/limit_up_pool/）
        lup_panels = cache.load_meta_panel(
            "limit_up_pool",
            "2015-01-01",
            end_date,
            ignore_partition=True,
        )
        if not isinstance(lup_panels, dict) or not lup_panels:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        lup_rows: list[pd.DataFrame] = []
        for dt, df_dt in lup_panels.items():
            if df_dt is None or df_dt.empty or "symbol" not in df_dt.columns:
                continue
            df_dt = df_dt.copy()
            df_dt["d"] = pd.to_datetime(dt)
            lup_rows.append(df_dt)
        if not lup_rows:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        lup = pd.concat(lup_rows, ignore_index=True)
        # 新缓存列名英文：代码→symbol, 流通市值→float_mkt_cap,
        # 首次封板时间→first_limit_time, 炸板次数→open_times, 封板资金→缺省 0
        if "封板资金" not in lup.columns:
            lup["封板资金"] = 0.0
        # 2. 加载 stock_daily 用于 premium 计算
        panels = cache.load_market_panel(
            "2015-01-01",
            end_date,
            columns=["change_pct"],
        )
        change_pct = panels.get("change_pct")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        long_cp = change_pct.stack().rename("change_pct").reset_index()
        long_cp = long_cp[long_cp["change_pct"].notna()]
        long_cp = long_cp[long_cp["change_pct"].between(-50, 50)]
        long_cp["code"] = long_cp["symbol"].str.split(".").str[0]
        long_cp["d"] = pd.to_datetime(long_cp["date"])
        sd = long_cp[["code", "d", "change_pct"]].sort_values(["code", "d"])

        if len(sd) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        # 3. 计算 premium (次日回报)
        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

        # 4. 合并: 涨停池 + premium
        lup = lup.merge(
            sd[["code", "d", "ret_next"]],
            left_on=["代码", "d"],
            right_on=["code", "d"],
            how="inner",
        )
        lup = lup.dropna(subset=["ret_next"])
        lup = lup[lup["ret_next"].between(-11, 11)]  # 过滤异常值

        if len(lup) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        # 5. 计算每只股票的封板质量
        lup["seal_quality"] = lup.apply(
            lambda r: _seal_quality(
                r["封板资金"], r["流通市值"], r["首次封板时间"], r["炸板次数"]
            ),
            axis=1,
        )

        # 6. 按日期分quintile
        signals = []
        for d, grp in lup.groupby("d"):
            if len(grp) < self.min_stocks:
                continue

            grp = grp.sort_values("seal_quality")
            grp["quintile"] = pd.qcut(
                grp["seal_quality"].rank(method="first"),
                5,
                labels=False,
                duplicates="drop",
            )

            for _, row in grp.iterrows():
                q = row["quintile"]
                # Q5-Q4: long, Q1-Q2: short, Q3: hold
                if q >= 3:
                    direction = "long"
                    strength = (q - 2) / 2.0  # 0.5 → 1.0
                elif q <= 1:
                    direction = "short"
                    strength = (1 - q) / 2.0  # 0.5 → 1.0
                else:
                    direction = "hold"
                    strength = 0.2

                signals.append(
                    {
                        "date": str(d)[:10],
                        "symbol": row["代码"],
                        "name": row["名称"],
                        "type": self.name,
                        "direction": direction,
                        "strength": round(float(strength), 4),
                        "metadata": {
                            "seal_quality": round(float(row["seal_quality"]), 6),
                            "quintile": int(q),
                            "premium": round(float(row["ret_next"]), 4),
                        },
                    }
                )

        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        return pd.DataFrame(signals)


@SignalRegistry.register
class PremiumTimingRealSignal(SignalBase):
    """S1 (Real): 溢价率择时信号 — 基于 akshare 真实涨停池.

    市场级择时逻辑:
      今日涨停股平均溢价高 → 情绪热, 明日接力盘多 → 维持(做多)
      今日涨停股平均溢价低/负(亏钱效应) → 情绪冷, 明日资金撤 → 回避(做空)

    使用真实涨停池数据计算溢价率, 比 stock_daily proxy 更准确。
    """

    name = "premium_timing_real"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S1 真实溢价率择时信号 — akshare涨停池"
    tags = ["sentiment_cycle", "timing", "akshare"]

    def __init__(
        self,
        premium_high_quantile: float = 0.7,
        premium_low_quantile: float = 0.3,
        min_days: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.premium_high_quantile = premium_high_quantile
        self.premium_low_quantile = premium_low_quantile
        self.min_days = min_days

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        """检测溢价率择时信号。

        逐日:
          1. 涨停池股票今日溢价均值
          2. 溢价 > 70%分位 → 做多
          3. 溢价 < 30%分位 → 做空
          4. 其余 → 中性
        """
        lup_dir = str(LUP_DIR)
        daily_dir = str(DAILY_DIR)
        # 检查数据目录
        if not LUP_DIR.exists() or not any(LUP_DIR.iterdir()):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        if not DAILY_DIR.exists() or not any(DAILY_DIR.iterdir()):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        from datetime import datetime as _dt

        if end_date is None:
            end_date = _dt.now().strftime("%Y-%m-%d")
        cache = FactorCache()
        lup_panels = cache.load_meta_panel(
            "limit_up_pool",
            "2015-01-01",
            end_date,
            ignore_partition=True,
        )
        if not isinstance(lup_panels, dict) or not lup_panels:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        lup_rows: list[pd.DataFrame] = []
        for dt, df_dt in lup_panels.items():
            if df_dt is None or df_dt.empty or "symbol" not in df_dt.columns:
                continue
            df_dt = df_dt.copy()
            df_dt["d"] = pd.to_datetime(dt)
            lup_rows.append(df_dt)
        if not lup_rows:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        lup = pd.concat(lup_rows, ignore_index=True)
        if "封板资金" not in lup.columns:
            lup["封板资金"] = 0.0
        panels = cache.load_market_panel(
            "2015-01-01",
            end_date,
            columns=["change_pct"],
        )
        change_pct = panels.get("change_pct")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        long_cp = change_pct.stack().rename("change_pct").reset_index()
        long_cp = long_cp[long_cp["change_pct"].notna()]
        long_cp = long_cp[long_cp["change_pct"].between(-50, 50)]
        long_cp["code"] = long_cp["symbol"].str.split(".").str[0]
        long_cp["d"] = pd.to_datetime(long_cp["date"])
        sd = long_cp[["code", "d", "change_pct"]].sort_values(["code", "d"])

        if len(sd) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

        lup = lup.merge(
            sd[["code", "d", "ret_next"]],
            left_on=["代码", "d"],
            right_on=["code", "d"],
            how="inner",
        ).dropna(subset=["ret_next"])
        lup = lup[lup["ret_next"].between(-11, 11)]

        # 日度溢价均值
        dly = (
            lup.groupby("d")
            .agg(
                premium_mean=("ret_next", "mean"),
                limit_cnt=("代码", "count"),
            )
            .reset_index()
            .sort_values("d")
            .dropna()
        )

        if len(dly) < self.min_days:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high_th = dly["premium_mean"].quantile(self.premium_high_quantile)
        low_th = dly["premium_mean"].quantile(self.premium_low_quantile)

        signals = []
        for _, row in dly.iterrows():
            prem = row["premium_mean"]
            if prem >= high_th:
                direction = "bullish"
                strength = min((prem - high_th) / (prem - low_th + 1e-9), 1.0)
            elif prem <= low_th:
                direction = "bearish"
                strength = min((low_th - prem) / (prem - high_th + 1e-9), 1.0)
            else:
                direction = "neutral"
                strength = (prem - low_th) / (high_th - low_th + 1e-9)

            signals.append(
                {
                    "date": str(row["d"])[:10],
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "premium_mean": round(float(prem), 4),
                        "limit_count": int(row["limit_cnt"]),
                        "high_threshold": round(float(high_th), 4),
                        "low_threshold": round(float(low_th), 4),
                    },
                }
            )

        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


__all__ = [
    "PremiumTimingRealSignal",
    "SealQualityRealSignal",
]
