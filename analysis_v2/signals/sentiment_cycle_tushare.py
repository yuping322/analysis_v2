"""
情绪周期信号 — Tushare Pro 真实涨停池数据 (603天历史).

包含:
  - TushareSealQualitySignal (S2): 封板质量截面信号，使用 Tushare 封板资金/时间/炸板数据
  - TusharePremiumTimingSignal (S1): 溢价率择时信号，基于 Tushare 涨停池溢价

数据源: FactorCache.load_meta_panel("limit_up_pool_tushare")
       (Tushare Pro 连板历史, 2024-01-02 → 至今，按日期分区)
"""

from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.core import FactorCache

from .base import SignalBase, SignalRegistry

logger = logging.getLogger(__name__)


def _load_limit_up_tushare(end_date: str | None = None) -> pd.DataFrame | None:
    """加载 Tushare 涨停池面板（按日期分区）。走 FactorCache 统一入口。

    Returns:
        长格式 DataFrame，包含 ts_code / trade_date / name / fd_amount /
        float_mv / first_time / open_times / limit_times / pct_chg /
        industry 等列。空时返回 None。
    """
    start = (
        (pd.Timestamp(end_date) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
        if end_date
        else "2024-01-01"
    )
    end = end_date or pd.Timestamp.now().strftime("%Y-%m-%d")
    panels = FactorCache().load_meta_panel(
        "limit_up_pool_tushare",
        start,
        end,
        ignore_partition=True,
    )
    if not isinstance(panels, dict) or not panels:
        return None
    rows: list[pd.DataFrame] = []
    for date_str, df in panels.items():
        if df is None or df.empty:
            continue
        sub = df.copy()
        sub["trade_date"] = date_str.replace("-", "")
        rows.append(sub)
    if not rows:
        return None
    all_df = pd.concat(rows, ignore_index=True)
    if "symbol" in all_df.columns and "ts_code" not in all_df.columns:
        all_df = all_df.rename(columns={"symbol": "ts_code"})
    if "limit" in all_df.columns:
        all_df = all_df[all_df["limit"] == "U"]
    return all_df


def _seal_quality(
    fd_amount: float, float_mv: float, first_time: str | None, open_times: int | None
) -> float:
    """计算个股封板质量 (同 akshare 版公式).

    公式: fd_amount / float_mv × (1 - first_minutes/240) × (1 - min(open_times,1)/3)
    """
    if float_mv is None or float_mv <= 0:
        return 0.0
    if fd_amount is None or pd.isna(fd_amount) or fd_amount <= 0:
        return 0.0

    ratio = fd_amount / float_mv

    # 时间分: 越早封板越强
    time_score = 0.5
    if first_time is not None and not pd.isna(first_time) and str(first_time).strip():
        ft_str = str(first_time).strip().zfill(6)
        try:
            hh = int(ft_str[:2])
            mm = int(ft_str[2:4])
            # Tushare 的 first_time 是 HHMMSS 格式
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
class TushareSealQualitySignal(SignalBase):
    """S2 (Tushare): 封板质量截面信号 — 基于 Tushare 真实涨停池 (603天).

    截面逻辑:
      封板质量高(Q5) → 次日溢价高(做多)
      封板质量低(Q1) → 次日溢价低(做空)

    数据源: data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet
    """

    name = "seal_quality_tushare"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S2 封板质量截面信号 — Tushare 真实涨停池(603天)"
    tags = ["sentiment_cycle", "cross_sectional", "quality", "tushare"]

    def __init__(self, min_stocks: int = 10, data_source=None):
        super().__init__(data_source)
        self.min_stocks = min_stocks

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        """检测封板质量截面信号."""
        lup = _load_limit_up_tushare(end_date)
        if lup is None or lup.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        # 1. Tushare 涨停池（已按 limit=='U' 过滤 + end_date cutoff）
        #    数据源: FactorCache.load_meta_panel("limit_up_pool_tushare")
        keep_cols = [
            c
            for c in (
                "ts_code trade_date name fd_amount float_mv first_time open_times "
                "limit_times pct_chg industry"
            ).split()
            if c in lup.columns
        ]
        lup = (
            lup[keep_cols].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
        )

        lup["d"] = pd.to_datetime(lup["trade_date"], format="%Y%m%d")

        # 2. 加载 stock_daily 获取次日溢价（走 FactorCache）
        start = (
            (pd.Timestamp(end_date) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
            if end_date
            else "2015-01-01"
        )
        panels = FactorCache().load_market_panel(
            start,
            end_date or pd.Timestamp.now().strftime("%Y-%m-%d"),
            columns=["change_pct"],
        )
        change_pct = panels.get("change_pct")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        long_cp = change_pct.stack().rename("change_pct").reset_index()
        long_cp = long_cp[
            long_cp["change_pct"].notna() & long_cp["change_pct"].between(-50, 50)
        ]
        long_cp["code"] = long_cp["symbol"].str.extract(r"^(\d+)")
        long_cp["d"] = pd.to_datetime(long_cp["date"])
        sd = long_cp[["code", "d", "change_pct"]].sort_values(["code", "d"])
        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

        sd["code"] = sd["symbol"].str.extract(r"^(\d+)")
        sd["d"] = pd.to_datetime(sd["d"])
        sd = sd.sort_values(["code", "d"])
        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

        # 3. 合并: 涨停池 + 次日溢价
        code_series = lup["ts_code"].str.extract(r"^(\d+)")[0]
        merged = lup.merge(
            sd[["code", "d", "ret_next"]],
            left_on=[code_series, "d"],
            right_on=["code", "d"],
            how="inner",
        ).dropna(subset=["ret_next"])
        if len(merged) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        merged = merged[merged["ret_next"].between(-11, 11)]

        # 4. 计算封板质量
        merged["seal_quality"] = merged.apply(
            lambda r: _seal_quality(
                r["fd_amount"], r["float_mv"], r["first_time"], r["open_times"]
            ),
            axis=1,
        )

        # 5. 按日期分 quintile 生成信号
        signals = []
        for d, grp in merged.groupby("d"):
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
                if q >= 3:
                    direction = "long"
                    strength = (q - 2) / 2.0
                elif q <= 1:
                    direction = "short"
                    strength = (1 - q) / 2.0
                else:
                    direction = "hold"
                    strength = 0.2

                signals.append(
                    {
                        "date": str(d)[:10],
                        "symbol": row["ts_code"],
                        "name": row["name"],
                        "type": self.name,
                        "direction": direction,
                        "strength": round(float(strength), 4),
                        "metadata": {
                            "seal_quality": round(float(row["seal_quality"]), 6),
                            "quintile": int(q),
                            "premium": round(float(row["ret_next"]), 4),
                            "limit_times": float(row["limit_times"])
                            if pd.notna(row["limit_times"])
                            else 0,
                        },
                    }
                )

        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


@SignalRegistry.register
class TusharePremiumTimingSignal(SignalBase):
    """S1 (Tushare): 溢价率择时信号 — 基于 Tushare 真实涨停池 (603天).

    市场级择时:
      今日涨停股平均溢价高 → 情绪热, 明日接力盘多 → 做多
      今日涨停股平均溢价低 → 亏钱效应, 明日资金撤 → 做空
    """

    name = "premium_timing_tushare"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S1 溢价率择时信号 — Tushare 真实涨停池(603天)"
    tags = ["sentiment_cycle", "timing", "tushare"]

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
        """检测溢价率择时信号."""
        lup = _load_limit_up_tushare(end_date)
        if lup is None or lup.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        # Tushare 涨停池（已按 limit=='U' 过滤 + end_date cutoff）
        # 数据源: FactorCache.load_meta_panel("limit_up_pool_tushare")
        keep_cols = [c for c in ("ts_code trade_date name").split() if c in lup.columns]
        lup = (
            lup[keep_cols].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
        )
        lup["d"] = pd.to_datetime(lup["trade_date"], format="%Y%m%d")

        # stock_daily（走 FactorCache）
        start = (
            (pd.Timestamp(end_date) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
            if end_date
            else "2015-01-01"
        )
        panels = FactorCache().load_market_panel(
            start,
            end_date or pd.Timestamp.now().strftime("%Y-%m-%d"),
            columns=["change_pct"],
        )
        change_pct = panels.get("change_pct")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        long_cp = change_pct.stack().rename("change_pct").reset_index()
        long_cp = long_cp[
            long_cp["change_pct"].notna() & long_cp["change_pct"].between(-50, 50)
        ]
        long_cp["code"] = long_cp["symbol"].str.extract(r"^(\d+)")
        long_cp["d"] = pd.to_datetime(long_cp["date"])
        sd = long_cp[["code", "d", "change_pct"]].sort_values(["code", "d"])
        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

        sd["code"] = sd["symbol"].str.extract(r"^(\d+)")
        sd["d"] = pd.to_datetime(sd["d"])
        sd = sd.sort_values(["code", "d"])
        sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

        # 合并
        code_series = lup["ts_code"].str.extract(r"^(\d+)")[0]
        merged = lup.merge(
            sd[["code", "d", "ret_next"]],
            left_on=[code_series, "d"],
            right_on=["code", "d"],
            how="inner",
        ).dropna(subset=["ret_next"])
        if len(merged) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        merged = merged[merged["ret_next"].between(-11, 11)]

        # 日度溢价均值
        dly = (
            merged.groupby("d")
            .agg(
                premium_mean=("ret_next", "mean"),
                limit_cnt=("ts_code", "count"),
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
    "TusharePremiumTimingSignal",
    "TushareSealQualitySignal",
]
