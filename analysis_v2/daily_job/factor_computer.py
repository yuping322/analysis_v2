"""因子计算器 - 从原始数据计算因子

从 DataLoader 加载的原始数据（daily, valuation, index_daily）计算各类因子。
所有计算基于内存中的 DataFrame，不再请求 API。
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FactorComputer:
    """因子计算器

    输入: 原始数据 DataFrame (daily, valuation, index_daily)
    输出: 因子矩阵 DataFrame (date, symbol, factor1, factor2, ...)
    """

    def __init__(self):
        pass

    def compute(self, date: str, daily: pd.DataFrame,
                valuation: Optional[pd.DataFrame] = None,
                index_daily: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """计算所有因子

        Args:
            date: 目标日期
            daily: 日线数据 (symbol, date, open, high, low, close, volume, amount, turnover_rate)
            valuation: 估值数据 (symbol, date, pe_ratio, pb_ratio, market_cap, ...)
            index_daily: 指数数据

        Returns:
            DataFrame: date, symbol, factor1, factor2, ...
        """
        if daily is None or daily.empty:
            logger.warning("No daily data, skipping factor computation")
            return pd.DataFrame()

        # 确保列名是小写
        daily.columns = [c.lower() for c in daily.columns]
        if valuation is not None and not valuation.empty:
            valuation.columns = [c.lower() for c in valuation.columns]

        # 确保 date 列是 datetime
        if "date" in daily.columns:
            daily["date"] = pd.to_datetime(daily["date"])

        # 过滤到目标日期
        target_date = pd.Timestamp(date)
        daily_latest = daily[daily["date"] == target_date]

        if daily_latest.empty:
            # 如果目标日期没有数据，取最新日期
            latest_date = daily["date"].max()
            daily_latest = daily[daily["date"] == latest_date]
            logger.info("Using latest available date: %s", latest_date)

        # 开始计算
        results = []

        # 1. 基础行情因子（直接从 daily 提取）
        base_factors = self._compute_base_factors(daily_latest)
        results.append(base_factors)

        # 2. 技术指标因子
        tech_factors = self._compute_technical_factors(daily)
        tech_latest = tech_factors[tech_factors["date"] == tech_factors["date"].max()]
        results.append(tech_latest)

        # 3. 估值因子
        if valuation is not None and not valuation.empty:
            val_factors = self._compute_valuation_factors(valuation)
            val_latest = val_factors[val_factors["date"] == val_factors["date"].max()]
            results.append(val_latest)

        # 4. 合并所有因子
        if not results:
            return pd.DataFrame()

        # 按 symbol 合并
        merged = results[0]
        for df in results[1:]:
            if "symbol" not in df.columns:
                continue
            # 确保 date 列类型一致
            if "date" in merged.columns and "date" in df.columns:
                merged["date"] = pd.to_datetime(merged["date"])
                df = df.copy()
                df["date"] = pd.to_datetime(df["date"])
            merged = merged.merge(df, on=["date", "symbol"], how="left", suffixes=("", "_dup"))
            # 删除重复列
            merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]

        # 确保 date 列是字符串
        if "date" in merged.columns:
            merged["date"] = merged["date"].astype(str).str[:10]

        return merged

    def _compute_base_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """基础行情因子"""
        result = df[["date", "symbol"]].copy() if "symbol" in df.columns else pd.DataFrame()

        if result.empty:
            return result

        # 原始数据也作为因子列保留
        for col in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
            if col in df.columns:
                result[f"raw_{col}"] = df[col].values

        # 涨跌幅
        if "close" in df.columns and "open" in df.columns:
            result["raw_change_pct"] = ((df["close"] - df["open"]) / df["open"] * 100).values

        # 振幅
        if "high" in df.columns and "low" in df.columns and "open" in df.columns:
            result["raw_amplitude"] = ((df["high"] - df["low"]) / df["open"] * 100).values

        return result

    def _compute_technical_factors(self, daily: pd.DataFrame) -> pd.DataFrame:
        """技术指标因子"""
        results = []

        for symbol, group in daily.groupby("symbol"):
            group = group.sort_values("date").copy()
            close = group["close"]
            high = group["high"]
            low = group["low"]
            volume = group["volume"]

            factors = {"date": group["date"].values, "symbol": symbol}

            # MA
            for w in [5, 10, 20, 60]:
                factors[f"ma_{w}"] = close.rolling(w).mean().values

            # EMA
            for w in [5, 10, 20]:
                factors[f"ema_{w}"] = close.ewm(span=w, adjust=False).mean().values

            # RSI
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            with np.errstate(divide="ignore", invalid="ignore"):
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs))
            factors["rsi_14"] = rsi.values

            # MACD
            ema12 = close.ewm(span=12, adjust=False).mean()
            ema26 = close.ewm(span=26, adjust=False).mean()
            dif = ema12 - ema26
            dea = dif.ewm(span=9, adjust=False).mean()
            factors["macd_dif"] = dif.values
            factors["macd_dea"] = dea.values
            factors["macd_hist"] = ((dif - dea) * 2).values

            # 波动率
            for w in [20, 60]:
                factors[f"volatility_{w}"] = close.pct_change().rolling(w).std().values * np.sqrt(252)

            # 动量
            for w in [5, 10, 20, 60]:
                factors[f"momentum_{w}"] = (close / close.shift(w) - 1).values

            # 成交量比率
            vol_ma5 = volume.rolling(5).mean()
            vol_ma20 = volume.rolling(20).mean()
            factors["vol_ratio_5_20"] = (vol_ma5 / vol_ma20).values

            results.append(pd.DataFrame(factors))

        if not results:
            return pd.DataFrame()

        return pd.concat(results, ignore_index=True)

    def _compute_valuation_factors(self, valuation: pd.DataFrame) -> pd.DataFrame:
        """估值因子"""
        if valuation is None or valuation.empty:
            return pd.DataFrame()

        # 确保有 date 列
        if "date" not in valuation.columns:
            # 尝试从 index 获取
            if valuation.index.name == "date":
                valuation = valuation.reset_index()
            else:
                # 如果没有 date 列，添加当前日期
                valuation = valuation.copy()
                # 尝试找可能的日期列
                for col in valuation.columns:
                    if "date" in col.lower() or "report" in col.lower():
                        valuation = valuation.rename(columns={col: "date"})
                        break
                else:
                    # 没有日期列，取最新一行作为当前日期
                    valuation = valuation.tail(1).copy()
                    valuation["date"] = pd.Timestamp.now()

        result = valuation[["date", "symbol"]].copy() if "symbol" in valuation.columns else pd.DataFrame()

        if result.empty:
            return result

        # 直接映射估值列
        val_cols = ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"]
        for col in val_cols:
            if col in valuation.columns:
                result[f"val_{col}"] = valuation[col].values

        # 衍生因子
        if "market_cap" in valuation.columns:
            mc = valuation["market_cap"]
            # 市值分箱 (对数)
            result["val_log_market_cap"] = np.log(mc + 1).values

        if "pe_ratio" in valuation.columns and "pb_ratio" in valuation.columns:
            pe = valuation["pe_ratio"]
            pb = valuation["pb_ratio"]
            # ROE 近似 = PB / PE
            with np.errstate(divide="ignore", invalid="ignore"):
                result["val_roe_approx"] = (pb / pe).values

        return result
