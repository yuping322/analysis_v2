"""
市场情绪指标模块

功能:
- 拥挤率指标（资金集中度）
- GSISI 投资者情绪指数
- FED 模型（股债性价比）
- 格雷厄姆指数
- 破净占比
- 创新高/新低比例
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

from analysis_v2.core import FactorCache

from ..core.utils import normalize_date_str, safe_divide
from .base import SignalBase, SignalRegistry


def compute_crowding_ratio(
    data_source,
    date: str | None = None,
    threshold_pct: float = 0.05,
) -> dict[str, float]:
    """
    计算拥挤率指标（成交额前5%股票的成交额占比）。

    参数
    ----
    data_source : AbstractDataSource
        数据源实例
    date : str, optional
        查询日期
    threshold_pct : float
        阈值百分比（默认前5%）

    返回
    ----
    Dict[str, float]
        {'crowding_ratio': 拥挤率百分比, 'description': 描述}
    """
    date = normalize_date_str(date) or datetime.now().strftime("%Y-%m-%d")

    try:
        df = data_source.get_market_spot(date)

        if df is not None and not df.empty:
            if "amount" not in df.columns:
                return {"crowding_ratio": 0.0, "description": "无成交额数据"}

            total_amount = df["amount"].sum()

            if df["amount"].isna().all():
                return {"crowding_ratio": 0.0, "description": "成交额全为NaN"}

            df_sorted = df.sort_values("amount", ascending=False)
            top_n = max(1, int(len(df) * threshold_pct))
            top_amount = df_sorted["amount"].head(top_n).sum()

            crowding_ratio = safe_divide(top_amount, total_amount) * 100

            if crowding_ratio > 60:
                desc = f"拥挤率={crowding_ratio:.2f}%，资金过度集中，注意轮动"
            elif crowding_ratio < 40:
                desc = f"拥挤率={crowding_ratio:.2f}%，资金分散，可能见底"
            else:
                desc = f"拥挤率={crowding_ratio:.2f}%，资金分布正常"

            return {
                "crowding_ratio": crowding_ratio,
                "total_amount": total_amount,
                "description": desc,
            }
    except Exception as e:
        logger.debug("compute_crowding_ratio failed: %s", e)

    return {"crowding_ratio": 0.0, "description": "计算失败"}


def compute_gisi(
    data_source,
    start_date: str | None = None,
    end_date: str | None = None,
    window: int = 35,
    pct_window: int = 15,
    index_code: str = "000300",
) -> pd.DataFrame:
    """
    计算 GSISI（投资者情绪指数）。

    核心: 行业收益率与Beta系数的Spearman秩相关系数

    参数
    ----
    data_source : AbstractDataSource
        数据源实例
    window : int
        Beta计算窗口（默认35日）
    pct_window : int
        收益率计算窗口（默认15日）

    返回
    ----
    pd.DataFrame
        包含 GSISI 指标和择时信号
    """
    end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")

    if start_date is None:
        need_days = window + pct_window + 50
        start_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_date = (start_dt - pd.Timedelta(days=need_days * 1.5)).strftime(
            "%Y-%m-%d"
        )
    else:
        start_date = normalize_date_str(start_date) or datetime.now().strftime(
            "%Y-%m-%d"
        )

    try:
        index_df = data_source.get_index_daily(
            symbol=index_code,
            start_date=start_date,
            end_date=end_date,
        )
        if index_df is None or index_df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        index_df = index_df.sort_index()
        index_df["return"] = index_df["close"].pct_change(fill_method=None)

        industries = data_source.get_industry_list(level="sw_l1")
        if not industries:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        industry_returns = {}
        for industry_name in industries[:10]:
            try:
                ind_df = data_source.get_industry_daily(
                    industry_name=industry_name,
                    start_date=start_date,
                    end_date=end_date,
                )
                if ind_df is not None and len(ind_df) >= pct_window:
                    ind_df = ind_df.sort_index()
                    ind_df["return"] = ind_df["close"].pct_change(pct_window)
                    industry_returns[industry_name] = ind_df["return"]
            except Exception as e:
                logger.debug(
                    "compute_gisi: industry data fetch failed for %s: %s",
                    industry_name,
                    e,
                )
                continue

        if len(industry_returns) < 5:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        returns_df = pd.DataFrame(industry_returns)
        returns_df = returns_df.dropna()

        dates = returns_df.index

        gisi_values = pd.Series(index=dates, data=np.nan)

        for i in range(window, len(dates)):
            window_returns = returns_df.iloc[i - window : i]
            window_index_returns = index_df["return"].iloc[i - window : i]

            betas = []
            recent_returns = []

            for col in window_returns.columns:
                try:
                    cov = np.cov(window_returns[col], window_index_returns)[0, 1]
                    var_index = window_index_returns.var()
                    beta = safe_divide(cov, var_index, fill_value=0.0)

                    recent_return = window_returns[col].iloc[-1]

                    betas.append(beta)
                    recent_returns.append(recent_return)
                except Exception as e:
                    logger.debug(
                        "compute_gisi: beta calculation failed for %s: %s", col, e
                    )
                    continue

            if len(betas) >= 5:
                corr, _ = stats.spearmanr(betas, recent_returns)
                gisi_values.iloc[i] = corr

        result = pd.DataFrame({"date": dates, "gisi": gisi_values})

        result["signal"] = 0
        result.loc[result["gisi"] >= 0.301, "signal"] = 1
        result.loc[result["gisi"] <= -0.301, "signal"] = -1

        return result[["date", "gisi", "signal"]]

    except Exception as e:
        logger.debug("compute_gisi: main calculation failed: %s", e)

    return pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


def compute_fed_model(
    data_source,
    date: str | None = None,
    index_code: str = "000300",
    bond_rate: float | None = None,
) -> dict[str, float]:
    """
    计算 FED 模型（股债性价比）。

    公式: FED = 1/PE - 国债收益率

    参数
    ----
    data_source : AbstractDataSource
        数据源实例
    date : str, optional
        查询日期
    bond_rate : float, optional
        国债收益率（默认取当前10年期国债收益率）

    返回
    ----
    Dict[str, float]
        {'fed_value': FED值, 'pe': PE值, 'bond_rate': 国债收益率, 'description': 描述}
    """
    date = normalize_date_str(date) or datetime.now().strftime("%Y-%m-%d")

    try:
        val_df = data_source.get_index_valuation(
            index_symbol=index_code,
            end_date=date,
        )

        if val_df is None or val_df.empty:
            return {"fed_value": 0.0, "description": "无PE数据"}

        if hasattr(val_df, "index") and hasattr(val_df.index, "tz_localize"):
            pass

        val_df = val_df.sort_index()
        latest_pe = val_df["pe"].iloc[-1]

        if bond_rate is None:
            try:
                bond_df = data_source.get_bond_yield(
                    start_date=date,
                    end_date=date,
                )
                if bond_df is not None and not bond_df.empty:
                    bond_rate = float(bond_df["yield_10y"].iloc[-1]) / 100
                else:
                    bond_rate = 0.025
            except Exception as e:
                logger.debug("compute_fed_model: bond rate fetch failed: %s", e)
                bond_rate = 0.025

        fed_value = safe_divide(1.0, latest_pe) - bond_rate

        if fed_value > 0.05:
            desc = f"FED={fed_value:.2f}，股票极具吸引力"
        elif fed_value > 0:
            desc = f"FED={fed_value:.2f}，股票优于债券"
        else:
            desc = f"FED={fed_value:.2f}，债券优于股票"

        return {
            "fed_value": fed_value,
            "pe": latest_pe,
            "bond_rate": bond_rate,
            "description": desc,
        }
    except Exception as e:
        logger.debug("compute_fed_model failed: %s", e)

    return {"fed_value": 0.0, "description": "计算失败"}


def compute_graham_index(
    data_source,
    date: str | None = None,
    index_code: str = "000300",
    bond_rate: float | None = None,
) -> dict[str, float]:
    """
    计算格雷厄姆指数。

    公式: 格雷厄姆指数 = (1/PE) / 国债收益率

    返回
    ----
    Dict[str, float]
        {'graham_index': 格雷厄姆指数, 'description': 描述}
    """
    fed_result = compute_fed_model(data_source, date, index_code, bond_rate)

    if "计算失败" in fed_result.get("description", ""):
        return {"graham_index": 0.0, "description": "计算失败"}

    pe = fed_result.get("pe", 15)
    bond_rate = fed_result.get("bond_rate", 0.025)

    # 处理 pe 为 NaN、None 或近零的情况
    if pe is None or np.isnan(pe) or np.abs(pe) < 1e-12:
        return {
            "graham_index": 0.0,
            "pe": pe,
            "bond_rate": bond_rate,
            "description": "PE数据无效，无法计算",
        }
    if bond_rate == 0:
        return {
            "graham_index": 0.0,
            "pe": pe,
            "bond_rate": 0.0,
            "description": "国债收益率为0，无法计算",
        }

    inv_pe = safe_divide(1.0, pe, fill_value=0.0)
    graham_index = safe_divide(inv_pe, bond_rate, fill_value=0.0)

    if graham_index > 1.5:
        desc = f"格雷厄姆指数={graham_index:.2f}，股票低估"
    elif graham_index > 1:
        desc = f"格雷厄姆指数={graham_index:.2f}，股票合理"
    else:
        desc = f"格雷厄姆指数={graham_index:.2f}，股票高估"

    return {
        "graham_index": graham_index,
        "pe": pe,
        "bond_rate": bond_rate,
        "description": desc,
    }


def compute_below_net_ratio(
    data_source,
    date: str | None = None,
) -> dict[str, float]:
    """
    计算破净股占比（股价低于净资产的股票比例）。

    返回
    ----
    Dict[str, float]
        {'below_net_ratio': 破净占比, 'below_net_count': 破净股数量, 'description': 描述}
    """
    date = normalize_date_str(date) or datetime.now().strftime("%Y-%m-%d")

    try:
        df = data_source.get_market_spot(date)

        if df is not None and not df.empty:
            if "pb_ratio" not in df.columns:
                return {"below_net_ratio": 0.0, "description": "无PB数据"}

            below_net = df[df["pb_ratio"] < 1.0]

            below_net_count = len(below_net)
            total_count = len(df)
            below_net_ratio = safe_divide(below_net_count, total_count) * 100

            if below_net_ratio > 10:
                desc = f"破净占比={below_net_ratio:.2f}%，市场极度悲观"
            elif below_net_ratio > 5:
                desc = f"破净占比={below_net_ratio:.2f}%，市场偏悲观"
            else:
                desc = f"破净占比={below_net_ratio:.2f}%，市场正常"

            return {
                "below_net_ratio": below_net_ratio,
                "below_net_count": below_net_count,
                "total_count": total_count,
                "description": desc,
            }
    except Exception as e:
        logger.debug("compute_below_net_ratio failed: %s", e)

    return {"below_net_ratio": 0.0, "description": "计算失败"}


def compute_new_high_ratio(
    data_source,
    date: str | None = None,
    window: int = 60,
    max_sample: int = 200,
) -> dict[str, float]:
    """
    计算创新高股票占比。

    参数
    ----
    data_source : AbstractDataSource
        数据源实例
    window : int
        创新高周期（默认60日）
    max_sample : int
        最大抽样股票数（默认200，防止遍历全市场）

    返回
    ----
    Dict[str, float]
        {'new_high_ratio': 创新高占比, 'description': 描述}
    """
    date = normalize_date_str(date) or datetime.now().strftime("%Y-%m-%d")

    try:
        df = data_source.get_market_spot(date)

        if df is None or df.empty:
            return {"new_high_ratio": 0.0, "description": "计算失败"}

        symbols = list(df.index)
        if not symbols:
            return {"new_high_ratio": 0.0, "description": "无股票数据"}

        if len(symbols) > max_sample:
            rng = np.random.default_rng(42)
            symbols = rng.choice(symbols, size=max_sample, replace=False).tolist()

        new_high_count = 0
        total_count = 0

        for symbol in symbols:
            try:
                hist_df = data_source.get_stock_daily(
                    symbol=symbol,
                    end_date=date,
                    count=window + 5,
                )

                if hist_df is not None and len(hist_df) >= window:
                    latest_close = hist_df["close"].iloc[-1]
                    max_close = hist_df["close"].iloc[:-1].max()

                    if latest_close >= max_close:
                        new_high_count += 1
                    total_count += 1
            except Exception as e:
                logger.debug(
                    "compute_new_high_ratio: history fetch failed for %s: %s", symbol, e
                )
                continue

        if total_count > 0:
            new_high_ratio = safe_divide(new_high_count, total_count) * 100

            if new_high_ratio > 5:
                desc = f"创新高占比={new_high_ratio:.2f}%，市场强势"
            elif new_high_ratio < 1:
                desc = f"创新高占比={new_high_ratio:.2f}%，市场弱势"
            else:
                desc = f"创新高占比={new_high_ratio:.2f}%，市场中性"

            return {
                "new_high_ratio": new_high_ratio,
                "new_high_count": new_high_count,
                "total_count": total_count,
                "description": desc,
            }
    except Exception as e:
        logger.debug("compute_new_high_ratio: main calculation failed: %s", e)

    return {"new_high_ratio": 0.0, "description": "计算失败"}


def get_all_sentiment_indicators(
    data_source,
    date: str | None = None,
) -> dict[str, dict[str, float]]:
    """
    获取所有市场情绪指标。

    返回
    ----
    Dict[str, Dict]
        各情绪指标的完整数据
    """
    return {
        "crowding_ratio": compute_crowding_ratio(data_source, date),
        "fed_model": compute_fed_model(data_source, date),
        "graham_index": compute_graham_index(data_source, date),
        "below_net_ratio": compute_below_net_ratio(data_source, date),
        "new_high_ratio": compute_new_high_ratio(data_source, date),
    }


# =============================================================================
# SignalBase 信号类
# =============================================================================


class CrowdingRatioSignal(SignalBase):
    """拥挤率信号"""

    name = "crowding_ratio"
    signal_type = "sentiment"
    description = "市场拥挤度指标"

    def __init__(
        self,
        threshold_pct: float = 0.05,
        data_source=None,
    ):
        super().__init__(data_source)
        self.threshold_pct = threshold_pct

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测拥挤率信号"""
        date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        result = compute_crowding_ratio(self.data_source, date, self.threshold_pct)

        crowding = result.get("crowding_ratio", 0.0)
        signals = []

        if crowding > 60:
            signals.append(
                {
                    "date": date,
                    "type": "crowded",
                    "direction": "sell",
                    "strength": safe_divide(crowding - 60, 40),
                    "metadata": {"crowding_ratio": crowding},
                }
            )
        elif crowding < 40:
            signals.append(
                {
                    "date": date,
                    "type": "dispersed",
                    "direction": "buy",
                    "strength": safe_divide(40 - crowding, 40),
                    "metadata": {"crowding_ratio": crowding},
                }
            )

        return pd.DataFrame(signals)


class GISISignal(SignalBase):
    """GSISI 投资者情绪信号"""

    name = "gisi"
    signal_type = "sentiment"
    description = "GSISI投资者情绪指数"

    def __init__(
        self,
        window: int = 35,
        pct_window: int = 15,
        index_code: str = "000300",
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.pct_window = pct_window
        self.index_code = index_code

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测GSISI信号"""
        result = compute_gisi(
            self.data_source,
            end_date=end_date,
            window=self.window,
            pct_window=self.pct_window,
            index_code=self.index_code,
        )

        if result.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for _, row in result.iterrows():
            if row["signal"] != 0:
                signals.append(
                    {
                        "date": row["date"],
                        "type": "gisi_signal",
                        "direction": "buy" if row["signal"] > 0 else "sell",
                        "strength": abs(row["gisi"]),
                        "metadata": {"gisi": row["gisi"]},
                    }
                )

        return pd.DataFrame(signals)


class FedModelSignal(SignalBase):
    """FED模型信号"""

    name = "fed_model"
    signal_type = "sentiment"
    description = "FED模型股债性价比"

    def __init__(
        self,
        index_code: str = "000300",
        data_source=None,
    ):
        super().__init__(data_source)
        self.index_code = index_code

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测FED模型信号"""
        date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        result = compute_fed_model(self.data_source, date, self.index_code)

        fed_value = result.get("fed_value", 0.0)
        signals = []

        if fed_value > 0.05:
            signals.append(
                {
                    "date": date,
                    "type": "very_attractive",
                    "direction": "buy",
                    "strength": min(1.0, safe_divide(fed_value, 0.1)),
                    "metadata": {
                        "fed_value": fed_value,
                        "pe": result.get("pe"),
                        "bond_rate": result.get("bond_rate"),
                    },
                }
            )
        elif fed_value > 0:
            signals.append(
                {
                    "date": date,
                    "type": "stocks_better",
                    "direction": "buy",
                    "strength": safe_divide(fed_value, 0.05),
                    "metadata": {
                        "fed_value": fed_value,
                        "pe": result.get("pe"),
                        "bond_rate": result.get("bond_rate"),
                    },
                }
            )
        else:
            signals.append(
                {
                    "date": date,
                    "type": "bonds_better",
                    "direction": "sell",
                    "strength": min(1.0, safe_divide(-fed_value, 0.05)),
                    "metadata": {
                        "fed_value": fed_value,
                        "pe": result.get("pe"),
                        "bond_rate": result.get("bond_rate"),
                    },
                }
            )

        return pd.DataFrame(signals)


class GrahamIndexSignal(SignalBase):
    """格雷厄姆指数信号"""

    name = "graham_index"
    signal_type = "sentiment"
    description = "格雷厄姆指数"

    def __init__(
        self,
        index_code: str = "000300",
        data_source=None,
    ):
        super().__init__(data_source)
        self.index_code = index_code

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测格雷厄姆指数信号"""
        date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        result = compute_graham_index(self.data_source, date, self.index_code)

        graham = result.get("graham_index", 0.0)
        signals = []

        if graham > 1.5:
            signals.append(
                {
                    "date": date,
                    "type": "undervalued",
                    "direction": "buy",
                    "strength": min(1.0, safe_divide(graham - 1.5, 1.0)),
                    "metadata": {"graham_index": graham},
                }
            )
        elif graham > 1:
            signals.append(
                {
                    "date": date,
                    "type": "fair",
                    "direction": "hold",
                    "strength": 0.5,
                    "metadata": {"graham_index": graham},
                }
            )
        elif graham > 0:
            signals.append(
                {
                    "date": date,
                    "type": "overvalued",
                    "direction": "sell",
                    "strength": min(1.0, safe_divide(1 - graham, 1.0)),
                    "metadata": {"graham_index": graham},
                }
            )

        return pd.DataFrame(signals)


class BelowNetRatioSignal(SignalBase):
    """破净占比信号"""

    name = "below_net_ratio"
    signal_type = "sentiment"
    description = "破净股占比"

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测破净占比信号"""
        date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        result = compute_below_net_ratio(self.data_source, date)

        ratio = result.get("below_net_ratio", 0.0)
        signals = []

        if ratio > 10:
            signals.append(
                {
                    "date": date,
                    "type": "extremely_pessimistic",
                    "direction": "buy",
                    "strength": min(1.0, safe_divide(ratio - 10, 20)),
                    "metadata": {
                        "below_net_ratio": ratio,
                        "below_net_count": result.get("below_net_count"),
                    },
                }
            )
        elif ratio > 5:
            signals.append(
                {
                    "date": date,
                    "type": "pessimistic",
                    "direction": "buy",
                    "strength": safe_divide(ratio - 5, 5),
                    "metadata": {
                        "below_net_ratio": ratio,
                        "below_net_count": result.get("below_net_count"),
                    },
                }
            )

        return pd.DataFrame(signals)


class NewHighRatioSignal(SignalBase):
    """创新高占比信号"""

    name = "new_high_ratio"
    signal_type = "sentiment"
    description = "创新高股票占比"

    def __init__(
        self,
        window: int = 60,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测创新高占比信号"""
        date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        result = compute_new_high_ratio(self.data_source, date, self.window)

        ratio = result.get("new_high_ratio", 0.0)
        signals = []

        if ratio > 5:
            signals.append(
                {
                    "date": date,
                    "type": "strong_market",
                    "direction": "buy",
                    "strength": min(1.0, safe_divide(ratio - 5, 10)),
                    "metadata": {
                        "new_high_ratio": ratio,
                        "new_high_count": result.get("new_high_count"),
                    },
                }
            )
        elif ratio < 1:
            signals.append(
                {
                    "date": date,
                    "type": "weak_market",
                    "direction": "sell",
                    "strength": safe_divide(1 - ratio, 1),
                    "metadata": {
                        "new_high_ratio": ratio,
                        "new_high_count": result.get("new_high_count"),
                    },
                }
            )

        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# Sentiment Cycle — S1 Premium Timing Signal
# ═══════════════════════════════════════════════════════════════


@SignalRegistry.register
class PremiumTimingSignal(SignalBase):
    """S1: 溢价率择时信号 — 基于涨停家数阈值.

    核心逻辑: 涨停家数过多(拥挤) → 次日溢价率下降;
              涨停家数过少(冷清) → 次日溢价率回升.
    信号: +1买入(冷清), -1卖出(拥挤), 0持有(中性).
    """

    name = "premium_timing"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S1 溢价率择时信号 — 涨停家数阈值"
    tags = ["sentiment_cycle", "crowding", "mean_reversion"]

    def __init__(
        self,
        low_quantile: float = 0.25,
        high_quantile: float = 0.75,
        min_limit_count: int = 10,
        data_source=None,
    ):
        super().__init__(data_source)
        self.low_quantile = low_quantile
        self.high_quantile = high_quantile
        self.min_limit_count = min_limit_count

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        panels = FactorCache().load_market_panel(
            "2015-01-01",
            end_date,
            columns=["change_pct"],
        )
        change_pct = panels.get("change_pct")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        long = change_pct.stack().rename("change_pct").reset_index()
        long = long[long["change_pct"].notna()]
        long["change_pct"] = long["change_pct"].clip(-11.0, 11.0)
        long = long[long["date"] <= pd.Timestamp(end_date)]
        lup = long[long["change_pct"] >= 9.5]
        df = lup.groupby("date").size().rename("limit_count").reset_index()
        df = df.sort_values("date").reset_index(drop=True)

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        lq = df["limit_count"].quantile(self.low_quantile)
        uq = df["limit_count"].quantile(self.high_quantile)

        signals = []
        for _, row in df.iterrows():
            if row["limit_count"] <= lq:
                direction = "buy"
                strength = 1.0 - row["limit_count"] / lq if lq > 0 else 1.0
            elif row["limit_count"] >= uq:
                direction = "sell"
                strength = min((row["limit_count"] - uq) / uq, 1.0) if uq > 0 else 1.0
            else:
                direction = "hold"
                strength = (uq - row["limit_count"]) / (uq - lq) if uq > lq else 0.5

            signals.append(
                {
                    "date": str(row["date"])[:10],
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "limit_count": int(row["limit_count"]),
                        "threshold_low": round(float(lq), 1),
                        "threshold_high": round(float(uq), 1),
                    },
                }
            )

        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# Sentiment Cycle — S2 Seal Quality Signal
# ═══════════════════════════════════════════════════════════════


@SignalRegistry.register
class SealQualitySignal(SignalBase):
    """S2: 封板质量截面信号 — 基于change_pct代理.

    核心逻辑: 封板强度(change_pct)区分次日溢价率.
    强封(change >= 9.96%) → 次日溢价高; 弱封(9.5-9.96%) → 次日溢价低.
    截面多头: 买强封卖弱封.
    """

    name = "seal_quality"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S2 封板质量截面信号 — change_pct代理"
    tags = ["sentiment_cycle", "cross_sectional", "quality"]

    def __init__(
        self,
        strong_threshold: float = 9.96,
        weak_threshold: float = 9.5,
        min_stocks: int = 10,
        data_source=None,
    ):
        super().__init__(data_source)
        self.strong_threshold = strong_threshold
        self.weak_threshold = weak_threshold
        self.min_stocks = min_stocks

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        panels = FactorCache().load_market_panel(
            "2015-01-01",
            end_date,
            columns=["change_pct", "adjust"],
        )
        change_pct = panels.get("change_pct")
        adjust = panels.get("adjust")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        long = change_pct.stack().rename("change_pct").reset_index()
        long = long[long["change_pct"].notna()]
        if adjust is not None and not adjust.empty:
            long_adj = adjust.stack().rename("adjust").reset_index()
            long = long.merge(long_adj, on=["date", "symbol"], how="left")
            order = {"qfq": 0, "hfq": 1}
            long["_adj_rank"] = long["adjust"].map(order).fillna(2)
            long = (
                long.sort_values(["symbol", "date", "_adj_rank"])
                .drop_duplicates(subset=["symbol", "date"], keep="first")
                .drop(columns=["_adj_rank"])
            )
        long["change_pct"] = long["change_pct"].clip(-11.0, 11.0)
        long = long[long["date"] <= pd.Timestamp(end_date)]
        # 仅保留候选区间 (change_pct >= weak_threshold)
        cand = long[long["change_pct"] >= self.weak_threshold].sort_values(
            ["symbol", "date"]
        )
        cand["next_return"] = cand.groupby("symbol")["change_pct"].shift(-1)
        with_next = cand.dropna(subset=["next_return"]).copy()
        with_next["date"] = pd.to_datetime(with_next["date"])
        is_strong = with_next["change_pct"] >= self.strong_threshold
        is_weak = (with_next["change_pct"] >= self.weak_threshold) & (
            with_next["change_pct"] < self.strong_threshold
        )
        with_next["_strong_prem"] = with_next["next_return"].where(is_strong)
        with_next["_weak_prem"] = with_next["next_return"].where(is_weak)
        grouped = (
            with_next.groupby("date")
            .agg(
                strong_prem=("_strong_prem", "mean"),
                weak_prem=("_weak_prem", "mean"),
                strong_count=("_strong_prem", "count"),
                weak_count=("_weak_prem", "count"),
            )
            .reset_index()
        )
        df = (
            grouped[(grouped["strong_count"] >= 3) & (grouped["weak_count"] >= 3)]
            .sort_values("date")
            .reset_index(drop=True)
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for _, row in df.iterrows():
            spread = row["strong_prem"] - row["weak_prem"]
            direction = "long" if spread > 0 else "short"
            strength = min(abs(spread) / 2.0, 1.0)
            signals.append(
                {
                    "date": str(row["date"])[:10],
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "spread_pct": round(float(spread), 4),
                        "strong_prem": round(float(row["strong_prem"]), 4),
                        "weak_prem": round(float(row["weak_prem"]), 4),
                        "n_strong": int(row["strong_count"]),
                        "n_weak": int(row["weak_count"]),
                    },
                }
            )

        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# Sentiment Cycle — S4 Dragon Tiger Sentiment Signal
# ═══════════════════════════════════════════════════════════════


@SignalRegistry.register
class DragonTigerSentimentSignal(SignalBase):
    """S4: 龙虎榜情绪信号 — 涨停相关龙虎榜净买入.

    核心逻辑: 涨停相关(涨幅/涨停原因)的龙虎榜净买入高 → 市场情绪热.
    """

    name = "dragon_tiger_sentiment"
    signal_type = "sentiment_cycle"
    timeframe = "daily"
    description = "S4 龙虎榜情绪 — 涨停相关净买入"
    tags = ["sentiment_cycle", "smart_money", "dragon_tiger"]

    def __init__(self, min_net_amount: float = 1e6, data_source=None):
        super().__init__(data_source)
        self.min_net_amount = min_net_amount

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        # 通过 FactorCache 加载 dragon_tiger 按日分区的元面板
        panels = FactorCache().load_meta_panel(
            "dragon_tiger",
            "2015-01-01",
            end_date,
            ignore_partition=True,
        )
        if not isinstance(panels, dict) or not panels:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        rows: list[pd.DataFrame] = []
        for _dt, df_dt in panels.items():
            if df_dt is None or df_dt.empty:
                continue
            if "net_amount" not in df_dt.columns:
                continue
            sub = df_dt[
                ["date", "net_amount"]
                + (["reason"] if "reason" in df_dt.columns else [])
            ].copy()
            if "reason" in sub.columns:
                sub = sub[
                    sub["reason"]
                    .astype(str)
                    .str.contains("涨幅|涨停", regex=True, na=False)
                ]
            if not sub.empty:
                sub["date"] = pd.to_datetime(sub["date"])
                rows.append(sub)
        if not rows:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        all_df = pd.concat(rows, ignore_index=True)
        all_df = all_df[all_df["date"] <= pd.Timestamp(end_date)]
        df = (
            all_df.groupby("date", as_index=False)
            .agg(
                total_net=("net_amount", "sum"),
                n_records=("net_amount", "count"),
                n_positive=("net_amount", lambda s: int((s > 0).sum())),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for _, row in df.iterrows():
            net = row["total_net"]
            if net > self.min_net_amount:
                direction = "bullish"
            elif net < -self.min_net_amount:
                direction = "bearish"
            else:
                direction = "neutral"
            max_abs = max(abs(net), abs(self.min_net_amount))
            strength = min(abs(net) / max_abs, 1.0) if max_abs > 0 else 0.5
            signals.append(
                {
                    "date": str(row["date"])[:10],
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "total_net_yuan": round(float(net), 2),
                        "n_records": int(row["n_records"]),
                        "positive_ratio": round(
                            float(row["n_positive"] / max(row["n_records"], 1)), 4
                        ),
                    },
                }
            )
        return pd.DataFrame(signals)


__all__ = [
    "BelowNetRatioSignal",
    "CrowdingRatioSignal",
    "DragonTigerSentimentSignal",
    "FedModelSignal",
    "GISISignal",
    "GrahamIndexSignal",
    "NewHighRatioSignal",
    "PremiumTimingSignal",
    "SealQualitySignal",
    "compute_below_net_ratio",
    "compute_crowding_ratio",
    "compute_fed_model",
    "compute_gisi",
    "compute_graham_index",
    "compute_new_high_ratio",
    "get_all_sentiment_indicators",
]
