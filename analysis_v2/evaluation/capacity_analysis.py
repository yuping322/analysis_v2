"""
因子容量 / AUM 衰减分析

估算随着资金规模增大，因子表现的衰减曲线。
使用 Almgren-Chriss 市场冲击模型 + 参与率假设。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.core.types import BacktestResult

logger = logging.getLogger(__name__)


@dataclass
class CapacityAnalysis:
    """
    策略容量分析结果

    max_capacity_aum: Sharp 降为 0 时的 AUM
    capacity_at_half_sharpe: Sharpe 减半时的 AUM
    sharpe_decay_curve: 不同 AUM 下的 Sharpe 估计
    """

    strategy_name: str
    current_aum: float = 100_000_000
    max_capacity_aum: float = 0.0
    capacity_at_half_sharpe: float = 0.0
    sharpe_decay_curve: pd.DataFrame | None = None
    base_sharpe: float = 0.0
    avg_turnover: float = 0.0
    market_impact_params: dict[str, float] | None = None
    details: dict[str, float] | None = None


def _estimate_adv(ohlcv: pd.DataFrame) -> float:
    if "amount" in ohlcv.columns:
        return float(ohlcv["amount"].mean())
    if "volume" in ohlcv.columns and "close" in ohlcv.columns:
        return float((ohlcv["volume"] * ohlcv["close"]).mean())
    if "close" in ohlcv.columns and "high" in ohlcv.columns:
        return float(ohlcv["close"].mean() * 1e6)
    return 1e9


def _estimate_annual_vol(ohlcv: pd.DataFrame, default_vol: float) -> float:
    if "close" not in ohlcv.columns:
        return default_vol
    daily_ret = ohlcv["close"].pct_change().dropna()
    return float(daily_ret.std() * np.sqrt(252))


def estimate_strategy_capacity(
    backtest_result: BacktestResult,
    ohlcv: pd.DataFrame,
    participation_rates: list[float] | None = None,
    annual_volatility: float = 0.25,
) -> CapacityAnalysis:
    """
    估计策略容量: 不同参与率下的 Sharpe 衰减。

    原理:
    1. 从回测结果获取基础 Sharpe 和换手率
    2. 对不同 AUM, 计算每日交易量 → 参与率 → 市场冲击 → 调整后 Sharpe
    3. Sharpe ≈ base_sharpe - impact_cost_annual * lambda

    Args:
        backtest_result: 回测结果
        ohlcv: 日度 OHLCV 数据 (至少含 close, volume, 或成交额)
        participation_rates: 测试的参与率范围 (默认 1%-50%)
        annual_volatility: 策略年化波动率

    Returns:
        CapacityAnalysis
    """
    if participation_rates is None:
        participation_rates = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]

    strategy_name = backtest_result.run_config.get("factor_name", "strategy")
    base_sharpe = backtest_result.sharpe_ratio
    turnover = backtest_result.metrics.get("avg_turnover", 0.0)

    if turnover == 0:
        turnover = 0.05

    adv = _estimate_adv(ohlcv)
    annual_vol = _estimate_annual_vol(ohlcv, annual_volatility)

    daily_vol = annual_vol / np.sqrt(252)

    results = []
    aum_candidates = []
    half_sharpe_aum = 0.0
    max_capacity_aum = 0.0

    for pr in participation_rates:
        daily_trade_capacity = adv * pr
        impact = daily_vol * np.sqrt(pr)
        daily_impact_cost = impact * 2
        if turnover > 0:
            annual_impact_cost = daily_impact_cost * turnover * 252
        else:
            annual_impact_cost = daily_impact_cost * 252

        aum = daily_trade_capacity / max(turnover, 0.001)

        base_annual_return = base_sharpe * annual_vol
        net_annual_return = base_annual_return - annual_impact_cost
        adjusted_sharpe = net_annual_return / max(annual_vol, 0.01)

        results.append(
            {
                "participation_rate": pr,
                "aum": aum,
                "daily_trade_capacity": daily_trade_capacity,
                "one_way_impact": impact,
                "annual_impact_cost": annual_impact_cost,
                "adjusted_sharpe": max(adjusted_sharpe, 0.0),
                "sharpe_decay_pct": max(
                    0, 1 - adjusted_sharpe / max(base_sharpe, 0.01)
                ),
            }
        )

        aum_candidates.append(aum)

        if adjusted_sharpe <= base_sharpe * 0.5:
            half_sharpe_aum = aum if half_sharpe_aum == 0 else half_sharpe_aum

        if adjusted_sharpe <= 0.0:
            max_capacity_aum = (
                aum if max_capacity_aum == 0 else min(max_capacity_aum, aum)
            )

    if max_capacity_aum == 0 and aum_candidates:
        max_capacity_aum = max(aum_candidates) * 2

    decay_curve = pd.DataFrame(results)

    return CapacityAnalysis(
        strategy_name=strategy_name,
        current_aum=100_000_000,
        max_capacity_aum=float(max_capacity_aum),
        capacity_at_half_sharpe=float(half_sharpe_aum),
        sharpe_decay_curve=decay_curve,
        base_sharpe=float(base_sharpe),
        avg_turnover=float(turnover),
        market_impact_params={
            "annual_volatility": float(annual_vol),
            "daily_volatility": float(daily_vol),
        },
        details={
            "adv": float(adv),
            "base_annual_return": float(base_sharpe * annual_vol),
        },
    )


def estimate_trade_capacity_from_factor(
    factor_panel: pd.DataFrame,
    adv_data: pd.DataFrame | None = None,
    participation_rate: float = 0.1,
) -> pd.Series:
    """
    从因子面板估算每只股票的容量。

    对于每个股票 (column), 计算:
    - 在指定参与率下可以交易的最大金额
    - 可容纳的最大 AUM

    Args:
        factor_panel: date x symbol factor data
        adv_data: date x symbol ADV data
            (if None, uses 1% of abs factor value as proxy)
        participation_rate: 每日参与率上限

    Returns:
        pd.Series: 每只股票的容量 (symbol → AUM)
    """
    if adv_data is None:
        adv_est = factor_panel.abs().mean() * 1e6
    else:
        adv_est = adv_data.mean()

    return adv_est * participation_rate


def strategy_concentration_risk(
    backtest_result: BacktestResult,
    _top_n: int = 5,
) -> dict[str, float]:
    """
    策略集中度风险分析。

    检查:
    - Top N 股票权重占比
    - HHI (Herfindahl-Hirschman Index)
    - 最大单票权重

    Returns:
        dict with concentration metrics
    """
    holdings = backtest_result.metrics if hasattr(backtest_result, "metrics") else {}

    return {
        "hhi": holdings.get("avg_hhi", 0.0),
        "top5_weight": holdings.get("top5_weight", 0.0),
        "max_single_weight": holdings.get("max_weight", 0.0),
        "effective_n": 1.0 / max(holdings.get("avg_hhi", 0.1), 0.001),
    }
