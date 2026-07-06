"""backtest.py — 向量化回测引擎

特性：
- T 日建信号 → T+1 日成交（无前视）
- 双边 16bp 成本（8bp 单边，符合国内主流券商费率）
- 支持 long-only / long-short / market-neutral
- 日频调仓或 N 日调仓（持有 N 天）
- 输出 metrics: Sharpe / 年化 / MaxDD / 胜率 / 换手 / 月度收益 / 资金曲线

不重新实现：复用 analysis_v2 的 BACKTEST 设施思路（参考 backtesting/strategies/templates.py）
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    rebalance_days: int = 5  # 调仓周期（天）
    top_n: int = 30  # 持仓数（long-only 模式下）
    commission_bps: float = 8.0  # 单边手续费（bp）
    slippage_bps: float = 0.0  # 滑点（bp，可后续加）
    side: str = "long_only"  # long_only / long_short
    risk_free_rate: float = 0.02  # 无风险利率
    long_pct: float = 0.20  # long-short 模式下多仓分位
    short_pct: float = 0.20  # long-short 模式下空仓分位
    cash_floor: float = 0.0  # 现金下限（regime 控仓用，0=全仓 1=空仓）


@dataclass
class BacktestResult:
    strategy_name: str
    pnl: pd.DataFrame
    positions: pd.DataFrame
    metrics: dict
    regime_exposure: Optional[dict] = None
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "metrics": self.metrics,
            "regime_exposure": self.regime_exposure,
            "config": self.config,
        }


def vectorized_backtest(
    signal: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: BacktestConfig,
    strategy_name: str = "backtest",
    cash_pct: pd.Series | None = None,
    regime_labels: pd.Series | None = None,
) -> BacktestResult:
    """向量化回测主入口。

    Args:
        signal: 每日 × 每股 的信号分数（高 = 多，低 = 空）
        returns: 每日 × 每股 的 T+1 日收益率
        cfg: 回测参数
        strategy_name: 策略名
        cash_pct: 每日防守仓位（1=空仓 0=全仓），用于 regime 控仓
        regime_labels: 每日市场状态（用于事后归因）

    Returns:
        BacktestResult
    """
    # 1. 对齐索引/列
    common_dates = signal.index.intersection(returns.index)
    signal = signal.loc[common_dates]
    returns = returns.loc[common_dates]
    common_cols = signal.columns.intersection(returns.columns)
    signal = signal[common_cols]
    returns = returns[common_cols]

    if cash_pct is None:
        cash_pct = pd.Series(0.0, index=common_dates)
    else:
        cash_pct = cash_pct.reindex(common_dates).ffill().fillna(0.0)

    # 2. 选择调仓日（每 N 个交易日一次）
    is_rebalance = pd.Series(False, index=common_dates)
    is_rebalance.iloc[::cfg.rebalance_days] = True

    # 3. 在每个调仓日构建目标持仓权重
    holdings = pd.DataFrame(0.0, index=common_dates, columns=common_cols)

    for d in common_dates[is_rebalance]:
        if d not in signal.index:
            continue
        sig_d = signal.loc[d].dropna()
        if len(sig_d) == 0:
            continue

        if cfg.side == "long_short":
            # 分位法选多空
            q_long = sig_d.quantile(1.0 - cfg.long_pct)
            q_short = sig_d.quantile(cfg.short_pct)
            long_syms = sig_d[sig_d >= q_long].index
            short_syms = sig_d[sig_d <= q_short].index
            # 等权
            n_long, n_short = len(long_syms), len(short_syms)
            if n_long > 0:
                holdings.loc[d, long_syms] = 1.0 / n_long
            if n_short > 0:
                holdings.loc[d, short_syms] = -1.0 / n_short
            # 多空市场中性下总敞口归零（多空各 1.0）
        else:
            # long-only: 取 top N 等权
            top_syms = sig_d.sort_values(ascending=False).head(cfg.top_n).index
            holdings.loc[d, top_syms] = 1.0 / len(top_syms)

    # 4. 控仓 cash_pct 缩放持仓（regime 防御）
    gross = holdings.sum(axis=1).abs()
    scale = (1.0 - cash_pct).clip(lower=0.0)
    holdings = holdings.mul(scale, axis=0)

    # 5. 持仓 forward-fill 到下一调仓日
    positions = holdings.copy()
    positions[~is_rebalance] = np.nan
    positions = positions.ffill().fillna(0.0)

    # 6. 每日 PnL = 昨日持仓 × 今日收益
    positions_lagged = positions.shift(1).fillna(0.0)
    daily_pnl = (positions_lagged * returns).sum(axis=1)

    # 7. 交易成本：持仓变动 × 成本率
    turnover = (positions - positions.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost_bps = cfg.commission_bps + cfg.slippage_bps  # 单边
    cost = turnover * cost_bps / 10000.0
    daily_pnl_net = daily_pnl - cost

    # 8. 计算 metrics
    pnl_df = pd.DataFrame({
        "gross": daily_pnl,
        "cost": cost,
        "net": daily_pnl_net,
    })

    metrics = compute_metrics(pnl_df["net"], positions, turnover, cfg)

    # 9. Regime 归因（如果提供）
    regime_exp = None
    if regime_labels is not None:
        regime_exp = _regime_attribution(
            pnl_df["net"], regime_labels, positions_lagged, returns
        )

    return BacktestResult(
        strategy_name=strategy_name,
        pnl=pnl_df,
        positions=positions,
        metrics=metrics,
        regime_exposure=regime_exp,
        config=asdict(cfg),
    )


def compute_metrics(
    net_pnl: pd.Series,
    positions: pd.DataFrame,
    turnover: pd.Series,
    cfg: BacktestConfig,
) -> dict:
    """核心绩效指标。"""
    n_days = len(net_pnl)
    if n_days < 5:
        return {}

    cumulative = (1 + net_pnl).cumprod()
    total_ret = cumulative.iloc[-1] - 1.0
    annual_ret = (1 + total_ret) ** (252.0 / n_days) - 1.0
    daily_vol = net_pnl.std()
    annual_vol = daily_vol * np.sqrt(252)
    sharpe = (net_pnl.mean() / daily_vol * np.sqrt(252)) if daily_vol > 0 else 0.0
    sharpe_excess = sharpe - cfg.risk_free_rate / max(annual_vol, 1e-9)

    # 最大回撤
    cum_max = cumulative.cummax()
    drawdown = (cumulative - cum_max) / cum_max
    max_dd = drawdown.min()

    # 胜率
    win_rate = (net_pnl > 0).mean()

    # 换手（年化）
    avg_turnover = turnover.mean()
    annual_turnover = avg_turnover * 252

    # Calmar
    calmar = annual_ret / abs(max_dd) if max_dd < 0 else 0.0

    return {
        "n_days": n_days,
        "total_return": float(total_ret),
        "annual_return": float(annual_ret),
        "annual_volatility": float(annual_vol),
        "sharpe_ratio": float(sharpe),
        "sharpe_excess": float(sharpe_excess),
        "max_drawdown": float(max_dd),
        "win_rate": float(win_rate),
        "avg_turnover_per_day": float(avg_turnover),
        "annual_turnover": float(annual_turnover),
        "calmar_ratio": float(calmar),
        "total_cost": float(turnover.sum() * (cfg.commission_bps + cfg.slippage_bps) / 10000.0),
    }


def _regime_attribution(
    net_pnl: pd.Series,
    regime_labels: pd.Series,
    positions: pd.DataFrame,
    returns: pd.DataFrame,
) -> dict:
    """按 regime 切分 PnL：每个状态的样本天数 / 平均日收益 / 胜率 / 多头暴露。"""
    aligned = regime_labels.reindex(net_pnl.index).ffill().fillna("sideways")
    out = {}
    for reg in ["bull", "bear", "sideways", "high_vol"]:
        mask = aligned == reg
        n_days = int(mask.sum())
        if n_days == 0:
            out[reg] = {"n_days": 0, "avg_daily_bps": 0.0, "win_rate": 0.0,
                        "gross_exposure": 0.0, "contrib_pct": 0.0}
            continue
        sub_pnl = net_pnl[mask]
        gross = positions[mask].abs().sum(axis=1).mean()
        total = net_pnl.sum()
        sub_total = sub_pnl.sum()
        out[reg] = {
            "n_days": n_days,
            "avg_daily_bps": float(sub_pnl.mean() * 10000),
            "win_rate": float((sub_pnl > 0).mean()),
            "gross_exposure": float(gross),
            "contrib_pct": float(sub_total / total if total != 0 else 0),
        }
    return out


def equal_weight_benchmark(
    returns: pd.DataFrame,
    cfg: BacktestConfig,
) -> pd.Series:
    """等权基准 PnL：全市场等权日频再平衡（用于对比）。"""
    market_pnl = returns.mean(axis=1)
    return market_pnl
