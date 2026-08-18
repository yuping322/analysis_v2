"""Unified backtest runner.

Usage:
    runner = BacktestRunner()
    result = runner.run(
        ohlcv=ohlcv,
        factor=factor_panel,
        config=BacktestConfig(),
    )
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.engine import single_factor_backtest as _quantile_backtest
from analysis_v2.backtesting.types import (
    BacktestConfig,
    BenchmarkComparison,
    TradeAnalysis,
    UnifiedBacktestResult,
)


def compute_var_capped_size(
    returns_panel,
    var_horizon_days: int = 5,
    var_confidence: float = 0.95,
    max_position_pct: float = 0.10,
    budget_pct: float = 0.02,
):
    """Cap a position size so 1-day ``var_confidence`` VaR over ``var_horizon_days``
    consumes at most ``budget_pct`` of portfolio NAV.

    Returns ``None`` when no signal can be derived (empty input or no negative VaR).
    Otherwise returns a float in ``(0, max_position_pct]``.
    """
    if returns_panel is None or len(returns_panel) < var_horizon_days + 1:
        return None
    if isinstance(returns_panel, pd.DataFrame):
        rets = returns_panel.rolling(var_horizon_days).sum().dropna(how="all")
    else:
        rets = returns_panel
    if rets.empty:
        return None
    var_95 = float(rets.stack().quantile(1.0 - var_confidence))  # noqa: PD013
    if var_95 >= 0 or np.isnan(var_95):
        return max_position_pct
    return float(min(max_position_pct, budget_pct / abs(var_95)))


def apply_industry_limit(weights, industry_map, limit_pct: float = 0.05):
    """Scale down any industry whose aggregate exposure exceeds ``limit_pct``.

    ``weights`` is a dict ``{symbol: weight}`` (may be 0/1-style or fractional).
    ``industry_map`` is a dict ``{symbol: industry}``. Returns the modified
    weights dict (mutated copy).
    """
    if not weights or not industry_map:
        return weights
    out = dict(weights)
    by_industry = defaultdict(float)
    for sym, w in out.items():
        by_industry[industry_map.get(sym, "Other")] += float(w)
    for ind, exp in by_industry.items():
        if exp > limit_pct:
            scale = limit_pct / exp
            for sym in out:
                if industry_map.get(sym, "Other") == ind:
                    out[sym] *= scale
    return out


def _factor_to_signal_mask(factor, n_quantiles: int = 5, direction: str = "long"):
    """Convert a (date × symbol) factor panel to a boolean signal mask for sparse engine."""
    if factor is None or factor.empty:
        return pd.DataFrame()
    if not isinstance(factor, pd.DataFrame):
        factor = (
            factor.unstack("symbol")
            if isinstance(factor.index, pd.MultiIndex)
            else factor.to_frame()
        )
    ranked = factor.rank(axis=1, pct=True)
    if direction == "both":
        return (
            (ranked >= (n_quantiles - 1) / n_quantiles) | (ranked <= 1.0 / n_quantiles)
        ).fillna(False)
    if direction == "short":
        return (ranked <= 1.0 / n_quantiles).fillna(False)
    return (ranked >= (n_quantiles - 1) / n_quantiles).fillna(False)


logger = logging.getLogger(__name__)


class BacktestRunner:
    """统一回测入口。

    内部路由逻辑:
    - factor is not None   → 分档回测 (原 engine.py)
    - signals is not None  → 稀疏信号回测 (原 sparse_signal.py)
    - signal_list not None → daily_hold 回测

    所有路径输出统一为 UnifiedBacktestResult。
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def run(
        self,
        ohlcv: pd.DataFrame,
        *,
        factor: pd.DataFrame | None = None,
        signals: pd.DataFrame | None = None,
        signal_list: dict[str, list[str]] | None = None,
        config: BacktestConfig | None = None,
        benchmark: pd.Series | None = None,
        n_quantiles: int = 5,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """统一回测入口。

        根据输入类型内部分发到不同的后端引擎。
        """
        cfg = config or self.config

        # Engine switch: if cfg.engine == "sparse" and factor is provided,
        # convert factor → signal mask and use sparse backtest.
        if cfg.engine == "sparse" and factor is not None:
            direction = kwargs.pop("direction", "long")
            mask = _factor_to_signal_mask(factor, n_quantiles, direction)
            return self._run_sparse_backtest(
                ohlcv,
                mask,
                cfg,
                benchmark,
                factor=factor,
                n_quantiles=n_quantiles,
                direction=direction,
                **kwargs,
            )

        if factor is not None:
            return self._run_quantile_backtest(
                ohlcv, factor, cfg, benchmark, n_quantiles, **kwargs
            )
        if signals is not None:
            return self._run_sparse_backtest(ohlcv, signals, cfg, benchmark, **kwargs)
        if signal_list is not None:
            return self._run_daily_hold_backtest(
                ohlcv, signal_list, cfg, benchmark, **kwargs
            )
        msg = "Must provide one of: factor, signals, signal_list"
        raise ValueError(msg)

    @staticmethod
    def _cost_kwargs(config: BacktestConfig) -> dict[str, Any]:
        """``single_factor_backtest`` 的统一成本/执行假设。

        分档路径和稀疏路径都必须经由这里取值，否则同一个 ``BacktestConfig``
        会因为 ``engine`` 不同而落到不同的成本假设上（稀疏路径此前完全没有
        转发 ``stamp_tax`` / ``t_plus_1``，静默退回引擎默认值）。
        ``rebalance_freq`` **不**在此列：它会在信号生成前重采样 factor 面板，
        与稀疏引擎自带的 ``signal_mask`` / ``holding_days`` 择时语义冲突，
        因此仍由各路径自行决定。
        """
        return {
            "initial_capital": config.initial_capital,
            "commission": config.commission,
            "slippage": config.slippage,
            "stamp_tax": config.stamp_tax,
            "stamp_tax_direction": config.stamp_tax_direction,
            "enforce_t_plus_1": config.t_plus_1,
            "risk_free_rate": config.risk_free_rate,
        }

    @staticmethod
    def _apply_risk_overlays(
        ohlcv: pd.DataFrame,
        config: BacktestConfig,
        kwargs: dict[str, Any],
    ) -> None:
        """就地把 VaR 仓位上限和行业敞口上限写进 ``kwargs``。

        两者都是与引擎无关的风控开关，分档/稀疏两条路径必须一致地应用。
        """
        # ── VaR-driven position cap (Phase 2.11) ──
        if "size" not in kwargs:
            kwargs["size"] = 0.1
        if config.var_confidence > 0:
            try:
                if isinstance(ohlcv.index, pd.MultiIndex) and "close" in ohlcv.columns:
                    rets = ohlcv["close"].unstack(level="symbol").pct_change()
                elif "close" in getattr(ohlcv, "columns", []):
                    rets = ohlcv[["close"]].pct_change()
                else:
                    rets = None
                if rets is not None:
                    cap = compute_var_capped_size(
                        rets,
                        var_horizon_days=config.var_horizon_days,
                        var_confidence=config.var_confidence,
                        max_position_pct=config.var_max_position_pct,
                        budget_pct=config.var_budget_pct,
                    )
                    if cap is not None:
                        kwargs["size"] = min(float(kwargs["size"]), float(cap))
            except Exception as exc:
                logger.debug("VaR cap compute failed (non-fatal): %s", exc)

        # ── Phase 2.10: thread industry limit into engine ──
        if config.industry_limit_pct > 0 and "industry_limit_pct" not in kwargs:
            kwargs["industry_limit_pct"] = config.industry_limit_pct

    def _run_quantile_backtest(
        self,
        ohlcv: pd.DataFrame,
        factor: pd.DataFrame,
        config: BacktestConfig,
        benchmark: pd.Series | None = None,
        n_quantiles: int = 5,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """分档回测，适配 single_factor_backtest 的输出。

        Applies VaR cap on ``size`` when ``config.var_confidence`` is set and
        the ohlcv panel has enough history to compute a returns matrix.
        """
        self._apply_risk_overlays(ohlcv, config, kwargs)

        result = _quantile_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name=kwargs.pop("factor_name", "factor"),
            n_quantiles=n_quantiles,
            rebalance_freq=config.rebalance_freq,
            benchmark=benchmark,
            **self._cost_kwargs(config),
            **kwargs,
        )

        return self._to_unified_result(result, config)

    def _run_sparse_backtest(
        self,
        ohlcv: pd.DataFrame,
        signals: pd.DataFrame,
        config: BacktestConfig,
        benchmark: pd.Series | None = None,
        factor: pd.DataFrame | pd.Series | None = None,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """稀疏信号回测：包装 sparse_signal.py::run_sparse_backtest。

        run_sparse_backtest 内部委托给 single_factor_backtest 做排序/分档，
        因此需要一个 factor（不只是 signals 掩码）。``signals is not None``
        直接调用路径（BacktestRunner.run(signals=...)）目前没有可用的
        factor 语义，还未接入——明确报错而不是静默返回空结果。

        vectorbt 缺失时直接抛 ImportError（与分档路径一致），不再返回空结果：
        用 try/except 包住整个引擎调用会连引擎内部任何一处懒加载失败一起
        吞掉，把"少装了一个依赖"变成"回测跑出了空曲线"。
        """
        if factor is None:
            msg = (
                "_run_sparse_backtest requires `factor` to drive quantile "
                "ranking (run_sparse_backtest delegates to "
                "single_factor_backtest). BacktestRunner.run(signals=...) "
                "without a factor is not wired up yet."
            )
            raise NotImplementedError(msg)

        from analysis_v2.backtesting.sparse_signal import (
            VECTORBT_AVAILABLE,
        )
        from analysis_v2.backtesting.sparse_signal import (
            run_sparse_backtest as _sparse_backtest,
        )

        if not VECTORBT_AVAILABLE:
            msg = (
                "engine='sparse' requires vectorbt (run_sparse_backtest "
                "delegates to single_factor_backtest). "
                "Run: pip install analysis_v2[backtesting]"
            )
            raise ImportError(msg)

        self._apply_risk_overlays(ohlcv, config, kwargs)

        result = _sparse_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name=kwargs.pop("factor_name", "factor"),
            signal_mask=signals,
            n_quantiles=kwargs.pop("n_quantiles", 5),
            direction=kwargs.pop("direction", "long"),
            benchmark=benchmark,
            **self._cost_kwargs(config),
            **kwargs,
        )
        return self._to_unified_result(result, config)

    def _run_daily_hold_backtest(
        self,
        ohlcv: pd.DataFrame,
        signal_list: dict[str, list[str]],
        config: BacktestConfig,
        benchmark: pd.Series | None = None,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """Daily holding 回测：包装 sparse_signal.py::daily_hold_backtest（纯 Python，不需要 vectorbt）。"""
        from analysis_v2.backtesting.data_prep import prepare_close
        from analysis_v2.backtesting.sparse_signal import (
            daily_hold_backtest as _hold_backtest,
        )

        close = prepare_close(ohlcv)
        result = _hold_backtest(
            close=close,
            signals=signal_list,
            initial_capital=config.initial_capital,
            commission_rate=config.commission,
            stamp_tax_rate=config.stamp_tax,
            benchmark=benchmark,
            risk_free_rate=config.risk_free_rate,
            enforce_t_plus_1=config.t_plus_1,
            **kwargs,
        )
        return self._to_unified_result(result, config)

    def _to_unified_result(
        self,
        raw_result: Any,
        config: BacktestConfig,
    ) -> UnifiedBacktestResult:
        """Adapter: 将各种引擎的原始输出统一转换为 UnifiedBacktestResult。"""
        from analysis_v2.backtesting.metrics import calculate_metrics

        if isinstance(raw_result, dict):
            raw = raw_result
        elif hasattr(raw_result, "__dict__"):
            raw = raw_result.__dict__
        else:
            raw = {}

        equity = raw.get("equity_curve", raw.get("equity", pd.Series(dtype=float)))
        if isinstance(equity, list):
            equity = pd.Series(equity)
        if isinstance(equity, pd.Series) and not equity.empty:
            returns = equity.pct_change().fillna(0)
        else:
            returns = raw.get("daily_returns", pd.Series(dtype=float))
        if isinstance(returns, list):
            returns = pd.Series(returns)

        metrics = calculate_metrics(
            returns=returns,
            risk_free_rate=config.risk_free_rate,
        )

        benchmark_comp = None
        if hasattr(raw_result, "benchmark_comparison"):
            bm = raw_result.benchmark_comparison
            if hasattr(bm, "alpha"):
                benchmark_comp = BenchmarkComparison(
                    alpha=getattr(bm, "alpha", 0.0),
                    beta=getattr(bm, "beta", 0.0),
                    information_ratio=getattr(bm, "information_ratio", 0.0),
                    tracking_error=getattr(bm, "tracking_error", 0.0),
                    up_capture=getattr(bm, "up_capture", 0.0),
                    down_capture=getattr(bm, "down_capture", 0.0),
                )

        trade_analysis = None
        if hasattr(raw_result, "trade_analysis"):
            ta = raw_result.trade_analysis
            if hasattr(ta, "total_trades"):
                trade_analysis = TradeAnalysis(
                    total_trades=getattr(ta, "total_trades", 0),
                    win_count=getattr(ta, "win_count", 0),
                    loss_count=getattr(ta, "loss_count", 0),
                    win_rate=getattr(ta, "win_rate", 0.0),
                )

        return UnifiedBacktestResult(
            equity_curve=equity if isinstance(equity, pd.Series) else pd.Series(equity),
            daily_returns=returns,
            total_return=metrics.total_return,
            annual_return=metrics.annual_return,
            volatility=metrics.volatility,
            sharpe_ratio=metrics.sharpe_ratio,
            sortino_ratio=metrics.sortino_ratio,
            calmar_ratio=metrics.calmar_ratio,
            max_drawdown=metrics.max_drawdown,
            win_rate=metrics.win_rate,
            turnover=metrics.turnover_ratio,
            var_95=metrics.var_95,
            cvar_95=metrics.cvar_95,
            profit_factor=metrics.profit_factor,
            benchmark=benchmark_comp,
            trade_analysis=trade_analysis,
            config=config,
        )
