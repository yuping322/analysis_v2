"""BacktestAdapter — wraps analysis_v2.backtesting as a platform Component.

Replaces the redundant LongOnlyBacktest / LongOnlyBacktestComponent / RollingBacktestComponent
with a thin adapter that delegates to the canonical backtesting module.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle

logger = logging.getLogger(__name__)


class BacktestAdapter(ComponentBase):
    """Adapter: runs backtesting.FactorStrategyConfig via platform Component interface.

    Reads ``factor_panel`` (or ``scores``) and ``close_panel`` from Context,
    delegates to ``analysis_v2.backtesting.run_factor_strategy_backtest()``.

    Usage::

        adapter = BacktestAdapter(top_k=30, rebalance="weekly", cost_bp=0.8)
        result_df = adapter(ctx)  # returns metrics DataFrame
    """

    meta = ComponentMeta(
        name="backtest_adapter",
        category="backtest",
        lifecycle=Lifecycle.CORE,
        depends_on=(),
        description="Delegates to canonical analysis_v2.backtesting module",
    )

    def __init__(
        self,
        top_k: int = 30,
        rebalance: str = "weekly",
        cost_bp: float = 0.8,
        min_stocks: int = 10,
    ):
        self.top_k = top_k
        self.rebalance = rebalance
        self.cost_bp = cost_bp
        self.min_stocks = min_stocks

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.backtesting import (
            FactorStrategyConfig,
            run_factor_strategy_backtest,
        )

        try:
            factor_panel = ctx.panel("factor_panel")
            close_panel = ctx.panel("close_panel")
        except KeyError:
            logger.exception("BacktestAdapter needs 'factor_panel' and 'close_panel'")
            return pd.DataFrame()

        commission = self.cost_bp / 10000
        slippage = self.cost_bp / 10000

        config = FactorStrategyConfig(
            top_k=self.top_k,
            direction="long",
            rebalance=self.rebalance,
            commission=commission,
            slippage=slippage,
            min_names=self.min_stocks,
        )
        bt_result = run_factor_strategy_backtest(
            close_panel=close_panel,
            factor_panel=factor_panel,
            config=config,
        )
        r = bt_result.result
        return pd.DataFrame(
            [
                {
                    "total_return": r.total_return,
                    "annual_return": r.annual_return,
                    "sharpe_ratio": r.sharpe_ratio,
                    "max_drawdown": r.max_drawdown,
                    "calmar_ratio": r.calmar_ratio or 0.0,
                    "win_rate": r.win_rate,
                    "avg_turnover": bt_result.diagnostics.get("avg_turnover", 0.0),
                    "avg_names": bt_result.diagnostics.get("avg_names", 0.0),
                }
            ]
        )


class WalkForwardBacktestAdapter(ComponentBase):
    """Adapter: walk-forward backtest delegated to ``walk_forward_backtest()``.

    Wraps ``run_factor_strategy_backtest`` into the callback signature
    expected by ``walk_forward_backtest(ohlcv, factor, config, backtest_fn)``.
    """

    meta = ComponentMeta(
        name="walk_forward_backtest",
        category="backtest",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=(),
        description="Walk-forward backtest via canonical backtesting module",
    )

    def __init__(
        self,
        train_window: int = 504,
        test_window: int = 63,
        top_k: int = 30,
        cost_bp: float = 0.8,
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.top_k = top_k
        self.cost_bp = cost_bp

    def __call__(self, ctx: Context) -> pd.DataFrame:
        from analysis_v2.backtesting import (
            FactorStrategyConfig,
            run_factor_strategy_backtest,
        )
        from analysis_v2.backtesting.walk_forward import (
            WalkForwardConfig,
            walk_forward_backtest,
        )
        from analysis_v2.core.types import BacktestResult

        try:
            factor = ctx.panel("factor_panel")
            close = ctx.panel("close_panel")
        except KeyError:
            return pd.DataFrame()

        idx = factor.index.intersection(close.index).sort_values()
        cols = factor.columns.intersection(close.columns)
        f = factor.loc[idx, cols].sort_index()
        c = close.loc[idx, cols].sort_index()
        if len(f) < self.train_window + self.test_window:
            return pd.DataFrame()

        commission = self.cost_bp / 10000
        slippage = self.cost_bp / 10000

        n_windows = max(
            1,
            (len(f) - self.test_window) // self.test_window,
        )

        config = WalkForwardConfig(
            n_windows=n_windows,
            train_ratio=self.train_window / (self.train_window + self.test_window),
            min_train_days=self.train_window,
            min_test_days=self.test_window,
            expanding=False,
        )

        def wrap_backtest(
            ohlcv: pd.DataFrame, f_panel: pd.Series | pd.DataFrame, **kwargs
        ) -> BacktestResult:
            if isinstance(f_panel, pd.Series):
                f_wide = (
                    f_panel.unstack()
                    if isinstance(f_panel.index, pd.MultiIndex)
                    else f_panel.to_frame()
                )
            else:
                f_wide = f_panel
            if isinstance(ohlcv, pd.DataFrame) and "close" in ohlcv.columns:
                cp = ohlcv["close"]
            else:
                cp = ohlcv
            common_c = cp.columns.intersection(f_wide.columns)
            cfg = FactorStrategyConfig(
                top_k=kwargs.get("top_k", self.top_k),
                direction="long",
                rebalance="weekly",
                commission=commission,
                slippage=slippage,
                min_names=5,
            )
            bt = run_factor_strategy_backtest(
                close_panel=cp[common_c],
                factor_panel=f_wide[common_c],
                config=cfg,
            )
            return bt.result

        wf_result = walk_forward_backtest(c, f, config, wrap_backtest, top_k=self.top_k)

        rows: list[dict[str, Any]] = []
        for wr in wf_result.window_results:
            rows.append(
                {
                    "fold": wr["window_idx"],
                    "train_start": "",
                    "train_end": "",
                    "test_start": "",
                    "test_end": "",
                    "total_return": wr.get("out_of_sample_metrics", {}).get(
                        "total_return", 0
                    ),
                    "annual_return": 0.0,
                    "sharpe_ratio": wr.get("out_of_sample_metrics", {}).get(
                        "sharpe_ratio", 0
                    ),
                    "max_drawdown": wr.get("out_of_sample_metrics", {}).get(
                        "max_drawdown", 0
                    ),
                    "win_rate": 0.0,
                }
            )

        if wf_result.window_results:
            rows.append(
                {
                    "fold": "avg",
                    "train_start": "",
                    "train_end": "",
                    "test_start": "",
                    "test_end": "",
                    "total_return": wf_result.avg_oos_return,
                    "annual_return": 0.0,
                    "sharpe_ratio": wf_result.avg_oos_sharpe,
                    "max_drawdown": 0.0,
                    "win_rate": 0.0,
                    "stability_score": wf_result.stability_score,
                    "oos_sharpe_std": wf_result.oos_sharpe_std,
                }
            )

        return pd.DataFrame(rows) if rows else pd.DataFrame()
