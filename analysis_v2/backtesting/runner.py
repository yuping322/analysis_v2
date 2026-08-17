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

from analysis_v2.backtesting.data_prep import normalize_rebalance_freq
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
    by_industry: defaultdict[str, float] = defaultdict(float)
    for sym, w in out.items():
        by_industry[industry_map.get(sym, "Other")] += float(w)
    for ind, exp in by_industry.items():
        if exp > limit_pct:
            scale = limit_pct / exp
            for sym in out:
                if industry_map.get(sym, "Other") == ind:
                    out[sym] *= scale
    return out


def _rebalance_dates(index: pd.Index, rebalance_freq: str | None) -> pd.Index | None:
    """取每个调仓周期的最后一个交易日；``None`` / ``"D"`` 表示逐日。"""
    if not rebalance_freq or rebalance_freq.upper() == "D":
        return None
    idx = pd.DatetimeIndex(index)
    freq = normalize_rebalance_freq(rebalance_freq)
    picked = idx.to_series().groupby(pd.Grouper(freq=freq)).max().dropna()
    return pd.DatetimeIndex(picked.to_numpy())


def _factor_to_signal_mask(
    factor,
    n_quantiles: int = 5,
    direction: str = "long",
    rebalance_freq: str | None = None,
):
    """把 (date × symbol) 因子面板转成稀疏引擎用的布尔信号掩码。

    ``rebalance_freq`` 决定**哪些日期**允许出信号（周期内最后一个交易日），
    ``None`` / ``"D"`` 表示逐日。

    2026-08-17 加上 rebalance_freq 这一层。此前这个函数对**每一行**都取
    top 分位，于是掩码在时间上是满的——实测 20 个交易日出 20 天信号。而
    `SparseSignalGenerator.generate()` 只用掩码判断"这一天有没有信号"
    （`signal_mask.any(axis=1)`，逐 symbol 的信息直接丢掉），配上默认的
    `exit_on_new_signal=True`，等于每个交易日都建仓平仓——"稀疏信号引擎"
    实际跑的是日频调仓，与它的名字和用途都不符。

    **这会改变 engine="sparse" 的回测数值**（默认 config.rebalance_freq="M"，
    从每日调仓变成月末调仓）。是修复不是回归：分档路径一直是按
    rebalance_freq 调仓的，两条路径现在口径一致。

    影响面（2026-08-17 实测）：**仓库内没有任何生产代码设 `engine="sparse"`**，
    全部命中点都在 tests/ 里；`data_cache/` 下也没有任何引用 sparse 的
    json/parquet/csv 基线。也就是说这次数值变更没有需要重算的落盘产物。
    外部若有基于旧值的基线，需要重算。
    """
    if factor is None or factor.empty:
        return pd.DataFrame()
    if not isinstance(factor, pd.DataFrame):
        factor = factor.unstack("symbol") if isinstance(factor.index, pd.MultiIndex) else factor.to_frame()  # noqa: PD010
    ranked = factor.rank(axis=1, pct=True)
    if direction == "both":
        mask = ((ranked >= (n_quantiles - 1) / n_quantiles) | (ranked <= 1.0 / n_quantiles)).fillna(False)  # noqa: FBT003
    elif direction == "short":
        mask = (ranked <= 1.0 / n_quantiles).fillna(False)  # noqa: FBT003
    else:
        mask = (ranked >= (n_quantiles - 1) / n_quantiles).fillna(False)  # noqa: FBT003

    keep = _rebalance_dates(mask.index, rebalance_freq)
    if keep is not None:
        blanked = pd.DataFrame(False, index=mask.index, columns=mask.columns)  # noqa: FBT003
        hit = mask.index.intersection(keep)
        blanked.loc[hit] = mask.loc[hit]
        mask = blanked
    return mask


logger = logging.getLogger(__name__)


class BacktestRunner:
    """统一回测入口。

    内部路由逻辑:
    - factor is not None   → 分档回测 (原 engine.py)；
      ``config.engine == "sparse"`` 时改走稀疏信号回测
    - signal_list not None → daily_hold 回测

    ``signals=`` 参数目前**没有接线**：稀疏引擎底层是
    ``sparse_signal.run_sparse_backtest``，它要靠一个 factor 做排序分档，
    单给一张掩码没有可用语义。传 signals 而不传 factor 会抛
    ``NotImplementedError``（2026-08-16 之前是静默返回空结果）。

    所有路径输出统一为 UnifiedBacktestResult。
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def run(  # noqa: PLR0913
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
            mask = _factor_to_signal_mask(
                factor, n_quantiles, direction, rebalance_freq=cfg.rebalance_freq
            )
            return self._run_sparse_backtest(
                ohlcv, mask, cfg, benchmark,
                factor=factor, n_quantiles=n_quantiles, direction=direction, **kwargs,
            )

        if factor is not None:
            return self._run_quantile_backtest(ohlcv, factor, cfg, benchmark, n_quantiles, **kwargs)
        if signals is not None:
            return self._run_sparse_backtest(ohlcv, signals, cfg, benchmark, **kwargs)
        if signal_list is not None:
            return self._run_daily_hold_backtest(ohlcv, signal_list, cfg, benchmark, **kwargs)
        msg = "Must provide one of: factor, signals, signal_list"
        raise ValueError(msg)

    def _var_capped_size(
        self,
        ohlcv: pd.DataFrame,
        config: BacktestConfig,
        size: float | None,
    ) -> float:
        """按 config 的 VaR 预算给仓位上限打个盖（Phase 2.11）。

        2026-08-17 从 `_run_quantile_backtest` 里提出来共用：sparse 路径原先
        完全没有这一步，同一份 config 换个 engine= 就少了一层风控。算不出来
        （数据不够 / 没有 close 列 / VaR 非负）时按原样返回，不是致命错误。
        """
        base = 0.1 if size is None else float(size)
        if config.var_confidence <= 0:
            return base
        try:
            if isinstance(ohlcv.index, pd.MultiIndex) and "close" in ohlcv.columns:
                rets = ohlcv["close"].unstack(level="symbol").pct_change()  # noqa: PD010
            elif "close" in getattr(ohlcv, "columns", []):
                rets = ohlcv[["close"]].pct_change()
            else:
                return base
            cap = compute_var_capped_size(
                rets,
                var_horizon_days=config.var_horizon_days,
                var_confidence=config.var_confidence,
                max_position_pct=config.var_max_position_pct,
                budget_pct=config.var_budget_pct,
            )
        except Exception as exc:
            logger.debug("VaR cap compute failed (non-fatal): %s", exc)
            return base
        return base if cap is None else min(base, float(cap))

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
        # ── VaR-driven position cap (Phase 2.11) ──
        kwargs["size"] = self._var_capped_size(ohlcv, config, kwargs.get("size"))

        # ── Phase 2.10: thread industry limit into engine ──
        if config.industry_limit_pct > 0 and "industry_limit_pct" not in kwargs:
            kwargs["industry_limit_pct"] = config.industry_limit_pct

        result = _quantile_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name=kwargs.pop("factor_name", "factor"),
            initial_capital=config.initial_capital,
            commission=config.commission,
            slippage=config.slippage,
            n_quantiles=n_quantiles,
            stamp_tax=config.stamp_tax,
            enforce_t_plus_1=config.t_plus_1,
            rebalance_freq=config.rebalance_freq,
            benchmark=benchmark,
            risk_free_rate=config.risk_free_rate,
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
        """
        if factor is None:
            msg = (
                "_run_sparse_backtest requires `factor` to drive quantile "
                "ranking (run_sparse_backtest delegates to "
                "single_factor_backtest). BacktestRunner.run(signals=...) "
                "without a factor is not wired up yet."
            )
            raise NotImplementedError(msg)

        from analysis_v2.backtesting.sparse_signal import (  # noqa: PLC0415
            run_sparse_backtest as _sparse_backtest,
        )

        direction = kwargs.pop("direction", "long")
        if direction != "long":
            # SparseSignalGenerator.generate() 在 direction != "long" 时直接
            # `return entries, None`，entries 全 False——回测照常跑完、照常
            # 返回一个"成功"的结果，只是一笔交易都没有。空仓的净值曲线和
            # "策略不赚钱"长得一模一样，静默下去没人能发现。
            msg = (
                f"engine='sparse' 只实现了 direction='long'，收到 {direction!r}。"
                "SparseSignalGenerator 对非 long 方向返回全 False 的 entries，"
                "回测会静默产出零交易的结果。请改用 engine='vectorbt'（分档路径"
                "支持 long/short/both），或先补上 sparse 侧的空头分支。"
            )
            raise NotImplementedError(msg)

        # 与 _run_quantile_backtest 对齐：这些 config 字段以前一条都没往下传，
        # 于是同一个 BacktestConfig 换个 engine= 就是两套成本口径和两套风控
        # （stamp_tax / t_plus_1 / rebalance_freq / industry_limit_pct 全部退回
        # single_factor_backtest 的默认值，rebalance_freq 更是从配置的 "M"
        # 变成默认的 "D"）。CLAUDE.md 要求成本假设统一到 DEFAULT_COSTS，
        # 两条路径必须吃同一份配置。run_sparse_backtest 把 **kwargs 原样透传
        # 给 single_factor_backtest，所以这里放进 kwargs 即可。
        kwargs.setdefault("stamp_tax", config.stamp_tax)
        kwargs.setdefault("stamp_tax_direction", config.stamp_tax_direction)
        kwargs.setdefault("enforce_t_plus_1", config.t_plus_1)
        kwargs.setdefault("rebalance_freq", config.rebalance_freq)
        if config.industry_limit_pct > 0:
            kwargs.setdefault("industry_limit_pct", config.industry_limit_pct)
        kwargs["size"] = self._var_capped_size(ohlcv, config, kwargs.get("size"))

        try:
            result = _sparse_backtest(
                ohlcv=ohlcv,
                factor=factor,
                factor_name=kwargs.pop("factor_name", "factor"),
                signal_mask=signals,
                n_quantiles=kwargs.pop("n_quantiles", 5),
                direction=direction,
                initial_capital=config.initial_capital,
                commission=config.commission,
                slippage=config.slippage,
                risk_free_rate=config.risk_free_rate,
                benchmark=benchmark,
                **kwargs,
            )
        except ImportError:
            # vectorbt 是可选依赖（extra: backtesting），single_factor_backtest
            # 即使走 "sparse" 引擎也要它。这里返回空结果是有意的降级，但**必须
            # 留痕**——空的 equity_curve 与"策略全程空仓"无法区分，静默返回会让
            # 调用方把"没装依赖"读成"策略没信号"。
            logger.warning(
                "engine='sparse' 需要可选依赖 vectorbt（extra: backtesting），"
                "当前环境没有安装，返回空回测结果。安装：uv sync --extra backtesting"
            )
            return UnifiedBacktestResult(
                equity_curve=pd.Series(dtype=float),
                daily_returns=pd.Series(dtype=float),
                config=config,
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
        from analysis_v2.backtesting.data_prep import prepare_close  # noqa: PLC0415
        from analysis_v2.backtesting.sparse_signal import (  # noqa: PLC0415
            daily_hold_backtest as _hold_backtest,
        )

        close = prepare_close(ohlcv)
        result = _hold_backtest(
            close=close,
            signals=signal_list,
            initial_capital=config.initial_capital,
            commission_rate=config.commission,
            stamp_tax_rate=config.stamp_tax,
            # 2026-08-17：以前这条路不传 slippage，而 daily_hold_backtest 也没有
            # 这个参数——分档/稀疏两条路都按 DEFAULT_COSTS.slippage（5bp/边）算，
            # 只有 daily-hold 按 0 算，收益被系统性高估。
            #
            # 影响面：`daily_hold_backtest` 的新参数默认 0.0，所以**直接调它**的
            # 地方（scripts/s3_regime_timing_backtest.py 是仓库内唯一一处）数值
            # 不变；只有走 BacktestRunner(signal_list=...) 这条路才会多算 5bp/边。
            slippage=config.slippage,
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
        from analysis_v2.backtesting.metrics import calculate_metrics  # noqa: PLC0415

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
            # `raw` 是 dict[str, Any]，未来引擎可能塞一个 list 进来。
            # 2026-08-17：这两行原先带 `# type: ignore[unreachable]`，而
            # pyproject 开了 warn_unused_ignores——mypy 判定分支可达之后，
            # 那两个 ignore 自己变成了两条新的 mypy 错误。把判断挪进 else
            # 分支（只有走 dict 取值这一路才可能拿到 list），既不需要 ignore，
            # 也保住了防御。上面 if 分支里 returns 一定是 Series，本来就没有
            # 判断的必要。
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
