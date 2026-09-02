"""Strategy composition framework.

Captures the 6 most common multi-factor strategy patterns identified
in the 218-script survey:

1. equal_weight       — z-score each factor, average across factors
2. ic_weighted        — weight factors by |IC| (rolling or full-sample)
3. rank_composite     — rank each factor cross-sectionally, average ranks
4. pc1_anchor         — first principal component explains most variance,
                        project factor panel onto PC1 as composite score
5. pca_ridge           — ridge regression on top PCA components to combine
6. regime_conditional  — regime-conditional weight switching, via regime_rules

This module *wraps* existing facilities (run_factor_strategy_backtest,
regime_aware_long_short_backtest) — it does not reimplement portfolio
simulation. The default long-only path goes through
``factor_strategy.run_factor_strategy_backtest`` → ``run_strategy_backtest``
（ADR-0005 的唯一执行核心），所以换手/成本/夏普口径与主链一致；
2026-09-01 之前它借道 ``engine.single_factor_backtest`` 并把换手率写死 0.0
（ADR-0014 §S2.5）。

Public API:
    Strategy           — dataclass capturing all strategy dimensions
    compose_factors    — turn factor panels into a date×symbol signal
    backtest_strategy  — run a full backtest for one Strategy
    compare_strategies — run multiple strategies on the same data
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from analysis_v2.backtesting.data_prep import align_data
from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.backtesting.metrics import calculate_metrics
from analysis_v2.backtesting.regime_aware import (
    RegimeConfig,
    regime_aware_long_short_backtest,
)
from analysis_v2.backtesting.weights import (
    equal_weights,
    normalize_weight_scores,
)
from analysis_v2.evaluation.statistics import FactorEval

try:
    from analysis_v2.factors import FactorAPI
except ImportError:
    FactorAPI = None  # type: ignore[assignment]


CompositeMethod = Literal[
    "equal_weight",
    "ic_weighted",
    "rank_composite",
    "pc1_anchor",
    "pca_ridge",
]
Direction = Literal["long", "long_short", "top_bottom"]


@dataclass
class Strategy:
    """Declarative description of a composite-factor strategy.

    Dimensions
    ----------
    name : str
        Human-readable identifier (used in compare_strategies output).
    factors : list[str]
        Factor names registered in ``FactorRegistry`` / available in
        ``factor_panels`` passed to compose_factors / backtest_strategy.
    composite_method : CompositeMethod
        One of ``equal_weight`` / ``ic_weighted`` / ``rank_composite`` /
        ``pc1_anchor`` / ``pca_ridge``.
    top_k : int
        Number of names held long (or top leg of long_short) after
        composing; the signal generator still uses n_quantiles=5 inside
        the weight-construction layer, this is recorded as a metadata field.
    rebalance_days : int
        Approximate calendar days between rebalances. Translated to a
        ``rebalance`` keyword ("daily"/"weekly"/"monthly") for engines
        that need it.
    direction : Direction
        ``long`` / ``long_short`` / ``top_bottom``.
    commission_bps : float
        Commission in basis points per side (3 bps → 0.0003 rate).
    regime_rules : dict[str, dict] | None
        Regime name → config dict, e.g.::

            {"trending": {"position_size": 1.0},
             "volatile": {"position_size": 0.5}}

        Each value is forwarded to ``RegimeConfig.regime_map``.
    cash_rules : dict[str, float] | None
        Regime name → cash fraction (e.g. ``{"CRASH": 0.5}``). Used to
        populate ``cash_pct`` in ``regime_map`` entries.
    risk_rules : dict | None
        Optional ``{"stop_loss_pct": float, "max_drawdown": float}``
        metadata. Not enforced by backtest_strategy (recording only);
        callers wiring to a custom risk engine may consume it.
    benchmark : str
        Benchmark symbol (e.g. ``"000300.SH"``). Used purely as metadata.
    """

    name: str
    factors: list[str]
    composite_method: CompositeMethod = "equal_weight"
    top_k: int = 20
    rebalance_days: int = 20
    direction: Direction = "long"
    commission_bps: float = 3.0
    regime_rules: dict[str, dict] | None = None
    cash_rules: dict[str, float] | None = None
    risk_rules: dict | None = None
    benchmark: str = "000300.SH"
    initial_capital: float = 1_000_000.0
    metadata: dict[str, Any] = field(default_factory=dict)

    # ---- convenience views -------------------------------------------------

    @property
    def commission(self) -> float:
        """Commission rate (decimal) per side."""
        return self.commission_bps / 10_000.0

    @property
    def has_regime(self) -> bool:
        """True if any regime/cash rule is non-trivial."""
        return any(
            r is not None and (len(r) > 0 if hasattr(r, "__len__") else False)
            for r in (self.regime_rules, self.cash_rules)
        )

    def rebalance_keyword(self) -> str:
        """Map ``rebalance_days`` to the coarse keyword used by engines."""
        if self.rebalance_days <= 1:
            return "daily"
        if self.rebalance_days <= 7:
            return "weekly"
        return "monthly"

    def regime_map(self) -> dict[str, dict[str, float]]:
        """Merge ``regime_rules`` and ``cash_rules`` into one regime_map."""
        merged: dict[str, dict[str, float]] = {}
        if self.regime_rules:
            for regime, cfg in self.regime_rules.items():
                merged[regime] = dict(cfg) if isinstance(cfg, dict) else {}
        if self.cash_rules:
            for regime, cash_pct in self.cash_rules.items():
                cfg = merged.setdefault(regime, {})
                cfg["cash_pct"] = float(cash_pct)
        return merged


# =========================================================================
# compose_factors
# =========================================================================


def compose_factors(
    strategy: Strategy,
    factor_panels: dict[str, pd.DataFrame] | pd.DataFrame,
    returns_panel: pd.DataFrame | None = None,
    regime_panel: pd.Series | None = None,
) -> pd.DataFrame:
    """Compose a date×symbol signal panel from multiple factor panels.

    Parameters
    ----------
    strategy : Strategy
        Composition method + factor weights are read from this.
    factor_panels : dict[str, DataFrame] | DataFrame
        Either a dict mapping factor name → date×symbol DataFrame, or
        a single DataFrame (interpreted as one-factor strategy).
    returns_panel : DataFrame, optional
        Date×symbol forward returns. Required for ``ic_weighted``; ignored
        by other methods.
    regime_panel : Series, optional
        Date → regime label. Reserved for future ``ic_weighted`` per-regime
        weighting. Currently unused.

    Returns
    -------
    DataFrame
        date×symbol composite signal.
    """
    panels = _normalize_factor_panels(factor_panels, strategy.factors)
    if not panels:
        msg = "compose_factors: no usable factor panels"
        raise ValueError(msg)

    method = strategy.composite_method
    if method == "equal_weight":
        return _compose_equal_weight(panels)
    if method == "rank_composite":
        return _compose_rank(panels)
    if method == "ic_weighted":
        if returns_panel is None:
            # Fall back to equal weight when no returns supplied
            return _compose_equal_weight(panels)
        return _compose_ic_weighted(panels, returns_panel)
    if method == "pc1_anchor":
        return _compose_pc1_anchor(panels)
    if method == "pca_ridge":
        return _compose_pca_ridge(panels, returns_panel)
    raise ValueError(f"compose_factors: unknown method={method!r}")


# --- individual composers --------------------------------------------------


def _normalize_factor_panels(
    factor_panels: dict[str, pd.DataFrame] | pd.DataFrame,
    factors: list[str],
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if isinstance(factor_panels, pd.DataFrame):
        # Single DataFrame: bind to first factor name in strategy.factors
        if factors:
            out[factors[0]] = factor_panels
        else:
            out["factor_0"] = factor_panels
    elif isinstance(factor_panels, dict):
        for name in factors:
            if name in factor_panels:
                df = factor_panels[name]
                if isinstance(df.index, pd.MultiIndex):
                    df = (
                        df.iloc[:, 0].unstack(level="symbol")
                        if isinstance(df, pd.DataFrame)
                        else df.unstack(level="symbol")
                    )
                out[name] = df
    return out


def _compose_equal_weight(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Z-score each factor cross-sectionally, then average with equal weights."""
    normalized: list[pd.DataFrame] = []
    ref: pd.DataFrame | None = None
    for name in sorted(panels):
        f = panels[name]
        mean = f.mean(axis=1)
        std = f.std(axis=1).replace(0, np.nan)
        z = (f.sub(mean, axis=0)).div(std, axis=0)
        if ref is None:
            ref = pd.DataFrame(index=f.index, columns=f.columns, dtype=float)
        z = z.reindex(index=ref.index, columns=ref.columns)
        normalized.append(z)
    if not normalized:
        msg = "_compose_equal_weight: empty panels"
        raise ValueError(msg)
    composite = sum(normalized) / len(normalized)
    return composite.fillna(0.0)


def _compose_rank(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cross-sectional rank each factor, average ranks → composite.

    Higher rank = higher signal. Ranks normalized to [0, 1].
    """
    ranked: list[pd.DataFrame] = []
    ref: pd.DataFrame | None = None
    for name in sorted(panels):
        f = panels[name]
        # rank(method='average', ascending=True): largest value → largest rank
        r = f.rank(axis=1, method="average", ascending=True, pct=True)
        if ref is None:
            ref = pd.DataFrame(index=f.index, columns=f.columns, dtype=float)
        r = r.reindex(index=ref.index, columns=ref.columns)
        ranked.append(r)
    if not ranked:
        msg = "_compose_rank: empty panels"
        raise ValueError(msg)
    composite = sum(ranked) / len(ranked)
    return composite.fillna(0.5)


def _compose_ic_weighted(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Weight factors by absolute *historical* Rank IC at each date.

    The prior implementation used the full sample mean, leaking future
    returns into every historical signal.  We now use an expanding history
    that excludes the current date and delegate IC calculation to FactorEval.
    """
    ic_by_factor: dict[str, pd.Series] = {}
    for name, f in panels.items():
        f_aligned, r_aligned = align_data(f, returns_panel)
        if f_aligned.empty or r_aligned.empty:
            ic_by_factor[name] = pd.Series(dtype=float)
        else:
            ic_by_factor[name] = FactorEval.ic(
                f_aligned,
                r_aligned,
                method="rank",
                min_stocks=min(10, max(2, f_aligned.shape[1] - 1)),
            )
    ref = next(iter(panels.values()))
    composite = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    for date in composite.index:
        scores: dict[str, float] = {}
        for name, series in ic_by_factor.items():
            history = series.loc[series.index < date].dropna()
            scores[name] = float(abs(history.mean())) if not history.empty else 0.0
        weights = normalize_weight_scores(scores) or equal_weights(list(panels))
        for name, weight in weights.items():
            f = panels[name]
            mean = f.mean(axis=1)
            std = f.std(axis=1).replace(0, np.nan)
            z = (f.sub(mean, axis=0)).div(std, axis=0).fillna(0.0)
            composite.loc[date] = composite.loc[date].add(
                z.loc[date].reindex(composite.columns).fillna(0.0) * weight,
                fill_value=0.0,
            )
    return composite


def _compose_pc1_anchor(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Project the standardized factor panel onto PC1 (largest variance).

    Each date, treat factors as features and symbols as observations;
    compute PC1 over symbols and project. Sign is anchored so the
    average correlation with each factor is non-negative.
    """
    names = sorted(panels)
    ref = panels[names[0]]
    stack = pd.concat(
        [panels[n].reindex(index=ref.index, columns=ref.columns) for n in names],
        keys=names,
        axis=0,
    )
    # stack: MultiIndex (factor_name, date, symbol) — but we want, per date,
    # a (symbols × factors) matrix to fit PCA.
    composite = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    for date in ref.index:
        block = stack.xs(date, level=1).T  # symbols × factors
        block = block.dropna(how="any")
        if block.shape[0] < 2 or block.shape[1] < 1:
            continue
        # Standardize features
        mu = block.mean(axis=0)
        sd = block.std(axis=0).replace(0, 1.0)
        block_std = (block - mu) / sd
        # SVD: PC1 is the first right singular vector
        try:
            _U, _S, Vt = np.linalg.svd(block_std.values, full_matrices=False)
            pc1 = Vt[0]
        except np.linalg.LinAlgError:
            pc1 = np.ones(block.shape[1]) / block.shape[1]
        # Sign anchor: positive average correlation with factor scores
        scores = block_std.values @ pc1
        corr_signs = np.array(
            [
                np.corrcoef(scores, block_std.iloc[:, j].values)[0, 1]
                for j in range(block_std.shape[1])
            ]
        )
        if np.nanmean(corr_signs) < 0:
            pc1 = -pc1
            scores = -scores
        composite.loc[date, block.index] = scores
    return composite.fillna(0.0)


def _compose_pca_ridge(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame | None,
) -> pd.DataFrame:
    """PCA → ridge regression on top components against returns.

    Falls back to ``_compose_pc1_anchor`` when returns not supplied.
    """
    if returns_panel is None:
        return _compose_pc1_anchor(panels)
    names = sorted(panels)
    ref = panels[names[0]]
    # Stack factors into a 3D matrix indexed by (date, symbol, factor)
    # then for each date, fit PCA → project symbols onto top-K components,
    # then ridge-combine components by their IC against returns.
    composite = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    returns_panel = returns_panel.reindex(index=ref.index, columns=ref.columns)
    n_components = min(len(names), 3)
    ridge_alpha = 1.0
    for date in ref.index:
        block = pd.DataFrame({n: panels[n].loc[date] for n in names}).dropna(how="any")
        if block.shape[0] < 2:
            continue
        mu = block.mean(axis=0)
        sd = block.std(axis=0).replace(0, 1.0)
        block_std = (block - mu) / sd
        # PCA via SVD
        try:
            _U, _S, Vt = np.linalg.svd(block_std.values, full_matrices=False)
            comps = block_std.values @ Vt[:n_components].T
        except np.linalg.LinAlgError:
            comps = block_std.values[:, :n_components]
        # Target: forward returns ranks (cross-sectional)
        r = returns_panel.loc[date].reindex(block.index).rank(pct=True)
        valid = ~r.isna()
        if valid.sum() < max(n_components + 1, 5):
            # not enough rows to fit ridge reliably; use PC1 anchor
            try:
                _U2, _S2, Vt2 = np.linalg.svd(block_std.values, full_matrices=False)
                pc1 = Vt2[0]
                scores = block_std.values @ pc1
            except np.linalg.LinAlgError:
                scores = block_std.values[:, 0]
            composite.loc[date, block.index] = scores
            continue
        X = comps[valid.values]
        y = r.values[valid.values]
        XtX = X.T @ X + ridge_alpha * np.eye(X.shape[1])
        Xty = X.T @ y
        try:
            beta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            beta = np.ones(X.shape[1]) / X.shape[1]
        scores = comps @ beta
        composite.loc[date, block.index] = scores
    return composite.fillna(0.0)


# =========================================================================
# backtest_strategy
# =========================================================================


def backtest_strategy(
    strategy: Strategy,
    factor_panels: dict[str, pd.DataFrame] | pd.DataFrame,
    returns_panel: pd.DataFrame,
    ohlcv: pd.DataFrame | None = None,
    regime_panel: pd.Series | None = None,
    regime_detector: Any = None,
) -> dict[str, Any]:
    """Run a full backtest for ``strategy`` given factor and returns panels.

    Composition → signal → optional regime overlay → portfolio simulation.
    Two execution paths:

    * **regime mode**: strategy.has_regime AND regime_detector (or
      regime_panel) supplied → uses ``regime_aware_long_short_backtest``.
    * **default mode**: otherwise → composes the signal and runs
      ``run_factor_strategy_backtest`` (or long-short variant), wrapping the
      BacktestResult into the unified dict format below.

    Parameters mirror ``compose_factors`` plus:

    ohlcv : DataFrame, optional
        OHLCV panel (required for default mode, since the weight-construction layer
        needs close prices). If None and default mode is selected, the
        function falls back to regime-aware mode using only returns_panel.
    regime_detector : Any, optional
        Callable or detector object with ``classify(prices)`` /
        ``detect(prices)`` for use with regime_aware_long_short_backtest.

    Returns
    -------
    dict
        {equity_curve, sharpe, max_drawdown, annual_return, turnover,
         regime_breakdown, final_nav, n_dates, strategy_name, composite_method}
    """
    composite_signal = compose_factors(
        strategy=strategy,
        factor_panels=factor_panels,
        returns_panel=returns_panel,
        regime_panel=regime_panel,
    )

    commission = strategy.commission

    if strategy.has_regime and (
        regime_detector is not None or regime_panel is not None
    ):
        return _backtest_regime_aware(
            strategy=strategy,
            composite_signal=composite_signal,
            returns_panel=returns_panel,
            regime_panel=regime_panel,
            regime_detector=regime_detector,
            commission=commission,
        )

    return _backtest_default(
        strategy=strategy,
        composite_signal=composite_signal,
        returns_panel=returns_panel,
        ohlcv=ohlcv,
        commission=commission,
    )


def _backtest_default(
    strategy: Strategy,
    composite_signal: pd.DataFrame,
    returns_panel: pd.DataFrame,
    ohlcv: pd.DataFrame | None,
    commission: float,
) -> dict[str, Any]:
    """Default path: 建仓 + 主链执行核心（ADR-0005）。"""
    direction = strategy.direction
    if ohlcv is None and direction != "long_short":
        # Build a synthetic "close" from cumulative returns so the engine
        # has a price surface. Falls back to long_short simulation.
        close = (1.0 + returns_panel.fillna(0.0)).cumprod()
        ohlcv = close

    if direction == "long_short" or direction == "top_bottom":
        # Inline long/short simulation: top quantile long, bottom quantile short,
        # equal weights, rebalance at strategy.rebalance_keyword().
        return _simulate_long_short(
            strategy=strategy,
            composite_signal=composite_signal,
            returns_panel=returns_panel,
            commission=commission,
        )

    # ADR-0014 §S2.5：这里原本把多因子合成出的 composite 当"一个因子"喂给
    # engine.single_factor_backtest（vectorbt 事件驱动分位数引擎），然后返回
    # `"turnover": 0.0` —— 一个写死的常量，因为事件驱动引擎不产出周期换手率。
    # 后果是走这条路回测出来的策略成本被系统性低估，且与主链口径不可比。
    #
    # 改为走 factor_strategy.run_factor_strategy_backtest：它是 backtesting
    # 内部的建仓层，内部委托 strategy_runner.run_strategy_backtest
    # （ADR-0005 的唯一执行核心），换手/成本/夏普口径与主链一致。
    #
    # 顺带解掉的问题：single_factor_backtest 需要可选依赖 vectorbt
    # （pyproject.toml 的 backtesting extra，默认不装），这条路径此前在默认
    # 安装下直接 ImportError。
    cfg = FactorStrategyConfig(
        top_k=strategy.top_k,
        rebalance=strategy.rebalance_keyword(),  # type: ignore[arg-type]
        direction="long",
        initial_capital=strategy.initial_capital,
        commission=commission,
        slippage=0.0,
    )
    bt = run_factor_strategy_backtest(ohlcv, composite_signal, config=cfg)
    eq = bt.result.equity_curve or []
    return {
        "equity_curve": list(eq),
        "sharpe": float(bt.result.sharpe_ratio),
        "max_drawdown": float(bt.result.max_drawdown),
        "annual_return": float(bt.result.annual_return),
        "turnover": float(bt.turnover.sum()),
        "regime_breakdown": {},
        "final_nav": float(eq[-1]) if eq else 1.0,
        "n_dates": len(eq),
        "strategy_name": strategy.name,
        "composite_method": strategy.composite_method,
    }


def _backtest_regime_aware(
    strategy: Strategy,
    composite_signal: pd.DataFrame,
    returns_panel: pd.DataFrame,
    regime_panel: pd.Series | None,
    regime_detector: Any,
    commission: float,
) -> dict[str, Any]:
    """Regime-aware path: wrap ``regime_aware_long_short_backtest``."""
    cfg = RegimeConfig(
        regime_detector=regime_detector
        if regime_detector is not None
        else _regime_panel_to_detector(regime_panel),
        regime_map=strategy.regime_map(),
        lookback=int(max(strategy.rebalance_days, 20)),
        rebalance_on_regime_change=True,
    )

    long_pct = strategy.top_k / max(composite_signal.shape[1], 1)
    long_pct = float(min(max(long_pct, 0.05), 0.5))
    short_pct = long_pct if strategy.direction == "long_short" else 0.0

    result = regime_aware_long_short_backtest(
        factor_panel=composite_signal,
        returns_panel=returns_panel,
        regime_config=cfg,
        long_pct=long_pct,
        short_pct=short_pct,
        rebalance=strategy.rebalance_keyword(),
        transaction_cost=commission,
    )
    nav_series = result.get("nav_series", pd.Series(dtype=float))
    return {
        "equity_curve": nav_series.tolist()
        if hasattr(nav_series, "tolist")
        else list(nav_series),
        "sharpe": float(result.get("sharpe", 0.0)),
        "max_drawdown": float(result.get("max_drawdown", 0.0)),
        "annual_return": float(result.get("annual_return", 0.0)),
        "turnover": float(result.get("turnover", 0.0)),
        "regime_breakdown": dict(result.get("regime_breakdown", {})),
        "final_nav": float(result.get("final_nav", 1.0)),
        "n_dates": int(result.get("n_dates", 0)),
        "strategy_name": strategy.name,
        "composite_method": strategy.composite_method,
    }


def _simulate_long_short(
    strategy: Strategy,
    composite_signal: pd.DataFrame,
    returns_panel: pd.DataFrame,
    commission: float,
) -> dict[str, Any]:
    """Lightweight long/short simulation matching the dict format produced by
    the legacy ``single_factor_backtest_long_short`` function.

    Top ``top_k`` symbols by composite signal → long leg (equal weight),
    bottom ``top_k`` → short leg. Daily P&L rebalanced at
    ``strategy.rebalance_keyword()`` frequency, with ``commission`` applied
    per side on rebalance days only.
    """
    sig, rets = align_data(composite_signal, returns_panel)
    if sig.empty or rets.empty:
        return {
            "equity_curve": [1.0],
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "annual_return": 0.0,
            "turnover": 0.0,
            "regime_breakdown": {},
            "final_nav": 1.0,
            "n_dates": 1,
            "strategy_name": strategy.name,
            "composite_method": strategy.composite_method,
        }

    n_symbols = max(sig.shape[1], 1)
    long_pct = float(min(max(strategy.top_k / n_symbols, 0.05), 0.5))
    short_pct = long_pct if strategy.direction == "long_short" else long_pct

    reb_dates = _rebalance_set(sig.index, strategy.rebalance_keyword())
    nav = [1.0]
    dates_series: list[pd.Timestamp] = [sig.index[0]]
    turnovers: list[float] = []
    prev_long: list[str] = []
    prev_short: list[str] = []

    for i in range(1, len(sig.index)):
        date = sig.index[i]
        long_syms: list[str] = []
        short_syms: list[str] = []

        if date in reb_dates:
            row = sig.loc[date].dropna()
            if len(row) >= 2:
                sorted_vals = row.sort_values()
                n_long = max(1, int(len(sorted_vals) * long_pct))
                n_short = max(1, int(len(sorted_vals) * short_pct))
                long_syms = list(sorted_vals.tail(n_long).index)
                short_syms = list(sorted_vals.head(n_short).index)
                new_set = set(long_syms) | set(short_syms)
                old_set = set(prev_long) | set(prev_short)
                if old_set:
                    turnover = len(new_set - old_set) / max(len(new_set | old_set), 1)
                else:
                    turnover = 1.0
                turnovers.append(turnover)
                prev_long = long_syms
                prev_short = short_syms
        else:
            long_syms = prev_long
            short_syms = prev_short

        ret_row = rets.loc[date]
        long_ret = float(ret_row[long_syms].mean()) if long_syms else 0.0
        short_ret = float(ret_row[short_syms].mean()) if short_syms else 0.0
        cost = commission * 2 if (date in reb_dates and turnovers) else 0.0
        net_ret = long_ret - short_ret - cost
        nav.append(nav[-1] * (1 + net_ret))
        dates_series.append(date)

    nav_series = pd.Series(nav, index=dates_series)
    returns = nav_series.pct_change().dropna()
    m = calculate_metrics(returns)
    avg_turnover = float(np.mean(turnovers)) if turnovers else 0.0

    nav_arr = np.asarray(nav, dtype=float)
    nav_peak = np.maximum.accumulate(nav_arr)
    dd = (nav_arr - nav_peak) / nav_peak
    max_dd = float(abs(dd.min()) if len(dd) > 0 else 0.0)

    return {
        "equity_curve": nav_series.tolist(),
        "sharpe": float(m.sharpe_ratio),
        "max_drawdown": max_dd,
        "annual_return": float(m.annual_return),
        "turnover": avg_turnover,
        "regime_breakdown": {},
        "final_nav": float(nav_series.iloc[-1]),
        "n_dates": len(nav_series),
        "strategy_name": strategy.name,
        "composite_method": strategy.composite_method,
    }


def _rebalance_set(dates: pd.Index, rebalance: str) -> set:
    """Rebalance date set, mirrors `_get_rebalance_dates` from regime_aware."""
    dt = pd.DatetimeIndex(dates)
    if rebalance == "daily":
        return set(dt)
    if rebalance == "weekly":
        return {d for d in dt if d.weekday() == 0}
    months = dt.month
    month_starts: set[pd.Timestamp] = set()
    for i in range(1, len(dt)):
        if months[i] != months[i - 1]:
            month_starts.add(dt[i])
    if len(dt) > 0:
        month_starts.add(dt[0])
    return month_starts


def _regime_panel_to_detector(regime_panel: pd.Series | None) -> Any:
    """Adapt a `date → regime` Series into a callable regime detector."""


# =========================================================================
# compare_strategies
# =========================================================================


def compare_strategies(
    strategies: list[Strategy],
    factor_panels: dict[str, pd.DataFrame] | pd.DataFrame,
    returns_panel: pd.DataFrame,
    ohlcv: pd.DataFrame | None = None,
    regime_panel: pd.Series | None = None,
    regime_detector: Any = None,
) -> pd.DataFrame:
    """Run multiple strategies on the same data; return a comparison frame.

    Returns a DataFrame with one row per strategy and columns:
        [strategy, composite_method, n_factors, sharpe, annual_return,
         max_drawdown, turnover, final_nav, n_dates]
    """
    rows: list[dict[str, Any]] = []
    for s in strategies:
        try:
            r = backtest_strategy(
                strategy=s,
                factor_panels=factor_panels,
                returns_panel=returns_panel,
                ohlcv=ohlcv,
                regime_panel=regime_panel,
                regime_detector=regime_detector,
            )
            rows.append(
                {
                    "strategy": s.name,
                    "composite_method": s.composite_method,
                    "n_factors": len(s.factors),
                    "direction": s.direction,
                    "sharpe": r["sharpe"],
                    "annual_return": r["annual_return"],
                    "max_drawdown": r["max_drawdown"],
                    "turnover": r["turnover"],
                    "final_nav": r["final_nav"],
                    "n_dates": r["n_dates"],
                }
            )
        except Exception as e:
            rows.append(
                {
                    "strategy": s.name,
                    "composite_method": s.composite_method,
                    "n_factors": len(s.factors),
                    "direction": s.direction,
                    "sharpe": float("nan"),
                    "annual_return": float("nan"),
                    "max_drawdown": float("nan"),
                    "turnover": float("nan"),
                    "final_nav": 1.0,
                    "n_dates": 0,
                    "error": str(e),
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "Strategy",
    "backtest_strategy",
    "compare_strategies",
    "compose_factors",
]
