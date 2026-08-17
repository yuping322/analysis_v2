#!/usr/bin/env python3
"""向量化 vs 逐股票循环 性能对比基准测试

覆盖 _panel_context.py / risk.py / barra.py 所有改造函数。

对比:
  VEC  = PanelContext 向量化 (numpy group-rolling via _group_rolling)
  LOOP = 逐股票 pandas rolling (模拟 compute 的原始方式)

Usage:
    uv run python scripts/bench_vectorized_risk_factors.py
    uv run python scripts/bench_vectorized_risk_factors.py --quick   # 只测 10/50 只
"""

from __future__ import annotations

import gc
import statistics
import sys
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from analysis_v2.factors._panel_ctx import PanelContext
from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

# ── 配置 ──

STOCK_COUNTS = [10, 50, 200, 500]
N_DAYS = 500
N_WARMUP = 2
N_REPEAT = 5

# ── 测试数据生成 ──


def generate_panel(n_stocks: int, n_days: int, seed: int = 42) -> pd.DataFrame:
    """生成多股票面板数据"""
    np.random.seed(seed)
    dates = pd.date_range("2019-01-01", periods=n_days, freq="D")
    dfs = []
    for i in range(n_stocks):
        base = 100.0 * (1 + i * 0.01)
        rets = np.random.randn(n_days) * 0.025
        close = base * np.exp(np.cumsum(rets))
        high = close * (1 + np.abs(np.random.randn(n_days) * 0.015))
        low = close * (1 - np.abs(np.random.randn(n_days) * 0.015))
        volume = np.random.randint(1_000_000, 10_000_000, n_days)
        turnover = np.abs(np.random.randn(n_days) * 0.5 + 1.0)
        df = pd.DataFrame(
            {
                "symbol": f"S{i:04d}",
                "date": dates,
                "open": close * (1 + np.random.randn(n_days) * 0.005),
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "turnover_rate": turnover,
            }
        )
        dfs.append(df)
    panel = pd.concat(dfs, ignore_index=True)
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


# ── LOOP 实现 (逐股票 pandas, 模拟 compute 方式) ──


def _loop_sharpe(p: pd.DataFrame, w: int, rf: float = 0.02) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        s = p[m]
        r = s["close"].pct_change(fill_method=None)
        mu = r.rolling(w).mean() * 252
        sd = r.rolling(w).std() * np.sqrt(252)
        sd_arr = sd.to_numpy(dtype=float)
        vals[m] = np.where(sd_arr != 0, (mu.to_numpy(dtype=float) - rf) / sd_arr, 0.0)
    return pd.Series(vals, index=p.index)


def _loop_volatility(p: pd.DataFrame, w: int) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        r = p.loc[m, "close"].pct_change(fill_method=None)
        vals[m] = (r.rolling(w).std() * np.sqrt(252)).values
    return pd.Series(vals, index=p.index)


def _loop_rolling_var(p: pd.DataFrame, w: int) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        r = p.loc[m, "close"].pct_change(fill_method=None)
        vals[m] = (r.rolling(w).var() * 252).values
    return pd.Series(vals, index=p.index)


def _loop_rolling_skew(p: pd.DataFrame, w: int) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        r = p.loc[m, "close"].pct_change(fill_method=None)
        vals[m] = r.rolling(w).skew().values
    return pd.Series(vals, index=p.index)


def _loop_rolling_kurt(p: pd.DataFrame, w: int) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        r = p.loc[m, "close"].pct_change(fill_method=None)
        vals[m] = r.rolling(w).kurt().values
    return pd.Series(vals, index=p.index)


def _loop_historical_sigma(p: pd.DataFrame, w: int = 252) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        r = p.loc[m, "close"].pct_change(fill_method=None)
        vals[m] = r.rolling(w).std().values
    return pd.Series(vals, index=p.index)


def _loop_cumulative_range(p: pd.DataFrame, w: int = 252) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        s = p.loc[m]
        pc = s["close"].shift(1)
        cr = np.where(pc != 0, (s["high"] - s["low"]) / pc, np.nan)
        cr = np.where(np.isfinite(cr), cr, np.nan)
        s_cr = pd.Series(cr, index=s.index).rolling(w).mean()
        vals[m] = s_cr.values
    return pd.Series(vals, index=p.index)


def _loop_liquidity_barra(p: pd.DataFrame) -> pd.Series:
    vals = np.empty(len(p))
    vals[:] = np.nan
    for sym in p["symbol"].unique():
        m = p["symbol"] == sym
        tr = p.loc[m, "turnover_rate"]
        with np.errstate(divide="ignore", invalid="ignore"):
            liq = (
                0.35 * np.log(tr.rolling(21).mean())
                + 0.35 * np.log(tr.rolling(63).mean())
                + 0.30 * np.log(tr.rolling(252).mean())
            )
        vals[m] = liq.values
    return pd.Series(vals, index=p.index)


# ── VEC 辅助 (liquidity_barra 的特殊处理) ──


def _vec_liquidity(ctx: PanelContext) -> np.ndarray:
    tr = ctx.turnover_rate
    gl = ctx.gl
    m = _rm(tr, gl, 21, 1).to_numpy()
    q = _rm(tr, gl, 63, 1).to_numpy()
    a = _rm(tr, gl, 252, 1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (0.35 * np.log(m) + 0.35 * np.log(q) + 0.30 * np.log(a)).astype(float)


# ── 基准注册 ──

BenchDef = tuple[
    str, Callable[[PanelContext], np.ndarray], Callable[[pd.DataFrame], pd.Series]
]

BENCHMARKS: list[BenchDef] = [
    # (name, vec_fn, loop_fn)
    ("sharpe_20", lambda ctx: ctx.sharpe(20), lambda p: _loop_sharpe(p, 20)),
    ("sharpe_60", lambda ctx: ctx.sharpe(60), lambda p: _loop_sharpe(p, 60)),
    ("sharpe_120", lambda ctx: ctx.sharpe(120), lambda p: _loop_sharpe(p, 120)),
    (
        "volatility_20",
        lambda ctx: ctx.volatility(20),
        lambda p: _loop_volatility(p, 20),
    ),
    (
        "rolling_var_20",
        lambda ctx: ctx.rolling_var(20),
        lambda p: _loop_rolling_var(p, 20),
    ),
    (
        "rolling_var_60",
        lambda ctx: ctx.rolling_var(60),
        lambda p: _loop_rolling_var(p, 60),
    ),
    (
        "rolling_var_120",
        lambda ctx: ctx.rolling_var(120),
        lambda p: _loop_rolling_var(p, 120),
    ),
    (
        "rolling_skew_20",
        lambda ctx: ctx.rolling_skew(20),
        lambda p: _loop_rolling_skew(p, 20),
    ),
    (
        "rolling_skew_60",
        lambda ctx: ctx.rolling_skew(60),
        lambda p: _loop_rolling_skew(p, 60),
    ),
    (
        "rolling_skew_120",
        lambda ctx: ctx.rolling_skew(120),
        lambda p: _loop_rolling_skew(p, 120),
    ),
    (
        "rolling_kurt_20",
        lambda ctx: ctx.rolling_kurt(20),
        lambda p: _loop_rolling_kurt(p, 20),
    ),
    (
        "rolling_kurt_60",
        lambda ctx: ctx.rolling_kurt(60),
        lambda p: _loop_rolling_kurt(p, 60),
    ),
    (
        "rolling_kurt_120",
        lambda ctx: ctx.rolling_kurt(120),
        lambda p: _loop_rolling_kurt(p, 120),
    ),
    (
        "hist_sigma_252",
        lambda ctx: ctx.historical_sigma(252),
        lambda p: _loop_historical_sigma(p, 252),
    ),
    (
        "cum_range_252",
        lambda ctx: ctx.cumulative_range(252),
        lambda p: _loop_cumulative_range(p, 252),
    ),
    ("liquidity_barra", _vec_liquidity, _loop_liquidity_barra),
]

# risk.py 的 12 个因子对应的 PanelContext 方法
RISK_MAP: dict[str, tuple[str, int]] = {
    "Variance20": ("rolling_var", 20),
    "Variance60": ("rolling_var", 60),
    "Variance120": ("rolling_var", 120),
    "Skewness20": ("rolling_skew", 20),
    "Skewness60": ("rolling_skew", 60),
    "Skewness120": ("rolling_skew", 120),
    "Kurtosis20": ("rolling_kurt", 20),
    "Kurtosis60": ("rolling_kurt", 60),
    "Kurtosis120": ("rolling_kurt", 120),
    "SharpeRatio20": ("sharpe", 20),
    "SharpeRatio60": ("sharpe", 60),
    "SharpeRatio120": ("sharpe", 120),
}
# barra.py 的 3 个因子
BARRA_MAP: dict[str, tuple[str, int]] = {
    "CumulativeRange": ("cumulative_range", 252),
    "HistoricalSigma": ("historical_sigma", 252),
}


# ── 计时工具 ──


def _time_it(fn: Callable, n_warmup: int, n_repeat: int) -> list[float]:
    for _ in range(n_warmup):
        fn()
    times: list[float] = []
    for _ in range(n_repeat):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


# ── 数值验证 ──


def _max_abs_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """最大绝对相对差异 (忽略 nan)"""
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return 0.0
    denom = np.abs(b[mask])
    denom = np.where(denom < 1e-12, 1.0, denom)
    return float(np.max(np.abs(a[mask] - b[mask]) / denom))


# ── 主流程 ──


def main():
    quick = "--quick" in sys.argv

    counts = STOCK_COUNTS[:2] if quick else STOCK_COUNTS

    print("=" * 120)
    print(
        f"{'Benchmark':<22} {'Stocks':<7} {'VEC (s)':<12} {'LOOP (s)':<12} "
        f"{'Speedup':<9} {'MaxRelDiff':<12} {'Status'}"
    )
    print("=" * 120)

    for n_stocks in counts:
        panel = generate_panel(n_stocks, N_DAYS)
        ctx = PanelContext(panel)

        for name, vec_fn, loop_fn in BENCHMARKS:
            # ── VEC ──
            def _run_vec(c=ctx, fn=vec_fn):
                return fn(c)

            t_vec = _time_it(_run_vec, N_WARMUP, N_REPEAT)
            med_vec = statistics.median(t_vec)

            # ── LOOP ──
            def _run_loop(p=panel, fn=loop_fn):
                return fn(p)

            t_loop = _time_it(_run_loop, N_WARMUP, N_REPEAT)
            med_loop = statistics.median(t_loop)

            # ── Speedup ──
            speedup = med_loop / med_vec if med_vec > 0 else float("inf")

            # ── 数值验证 ──
            v = vec_fn(ctx)
            l_ = loop_fn(panel).values
            diff = _max_abs_rel_diff(v, l_)
            ok = diff < 1e-8

            status = "✓" if ok else f"⚠ diff={diff:.2e}"
            print(
                f"{name:<22} {n_stocks:<7} {med_vec:<12.4f} {med_loop:<12.4f} "
                f"{speedup:<9.1f}x {diff:<12.2e} {status}"
            )

            # 清除 ctx 缓存以免影响后续 benchmark
            ctx._cache.clear()

        print("-" * 120)

    # ── 汇总对比表 ──
    print()
    print("=" * 60)
    print("功能映射对照表 (risk.py 因子 → PanelContext 方法)")
    print("=" * 60)
    for cls_name, (method, window) in sorted(RISK_MAP.items()):
        print(f"  {cls_name:<20} → ctx.{method}(window={window})")
    print()
    print("功能映射对照表 (barra.py 因子 → PanelContext 方法)")
    print("-" * 60)
    for cls_name, (method, window) in sorted(BARRA_MAP.items()):
        print(f"  {cls_name:<20} → ctx.{method}(window={window})")
    print("  LiquidityBarraFactor  → _group_rolling.rolling_mean (手动组合)")


if __name__ == "__main__":
    main()
