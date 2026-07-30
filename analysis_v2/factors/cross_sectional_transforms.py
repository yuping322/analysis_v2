"""横截面变换纯函数与注册表

所有变换函数都是纯函数：接收 (date, symbols, df_columns, data_source=None)
返回 {col: Series}。其中 df_columns: dict[str, np.ndarray] 为该列原始值逐
symbol 对齐的数组（与 symbols 同序等长）。
被 factors/cross_sectional.py 引用注册为 CrossSectionalFactor。
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)

# 最小截面样本数
_MIN_STOCKS = 30
_MIN_FINITE = 5
_MIN_OBS = 10
_EPS = 1e-10

# ─────────────────────────────────────────────────────────────────
# 纯数学辅助函数
# ─────────────────────────────────────────────────────────────────


def _cs_rank(values: np.ndarray) -> np.ndarray:
    """百分位排名（1 - ascending rank）。"""
    mask = ~np.isnan(values)
    n_valid = float(mask.sum())
    if n_valid == 0:
        return np.full_like(values, np.nan)
    return 1.0 - stats.rankdata(values, nan_policy="omit") / n_valid


def _cs_zscore(values: np.ndarray) -> np.ndarray:
    """截面 z-score 标准化。"""
    mask = np.isfinite(values)
    if mask.sum() < _MIN_FINITE:
        return np.full_like(values, np.nan)
    mean = np.mean(values[mask])
    std = np.std(values[mask])
    if std < _EPS:
        return np.zeros_like(values)
    return (values - mean) / std


def _cs_regress_residual(y: np.ndarray, x_arr: np.ndarray) -> np.ndarray:
    """OLS 截面回归残差。"""
    mask = np.isfinite(y) & np.all(np.isfinite(x_arr), axis=1)
    if mask.sum() < _MIN_OBS:
        return np.full_like(y, np.nan)
    model = LinearRegression().fit(x_arr[mask], y[mask])
    residuals = np.full_like(y, np.nan)
    residuals[mask] = y[mask] - model.predict(x_arr[mask])
    return residuals


# ─────────────────────────────────────────────────────────────────
# 变换函数
# ─────────────────────────────────────────────────────────────────

# 从 guosheng.py 移入的常量
_WINDOW = 60


def _col(df: pd.DataFrame | None, candidates: list[str]):
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty:
        return None
    for c in candidates:
        if c in df.columns:
            return df[c].astype(float)
    return None


def transform_rank_1m(
    date: str,  # noqa: ARG001
    symbols: list[str],
    df_columns: dict[str, np.ndarray],
    data_source=None,  # noqa: ARG001
) -> dict[str, pd.Series]:
    """对 rank_1m 原始值（20日收益率）做全截面百分位排名。"""
    vals = df_columns.get("rank_1m")
    if vals is None or len(vals) == 0:
        return {}
    ranked = _cs_rank(vals)
    result = pd.Series(ranked, index=pd.Index(symbols, name="symbol"))
    return {"rank_1m": result}


def transform_relative_strength(
    date: str,  # noqa: ARG001
    symbols: list[str],
    df_columns: dict[str, np.ndarray],
    data_source=None,  # noqa: ARG001
) -> dict[str, pd.Series]:
    """对 relative_strength 原始值（momentum）做全截面 z-score。"""
    vals = df_columns.get("relative_strength")
    if vals is None or len(vals) == 0:
        return {}
    z = _cs_zscore(vals)
    result = pd.Series(z, index=pd.Index(symbols, name="symbol"))
    return {"relative_strength": result}


def transform_value_residual(
    date: str,  # noqa: ARG001
    symbols: list[str],
    df_columns: dict[str, np.ndarray],
    data_source=None,
) -> dict[str, pd.Series]:
    """log(mcap) ~ log(assets) + log(np) + log(liab)，返回残差。"""
    log_mcap_vals = df_columns.get("value_residual")
    if log_mcap_vals is None or len(log_mcap_vals) == 0:
        return {}

    # 从 data_source 获取截面财务数据
    total_assets_arr = np.full(len(symbols), np.nan)
    net_profit_arr = np.full(len(symbols), np.nan)
    total_liab_arr = np.full(len(symbols), np.nan)

    if data_source is not None:
        for i, sym in enumerate(symbols):
            try:
                bal = data_source.get_financial(
                    sym, table="balance", period="quarterly"
                )
                inc = data_source.get_financial(sym, table="income", period="quarterly")
                ta = _col(bal, ["total_assets"])
                tl = _col(bal, ["total_liabilities"])
                np_ = _col(inc, ["net_profit", "净利润"])
                if ta is not None and len(ta) > 0:
                    total_assets_arr[i] = float(ta.iloc[-1])
                if tl is not None and len(tl) > 0:
                    total_liab_arr[i] = float(tl.iloc[-1])
                if np_ is not None and len(np_) > 0:
                    net_profit_arr[i] = float(np_.iloc[-1])
            except Exception:  # noqa: S112, PERF203
                continue

    # 过滤无效值
    valid = (
        np.isfinite(log_mcap_vals)
        & (log_mcap_vals > 0)
        & (total_assets_arr > 0)
        & (total_liab_arr > 0)
        & (net_profit_arr > 0)
    )
    if valid.sum() < _MIN_STOCKS:
        return {}

    log_assets = np.log(total_assets_arr)
    log_np = np.log(net_profit_arr)
    log_liab = np.log(total_liab_arr)
    x_arr = np.column_stack([log_assets, log_np, log_liab])
    y = log_mcap_vals.copy()

    residuals = _cs_regress_residual(y, x_arr)
    result = pd.Series(residuals, index=pd.Index(symbols, name="symbol"))
    return {"value_residual": result}


def _compute_ff_factors(
    data_source,
    symbols: list[str],
    end_date: str | None,
    window: int = 60,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """构建 FF 三因子回归所需数据。"""
    bench_daily = data_source.get_stock_daily(
        "000300.XSHG", end_date=end_date, count=window + 20
    )
    if bench_daily is None or len(bench_daily) < window:
        return {}, np.array([]), np.array([]), np.array([])

    bench_close = bench_daily["close"].to_numpy()
    bench_ret = np.diff(np.log(bench_close))
    if len(bench_ret) < window:
        return {}, np.array([]), np.array([]), np.array([])

    bench_ret = bench_ret[-window:]

    stock_rets: dict[str, np.ndarray] = {}
    market_caps_dict: dict[str, float] = {}
    equity_dict: dict[str, float] = {}

    for sym in symbols:
        daily_df = data_source.get_stock_daily(sym, end_date=end_date, count=window + 5)
        if daily_df is None or len(daily_df) < window:
            continue
        close_arr = daily_df["close"].to_numpy()
        ret_arr = np.diff(np.log(close_arr))
        if len(ret_arr) >= window:
            stock_rets[sym] = ret_arr[-window:]

        val_df = data_source.get_valuation(sym, end_date=end_date)
        bal_df = data_source.get_financial(sym, table="balance", period="quarterly")
        mc = _col(val_df, ["market_cap"])
        eq = _col(bal_df, ["total_equity"])
        if mc is not None and len(mc) > 0:
            market_caps_dict[sym] = float(mc.iloc[-1])
        if eq is not None and len(eq) > 0:
            equity_dict[sym] = float(eq.iloc[-1])

    if len(stock_rets) < _MIN_STOCKS:
        return {}, np.array([]), np.array([]), np.array([])

    valid_syms = list(stock_rets.keys())
    mcaps = np.array([market_caps_dict.get(s, 0) for s in valid_syms])
    eqvals = np.array([equity_dict.get(s, 0) for s in valid_syms])
    bps_arr = np.where(mcaps > 0, eqvals / mcaps, 0.0)

    size_median = np.median(mcaps[mcaps > 0]) if (mcaps > 0).any() else 0.0
    bp_median = np.median(bps_arr[bps_arr > 0]) if (bps_arr > 0).any() else 0.0

    n = len(valid_syms)
    smb = np.ones(n)
    hml = np.ones(n)
    for i, sym in enumerate(valid_syms):
        mc = market_caps_dict.get(sym, 0)
        bp = bps_arr[i]
        smb[i] = -1 if mc < size_median else 1
        hml[i] = -1 if bp > bp_median else 1

    return stock_rets, bench_ret, smb, hml


def _run_ff_regression(
    stock_rets: dict[str, np.ndarray],
    bench_ret: np.ndarray,
    smb: np.ndarray,
    hml: np.ndarray,
    mode: str = "ivol",
) -> dict[str, float]:
    """逐股 OLS 回归，返回 ivol 或 ivr。"""
    import statsmodels.api as sm  # noqa: PLC0415

    results: dict[str, float] = {}
    for i, sym in enumerate(list(stock_rets.keys())):
        ret = stock_rets[sym]
        if len(ret) != len(bench_ret) or len(bench_ret) == 0:
            continue
        smb_i = smb[i] * bench_ret
        hml_i = hml[i] * bench_ret
        x = np.column_stack([bench_ret, smb_i, hml_i])
        x = sm.add_constant(x)
        try:
            model = sm.OLS(ret, x).fit()
            if mode == "ivol":
                residual = ret - x @ model.params
                ivol = float(np.std(residual, ddof=1))
                if not np.isnan(ivol):
                    results[sym] = ivol
            else:
                ivr = 1 - float(model.rsquared)
                if not np.isnan(ivr):
                    results[sym] = ivr
        except Exception:
            logger.debug("FF regression failed for %s", sym)
            continue
    return results


def transform_ff3(
    date: str,
    symbols: list[str],
    df_columns,  # noqa: ARG001
    data_source=None,
) -> dict[str, pd.Series]:
    """FF3 因子回归：同时产出 gs_ivol_60 和 gs_ivr_60。"""
    if data_source is None:
        return {}
    if len(symbols) < _MIN_STOCKS:
        return {}

    stock_rets, bench_ret, smb, hml = _compute_ff_factors(
        data_source, symbols, date, window=60
    )
    if len(stock_rets) < _MIN_STOCKS or len(bench_ret) == 0:
        return {}

    ivol_results = _run_ff_regression(stock_rets, bench_ret, smb, hml, mode="ivol")
    ivr_results = _run_ff_regression(stock_rets, bench_ret, smb, hml, mode="ivr")

    result: dict[str, pd.Series] = {}
    idx = pd.Index(symbols, name="symbol")

    if ivol_results:
        result["gs_ivol_60"] = pd.Series(
            [ivol_results.get(s, np.nan) for s in symbols], index=idx
        )
    if ivr_results:
        result["gs_ivr_60"] = pd.Series(
            [ivr_results.get(s, np.nan) for s in symbols], index=idx
        )
    return result


# ─────────────────────────────────────────────────────────────────
# 注册表
# ─────────────────────────────────────────────────────────────────

# 每个变换函数签名: (date, symbols, df_columns, data_source=None) -> {col: Series}
TransformFn = Callable[..., dict[str, pd.Series]]

CROSS_SECTIONAL_REGISTRY: dict[str, dict] = {
    "rank_1m": {
        "transform_fn": transform_rank_1m,
        "depends_on": ["rank_1m"],
    },
    "relative_strength": {
        "transform_fn": transform_relative_strength,
        "depends_on": ["relative_strength"],
    },
    "value_residual": {
        "transform_fn": transform_value_residual,
        "depends_on": ["value_residual"],
    },
    "gs_ivol_60": {
        "transform_fn": transform_ff3,
        "depends_on": [],
    },
    "gs_ivr_60": {
        "transform_fn": transform_ff3,
        "depends_on": [],
    },
}


# ─────────────────────────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────────────────────────
