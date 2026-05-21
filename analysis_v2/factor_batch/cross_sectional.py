"""横截面变换阶段

在单股因子计算完成后，对指定因子做全市场横截面变换：
- rank: 百分位排名
- zscore: 截面标准化
- ols_residual: 截面回归残差
- ff3: Fama-French 三因子回归（ivol / ivr）

所有变换函数都是纯函数：接收 (date, symbols, data_source) 返回 {col: Series}。
"""

from __future__ import annotations

import logging
import os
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
    n_valid = float((~np.isnan(values)).sum())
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
                inc = data_source.get_financial(
                    sym, table="income", period="quarterly"
                )
                ta = _col(bal, ["total_assets"])
                tl = _col(bal, ["total_liabilities"])
                np_ = _col(inc, ["net_profit", "净利润"])
                if ta is not None and len(ta) > 0:
                    total_assets_arr[i] = float(ta.iloc[-1])
                if tl is not None and len(tl) > 0:
                    total_liab_arr[i] = float(tl.iloc[-1])
                if np_ is not None and len(np_) > 0:
                    net_profit_arr[i] = float(np_.iloc[-1])
            except Exception:  # noqa: BLE001, S112, PERF203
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
        except Exception:  # noqa: BLE001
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


def run_cross_sectional_phase(
    dates: list[str],
    symbols: list[str],
    output_dir: str,
    result=None,  # noqa: ARG001
) -> None:
    """横截面变换阶段入口。

    对每个日期，加载已有 parquet，检查依赖，运行变换，写回结果。
    """
    from analysis_v2.data.abstract_data_source import DataSourceContext  # noqa: PLC0415

    data_source = DataSourceContext.get_data_source()

    if len(symbols) < _MIN_STOCKS:
        logger.warning(
            "Cross-sectional phase skipped: only %d symbols (< %d)",
            len(symbols),
            _MIN_STOCKS,
        )
        return

    transformed_count = 0

    for date in dates:
        year = date[:4]
        date_dir = os.path.join(output_dir, year, date)
        if not os.path.isdir(date_dir):
            continue

        # 加载当天所有 parquet 文件
        import glob as _glob

        df_parts = []
        for parquet_file in sorted(_glob.glob(os.path.join(date_dir, "*.parquet"))):
            try:
                part = pd.read_parquet(parquet_file)
                if not part.empty:
                    df_parts.append(part)
            except Exception:
                logger.debug("Failed to read %s, skipping", parquet_file)
                continue

        if not df_parts:
            continue

        # 合并所有文件
        daily = df_parts[0]
        for part in df_parts[1:]:
            part_cols = [c for c in part.columns if c not in daily.columns]
            if "date" not in part.columns and "symbol" not in part.columns:
                continue
            cols_to_merge = ["date", "symbol"] + part_cols
            daily = daily.merge(
                part[cols_to_merge], on=["date", "symbol"], how="outer"
            )

        # 构建列数据字典
        df_columns: dict[str, np.ndarray] = {}
        for col in daily.columns:
            if col not in ("date", "symbol"):
                df_columns[col] = daily[col].values

        # 获取 symbol 顺序
        date_symbols = list(daily["symbol"].values)

        # 执行变换（每组 transform_fn 只执行一次）
        seen_fns: set[int] = set()
        new_columns: dict[str, pd.Series] = {}

        for col_name, entry in CROSS_SECTIONAL_REGISTRY.items():
            fn_id = id(entry["transform_fn"])
            if fn_id in seen_fns:
                continue
            seen_fns.add(fn_id)

            # 检查依赖
            deps = entry.get("depends_on", [])
            if deps and not all(d in df_columns for d in deps):
                logger.debug(
                    "[%s] Skip %s: missing deps %s",
                    date,
                    col_name,
                    [d for d in deps if d not in df_columns],
                )
                continue

            try:
                fn = entry["transform_fn"]
                # 传递额外关键字（对于需要 data_source 的函数）
                result_cols = fn(
                    date, date_symbols, df_columns, data_source=data_source
                )
                new_columns.update(result_cols)
            except Exception:
                logger.exception("[%s] Transform %s failed", date, col_name)

        if not new_columns:
            continue

        # 写入结果到 factors_cross_sectional.parquet
        _write_cross_sectional(date, date_dir, new_columns, date_symbols)
        transformed_count += len(new_columns)

    if transformed_count:
        logger.info(
            "Cross-sectional phase: %d columns transformed across %d dates",
            transformed_count,
            len(dates),
        )
    else:
        logger.info("Cross-sectional phase: no transforms applied")


def _write_cross_sectional(
    date: str,
    date_dir: str,
    new_columns: dict[str, pd.Series],
    symbols: list[str],
) -> None:
    """将横截面结果写入 factors_cross_sectional.parquet。"""
    file_path = os.path.join(date_dir, "factors_cross_sectional.parquet")

    df_new = pd.DataFrame({"date": date, "symbol": symbols})
    for col_name, series in new_columns.items():
        df_new[col_name] = series.values

    if os.path.exists(file_path):
        try:
            existing = pd.read_parquet(file_path)
            existing["date"] = existing["date"].astype(str)
            df_new["date"] = df_new["date"].astype(str)
            merged = existing.merge(
                df_new, on=["date", "symbol"], how="outer", suffixes=("", "_cs")
            )
            # 新列值优先（_cs 覆盖旧值）
            for col_name in new_columns:
                cs_col = col_name + "_cs"
                if cs_col in merged.columns:
                    merged[col_name] = merged[cs_col].fillna(merged[col_name])
                    merged = merged.drop(columns=[cs_col])
            merged.to_parquet(file_path, index=False)
            return
        except Exception:  # noqa: BLE001, S110
            pass

    df_new.to_parquet(file_path, index=False)
