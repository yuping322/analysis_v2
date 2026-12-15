"""四维度组合的 IC 评估与去重

复用现有设施:
- evaluation/fast_batch_evaluator.py::fast_ic_eval(panels, rets)
- evaluation/factor_correlation.py::compute_factor_correlation
- evaluation/composite/evaluation.py::fast_ic_eval_single

主流程:
1. 调 build_dimension_panel 拿合成 panel
2. 从 data_cache/market_data 构造远期收益面板
3. 调 fast_ic_eval 出 IC + 分组收益 + turnover + 综合分
4. 调 compute_factor_correlation 看子因子去重
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.fast_ic import fast_ic_eval

from .builder import build_dimension_panel
from .types import Dimension, EvaluateResult

logger = logging.getLogger(__name__)


def _load_returns_panel(
    cache_dir: str, start: str | None, end: str | None
) -> pd.DataFrame:
    """从 cache_dir 读 close 面板、计算次日收益（shift(-1)）。"""
    import glob

    base = MARKET_DATA_DIR / "daily" / "stock_daily"
    if not base.exists():
        return pd.DataFrame()
    dfs = []
    for fp in sorted(f for f in base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
        try:
            df = pd.read_parquet(fp, columns=["date", "symbol", "close"])
            df["date"] = df["date"].astype(str).str[:10]
            if start:
                df = df[df["date"] >= start]
            if end:
                df = df[df["date"] <= end]
            if not df.empty:
                dfs.append(df)
        except Exception:
            continue
    sdirs = sorted(glob.glob(str(base / "date=*")))
    if start:
        sdirs = [d for d in sdirs if d.split("date=")[1] >= start]
    if end:
        sdirs = [d for d in sdirs if d.split("date=")[1] <= end]
    for d in sdirs:
        for fname in ("data_0.parquet", "data.parquet"):
            f = f"{d}/{fname}"
            if (Path(f)).exists():
                df = pd.read_parquet(f, columns=["symbol", "close"])
                df["date"] = d.split("date=")[1]
                dfs.append(df)
                break
    if not dfs:
        return pd.DataFrame()
    ohlcv = pd.concat(dfs, ignore_index=True)
    close = ohlcv.pivot_table(
        index="date", columns="symbol", values="close"
    ).sort_index()
    close.index = pd.to_datetime(close.index)
    return close.pct_change().shift(-1)


def _panel_from_factor_panels(
    factor_panels: dict[str, pd.DataFrame], returns: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """从子因子 panel dict 出 IC 评估需要的 3 件套：
    - panels: {name: panel} (fast_ic_eval 入参)
    - rets: 远期收益
    - composite: 不直接用
    """
    nonempty = {n: p for n, p in factor_panels.items() if not p.empty}
    if not nonempty or returns.empty:
        return {}, returns, pd.DataFrame()
    common_d = returns.index
    common_s = returns.columns
    for p in nonempty.values():
        common_d = common_d.intersection(p.index)
        common_s = common_s.intersection(p.columns)
    if len(common_d) == 0 or len(common_s) == 0:
        return {}, returns, pd.DataFrame()
    aligned = {n: p.loc[common_d, common_s] for n, p in nonempty.items()}
    aligned_rets = returns.loc[common_d, common_s]
    return aligned, aligned_rets, pd.DataFrame()


def _evaluate_with_fast_ic(
    panel: pd.DataFrame, returns: pd.DataFrame, name: str
) -> dict | None:
    """单 panel 调 fast_ic_eval。"""
    if panel.empty or returns.empty:
        return None
    try:
        df = fast_ic_eval({name: panel}, returns, min_dates=20, min_stocks=50)
    except Exception as exc:
        logger.debug("fast_ic_eval %s: %s", name, exc)
        return None
    if df is None or df.empty:
        return None
    return df.iloc[0].to_dict()


def evaluate_dimension(
    dimension: Dimension,
    start: str | None = None,
    end: str | None = None,
    pool: str | list[str] | None = None,
    count: int | None = 252,
    cache_dir: str = "data_cache",
    min_coverage: float = 0.3,
) -> EvaluateResult:
    """端到端：build → IC 评估 + 子因子去重。"""
    t0 = time.time()
    build = build_dimension_panel(
        dimension,
        start=start,
        end=end,
        pool=pool,
        count=count,
        min_coverage=min_coverage,
    )
    if build.panel.empty:
        elapsed = time.time() - t0
        return EvaluateResult(
            dimension=dimension.name,
            n_dates=0,
            n_symbols=0,
            ic_mean=0.0,
            ic_std=0.0,
            ic_ir=0.0,
            ic_pos_ratio=0.0,
            ic_pvalue=1.0,
            spread_mean=0.0,
            annualized_spread=0.0,
            spread_t_stat=0.0,
            max_drawdown=0.0,
            turnover=0.0,
            score=0.0,
            elapsed_s=elapsed,
        )

    returns = _load_returns_panel(cache_dir, start, end)
    record = _evaluate_with_fast_ic(build.panel, returns, dimension.name)
    if not record:
        elapsed = time.time() - t0
        return EvaluateResult(
            dimension=dimension.name,
            n_dates=build.n_dates,
            n_symbols=build.n_symbols,
            ic_mean=0.0,
            ic_std=0.0,
            ic_ir=0.0,
            ic_pos_ratio=0.0,
            ic_pvalue=1.0,
            spread_mean=0.0,
            annualized_spread=0.0,
            spread_t_stat=0.0,
            max_drawdown=0.0,
            turnover=0.0,
            score=0.0,
            elapsed_s=elapsed,
        )

    # 子因子去重（用 compute_factor_correlation）
    corr = _factor_correlation_safe(build.sub_panels)

    elapsed = time.time() - t0
    return EvaluateResult(
        dimension=dimension.name,
        n_dates=int(record.get("n_dates", build.n_dates)),
        n_symbols=int(record.get("n_stocks", build.n_symbols)),
        ic_mean=float(record.get("ic_mean", 0.0)),
        ic_std=float(record.get("ic_std", 0.0)),
        ic_ir=float(record.get("ic_ir", 0.0)),
        ic_pos_ratio=float(record.get("ic_pos_ratio", 0.0)),
        ic_pvalue=float(record.get("ic_pvalue", 1.0)),
        spread_mean=float(record.get("spread_return", 0.0)),
        annualized_spread=float(record.get("annualized_spread", 0.0)),
        spread_t_stat=float(record.get("spread_t_stat", 0.0)),
        max_drawdown=float(record.get("max_drawdown", 0.0)),
        turnover=float(record.get("turnover", 0.0)),
        score=float(record.get("score", 0.0)),
        subfactor_correlation=corr,
        near_collinear_pairs=[],
        elapsed_s=elapsed,
    )


def _factor_correlation_safe(
    sub_panels: dict[str, pd.DataFrame],
    collinearity_threshold: float = 0.7,
) -> pd.DataFrame | None:
    if not sub_panels:
        return None
    try:
        from analysis_v2.core.factor_correlation import compute_factor_correlation
    except ImportError as exc:
        logger.debug("compute_factor_correlation unavailable: %s", exc)
        return None
    try:
        result = compute_factor_correlation(
            sub_panels, method="spearman", collinearity_threshold=collinearity_threshold
        )
        return result.correlation_matrix
    except Exception as exc:
        logger.debug("compute_factor_correlation failed: %s", exc)
        return None


def evaluate_all(
    start: str | None = None,
    end: str | None = None,
    pool: str | list[str] | None = None,
    count: int | None = 252,
    cache_dir: str = "data_cache",
    dimensions: list[Dimension] | None = None,
) -> list[EvaluateResult]:
    """批量评估多个维度。"""
    from .dimensions import ALL_DIMENSIONS

    if dimensions is None:
        dimensions = list(ALL_DIMENSIONS.values())
    return [
        evaluate_dimension(
            dim,
            start=start,
            end=end,
            pool=pool,
            count=count,
            cache_dir=cache_dir,
        )
        for dim in dimensions
    ]


__all__ = [
    "EvaluateResult",
    "evaluate_all",
    "evaluate_dimension",
]
