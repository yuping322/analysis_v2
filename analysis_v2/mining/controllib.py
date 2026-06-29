"""Plugin 门面库 — 复用现有基础设施，不重写。

Plugin 文件统一从这里 import：

    from analysis_v2.mining.controllib import *

获得：
  - 数据访问:    panel, get_batch_ctx, PanelContext, PanelContextView
  - 面板变换:    long_to_wide, wide_to_long, build_forward_returns, to_long
  - 因子工具:    log, sqrt, sign, neg, inv, rank, zscore, sma, ema, std, rsi,
                 macd, momentum, roc, mean, max_, min_, median, skew, kurt,
                 delta, boll
                 neutralize, winsorize, standardize, postprocess
  - 验证:        ic, metrics, gate, walk_forward
  - 注册:        register, list_champions, get_champion
  - 日志:        logger

设计原则（重要）：
  1. 所有函数都是 re-export 转发，禁止重写
  2. 新增的"插件友好"辅助函数（long_to_wide / build_forward_returns 等）只做
     pandas/numpy 层面 reshape，不引入新计算语义
  3. 不新增项目依赖（只允许使用 pyproject.toml 已有的库）
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger("analysis_v2.plugin")


# ════════════════════════════════════════════════════════════════════════════
# A. 数据访问（复用 PanelContext）
# ════════════════════════════════════════════════════════════════════════════

from analysis_v2.factor_batch._panel_context import (
    PanelContext,
    get_batch_ctx,
)


class PanelContextView:
    """PanelContext 的插件友好视图。

    Plugin 不直接使用 PanelContext 内部属性（_cache / _gl / lazy ndarray），
    而是通过 view 拿 DataFrame 形式的 close / high / volume 等列，宽表或长表
    都可。
    """

    __slots__ = ("_ctx",)

    def __init__(self, ctx: PanelContext):
        self._ctx = ctx

    @property
    def ctx(self) -> PanelContext:
        return self._ctx

    @property
    def daily(self) -> pd.DataFrame:
        """原始 daily DataFrame（长表，含 symbol 列）。"""
        return self._ctx.daily

    @property
    def symbols(self) -> list[str]:
        s = self._ctx.daily["symbol"].unique() if self._ctx.daily is not None else []
        return sorted(s.tolist())

    @property
    def dates(self) -> pd.DatetimeIndex:
        d = self._ctx.daily
        if d is None or d.empty:
            return pd.DatetimeIndex([])
        if isinstance(d.index, pd.MultiIndex):
            return d.index.get_level_values(0).unique().sort_values()
        if "date" in d.columns:
            return pd.DatetimeIndex(sorted(d["date"].unique()))
        return pd.DatetimeIndex(d.index).unique().sort_values()

    def col(self, name: str) -> np.ndarray:
        """取某列的 ndarray（与 panel.close 同形）。"""
        return getattr(self._ctx, name, np.zeros(len(self._ctx.daily or [])))

    def column_wide(self, name: str) -> pd.DataFrame:
        """把列 pivot 成宽表（date × symbol）。"""
        d = self._ctx.daily
        if d is None or d.empty or name not in d.columns:
            return pd.DataFrame()
        if isinstance(d.index, pd.MultiIndex):
            return d[name].unstack("symbol")
        return d.pivot(index="date", columns="symbol", values=name)

    def has(self, name: str) -> bool:
        """检查 daily 里是否有该列（含 financial/valuation 列）。"""
        d = self._ctx.daily
        if d is None:
            return False
        if name in d.columns:
            return True
        # 检查 _fin_cache / _val_cache / _bcast_cache
        for cache_name in ("_fin_cache", "_val_cache", "_bcast_cache",
                           "_evt_cache", "_ind_cache", "_analyst_cache"):
            cache = getattr(self._ctx, cache_name, None)
            if isinstance(cache, dict) and name in cache:
                return True
        return False

    def get(self, name: str) -> np.ndarray | None:
        """取扩展列（financial/valuation/etc.），返回 ndarray 或 None。"""
        d = self._ctx.daily
        if d is not None and name in d.columns:
            return d[name].to_numpy(dtype=float)
        for cache_name in ("_fin_cache", "_val_cache", "_bcast_cache",
                           "_evt_cache", "_ind_cache", "_analyst_cache"):
            cache = getattr(self._ctx, cache_name, None)
            if isinstance(cache, dict) and name in cache:
                return cache[name]
        return None


def panel(
    symbols: list[str] | None = None,
    end_date: str | None = None,
    start_date: str | None = None,
    count: int = 500,
    data_source: Any | None = None,
    include_financial: bool = False,
    include_valuation: bool = True,
    include_broadcast: bool = False,
    include_events: bool = False,
    include_industry: bool = True,
    include_analyst: bool = True,
    daily: pd.DataFrame | None = None,
) -> PanelContextView:
    """构造 PanelContext 视图。

    Plugin 用法：

        p = panel(symbols=[...], end_date="2025-12-31", count=500)
        close_wide = p.column_wide("close")   # (date × symbol) DataFrame
        f = ema(close_wide, 20)               # 单只股票 EMA（不需 pivot）
        # 想做横截面: rank(f) — 每行 rank
    """
    cached = get_batch_ctx()
    if cached is not None:
        return PanelContextView(cached)
    if daily is not None:
        ctx = PanelContext(
            daily=daily,
            count=count,
            start_date=start_date,
            include_valuation=include_valuation,
            include_industry=include_industry,
            include_analyst=include_analyst,
        )
        return PanelContextView(ctx)
    ctx = PanelContext(
        symbols=symbols or [],
        start_date=start_date,
        start_dt=pd.Timestamp(start_date) if start_date else None,
        end_dt=pd.Timestamp(end_date) if end_date else None,
        count=count,
        data_source=data_source,
        include_financial=include_financial,
        include_valuation=include_valuation,
        include_broadcast=include_broadcast,
        include_events=include_events,
        include_industry=include_industry,
        include_analyst=include_analyst,
    )
    return PanelContextView(ctx)


# ════════════════════════════════════════════════════════════════════════════
# B. 面板 reshape 辅助（长表 ↔ 宽表，前瞻收益）
# ════════════════════════════════════════════════════════════════════════════


def to_long(daily: pd.DataFrame) -> pd.DataFrame:
    """把 MultiIndex( date, symbol ) 或单 index 转成长表（含 date / symbol 列）。"""
    if daily is None or daily.empty:
        return pd.DataFrame()
    if isinstance(daily.index, pd.MultiIndex):
        df = daily.reset_index()
    elif "date" in daily.columns and "symbol" in daily.columns:
        df = daily.copy()
    else:
        df = daily.reset_index()
        if "index" in df.columns:
            df = df.rename(columns={"index": "date"})
    if "date" not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={"index": "date"})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str)
    return df


def long_to_wide(
    long_df: pd.DataFrame,
    value_col: str,
    date_col: str = "date",
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    """长表 → 宽表（date × symbol）。

    使用 dropna=False 保留所有日期（即使该日期全 NaN），
    这样 forward returns 等"末尾空值"也能保留索引。
    """
    if long_df is None or long_df.empty or value_col not in long_df.columns:
        return pd.DataFrame()
    return long_df.pivot_table(
        index=date_col, columns=symbol_col, values=value_col,
        aggfunc="last", dropna=False,
    ).sort_index()


def wide_to_long(wide: pd.DataFrame, value_name: str = "value") -> pd.DataFrame:
    """宽表 → 长表（含 date / symbol / value 列）。"""
    if wide is None or wide.empty:
        return pd.DataFrame(columns=["date", "symbol", value_name])
    df = wide.stack(future_stack=True).reset_index()
    df.columns = list(df.columns[:-1]) + [value_name]
    return df


def build_forward_returns(
    close_wide: pd.DataFrame,
    horizon: int = 5,
) -> pd.DataFrame:
    """从前瞻价格构建 forward returns 宽表（每行的 T → T+h 收益）。"""
    if close_wide is None or close_wide.empty:
        return pd.DataFrame()
    return close_wide.pct_change(periods=horizon).shift(-horizon)


def build_returns_from_long(
    long_df: pd.DataFrame,
    price_col: str = "close",
    horizon: int = 5,
    date_col: str = "date",
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    """从长表构建前瞻收益宽表。"""
    long_df = long_df.sort_values([symbol_col, date_col])
    long_df = long_df.copy()
    long_df[f"fwd_{horizon}d"] = (
        long_df.groupby(symbol_col)[price_col].shift(-horizon) / long_df[price_col] - 1.0
    )
    return long_to_wide(long_df, f"fwd_{horizon}d", date_col, symbol_col)


# ════════════════════════════════════════════════════════════════════════════
# C. 因子工具（复用 core/transform）
# ════════════════════════════════════════════════════════════════════════════

from analysis_v2.core.transform import (
    safe_log as log,
    safe_sqrt as sqrt,
    safe_sign as sign,
    safe_negate as neg,
    safe_inverse as inv,
    safe_rank as rank,
    safe_zscore as zscore,
    safe_sma as sma,
    safe_ema as ema,
    safe_std as std,
    safe_rsi as rsi,
    safe_macd as macd,
    safe_momentum as momentum,
    safe_roc as roc,
    safe_mean as mean,
    safe_max as max_,
    safe_min as min_,
    safe_median as median,
    safe_skew as skew,
    safe_kurt as kurt,
    safe_delta as delta,
    safe_boll as boll,
    SAFE_EXPR_FUNCS,
)

__all__ = [
    "log", "sqrt", "sign", "neg", "inv", "rank", "zscore",
    "sma", "ema", "std", "rsi", "macd", "momentum", "roc",
    "mean", "max_", "min_", "median", "skew", "kurt", "delta", "boll",
    "SAFE_EXPR_FUNCS",
]


# ════════════════════════════════════════════════════════════════════════════
# D. 预处理（复用 factors/preprocess）
# ════════════════════════════════════════════════════════════════════════════

from analysis_v2.factors.preprocess import (
    winsorize_series as _winsorize_series,
    standardize_series as _standardize_series,
    neutralize_series as _neutralize_series,
    winsorize_cross_section,
    standardize_cross_section,
    neutralize_cross_section,
    cross_sectional_rank as _cs_rank,
    postprocess_factor_df,
)

# Series 级别（单只股票/单段时间序列）
winsorize = _winsorize_series
standardize = _standardize_series
neutralize = _neutralize_series
cs_rank = _cs_rank  # 跨截面 rank（DataFrame）


# ════════════════════════════════════════════════════════════════════════════
# E. 验证（复用 core/ic_core）
# ════════════════════════════════════════════════════════════════════════════

from analysis_v2.core.ic_core import (
    cross_sectional_ic as _cross_sectional_ic,
    ic_summary as _ic_summary,
    ic_mean,
    ic_std,
    ic_ir,
    ic_positive_ratio,
    ic_significance,
    ic_decay,
    ic_half_life,
    multi_period_ic,
)


def ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    method: str = "rank",
    min_stocks: int = 5,
) -> pd.Series:
    """截面 IC 序列。

    Args:
        factor:  宽表 DataFrame（date_index × symbol_columns）
        returns: 宽表 DataFrame（date_index × symbol_columns）
        method:  'rank' (spearman) | 'pearson'
    """
    if factor is None or returns is None or factor.empty or returns.empty:
        return pd.Series(dtype=float)
    return _cross_sectional_ic(factor, returns, method=method, min_stocks=min_stocks)


def metrics(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    method: str = "rank",
) -> dict[str, float]:
    """综合指标。"""
    s = ic(factor, returns, method=method)
    return _ic_summary(s)


def gate(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    min_abs_ic: float = 0.02,
    min_ic_ir: float = 0.3,
    min_pos_ratio: float = 0.52,
    min_n_periods: int = 60,
) -> tuple[bool, dict[str, float]]:
    """质量门禁。返回 (passed, metrics_dict)。

    完美 IC（ic_std==0, abs(ic_mean)≥0.99）→ ir 视为 +inf（强信号），
    直接通过 IR 门槛。
    """
    m = metrics(factor, returns)
    ic_mean = m.get("ic_mean", 0.0)
    ic_std = m.get("ic_std", 0.0)
    ic_ir = m.get("ic_ir", 0.0)
    # 完美 IC 处理：std=0 + |mean|>=0.99 视为强信号
    if ic_std == 0 and abs(ic_mean) >= 0.99:
        ic_ir = float("inf")
        m["ic_ir"] = ic_ir
    # inf/NaN 友好：inf 通过任何 IR 门槛，NaN 不通过
    import math
    ir_ok = (
        math.isnan(ic_ir) is False
        and (math.isinf(ic_ir) or ic_ir >= min_ic_ir)
    )
    passed = (
        abs(ic_mean) >= min_abs_ic
        and ir_ok
        and m.get("ic_positive_ratio", 0.0) >= min_pos_ratio
        and m.get("n_dates", 0) >= min_n_periods
    )
    return passed, m


# ════════════════════════════════════════════════════════════════════════════
# F. 向量化批计算（复用 _vectorize）
# ════════════════════════════════════════════════════════════════════════════

from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide


# ════════════════════════════════════════════════════════════════════════════
# G. 注册（复用 ChampionRegistry）
# ════════════════════════════════════════════════════════════════════════════

from analysis_v2.mining.champion_registry import (
    ChampionRegistry as _ChampionRegistry,
    ChampionFactor,
    DEFAULT_CHAMPIONS_DIR,
)


def _get_registry(storage_path: str | None = None) -> _ChampionRegistry:
    """获取/构造 registry。"""
    return _ChampionRegistry(storage_path=storage_path or DEFAULT_CHAMPIONS_DIR)


def register(
    name: str,
    factor: Any = None,  # noqa: ARG001 — 占位，metrics 必须由调用方传
    metrics_dict: dict[str, float] | None = None,
    source: str = "plugin",
    storage_path: str | None = None,
    expression: str | None = None,
    parent_names: list[str] | None = None,
    auto_register: bool = True,
) -> ChampionFactor | None:
    """注册一个 champion 因子。

    Args:
        name: 因子唯一名
        factor: 因子值（Series/DataFrame），仅用于统计摘要
        metrics_dict: 指标 dict（必填）
        source: 命名空间 — 写入 expression 字段（默认 '<plugin>' 形式）
        storage_path: 自定义 storage 路径
        expression: 自定义 expression 字符串（默认 `<{source}/{name}>`）
        parent_names: 父因子名（plugin 链式合成用）
        auto_register: True 时立刻持久化；False 仅返回不写入

    Plugin 命名空间约定：
        source="plugin/01_time_series"  → expression="<plugin/01_time_series/ts_ema_macd>"
    """
    if not metrics_dict:
        logger.warning("register(%s): metrics_dict is empty, skip", name)
        return None
    expr = expression or f"<{source}/{name}>"
    reg = _get_registry(storage_path)
    if not auto_register:
        # 调试用，仅构造不持久化
        return ChampionFactor(name=name, expression=expr, metrics=dict(metrics_dict))
    return reg.register(
        name=name,
        expression=expr,
        metrics=dict(metrics_dict),
        parent_names=parent_names,
    )


def list_champions(
    source: str | None = None,
    storage_path: str | None = None,
) -> list[ChampionFactor]:
    """列出 champion 因子。

    Args:
        source: 过滤来源命名空间（如 "plugin" / "plugin/01_time_series" / "ga"）
    """
    reg = _get_registry(storage_path)
    items = list(reg._champions.values())
    if source is None:
        return items
    return [c for c in items if c.expression.startswith(f"<{source}/") or c.expression == f"<{source}>"]


def get_champion(
    name: str,
    storage_path: str | None = None,
) -> ChampionFactor | None:
    reg = _get_registry(storage_path)
    return reg._champions.get(name)


# ════════════════════════════════════════════════════════════════════════════
# H. 兼容：walk_forward（复用 mining/walk_forward）
# ════════════════════════════════════════════════════════════════════════════

def walk_forward(*args, **kwargs):
    """直接代理到 mining.walk_forward.run_walk_forward"""
    from analysis_v2.mining.walk_forward import run_walk_forward
    return run_walk_forward(*args, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
# I. 多周期 IC（辅助）
# ════════════════════════════════════════════════════════════════════════════

def multi_ic(
    factor: pd.DataFrame,
    close_wide: pd.DataFrame,
    periods: list[int] | None = None,
) -> dict[int, float]:
    """多周期 IC 摘要。

    Args:
        factor: 宽表因子
        close_wide: 宽表收盘价
        periods: 持有期列表（默认 [1, 5, 10, 20]）
    """
    if factor is None or close_wide is None or factor.empty or close_wide.empty:
        return {}
    periods = periods or [1, 5, 10, 20]
    out: dict[int, float] = {}
    for h in periods:
        rets = build_forward_returns(close_wide, h)
        s = ic(factor, rets)
        valid = s.dropna()
        if len(valid) > 0:
            out[h] = float(valid.mean())
    return out


# ════════════════════════════════════════════════════════════════════════════
# 模块导出
# ════════════════════════════════════════════════════════════════════════════

__all__ = [
    # A. 数据
    "panel", "PanelContext", "PanelContextView", "get_batch_ctx",
    # B. reshape
    "to_long", "long_to_wide", "wide_to_long",
    "build_forward_returns", "build_returns_from_long",
    # C. 因子
    "log", "sqrt", "sign", "neg", "inv", "rank", "zscore",
    "sma", "ema", "std", "rsi", "macd", "momentum", "roc",
    "mean", "max_", "min_", "median", "skew", "kurt", "delta", "boll",
    "SAFE_EXPR_FUNCS",
    # D. 预处理
    "winsorize", "standardize", "neutralize", "cs_rank",
    "winsorize_cross_section", "standardize_cross_section", "neutralize_cross_section",
    "postprocess_factor_df",
    # E. 验证
    "ic", "metrics", "gate", "walk_forward",
    "ic_mean", "ic_std", "ic_ir", "ic_positive_ratio",
    "ic_significance", "ic_decay", "ic_half_life", "multi_period_ic",
    "multi_ic",
    # F. 向量化
    "get_or_create_ctx", "vec_to_wide",
    # G. 注册
    "register", "list_champions", "get_champion", "ChampionFactor",
    "DEFAULT_CHAMPIONS_DIR",
    # H. walk_forward
    "walk_forward",
    # logger
    "logger",
]
