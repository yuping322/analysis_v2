"""向量化因子批处理引擎

提供 _BatchCollector 和 build_batch_groups / compute_batch_factors 入口。
compute_batch_factors 通过 batch_vector_engine 的 get_engine_batch_groups() 调度。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from ._group_rolling import (
    pct_change as _rpct,
)
from ._group_rolling import (
    rolling_dot as _rdot,
)
from ._group_rolling import (
    rolling_ewm_alpha as _rewm,
)
from ._group_rolling import (
    rolling_kurt as _rkurt,
)
from ._group_rolling import (
    rolling_max as _rmax,
)
from ._group_rolling import (
    rolling_mean as _rm,
)
from ._group_rolling import (
    rolling_min as _rmin,
)
from ._group_rolling import (
    rolling_rank as _rrank,
)
from ._group_rolling import (
    rolling_skew as _rskew,
)
from ._group_rolling import (
    rolling_std as _rs,
)
from ._group_rolling import (
    rolling_sum as _rsum,
)
from ._group_rolling import (
    rolling_var as _rvar,
)
from ._group_rolling import (
    shift as _rshift,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# _BatchCollector — 延迟 concat 避免 pandas 碎片化
# ═══════════════════════════════════════════════════════════════


class _BatchCollector:
    """收集列赋值，最后一次性 concat，避免 pandas 碎片化。"""

    def __init__(self, base_df: pd.DataFrame):
        self._base = base_df
        self._data: dict[str, np.ndarray] = {}
        self._idx = base_df.index

    @property
    def index(self):
        return self._idx

    @property
    def columns(self):
        return self._base.columns.tolist() + list(self._data.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._data or key in self._base.columns

    def __getitem__(self, key: str):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        return self._base[key]

    def __setitem__(self, key: str, value):
        if isinstance(value, pd.Series):
            self._data[key] = value.to_numpy(copy=False)
        elif isinstance(value, np.ndarray):
            self._data[key] = value
        else:
            self._data[key] = np.asarray(value)

    def get(self, key: str, default=None):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        if key in self._base.columns:
            return self._base[key]
        return default

    def build(self) -> pd.DataFrame:
        base = self._base.reset_index(drop=True)
        if not self._data:
            return base
        data_df = pd.DataFrame(
            {k: pd.Series(v, index=self._idx) for k, v in self._data.items()},
        ).reset_index(drop=True)
        return pd.concat([base, data_df], axis=1)


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════


def _get_group_labels(df: pd.DataFrame) -> np.ndarray:
    """从 DataFrame 的 symbol 列生成连续的整数组标签。"""
    return pd.factorize(df["symbol"].values, sort=False)[0]


def _ret(df: pd.DataFrame) -> np.ndarray:
    """日收益率 (pct_change)。"""
    return _rpct(df["close"].values, _get_group_labels(df), 1)


def _get_vol_base(daily: pd.DataFrame, gl: np.ndarray) -> np.ndarray:
    """获取量价因子计算用的基础序列。

    优先使用 turnover_rate（换手率），以匹配商业数据标准；
    然后回退到 turnover, volume/outstanding_share, 最后 raw volume。
    """
    if "turnover_rate" in daily.columns and daily["turnover_rate"].notna().any():
        return daily["turnover_rate"].values
    if "turnover" in daily.columns:
        return daily["turnover"].values * 100
    if "outstanding_share" in daily.columns:
        os_safe = daily["outstanding_share"].values.copy()
        os_safe[os_safe == 0] = np.nan
        return daily["volume"].values / os_safe * 100
    return daily["volume"].values



def _true_range(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, gl: np.ndarray
) -> np.ndarray:
    """True Range"""
    prev_close = _rshift(close, gl, 1)
    hml = high - low
    hmc = np.abs(high - prev_close)
    lmc = np.abs(low - prev_close)
    return np.maximum(np.maximum(hml, hmc), lmc)



# ═══════════════════════════════════════════════════════════════
# ATR HFQ 回退
# ═══════════════════════════════════════════════════════════════


def _apply_atr_hfq_fallback(
    collector: _BatchCollector,
    daily: pd.DataFrame,
    hfq_daily: pd.DataFrame | None = None,
) -> None:
    """ATR HFQ 回退：用 HFQ 数据算 ATR，填充已有 QFQ 计算结果。"""
    if hfq_daily is None or hfq_daily.empty:
        return
    if "ATR14_raw" not in collector and "ATR6_raw" not in collector:
        return

    gl = _get_group_labels(hfq_daily)
    hh = hfq_daily["high"].values
    ll = hfq_daily["low"].values
    cc = hfq_daily["close"].values

    tr = _true_range(hh, ll, cc, gl)
    for w, label in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
        if label in collector:
            hfq_atr = _rewm(tr, gl, 1.0 / w, 1)
            existing = collector._data.get(label)
            if existing is not None:
                collector._data[label] = np.where(
                    np.isnan(existing) & ~np.isnan(hfq_atr), hfq_atr, existing
                )


# ═══════════════════════════════════════════════════════════════
# 别名映射
# ═══════════════════════════════════════════════════════════════

_ALIAS_MAP: dict[str, str] = {
    "vol_5": "VOL5",
    "vol_10": "VOL10",
    "vol_20": "VOL20",
    "vol_60": "VOL60",
    "vol_120": "VOL120",
    "vroc_6": "VROC6",
    "vroc_12": "VROC12",
    "vstd_6": "VSTD6",
    "vstd_10": "VSTD10",
    "vstd_20": "VSTD20",
    "vema_5": "VEMA5",
    "vema_10": "VEMA10",
    "vema_12": "VEMA12",
    "vema_26": "VEMA26",
    "vosc": "VOSC",
    "ma_5": "MA5",
    "ma_10": "MA10",
    "ma_20": "MA20",
    "ma_60": "MA60",
    "ma_120": "MA120",
    "roc_6": "ROC6",
    "roc_12": "ROC12",
    "roc_20": "ROC20",
    "roc_60": "ROC60",
    "roc_120": "ROC120",
    "bias_5": "BIAS5",
    "bias_10": "BIAS10",
    "bias_20": "BIAS20",
    "bias_60": "BIAS60",
    "rsi_6": "RSI6",
    "rsi_14": "RSI14",
    "atr_14": "ATR14",
    "atr_6": "ATR6",
    "willr_14": "WILLR14",
    "mfi_14": "MFI14",
    "trix_5": "TRIX5",
    "mass": "MASS",
    "psy": "PSY",
    "vr": "VR",
    "ar": "AR",
    "br": "BR",
    "cr_20": "CR20",
    "wvad": "WVAD",
    "cmf_20": "CMF20",
    "vwap": "VWAP",
    "obv": "OBV",
    "mawvad": "MAWVAD",
    "arbr": "ARBR",
    "bbic": "BBIC",
    "vdea": "VDEA",
    "vmacd": "VMACD",
    "boll_up": "boll_up_ratio",
    "boll_down": "boll_down_ratio",
    "aroon_down_25": "aroon_down",
    "atr_norm_14": "atr_norm",
    "rogers_satchell_vol_20": "rogers_satchell_vol",
}


def _apply_alias_map(collector: _BatchCollector, requested: set[str]) -> None:
    """为已计算的因子列添加别名列。

    Parameters
    ----------
    collector : _BatchCollector
        已收集了因子列值的 collector。
    requested : set[str]
        请求的因子名（含别名）。
    """
    computed = set(collector._data.keys())

    # 1. 静态别名映射（仅当别名也被请求时才复制）
    for src, dst in _ALIAS_MAP.items():
        if src in computed and dst in requested and dst not in collector:
            collector[dst] = collector._data[src].copy()

    # 2. 自动别名 (FactorRegistry)
    try:
        from ..factors import FactorRegistry

        for name in computed:
            aliases = FactorRegistry.get_aliases(name)
            for alias in aliases:
                if alias in requested and alias not in collector:
                    collector[alias] = collector._data[name].copy()
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# Batch 主入口

def compute_batch_factors(
    daily: pd.DataFrame,
    requested: Iterable[str],
    hfq_daily: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """唯一向量化因子入口。

    根据 requested 自动选择需要执行的 group 函数。
    用 _BatchCollector 延迟 concat 避免 pandas 碎片化。

    Parameters
    ----------
    daily : pd.DataFrame
        OHLCV 数据，须含 date, symbol, open, high, low, close, volume 列。
    requested : Iterable[str]
        请求的因子名列表。
    hfq_daily : pd.DataFrame | None
        可选 HFQ 数据，用于 ATR_raw 的 HFQ fallback。

    Returns
    -------
    result_df : pd.DataFrame
        因子 DataFrame (含 date, symbol + 所有计算的因子列)。
    errors : list[tuple[str, str]]
        Group 级错误列表，格式 [(group_name, error_msg)]。
    """
    requested_set = set(requested)
    collector = _BatchCollector(daily[["date", "symbol"]])
    errors: list[tuple[str, str]] = []

    # 展开别名 → 规范名，确保只请求别名时对应 group 也会被触发
    _resolved: set[str] = set(requested_set)
    _alias_map_rev = {v: k for k, v in _ALIAS_MAP.items()}
    for name in requested_set:
        if name in _alias_map_rev:
            _resolved.add(_alias_map_rev[name])

    from .batch_vector_engine import get_engine_batch_groups

    for group_name, (func, available) in get_engine_batch_groups().items():
        needed = [c for c in available if c in _resolved]
        if not needed:
            continue
        try:
            group_result = func(daily)
        except Exception as e:
            logger.warning("Group %s failed: %s", group_name, e)
            errors.append((group_name, str(e)))
            continue
        for col in needed:
            if col in group_result.columns:
                collector[col] = group_result[col]

    # ATR HFQ 回退
    if {"atr_14", "ATR14_raw", "atr_6", "ATR6_raw"} & _resolved:
        _apply_atr_hfq_fallback(collector, daily, hfq_daily)

    # 别名映射
    _apply_alias_map(collector, requested_set)

    return collector.build(), errors


_AUTO_GROUPS_CACHE: dict[str, tuple[Any, list[str]]] | None = None
_AUTO_GROUPS_CACHE_LOCK = threading.Lock()


def _invalidate_auto_groups_cache() -> None:
    global _AUTO_GROUPS_CACHE
    with _AUTO_GROUPS_CACHE_LOCK:
        _AUTO_GROUPS_CACHE = None


def _engine_managed_factor_names() -> frozenset[str]:
    from .engine_group_specs import ENGINE_GROUP_SPECS

    return frozenset(n for _, _, names in ENGINE_GROUP_SPECS for n in names)


def build_batch_groups() -> dict[str, tuple[Any, list[str]]]:
    """构建 Phase1 ``eval_*`` 分组（排除向量引擎组产出的因子名）。"""
    global _AUTO_GROUPS_CACHE
    if _AUTO_GROUPS_CACHE is not None:
        return _AUTO_GROUPS_CACHE

    from collections import defaultdict
    from typing import Any as _Any

    from ..factors import FactorRegistry
    from ..factors.base import ExpressionFactor, FactorBase
    from ..factors.context import DataContext
    from .group_builder import make_group_key

    engine_names = _engine_managed_factor_names()
    buckets: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()

    for cat in FactorRegistry.list_categories():
        for fname in FactorRegistry.list_factors(category=cat):
            if fname in seen or fname in engine_names:
                continue
            seen.add(fname)
            try:
                fac = FactorRegistry.get(fname)
            except (ValueError, KeyError):
                continue
            if isinstance(fac, ExpressionFactor):
                continue
            if not isinstance(fac, FactorBase):
                continue
            input_map = fac.batch_input_map()
            if not input_map:
                continue
            buckets[make_group_key(input_map)].append(fname)

    result: dict[str, tuple[_Any, list[str]]] = {}

    def _make_runner(fnames: list[str]):
        def _run(daily: pd.DataFrame) -> pd.DataFrame:
            from ..factors import FactorRegistry as _FR
            from ..factors.context import DataContext as _DC

            panel = daily.reset_index(drop=True)
            base = panel[["date", "symbol"]].copy()
            fac0 = _FR.get(fnames[0])
            ctx = _DC.from_df(
                panel,
                fac0.batch_input_map(),
                mode="batch",
                symbol_col="symbol",
            )
            out_cols: dict[str, np.ndarray] = {}
            base_map = fac0.batch_input_map()
            for n in fnames:
                fac = _FR.get(n)
                imap = fac.batch_input_map()
                if imap != base_map:
                    ctx_n = _DC.from_df(
                        panel, imap, mode="batch", symbol_col="symbol"
                    )
                    out_cols[n] = np.asarray(fac.evaluate(ctx_n), dtype=float)
                else:
                    out_cols[n] = np.asarray(fac.evaluate(ctx), dtype=float)
            return pd.concat([base, pd.DataFrame(out_cols)], axis=1)

        return _run

    for key, fnames in sorted(buckets.items()):
        if not fnames:
            continue
        result[f"eval_{key}"] = (_make_runner(list(fnames)), list(fnames))

    with _AUTO_GROUPS_CACHE_LOCK:
        if _AUTO_GROUPS_CACHE is None:
            _AUTO_GROUPS_CACHE = result
    return _AUTO_GROUPS_CACHE


def _compute_fallback_context_from_daily(daily: pd.DataFrame):
    """从 OHLCV 面板构造 ``DataContext``（供 compute fallback 测试/调试）。"""
    from ..factors.context import DataContext

    panel = daily.reset_index(drop=True)
    data: dict[str, np.ndarray] = {}
    for col in panel.columns:
        if col in ("date", "symbol"):
            continue
        if pd.api.types.is_numeric_dtype(panel[col]):
            data[col] = panel[col].to_numpy(dtype=np.float32, copy=False)
    data["__date__"] = pd.to_datetime(panel["date"], errors="coerce").to_numpy(
        dtype="datetime64[ns]"
    )
    data["__symbol__"] = panel["symbol"].astype(str).to_numpy(copy=False)
    return DataContext(
        data=data,
        group_labels=panel["symbol"].to_numpy(copy=False),
        mode="batch",
    )
