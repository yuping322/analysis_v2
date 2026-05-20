"""将 VECTOR_BATCH_SPECS 内的非 Factor 实现桥接为 Factor 子类（与向量化批量同语义）。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from numpy.random import default_rng

from analysis_v2.core.config import WARMUP_MARGIN
from analysis_v2.core.utils import trim_result as trim_result_fn
from analysis_v2.factor_batch.batch_engine import (
    _ALIAS_MAP,
    expand_engine_column_set,
)
from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups

from .base import Factor, FactorBase, FactorRegistry
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

if TYPE_CHECKING:
    from .context import DataContext

logger = logging.getLogger(__name__)

# 单票/批量面板重建：与 batch_engine 中 compute_* 所需列对齐
BRIDGE_PANEL_INPUTS: dict[str, tuple[str, str, str]] = {
    "open": ("ohlcv", "open", "qfq"),
    "high": ("ohlcv", "high", "qfq"),
    "low": ("ohlcv", "low", "qfq"),
    "close": ("ohlcv", "close", "qfq"),
    "volume": ("ohlcv", "volume", "qfq"),
    "amount": ("ohlcv", "amount", "qfq"),
    "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    "turnover": ("ohlcv", "turnover", "qfq"),
    "outstanding_share": ("ohlcv", "outstanding_share", "qfq"),
}


class _CanonTargets:
    __slots__ = ("value",)

    def __init__(self) -> None:
        self.value: dict[str, tuple[str, str]] | None = None


_CANON_VECTOR_TARGETS = _CanonTargets()


def _dummy_daily_for_probe() -> pd.DataFrame:
    rng = default_rng(0)
    n = 120
    sym_s1 = ["S1"] * (n // 2)
    sym_s2 = ["S2"] * (n - n // 2)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n),
            "symbol": sym_s1 + sym_s2,
            "open": rng.random(n) * 100 + 10,
            "high": rng.random(n) * 100 + 20,
            "low": rng.random(n) * 100 + 5,
            "close": rng.random(n) * 100 + 10,
            "volume": rng.random(n) * 1e6 + 1e3,
            "amount": rng.random(n) * 1e8 + 1e5,
            "turnover_rate": rng.random(n) * 5,
            "turnover": rng.random(n) * 0.05,
            "outstanding_share": rng.random(n) * 1e9 + 1e8,
        }
    )


def _resolve_batch_column(spec_n: str, canon: str, cols: set[str]) -> str | None:
    if spec_n in cols:
        return spec_n
    if canon in cols:
        return canon
    for src, dst in _ALIAS_MAP.items():
        if dst == spec_n and src in cols:
            return src
    return None


# 规范注册名 -> (引擎 group_id, 组输出列名)；探测不到时用下列映射补齐。
_VECTOR_BRIDGE_MANUAL_TARGETS: dict[str, tuple[str, str]] = {
    "atr_norm": ("risk_metrics", "atr_norm_14"),
    "downside_risk": ("risk_metrics", "downside_risk_20"),
    "aroon_down": ("aroon_rsrs", "aroon_down_25"),
    "price_momentum_strength": ("momentum_quality", "price_momentum_strength_20"),
}


def _merge_manual_vector_bridge_targets(
    out_map: dict[str, tuple[str, str]],
    eng: dict[str, tuple[object, list[str]]],
) -> None:
    for canon, (gid, batch_col) in _VECTOR_BRIDGE_MANUAL_TARGETS.items():
        if canon in out_map:
            continue
        if gid not in eng:
            continue
        try:
            FactorRegistry.get(canon)
        except ValueError:
            continue
        out_map.setdefault(canon, (gid, batch_col))


def build_canonical_vector_batch_targets() -> dict[str, tuple[str, str]]:
    """规范名 -> (向量化 group_id, group 输出列名)。"""
    if _CANON_VECTOR_TARGETS.value is not None:
        return _CANON_VECTOR_TARGETS.value

    daily = _dummy_daily_for_probe()
    out_map: dict[str, tuple[str, str]] = {}
    for gid, (fn, names) in get_engine_batch_groups().items():
        try:
            gdf = fn(daily)
        except API_EXCEPTIONS as e:  # noqa: BLE001 — 探针仅用于建映射，容忍任意组内失败
            logger.debug("vector probe skip group %s: %s", gid, e)
            continue
        colset = set(gdf.columns)
        for spec_n in names:
            try:
                inst = FactorRegistry.get(spec_n)
            except ValueError:
                continue
            canon = inst.name
            batch_col = _resolve_batch_column(spec_n, canon, colset)
            if batch_col is None:
                continue
            out_map.setdefault(canon, (gid, batch_col))

    _merge_manual_vector_bridge_targets(out_map, get_engine_batch_groups())

    _CANON_VECTOR_TARGETS.value = out_map
    return out_map


def invalidate_vector_bridge_targets_cache() -> None:
    _CANON_VECTOR_TARGETS.value = None


def _ctx_to_panel_df(ctx: DataContext) -> pd.DataFrame:
    n = len(ctx.group_labels)
    dt = ctx.get_field("__date__")
    sym = ctx.get_field("__symbol__")
    if dt is None or sym is None or len(dt) != n or len(sym) != n:
        return pd.DataFrame()
    dct: dict[str, Any] = {
        "date": pd.to_datetime(dt, errors="coerce"),
        "symbol": sym,
    }
    for k in ctx:
        if k in ("__date__", "__symbol__"):
            continue
        v = ctx[k]
        if len(v) != n:
            continue
        dct[k] = v
    return pd.DataFrame(dct)


class VectorBatchBridgedFactor(Factor):
    """基类：子类由 register 动态生成并填入 _group_id / _batch_column / 元信息。"""

    _is_vector_bridge: ClassVar[bool] = True
    inputs = BRIDGE_PANEL_INPUTS
    _group_id: ClassVar[str] = ""
    _batch_column: ClassVar[str] = ""

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        daily = _ctx_to_panel_df(ctx)
        if daily.empty or daily.shape[0] != len(ctx.group_labels):
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        fn, _ = get_engine_batch_groups()[self._group_id]
        try:
            full = fn(daily, only_columns=expand_engine_column_set(self._batch_column))
        except API_EXCEPTIONS:  # noqa: BLE001 — 与批量路径一致容错
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        col = self._batch_column
        if col not in full.columns:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        return np.asarray(full[col].to_numpy(), dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        count = kwargs.get("count")
        fetch_count = max((count or 300) + WARMUP_MARGIN, 250)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)
        idx_name = df.index.name
        has_date_col = "date" in df.columns
        if has_date_col and idx_name == "date":
            dfc = df.copy()
            dfc = dfc.rename_axis("_date").reset_index()
            dfc = dfc.drop(columns=["date"])
            dfc = dfc.rename(columns={"_date": "date"})
        else:
            dfc = df.reset_index()
            first = dfc.columns[0]
            if first != "date":
                dfc = dfc.rename(columns={first: "date"})
        dfc["date"] = pd.to_datetime(dfc["date"], errors="coerce")
        dfc["symbol"] = symbol
        fn, _ = get_engine_batch_groups()[self._group_id]
        try:
            full = fn(dfc, only_columns=expand_engine_column_set(self._batch_column))
        except API_EXCEPTIONS:  # noqa: BLE001
            return pd.Series(dtype=float)
        if self._batch_column not in full.columns:
            return pd.Series(dtype=float)
        arr = np.asarray(full[self._batch_column].to_numpy(), dtype=float)
        idx = pd.DatetimeIndex(pd.to_datetime(dfc["date"].to_numpy(), errors="coerce"))
        ser = pd.Series(arr, index=idx, name=self.name)
        return trim_result_fn(ser, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        use_process: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """与 ``compute`` 同语义（向量组 + trim），避免 ``evaluate`` 与单票路径偏差。"""
        return FactorBase.compute_batch(
            self,
            symbols,
            end_date=end_date,
            serial=True,
            use_process=use_process,
            **kwargs,
        )


def _make_bridged_class(
    canon: str, group_id: str, batch_col: str, meta: FactorBase
) -> type[VectorBatchBridgedFactor]:
    meta_category = meta.category or "technical"
    meta_description = meta.description or ""
    meta_detail = getattr(meta, "detail", "") or ""

    pcopy = dict(getattr(meta, "params", None) or {})

    class _Bridged(VectorBatchBridgedFactor):
        _group_id = group_id
        _batch_column = batch_col
        category = meta_category
        description = meta_description
        detail = meta_detail
        params = pcopy

    _Bridged.__name__ = f"VectorBridged_{canon.replace('.', '_')}"
    _Bridged.__qualname__ = _Bridged.__name__
    return _Bridged


_SYNTHETIC_OSCILLATOR_OUTPUTS: dict[str, str] = {
    "macd_dif": "macd_dif",
    "macd_dea": "macd_dea",
    "macd_hist": "macd_hist",
    "kdj_k": "kdj_k",
    "kdj_d": "kdj_d",
    "kdj_j": "kdj_j",
}


def register_synthetic_vector_output_factors() -> None:
    """注册只能通过向量 oscillators 组产出的子列（无独立 FactorBase 的规范名）。"""
    gid = "oscillators"
    for fname, bcol in _SYNTHETIC_OSCILLATOR_OUTPUTS.items():
        try:
            FactorRegistry.get(fname)
        except ValueError:
            pass
        else:
            continue
        cls_ = type(
            f"_SynthOsc_{fname.replace('.', '_')}",
            (VectorBatchBridgedFactor,),
            {"_group_id": gid, "_batch_column": bcol},
        )
        inst = cls_()
        inst.name = fname
        inst.category = "technical"
        inst.description = f"向量子列 {fname}"
        inst.detail = ""
        FactorRegistry.register(fname, inst)


def register_bridged_vector_factors() -> None:
    """FactorRegistry 就绪后调用：替换 VECTOR 清单内仍为 FactorBase 的项；
    然后注册仅存在于引擎输出中、尚未在 FactorRegistry 登记的名称。"""
    invalidate_vector_bridge_targets_cache()
    targets = build_canonical_vector_batch_targets()
    skipped = 0
    replaced = 0
    for canon in sorted(targets.keys()):
        try:
            inst = FactorRegistry.get(canon)
        except ValueError:
            continue
        if isinstance(inst, Factor):
            skipped += 1
            continue
        gid, batch_col = targets[canon]
        cls_ = _make_bridged_class(canon, gid, batch_col, inst)
        aliases = list(inst.aliases) if inst.aliases else []
        FactorRegistry.register(canon, cls_, aliases=aliases)
        replaced += 1
        logger.debug("Bridged %s as VectorBridged factor", canon)

    # Second pass: register engine-only factor names not in FactorRegistry.
    new_engine_only = 0
    daily = _dummy_daily_for_probe()
    for gid, (fn, names) in get_engine_batch_groups().items():
        try:
            gdf = fn(daily)
        except API_EXCEPTIONS as e:  # noqa: BLE001 — 探针仅用于建映射，容忍任意组内失败
            logger.debug("vector probe 2nd-pass skip group %s: %s", gid, e)
            continue
        colset = set(gdf.columns)
        group_category = "talib" if gid == "talib" else "technical"
        for spec_n in names:
            try:
                FactorRegistry.get(spec_n)
            except ValueError:
                pass
            else:
                continue
            batch_col = _resolve_batch_column(spec_n, spec_n, colset)
            if batch_col is None:
                continue
            cls_ = type(
                f"_VBB_{gid}_{spec_n.replace('.', '_')}",
                (VectorBatchBridgedFactor,),
                {
                    "_group_id": gid,
                    "_batch_column": batch_col,
                    "category": group_category,
                    "description": f"向量引擎因子 {spec_n}",
                    "detail": "",
                },
            )
            FactorRegistry.register(spec_n, cls_)
            new_engine_only += 1

    logger.info(
        "Bridge summary: %d skipped (already Factor), %d replaced, %d new engine-only",
        skipped,
        replaced,
        new_engine_only,
    )
