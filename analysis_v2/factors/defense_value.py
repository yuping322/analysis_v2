"""
估值因子 — 来自 evaluate_defense_alpha_theme.py add_defense_quality

因子:
    - value_earnings_yield: 1/PE (E/P)
    - value_book_to_price: 1/PB (B/P)
    - value_pb_raw: log(PB)
    - value_ps_inv: 1/PS
    - value_pcf_inv: 1/PCF
    - value_composite: 等权排名合成

依赖:
    - PE, PB, PS, PCF 数据从 stock_valuation 加载
    - market_data/daily/stock_valuation/date=*/*.parquet
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


class _ValuePanelFactor(FactorBase):
    """Shared vectorized batch path for valuation-derived factors."""

    valuation_column = ""

    def _transform_values(self, values: np.ndarray) -> np.ndarray:
        return values

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        values = np.asarray(ctx.val(self.valuation_column), dtype=float)
        result = self._transform_values(values)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


def _load_valuation_panel(
    symbol: str,
    col: str,
    end_date: str | None = None,
    count: int = 500,
) -> pd.Series | None:
    """从 stock_valuation parquet 加载序列（通过 FactorCache）。"""
    from ..core import FactorCache

    cache = FactorCache()
    if end_date and count:
        from datetime import timedelta

        end_dt = pd.to_datetime(end_date)
        start_dt = end_dt - timedelta(days=int(count * 1.5))
        start = start_dt.strftime("%Y-%m-%d")
    else:
        start = "2000-01-01"

    cache_key = (col, start, end_date)
    wide_cache = globals().setdefault("_VAL_WIDE_CACHE", {})
    if cache_key not in wide_cache:
        panel = cache.load_meta_panel("stock_valuation", start, end_date)
        if not isinstance(panel, dict) or not panel:
            return None
        frames = []
        for date_str, df in panel.items():
            if col in df.columns and "symbol" in df.columns:
                sub = df[["symbol", col]].copy()
                sub["_dt"] = pd.Timestamp(date_str)
                sub["_sym"] = sub["symbol"].astype(str).str.lower().str.strip()
                frames.append(sub)
        if not frames:
            return None
        all_df = pd.concat(frames, ignore_index=True)
        wide_cache[cache_key] = all_df.pivot_table(index="_dt", columns="_sym", values=col, aggfunc="first").sort_index()

    wide = wide_cache[cache_key]
    sym = symbol.lower().strip()
    if sym not in wide.columns:
        return None
    result = wide[sym].dropna()
    if result.empty:
        return None
    if count and len(result) > count:
        result = result.iloc[-count:]
    return result


@FactorRegistry.register("value_earnings_yield", aliases=["VALUE_EARNINGS_YIELD", "EP"])
class ValueEarningsYieldFactor(_ValuePanelFactor):
    """E/P 比率 — 1/PE，盈利收益率。"""

    name = "value_earnings_yield"
    category = "defense_value"
    description = "盈利收益率 — 1/PE"
    min_history = 20
    valuation_column = "pe_ratio"

    def _transform_values(self, values: np.ndarray) -> np.ndarray:
        denominator = np.clip(values, 1e-10, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = 1.0 / denominator
        return np.where(np.isfinite(result), result, np.nan)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        pe = _load_valuation_panel(
            symbol, "pe_ratio", end_date=end_date, count=count or 250
        )
        if pe is None or pe.empty:
            return pd.Series(dtype=float)
        result = 1.0 / pe.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
        return _trim_result(result, count)


# ── 2. value_book_to_price: 1/PB ──────────────────────────────


@FactorRegistry.register("value_book_to_price", aliases=["VALUE_BOOK_TO_PRICE", "BP"])
class ValueBookToPriceFactor(_ValuePanelFactor):
    """B/P 比率 — 1/PB，市净率倒数。"""

    name = "value_book_to_price"
    category = "defense_value"
    description = "市净率倒数 — 1/PB"
    min_history = 20
    valuation_column = "pb_ratio"

    def _transform_values(self, values: np.ndarray) -> np.ndarray:
        denominator = np.where(values == 0, np.nan, values)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / denominator

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        pb = _load_valuation_panel(
            symbol, "pb_ratio", end_date=end_date, count=count or 250
        )
        if pb is None or pb.empty:
            return pd.Series(dtype=float)
        result = 1.0 / pb.replace(0, np.nan)
        return _trim_result(result, count)


# ── 3. value_pb_raw: log(PB) ──────────────────────────────────


@FactorRegistry.register("value_pb_raw", aliases=["VALUE_PB_RAW"])
class ValuePbRawFactor(_ValuePanelFactor):
    """log(PB) — 对数市净率。"""

    name = "value_pb_raw"
    category = "defense_value"
    description = "对数市净率 — log(PB)"
    min_history = 20
    valuation_column = "pb_ratio"

    def _transform_values(self, values: np.ndarray) -> np.ndarray:
        cleaned = np.where(values == 0, np.nan, values)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.clip(cleaned, 1.0, None))

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        pb = _load_valuation_panel(
            symbol, "pb_ratio", end_date=end_date, count=count or 250
        )
        if pb is None or pb.empty:
            return pd.Series(dtype=float)
        result = np.log(pb.replace(0, np.nan).clip(lower=1))
        return _trim_result(result, count)


# ── 4. value_ps_inv: 1/PS ─────────────────────────────────────


@FactorRegistry.register("value_ps_inv", aliases=["VALUE_PS_INV"])
class ValuePsInvFactor(_ValuePanelFactor):
    """市销率倒数 — 1/PS。"""

    name = "value_ps_inv"
    category = "defense_value"
    description = "市销率倒数 — 1/PS"
    min_history = 20
    valuation_column = "ps_ratio"

    def _transform_values(self, values: np.ndarray) -> np.ndarray:
        denominator = np.where(values == 0, np.nan, values)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / denominator

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        ps = _load_valuation_panel(
            symbol, "ps_ratio", end_date=end_date, count=count or 250
        )
        if ps is None or ps.empty:
            return pd.Series(dtype=float)
        result = 1.0 / ps.replace(0, np.nan)
        return _trim_result(result, count)


# ── 5. value_pcf_inv: 1/PCF ───────────────────────────────────


@FactorRegistry.register("value_pcf_inv", aliases=["VALUE_PCF_INV"])
class ValuePcfInvFactor(_ValuePanelFactor):
    """市现率倒数 — 1/PCF。"""

    name = "value_pcf_inv"
    category = "defense_value"
    description = "市现率倒数 — 1/PCF"
    min_history = 20
    valuation_column = "pcf_ratio"

    def _transform_values(self, values: np.ndarray) -> np.ndarray:
        denominator = np.where(values == 0, np.nan, values)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / denominator

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        pcf = _load_valuation_panel(
            symbol, "pcf_ratio", end_date=end_date, count=count or 250
        )
        if pcf is None or pcf.empty:
            return pd.Series(dtype=float)
        result = 1.0 / pcf.replace(0, np.nan)
        return _trim_result(result, count)


# ── 6. value_composite: 等权排名合成 ─────────────────────────


@FactorRegistry.register("value_composite", aliases=["VALUE_COMPOSITE"])
class ValueCompositeFactor(FactorBase):
    """综合估值得分 — 等权平均各估值因子的百分位排名。

    注: 这是一个跨截面因子，compute() 返回单个股票的截面排名。
        实际使用中推荐使用 compute_batch() 获取完整面板。
    """

    name = "value_composite"
    category = "defense_value"
    description = "综合估值得分 — 等权排名合成"
    min_history = 20

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        pe = ValueEarningsYieldFactor()._transform_values(ctx.val("pe_ratio"))
        pb = ValueBookToPriceFactor()._transform_values(ctx.val("pb_ratio"))
        ps = ValuePsInvFactor()._transform_values(ctx.val("ps_ratio"))
        pcf = ValuePcfInvFactor()._transform_values(ctx.val("pcf_ratio"))
        values = pd.DataFrame(
            {
                "date": pd.to_datetime(ctx.daily["date"]).to_numpy(),
                "ep": pe,
                "bp": pb,
                "sp": ps,
                "cfp": pcf,
            }
        )
        ranked = values.groupby("date", sort=False)[["ep", "bp", "sp", "cfp"]].rank(
            pct=True
        )
        result = ranked.mean(axis=1, skipna=True).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        # 逐只股票的估值排名在截面有意义，这里做合理近似
        count = kwargs.get("count") or 250
        val_factors = []
        for col, _name in [
            ("pe_ratio", "ep"),
            ("pb_ratio", "bp"),
            ("ps_ratio", "sp"),
            ("pcf_ratio", "cfp"),
        ]:
            s = _load_valuation_panel(symbol, col, end_date=end_date, count=count)
            if s is not None and not s.empty:
                if col == "pe_ratio":
                    s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
                elif col in ("pb_ratio", "ps_ratio", "pcf_ratio"):
                    s = 1.0 / s.replace(0, np.nan)
                val_factors.append(s)
        if len(val_factors) < 2:
            return pd.Series(dtype=float)
        combined = pd.concat(val_factors, axis=1).mean(axis=1)
        return _trim_result(combined, count)


# ── Panel computation function ─────────────────────────────


def compute_value_panels(
    pe: pd.DataFrame | None = None,
    pb: pd.DataFrame | None = None,
    ps: pd.DataFrame | None = None,
    pcf: pd.DataFrame | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """全量计算估值因子面板，返回 {name: panel}

    匹配 evaluate_defense_alpha_theme.add_defense_quality 的估值部分。
    需要外部传入 PE/PB/PS/PCF 面板数据（如 stock_valuation 面板）。
    """
    panels: dict[str, pd.DataFrame] = {}

    if pe is not None and not pe.empty:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace(
            [np.inf, -np.inf, 0], np.nan
        )
    if pb is not None and not pb.empty:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
        panels["value_pb_raw"] = np.log(pb.replace(0, np.nan).clip(lower=1))
    if ps is not None and not ps.empty:
        panels["value_ps_inv"] = 1.0 / ps.replace(0, np.nan)
    if pcf is not None and not pcf.empty:
        panels["value_pcf_inv"] = 1.0 / pcf.replace(0, np.nan)

    # 综合估值得分
    val_cols = [
        k
        for k in [
            "value_earnings_yield",
            "value_book_to_price",
            "value_ps_inv",
            "value_pcf_inv",
        ]
        if k in panels
    ]
    if len(val_cols) >= 2:
        val_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in val_cols], axis=1, keys=val_cols
        )
        panels["value_composite"] = val_ranked.T.groupby(level=0).mean().T

    return panels


class ValueBatch:
    """Batch computation wrapper for value panels."""

    _compute_panels = staticmethod(compute_value_panels)
