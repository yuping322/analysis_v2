"""财报立方体向量基类 — ``Factor.inputs`` + ``evaluate`` 统一路径。"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from analysis_v2.factor_batch.data_cube import SUBKEY_FINANCIAL_QUARTERLY

from .base import Factor
from .financial_panel_utils import (
    _float_jump_mask,
    dual_column_fallback_ttm_to_panel,
    dual_column_fallback_yoy_growth_to_panel,
    panel_yoy_to_panel,
    ttm_aligned_to_panel,
    ttm_over_ttm_to_panel,
    ttm_ratio_to_panel,
    ttm_yoy_growth_to_panel,
)

if TYPE_CHECKING:
    from .context import DataContext


class FinancialCubePassthroughFactor(Factor):
    """财务立方体单列透传（日频面板，季报已按 pub_date ffill）。"""

    _financial_field: ClassVar[str]
    _financial_subkey: ClassVar[str] = SUBKEY_FINANCIAL_QUARTERLY

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fld = getattr(cls, "_financial_field", None)
        if fld:
            sk = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"v": ("financial", fld, sk)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return np.asarray(ctx["v"], dtype=np.float32)


class FinancialCashflowCubeTTM(Factor):
    """现金流量表累计列 → TTM；立方体列 ``cf_{suffix}``（merge 前缀）。"""

    _cf_suffix: ClassVar[str]
    _ttm_abs: ClassVar[bool] = False

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sfx = getattr(cls, "_cf_suffix", None)
        if sfx:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"cum": ("financial", f"cf_{sfx}", fq)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_aligned_to_panel(
            dn,
            sy,
            ctx["cum"],
            abs_values=getattr(type(self), "_ttm_abs", False),
        )
        return np.asarray(raw, dtype=np.float32)


class FinancialIncomeCubeTTM(Factor):
    """单报表累计列 → TTM；立方体列 ``income_{suffix}``。"""

    _income_suffix: ClassVar[str]
    _ttm_abs: ClassVar[bool] = False

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sfx = getattr(cls, "_income_suffix", None)
        if sfx:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"cum": ("financial", f"income_{sfx}", fq)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_aligned_to_panel(
            dn,
            sy,
            ctx["cum"],
            abs_values=getattr(type(self), "_ttm_abs", False),
        )
        return np.asarray(raw, dtype=np.float32)


class FinancialIncomeCubeTTMDualFallback(Factor):
    """两列优先级回退 TTM（如 operating_revenue / total_revenue）。"""

    _suffix_primary: ClassVar[str]
    _suffix_fallback: ClassVar[str]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        p = getattr(cls, "_suffix_primary", None)
        f = getattr(cls, "_suffix_fallback", None)
        if p and f:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "a": ("financial", f"income_{p}", fq),
                "b": ("financial", f"income_{f}", fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = dual_column_fallback_ttm_to_panel(dn, sy, ctx["a"], ctx["b"])
        return np.asarray(raw, dtype=np.float32)


class FinancialIncomeCubeYoYGrowthDualFallback(Factor):
    """双列逐级回退 TTM 同比增长率。"""

    _growth_suffix_primary: ClassVar[str]
    _growth_suffix_fallback: ClassVar[str]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        p = getattr(cls, "_growth_suffix_primary", None)
        f = getattr(cls, "_growth_suffix_fallback", None)
        if p and f:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "a": ("financial", f"income_{p}", fq),
                "b": ("financial", f"income_{f}", fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = dual_column_fallback_yoy_growth_to_panel(dn, sy, ctx["a"], ctx["b"])
        return np.asarray(raw, dtype=np.float32)


class FinancialIncomeCubeTTMTripleFallback(Factor):
    """三列逐级回退 TTM。"""

    _sfx_a: ClassVar[str]
    _sfx_b: ClassVar[str]
    _sfx_c: ClassVar[str]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sa = getattr(cls, "_sfx_a", "")
        sb = getattr(cls, "_sfx_b", "")
        sc = getattr(cls, "_sfx_c", "")
        if sa and sb and sc:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "a": ("financial", f"income_{sa}", fq),
                "b": ("financial", f"income_{sb}", fq),
                "c": ("financial", f"income_{sc}", fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        t1 = ttm_aligned_to_panel(dn, sy, ctx["a"])
        t2 = ttm_aligned_to_panel(dn, sy, ctx["b"])
        t3 = ttm_aligned_to_panel(dn, sy, ctx["c"])
        out = np.where(np.isfinite(t1), t1, np.where(np.isfinite(t2), t2, t3))
        return np.asarray(out, dtype=np.float32)


class FinancialCubePassthroughPerShareFactor(Factor):
    """单列透传 / total_shares（日频面板，季报已 ffill）。"""

    _financial_field: ClassVar[str]
    _shares_field: ClassVar[str] = "income_total_shares"
    _financial_subkey: ClassVar[str] = SUBKEY_FINANCIAL_QUARTERLY

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fld = getattr(cls, "_financial_field", None)
        if fld:
            sk = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            sf = getattr(cls, "_shares_field", "income_total_shares")
            cls.inputs = {  # type: ignore[misc]
                "v": ("financial", fld, sk),
                "shares": ("financial", sf, sk),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        vals = np.asarray(ctx["v"], dtype=np.float64)
        shares = np.asarray(ctx["shares"], dtype=np.float64)
        out = np.where(shares != 0, vals / shares, np.nan)
        return np.asarray(out, dtype=np.float32)


class FinancialIncomeCubeTTMPerShareFactor(Factor):
    """TTM(income cumulative) / total_shares（日频面板）。"""

    _income_suffix: ClassVar[str]
    _ttm_abs: ClassVar[bool] = False
    _shares_field: ClassVar[str] = "income_total_shares"

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sfx = getattr(cls, "_income_suffix", None)
        if sfx:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            sf = getattr(cls, "_shares_field", "income_total_shares")
            cls.inputs = {  # type: ignore[misc]
                "cum": ("financial", f"income_{sfx}", fq),
                "shares": ("financial", sf, fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm = ttm_aligned_to_panel(
            dn,
            sy,
            ctx["cum"],
            abs_values=getattr(type(self), "_ttm_abs", False),
        )
        shares = np.asarray(ctx["shares"], dtype=np.float64)
        out = np.where(shares != 0, ttm / shares, np.nan)
        return np.asarray(out, dtype=np.float32)


class FinancialCubePassthroughPerShareDualFallbackFactor(Factor):
    """两列逐级回退，除以 total_shares。

    ``_primary_field``/``_fallback_field`` 为 cube 列名（含前缀，如 ``income_xx``）。
    若 ``_primary_is_ratio=True``，primary 直接输出（已是 per-share 值），回退才做除法。
    """

    _primary_field: ClassVar[str]
    _fallback_field: ClassVar[str]
    _primary_is_ratio: ClassVar[bool] = False
    _shares_field: ClassVar[str] = "income_total_shares"
    _financial_subkey: ClassVar[str] = SUBKEY_FINANCIAL_QUARTERLY

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        p = getattr(cls, "_primary_field", None)
        f = getattr(cls, "_fallback_field", None)
        if p and f:
            sk = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            sf = getattr(cls, "_shares_field", "income_total_shares")
            cls.inputs = {  # type: ignore[misc]
                "a": ("financial", p, sk),
                "b": ("financial", f, sk),
                "shares": ("financial", sf, sk),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        a = np.asarray(ctx["a"], dtype=np.float64)
        b = np.asarray(ctx["b"], dtype=np.float64)
        shares = np.asarray(ctx["shares"], dtype=np.float64)
        if getattr(type(self), "_primary_is_ratio", False):
            out = np.where(np.isfinite(a), a, np.where(shares != 0, b / shares, np.nan))
        else:
            combined = np.where(np.isfinite(a), a, b)
            out = np.where(shares != 0, combined / shares, np.nan)
        return np.asarray(out, dtype=np.float32)


class FinancialCubeTTMPerShareDualFallbackFactor(Factor):
    """双列回退 TTM，除以 total_shares。

    ``_field_primary``/``_field_fallback`` 为 cube 列名（含前缀），
    ``_field_prefix`` 可选前缀（如 ``income_`` / ``cf_`` 或空字符串用于 balance 列）。

    各列先做 TTM → fallback(np.where) → / total_shares。
    """

    _field_primary: ClassVar[str]
    _field_fallback: ClassVar[str]
    _ttm_abs: ClassVar[bool] = False
    _shares_field: ClassVar[str] = "income_total_shares"
    _financial_subkey: ClassVar[str] = SUBKEY_FINANCIAL_QUARTERLY

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        p = getattr(cls, "_field_primary", None)
        f = getattr(cls, "_field_fallback", None)
        if p and f:
            sk = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            sf = getattr(cls, "_shares_field", "income_total_shares")
            cls.inputs = {  # type: ignore[misc]
                "a": ("financial", p, sk),
                "b": ("financial", f, sk),
                "shares": ("financial", sf, sk),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        abs_v = getattr(type(self), "_ttm_abs", False)
        t1 = ttm_aligned_to_panel(dn, sy, ctx["a"], abs_values=abs_v)
        t2 = ttm_aligned_to_panel(dn, sy, ctx["b"], abs_values=abs_v)
        ttm = np.where(np.isfinite(t1), t1, t2)
        shares = np.asarray(ctx["shares"], dtype=np.float64)
        out = np.where(shares != 0, ttm / shares, np.nan)
        return np.asarray(out, dtype=np.float32)


class FinancialCubeYoYGrowthFactor(Factor):
    """累积列 → TTM → YoY 增长率 = (TTM / TTM₋₄quaters) - 1。"""

    _financial_field: ClassVar[str]
    _multiply_100: ClassVar[bool] = True

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fld = getattr(cls, "_financial_field", None)
        if fld:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"cum": ("financial", fld, fq)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_yoy_growth_to_panel(dn, sy, ctx["cum"])
        if getattr(type(self), "_multiply_100", True):
            raw = raw * 100.0
        return np.asarray(raw, dtype=np.float32)


class FinancialCubeTTMOverBalanceFactor(Factor):
    """TTM(income cumulative) / balance passthrough（日频面板）。"""

    _income_suffix: ClassVar[str]
    _balance_field: ClassVar[str]
    _ttm_abs: ClassVar[bool] = False

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sfx = getattr(cls, "_income_suffix", None)
        bal = getattr(cls, "_balance_field", None)
        if sfx and bal:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "cum": ("financial", f"income_{sfx}", fq),
                "bal": ("financial", bal, fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm = ttm_aligned_to_panel(
            dn,
            sy,
            ctx["cum"],
            abs_values=getattr(type(self), "_ttm_abs", False),
        )
        bal = np.asarray(ctx["bal"], dtype=np.float64)
        out = np.where(bal != 0, ttm / bal, np.nan)
        return np.asarray(out, dtype=np.float32)


class FinancialCubeTTMOverBalanceAvgFactor(Factor):
    """TTM(income) / avg(balance, 4 quarters)（日频面板）。"""

    _income_suffix: ClassVar[str]
    _balance_field: ClassVar[str]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sfx = getattr(cls, "_income_suffix", None)
        bal = getattr(cls, "_balance_field", None)
        if sfx and bal:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "cum": ("financial", f"income_{sfx}", fq),
                "bal": ("financial", bal, fq),
            }

    _MIN_QUARTERS_FOR_ROLLING_AVG = 4

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ttm = ttm_aligned_to_panel(dn, sy, ctx["cum"])
        bal = np.asarray(ctx["bal"], dtype=np.float64)
        n = len(bal)
        out = np.full(n, np.nan, dtype=np.float64)
        sym_obj = np.asarray(sy, dtype=object)
        for s in pd.unique(sym_obj):
            mask = sym_obj == s
            if not mask.any():
                continue
            b = np.asarray(bal[mask], dtype=np.float64)
            d_sub = pd.to_datetime(dn[mask])
            ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
            b_sorted = b[ord_idx]
            ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
            jmp_mask = _float_jump_mask(b_sorted)
            if jmp_mask.sum() < self._MIN_QUARTERS_FOR_ROLLING_AVG:
                continue
            dsp = ds.to_numpy()[jmp_mask]
            vjmp = b_sorted[jmp_mask]
            q_ser = pd.Series(vjmp, index=pd.DatetimeIndex(dsp)).sort_index()
            avg4 = q_ser.rolling(4, min_periods=4).mean()
            aligned = avg4.reindex(ds).ffill()
            rows = np.flatnonzero(mask)[ord_idx]
            mask_finite = np.isfinite(aligned.to_numpy(dtype=np.float64))
            rows_finite = rows[mask_finite]
            val_finite = aligned.to_numpy(dtype=np.float64)[mask_finite]
            ttm_rows = ttm[rows_finite]
            out[rows_finite] = np.where(val_finite != 0, ttm_rows / val_finite, np.nan)
        return np.asarray(out, dtype=np.float32)


class FinancialCubePanelYieldFactor(Factor):
    """同表两列 passthrough 相除（如 net_profit / revenue）。"""

    _num_field: ClassVar[str]
    _den_field: ClassVar[str]
    _multiply_100: ClassVar[bool] = False

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        nf = getattr(cls, "_num_field", None)
        df_ = getattr(cls, "_den_field", None)
        if nf and df_:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "num": ("financial", nf, fq),
                "den": ("financial", df_, fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        num = np.asarray(ctx["num"], dtype=np.float64)
        den = np.asarray(ctx["den"], dtype=np.float64)
        out = np.where(den != 0, num / den, np.nan)
        if getattr(type(self), "_multiply_100", False):
            out = out * 100.0
        return np.asarray(out, dtype=np.float32)


class FinancialCubeTTMOverTTMFactor(Factor):
    """TTM(field_a) / TTM(field_b) — two income cols, ratio at TTM level."""

    _num_suffix: ClassVar[str]
    _den_suffix: ClassVar[str]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        num = getattr(cls, "_num_suffix", None)
        den = getattr(cls, "_den_suffix", None)
        if num and den:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "num": ("financial", f"income_{num}", fq),
                "den": ("financial", f"income_{den}", fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_over_ttm_to_panel(dn, sy, ctx["num"], ctx["den"])
        return np.asarray(raw, dtype=np.float32)


class FinancialCashflowCubeTTMOverBalanceFactor(Factor):
    """TTM(cashflow cumulative) / balance passthrough（日频面板）。"""

    _cf_suffix: ClassVar[str]
    _balance_field: ClassVar[str]
    _ttm_abs: ClassVar[bool] = False

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        sfx = getattr(cls, "_cf_suffix", None)
        bal = getattr(cls, "_balance_field", None)
        if sfx and bal:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {  # type: ignore[misc]
                "cum": ("financial", f"cf_{sfx}", fq),
                "bal": ("financial", bal, fq),
            }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_ratio_to_panel(
            dn,
            sy,
            ctx["cum"],
            ctx["bal"],
            abs_values=getattr(type(self), "_ttm_abs", False),
        )
        return np.asarray(raw, dtype=np.float32)


class FinancialCubePanelYoYFactor(Factor):
    """Passthrough column → simple YoY = (val / val.shift(4) - 1) × 100."""

    _financial_field: ClassVar[str]
    _multiply_100: ClassVar[bool] = True

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fld = getattr(cls, "_financial_field", None)
        if fld:
            sk = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"v": ("financial", fld, sk)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = panel_yoy_to_panel(
            dn,
            sy,
            ctx["v"],
            multiply_100=getattr(type(self), "_multiply_100", True),
        )
        return np.asarray(raw, dtype=np.float32)


class FinancialCubeTTMDeltaOverTTMFactor(Factor):
    """单累计列 → TTM → delta/prev = (TTM - TTM₋₄) / |TTM₋₄| × 100."""

    _financial_field: ClassVar[str]
    _multiply_100: ClassVar[bool] = True

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fld = getattr(cls, "_financial_field", None)
        if fld:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"cum": ("financial", fld, fq)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_yoy_growth_to_panel(dn, sy, ctx["cum"])
        if getattr(type(self), "_multiply_100", True):
            raw = raw * 100.0
        return np.asarray(raw, dtype=np.float32)


class FinancialBalanceTTMYoYGrowthFactor(Factor):
    """Balance passthrough column → TTM → YoY growth = (TTM / TTM₋₄ - 1) × 100."""

    _balance_field: ClassVar[str]
    _multiply_100: ClassVar[bool] = True

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        bal = getattr(cls, "_balance_field", None)
        if bal:
            fq = getattr(cls, "_financial_subkey", SUBKEY_FINANCIAL_QUARTERLY)
            cls.inputs = {"cum": ("financial", bal, fq)}  # type: ignore[misc]

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        raw = ttm_yoy_growth_to_panel(dn, sy, ctx["cum"])
        if getattr(type(self), "_multiply_100", True):
            raw = raw * 100.0
        return np.asarray(raw, dtype=np.float32)


class FinancialCubeCustomEvalFactor(Factor):
    """多列财务数据 + 自定义 evaluate。

    子类声明:
        _financial_inputs: dict[str, str]  # input_name → financial_field
        例如 {"assets": "total_assets", "liabilities": "total_liabilities"}

    Mixin 自动将 _financial_inputs 转为 Factor.inputs 并注入 ctx。
    """

    _financial_inputs: ClassVar[dict[str, str]]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fin = getattr(cls, "_financial_inputs", {})
        if fin:
            base_inputs = getattr(cls, "inputs", {})
            if callable(base_inputs):
                base_inputs = {}
            for key, field in fin.items():
                base_inputs[key] = ("financial", field, "quarterly")
            cls.inputs = base_inputs  # type: ignore[misc]


class FinancialCubeTTMOverValuationFactor(Factor):
    """TTM(income字段) / valuation字段。

    子类声明:
        _numerator_suffix: str  (income 或 cf 后缀)
        _numerator_source: str = "income"  (income/cashflow/balance)
        _denominator_field: str  (valuation 字段名, 如 "market_cap")
    """

    _numerator_suffix: ClassVar[str]
    _numerator_source: ClassVar[str] = "income"
    _denominator_field: ClassVar[str]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        src = getattr(cls, "_numerator_source", "income")
        prefix = (
            "cf_" if src == "cashflow" else ("income_" if src == "income" else "")
        )
        num_field = f"{prefix}{cls._numerator_suffix}" if prefix else cls._numerator_suffix
        cls.inputs = {  # type: ignore[misc]
            "num": ("financial", num_field, "quarterly"),
            "den": ("valuation", cls._denominator_field, ""),
        }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        import numpy as np

        return np.where(
            ctx["den"] != 0, ctx["num"] / ctx["den"], np.nan
        ).astype(np.float32)


class FinancialCubeMultiBalanceFormulaFactor(Factor):
    """多列财务数据，子类实现 evaluate 做任意 numpy 运算。

    子类声明 _formula_inputs: dict[str, tuple[str, str, str]]
    例如 {"ca": ("financial", "current_assets", "quarterly"), ...}
    """

    _formula_inputs: ClassVar[dict[str, tuple[str, str, str]]]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        fi = getattr(cls, "_formula_inputs", {})
        if fi:
            cls.inputs = dict(fi)  # type: ignore[misc]


class FinancialCubeTTMOverSumBalanceFactor(Factor):
    """TTM(income字段) / 多列 balance 之和。

    子类声明:
        _income_suffix: str
        _balance_fields: list[str]  (balance 列名列表, 会被求和)
    """

    _income_suffix: ClassVar[str]
    _balance_fields: ClassVar[list[str]]

    def __init_subclass__(cls, **kw):  # type: ignore[no-untyped-def]
        super().__init_subclass__(**kw)
        bf = getattr(cls, "_balance_fields", [])
        cls.inputs = {"num": ("financial", f"income_{cls._income_suffix}", "quarterly")}  # type: ignore[misc]
        for i, field in enumerate(bf):
            cls.inputs[f"bal_{i}"] = ("financial", field, "quarterly")

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        import numpy as np

        denom = sum(ctx[f"bal_{i}"] for i in range(len(self._balance_fields)))
        return np.where(denom != 0, ctx["num"] / denom, np.nan).astype(np.float32)


__all__ = [
    "FinancialBalanceTTMYoYGrowthFactor",
    "FinancialCashflowCubeTTM",
    "FinancialCashflowCubeTTMOverBalanceFactor",
    "FinancialCubeCustomEvalFactor",
    "FinancialCubeMultiBalanceFormulaFactor",
    "FinancialCubePanelYieldFactor",
    "FinancialCubePanelYoYFactor",
    "FinancialCubePassthroughFactor",
    "FinancialCubePassthroughPerShareDualFallbackFactor",
    "FinancialCubePassthroughPerShareFactor",
    "FinancialCubeTTMDeltaOverTTMFactor",
    "FinancialCubeTTMOverBalanceAvgFactor",
    "FinancialCubeTTMOverBalanceFactor",
    "FinancialCubeTTMOverSumBalanceFactor",
    "FinancialCubeTTMOverValuationFactor",
    "FinancialCubeTTMPerShareDualFallbackFactor",
    "FinancialCubeTTMOverTTMFactor",
    "FinancialCubeYoYGrowthFactor",
    "FinancialIncomeCubeTTM",
    "FinancialIncomeCubeTTMDualFallback",
    "FinancialIncomeCubeTTMPerShareFactor",
    "FinancialIncomeCubeTTMTripleFallback",
    "FinancialIncomeCubeYoYGrowthDualFallback",
]
