"""Weighted Combiners — IC / IR 加权因子组合器。

提供三种加权组合方式，将多因子 panel 合成为单一 alpha 信号：

  1. ICWeightedCombiner         — 全期 IC 均值做权重
  2. IRWeightedCombiner         — 全期 IC/IC_std 做权重（稳定性优先）
  3. RollingICWeightedCombiner  — 滚动 60d IC 加权（动态适应市场）

对比等权组合：等权 = 民主投票；IC 加权 = 按"命中率"加权；
IR 加权 = 按"夏普比"加权；Rolling IC = 动态适应。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)


def _compute_ic_series_per_factor(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    method: str = "rank",
) -> pd.DataFrame:
    """计算每因子的截面 IC 时序 (返回 DataFrame date × factor)。

    内部用 scipy.stats.spearmanr 简化；正式生产场景应用 FactorEval.ic()。
    """
    from scipy.stats import spearmanr

    # 统一格式：factor_panel 可能是 MultiIndex(date,symbol) × factor
    # 需要取每个因子做独立 wide panel 来计算 IC
    if isinstance(factor_panel.index, pd.MultiIndex):
        factor_cols = list(factor_panel.columns)
        dates = sorted(factor_panel.index.get_level_values(0).unique())
        ic_records: list[dict[str, float]] = []

        for date in dates:
            mask = factor_panel.index.get_level_values(0) == date
            f_date = factor_panel.loc[mask]
            r_date = returns_panel.loc[date] if date in returns_panel.index else None
            if r_date is None:
                ic_records.append({c: np.nan for c in factor_cols})
                continue

            rec = {}
            for col in factor_cols:
                fv = f_date[col].dropna()
                common = fv.index.intersection(r_date.index)
                if len(common) < 10:
                    rec[col] = np.nan
                    continue
                f_arr = fv.loc[common].values
                r_arr = r_date.loc[common].values
                if np.std(f_arr) < 1e-10 or np.std(r_arr) < 1e-10:
                    rec[col] = np.nan
                else:
                    rho, _ = spearmanr(f_arr, r_arr)
                    rec[col] = float(rho) if np.isfinite(rho) else np.nan
            ic_records.append(rec)

        return pd.DataFrame(ic_records, index=pd.DatetimeIndex(dates))

    # Wide format: index=date, columns=symbol, factor名字不相关
    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_dates) < 5 or len(common_symbols) < 10:
        return pd.DataFrame()

    f = factor_panel.loc[common_dates, common_symbols]
    r = returns_panel.loc[common_dates, common_symbols]
    # 单因子场景：列就是股票代码，只有一个因子
    factor_cols = [str(f.columns.name or "factor")]
    ic_records = []

    for date in common_dates:
        f_row = f.loc[date]
        r_row = r.loc[date]
        valid = f_row.notna() & r_row.notna()
        if valid.sum() < 10:
            ic_records.append({c: np.nan for c in factor_cols})
            continue
        fv = f_row[valid].values
        rv = r_row[valid].values
        if np.std(fv) < 1e-10 or np.std(rv) < 1e-10:
            ic_records.append({c: np.nan for c in factor_cols})
        else:
            rho, _ = spearmanr(fv, rv)
            ic_records.append({factor_cols[0]: float(rho) if np.isfinite(rho) else np.nan})

    return pd.DataFrame(ic_records, index=common_dates)


class ICWeightedCombiner(ComponentBase):
    """IC 加权组合 — 用全期截面 IC 均值做因子权重。

    权重归一化为 sum=1，方向不变（IC 为负的因子被自动反向）。
    """

    meta = ComponentMeta(
        name="ic_weighted_combiner",
        category="fusion.combine",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="IC 加权因子组合 — 全期 IC 均值做权重",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        clip_ic: float = 0.05,
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.clip_ic = clip_ic

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        try:
            rp = ctx.panel("returns_panel")
        except KeyError:
            close = ctx.panel("close_panel")
            rp = close.pct_change(-1).shift(-1)

        factor_cols = self.factor_cols or [
            c for c in fp.columns
            if c not in {"date", "symbol", "stock_id", "trade_date"}
        ]

        ic_df = _compute_ic_series_per_factor(fp[factor_cols], rp)
        if ic_df.empty:
            logger.warning("ICWeightedCombiner: IC computation returned empty")
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        ic_mean = ic_df.mean(axis=0, skipna=True).fillna(0.0)
        # 方向对齐：IC 为负的因子反向（不减，反转）
        signed = ic_mean.copy()
        # 软截断（避免极端 IC 主导）
        signed = signed.clip(-1.0, 1.0)
        # 转换为非负权重：方向因子 w ∝ IC（允许负值）
        # 实际应用中常用 w ∝ IC (allow negative) 或 w ∝ |IC| * sign(IC)
        total_abs = signed.abs().sum()
        if total_abs == 0:
            w = pd.Series(1.0 / len(signed), index=signed.index)
        else:
            w = signed / total_abs
        w = w.fillna(1.0 / len(signed))

        composite = (fp[factor_cols] * w).sum(axis=1, skipna=True)
        return composite.to_frame(self.output_name)


class IRWeightedCombiner(ComponentBase):
    """IR 加权组合 — 用 IC 均值 / IC 标准差做权重（稳定性优先）。

    与 IC 加权的区别：IC=0.10±0.05 (IR=2) 比 IC=0.20±0.20 (IR=1) 更值得信。
    """

    meta = ComponentMeta(
        name="ir_weighted_combiner",
        category="fusion.combine",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="IR 加权因子组合 — IC 均值/IC 标准差做权重",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        try:
            rp = ctx.panel("returns_panel")
        except KeyError:
            close = ctx.panel("close_panel")
            rp = close.pct_change(-1).shift(-1)

        factor_cols = self.factor_cols or [
            c for c in fp.columns
            if c not in {"date", "symbol", "stock_id", "trade_date"}
        ]

        ic_df = _compute_ic_series_per_factor(fp[factor_cols], rp)
        if ic_df.empty:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        ic_mean = ic_df.mean(axis=0, skipna=True)
        ic_std = ic_df.std(axis=0, skipna=True).replace(0, np.nan)
        ir = (ic_mean / ic_std).fillna(0.0)
        # 软截断
        ir = ir.clip(-5.0, 5.0)
        total_abs_ir = ir.abs().sum()
        if total_abs_ir == 0:
            w = pd.Series(1.0 / len(ir), index=ir.index)
        else:
            w = ir / total_abs_ir
        w = w.fillna(1.0 / len(ir))

        composite = (fp[factor_cols] * w).sum(axis=1, skipna=True)
        return composite.to_frame(self.output_name)


class RollingICWeightedCombiner(ComponentBase):
    """滚动 IC 加权 — 用 trailing 60d IC 均值做权重（动态适应市场）。

    与 C7_Adaptive_IC 策略类似，但作为通用 Component 注入到任意 pipeline。
    适合因子 IC 时变性强的场景。
    """

    meta = ComponentMeta(
        name="rolling_ic_weighted_combiner",
        category="fusion.combine",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="滚动 IC 加权因子组合 — trailing 60d",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        window: int = 60,
        min_periods: int = 20,
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.window = window
        self.min_periods = min_periods

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        try:
            rp = ctx.panel("returns_panel")
        except KeyError:
            close = ctx.panel("close_panel")
            rp = close.pct_change(-1).shift(-1)

        factor_cols = self.factor_cols or [
            c for c in fp.columns
            if c not in {"date", "symbol", "stock_id", "trade_date"}
        ]

        ic_df = _compute_ic_series_per_factor(fp[factor_cols], rp)
        if ic_df.empty:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        # 滚动 IC 均值（用 t 之前 window 期的 IC，不包含 t，避免前视）
        rolling_ic = ic_df.shift(1).rolling(
            self.window, min_periods=self.min_periods
        ).mean()

        # 对齐到原 factor_panel 索引
        # fp 是 date × symbol 形式，rolling_ic 是 date × factor
        common_dates = fp.index.intersection(rolling_ic.index)
        if len(common_dates) == 0:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        fp_aligned = fp.loc[common_dates].copy()
        # 按日截面加权
        alpha_values = pd.Series(
            0.0, index=fp_aligned.index, name=self.output_name
        )
        for date in common_dates:
            w = rolling_ic.loc[date]
            valid_w = w.dropna()
            if len(valid_w) == 0:
                continue
            total_abs_w = valid_w.abs().sum()
            w_norm = valid_w / total_abs_w if total_abs_w != 0 else pd.Series(1.0 / len(valid_w), index=valid_w.index)
            w_norm = w_norm.fillna(0.0)
            for col, weight in w_norm.items():
                if col in fp_aligned.columns:
                    alpha_values.loc[date] += fp_aligned.loc[date, col].fillna(0) * weight

        return alpha_values.to_frame(self.output_name)
