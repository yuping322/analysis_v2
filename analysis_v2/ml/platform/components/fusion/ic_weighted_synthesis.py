"""IC/IR 加权合成组件 — 按 IC/IR 时序给因子分配动态权重。

融合层(L3)改进：从"等权投票"改成"按历史表现加权"。

对比：
  - 等权 = 民主投票
  - IC加权 = 按过去60d的IC均值加权（收益导向）
  - IR加权 = 按信息比率加权（稳定性导向）
  - RollingIC加权 = 动态调整（自适应市场）

与 C7_Adaptive_IC 的区别：
  C7_Adaptive_IC 是策略层实现；本组件是通用 Component，
  可注入到任意 pipeline 中。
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


def _compute_datewise_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    method: str = "rank",
) -> pd.DataFrame:
    """Compute daily IC for each factor.

    factor_panel: date × symbol, columns are factor names
    returns_panel: same shape
    Returns: date × factor, IC values
    """
    from scipy.stats import spearmanr

    common_d = factor_panel.index.intersection(returns_panel.index)
    common_s = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_d) < 5 or len(common_s) < 10:
        return pd.DataFrame()

    f = factor_panel.loc[common_d, common_s]
    r = returns_panel.loc[common_d, common_s]
    factor_cols = list(f.columns)
    ic_records = []

    for date in common_d:
        f_row = f.loc[date]
        r_row = r.loc[date]
        valid = f_row.notna() & r_row.notna()
        if valid.sum() < 10:
            ic_records.append(dict.fromkeys(factor_cols, np.nan))
            continue
        rec = {}
        for col in factor_cols:
            fv = f_row[col][valid].values
            rv = r_row[col][valid].values
            if len(fv) < 10 or np.std(fv) < 1e-10 or np.std(rv) < 1e-10:
                rec[col] = np.nan
            else:
                rho, _ = spearmanr(fv, rv)
                rec[col] = float(rho) if np.isfinite(rho) else np.nan
        ic_records.append(rec)

    return pd.DataFrame(ic_records, index=common_d)


def _ic_weighted_alpha(
    f: pd.DataFrame,
    ic_df: pd.DataFrame,
    window: int | None = None,
) -> pd.Series:
    """Compute alpha as sum(f * w) where w ∝ rolling IC mean.

    If window is None, uses full-period IC mean.
    """
    if window is not None and len(ic_df) > window:
        rolling_ic = ic_df.shift(1).rolling(window, min_periods=20).mean()
    else:
        rolling_ic = ic_df.mean(axis=0, skipna=True).to_frame("ic").T

    alpha = pd.Series(0.0, index=f.index)
    common_d = f.index.intersection(rolling_ic.index)
    if len(common_d) == 0:
        return alpha

    for date in common_d:
        w = rolling_ic.loc[date]
        valid_w = w.dropna()
        if len(valid_w) == 0:
            continue
        w_norm = valid_w / valid_w.abs().sum()
        for col, weight in w_norm.items():
            if col in f.columns:
                alpha.loc[date] += f.loc[date, col].fillna(0) * weight
    return alpha


class ICWeightedSynthesisComponent(ComponentBase):
    """用全期 IC 均值做因子权重，合成单一 alpha 信号。

    权重可负（IC为负的因子被反向）。
    """

    meta = ComponentMeta(
        name="ic_weighted_synthesis",
        category="fusion.synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="IC加权 alpha 合成 — 全期 IC 均值做权重",
    )

    def __init__(self, output_name: str = "alpha"):
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        try:
            rp = ctx.panel("returns_panel")
        except KeyError:
            close = ctx.panel("close_panel")
            rp = close.pct_change(-1).shift(-1)

        ic_df = _compute_datewise_ic(fp, rp)
        if ic_df.empty:
            logger.warning("ICWeightedSynthesis: IC empty, fallback to equal-weight")
            return fp.mean(axis=1).to_frame(self.output_name)

        alpha = _ic_weighted_alpha(fp, ic_df)
        return alpha.to_frame(self.output_name)


class RollingICWeightedSynthesisComponent(ComponentBase):
    """用 trailing 60d IC 动态加权，合成单一 alpha 信号。

    与 C7_Adaptive_IC 思路相同，但作为通用 Component 注入。
    """

    meta = ComponentMeta(
        name="rolling_ic_weighted_synthesis",
        category="fusion.synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="滚动 60d IC 加权 alpha 合成 — 动态适应市场",
    )

    def __init__(
        self,
        window: int = 60,
        min_periods: int = 20,
        output_name: str = "alpha",
    ):
        self.window = window
        self.min_periods = min_periods
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        try:
            rp = ctx.panel("returns_panel")
        except KeyError:
            close = ctx.panel("close_panel")
            rp = close.pct_change(-1).shift(-1)

        ic_df = _compute_datewise_ic(fp, rp)
        if ic_df.empty or len(ic_df) < self.min_periods:
            logger.warning("RollingICWeightedSynthesis: IC empty, fallback")
            return fp.mean(axis=1).to_frame(self.output_name)

        alpha = _ic_weighted_alpha(fp, ic_df, window=self.window)
        return alpha.to_frame(self.output_name)


class IRWeightedSynthesisComponent(ComponentBase):
    """用 IC/IC_std 做权重（稳定性优先）。

    IR = mean(IC) / std(IC)，IR高的因子获得更高权重。
    """

    meta = ComponentMeta(
        name="ir_weighted_synthesis",
        category="fusion.synthesis",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel"),
        description="IR加权 alpha 合成 — IC均值/IC标准差做权重",
    )

    def __init__(self, output_name: str = "alpha"):
        self.output_name = output_name

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        try:
            rp = ctx.panel("returns_panel")
        except KeyError:
            close = ctx.panel("close_panel")
            rp = close.pct_change(-1).shift(-1)

        ic_df = _compute_datewise_ic(fp, rp)
        if ic_df.empty:
            logger.warning("IRWeightedSynthesis: IC empty, fallback")
            return fp.mean(axis=1).to_frame(self.output_name)

        ic_mean = ic_df.mean(axis=0, skipna=True).fillna(0.0)
        ic_std = ic_df.std(axis=0, skipna=True).replace(0, np.nan)
        ir = (ic_mean / ic_std).fillna(0.0).clip(-5.0, 5.0)
        w = ir / ir.abs().sum().replace(0, np.nan)
        w = w.fillna(1.0 / len(ir))

        composite = (fp * w).sum(axis=1, skipna=True)
        return composite.to_frame(self.output_name)


__all__ = [
    "ICWeightedSynthesisComponent",
    "IRWeightedSynthesisComponent",
    "RollingICWeightedSynthesisComponent",
]
