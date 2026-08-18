"""Portfolio Combiners — 组合优化的通用 Component。

提供三种组合优化方式：
  1. InverseVolCombiner           — 逆波动率加权（波动率低=权重高）
  2. RiskParityCombiner           — 风险平价（每因子贡献相同风险）
  3. LedoitWolfMinVarianceOptimizer — Ledoit-Wolf 收缩估计 + 最小方差

对比等权组合：等权 = 无视风险；逆波动率 = 最粗糙的风控；
风险平价 = 每因子贡献相同风险；最小方差 = 最优夏普(理论上)。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
)

logger = logging.getLogger(__name__)


class InverseVolCombiner(ComponentBase):
    """逆波动率加权 — 按因子时序波动的倒数做权重。

    波动率低的因子获得更高权重（信号更稳定）。
    权重归一化为 sum=1。
    """

    meta = ComponentMeta(
        name="inverse_vol_combiner",
        category="fusion.portfolio",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel",),
        description="逆波动率因子加权 — 低波因子权重高",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        vol_window: int = 60,
        min_periods: int = 20,
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.vol_window = vol_window
        self.min_periods = min_periods

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c not in {"date", "symbol", "stock_id", "trade_date"}
        ]

        # 计算每因子时序波动率
        factor_vols: dict[str, float] = {}
        for col in factor_cols:
            if col not in fp.columns:
                continue
            vals = fp[col].values
            valid = vals[~np.isnan(vals)]
            if len(valid) < self.min_periods:
                factor_vols[col] = 1.0
            else:
                factor_vols[col] = max(float(np.nanstd(valid)), 1e-10)

        # 逆波动率权重
        inv_vol = {col: 1.0 / vol for col, vol in factor_vols.items()}
        total = sum(inv_vol.values())
        w = {col: v / total for col, v in inv_vol.items()}

        composite = pd.Series(0.0, index=fp.index, name=self.output_name)
        for col, weight in w.items():
            if col in fp.columns:
                composite += fp[col].fillna(0) * weight

        return composite.to_frame(self.output_name)


class RiskParityCombiner(ComponentBase):
    """风险平价因子组合 — 每因子贡献相同风险。

    原理：不是等权分配资金，而是等权分配"风险贡献"。
    对组合风险的计算使用协方差矩阵，通过迭代分配使每因子
    的边际风险贡献相等。

    简化实现使用逆波动率+去相关近似（不迭代求解全风险平价）。
    """

    meta = ComponentMeta(
        name="risk_parity_combiner",
        category="fusion.portfolio",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel",),
        description="风险平价因子组合 — 各因子贡献相同风险",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        cov_window: int = 60,
        min_periods: int = 20,
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.cov_window = cov_window
        self.min_periods = min_periods

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c not in {"date", "symbol", "stock_id", "trade_date"}
        ]

        # 计算因子间的协方差矩阵（用时序 panel 展开）
        factor_data: dict[str, np.ndarray] = {}
        for col in factor_cols:
            if col not in fp.columns:
                continue
            vals = fp[col].values
            valid = vals[~np.isnan(vals)]
            if len(valid) > self.min_periods:
                factor_data[col] = valid[: self.cov_window]
            else:
                factor_data[col] = valid

        if len(factor_data) < 2:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        # 构建 panel 矩阵（每列为因子，行为样本）
        min_len = min(len(v) for v in factor_data.values())
        if min_len < self.min_periods:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        cols_ordered = list(factor_data.keys())
        panel = np.column_stack([factor_data[c][:min_len] for c in cols_ordered])
        cov = np.cov(panel, rowvar=False)
        sigma = np.sqrt(np.diag(cov))

        # 风险平价近似：w ∝ 1/σ （假设低相关）
        inv_sigma = 1.0 / np.maximum(sigma, 1e-10)
        w = inv_sigma / inv_sigma.sum()

        # 去相关校正：如果相关性高，通过协方差矩阵迭代
        corr = cov / (np.outer(sigma, sigma) + 1e-10)
        mean_corr = (np.sum(np.abs(corr)) - len(corr)) / max(
            len(corr) * (len(corr) - 1), 1
        )
        if mean_corr > 0.3:
            # 高风险相关：用协方差逆替代
            try:
                cov_inv = np.linalg.inv(cov + 1e-6 * np.eye(len(cov)))
                rc_weights = cov_inv.sum(axis=1)
                rc_weights = np.maximum(rc_weights, 0)
                if rc_weights.sum() > 1e-8:
                    w = rc_weights / rc_weights.sum()
            except np.linalg.LinAlgError:
                pass  # fallback to inv-sigma

        weight_dict = dict(zip(cols_ordered, w, strict=False))

        composite = pd.Series(0.0, index=fp.index, name=self.output_name)
        for col, weight in weight_dict.items():
            if col in fp.columns:
                composite += fp[col].fillna(0) * weight

        return composite.to_frame(self.output_name)


class LedoitWolfMinVarianceOptimizer(ComponentBase):
    """Ledoit-Wolf 收缩估计 + 最小方差组合。

    两步：
      1. 用 Ledoit-Wolf 直觉目标收缩协方差矩阵（目标=恒定相关矩阵）
      2. 在收缩协方差上求最小方差组合（权重和=1，非负约束）

    用于高维因子协方差不稳定时，收缩可显著提升组合稳健性。
    """

    meta = ComponentMeta(
        name="ledoit_wolf_min_var",
        category="fusion.portfolio",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel",),
        description="Ledoit-Wolf 收缩 + 最小方差组合优化器",
    )

    def __init__(
        self,
        factor_cols: list[str] | None = None,
        output_name: str = "alpha",
        est_window: int = 120,
        shrinkage_target: str = "constant_correlation",
    ):
        self.factor_cols = factor_cols
        self.output_name = output_name
        self.est_window = est_window
        self.shrinkage_target = shrinkage_target

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        factor_cols = self.factor_cols or [
            c
            for c in fp.columns
            if c not in {"date", "symbol", "stock_id", "trade_date"}
        ]

        # 构建因子 panel
        factor_data: dict[str, np.ndarray] = {}
        for col in factor_cols:
            if col not in fp.columns:
                continue
            vals = fp[col].values
            valid = vals[~np.isnan(vals)]
            if len(valid) > 10:
                factor_data[col] = valid[: self.est_window]

        if len(factor_data) < 2:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        cols_ordered = list(factor_data.keys())
        min_len = min(len(v) for v in factor_data.values())
        if min_len < 5:
            return pd.DataFrame(0.0, index=fp.index, columns=[self.output_name])

        panel = np.column_stack([factor_data[c][:min_len] for c in cols_ordered])

        # Step 1: 样本协方差
        n = panel.shape[0]
        p = panel.shape[1]
        sample_cov = np.cov(panel, rowvar=False)

        # Step 2: Ledoit-Wolf 收缩
        shrinkage, shrunk_cov = self._ledoit_wolf_shrink(sample_cov, panel)

        # Step 3: 最小方差组合（非负约束）
        weights = self._min_variance(shrunk_cov)

        weight_dict = dict(zip(cols_ordered, weights, strict=False))
        logger.info(
            "LedoitWolf: shrinkage=%.4f, weights=%s",
            shrinkage,
            {k: f"{v:.3f}" for k, v in weight_dict.items()},
        )

        composite = pd.Series(0.0, index=fp.index, name=self.output_name)
        for col, weight in weight_dict.items():
            if col in fp.columns:
                composite += fp[col].fillna(0) * weight

        return composite.to_frame(self.output_name)

    def _ledoit_wolf_shrink(
        self,
        sample_cov: np.ndarray,
        panel: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Ledoit-Wolf 收缩估计。

        目标：恒定相关矩阵（各变量间相关性相同）。
        收缩强度 δ 由数据驱动估计。
        """
        n, p = panel.shape
        if n < 2 or p < 2:
            return 0.0, sample_cov

        # 目标协方差：恒定相关
        var = np.diag(sample_cov)
        std = np.sqrt(var)
        corr = sample_cov / (np.outer(std, std) + 1e-10)
        mean_corr = (np.sum(corr) - p) / max(p * (p - 1), 1)

        target = mean_corr * np.outer(std, std)
        np.fill_diagonal(target, var)  # 对角线与样本相同

        # 计算最优收缩强度
        panel_centered = panel - panel.mean(axis=0)
        # pi_hat
        pi_mat = np.zeros((p, p))
        for t in range(n):
            pi_mat += (np.outer(panel_centered[t], panel_centered[t]) - sample_cov) ** 2
        pi_hat = pi_mat.sum() / n

        # rho_hat
        rho_hat = np.sum((sample_cov - target) ** 2)

        delta = max(0, min(1, pi_hat / (rho_hat + 1e-10) / n))

        shrunk = delta * target + (1 - delta) * sample_cov
        return delta, shrunk

    def _min_variance(self, cov: np.ndarray) -> np.ndarray:
        """最小方差组合（sum=1, 非负约束）。

        用二次规划求解 min w'Σw, s.t. w>=0, sum(w)=1。
        简化实现：用投影梯度法，或者用解析解的"非负权最小方差"近似。

        这里用迭代缩放法:
          1. 从等权开始
          2. 迭代 w = w - η * Σw (梯度下降)
          3. 投影到单纯形 (w>=0, sum=1)
        """
        p = cov.shape[0]
        w = np.ones(p) / p
        for _ in range(100):
            grad = cov @ w
            # 避免负权
            w = w - 0.1 * grad / max(np.linalg.norm(grad), 1e-10)
            # 投影到单纯形
            w = np.maximum(w, 0)
            w_sum = w.sum()
            if w_sum > 1e-10:
                w = w / w_sum
            else:
                w = np.ones(p) / p
        return w


__all__ = [
    "InverseVolCombiner",
    "LedoitWolfMinVarianceOptimizer",
    "RiskParityCombiner",
]
