"""L5 非线性残差增强模块 (Task 10.1, 10.2) — Phase 2

GBDT 拟合线性主模型残差，提供非线性边际增益。
第一阶段（Phase 1）默认关闭，eta 固定为 0。

本实现使用 LightGBM 替代 sklearn GradientBoostingRegressor，并支持
``lambdarank`` 排序目标，使 L5 的训练目标与 Rank IC 评价口径一致。

**Validates: Requirements 6**
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ResidualGBDTOverlay:
    """GBDT 残差增强模块（L5）。

    只拟合线性主模型的残差：r_residual = y - alpha_linear
    最终 alpha：alpha_final = alpha_linear + η · alpha_nonlinear

    η 通过 inner loop 从 [0, 0.05, 0.10, 0.20, 0.30] 选择。
    η=0 必须永远保留为合法选项。

    Phase 1 默认关闭（eta=0）。

    Parameters
    ----------
    eta : float
        混合系数（默认 0，Phase 1 关闭）。
    enabled : bool
        是否启用非线性 overlay（默认 False）。
    objective : str
        LGBM 目标函数："regression"（MSE）或 "lambdarank"（排序损失）。
        默认 "regression"。

    **Validates: Requirements 6**
    """

    ETA_GRID = [0, 0.05, 0.10, 0.20, 0.30]

    def __init__(
        self,
        eta: float = 0.0,
        enabled: bool = False,
        objective: str = "regression",
    ):
        """
        Parameters
        ----------
        eta : float
            混合系数（默认 0，Phase 1 关闭）。
        enabled : bool
            是否启用非线性 overlay（默认 False）。
        objective : str
            "regression" 或 "lambdarank"。
        """
        if eta not in self.ETA_GRID:
            raise ValueError(f"eta 必须在 {self.ETA_GRID} 中，got {eta}")
        if objective not in ("regression", "lambdarank"):
            raise ValueError(f"objective 必须是 'regression' 或 'lambdarank'，got {objective}")
        self.eta = eta
        self.enabled = enabled
        self.objective = objective
        self._model = None

    def _build_model(self):
        """构建 LightGBM 模型（回归或排序）。"""
        try:
            import lightgbm as lgb
        except ImportError as e:
            raise ImportError("LightGBM 未安装，无法使用 ResidualGBDTOverlay") from e

        common_params = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }

        if self.objective == "lambdarank":
            return lgb.LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                ndcg_at=[10, 30, 50],
                **common_params,
            )
        return lgb.LGBMRegressor(
            objective="regression",
            **common_params,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        alpha_linear_train: pd.Series,
        y_train: pd.Series,
    ) -> ResidualGBDTOverlay:
        """拟合 GBDT 残差模型（OOF）。

        Parameters
        ----------
        X_train : pd.DataFrame
            训练集特征（清洗后因子），index 为 (date, stock_id)。
        alpha_linear_train : pd.Series
            线性主模型在训练集上的预测，index 为 (date, stock_id)。
        y_train : pd.Series
            训练集标签，index 为 (date, stock_id)。
        """
        if not self.enabled or self.eta == 0:
            logger.info("ResidualGBDTOverlay: 已关闭（eta=0），跳过训练")
            return self

        # 计算残差
        common_idx = alpha_linear_train.index.intersection(y_train.index)
        if len(common_idx) < 50:
            logger.warning(
                "ResidualGBDTOverlay: 有效训练样本不足（%d），跳过", len(common_idx)
            )
            return self

        r_residual = y_train.loc[common_idx] - alpha_linear_train.loc[common_idx]
        X_raw = X_train.reindex(common_idx)
        valid_mask = np.isfinite(r_residual.values) & np.isfinite(X_raw.values).all(
            axis=1
        )
        X_aligned = X_raw.fillna(0)

        if valid_mask.sum() < 50:
            logger.warning(
                "ResidualGBDTOverlay: 有效训练样本不足（%d），跳过", valid_mask.sum()
            )
            return self

        # 排序后按日期分组，确保 lambdarank 的 group 顺序与样本一致
        X_valid = X_aligned[valid_mask].sort_index()
        r_valid = r_residual[valid_mask].reindex(X_valid.index)
        y_valid = y_train.loc[common_idx].reindex(X_valid.index)

        self._model = self._build_model()

        if self.objective == "lambdarank":
            # LightGBM 的 ranking task 要求整数 relevance label。
            # 直接对前向收益 y 按日期分位数离散化为 0~4，
            # 让模型学习按"未来收益"排序（而不是按残差排序——残差信号太弱/太噪）。
            def _bin_y(s: pd.Series) -> pd.Series:
                try:
                    return pd.qcut(s, q=5, labels=False, duplicates="drop")
                except ValueError:
                    return pd.Series(0, index=s.index)

            r_binned = y_valid.groupby(level="date").transform(_bin_y)
            r_binned = r_binned.fillna(0).astype(int)

            groups = X_valid.groupby(level="date").size().values
            self._model.fit(
                X_valid.values,
                r_binned.values,
                group=groups,
            )
            logger.info(
                "ResidualGBDTOverlay: LambdaRank 模型训练完成，groups=%d",
                len(groups),
            )
        else:
            self._model.fit(X_valid.values, r_valid.values)
            logger.info("ResidualGBDTOverlay: 回归残差模型训练完成")

        return self

    def predict(
        self,
        X_test: pd.DataFrame,
        alpha_linear: pd.Series,
    ) -> pd.Series:
        """预测最终 alpha。

        Parameters
        ----------
        X_test : pd.DataFrame
            测试集特征，index 为 (date, stock_id)。
        alpha_linear : pd.Series
            线性主模型预测，index 为 (date, stock_id)。

        Returns
        -------
        pd.Series
            alpha_final = alpha_linear + eta * alpha_nonlinear
        """
        if not self.enabled or self.eta == 0 or self._model is None:
            return alpha_linear

        X_aligned = X_test.reindex(alpha_linear.index).fillna(0)
        alpha_nl = pd.Series(
            self._model.predict(X_aligned.values),
            index=alpha_linear.index,
        )
        return alpha_linear + self.eta * alpha_nl

    def check_admission_criteria(
        self,
        oof_ir_baseline: float,
        oof_ir_with_overlay: float,
        turnover_baseline: float,
        turnover_with_overlay: float,
        bootstrap_p_value: float = 1.0,
    ) -> bool:
        """检查 L5 准入条件（Task 10.2）。

        准入条件（全部满足才允许 η > 0）：
        1. OOF 成本后 IR 提升 > 5%
        2. block-bootstrap 置信区间支持增益为正（p < 0.1）
        3. 换手增幅 < 20%

        Returns
        -------
        bool
            是否满足准入条件。
        """
        ir_improvement = (oof_ir_with_overlay - oof_ir_baseline) / max(
            abs(oof_ir_baseline), 1e-8
        )
        turnover_increase = (turnover_with_overlay - turnover_baseline) / max(
            turnover_baseline, 1e-8
        )

        passes = (
            ir_improvement > 0.05
            and bootstrap_p_value < 0.1
            and turnover_increase < 0.20
        )

        logger.info(
            "L5 准入条件：IR提升=%.2f%%, bootstrap_p=%.3f, 换手增幅=%.2f%%, passes=%s",
            ir_improvement * 100,
            bootstrap_p_value,
            turnover_increase * 100,
            passes,
        )
        return passes
