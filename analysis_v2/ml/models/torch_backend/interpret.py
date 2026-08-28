"""NN 模型的可解释性输出（T8 §3.5）。

对照衍复"非线性因子可解释性较弱因此谨慎使用"、龙旗"拒绝 ML 挖掘"的顾虑，
本模块提供三项输出，供组合层判断是否/如何采纳 NN 分数：

1. ``permutation_importance``  — 逐因子置换重要性；
2. ``prediction_correlation``  — NN 预测与树模型预测的相关性（判断 NN
   是否只是换个方式拟合树模型已经拟合的东西）；
3. ``linear_nonlinear_share``  — NN 输出中，能被一个线性基准
   （对同一组特征做线性回归）解释掉的方差占比 vs 解释不掉的"非线性"占比。

均为纯 numpy 实现，不依赖 torch——``predict_fn`` 由调用方传入（可以是
``TorchSequenceTrainer.predict``，也可以是任何模型的 predict 方法），因此
本模块在未装 torch 的环境下也能被安全导入。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


def permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """逐因子置换重要性：打乱第 f 个因子在时间维之外的顺序，看 MSE 上升多少。

    Args:
        predict_fn: 接受 (N, lookback, n_factors) 返回 (N,) 的预测函数。
        x: (N, lookback, n_factors)。
        y: (N,) 真实标签。
        n_repeats: 每个因子重复打乱的次数，取均值以降低方差。
        seed: 随机种子，保证可复现。

    Returns:
        (n_factors,) 数组：第 f 个因子被打乱后 MSE 相对基线的增量，越大
        说明该因子对模型输出越重要。
    """
    if x.ndim != 3:
        msg = f"x must be 3D (N, lookback, n_factors), got shape {x.shape}"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    n_factors = x.shape[2]

    baseline_pred = predict_fn(x)
    baseline_mse = float(np.mean((baseline_pred - y) ** 2))

    importances = np.zeros(n_factors, dtype=np.float64)
    for f in range(n_factors):
        mse_repeats = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            x_perm = x.copy()
            perm = rng.permutation(len(x))
            x_perm[:, :, f] = x[perm, :, f]
            perm_pred = predict_fn(x_perm)
            mse_repeats[r] = np.mean((perm_pred - y) ** 2)
        importances[f] = float(mse_repeats.mean()) - baseline_mse

    return importances


def prediction_correlation(
    nn_preds: np.ndarray,
    reference_preds: np.ndarray,
) -> float:
    """NN 预测与参照模型（通常是树模型）预测的皮尔逊相关系数。

    相关性接近 1 说明 NN 大体在拟合树模型已经能拟合的信号——即便 NN 的
    IC 更高，也应审慎评估其增量价值是否只是噪声。
    """
    nn_preds = np.asarray(nn_preds, dtype=np.float64).ravel()
    reference_preds = np.asarray(reference_preds, dtype=np.float64).ravel()
    if len(nn_preds) != len(reference_preds):
        msg = (
            f"length mismatch: nn_preds={len(nn_preds)}, "
            f"reference_preds={len(reference_preds)}"
        )
        raise ValueError(msg)
    if len(nn_preds) < 2:
        return float("nan")

    valid = np.isfinite(nn_preds) & np.isfinite(reference_preds)
    if valid.sum() < 2:
        return float("nan")
    corr = np.corrcoef(nn_preds[valid], reference_preds[valid])[0, 1]
    return float(corr)


def linear_nonlinear_share(
    nn_preds: np.ndarray,
    features_last_step: np.ndarray,
) -> dict[str, float]:
    """NN 输出中"线性可解释"部分 vs "非线性"部分的方差占比。

    做法：用样本最后一个时间步的原始特征对 NN 输出做一次普通最小二乘线性
    回归（岭回归，alpha 极小，只为数值稳定），线性拟合能解释的方差占比
    记为 ``linear_share``，剩余（残差方差 / 总方差）记为
    ``nonlinear_share``。二者之和为 1（受浮点误差影响，允许极小偏差）。

    这不是因果分解，只是一个粗粒度的"NN 有多少输出是一个线性模型也能给出
    的"诊断，供组合层参考——例如 linear_share 很高时，NN 的边际价值有限，
    与衍复"机器因子权重占比更低"的谨慎态度一致。

    Args:
        nn_preds: (N,) NN 输出。
        features_last_step: (N, n_factors)，通常取
            ``panel_to_sequence`` 输出张量的 ``X[:, -1, :]``（标签日当天
            的原始因子值）。

    Returns:
        ``{"linear_share": float, "nonlinear_share": float}``。
    """
    nn_preds = np.asarray(nn_preds, dtype=np.float64).ravel()
    features_last_step = np.asarray(features_last_step, dtype=np.float64)
    if features_last_step.ndim != 2:
        msg = (
            "features_last_step must be 2D (N, n_factors), got shape "
            f"{features_last_step.shape}"
        )
        raise ValueError(msg)
    if len(nn_preds) != len(features_last_step):
        msg = (
            f"length mismatch: nn_preds={len(nn_preds)}, "
            f"features_last_step={len(features_last_step)}"
        )
        raise ValueError(msg)

    total_var = float(np.var(nn_preds))
    if total_var < 1e-15 or len(nn_preds) <= features_last_step.shape[1] + 1:
        return {"linear_share": float("nan"), "nonlinear_share": float("nan")}

    # 极小 L2 正则的最小二乘，只为在特征共线/样本不足时保持数值稳定，
    # 不改变"线性基准"的定性含义。
    design = np.column_stack([features_last_step, np.ones(len(nn_preds))])
    reg = 1e-8 * np.eye(design.shape[1])
    coef, *_ = np.linalg.lstsq(design.T @ design + reg, design.T @ nn_preds, rcond=None)
    linear_pred = design @ coef
    residual_var = float(np.var(nn_preds - linear_pred))

    nonlinear_share = min(1.0, max(0.0, residual_var / total_var))
    linear_share = 1.0 - nonlinear_share
    return {"linear_share": linear_share, "nonlinear_share": nonlinear_share}
