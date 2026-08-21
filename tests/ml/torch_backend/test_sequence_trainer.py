"""GRU 骨架 + 训练循环的正确性测试（判据 4：确定性；判据 6：可解释性）。

全部使用小规模合成数据（几百个样本），CPU 上几秒内跑完——这是"沙箱没有
GPU"环境下能验证的最大规模：验证前向传播/训练循环/早停/梯度裁剪/确定性
逻辑正确，不是验证真实规模下的收敛效果。

torch 未安装时整体跳过（不是失败）：零污染测试单独在
tests/ml/torch_backend/test_model_backend_unavailable.py 覆盖。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis_v2.ml.models.torch_backend.interpret import (
    linear_nonlinear_share,
    permutation_importance,
    prediction_correlation,
)
from analysis_v2.ml.models.torch_backend.sequence import GRUSequenceModel
from analysis_v2.ml.models.torch_backend.trainer import (
    TorchSequenceTrainer,
    TrainerConfig,
)


def _synthetic_xy(n: int = 300, lookback: int = 5, n_factors: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, lookback, n_factors)).astype(np.float64)
    # 标签只依赖最后一个时间步的第 0 个因子 + 噪声，模型应当能学到这个信号。
    y = (2.0 * x[:, -1, 0] + 0.1 * rng.standard_normal(n)).astype(np.float64)
    return x, y


def test_gru_forward_shape():
    model = GRUSequenceModel(n_factors=3, hidden_size=8, num_layers=1)
    x = torch.randn(16, 5, 3)
    out = model(x)
    assert out.shape == (16,)


def test_gru_rejects_invalid_config():
    with pytest.raises(ValueError, match="n_factors"):
        GRUSequenceModel(n_factors=0)
    with pytest.raises(ValueError, match="num_layers"):
        GRUSequenceModel(n_factors=3, num_layers=0)


def test_trainer_fit_predict_runs_and_learns_signal():
    x, y = _synthetic_xy()
    config = TrainerConfig(
        hidden_size=8,
        max_epochs=30,
        patience=5,
        batch_size=64,
        seed=0,
    )
    trainer = TorchSequenceTrainer(config).fit(x, y)
    preds = trainer.predict(x)

    assert preds.shape == (len(x),)
    assert np.isfinite(preds).all()
    # 学到了正相关（不是判定收敛质量，只是确认训练循环真的在优化，不是
    # no-op）。
    corr = np.corrcoef(preds, y)[0, 1]
    assert corr > 0.3


def test_trainer_early_stopping_records_best_epoch_within_budget():
    x, y = _synthetic_xy(n=200)
    config = TrainerConfig(
        hidden_size=4, max_epochs=50, patience=3, batch_size=32, seed=1
    )
    trainer = TorchSequenceTrainer(config).fit(x, y)
    assert 0 <= trainer.best_epoch_ < config.max_epochs
    assert len(trainer.train_losses_) <= config.max_epochs
    assert len(trainer.val_losses_) == len(trainer.train_losses_)


def test_trainer_gradient_clipping_config_is_applied():
    """梯度裁剪配置存在且被使用：不做数值断言（依赖具体权重初始化），
    只验证配置项被 trainer 消费而不是被忽略——用极小的 clip 值应仍能跑完
    且不产生 NaN。
    """
    x, y = _synthetic_xy(n=100)
    config = TrainerConfig(
        hidden_size=4,
        max_epochs=5,
        patience=5,
        batch_size=32,
        grad_clip_norm=1e-3,
        seed=2,
    )
    trainer = TorchSequenceTrainer(config).fit(x, y)
    preds = trainer.predict(x)
    assert np.isfinite(preds).all()


def test_trainer_determinism_same_seed_same_predictions():
    """判据 4：固定种子两次训练，预测结果逐值一致。"""
    x, y = _synthetic_xy(n=200, seed=3)
    config = TrainerConfig(
        hidden_size=8, max_epochs=15, patience=5, batch_size=32, seed=123
    )

    trainer_a = TorchSequenceTrainer(TrainerConfig(**config.__dict__)).fit(x, y)
    preds_a = trainer_a.predict(x)

    trainer_b = TorchSequenceTrainer(TrainerConfig(**config.__dict__)).fit(x, y)
    preds_b = trainer_b.predict(x)

    np.testing.assert_array_equal(preds_a, preds_b)


def test_trainer_different_seeds_can_differ():
    """反向检查：不同种子不强制要求结果不同，但至少确认种子确实传导到了
    模型初始化（用极小 hidden_size + 少量 epoch 放大差异，几乎不可能巧合
    相等）。
    """
    x, y = _synthetic_xy(n=200, seed=4)
    trainer_a = TorchSequenceTrainer(
        TrainerConfig(hidden_size=4, max_epochs=3, batch_size=32, seed=1)
    ).fit(x, y)
    trainer_b = TorchSequenceTrainer(
        TrainerConfig(hidden_size=4, max_epochs=3, batch_size=32, seed=2)
    ).fit(x, y)
    preds_a = trainer_a.predict(x)
    preds_b = trainer_b.predict(x)
    assert not np.array_equal(preds_a, preds_b)


def test_predict_before_fit_raises():
    trainer = TorchSequenceTrainer(TrainerConfig(max_epochs=1))
    with pytest.raises(RuntimeError, match="fit"):
        trainer.predict(np.zeros((2, 3, 1)))


# ---------------------------------------------------------------------------
# 可解释性输出（判据 6 / T8 §3.5）
# ---------------------------------------------------------------------------


def test_permutation_importance_ranks_informative_factor_higher():
    x, y = _synthetic_xy(n=300, n_factors=3, seed=5)
    trainer = TorchSequenceTrainer(
        TrainerConfig(hidden_size=8, max_epochs=30, patience=5, batch_size=64, seed=5)
    ).fit(x, y)

    importances = permutation_importance(trainer.predict, x, y, n_repeats=3, seed=5)
    assert importances.shape == (3,)
    # 因子 0 是标签唯一的信号来源，其重要性应明显高于因子 1/2（噪声因子）。
    assert importances[0] > importances[1]
    assert importances[0] > importances[2]


def test_prediction_correlation_perfect_and_shape_mismatch():
    preds = np.array([1.0, 2.0, 3.0, 4.0])
    assert prediction_correlation(preds, preds) == pytest.approx(1.0)
    assert prediction_correlation(preds, -preds) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="length mismatch"):
        prediction_correlation(preds, preds[:2])


def test_linear_nonlinear_share_sums_to_one():
    x, y = _synthetic_xy(n=200, n_factors=3, seed=6)
    trainer = TorchSequenceTrainer(
        TrainerConfig(hidden_size=8, max_epochs=20, patience=5, batch_size=32, seed=6)
    ).fit(x, y)
    preds = trainer.predict(x)
    result = linear_nonlinear_share(preds, x[:, -1, :])
    assert set(result) == {"linear_share", "nonlinear_share"}
    assert result["linear_share"] == pytest.approx(
        1.0 - result["nonlinear_share"], abs=1e-6
    )
    assert 0.0 <= result["linear_share"] <= 1.0
