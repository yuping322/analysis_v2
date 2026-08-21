"""GRU 序列模型的训练循环：早停 + 梯度裁剪 + 确定性种子。

``TorchSequenceTrainer`` 实现 ``ml/models/base.py::Estimator`` 协议
（``fit(x, y) -> self`` / ``predict(x) -> np.ndarray``），因此可以直接接入
``ml/pipelines/walk_forward.py::WalkForwardTrainer`` 的 ``model_factory``，
与树模型跑在同一 walk-forward 口径下对比（判据 5）。

模块顶层 `import torch`：只应在确认 torch 可用之后才导入本模块，调用方
（``ml/models/factory.py``）负责把导入失败转换成 ``ModelBackendUnavailable``。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from analysis_v2.ml.models.torch_backend._runtime import get_device, set_seed
from analysis_v2.ml.models.torch_backend.sequence import GRUSequenceModel

if TYPE_CHECKING:
    import numpy as np


@dataclass
class TrainerConfig:
    """训练超参数，均带保守默认值，供骨架直接跑通小规模数据。"""

    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    max_epochs: int = 100
    batch_size: int = 256
    # 早停：从训练集尾部切出 val_fraction 作为验证集（假定样本按日期升序
    # 排列，例如来自 panel_to_sequence 的输出——尾部即最近日期，用它做
    # 时间序列意义上的 holdout，而不是随机切分导致的隐性前视）。
    val_fraction: float = 0.2
    patience: int = 10
    min_delta: float = 1e-5
    grad_clip_norm: float = 1.0
    seed: int = 42
    deterministic: bool = True
    prefer_gpu: bool = True


class TorchSequenceTrainer:
    """包装 GRUSequenceModel 的训练循环，对外暴露 fit/predict（Estimator 协议）。"""

    def __init__(self, config: TrainerConfig | None = None) -> None:
        self.config = config or TrainerConfig()
        self.model: GRUSequenceModel | None = None
        self.device: torch.device | None = None
        self.train_losses_: list[float] = []
        self.val_losses_: list[float] = []
        self.best_epoch_: int = -1

    def fit(self, x: np.ndarray, y: np.ndarray) -> TorchSequenceTrainer:
        """x: (N, lookback, n_factors)，y: (N,)。"""
        if x.ndim != 3:
            msg = f"x must be 3D (N, lookback, n_factors), got shape {x.shape}"
            raise ValueError(msg)
        if len(x) != len(y):
            msg = f"x and y length mismatch: {len(x)} vs {len(y)}"
            raise ValueError(msg)

        cfg = self.config
        set_seed(cfg.seed, deterministic=cfg.deterministic)
        self.device = get_device(prefer_gpu=cfg.prefer_gpu)

        n_factors = x.shape[2]
        self.model = GRUSequenceModel(
            n_factors=n_factors,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        ).to(self.device)

        n = len(x)
        n_val = max(1, int(n * cfg.val_fraction)) if n > 1 else 0
        n_train = n - n_val
        if n_train < 1:
            msg = f"not enough samples to train: n={n}, val_fraction={cfg.val_fraction}"
            raise ValueError(msg)

        x_train_t = torch.as_tensor(
            x[:n_train], dtype=torch.float32, device=self.device
        )
        y_train_t = torch.as_tensor(
            y[:n_train], dtype=torch.float32, device=self.device
        )
        has_val = n_val > 0
        if has_val:
            x_val_t = torch.as_tensor(
                x[n_train:], dtype=torch.float32, device=self.device
            )
            y_val_t = torch.as_tensor(
                y[n_train:], dtype=torch.float32, device=self.device
            )

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        loss_fn = nn.MSELoss()

        self.train_losses_ = []
        self.val_losses_ = []
        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        best_epoch = 0
        epochs_without_improvement = 0

        n_batches = max(1, -(-n_train // cfg.batch_size))  # ceil div

        for epoch in range(cfg.max_epochs):
            self.model.train()
            epoch_loss = 0.0
            for b in range(n_batches):
                start = b * cfg.batch_size
                end = min(start + cfg.batch_size, n_train)
                if start >= end:
                    continue
                xb = x_train_t[start:end]
                yb = y_train_t[start:end]

                optimizer.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip_norm)
                optimizer.step()
                epoch_loss += loss.item() * (end - start)

            epoch_loss /= n_train
            self.train_losses_.append(epoch_loss)

            if has_val:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(x_val_t)
                    val_loss = loss_fn(val_pred, y_val_t).item()
                self.val_losses_.append(val_loss)
                monitored_loss = val_loss
            else:
                monitored_loss = epoch_loss

            if monitored_loss < best_val_loss - cfg.min_delta:
                best_val_loss = monitored_loss
                best_state = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= cfg.patience:
                    break

        self.model.load_state_dict(best_state)
        self.best_epoch_ = best_epoch
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None or self.device is None:
            msg = "TorchSequenceTrainer.predict called before fit"
            raise RuntimeError(msg)
        self.model.eval()
        with torch.no_grad():
            x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            pred = self.model(x_t)
        return pred.cpu().numpy()
