"""GRU 时序模型骨架。

选 GRU 而非 LSTM 起步：参数量更少（无独立 cell state / 无 output gate），
在本项目的小规模截面数据上更不容易过拟合，训练也更快，符合"可控引入"的
定位——先把最简单的时序模型跑通、可比、可解释，而不是一上来就上重模型。

本模块顶层 `import torch`：只应在确认 torch 可用之后才导入本模块。调用方
（``ml/models/factory.py`` / ``ml/models/torch_backend/trainer.py``）负责
用 try/except 包裹这个导入，把 ``ModuleNotFoundError`` 转换成
``core.exceptions.ModelBackendUnavailable``——本模块自身不做这层转换，
保持"缺 torch 就按标准方式失败"的最小职责。
"""

from __future__ import annotations

import torch
from torch import nn


class GRUSequenceModel(nn.Module):
    """单向 GRU + 线性输出头，把 (batch, lookback, n_factors) 映射到 (batch,) 的标量分数。

    这是一个骨架实现：结构上刻意保持简单（单层/单方向可配置），把复杂度
    留给后续按需扩展（多层、双向、注意力等），而不是一次性引入。
    """

    def __init__(
        self,
        n_factors: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_factors < 1:
            msg = f"n_factors must be >= 1, got {n_factors}"
            raise ValueError(msg)
        if num_layers < 1:
            msg = f"num_layers must be >= 1, got {num_layers}"
            raise ValueError(msg)
        self.n_factors = n_factors
        self.hidden_size = hidden_size
        self.gru = nn.GRU(
            input_size=n_factors,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, lookback, n_factors) -> (batch,)。"""
        _, h_n = self.gru(x)
        last_hidden = h_n[-1]  # 最后一层的最终隐状态: (batch, hidden_size)
        out = self.head(last_hidden)  # (batch, 1)
        return out.squeeze(-1)
