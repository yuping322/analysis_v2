"""FactorRegistry.compute_batch 的分发器 — 对技术因子走 batch 路径

确保 FactorComputer.compute() 和 FactorRegistry.compute_batch()
对同一个技术因子名返回一致的数值结果。

使用延迟导入避免与 factors/base.py 的循环依赖。
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def compute_batch_factor(
    name: str,
    symbols: list[str],
    end_date: str | None = None,
    **_kwargs,
) -> pd.DataFrame | None:
    """尝试用 batch 路径计算因子。

    对 _BATCH_COMPUTABLE_FACTORS 中的因子，创建最小 FactorComputer 实例
    并调用 batch 向量化计算路径，确保与 FactorComputer.compute() 一致。

    Args:
        name: 因子名称（canonical 或别名）
        symbols: 股票代码列表
        end_date: 截止日期 (YYYY-MM-DD)
        **kwargs: 忽略（保持与 FactorRegistry.compute_batch 签名兼容）

    Returns:
        index=Date, columns=Symbols 的 DataFrame，或 None（非 batch 因子则 fallback）
    """
    from ..factors.base import FactorRegistry

    if end_date is None:
        return None

    from .computer import _BATCH_COMPUTABLE_FACTORS

    # 解析 canonical 名
    try:
        factor = FactorRegistry.get(name)
        canonical = factor.name
    except ValueError:
        # 商业别名（如 VOL5、MA5）可能未在 FactorRegistry 中注册，
        # 但直接是 _BATCH_COMPUTABLE_FACTORS 中的条目
        if name in _BATCH_COMPUTABLE_FACTORS:
            canonical = name
        else:
            return None

    # 只在 _BATCH_COMPUTABLE_FACTORS 中才走 batch 分发
    if canonical not in _BATCH_COMPUTABLE_FACTORS and name not in _BATCH_COMPUTABLE_FACTORS:
        return None

    # 使用 canonical 名（而非 alias 名）创建 FactorComputer，
    # 避免 FactorComputer.compute() 因 alias 不在 _BATCH_COMPUTABLE_FACTORS 中
    # 而回退到 individual 路径 → FactorRegistry.compute_batch → 递归循环
    from .computer import FactorComputer

    compute_name = canonical
    computer = FactorComputer(
        factor_names=[compute_name],
        postprocess={},  # 不做后处理，与 individual 路径一致
    )

    try:
        result = computer.compute(date=end_date, symbols=symbols)
    except Exception as e:
        logger.warning(
            "Batch dispatch failed for '%s': %s, falling back to individual path", name, e
        )
        return None

    if result.df.empty or compute_name not in result.df.columns:
        return None

    # 结果列名从 canonical 映射回原始 name（避免调用方 key 不一致）
    if compute_name != name:
        result.df = result.df.rename(columns={compute_name: name})

    # 转换为 index=Date, columns=Symbols 格式
    data = result.df[["date", "symbol", name]].dropna(subset=[name])
    if data.empty:
        return None

    try:
        pivot = data.pivot(index="date", columns="symbol", values=name)
        pivot.index = pd.to_datetime(pivot.index)
        return pivot
    except Exception as e:
        logger.warning(
            "Batch dispatch pivot failed for '%s': %s, falling back", name, e
        )
        return None
