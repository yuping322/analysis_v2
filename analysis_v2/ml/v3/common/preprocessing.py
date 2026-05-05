"""
v3 共享预处理模块：统一训练、回测、live 的特征预处理口径

核心原则：
1. 所有预处理逻辑集中在此模块
2. 训练时保存预处理 schema（因子列表、负向因子、缺失值填充策略等）
3. 推理时严格按训练时保存的 schema 执行
4. 确保 rank(pct=True) - 0.5 在所有环节一致
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingSchema:
    """预处理 schema：记录训练时的预处理配置"""
    factor_cols: List[str]  # 使用的因子列
    neg_factors: List[str]  # 负向因子（需要取反）
    missing_fill_value: float = 0.5  # 缺失值填充值（中位数）
    rank_center: float = 0.5  # rank(pct=True) - rank_center，训练时为0.5
    version: str = "1.0.0"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessingSchema":
        return cls(**data)
    
    def save(self, path: Path):
        """保存 schema 到 JSON 文件"""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: Path) -> "PreprocessingSchema":
        """从 JSON 文件加载 schema"""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)


def preprocess_cross_section(
    df: pd.DataFrame,
    factor_cols: List[str],
    schema: Optional[PreprocessingSchema] = None,
    trade_date_col: str = "trade_date",
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    """
    截面预处理：按交易日独立进行 rank 标准化
    
    参数
    ----
    df : pd.DataFrame
        原始数据框
    factor_cols : List[str]
        因子列列表
    schema : Optional[PreprocessingSchema]
        预处理 schema，None 时使用默认配置
    trade_date_col : str
        交易日列名
    instrument_col : str
        股票代码列名
    
    返回
    ----
    pd.DataFrame
        预处理后的数据框，包含原始列和预处理后的因子列
    """
    if schema is None:
        schema = PreprocessingSchema(factor_cols=[], neg_factors=[])
    
    # 复制数据，避免修改原始数据
    result_df = df[[trade_date_col, instrument_col]].copy()
    
    # 负向因子取反
    for col in schema.neg_factors:
        if col in df.columns:
            result_df[f"{col}_preprocessed"] = -df[col]
        else:
            logger.warning(f"负向因子 {col} 不在数据中，跳过取反")
    
    # 正向因子（不在负向列表中的因子）
    pos_factors = [col for col in factor_cols if col not in schema.neg_factors]
    for col in pos_factors:
        if col in df.columns:
            result_df[f"{col}_preprocessed"] = df[col]
        else:
            logger.warning(f"正向因子 {col} 不在数据中")
    
    # 截面 rank 标准化：rank(pct=True) - rank_center
    preprocessed_cols = [f"{col}_preprocessed" for col in factor_cols if col in df.columns]
    
    for col in preprocessed_cols:
        # 按交易日分组进行 rank 标准化
        result_df[col] = result_df.groupby(trade_date_col)[col].transform(
            lambda s: s.rank(pct=True) - schema.rank_center
        )
    
    # 填充缺失值
    for col in preprocessed_cols:
        result_df[col] = result_df[col].fillna(schema.missing_fill_value)
    
    logger.info(f"截面预处理完成：{len(preprocessed_cols)} 个因子，rank_center={schema.rank_center}")
    return result_df


def preprocess_for_training(
    df: pd.DataFrame,
    factor_cols: List[str],
    neg_factors: Optional[List[str]] = None,
    trade_date_col: str = "trade_date",
    instrument_col: str = "instrument",
) -> tuple[pd.DataFrame, PreprocessingSchema]:
    """
    训练数据预处理：生成预处理后的数据和 schema
    
    参数
    ----
    df : pd.DataFrame
        训练数据
    factor_cols : List[str]
        因子列列表
    neg_factors : Optional[List[str]]
        负向因子列表，None 时为空
    trade_date_col : str
        交易日列名
    instrument_col : str
        股票代码列名
    
    返回
    -------
    tuple[pd.DataFrame, PreprocessingSchema]
        预处理后的数据框和预处理 schema
    """
    if neg_factors is None:
        neg_factors = []
    
    # 创建 schema
    schema = PreprocessingSchema(
        factor_cols=factor_cols,
        neg_factors=neg_factors,
        rank_center=0.5,  # 训练时使用 rank(pct=True) - 0.5
        missing_fill_value=0.5,
    )
    
    # 执行预处理
    preprocessed_df = preprocess_cross_section(
        df=df,
        factor_cols=factor_cols,
        schema=schema,
        trade_date_col=trade_date_col,
        instrument_col=instrument_col,
    )
    
    return preprocessed_df, schema


def preprocess_for_inference(
    df: pd.DataFrame,
    schema: PreprocessingSchema,
    trade_date_col: str = "trade_date",
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    """
    推理数据预处理：严格按训练时保存的 schema 执行
    
    参数
    ----
    df : pd.DataFrame
        推理数据
    schema : PreprocessingSchema
        训练时保存的预处理 schema
    trade_date_col : str
        交易日列名
    instrument_col : str
        股票代码列名
    
    返回
    -------
    pd.DataFrame
        预处理后的数据框
    """
    # 检查因子列是否完整
    missing_factors = [col for col in schema.factor_cols if col not in df.columns]
    if missing_factors:
        logger.warning(f"推理数据缺失 {len(missing_factors)} 个因子：{missing_factors[:5]}...")
    
    # 执行预处理
    preprocessed_df = preprocess_cross_section(
        df=df,
        factor_cols=schema.factor_cols,
        schema=schema,
        trade_date_col=trade_date_col,
        instrument_col=instrument_col,
    )
    
    return preprocessed_df


def extract_preprocessed_features(
    preprocessed_df: pd.DataFrame,
    factor_cols: List[str],
) -> np.ndarray:
    """
    从预处理后的数据框中提取特征矩阵
    
    参数
    ----
    preprocessed_df : pd.DataFrame
        预处理后的数据框
    factor_cols : List[str]
        因子列列表（原始列名）
    
    返回
    -------
    np.ndarray
        特征矩阵 (n_samples, n_features)
    """
    # 获取预处理后的列名
    preprocessed_cols = [f"{col}_preprocessed" for col in factor_cols]
    
    # 过滤实际存在的列
    available_cols = [col for col in preprocessed_cols if col in preprocessed_df.columns]
    
    if len(available_cols) != len(factor_cols):
        logger.warning(f"特征提取：期望 {len(factor_cols)} 个因子，实际 {len(available_cols)} 个")
    
    # 提取特征矩阵
    X = preprocessed_df[available_cols].values
    
    return X