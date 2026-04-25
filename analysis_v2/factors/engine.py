"""因子批处理引擎 — 委托给 FactorPipeline

@deprecated: 请直接使用 factors.pipeline.FactorPipeline
保留此模块是为了兼容旧代码，内部逻辑已全部委托给 FactorPipeline。
"""
import logging
from typing import List, Optional, Dict, Any

from .pipeline import FactorPipeline, PostProcessStep

logger = logging.getLogger(__name__)


class FactorBatchEngine:
    """
    因子批处理引擎 — 兼容层

    所有功能已委托给 FactorPipeline，保留此类是为了兼容旧代码。
    新代码请直接使用 FactorPipeline。
    """

    def __init__(self, data_source=None):
        self._pipeline = FactorPipeline(data_source=data_source)

    def compute(
        self,
        names: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
        is_neutralize: bool = False,
        is_rank: bool = False,
        is_standardize: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        一键式批量计算因子（委托给 FactorPipeline）

        Args:
            names: 因子名称列表
            symbols: 股票列表
            end_date: 结束日期
            is_neutralize: 是否进行中性化
            is_rank: 是否进行截面排名
            is_standardize: 是否进行标准化

        Returns:
            字典: {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        # 构建后处理步骤
        postprocess = []
        if is_neutralize or is_standardize:
            postprocess.append(PostProcessStep("winsorize"))
        if is_neutralize:
            postprocess.append(PostProcessStep("neutralize"))
        if is_standardize:
            postprocess.append(PostProcessStep("standardize", winsorize_first=False))
        if is_rank:
            postprocess.append(PostProcessStep("rank"))

        return self._pipeline.run(
            factors=names,
            symbols=symbols,
            end_date=end_date,
            postprocess=postprocess if postprocess else None,
        )
