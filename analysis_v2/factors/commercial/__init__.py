"""
商业源对齐新增因子注册入口

这些因子通过 FactorRegistry 注册，会在 import 时自动注册。
注意：MAC/ATR 比值因子已在 commercial_bridge.py 中注册，此处不再重复。
"""

import logging

logger = logging.getLogger(__name__)


def register_all():
    """注册所有商业源对齐的新增因子"""
    # 1. 财报比率因子 (装饰器 @FactorRegistry.register, import 即可触发)
    # 2. 风险/动量因子
    # 3. 长期财务比率因子
    # 4. 分析师预测因子
    # 5. 阻塞因子补齐 (price_no_fq, is_limit, market_leverage)
    from . import (
        analyst_forecast_factors,
        financial_ratios,
        financial_ratios_3,
        financial_ratios_extra,
        missing_factors,
        risk_extra,
    )

    # 6. 商业别名映射 (依赖上述因子先注册)
    from .commercial_aliases import register_commercial_aliases

    count = register_commercial_aliases()
    logger.info("All commercial factors registered (%d aliases)", count)
