"""
商业源对齐新增因子注册入口

这些因子通过 FactorRegistry 注册，会在 import 时自动注册。
"""
import logging

logger = logging.getLogger(__name__)


def register_all():
    """注册所有商业源对齐的新增因子"""
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.core.utils import safe_divide

    # 1. MAC 比值因子
    from .mac_ratio import compute_MAC5, compute_MAC10, compute_MAC20, compute_MAC60, compute_MAC120
    FactorRegistry.register("MAC5", compute_MAC5, inputs=["close"], category="technical", description="SMA(close,5)/close")
    FactorRegistry.register("MAC10", compute_MAC10, inputs=["close"], category="technical", description="SMA(close,10)/close")
    FactorRegistry.register("MAC20", compute_MAC20, inputs=["close"], category="technical", description="SMA(close,20)/close")
    FactorRegistry.register("MAC60", compute_MAC60, inputs=["close"], category="technical", description="SMA(close,60)/close")
    FactorRegistry.register("MAC120", compute_MAC120, inputs=["close"], category="technical", description="SMA(close,120)/close")

    # 2. ATR 原始值因子
    from .atr_raw import compute_ATR6_raw, compute_ATR14_raw
    FactorRegistry.register("ATR6_raw", compute_ATR6_raw, inputs=["high", "low", "close"], category="technical", description="ATR原始值(6日)")
    FactorRegistry.register("ATR14_raw", compute_ATR14_raw, inputs=["high", "low", "close"], category="technical", description="ATR原始值(14日)")

    # 3-5. 财报比率因子 (装饰器注册，import 即可)
    from . import financial_ratios
    from . import financial_ratios_extra

    # 6. 风险/动量因子
    from . import risk_extra

    # 7. 长期财务比率
    from . import financial_ratios_3

    # 8. 分析师预测因子
    from . import analyst_forecast_factors

    # 9. 商业别名映射
    from . import commercial_aliases

    # 10. 新增阻塞因子: price_no_fq, is_limit
    from . import missing_factors

    logger.info("All commercial factors registered successfully")


register_all()
