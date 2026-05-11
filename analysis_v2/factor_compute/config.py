"""因子计算模块配置"""

from __future__ import annotations

from ..core.config import LOOKBACK_DAYS
from ..core.schemas import build_flatten_config as _build_flatten_config

DEFAULT_SYMBOLS = ["002001.SZ", "002415.SZ", "002594.SZ"]


def _load_all_registered_factors(exclude_categories=None):
    from ..factors import FactorRegistry

    exclude = set(exclude_categories or [])
    result = []
    for f in FactorRegistry.list_factors():
        try:
            instance = FactorRegistry.get(f)
            if instance is not None and instance.category not in exclude:
                result.append(f)
        except ValueError:
            continue
    return result


ALL_FACTORS = [
    f
    for f in _load_all_registered_factors(exclude_categories={"intraday"})
    if not f.startswith("ai_")
    and not f.startswith("qlib_alpha")
    and not f.startswith("alpha")
]


def get_dynamic_factors(exclude_categories=None) -> list:
    """运行时动态获取所有因⼦（包括 import 后注册的冠军因⼦）。

    与 ALL_FACTORS（import 时快照）不同，此函数每次调用都会重新查询
    FactorRegistry，因此包含运行时注册的冠军因⼦。
    """
    base = _load_all_registered_factors(exclude_categories)
    return [
        f
        for f in base
        if not f.startswith("ai_")
        and not f.startswith("qlib_alpha")
        and not f.startswith("alpha")
    ]


POSTPROCESS = {
    "winsorize": {"enabled": False},
    "neutralize": {"enabled": False},
    "standardize": {"enabled": False},
    "rank": {"enabled": False},
}

# 批量计算时 volume 缩放因子: 适配器返回"手"(1手=100股)，
# 商业数据使用"股"，默认 100 转换
VOLUME_SCALE_FACTOR = 100

# 批量计算时默认复权类型 ("qfq"/"hfq"/"none")
# 注意: qfq 会压缩波动幅度，影响 ATR/Bollinger/BIAS 等因子
BATCH_ADJUST = "qfq"


FLATTEN_CONFIG = _build_flatten_config()


FACTOR_CONFIG = {
    "factors": ALL_FACTORS,
    "postprocess": POSTPROCESS,
    "lookback_days": LOOKBACK_DAYS,
}
