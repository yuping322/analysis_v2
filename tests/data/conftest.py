"""tests/data 共享 fixture：把"登记 legacy operations + 触发 adapter discovery"
做成整个测试会话只跑一次的动作。

这两步都是对全局单例 AutoRegistry 的一次性副作用（Mixin 的 __tables__ 也是
一样的道理，只是那个由 RegistryMeta 在 import 时自动触发）。如果每个测试
模块自己在 fixture 里重复调用 register_legacy_operations，第二个跑的模块会
因为“重复注册”报错——这里统一成 session 级、幂等的一次性登记，
test_mixin_schema_equivalence.py / test_adapter_discovery.py 都依赖它。
"""

from __future__ import annotations

import pytest

from analysis_v2.data._registry import AutoRegistry
from analysis_v2.schemas.base import OperationDef, RetrySpec

# 直接写在 AbstractDataSource 类体里、不属于任何 Mixin 抽象接口的方法
# （get_dividend_plan/get_stock_comment/get_technical_ranking/get_fund_share/
# get_stock_list），以及只在个别 adapter 上临时实现、从未进入过任何接口定义的
# 方法（is_available/get_sector_fund_flow/get_stock_hk_daily）。Phase 4 切换
# 时会通过 AutoRegistry.register_legacy_operations 把这份清单挪进正式代码
# （data/__init__.py 或 router.py），现在先在测试里验证它能让派生结果与当前
# router.py/_API_METHODS 完全一致。
LEGACY_OPERATIONS = [
    OperationDef(
        method="get_dividend_plan", route_category="financials", skip_cache=False
    ),
    OperationDef(
        method="get_stock_comment", route_category="auxiliary", skip_cache=False
    ),
    OperationDef(
        method="get_technical_ranking", route_category="auxiliary", skip_cache=False
    ),
    OperationDef(
        method="get_fund_share",
        route_category="funds",
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
        skip_cache=False,
        api_expose=False,
    ),
    OperationDef(
        method="get_stock_list",
        route_category="auxiliary",
        result_type="list",
        skip_cache=False,
        api_expose=False,
    ),
    OperationDef(method="is_available", route_category=None, skip_cache=False),
    OperationDef(method="get_sector_fund_flow", route_category=None, skip_cache=False),
    OperationDef(method="get_stock_hk_daily", route_category=None, skip_cache=False),
]

_legacy_registered = False


@pytest.fixture(scope="session", autouse=True)
def _register_legacy_operations_once():
    global _legacy_registered
    if not _legacy_registered:
        import analysis_v2.data.abstract_data_source  # 触发 Mixin 注册

        AutoRegistry.get().register_legacy_operations(LEGACY_OPERATIONS)
        _legacy_registered = True
