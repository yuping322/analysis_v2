"""三张路由表 key 一致性单测 (Bug R3)

验证 _METHOD_PRIORITY、_ROUTER_CATEGORY、_METHOD_SOURCE_STRATEGY
三张表之间的 key 关系。
"""

from analysis_v2.data.router import (
    _METHOD_PRIORITY,
    _METHOD_SOURCE_STRATEGY,
    _ROUTER_CATEGORY,
)


class TestRouterConsistency:
    """验证三张路由表之间的 key 关系。"""

    def test_method_priority_is_superset_of_router_category(self):
        """_METHOD_PRIORITY 应包含 _ROUTER_CATEGORY 的全部 key。"""
        mp = set(_METHOD_PRIORITY.keys())
        rc = set(_ROUTER_CATEGORY.keys())
        missing = rc - mp
        assert not missing, f"_METHOD_PRIORITY 缺条目: {sorted(missing)}"

    def test_source_strategy_subset_of_priority(self):
        """_METHOD_SOURCE_STRATEGY 的 key 应是 _METHOD_PRIORITY 的子集。"""
        mp = set(_METHOD_PRIORITY.keys())
        ss = set(_METHOD_SOURCE_STRATEGY.keys())
        extra = ss - mp
        assert not extra, f"_METHOD_SOURCE_STRATEGY 多余: {sorted(extra)}"
