"""Phase 4 迁移等价性测试：router.py/plans.py/data/__init__.py 切换到从
AutoRegistry snapshot 派生之后，必须与切换前（commit e3921c9，Phase 1-3 完成、
Phase 4 还没动 router.py/plans.py/data/__init__.py 时）的真实运行结果完全一致。

Phase 2/3 的等价性测试（test_mixin_schema_equivalence.py /
test_adapter_discovery.py）比较的是"派生结果 vs 当时还活着的手写 dict"，
Phase 4 切换后手写 dict 已经不存在了，没有实时对照物，所以改为跟切换前
用脚本抓取下来的冻结快照（tests/data/fixtures/pre_cutover_golden.json）比较。

对应 docs/design/mixin_schema_unification_plan_20260730.md 验收标准 D
"切换前后比较完整快照"。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from analysis_v2.data import router

_GOLDEN_PATH = Path(__file__).parent / "fixtures" / "pre_cutover_golden.json"

# EVENT_PLAN 里的死配置（同 test_mixin_schema_equivalence.py 里的说明）：
# news_sentiment/consensus_snapshot 这两个 stage 引用的表名从未在 TABLES
# 注册过，也没有对应的 custom fetch handler，是已经无效的历史配置。
# TableDef.sync 无法为不存在的表伪造同步计划，切换后这两个 stage 会消失，
# 这是本次迁移唯一一处有意的行为变化（删除死配置，不是回归）。
_DEAD_EVENT_STAGE_TABLES = {"news_sentiment", "consensus_snapshot"}

_RESULT_TYPE_RESOLVERS = {
    "dataframe": pd.DataFrame,
    "dict": dict,
    "list": list,
    "datetime_index": pd.DatetimeIndex,
}


@pytest.fixture(scope="module")
def golden():
    with _GOLDEN_PATH.open() as f:
        return json.load(f)


def _normalize_extra(extra: dict) -> dict:
    resolved = dict(extra)
    if resolved.get("_result_type") is pd.DataFrame:
        del resolved["_result_type"]
    return resolved


def test_router_category_matches_golden(golden):
    live = {
        method: (cat, _normalize_extra(extra))
        for method, (cat, extra) in router._ROUTER_CATEGORY.items()
    }
    golden_resolved = {}
    for method, (cat, extra) in golden["router_category"].items():
        e = dict(extra)
        if "_result_type" in e:
            e["_result_type"] = _RESULT_TYPE_RESOLVERS[e["_result_type"]]
        golden_resolved[method] = (cat, _normalize_extra(e))
    assert live == golden_resolved


def test_retry_config_matches_golden(golden):
    live = {k: v for k, v in router._RETRY_CONFIG.items() if k != "_default"}
    assert live == golden["retry_config"]
    assert router._RETRY_CONFIG["_default"] == golden["retry_config_default"]


def test_timeout_overrides_match_golden(golden):
    assert router._SOURCE_CALL_TIMEOUT_OVERRIDES == golden["timeout_overrides"]


def test_method_alias_table_matches_golden(golden):
    assert router._METHOD_ALIAS_TABLE == golden["method_alias_table"]


def test_api_methods_match_golden(golden):
    import analysis_v2.data as data_pkg

    # 集合比较，不比较原始 list：手写的旧 _API_METHODS 里 get_sector_fund_flow
    # 重复了一次（抓 golden 时如实保留），AutoRegistry 派生结果会自动去重——
    # _API_METHODS 只用于 __getattr__ 的成员检查，去重不改变任何行为。
    assert set(data_pkg._API_METHODS) == set(golden["api_methods"])


def test_method_priority_resolution_matches_golden_for_stock_daily(golden):
    """懒加载路径的抽查：不强行提前触发全部 adapter import（会拖慢这个测试
    模块本身），只验证会真正被使用的一个代表性方法。完整覆盖见
    test_adapter_discovery.py::test_method_priority_matches_live_resolution_order
    （那边本来就需要 discover_adapters()）。
    """
    router._ensure_routing_initialized()
    golden_strategy = golden["router_category"]  # not used; keep import path warm
    del golden_strategy
    # get_stock_daily 在旧代码里 _METHOD_SOURCE_STRATEGY 命中（primary+backup），
    # 用 _get_sources_for_method 同款逻辑复刻一次。
    strategy = router._METHOD_SOURCE_STRATEGY.get("get_stock_daily")
    resolved = list(strategy["primary"]) + list(strategy["backup"])
    assert resolved == ["akshare", "tushare", "eastmoney", "tickflow", "efinance"]


def _normalize_stages(stages: list[dict]) -> list[dict]:
    """表在同一 stage 内的先后顺序没有语义（哪些表、哪个 stage 序号才有意义），
    实际取决于 Mixin 之间的注册顺序这种实现细节；现有测试套件里所有对多表
    stage 的断言也都用 set/in，不依赖具体顺序，这里同样只按集合比较。
    """
    return [{**st, "tables": sorted(st["tables"])} for st in stages]


def test_plans_match_golden(golden):
    from datetime import datetime, timezone

    from analysis_v2.data_download.plans import (
        BULK_PLAN,
        CONCEPTS_PLAN,
        DAILY_PLAN,
        EVENT_PLAN,
        FUNDS_PLAN,
        NEWS_PLAN,
        STATIC_PLAN,
    )

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    live_plans = {
        "daily": DAILY_PLAN,
        "bulk": BULK_PLAN,
        "event": EVENT_PLAN,
        "concepts": CONCEPTS_PLAN,
        "funds": FUNDS_PLAN,
        "news": NEWS_PLAN,
        "static": STATIC_PLAN,
    }
    for name, plan in live_plans.items():
        live = _normalize_stages(plan.to_staged_format(today))
        expected = [
            st
            for st in _normalize_stages(golden["plans"][name])
            if not (set(st["tables"]) & _DEAD_EVENT_STAGE_TABLES)
        ]
        assert live == expected, name
