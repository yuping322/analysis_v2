"""Phase 2 迁移等价性测试：AutoRegistry 从 Mixin 的 __tables__/__operations__
派生出的结果，必须与 schemas/*.py + router.py + plans.py 手写注册的结果完全一致。

对应 docs/design/mixin_schema_unification_plan_20260730.md 验收标准 D。
Phase 2 阶段新旧定义并存：本测试只做只读比较，不改变任何消费者的实际取数路径。
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

import analysis_v2.data.abstract_data_source as _ads  # noqa: F401  (触发 Mixin 注册)
from analysis_v2.data import router
from analysis_v2.data._registry import AutoRegistry
from analysis_v2.data_download.plans import (
    BULK_PLAN,
    CONCEPTS_PLAN,
    DAILY_PLAN,
    EVENT_PLAN,
    FUNDS_PLAN,
    NEWS_PLAN,
    STATIC_PLAN,
)
from analysis_v2.schemas import TABLES
from analysis_v2.schemas.base import OperationDef, RetrySpec

_RESULT_TYPE_RESOLVERS = {
    "dataframe": pd.DataFrame,
    "dict": dict,
    "list": list,
    "datetime_index": pd.DatetimeIndex,
}

_KNOWN_PRE_EXISTING_FLATTEN_DRIFT = {
    # industry 表的 flatten_fields 早于本次迁移就与 schema 不一致
    # （schema 已改名 industry_l1/l2/l3），详见 _registry.py 的 warning。
    "industry",
}

# 直接写在 AbstractDataSource 类体里、不属于任何 Mixin 抽象接口的方法
# （get_dividend_plan/get_stock_comment/get_technical_ranking/get_fund_share/
# get_stock_list），以及只在个别 adapter 上临时实现、从未进入过任何接口定义的
# 方法（is_available/get_sector_fund_flow/get_stock_hk_daily）。Phase 4 切换时
# 会通过 AutoRegistry.register_legacy_operations 显式登记，这里先验证同一套
# 数据能还原出与当前 router.py/_API_METHODS 完全一致的结果。
_LEGACY_OPERATIONS = [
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

# EVENT_PLAN 里的死配置：这两个 stage 引用的表名从未在 TABLES 注册过，也没有
# 对应的 custom fetch handler（搜索全仓库确认），今天跑 `data sync event` 时
# 这两个 stage 已经是静默 no-op。TableDef.sync 只能挂在真实表上，无法伪造一个
# 不存在的表来复现这个死配置，这里显式排除并记录，而不是悄悄让测试通过。
_DEAD_EVENT_STAGE_TABLES = {"news_sentiment", "consensus_snapshot"}


@pytest.fixture(scope="module")
def snapshot():
    AutoRegistry.get().register_legacy_operations(_LEGACY_OPERATIONS)
    return AutoRegistry.get().build()


def _normalize_router_extra(extra: dict) -> dict:
    """去掉显式声明的默认值 {"_result_type": pd.DataFrame}。

    手写 router.py 里有的方法显式写了这一项，有的方法干脆不写，两者对
    _empty_result() 等消费者行为完全等价，只在比较时做归一化。
    """
    resolved = dict(extra)
    if resolved.get("_result_type") is pd.DataFrame:
        del resolved["_result_type"]
    return resolved


def _resolve_derived_router_entry(category: str, extra: dict) -> tuple[str, dict]:
    resolved = dict(extra)
    if "_result_type" in resolved:
        resolved["_result_type"] = _RESULT_TYPE_RESOLVERS[resolved["_result_type"]]
    return category, _normalize_router_extra(resolved)


def test_cache_tables_match_live_registry(snapshot):
    live = TABLES.list_all()
    assert set(snapshot.cache_tables.keys()) == set(live.keys())
    mismatches = []
    for name, derived in snapshot.cache_tables.items():
        if derived != live[name]:
            mismatches.append((name, derived, live[name]))
    assert not mismatches, "\n".join(
        f"{name}:\n  derived={d}\n  live=   {l}" for name, d, l in mismatches
    )


def test_router_category_matches(snapshot):
    derived = {
        method: _resolve_derived_router_entry(cat, extra)
        for method, (cat, extra) in snapshot.router_category.items()
    }
    live = {
        method: (cat, _normalize_router_extra(extra))
        for method, (cat, extra) in router._ROUTER_CATEGORY.items()
    }
    assert derived == live


def test_retry_config_matches(snapshot):
    live = {k: v for k, v in router._RETRY_CONFIG.items() if k != "_default"}
    assert snapshot.retry_config == live


def test_timeout_overrides_match(snapshot):
    assert snapshot.timeout_overrides == router._SOURCE_CALL_TIMEOUT_OVERRIDES


def test_method_alias_table_matches(snapshot):
    assert snapshot.method_alias_table == router._METHOD_ALIAS_TABLE


def test_api_methods_match(snapshot):
    import analysis_v2.data as data_pkg

    assert set(snapshot.api_methods) == set(data_pkg._API_METHODS)


def _stage_dicts_for_plan(plan_stages) -> list[dict]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return [
        {
            "tables": sorted(st.tables),
            "symbols": st.symbols,
            "start_date": st.start_date,
            "end_date": st.end_date or today,
            "workers": st.workers,
            "force": st.force,
        }
        for st in plan_stages
    ]


def _stage_dicts_from_snapshot(snapshot, plan_name: str) -> list[dict]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    result = []
    for st in snapshot.sync_plan_stages.get(plan_name, []):
        result.append(
            {
                "tables": sorted(st["tables"]),
                "symbols": st["symbols"],
                "start_date": st["start_date"],
                "end_date": st["end_date"] or today,
                "workers": st["workers"],
                "force": st["force"],
            }
        )
    return result


@pytest.mark.parametrize(
    "plan_name,live_plan",
    [
        ("daily", DAILY_PLAN),
        ("bulk", BULK_PLAN),
        ("event", EVENT_PLAN),
        ("concepts", CONCEPTS_PLAN),
        ("funds", FUNDS_PLAN),
        ("news", NEWS_PLAN),
        ("static", STATIC_PLAN),
    ],
)
def test_sync_plan_stages_match(snapshot, plan_name, live_plan):
    derived = _stage_dicts_from_snapshot(snapshot, plan_name)
    live = [
        st
        for st in _stage_dicts_for_plan(live_plan.stages)
        if not (set(st["tables"]) & _DEAD_EVENT_STAGE_TABLES)
    ]
    assert derived == live


def test_flatten_config_matches_except_documented_drift(snapshot):
    from analysis_v2.schemas import build_flatten_config

    live = build_flatten_config()

    derived = {}
    for td in snapshot.cache_tables:
        pass  # cache_tables 已是 CacheTable，走下面的 TableDef 视角重算

    # 用 AutoRegistry 内部收集的 TableDef 重新计算一次 flatten_key 映射，
    # 与 schemas.build_flatten_config() 的输出比较（industry 除外，见上）。
    reg = AutoRegistry.get()
    for name, td in reg._tables.items():  # noqa: SLF001  (测试内省，允许)
        if not td.flatten_enabled:
            continue
        key = td.flatten_key or name
        entry = {"enabled": True, "max_lag": td.flatten_max_lag}
        if td.flatten_fields is not None:
            entry["fields"] = list(td.flatten_fields)
        derived[key] = entry

    live_filtered = {
        k: v
        for k, v in live.items()
        if k not in _KNOWN_PRE_EXISTING_FLATTEN_DRIFT
    }
    derived_filtered = {
        k: v
        for k, v in derived.items()
        if k not in _KNOWN_PRE_EXISTING_FLATTEN_DRIFT
    }
    assert derived_filtered == live_filtered
