"""测试 plans.py 重构后 5 个 plan 的结构和不变量。

覆盖：
1. plans.py 顶层结构：DAILY_PLAN / BULK_PLAN / ALL_PLAN / EVENT_PLAN / CONCEPTS_PLAN / ON_DEMAND_PLAN
2. DownloadStage.symbols 类型扩展（str | list | None）
3. DownloadPlan / DownloadStage dataclass 字段
4. preview_plan 输出
5. get_plan / list_plans 注册表
6. all plan = daily + bulk（不含 event）
7. on_demand plan 是 event plan 的别名（同对象）
8. event 表（news_sentiment_daily, dragon_tiger, limit_up_pool 等）不出现在 daily plan
9. stock_valuation 不在 bulk plan（已迁至 daily）
"""

from __future__ import annotations

import pytest


# ────────────────────────────────────────────────────────────
#  1. Plan 注册表
# ────────────────────────────────────────────────────────────


class TestPlansRegistry:
    """5 个 plan 必须全部注册在 PLANS 中。"""

    # 顺序固定:tuple 避免 list(set) 的 PYTHONHASHSEED 随机序,否则 xdist 多 worker
    # 各自 collect 时 parametrize ID 顺序漂移会触发 "Different tests collected" 误报。
    EXPECTED_PLANS: tuple[str, ...] = (
        "daily", "bulk", "all", "event", "concepts", "ondemand",
    )

    def test_plans_dict_contains_all_5_canonical_plans(self):
        from analysis_v2.data_download.plans import PLANS

        keys = set(PLANS.keys())
        missing = set(self.EXPECTED_PLANS) - keys
        assert not missing, f"Missing plans in PLANS: {missing}"

    def test_list_plans_returns_dict_str_str(self):
        from analysis_v2.data_download.plans import list_plans

        plans = list_plans()
        assert isinstance(plans, dict)
        for k, v in plans.items():
            assert isinstance(k, str)
            assert isinstance(v, str) and v

    @pytest.mark.parametrize("name", EXPECTED_PLANS)
    def test_get_plan_returns_object_for_each(self, name):
        from analysis_v2.data_download.plans import get_plan

        plan = get_plan(name)
        assert plan is not None, f"plan {name!r} missing"
        # ondemand 是 event 的别名
        if name == "ondemand":
            from analysis_v2.data_download.plans import EVENT_PLAN

            assert plan is EVENT_PLAN, "ondemand should alias event plan"
        else:
            assert plan.name == name

    def test_get_plan_returns_none_for_unknown(self):
        from analysis_v2.data_download.plans import get_plan

        assert get_plan("nonexistent") is None


# ────────────────────────────────────────────────────────────
#  2. DAILY_PLAN 精简（5 stages / 12 tables）
# ────────────────────────────────────────────────────────────


class TestDailyPlanSimplified:
    """daily plan 精简后只保留因子管线每日依赖的核心表。"""

    EXPECTED_TABLES = {
        "stock_daily",
        "adj_factor",
        "daily_basic",
        "stock_valuation",
        "index_daily",
        "index_spot",
        "index_valuation",
        "index_components",
        "index_weight",
        "fund_nav",
        "etf_hist",
        "north_money",
        "money_flow",
        "north_holdings",
    }

    # 必须不在 daily plan 里（迁至 event/funds/news 或删除）
    REMOVED_TABLES = {
        "fund_list",
        "etf_list",
        "lof_list",
        "fund_portfolio",
        "block_deal_summary",
        "block_trade",
        "limit_up_pool",
        "limit_down_pool",
        "call_auction",
        "stk_limit_price",
        "dragon_tiger",
        "dragon_tiger_detail",
        "market_spot",
        "industry_daily",
        "eco_calendar",
        "industry_news_sentiment",
        "concept_sentiment",
        "news_sentiment_daily",
    }

    def test_daily_plan_has_9_stages(self):
        from analysis_v2.data_download.plans import DAILY_PLAN

        assert len(DAILY_PLAN.stages) == 9, (
            f"Expected 9 stages, got {len(DAILY_PLAN.stages)}"
        )

    def test_daily_plan_table_count_is_14(self):
        from analysis_v2.data_download.plans import DAILY_PLAN

        tables = [t for s in DAILY_PLAN.stages for t in s.tables]
        assert len(tables) == 14, f"Expected 14 tables, got {len(tables)}: {tables}"

    def test_daily_plan_contains_expected_tables(self):
        from analysis_v2.data_download.plans import DAILY_PLAN

        actual = {t for s in DAILY_PLAN.stages for t in s.tables}
        assert actual == self.EXPECTED_TABLES, (
            f"Daily plan mismatch.\n"
            f"  Expected: {self.EXPECTED_TABLES}\n"
            f"  Actual:   {actual}\n"
            f"  Missing:  {self.EXPECTED_TABLES - actual}\n"
            f"  Extra:    {actual - self.EXPECTED_TABLES}"
        )

    def test_daily_plan_does_not_contain_removed_tables(self):
        from analysis_v2.data_download.plans import DAILY_PLAN

        actual = {t for s in DAILY_PLAN.stages for t in s.tables}
        leaked = self.REMOVED_TABLES & actual
        assert not leaked, f"Tables leaked back into daily plan: {leaked}"

    def test_stock_valuation_in_daily(self):
        """stock_valuation 应在 daily plan（不在 bulk）。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        all_tables = {t for s in DAILY_PLAN.stages for t in s.tables}
        assert "stock_valuation" in all_tables

    def test_stage1_is_stock_daily(self):
        """Stage 1 只包含 stock_daily（其他数据已拆分到独立 stage）。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage1 = DAILY_PLAN.stages[0]
        assert stage1.tables == ["stock_daily"]
        assert stage1.symbols == "all"
        assert stage1.workers == 4

    def test_index_stage_uses_indices_symbol_filter(self):
        """指数 stage 应使用 symbols='indices'。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        index_stage = [
            s for s in DAILY_PLAN.stages if "index_daily" in s.tables
        ][0]
        assert index_stage.symbols == "indices"


# ────────────────────────────────────────────────────────────
#  3. EVENT_PLAN（on_demand alias）
# ────────────────────────────────────────────────────────────


class TestEventPlan:
    """event plan 含事件/新闻/基金/龙虎榜等按需触发表。"""

    # news_sentiment/consensus_snapshot 从未在 TABLES 注册过、也没有对应的
    # custom fetch handler（迁移到 AutoRegistry 派生 plans.py 时发现，见
    # docs/design/mixin_schema_unification_plan_20260730.md）：这两个表名
    # 只是历史遗留的死配置，`data sync event` 对它们早已是静默 no-op，
    # 迁移后不再产生这两个 stage——这是本次迁移唯一一处有意的行为变化。
    EXPECTED_TABLES = {
        "limit_up_pool",
        "limit_down_pool",
        "stk_limit_price",
        "call_auction",
        "block_deal_summary",
        "block_trade",
        "fund_portfolio",
        "dragon_tiger",
        "dragon_tiger_detail",
        "market_spot",
        "industry_daily",
        "eco_calendar",
    }

    def test_event_plan_has_9_stages(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        assert len(EVENT_PLAN.stages) == 9, (
            f"Expected 9 stages, got {len(EVENT_PLAN.stages)}"
        )

    def test_event_plan_contains_expected_tables(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        actual = {t for s in EVENT_PLAN.stages for t in s.tables}
        # 不强求完全相等，只检查核心表都在
        missing = self.EXPECTED_TABLES - actual
        assert not missing, f"Missing tables in event plan: {missing}"

    def test_event_plan_does_not_contain_daily_core_tables(self):
        """event plan 不应含 daily 核心表。"""
        from analysis_v2.data_download.plans import EVENT_PLAN

        actual = {t for s in EVENT_PLAN.stages for t in s.tables}
        daily_core = {"stock_daily", "adj_factor", "daily_basic", "stock_valuation"}
        leaked = daily_core & actual
        assert not leaked, f"Daily core tables leaked into event plan: {leaked}"

    def test_on_demand_aliases_event_plan(self):
        """PLANS['ondemand'] 应是 EVENT_PLAN 同一对象。"""
        from analysis_v2.data_download.plans import EVENT_PLAN, PLANS

        assert PLANS["ondemand"] is EVENT_PLAN


# ────────────────────────────────────────────────────────────
#  4. BULK_PLAN 调整
# ────────────────────────────────────────────────────────────


class TestBulkPlanAdjusted:
    """stock_valuation 从 bulk 移除（迁至 daily）。"""

    def test_stock_valuation_removed_from_bulk(self):
        from analysis_v2.data_download.plans import BULK_PLAN

        bulk_tables = {t for s in BULK_PLAN.stages for t in s.tables}
        assert "stock_valuation" not in bulk_tables, (
            "stock_valuation should be moved from bulk to daily"
        )

    def test_bulk_still_contains_financial_and_macro(self):
        from analysis_v2.data_download.plans import BULK_PLAN

        bulk_tables = {t for s in BULK_PLAN.stages for t in s.tables}
        # 财务
        assert {
            "financial_income",
            "financial_balance",
            "financial_cashflow",
            "dividend",
            "industry",
        } <= bulk_tables
        # 宏观
        assert {
            "cpi_data",
            "ppi_data",
            "gdp_data",
            "m2_supply",
        } <= bulk_tables

    def test_bulk_has_7_stages(self):
        from analysis_v2.data_download.plans import BULK_PLAN

        # Stage 4b (analyst_forecast + shareholder) added: adapter+CacheTable
        # schema already existed but was never scheduled in any sync plan.
        assert len(BULK_PLAN.stages) == 7


# ────────────────────────────────────────────────────────────
#  5. ALL_PLAN = daily + bulk（不含 event）
# ────────────────────────────────────────────────────────────


class TestAllPlanComposition:
    """all plan 应等于 daily.stages + bulk.stages，不含 event 表。"""

    def test_all_plan_stage_count(self):
        from analysis_v2.data_download.plans import (
            ALL_PLAN,
            BULK_PLAN,
            DAILY_PLAN,
        )

        assert (
            len(ALL_PLAN.stages)
            == len(DAILY_PLAN.stages) + len(BULK_PLAN.stages)
        )

    def test_all_plan_does_not_contain_event_tables(self):
        from analysis_v2.data_download.plans import ALL_PLAN, EVENT_PLAN

        all_tables = {t for s in ALL_PLAN.stages for t in s.tables}
        event_tables = {t for s in EVENT_PLAN.stages for t in s.tables}
        leaked = event_tables & all_tables
        # fund_list / etf_list / lof_list 之前既在 daily又在 event，现在已迁走
        # 严格不应有交集
        assert not leaked, f"Event tables leaked into all plan: {leaked}"


# ────────────────────────────────────────────────────────────
#  6. CONCEPTS_PLAN
# ────────────────────────────────────────────────────────────


class TestConceptsPlan:
    def test_concepts_plan_has_1_stage_with_concept_list(self):
        from analysis_v2.data_download.plans import CONCEPTS_PLAN

        assert len(CONCEPTS_PLAN.stages) == 1
        assert CONCEPTS_PLAN.stages[0].tables == ["concept_list"]


# ────────────────────────────────────────────────────────────
#  7. DownloadStage.symbols 类型扩展
# ────────────────────────────────────────────────────────────


class TestDownloadStageSymbolsType:
    """symbols 应接受 str | list | None。"""

    def test_symbols_accepts_none(self):
        from analysis_v2.data_download.plans import DownloadStage

        stage = DownloadStage(tables=["x"], symbols=None)
        assert stage.symbols is None

    def test_symbols_accepts_list(self):
        from analysis_v2.data_download.plans import DownloadStage

        stage = DownloadStage(tables=["x"], symbols=["000001.SZ"])
        assert stage.symbols == ["000001.SZ"]

    def test_symbols_default_is_all(self):
        from analysis_v2.data_download.plans import DownloadStage

        stage = DownloadStage(tables=["x"])
        assert stage.symbols == "all"


# ────────────────────────────────────────────────────────────
#  8. preview_plan 输出
# ────────────────────────────────────────────────────────────


class TestPreviewPlan:
    """preview_plan 应在 dry-run 输出里反映新 plan 内容。"""

    def test_preview_daily_plan(self):
        from analysis_v2.data_download.plans import DAILY_PLAN, preview_plan

        text = preview_plan(DAILY_PLAN, today="2026-07-08")
        assert "Download Plan: daily" in text
        daily_tables = [t for s in DAILY_PLAN.stages for t in s.tables]
        assert f"Total: {len(DAILY_PLAN.stages)} stages, {len(daily_tables)} tables" in text

    def test_preview_event_plan(self):
        from analysis_v2.data_download.plans import EVENT_PLAN, preview_plan

        text = preview_plan(EVENT_PLAN, today="2026-07-08")
        assert "Download Plan: event" in text
        assert f"Total: {len(EVENT_PLAN.stages)} stages" in text

    def test_preview_plan_none_today_uses_now(self):
        """today=None 时应使用当前日期（不报错）。"""
        from analysis_v2.data_download.plans import DAILY_PLAN, preview_plan

        text = preview_plan(DAILY_PLAN)  # today=None
        assert "Stage" in text


# ────────────────────────────────────────────────────────────
#  9. 表归属不变量（防回归）
# ────────────────────────────────────────────────────────────


class TestTableMembershipInvariants:
    """防止表归属倒退：daily 核心表必须只在 daily；event 表必须只在 event。"""

    DAILY_ONLY = {
        "stock_daily",
        "adj_factor",
        "daily_basic",
        "stock_valuation",
    }

    EVENT_ONLY = {
        "limit_up_pool",
        "limit_down_pool",
        "call_auction",
        "block_deal_summary",
        "block_trade",
        "dragon_tiger",
        "dragon_tiger_detail",
        "market_spot",
        "industry_daily",
        "eco_calendar",
        "fund_portfolio",
    }

    def test_daily_only_tables_not_in_event(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        event_tables = {t for s in EVENT_PLAN.stages for t in s.tables}
        leaked = self.DAILY_ONLY & event_tables
        assert not leaked, f"Daily-only tables leaked into event: {leaked}"

    def test_event_only_tables_not_in_daily(self):
        from analysis_v2.data_download.plans import DAILY_PLAN

        daily_tables = {t for s in DAILY_PLAN.stages for t in s.tables}
        leaked = self.EVENT_ONLY & daily_tables
        assert not leaked, f"Event-only tables leaked into daily: {leaked}"

    def test_event_only_tables_not_in_bulk(self):
        from analysis_v2.data_download.plans import BULK_PLAN

        bulk_tables = {t for s in BULK_PLAN.stages for t in s.tables}
        leaked = self.EVENT_ONLY & bulk_tables
        assert not leaked, f"Event-only tables leaked into bulk: {leaked}"

    def test_event_only_tables_all_in_event_plan(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        event_tables = {t for s in EVENT_PLAN.stages for t in s.tables}
        missing = self.EVENT_ONLY - event_tables
        assert not missing, f"Event tables missing from event plan: {missing}"
