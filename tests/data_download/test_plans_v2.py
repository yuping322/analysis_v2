"""测试 data_download/plans.py 重构：

1. 5 个 plan 全部注册 (daily / bulk / all / event / concepts + ondemand 别名)
2. EVENT_PLAN 8 个 stage / 11 个表（涨停池、集合竞价、大宗、基金持仓、龙虎榜、市场快照、行业每日、经济日历）
3. DAILY_PLAN 6 个 stage / 11 个表，移除掉了事件型 stage（涨停池/集合竞价/基金持仓）和行业每日
4. ALL_PLAN 不包含 event 表（防止误跑）
5. DownloadStage.symbols 接受 str | list | None
6. preview_plan 输出格式
"""

from __future__ import annotations

import pytest


# ───────────────────────────────────────────────────────────
# 1. PLANS 注册表
# ───────────────────────────────────────────────────────────


class TestPlansRegistry:
    """5 个 plan 全部注册 + ondemand 别名。"""

    def test_list_plans_returns_5_plans(self):
        from analysis_v2.data_download.plans import list_plans

        plans = list_plans()
        # 5 个独立 plan + ondemand 别名指向 event
        for name in ("daily", "bulk", "event", "all", "concepts"):
            assert name in plans, f"plan {name!r} missing from registry"

    def test_list_plans_returns_dict_of_name_to_description(self):
        from analysis_v2.data_download.plans import list_plans

        plans = list_plans()
        assert isinstance(plans, dict)
        for k, v in plans.items():
            assert isinstance(k, str)
            assert isinstance(v, str)

    def test_get_plan_returns_none_for_unknown(self):
        from analysis_v2.data_download.plans import get_plan

        assert get_plan("nonexistent") is None

    @pytest.mark.parametrize("name", ["daily", "bulk", "event", "all", "concepts"])
    def test_get_plan_returns_object_for_each(self, name):
        from analysis_v2.data_download.plans import get_plan

        plan = get_plan(name)
        assert plan is not None
        assert plan.name == name

    def test_ondemand_alias_points_to_event(self):
        from analysis_v2.data_download.plans import get_plan

        event_plan = get_plan("event")
        ondemand_plan = get_plan("ondemand")
        assert ondemand_plan is event_plan


# ───────────────────────────────────────────────────────────
# 2. EVENT_PLAN 8 stage / 11 table
# ───────────────────────────────────────────────────────────


class TestEventPlanStructure:
    """事件 plan 含 11 个 stage / 14 个表，覆盖所有按需拉取的事件型数据。"""

    # news_sentiment/consensus_snapshot 从未在 TABLES 注册过、也没有对应的
    # custom fetch handler（迁移到 AutoRegistry 派生 plans.py 时发现，见
    # docs/design/mixin_schema_unification_plan_20260730.md）：这两个表名
    # 只是历史遗留的死配置，`data sync event` 对它们早已是静默 no-op。
    # TableDef.sync 只能挂在真实表上，无法伪造不存在的表，因此不再产生这两
    # 个 stage——这是本次迁移唯一一处有意的行为变化，不是回归。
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

        assert len(EVENT_PLAN.stages) == 9

    def test_event_plan_table_count_is_12(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        tables = EVENT_PLAN.stages
        flat = [t for s in tables for t in s.tables]
        assert len(flat) == 12, f"Expected 12, got {len(flat)}: {flat}"

    def test_event_plan_contains_expected_tables(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        actual = {t for s in EVENT_PLAN.stages for t in s.tables}
        assert actual == self.EXPECTED_TABLES, (
            f"event plan mismatch.\n"
            f"  Missing: {self.EXPECTED_TABLES - actual}\n"
            f"  Extra:   {actual - self.EXPECTED_TABLES}"
        )

    def test_event_plan_stage_1_is_limit_pools(self):
        """Stage 1: 涨停/跌停池。"""
        from analysis_v2.data_download.plans import EVENT_PLAN

        stage = EVENT_PLAN.stages[0]
        assert set(stage.tables) == {"limit_up_pool", "limit_down_pool"}
        assert stage.symbols == "all"

    def test_event_plan_stage_5_is_fund_portfolio(self):
        """Stage 5: 基金持仓（stage 4 为大宗交易）。"""
        from analysis_v2.data_download.plans import EVENT_PLAN

        stage = EVENT_PLAN.stages[4]
        assert stage.tables == ["fund_portfolio"]
        assert stage.symbols == "fund_only"

    def test_event_plan_includes_block_trade(self):
        """block_trade 应在 event plan 中（修复 tushare adapter 后接入）。"""
        from analysis_v2.data_download.plans import EVENT_PLAN

        all_tables = {t for s in EVENT_PLAN.stages for t in s.tables}
        assert "block_trade" in all_tables


# ───────────────────────────────────────────────────────────
# 3. DAILY_PLAN 精简
# ───────────────────────────────────────────────────────────


class TestDailyPlanSimplified:
    """daily plan 6 stage / 11 table，事件型 stage 已迁出。"""

    EXPECTED_TABLES = {
        "stock_daily",
        "index_daily",
        "index_spot",
        "index_valuation",
        "index_components",
        "index_weight",
        "fund_list",
        "etf_list",
        "lof_list",
        "fund_nav",
        "etf_hist",
        "industry_news_sentiment",
        "concept_sentiment",
    }

    REMOVED_TABLES = {
        "limit_up_pool",
        "limit_down_pool",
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

    def test_daily_plan_does_not_contain_event_tables(self):
        """事件型表不应在 daily plan 里。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        actual = {t for s in DAILY_PLAN.stages for t in s.tables}
        leaked = self.REMOVED_TABLES & actual
        assert not leaked, f"Event tables leaked into daily plan: {leaked}"

    def test_daily_plan_does_not_include_news_sentiment(self):
        """新闻情感已从 daily plan 迁至 NEWS_PLAN。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        all_tables = {t for s in DAILY_PLAN.stages for t in s.tables}
        assert "industry_news_sentiment" not in all_tables
        assert "concept_sentiment" not in all_tables

    def test_daily_plan_stage_1_is_stock_daily(self):
        """Stage 1 应为 stock_daily。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage = DAILY_PLAN.stages[0]
        assert stage.tables == ["stock_daily"]
        assert stage.symbols == "all"

    def test_daily_plan_stage_2_is_stock_valuation(self):
        """Stage 2 应为 stock_valuation。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage = DAILY_PLAN.stages[1]
        assert stage.tables == ["stock_valuation"]
        assert stage.symbols == "all"

    def test_daily_plan_indices_stage(self):
        """指数 stage（stage 5）应为指数数据 (5 张表)。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage = next(s for s in DAILY_PLAN.stages if "index_daily" in s.tables)
        assert set(stage.tables) == {
            "index_daily",
            "index_spot",
            "index_valuation",
            "index_components",
            "index_weight",
        }
        assert stage.symbols == "indices"

    def test_daily_plan_fund_nav_stage(self):
        """fund_nav stage 包含基金净值。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage = next(s for s in DAILY_PLAN.stages if "fund_nav" in s.tables)
        assert stage.tables == ["fund_nav"]
        assert stage.symbols == "fund_only"

    def test_daily_plan_etf_hist_stage(self):
        """etf_hist stage 包含 ETF 行情。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage = next(s for s in DAILY_PLAN.stages if "etf_hist" in s.tables)
        assert stage.tables == ["etf_hist"]
        assert stage.symbols == "etf_only"

    def test_daily_plan_north_money_stage(self):
        """北向资金 stage 包含 north_money。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        stage = next(s for s in DAILY_PLAN.stages if "north_money" in s.tables)
        assert stage.tables == ["north_money"]
        assert stage.symbols is None


# ───────────────────────────────────────────────────────────
# 4. ALL_PLAN 不包含 event 表
# ───────────────────────────────────────────────────────────


class TestAllPlanComposition:
    """all plan = daily + bulk，不含 event。"""

    def test_all_plan_table_count_is_48(self):
        from analysis_v2.data_download.plans import ALL_PLAN

        # +2 (analyst_forecast, shareholder): adapter+CacheTable schema already
        # existed but was never scheduled in any sync plan.
        flat = [t for s in ALL_PLAN.stages for t in s.tables]
        assert len(flat) == 48, f"Expected 48, got {len(flat)}"

    def test_all_plan_does_not_contain_event_tables(self):
        from analysis_v2.data_download.plans import ALL_PLAN

        all_tables = {t for s in ALL_PLAN.stages for t in s.tables}
        event_tables = {
            "limit_up_pool",
            "limit_down_pool",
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
        leaked = event_tables & all_tables
        assert not leaked, f"event tables leaked into all plan: {leaked}"


# ───────────────────────────────────────────────────────────
# 5. DownloadStage.symbols 类型扩展
# ───────────────────────────────────────────────────────────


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


# ───────────────────────────────────────────────────────────
# 6. EVENT_PLAN 各 stage 配置检查
# ───────────────────────────────────────────────────────────


class TestEventPlanStageConfigs:
    """每个 event stage 应有正确的 symbols/start_date 配置。"""

    def test_call_auction_stage_uses_all_symbols(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        stage = next(s for s in EVENT_PLAN.stages if s.tables == ["call_auction"])
        assert stage.symbols == "all"

    def test_block_deal_summary_stage(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        stage = next(
            s for s in EVENT_PLAN.stages if "block_deal_summary" in s.tables
        )
        assert "block_trade" in stage.tables
        assert stage.symbols == "all"

    def test_dragon_tiger_stage(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        stage = next(s for s in EVENT_PLAN.stages if "dragon_tiger" in s.tables)
        assert "dragon_tiger_detail" in stage.tables
        assert stage.symbols == "all"

    def test_market_spot_stage_uses_today_start_date(self):
        from analysis_v2.data_download.plans import EVENT_PLAN
        from datetime import datetime, timezone

        stage = next(s for s in EVENT_PLAN.stages if s.tables == ["market_spot"])
        # start_date 应是当天
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        assert stage.start_date == today

    def test_eco_calendar_stage_uses_none_symbols(self):
        from analysis_v2.data_download.plans import EVENT_PLAN

        stage = next(s for s in EVENT_PLAN.stages if s.tables == ["eco_calendar"])
        assert stage.symbols is None


# ───────────────────────────────────────────────────────────
# 7. CONCEPTS_PLAN
# ───────────────────────────────────────────────────────────


class TestConceptsPlan:
    """concepts plan 1 stage / 1 table。"""

    def test_concepts_plan_has_1_stage(self):
        from analysis_v2.data_download.plans import CONCEPTS_PLAN

        assert len(CONCEPTS_PLAN.stages) == 1

    def test_concepts_plan_table_is_concept_list(self):
        from analysis_v2.data_download.plans import CONCEPTS_PLAN

        stage = CONCEPTS_PLAN.stages[0]
        assert stage.tables == ["concept_list"]
        assert stage.symbols is None


# ───────────────────────────────────────────────────────────
# 8. preview_plan 输出
# ───────────────────────────────────────────────────────────


class TestPreviewPlan:
    """preview_plan 输出应包含 stage 数和表数。"""

    def test_preview_daily_plan_mentions_stage_count(self):
        from analysis_v2.data_download.plans import DAILY_PLAN, preview_plan

        text = preview_plan(DAILY_PLAN, today="2026-07-08")
        daily_tables = [t for s in DAILY_PLAN.stages for t in s.tables]
        assert f"Total: {len(DAILY_PLAN.stages)} stages, {len(daily_tables)} tables" in text

    def test_preview_event_plan_mentions_9_stages(self):
        from analysis_v2.data_download.plans import EVENT_PLAN, preview_plan

        text = preview_plan(EVENT_PLAN, today="2026-07-08")
        event_tables = [t for s in EVENT_PLAN.stages for t in s.tables]
        assert f"Total: {len(EVENT_PLAN.stages)} stages, {len(event_tables)} tables" in text

    def test_preview_includes_plan_name_in_title(self):
        from analysis_v2.data_download.plans import EVENT_PLAN, preview_plan

        text = preview_plan(EVENT_PLAN, today="2026-07-08")
        assert "Download Plan: event" in text

    def test_preview_daily_plan_table_names_appear(self):
        from analysis_v2.data_download.plans import DAILY_PLAN, preview_plan

        text = preview_plan(DAILY_PLAN, today="2026-07-08")
        assert "stock_daily" in text
        assert "index_daily" in text
