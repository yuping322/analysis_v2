"""数据下载计划定义

将数据按业务特征分为三类：
- daily: 每日变化的数据（行情、指数、ETF净值等）
- bulk: 大批量低频数据（财务报告、宏观数据等）
- event: 事件驱动数据（涨停跌停、龙虎榜、集合竞价等），默认不每日同步，按需拉取
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any


@dataclass
class DownloadStage:
    """单个下载阶段配置"""

    tables: list[str]
    symbols: str = "all"  # "all", "indices", "etf_only", 或股票列表
    start_date: str = "2020-01-01"
    end_date: str | None = None  # 默认今天
    workers: int = 2
    # 默认 False：daily sync 走增量跳过路径（_needed_stock_daily_adjusts 等.），
    # 已存在的分区不再重读重写。需要强制重拉历史时由 CLI --force 显式启用。
    force: bool = False

    def to_dict(self, today: str) -> dict[str, Any]:
        return {
            "tables": self.tables,
            "symbols": self.symbols,
            "start_date": self.start_date,
            "end_date": self.end_date or today,
            "workers": self.workers,
            "force": self.force,
        }


@dataclass
class DownloadPlan:
    """下载计划"""

    name: str
    description: str
    stages: list[DownloadStage] = field(default_factory=list)
    default_workers: int = 2

    def to_staged_format(self, today: str) -> list[dict[str, Any]]:
        """转换为 DataFetcher.fetch_staged() 接受的格式"""
        return [stage.to_dict(today) for stage in self.stages]


# ===== Daily 计划：每日变化的数据 =====

DAILY_PLAN = DownloadPlan(
    name="daily",
    description="每日数据：行情、指数、ETF净值、限售股解冻等",
    stages=[
        # Stage 1: 日线数据（全量股票）
        DownloadStage(
            tables=["stock_daily"],
            symbols="all",
            start_date="2020-01-01",
            workers=4,
        ),
        # Stage 1b: 估值数据（PE/PB/市值，日频跟随股价变化）
        # 原在 BULK_PLAN，移到 DAILY 以确保每日更新
        DownloadStage(
            tables=["stock_valuation"],
            symbols="all",
            start_date="2020-01-01",
            workers=2,
        ),
        # Stage 1c: 基础指标数据（换手率/量比/流通股等 19 列）
        # compute_derived_columns.py 依赖此表补全 stock_valuation 和 stock_daily
        DownloadStage(
            tables=["daily_basic"],
            symbols="all",
            start_date="2020-01-01",
            workers=4,
        ),
        # Stage 1d: 复权因子（因子计算 + Qlib backtest corporate_action 依赖）
        DownloadStage(
            tables=["adj_factor"],
            symbols="all",
            start_date="2020-01-01",
            workers=4,
        ),
        # Stage 2: 指数数据（含成分股、权重、估值）
        DownloadStage(
            tables=[
                "index_daily",
                "index_spot",
                "index_valuation",
                "index_components",
                "index_weight",
            ],
            symbols="indices",
            start_date="2020-01-01",
            workers=2,
        ),
        # Stage 3: 基金净值（fund universe = fund_list ∪ etf_list）
        # 注：fund_portfolio 已移至 EVENT_PLAN，按季拉取
        DownloadStage(
            tables=["fund_nav"],
            symbols="fund_only",
            start_date=(datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d"),
            workers=2,
        ),
        # Stage 4b: ETF 行情（仅 etf_list 代码，纯场外基金无行情）
        DownloadStage(
            tables=["etf_hist"],
            symbols="etf_only",
            start_date=(datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d"),
            workers=2,
        ),
        # Stage 5: 北向资金聚合（north_money 不需 per-symbol，聚合数据）
        DownloadStage(
            tables=["north_money"],
            symbols=None,
            start_date=(datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d"),
            workers=1,
        ),
        # Stage 6: 个股资金流向 + 北向持仓（防御资金流因子依赖）
        DownloadStage(
            tables=["money_flow", "north_holdings"],
            symbols="all",
            start_date=(datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d"),
            workers=2,
        ),
    ],
)

# ===== Bulk 计划：大批量低频数据 =====

BULK_PLAN = DownloadPlan(
    name="bulk",
    description="批量数据：财务报告、估值、宏观数据、股东结构等",
    stages=[
        # Stage 1: 财务数据 + 行业分类
        DownloadStage(
            tables=[
                "financial_income",
                "financial_balance",
                "financial_cashflow",
                "dividend",
                "industry",
            ],
            symbols="all",
            start_date="2018-01-01",
            workers=2,
        ),
        # Stage 2: 宏观数据
        DownloadStage(
            tables=[
                "cpi_data",
                "ppi_data",
                "pmi_index",
                "gdp_data",
                "m2_supply",
                "foreign_trade",
                "social_financing",
                "shibor_rate",
                "gold_price",
                "crude_oil",
                "currency_exchange_rate",
                "macro_series",
            ],
            symbols=None,  # 无股票维度
            start_date="2018-01-01",
            workers=1,
        ),
        # Stage 3: 商品期货日线
        DownloadStage(
            tables=["commodity_futures_daily"],
            symbols="commodity_futures",
            start_date="2018-01-01",
            workers=2,
        ),
        # Stage 4: 股东结构
        DownloadStage(
            tables=["top10_float_shareholders", "top_shareholders"],
            symbols="all",
            start_date="2024-01-01",
            workers=2,
        ),
        # Stage 4b: 分析师一致预期 + 股东户数（adapter 已实现，此前未排入任何 sync 计划）
        DownloadStage(
            tables=["analyst_forecast", "shareholder"],
            symbols="all",
            start_date="2024-01-01",
            workers=2,
        ),
        # Stage 5: 股权变动相关
        DownloadStage(
            tables=[
                "equity_pledge",
                "restricted_release",
                "institution_holdings",
                "shareholder_changes",
            ],
            symbols="all",
            start_date="2024-01-01",
            workers=2,
        ),
        # Stage 6: 公司事件
        DownloadStage(
            tables=[
                "audit_opinion",
                "disclosure_date",
                "revenue_composition",
                "share_structure",
                "goodwill",
                "repurchase",
                "performance_forecast",
                "performance_express",
            ],
            symbols="all",
            start_date="2024-01-01",
            workers=2,
        ),
    ],
)

# ===== ALL 计划：全部数据 =====

ALL_PLAN = DownloadPlan(
    name="all",
    description="全部数据：daily + bulk",
    stages=DAILY_PLAN.stages + BULK_PLAN.stages,
    default_workers=4,
)

# ===== EVENT 计划：事件驱动数据（按需拉取）=====
# 默认不在 DAILY 同步中，使用场景：
#   analysis-v2 data sync event                       # 拉全部 event stage
#   analysis-v2 data sync event --table dragon_tiger  # 只拉某一类
#   analysis-v2 data sync event --date 2026-07-08     # 只拉单日
# 注：已有本地缓存继续可用；不要在因子流水线里假设这些表存在

EVENT_PLAN = DownloadPlan(
    name="event",
    description=(
        "事件驱动数据（按需拉取）：涨停跌停、集合竞价、龙虎榜、大宗交易、"
        "基金持仓、市场快照、行业每日、经济日历。"
        "每日同步全量较浪费，需要时单独运行。"
    ),
    stages=[
        # 涨停/跌停池 - 盘中实时意义大
        DownloadStage(
            tables=["limit_up_pool", "limit_down_pool"],
            symbols="all",
            start_date="2026-01-01",
            workers=1,
        ),
        # 涨跌停价格（无 factor runtime consumer，按需缓存）
        DownloadStage(
            tables=["stk_limit_price"],
            symbols="all",
            start_date="2025-01-01",
            workers=2,
        ),
        # 集合竞价 - 盘前数据
        DownloadStage(
            tables=["call_auction"],
            symbols="all",
            start_date="2026-04-01",
            workers=1,
        ),
        # 大宗交易
        DownloadStage(
            tables=["block_deal_summary", "block_trade"],
            symbols="all",
            start_date="2026-01-01",
            workers=1,
        ),
        # 基金持仓（季频更新）
        DownloadStage(
            tables=["fund_portfolio"],
            symbols="fund_only",
            start_date=(datetime.now(timezone.utc) - timedelta(days=60)).strftime(
                "%Y-%m-%d"
            ),
            workers=2,
        ),
        # 龙虎榜
        DownloadStage(
            tables=["dragon_tiger", "dragon_tiger_detail"],
            symbols="all",
            start_date="2026-01-01",
            workers=2,
        ),
        # 盘中快照（实时数据，按需）
        DownloadStage(
            tables=["market_spot"],
            symbols="all",
            start_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            workers=1,
        ),
        # 行业每日表现
        DownloadStage(
            tables=["industry_daily"],
            symbols="all",
            start_date="2024-01-01",
            workers=2,
        ),
        # 经济日历
        DownloadStage(
            tables=["eco_calendar"],
            symbols=None,
            start_date="2024-01-01",
            workers=1,
        ),
        # 新闻情绪聚合（股票级，每日积累；替代旧 cron_news_sentiment_daily.py）
        DownloadStage(
            tables=["news_sentiment"],
            symbols="all",
            start_date=(datetime.now(timezone.utc) - timedelta(days=30)).strftime(
                "%Y-%m-%d"
            ),
            workers=2,
        ),
        # 分析师一致预期快照（每日积累；替代旧 cron_consensus_snapshot_daily.py）
        DownloadStage(
            tables=["consensus_snapshot"],
            symbols="all",
            start_date=(datetime.now(timezone.utc) - timedelta(days=30)).strftime(
                "%Y-%m-%d"
            ),
            workers=2,
        ),
    ],
    default_workers=1,
)


CONCEPTS_PLAN = DownloadPlan(
    name="concepts",
    description="概念板块列表及成分股数据",
    stages=[
        DownloadStage(
            tables=["concept_list"],
            symbols=None,
            start_date=datetime.now().strftime("%Y-%m-%d"),
            workers=1,
        ),
    ],
    default_workers=1,
)

# ===== FUNDS 计划：基金/ETF/LOF 元数据（季频更新，按需同步）=====

FUNDS_PLAN = DownloadPlan(
    name="funds",
    description="基金、ETF、LOF 元数据（季频更新，按需同步）",
    stages=[
        DownloadStage(
            tables=["fund_list", "etf_list", "lof_list"],
            symbols=None,  # handler 内部忽略 symbols
            workers=1,
        ),
    ],
    default_workers=1,
)

# ===== NEWS 计划：新闻情感聚合（板块级 + 概念级，按需同步）=====
# 每日同步全量收益极低 — 这 2 张表是聚合值而非事件快照，
# 延迟 1-7 天对 backtest 是降级但不影响因子计算；
# 需要时手动跑 analysis-v2 data sync news 即可。

NEWS_PLAN = DownloadPlan(
    name="news",
    description="新闻情感聚合（板块级+概念级，按需同步）",
    stages=[
        DownloadStage(
            tables=["industry_news_sentiment", "concept_sentiment"],
            symbols=None,
            start_date=(datetime.now(timezone.utc) - timedelta(days=2)).strftime(
                "%Y-%m-%d"
            ),
            workers=1,
        ),
    ],
    default_workers=1,
)


# ===== STATIC 计划：静态数据（一次性下载，几乎不变）=====

STATIC_PLAN = DownloadPlan(
    name="static",
    description="静态数据（一次性下载，几乎不变）：股票信息、交易日历、国债收益率、概念成分",
    stages=[
        DownloadStage(
            tables=["stock_info", "trading_calendar", "bond_yield", "concept_member"],
            symbols=None,
            workers=1,
        ),
    ],
    default_workers=1,
)


# ===== 计划注册表 =====

PLANS: dict[str, DownloadPlan] = {
    "daily": DAILY_PLAN,
    "bulk": BULK_PLAN,
    "event": EVENT_PLAN,
    "funds": FUNDS_PLAN,
    "news": NEWS_PLAN,
    "all": ALL_PLAN,  # = daily + bulk，不含 event
    "concepts": CONCEPTS_PLAN,
    "static": STATIC_PLAN,
}

# Alias: 有的脚本/历史参数还在用 "ondemand"
PLANS["ondemand"] = EVENT_PLAN


def get_plan(name: str) -> DownloadPlan | None:
    """获取指定名称的下载计划"""
    return PLANS.get(name)


def list_plans() -> dict[str, str]:
    """列出所有可用计划及描述"""
    return {name: plan.description for name, plan in PLANS.items()}


def preview_plan(plan: DownloadPlan, today: str | None = None) -> str:
    """预览下载计划（用于 --dry-run）"""
    if today is None:
        today = datetime.now().strftime("%Y-%m-%d")

    lines = [
        f"=== Download Plan: {plan.name} ===",
        f"Description: {plan.description}",
        "",
    ]

    total_tables = 0
    for i, stage in enumerate(plan.stages, 1):
        total_tables += len(stage.tables)
        syms = stage.symbols or "N/A"
        if isinstance(syms, list):
            syms = f"{len(syms)} symbols"

        lines.append(f"Stage {i}/{len(plan.stages)}:")
        lines.append(f"  Tables: {stage.tables}")
        lines.append(f"  Symbols: {syms}")
        lines.append(f"  Dates: {stage.start_date} ~ {stage.end_date or today}")
        lines.append(f"  Workers: {stage.workers}")
        lines.append("")

    lines.append(f"Total: {len(plan.stages)} stages, {total_tables} tables")
    return "\n".join(lines)
