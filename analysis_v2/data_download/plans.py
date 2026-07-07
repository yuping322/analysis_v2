"""数据下载计划定义

将数据按业务特征分为两类：
- daily: 每日变化的数据（行情、指数、ETF净值等）
- bulk: 大批量低频数据（财务报告、宏观数据等）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any


@dataclass
class DownloadStage:
    """单个下载阶段配置"""

    tables: list[str]
    symbols: str = "all"  # "all", "indices", "etf_only", 或股票列表
    start_date: str = "2020-01-01"
    end_date: str | None = None  # 默认今天
    workers: int = 2
    force: bool = True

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
        # Stage 3: 全量基金列表（一次性，handler 忽略 symbols）
        DownloadStage(
            tables=["fund_list", "etf_list", "lof_list"],
            symbols="all",
            start_date=datetime.now().strftime("%Y-%m-%d"),
            workers=1,
        ),
        # Stage 4: 基金净值/持仓（fund universe = fund_list ∪ etf_list）
        DownloadStage(
            tables=["fund_nav", "fund_portfolio"],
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
        # Stage 5: 限售股解冻（大宗交易）
        DownloadStage(
            tables=["block_deal_summary"],
            symbols="all",
            start_date="2026-01-01",
            workers=1,
        ),
        # Stage 6: 涨跌停池
        DownloadStage(
            tables=["limit_up_pool", "limit_down_pool"],
            symbols="all",
            start_date="2026-01-01",
            workers=1,
        ),
        # Stage 7: 集合竞价
        DownloadStage(
            tables=["call_auction"],
            symbols="all",
            start_date="2026-04-01",
            workers=1,
        ),
        # Stage 8: 新闻情感聚合 (板块+概念)
        DownloadStage(
            tables=["industry_news_sentiment", "concept_sentiment"],
            symbols=None,
            start_date="2026-01-01",
            workers=1,
            force=True,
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
                "stock_valuation",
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


# ===== 计划注册表 =====

PLANS: dict[str, DownloadPlan] = {
    "daily": DAILY_PLAN,
    "bulk": BULK_PLAN,
    "all": ALL_PLAN,
    "concepts": CONCEPTS_PLAN,
}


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
