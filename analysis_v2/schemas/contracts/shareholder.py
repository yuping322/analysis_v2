"""ShareholderMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from analysis_v2.schemas.base import OperationDef, SyncSpec, TableDef

if TYPE_CHECKING:
    import pandas as pd


def _fill_shareholder_change(df: pd.DataFrame) -> pd.DataFrame:
    """补算缺失的 num_shareholders_change / num_shareholders_change_pct
    （不覆盖已有值）。Tushare pro.stk_holdernumber() 只给 holder_num（股东
    人数），环比变化按 symbol 分组、按 report_date 排序后对
    num_shareholders 做逐期 diff/pct_change 补算。data_v2 专用
    （TableDef.transform），延迟 import pandas 保持 schemas 包零依赖。
    """
    if df.empty or "num_shareholders" not in df.columns:
        return df
    df = df.sort_values(["symbol", "report_date"]).copy()
    grp = df.groupby("symbol")["num_shareholders"]
    if "num_shareholders_change" in df.columns:
        missing = df["num_shareholders_change"].isna()
        df.loc[missing, "num_shareholders_change"] = grp.diff()[missing]
    if "num_shareholders_change_pct" in df.columns:
        missing = df["num_shareholders_change_pct"].isna()
        df.loc[missing, "num_shareholders_change_pct"] = grp.pct_change()[missing]
    return df


def _fill_shareholder_rank(df: pd.DataFrame) -> pd.DataFrame:
    """补算缺失的 rank（不覆盖已有值）：按 symbol+report_date 分组，按
    holding_ratio 降序排名——Tushare top10_holders()/top10_floatholders()
    只按返回顺序排列，不直接给名次列。data_v2 专用（TableDef.transform）。
    """
    if df.empty or "holding_ratio" not in df.columns or "rank" not in df.columns:
        return df
    df = df.copy()
    missing = df["rank"].isna()
    if missing.any():
        computed = (
            df.groupby(["symbol", "report_date"])["holding_ratio"]
            .rank(method="first", ascending=False)
            .astype("Int64")
        )
        df.loc[missing, "rank"] = computed[missing]
    return df


TABLES = [
    TableDef(
        name="institution_holdings",
        schema={
            "symbol": "string",
            "report_date": "date",
            "institution_code": "string",
            "institution_name": "string",
            "holding_shares": "float64",
            "holding_ratio": "float64",
            "change": "float64",
            "_source": "string",
        },
        primary_key=["symbol", "report_date", "institution_code"],
        partition_by="report_date",
        sync=(
            SyncSpec(
                plan="bulk", stage=6, symbols="all", start="2024-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=2160,
        storage_layer="quarterly",
        frequency="quarterly",
        priority="P2",
    ),
    TableDef(
        name="shareholder",
        schema={
            "symbol": "string",
            "report_date": "date",
            "num_shareholders": "float64",
            "num_shareholders_change": "float64",
            "num_shareholders_change_pct": "float64",
            "_source": "string",
        },
        primary_key=["symbol", "report_date"],
        partition_by="report_date",
        sync=(
            SyncSpec(
                plan="bulk", stage=5, symbols="all", start="2024-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=2160,
        storage_layer="quarterly",
        frequency="quarterly",
        priority="P2",
        concurrent_fetch=True,
        session_cache_enabled=True,
        merge_enabled=True,
        flatten_enabled=True,
        flatten_fields=[
            "num_shareholders",
            "num_shareholders_change",
            "num_shareholders_change_pct",
        ],
        provider_method="get_shareholder_data",
        transform=_fill_shareholder_change,
    ),
    TableDef(
        name="shareholder_changes",
        schema={
            "symbol": "string",
            "announce_date": "date",
            "shareholder": "string",
            "change_shares": "float64",
            "change_ratio": "float64",
            "change_reason": "string",
            "after_shares": "float64",
            "_source": "string",
        },
        primary_key=["symbol", "announce_date", "shareholder"],
        partition_by="announce_date",
        sync=(
            SyncSpec(
                plan="bulk", stage=6, symbols="all", start="2024-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=720,
        storage_layer="event",
        priority="P2",
    ),
    TableDef(
        name="top10_float_shareholders",
        schema={
            "symbol": "string",
            "report_date": "date",
            "rank": "int64",
            "shareholder_name": "string",
            "holding_shares": "float64",
            "holding_ratio": "float64",
            "change": "float64",
        },
        primary_key=["symbol", "report_date", "rank"],
        partition_by="report_date",
        sync=(
            SyncSpec(
                plan="bulk", stage=4, symbols="all", start="2024-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=2160,
        storage_layer="quarterly",
        frequency="quarterly",
        priority="P2",
        transform=_fill_shareholder_rank,
    ),
    TableDef(
        name="top_shareholders",
        schema={
            "symbol": "string",
            "report_date": "date",
            "rank": "int64",
            "shareholder_name": "string",
            "holding_shares": "float64",
            "holding_ratio": "float64",
            "change": "float64",
            "shareholder_type": "string",
            "_source": "string",
        },
        primary_key=["symbol", "report_date", "rank"],
        partition_by="report_date",
        sync=(
            SyncSpec(
                plan="bulk", stage=4, symbols="all", start="2024-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=2160,
        storage_layer="quarterly",
        frequency="quarterly",
        priority="P2",
        transform=_fill_shareholder_rank,
    ),
]

OPERATIONS = [
    OperationDef(
        method="get_management_holdings",
        route_category="auxiliary",
        skip_cache=False,
    ),
]
