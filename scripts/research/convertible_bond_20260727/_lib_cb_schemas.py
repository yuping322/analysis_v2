"""可转债 Alpha 研究 — 表 schema + 注册入口。

为 4 张新表（CONVERT_BOND_UNIVERSE / DAILY / TERMS / DERIVED）提供
schema 定义，并在 TABLES 注册表中注册，确保 analysis_v2 写盘链路
（StoreManager.upsert_write + QualityGate）能识别这些表。
"""

from __future__ import annotations

from analysis_v2.core.schemas.base import CacheTable, TABLES

# ── CONVERT_BOND_UNIVERSE ─────────────────────────────────────────
CONVERT_BOND_UNIVERSE = CacheTable(
    name="convert_bond_universe",
    partition_by="list_date",
    ttl_hours=720,
    schema={
        "ts_code": "string",
        "bond_name": "string",
        "stock_code": "string",
        "list_date": "date",
        "delist_date": "date",
        "conv_price": "float64",
        "issue_size": "float64",
        "maturity_date": "date",
        "rating": "string",
        "_source": "string",
    },
    primary_key=["ts_code"],
    storage_layer="meta",
    frequency="none",
    provider_method="get_convert_bond_basic",
    custom_storage=True,
)

# ── CONVERT_BOND_DAILY ────────────────────────────────────────────
CONVERT_BOND_DAILY = CacheTable(
    name="convert_bond_daily",
    partition_by="trade_date",
    ttl_hours=720,
    schema={
        "ts_code": "string",
        "trade_date": "date",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "pre_close": "float64",
        "volume": "float64",
        "amount": "float64",
        "change_pct": "float64",
        "conv_price_pit": "float64",
        "remain_size": "float64",
        "_source": "string",
    },
    primary_key=["ts_code", "trade_date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_convert_bond_daily",
    universe="cbond",
)

# ── CONVERT_BOND_TERMS ────────────────────────────────────────────
CONVERT_BOND_TERMS = CacheTable(
    name="convert_bond_terms",
    partition_by="ann_date",
    ttl_hours=720,
    schema={
        "ts_code": "string",
        "ann_date": "date",
        "event_type": "string",
        "trigger_price": "float64",
        "effective_date": "date",
        "_source": "string",
    },
    primary_key=["ts_code", "ann_date", "event_type"],
    storage_layer="meta",
    frequency="none",
    provider_method="get_convert_bond_terms",
    custom_storage=True,
)

# ── CONVERT_BOND_DERIVED ──────────────────────────────────────────
CONVERT_BOND_DERIVED = CacheTable(
    name="convert_bond_derived",
    partition_by="trade_date",
    ttl_hours=720,
    schema={
        "ts_code": "string",
        "trade_date": "date",
        "premium_rate": "float64",
        "double_low": "float64",
        "ytm": "float64",
        "delta_proxy": "float64",
        "_source": "string",
    },
    primary_key=["ts_code", "trade_date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_convert_bond_derived",
    universe="cbond",
)

# ── 注册（幂等） ───────────────────────────────────────────────────
for _tbl in (
    CONVERT_BOND_UNIVERSE,
    CONVERT_BOND_DAILY,
    CONVERT_BOND_TERMS,
    CONVERT_BOND_DERIVED,
):
    if _tbl.name not in TABLES._tables:
        TABLES.register(_tbl)

__all__ = [
    "CONVERT_BOND_UNIVERSE",
    "CONVERT_BOND_DAILY",
    "CONVERT_BOND_TERMS",
    "CONVERT_BOND_DERIVED",
]
