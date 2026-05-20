"""财务/估值类因子迁移到 ``Factor.inputs + evaluate`` — 字段与 backlog 索引。

以下为 **立方体列名**约定（合并后前缀见
``factor_batch.data_cube._merge_financial_tables``）。

- balance 字段：无前缀（如 ``total_assets``）。
- income 字段： ``income_``（如 ``income_net_profit``）。
- cashflow 字段： ``cf_``（如 ``cf_n_cashflow_act``）。

``Factor.inputs`` 第二元必须使用 **合并后的列名**；第三元季报/年报与
``SUBKEY_FINANCIAL_QUARTERLY`` / ``SUBKEY_FINANCIAL_ANNUAL`` 对齐。

``financials.py`` 中一批 TTM 因子已迁至 ``financial_cube_bases`` +
``financial_panel_utils``（单列 / 双列 / 三列回退 + 营业外净额特例）；未完成
迁移的类目可在此 backlog 追加 ``(canonical_name, cube_column, period)`` 供 codegen
或逐项手工对齐。
"""

from __future__ import annotations

FINANCIAL_FACTOR_CUBE_BACKLOG: list[tuple[str, str, str]] = []

# 已与 ``style_value`` 迁移对齐。
VALUATION_CUBE_FIELDS: tuple[str, ...] = (
    "market_cap",
    "circulating_market_cap",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
)

__all__ = ["FINANCIAL_FACTOR_CUBE_BACKLOG", "VALUATION_CUBE_FIELDS"]
