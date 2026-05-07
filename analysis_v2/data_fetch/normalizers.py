"""数据标准化管道 — 将 adapter 返回的 DataFrame 转为存储格式

用法:
    normalizer = DataNormalizer()
    df = normalizer.normalize(table_name, raw_df, context={"symbol": "000001"})
"""

from __future__ import annotations

import logging

import pandas as pd

from .schemas import get_table_schema

logger = logging.getLogger(__name__)


class DataNormalizer:
    """标准化从 adapter 获取的数据，匹配目标表 schema。"""

    @staticmethod
    def normalize(
        table_name: str,
        df: pd.DataFrame,
        context: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """将 DataFrame 标准化为存储格式。

        Args:
            table_name: 目标表名
            df: 原始 DataFrame（来自 adapter）
            context: 补充的上下文信息 {"symbol": ..., "date": ..., "index_code": ...}

        Returns:
            标准化后的 DataFrame，列和类型匹配目标 schema
        """
        if df is None or df.empty:
            return pd.DataFrame()

        schema_def = get_table_schema(table_name)
        if schema_def is None:
            raise ValueError(f"Unknown table: {table_name}")

        context = context or {}
        result = df.copy()

        # 1. DatetimeIndex → date 列
        if isinstance(result.index, pd.DatetimeIndex):
            if result.index.name and result.index.name in result.columns:
                result = result.drop(columns=[result.index.name])
            result = result.reset_index()
            if "date" in result.columns:
                result["date"] = result["date"].dt.date

        # 1a. 中文列名 → 英文列名映射（东方财富等API返回中文列名）
        _CHINESE_COL_MAP = {
            "股票代码": "symbol", "代码": "symbol", "SECURITY_CODE": "symbol",
            "股票简称": "name", "名称": "name", "股票名称": "name",
            "最新公告日期": "announce_date", "公告日期": "announce_date",
            "解禁时间": "release_date", "解禁前一交易日收盘价": "release_price",
            "实际解禁数量": "release_shares",  # 优先实际解禁数量
            "解禁数量": "release_shares",
            "实际解禁市值": "release_market_value",
            "占解禁前流通市值比例": "release_ratio",
            "限售股类型": "share_type",
            "计划回购数量区间-下限": "repurchase_shares_low",
            "计划回购数量区间-上限": "repurchase_shares_high",
            "计划回购金额区间-下限": "repurchase_amount_low",
            "计划回购金额区间-上限": "repurchase_amount_high",
            "已回购股份数量": "repurchase_shares",
            "已回购金额": "repurchase_amount",
            "已回购股份价格区间-下限": "price_low",
            "已回购股份价格区间-上限": "price_high",
            "计划回购价格区间": "price_range",
            "实施进度": "status",
            "接待机构数量": "org_count",
            "接待方式": "meet_type",
            "接待人员": "staff",
            "接待地点": "location",
            "接待日期": "date",
            "股票价格": "price",
            "最新价": "price",
        }
        # deduplicate: if multiple sources map to same target, keep first
        _rename = {}
        _seen_targets = set()
        for k, v in _CHINESE_COL_MAP.items():
            if k in result.columns and v not in _seen_targets:
                _rename[k] = v
                _seen_targets.add(v)
        result = result.rename(columns=_rename)

        # 1b. 日期列自动重命名（adapter可能返回date但schema用其他名字）
        date_aliases = {"report_date": "report_date", "announce_date": "announce_date", "release_date": "release_date"}
        for target_col, _ in date_aliases.items():
            if target_col in schema_def.schema and "date" in result.columns and target_col not in result.columns:
                result = result.rename(columns={"date": target_col})
                break

        # 2. 从上下文补全缺失的 PK 列
        for pk_col in schema_def.primary_key:
            if pk_col not in result.columns and pk_col in context:
                result[pk_col] = context[pk_col]

        # 2b. 财务数据：报告类型映射（类型 → report_type）
        if table_name.startswith("financial_") and "类型" in result.columns and "report_type" not in result.columns:
            result["report_type"] = result["类型"].map({
                "合并期末": "quarterly",
                "合并期初": "quarterly",
                "合并本期": "quarterly",
                "母公司期末": "annual",
                "母公司期初": "annual",
                "母公司本期": "annual",
            }).fillna("quarterly")

        # 3. 补全缺失的其它列（用 pd.NA 填充）
        for col in schema_def.schema:
            if col not in result.columns:
                result[col] = pd.NA

        # 4. 只保留 schema 中定义的列
        valid_cols = list(schema_def.schema.keys())
        result = result[[c for c in valid_cols if c in result.columns]]

        # 5. 日期列类型转换
        for col in result.columns:
            target = schema_def.schema[col]
            if target in ("date", "timestamp", "datetime"):
                try:
                    result[col] = pd.to_datetime(result[col], errors="coerce")
                except Exception:
                    pass
            elif target in ("float64", "float32"):
                result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
            elif target in ("int64", "int32"):
                result[col] = pd.to_numeric(result[col], errors="coerce").astype("Int64")
            elif target == "bool":
                result[col] = result[col].astype(bool)
            elif target == "string":
                # 先保留原始 NA 再转换为字符串，避免把 NA 变成 "nan"
                result[col] = result[col].where(result[col].notna(), pd.NA).astype("string")

        # 6. 去重
        pk_cols = [c for c in schema_def.primary_key if c in result.columns]
        if pk_cols:
            result = result.drop_duplicates(subset=pk_cols, keep="last")

        return result.reset_index(drop=True)
