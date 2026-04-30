"""
因子查询结果封装

提供多种输出格式和便捷的访问方法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd


@dataclass
class FactorResult:
    """
    因子查询结果封装

    Attributes:
        data: 因子数据，key 为因子名，value 为 DataFrame(index=日期, columns=证券)
        securities: 证券列表
        factors: 因子列表
        factor_names: 因子列表（factors 的别名，用于向后兼容）
        dates: 日期列表
        metadata: 元数据（计算耗时、缓存命中率等）
    """

    data: dict[str, pd.DataFrame] = field(default_factory=dict)
    securities: list[str] = field(default_factory=list)
    factors: Optional[list[str]] = None
    dates: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    factor_names: Optional[list[str]] = None

    def __post_init__(self):
        # Convert dict-of-dict data to dict-of-DataFrame
        converted = {}
        for factor_name, factor_data in self.data.items():
            if isinstance(factor_data, pd.DataFrame):
                converted[factor_name] = factor_data
            elif isinstance(factor_data, dict):
                converted[factor_name] = pd.DataFrame(factor_data)
            else:
                converted[factor_name] = factor_data
        self.data = converted

        if self.factor_names is not None:
            self.factors = self.factor_names
        if self.factors is None:
            self.factors = list(self.data.keys()) if self.data else []

    def get(self, factor: str) -> pd.DataFrame:
        """
        获取单个因子数据

        Args:
            factor: 因子名称

        Returns:
            DataFrame(index=日期, columns=证券)

        Raises:
            KeyError: 因子不存在
        """
        if factor not in self.data:
            raise KeyError(f"Factor '{factor}' not found in result")
        return self.data[factor]

    def to_dict(self) -> dict[str, pd.DataFrame]:
        """
        返回字典格式（因子名 -> DataFrame）

        Returns:
            {因子名: DataFrame(index=日期, columns=证券)}
        """
        return self.data.copy()

    def to_wide(self) -> pd.DataFrame:
        """
        返回宽表格式

        Returns:
            DataFrame，index=日期，columns=(证券, 因子) 多级索引

        示例:
                         000001.XSHE           000002.XSHE
                         pe_ratio  rsi_14     pe_ratio  rsi_14
            2024-01-01   10.5      55.2       8.3       48.1
            2024-01-02   10.8      56.1       8.5       49.0
        """
        frames = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is not None and not df.empty:
                df = df.copy()
                df.columns = pd.MultiIndex.from_product(
                    [[factor], df.columns], names=["factor", "security"]
                )
                frames.append(df)

        if not frames:
            return pd.DataFrame()

        result = pd.concat(frames, axis=1)
        result.index.name = "date"
        return result

    def to_long(self) -> pd.DataFrame:
        """
        返回长表格式

        Returns:
            DataFrame，列: date, security, factor, value

        示例:
            date        security    factor      value
            2024-01-01  000001.XSHE pe_ratio    10.5
            2024-01-01  000001.XSHE rsi_14      55.2
            2024-01-02  000001.XSHE pe_ratio    10.8
        """
        frames = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is None or df.empty:
                continue
            stacked = df.stack()
            stacked.name = "value"
            long = stacked.reset_index()
            long.columns = ["date", "security", "value"]
            long["factor"] = factor
            frames.append(long)

        if not frames:
            return pd.DataFrame(columns=["date", "security", "factor", "value"])

        result = pd.concat(frames, ignore_index=True)
        result = result[["date", "security", "factor", "value"]]
        if not result.empty:
            result["date"] = pd.to_datetime(result["date"])
        return result

    def to_panel(self) -> pd.DataFrame:
        """
        返回面板数据格式（因子 x 日期 x 证券的扁平化）

        Returns:
            DataFrame，index=(date, security) MultiIndex，columns=因子名
        """
        records = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is None or df.empty:
                continue
            for date in df.index:
                for security in df.columns:
                    records.append(
                        {
                            "date": date,
                            "security": security,
                            factor: df.loc[date, security],
                        }
                    )

        if not records:
            return pd.DataFrame()

        result = pd.DataFrame(records)
        if not result.empty:
            result["date"] = pd.to_datetime(result["date"])
            result = result.set_index(["date", "security"])
        return result

    def summary(self) -> pd.DataFrame:
        """
        因子数据摘要统计

        Returns:
            DataFrame，每行一个因子，包含统计信息
        """
        stats = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is None or df.empty:
                continue

            values = df.values.flatten()
            series = pd.Series(values)

            stats.append(
                {
                    "factor": factor,
                    "count": int(series.notna().sum()),
                    "mean": float(series.mean()) if series.notna().any() else None,
                    "std": float(series.std()) if series.notna().any() else None,
                    "min": float(series.min()) if series.notna().any() else None,
                    "max": float(series.max()) if series.notna().any() else None,
                    "null_count": int(series.isna().sum()),
                    "null_pct": float(series.isna().mean()),
                }
            )

        if not stats:
            return pd.DataFrame()

        result = pd.DataFrame(stats)
        return result

    def __repr__(self) -> str:
        return (
            f"FactorResult("
            f"factors={len(self.factors)}, "
            f"securities={len(self.securities)}, "
            f"dates={len(self.dates)})"
        )
