"""
因子查询结果封装

提供多种输出格式和便捷的访问方法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import pandas as pd


@dataclass
class FactorResult:
    """
    因子查询结果封装

    Attributes:
        data: 因子数据，key 为因子名，value 为 DataFrame(index=日期, columns=证券)
        securities: 证券列表
        factors: 因子列表
        dates: 日期列表
        metadata: 元数据（计算耗时、缓存命中率等）
    """

    data: Dict[str, pd.DataFrame]
    securities: List[str]
    factors: List[str]
    dates: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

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

    def to_dict(self) -> Dict[str, pd.DataFrame]:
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
        records = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is None or df.empty:
                continue
            for date in df.index:
                for security in df.columns:
                    value = df.loc[date, security]
                    records.append({
                        "date": date,
                        "security": security,
                        "factor": factor,
                        "value": value,
                    })

        result = pd.DataFrame(records)
        if not result.empty:
            result["date"] = pd.to_datetime(result["date"])
        return result

    def to_panel(self) -> pd.DataFrame:
        """
        返回面板数据格式（因子 x 日期 x 证券的扁平化）

        Returns:
            DataFrame，index=(日期, 证券)，columns=因子

        示例:
                                pe_ratio  rsi_14  ma_5
            2024-01-01 000001.XSHE  10.5     55.2    10.1
                       000002.XSHE  8.3      48.1    9.8
            2024-01-02 000001.XSHE  10.8     56.1    10.3
        """
        frames = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is not None and not df.empty:
                df = df.copy()
                df = df.stack()
                df.name = factor
                frames.append(df)

        if not frames:
            return pd.DataFrame()

        result = pd.concat(frames, axis=1)
        result.index.names = ["date", "security"]
        return result

    def summary(self) -> pd.DataFrame:
        """
        因子数据摘要统计

        Returns:
            DataFrame，每行为一个因子，列包括:
            count, mean, std, min, 25%, 50%, 75%, max, null_count, null_pct
        """
        records = []
        for factor in self.factors:
            df = self.data.get(factor)
            if df is None or df.empty:
                continue

            values = df.values.flatten()
            series = pd.Series(values)

            records.append({
                "factor": factor,
                "count": series.notna().sum(),
                "mean": series.mean(),
                "std": series.std(),
                "min": series.min(),
                "25%": series.quantile(0.25),
                "50%": series.median(),
                "75%": series.quantile(0.75),
                "max": series.max(),
                "null_count": series.isna().sum(),
                "null_pct": series.isna().mean(),
            })

        return pd.DataFrame(records)

    def __repr__(self) -> str:
        return (
            f"FactorResult("
            f"factors={len(self.factors)}, "
            f"securities={len(self.securities)}, "
            f"dates={len(self.dates)})"
        )
