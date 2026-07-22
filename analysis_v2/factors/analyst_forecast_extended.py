"""分析师一致预期扩展因子 — 分歧度 / 覆盖度

`analysis_v2/data/akshare_adapter.py::get_analyst_forecast` 已通过
`ak.stock_profit_forecast_ths` 落地真实数据，返回列含 year/num_analysts/
eps_min/eps_mean/eps_max/industry_avg_eps；但此前只有 `analyst.py`/
`commercial/analyst_forecast_factors.py` 消费了 eps_mean，num_analysts/
eps_min/eps_max 完全未被任何因子使用。本模块补齐这两项。

因子:
    - analyst_eps_dispersion: 分析师EPS预测分歧度 = (eps_max-eps_min)/|eps_mean|
    - analyst_coverage_count: 覆盖分析师机构数（num_analysts）
"""

from __future__ import annotations

import pandas as pd

from .base import FactorBase, FactorRegistry


def _current_year_row(df: pd.DataFrame, end_date: str | None) -> pd.Series | None:
    """从 get_analyst_forecast 返回的多年度预测行中取当年度那一行。"""
    if "year" not in df.columns:
        return None
    ref = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
    row = df[df["year"] == ref.year]
    if row.empty:
        return None
    return row.iloc[0]


@FactorRegistry.register(
    "analyst_eps_dispersion",
    aliases=["ANALYST_EPS_DISPERSION", "分析师预测分歧度", "预期分歧度EPS"],
)
class AnalystEpsDispersionFactor(FactorBase):
    """分析师EPS预测分歧度 = (最高预测-最低预测)/|均值|。"""

    name = "analyst_eps_dispersion"
    category = "sentiment"
    description = "分析师EPS预测分歧度 = (eps_max-eps_min)/|eps_mean|，越高分歧越大"
    detail = (
        "数据来源：get_analyst_forecast(symbol) → eps_min/eps_mean/eps_max"
        "（东方财富/同花顺一致预期，按预测年度分组，取当年度行）\n"
        "构造/计算方法：Dispersion = (eps_max - eps_min) / |eps_mean|\n"
        "经济含义：分析师预测分歧越大，市场对该股基本面的不确定性越高，"
        "通常与更高的信息不对称/波动率相关\n"
        "缺失处理：当年度预测行不存在或eps_mean接近0时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        row = _current_year_row(df, end_date)
        if row is None:
            return pd.Series(dtype=float)
        for col in ("eps_min", "eps_mean", "eps_max"):
            if col not in row.index:
                return pd.Series(dtype=float)
        eps_mean = row["eps_mean"]
        if pd.isna(eps_mean) or abs(eps_mean) < 1e-6:
            return pd.Series(dtype=float)
        dispersion = (row["eps_max"] - row["eps_min"]) / abs(eps_mean)
        ref_date = (
            pd.Timestamp(end_date).normalize()
            if end_date
            else pd.Timestamp.now().normalize()
        )
        return pd.Series([dispersion], index=[ref_date])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register(
    "analyst_coverage_count",
    aliases=["ANALYST_COVERAGE_COUNT", "分析师覆盖数", "覆盖机构数"],
)
class AnalystCoverageCountFactor(FactorBase):
    """分析师覆盖机构数（num_analysts）。"""

    name = "analyst_coverage_count"
    category = "sentiment"
    description = "分析师覆盖机构数（当年度一致预期参与机构数）"
    detail = (
        "数据来源：get_analyst_forecast(symbol) → num_analysts（当年度行）\n"
        "构造/计算方法：直接取当年度预测行的 num_analysts\n"
        "经济含义：覆盖机构数越多，信息透明度越高、市场关注度越高，"
        "覆盖度突然上升/下降本身也是关注度变化的信号\n"
        "缺失处理：当年度预测行不存在时返回NaN"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_analyst_forecast(symbol, end_date=end_date)
        if df is None or df.empty or "num_analysts" not in df.columns:
            return pd.Series(dtype=float)
        row = _current_year_row(df, end_date)
        if row is None or pd.isna(row["num_analysts"]):
            return pd.Series(dtype=float)
        ref_date = (
            pd.Timestamp(end_date).normalize()
            if end_date
            else pd.Timestamp.now().normalize()
        )
        return pd.Series([float(row["num_analysts"])], index=[ref_date])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        series_list = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if s is not None and not s.empty:
                series_list.append(s.rename(sym))
        if not series_list:
            return pd.DataFrame()
        result = pd.concat(series_list, axis=1, sort=False)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result
