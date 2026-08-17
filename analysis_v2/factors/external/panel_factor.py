from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.factors.base import FactorBase
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

logger = logging.getLogger(__name__)


class PanelExpressionFactor(FactorBase):
    """跨股票 panel 表达式因子 — 正确支持 rank/zscore 等截面算子。

    使用 evaluate_panel_expression() 计算，panel 模式下：
      - ts_mean/ts_std 等时序算子按 symbol 分组（时间序列语义）
      - rank/zscore/indneutralize 等截面算子按 date 分组（截面语义）
    """

    name: str = ""
    category: str = "expression"
    cross_sectional: bool = True
    phase: int = 2
    description: str = ""

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        detail: str = "",
    ):
        self.name = name
        self.expression = expression
        self.description = description
        self.category = category
        self.detail = detail or ""

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()

        if end_date:
            end_ts = pd.Timestamp(end_date)
        else:
            end_ts = pd.Timestamp.now()

        count = kwargs.get("count", 600)
        start_ts = (
            pd.Timestamp(start_date)
            if start_date
            else end_ts - pd.Timedelta(days=count)
        )

        raw_panels: dict[str, list[pd.Series]] = {}
        all_dates: set[pd.Timestamp] = set()

        for sym in symbols:
            df = ds.get_stock_daily(sym, end_date=end_date, count=count)
            if df is None or df.empty:
                continue
            if "date" in df.columns:
                df = df.set_index("date")
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            close_prices = df["close"]
            if close_prices.empty:
                continue

            for col in df.columns:
                if col not in raw_panels:
                    raw_panels[col] = []
                s = df[col].rename(sym)
                raw_panels[col].append(s)
                all_dates.update(df.index.tolist())

        if not raw_panels:
            return pd.DataFrame()

        sorted_dates = sorted(all_dates)
        multi_index = pd.MultiIndex.from_product(
            [sorted_dates, symbols], names=["date", "symbol"]
        )

        panel_dict: dict[str, pd.DataFrame] = {}
        for col_name, series_list in raw_panels.items():
            col_df = pd.concat(series_list, axis=1)
            col_df = col_df.reindex(index=sorted_dates, columns=symbols)
            panel_dict[col_name] = col_df

        panel = pd.concat(panel_dict.values(), axis=1, keys=panel_dict.keys())
        if isinstance(panel.columns, pd.MultiIndex):
            panel.columns = panel.columns.droplevel(1)

        try:
            result_series = evaluate_panel_expression(self.expression, panel)
        except Exception as e:
            logger.error("PanelExpressionFactor '%s' eval failed: %s", self.name, e)
            return pd.DataFrame()

        if isinstance(result_series, pd.Series) and isinstance(
            result_series.index, pd.MultiIndex
        ):
            result_df = result_series.unstack(level="symbol")
        elif isinstance(result_series, pd.DataFrame):
            result_df = result_series
        else:
            logger.warning(
                "PanelExpressionFactor '%s' unexpected result type", self.name
            )
            return pd.DataFrame()

        if start_date:
            result_df = result_df.loc[result_df.index >= pd.Timestamp(start_date)]

        return result_df
