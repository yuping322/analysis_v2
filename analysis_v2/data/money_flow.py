"""资金流向加载器 — 统一入口，不做缓存

已有 adapter 方法（在 data/__init__.py 暴露）:
    get_money_flow(symbol, start, end)      — 个股
    get_north_money(start, end)             — 北向
    get_sector_fund_flow(type, indicator)   — 板块（akshare_adapter 新增）

MoneyFlowLoader 做三件事:
    1. 统一入口（不走 adapter 签名差异）
    2. 单位归一化（万元 → 元）
    3. 提供 stock_flow_panel() 多股面板
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data.router import AutoDataSource


class MoneyFlowLoader:
    def __init__(self, data_source=None):
        self._ds = data_source or AutoDataSource()

    def stock_flow(
        self, symbol: str, start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        """个股资金流向，统一单位为元"""
        df = self._ds.get_money_flow(symbol, start_date=start, end_date=end)
        if df.empty:
            return df
        df = self._normalize_units(df)
        return df

    def stock_flow_panel(
        self, symbols: list[str], start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        """多个股资金流入净额面板（date × symbol）

        只返回 net_inflow 列，供因子计算使用
        """
        panels = {}
        for sym in symbols:
            df = self.stock_flow(sym, start, end)
            if df.empty:
                continue
            if "date" in df.columns:
                df = df.set_index("date")
            if "net_inflow" in df.columns:
                panels[sym] = df["net_inflow"]
        if not panels:
            return pd.DataFrame()
        result = pd.DataFrame(panels)
        result.index = pd.to_datetime(result.index)
        return result.sort_index()

    def north_flow(
        self, start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        """北向资金日频净流入"""
        return self._ds.get_north_money(start_date=start, end_date=end)

    def sector_flow_rank(
        self, sector_type: str = "industry", indicator: str = "今日"
    ) -> pd.DataFrame:
        """板块资金流向排名"""
        return self._ds.get_sector_fund_flow(
            sector_type=sector_type, indicator=indicator
        )

    @staticmethod
    def _normalize_units(df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [
            c
            for c in df.columns
            if c not in ("date", "symbol") and pd.api.types.is_numeric_dtype(df[c])
        ]
        df = df.copy()
        for col in numeric_cols:
            max_abs = df[col].abs().max()
            if 0 < max_abs < 5e5:
                df[col] = df[col] * 1e4
        return df
