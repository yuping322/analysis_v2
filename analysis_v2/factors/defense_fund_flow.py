"""
Defense 底仓 — 资金流因子

包含因子（原 evaluate_defense_alpha_theme.py add_fund_flow_factors）:
    - flow_net: 净流入金额
    - flow_net_pct: 净流入占比
    - flow_super: 超大单净流入
    - flow_large: 大单净流入
    - flow_small: 小单净流入
    - flow_net_mom_5:  5日净流入动量
    - flow_retail_dominance: 散户主导度
    - flow_super_ratio: 超大单占比
    - flow_composite: 资金流综合得分

数据来源: money_flow Hive 分区 Parquet, DuckDB 查询.
资金流数据从 2025-09 起才有,早期日期返回空.

约定:
    - flow_net_mom_20 已在 strategy_a.py 中实现,不在此重复.
"""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR, WARMUP_MARGIN
from .defense_panel_base import load_cached_factor_panel
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_MONEY_FLOW_DIR = FACTOR_CACHE_DIR.parent / "market_data" / "daily" / "money_flow"


# ── 数据加载 ────────────────────────────────────────────────────


def _fetch_money_flow_all(
    symbol: str,
    end_date: str | None = None,
    *,
    n_days: int = 100,
) -> pd.DataFrame:
    """从 FactorCache 加载单只股票的所有资金流列.

    返回 DataFrame, 列: net_inflow, net_inflow_pct,
    super_large_net_inflow, large_net_inflow, medium_net_inflow,
    small_net_inflow.
    数据不足时返回空 DataFrame.
    """
    from ..core import FactorCache

    cache = FactorCache()

    if end_date is not None:
        end_dt = pd.Timestamp(end_date)
    else:
        end_dt = pd.Timestamp.today()
    start_dt = end_dt - pd.Timedelta(days=int(n_days * 1.5))

    parts = cache.load_meta_panel("money_flow", start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
    if not parts:
        return pd.DataFrame()

    sym = symbol.lower().strip()
    rows: list[dict] = []
    for date_str, df in parts.items():
        sub = df[df["symbol"].str.lower().str.strip() == sym]
        if sub.empty:
            continue
        row: dict = {"date": pd.Timestamp(date_str)}
        for col in ["net_inflow", "net_inflow_pct", "super_large_net_inflow",
                     "large_net_inflow", "medium_net_inflow", "small_net_inflow"]:
            row[col] = sub.iloc[0].get(col, float("nan"))
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows).set_index("date").sort_index()
    result.index.name = "date"
    return result.astype(float)


def _fetch_column(
    symbol: str,
    column: str,
    end_date: str | None = None,
    *,
    n_days: int = 100,
) -> pd.Series:
    """读取单列资金流数据,返回 Series(index=date)."""
    df = _fetch_money_flow_all(symbol, end_date=end_date, n_days=n_days)
    if df.empty or column not in df.columns:
        return pd.Series(dtype=float)
    return df[column]


# ── 基类 / Mixin ────────────────────────────────────────────────


class _BaseFundFlowFactor(FactorBase):
    """资金流因子基类 — 单列封装."""

    category: str = "fund_flow"
    min_history: int = 20

    _column: str = ""

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 120) if count else 120

        series = _fetch_column(symbol, self._column, end_date=end_date, n_days=fetch_count)
        if series.empty:
            return pd.Series(dtype=float)

        if end_date is not None:
            series = series[series.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            series = series.tail(count)
        # Reset to RangeIndex for consistency with other factors
        series.index = pd.RangeIndex(len(series))
        return series.astype(float)


# ── 1-5: 原始资金流因子 ───────────────────────────────────────


@FactorRegistry.register("flow_net", aliases=["MONEY_FLOW_NET_INFLOW"])
class FlowNetFactor(_BaseFundFlowFactor):
    """资金净流入金额 (元)."""
    name = "flow_net"
    description = "单日资金净流入金额 (元)"
    _column = "net_inflow"


@FactorRegistry.register("flow_net_pct", aliases=["MONEY_FLOW_NET_PCT"])
class FlowNetPctFactor(_BaseFundFlowFactor):
    """资金净流入占比 (%)."""
    name = "flow_net_pct"
    description = "单日资金净流入占比"
    _column = "net_inflow_pct"


@FactorRegistry.register("flow_super", aliases=["MONEY_FLOW_SUPER_LARGE"])
class FlowSuperFactor(_BaseFundFlowFactor):
    """超大单净流入."""
    name = "flow_super"
    description = "超大单资金净流入"
    _column = "super_large_net_inflow"


@FactorRegistry.register("flow_large", aliases=["MONEY_FLOW_LARGE"])
class FlowLargeFactor(_BaseFundFlowFactor):
    """大单净流入."""
    name = "flow_large"
    description = "大单资金净流入"
    _column = "large_net_inflow"


@FactorRegistry.register("flow_small", aliases=["MONEY_FLOW_SMALL"])
class FlowSmallFactor(_BaseFundFlowFactor):
    """小单净流入."""
    name = "flow_small"
    description = "小单资金净流入"
    _column = "small_net_inflow"


# ── 6: 净流入动量 ─────────────────────────────────────────────


@FactorRegistry.register("flow_net_mom_5", aliases=["MONEY_FLOW_NET_MOM_5"])
class FlowNetMom5Factor(FactorBase):
    """5 日资金净流入动量: net_inflow.rolling(5).mean().

    与 strategy_a.py 中的 FlowNetMom20Factor 同模式, 周期 5 天.
    """

    name = "flow_net_mom_5"
    category = "fund_flow"
    description = "5 日资金净流入动量 — 平均净流入"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 120) if count else 120

        inflow = _fetch_column(symbol, "net_inflow", end_date=end_date, n_days=fetch_count)
        if inflow.empty:
            return pd.Series(dtype=float)

        result = inflow.rolling(window=5, min_periods=3).mean()
        if end_date is not None:
            result = result[result.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            result = result.tail(count)
        result.index = pd.RangeIndex(len(result))
        return result.astype(float)


# ── 7-9: 复合因子（需要截面数据 → compute_batch）───────────────


@FactorRegistry.register(
    "flow_retail_dominance", aliases=["MONEY_FLOW_RETAIL_DOMINANCE"]
)
class FlowRetailDominanceFactor(FactorBase):
    """大小单背离 (散户活跃度).

    计算: small_net_inflow - large_net_inflow.
    需要截面数据, 通过 compute_batch 读取预计算缓存实现.
    """

    name = "flow_retail_dominance"
    category = "fund_flow"
    description = "散户主导度 — 小单减大单净流入, 正值表示散户活跃"
    min_history = 1

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        # Cross-sectional factor: fallback to compute_batch
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        syms = (
            ds.list_symbols()
            if ds and hasattr(ds, "list_symbols")
            else [symbol]
        )
        df = self.compute_batch(
            syms, end_date=end_date, start_date=end_date, **kwargs
        )
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """从预计算缓存读取 flow_small 和 flow_large 并相减."""
        return _cross_sectional_composite(
            base_names=["flow_small", "flow_large"],
            op=lambda a, b: a - b,
            symbols=symbols,
            end_date=end_date,
            start_date=start_date,
        )


@FactorRegistry.register(
    "flow_super_ratio", aliases=["MONEY_FLOW_SUPER_RATIO"]
)
class FlowSuperRatioFactor(FactorBase):
    """超大单占比: |super| / (|super| + |large|).

    需要截面数据, 通过 compute_batch 读取预计算缓存实现.
    """

    name = "flow_super_ratio"
    category = "fund_flow"
    description = "超大单占比 — |超大单| / (|超大单| + |大单|)"
    min_history = 1

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        syms = (
            ds.list_symbols()
            if ds and hasattr(ds, "list_symbols")
            else [symbol]
        )
        df = self.compute_batch(
            syms, end_date=end_date, start_date=end_date, **kwargs
        )
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return _cross_sectional_composite(
            base_names=["flow_super", "flow_large"],
            op=_super_ratio_op,
            symbols=symbols,
            end_date=end_date,
            start_date=start_date,
        )


@FactorRegistry.register(
    "flow_composite", aliases=["MONEY_FLOW_COMPOSITE"]
)
class FlowCompositeFactor(FactorBase):
    """资金流综合得分: (rank(net_mom_20) + rank(-retail_dominance)) / 2.

    需要截面数据, 通过 compute_batch 读取预计算缓存实现.
    """

    name = "flow_composite"
    category = "fund_flow"
    description = "资金流综合得分 — 净流入动量 + 散户背离"
    min_history = 1

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        syms = (
            ds.list_symbols()
            if ds and hasattr(ds, "list_symbols")
            else [symbol]
        )
        df = self.compute_batch(
            syms, end_date=end_date, start_date=end_date, **kwargs
        )
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        ser = df[symbol]
        if end_date:
            ser = ser[ser.index <= pd.Timestamp(end_date)]
        return ser.sort_index().astype(float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """读取 flow_net_mom_20 和 flow_retail_dominance 面板并合成.

        合成公式: (rank(net_mom_20) + rank(-retail_dominance)) / 2.
        """
        from ..core.config import FACTOR_CACHE_DIR as _cache_dir

        cd = str(_cache_dir)
        dates = _resolve_dates(cd, start_date, end_date)
        if not dates:
            return pd.DataFrame()

        results: list[pd.DataFrame] = []
        for dt in dates:
            net = _read_factor_values(cd, dt, "flow_net_mom_20")
            retail = _read_factor_values(cd, dt, "flow_retail_dominance")
            if net is None and retail is None:
                continue
            if net is None:
                net = pd.Series(np.nan, index=retail.index)
            if retail is None:
                retail = pd.Series(np.nan, index=net.index)

            # Intersect symbols
            common = net.dropna().index.intersection(retail.dropna().index)
            if len(common) == 0:
                continue

            n_rank = net.reindex(common).rank(pct=True)
            d_rank = (-retail.reindex(common)).rank(pct=True)
            score = (n_rank + d_rank) / 2

            row = score.to_frame(dt).T
            row.index.name = "date"
            results.append(row)

        if not results:
            return pd.DataFrame()
        return pd.concat(results).replace([np.inf, -np.inf], np.nan)


# ── 截面复合工具 ────────────────────────────────────────────────


def _super_ratio_op(
    super_l: pd.Series, large: pd.Series
) -> pd.Series:
    """|super| / (|super| + |large|)."""
    denom = super_l.abs() + large.abs()
    return super_l.abs().div(denom.replace(0, np.nan))


def _cross_sectional_composite(
    base_names: list[str],
    op,
    symbols: list[str],
    end_date: str | None = None,
    start_date: str | None = None,
) -> pd.DataFrame:
    """通用截面合成: 读取 n 个因子的缓存值, 按日期逐行运算.

    与 StrategyACompositeFactor 的 compute_batch 同模式.
    """
    from ..core.config import FACTOR_CACHE_DIR as _cache_dir

    cd = str(_cache_dir)
    dates = _resolve_dates(cd, start_date, end_date)
    if not dates:
        return pd.DataFrame()

    results: list[pd.DataFrame] = []
    for dt in dates:
        panels_in = {}
        valid = True
        for name in base_names:
            ser = _read_factor_values(cd, dt, name)
            if ser is None:
                valid = False
                break
            panels_in[name] = ser

        if not valid or len(panels_in) < len(base_names):
            continue

        # Apply operation
        if len(base_names) == 2:
            result = op(panels_in[base_names[0]], panels_in[base_names[1]])
        else:
            raise NotImplementedError("Only 2-factor composites supported")

        if result.dropna().empty:
            continue

        row = result.to_frame(dt).T
        row.index.name = "date"
        results.append(row)

    if not results:
        return pd.DataFrame()
    return pd.concat(results).replace([np.inf, -np.inf], np.nan)


# ── 缓存读取工具 (与 strategy_a.py 共享模式) ───────────────────


def _resolve_dates(
    cache_dir: str, start: str | None, end: str | None
) -> list[str]:
    """生成日期范围（不再手动扫描目录，由 FactorCache 处理）。"""
    s = pd.Timestamp(start) if start else pd.Timestamp("2020-01-01")
    e = pd.Timestamp(end) if end else pd.Timestamp.today()
    dates = pd.date_range(s, e, freq="D")
    return [d.strftime("%Y-%m-%d") for d in dates]


def _read_factor_values(
    cache_dir: str, date_str: str, col_name: str
) -> pd.Series | None:
    """从 FactorCache 读取单个因子截面值。"""
    from ..core import FactorCache

    cache = FactorCache()
    dt = pd.Timestamp(date_str)
    start = (dt - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = (dt + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    panel = cache.get(col_name, start, end)
    if panel.empty or date_str not in panel.index:
        return None
    return panel.loc[date_str].dropna()
