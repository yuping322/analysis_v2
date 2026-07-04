"""
Strategy A 防御底仓因子

包含因子及权重（原 S12_StrategyA）:
    - defense_profitability (40%): 过去20天正收益比例
    - dim_quality (30%): 质量复合因子
    - liquidity_amihud (15%): Amihud非流动性指标
    - flow_net_mom_20 (15%): 20日资金净流入动量

子因子:
    - defense_quality_raw: -robust_zscore(vol_60) (低波动=高质量)
    - defense_price_stability: 1/(1+|robust_zscore(vol_60)|) (价格稳定性得分)

顶级复合:
    - strategy_a_composite: 按权重合成4个主因子

修复说明:
    - 原始实现使用 close.pct_change().shift(-1) 导致前视偏差
    - 本模块全部使用普通 close.pct_change()，无任何前视
"""

from __future__ import annotations

import logging
import pathlib
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from ..core.config import FACTOR_CACHE_DIR, WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_MONEY_FLOW_DIR = FACTOR_CACHE_DIR.parent / "market_data" / "daily" / "money_flow"


# ── 辅助函数 ────────────────────────────────────────────────────


def _robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    """MAD-based robust z-score with optional cap."""
    s = s.astype(float).copy()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - cap * mad, med + cap * mad) if cap > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)


def _simple_robust_zscore(s: pd.Series) -> pd.Series:
    """Simple MAD-based robust z-score (matches caching script's robust_zscore_series).

    Caching script formula (compute_all_defense_factors.py):
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        if mad == 0 or np.isnan(mad):
            return (s - med) / (s.std() + 1e-12)
        return (s - med) / (mad + 1e-12)
    """
    s = s.astype(float)
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    return (s - med) / (mad + 1e-12)


def _compute_vol_60(close: pd.Series) -> pd.Series:
    """60日滚动收益波动率 (std of daily returns)."""
    return close.pct_change().rolling(window=60).std(ddof=0)


def _fetch_money_flow(
    symbol: str,
    end_date: str | None = None,
    *,
    n_days: int = 100,
) -> pd.Series:
    """从 Hive 分区 Parquet 读取单只股票的 net_inflow 时序.

    返回按日期升序排列的 Series (index=DatetimeIndex, values=net_inflow).
    数据不足时返回空 Series.
    """
    if not _MONEY_FLOW_DIR.exists():
        return pd.Series(dtype=float)

    if end_date is not None:
        end = pd.Timestamp(end_date)
    else:
        end = pd.Timestamp.today()
    start = end - pd.Timedelta(days=n_days * 1.5)
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")

    try:
        import duckdb
    except ImportError:
        return pd.Series(dtype=float)

    try:
        con = duckdb.connect()
        rel = con.execute(
            f"""
            SELECT date, net_inflow
            FROM read_parquet('{_MONEY_FLOW_DIR}/date=*/*.parquet',
                              hive_partitioning=true, filename=false)
            WHERE LOWER(symbol) = LOWER(?)
              AND date >= CAST(? AS DATE)
              AND date <= CAST(? AS DATE)
            ORDER BY date
            """,
            [symbol, start_str, end_str],
        )
        rows = rel.fetchall()
        con.close()
        if not rows:
            return pd.Series(dtype=float)
        dates, vals = zip(*rows, strict=False)
        return pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()
    except Exception:
        logger.debug("Failed to read money flow for %s via DuckDB", symbol, exc_info=True)
        return pd.Series(dtype=float)


# ── 1. defense_profitability ──────────────────────────────────


@FactorRegistry.register("defense_profitability", aliases=["DEFENSE_PROFITABILITY"])
class DefenseProfitabilityFactor(FactorBase):
    """过去20天正收益天数占比.

    修复: 使用普通 pct_change()，无前视偏差.
    原始 bug: close.pct_change().shift(-1) 把未来收益放进了窗口.
    """

    name = "defense_profitability"
    category = "strategy_a"
    description = "防御盈利能力 — 过去20日正收益天数占比"
    min_history = 70

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)
        rets = df["close"].pct_change()
        result = (rets > 0).rolling(window=20, min_periods=5).mean()
        return _trim_result(result, count)


# ── 2. defense_quality_raw ────────────────────────────────────


@FactorRegistry.register("defense_quality_raw", aliases=["DEFENSE_QUALITY_RAW"])
class DefenseQualityRawFactor(FactorBase):
    """防御质量 — -robust_zscore(vol_60), 低波动=高质量.

    与 caching script (compute_all_defense_factors.py) 公式一致:
        vol_60 = close.pct_change().rolling(60).std(ddof=0)
        defense_quality_raw = -robust_zscore(vol_60.ffill().fillna(0))
    """

    name = "defense_quality_raw"
    category = "strategy_a"
    description = "防御质量 — -robust_zscore(vol_60), 低波动=高质量"
    min_history = 110

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 300
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)
        # Caching script formula: -robust_zscore(vol_60.ffill().fillna(0))
        vol_60 = df["close"].pct_change().rolling(window=60).std(ddof=0)
        v60_ffill = vol_60.ffill().fillna(0)
        result = -_simple_robust_zscore(v60_ffill)
        return _trim_result(result, count)


# ── 3. defense_price_stability ────────────────────────────────


@FactorRegistry.register("defense_price_stability", aliases=["DEFENSE_PRICE_STABILITY"])
class DefensePriceStabilityFactor(FactorBase):
    """防御价格稳定性 — 1/(1+|robust_zscore(vol_60)|),

    与 caching script (compute_all_defense_factors.py) 公式一致.
    vol_60 越接近中位数(即越稳定), score 越接近 1.
    """

    name = "defense_price_stability"
    category = "strategy_a"
    description = "防御价格稳定性 — 1/(1+|z(vol_60)|)"
    min_history = 110

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 300
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)
        # Caching script formula: 1/(1+|robust_zscore(vol_60.ffill().fillna(0))|)
        vol_60 = df["close"].pct_change().rolling(window=60).std(ddof=0)
        v60_ffill = vol_60.ffill().fillna(0)
        z = _simple_robust_zscore(v60_ffill)
        result = 1.0 / (1.0 + z.abs())
        return _trim_result(result, count)


# ── 4. dim_quality (质量复合) ────────────────────────────────


@FactorRegistry.register("dim_quality", aliases=["DIM_QUALITY"])
class DimQualityFactor(FactorBase):
    """质量复合因子: 等权 z-score 合成
        defense_profitability + defense_quality_raw + defense_price_stability.

    三个子因子均从同一份 OHLCV 数据中即时计算，不依赖 cache.
    公式与 caching script (compute_all_defense_factors.py) 一致.
    """

    name = "dim_quality"
    category = "strategy_a"
    description = "质量复合因子 — 盈利能力+波动率质量+价格稳定性的等权合成"
    min_history = 110

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 300
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        rets = close.pct_change()

        # 子因子 1: defense_profitability — (rets>0).rolling(20).mean() (no centering)
        dp = (rets > 0).rolling(window=20, min_periods=5).mean()
        dp_ffill = dp.ffill().fillna(0)

        # 子因子 2: defense_quality_raw = -robust_zscore(vol_60)
        vol_60 = rets.rolling(window=60).std(ddof=0)
        v60_ffill = vol_60.ffill().fillna(0)
        dqr = -_simple_robust_zscore(v60_ffill)

        # 子因子 3: defense_price_stability = 1/(1+|robust_zscore(vol_60)|)
        z = _simple_robust_zscore(v60_ffill)
        dps = 1.0 / (1.0 + z.abs())

        # 三个子因子分别 z-score 后等权平均
        combined = pd.DataFrame(
            {
                "dp": _simple_robust_zscore(dp_ffill),
                "dqr": _simple_robust_zscore(dqr.ffill().fillna(0)),
                "dps": _simple_robust_zscore(dps.ffill().fillna(0)),
            }
        ).mean(axis=1, skipna=True)

        return _trim_result(combined, count)


# ── 5. liquidity_amihud ──────────────────────────────────────


@FactorRegistry.register("liquidity_amihud", aliases=["LIQUIDITY_AMIHUD"])
class LiquidityAmihudFactor(FactorBase):
    """Amihud 非流动性指标: |close.pct_change()| / amount * 1e8.

    缩放因子 1e8 与 caching script (compute_all_defense_factors.py) 一致.
    值越高流动性越差，在策略合成中取负向使用.
    """

    name = "liquidity_amihud"
    category = "strategy_a"
    description = "Amihud 非流动性 — |收益| / 成交额 (x1e8)"
    min_history = 20

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)

        ret_abs = df["close"].pct_change().abs()
        safe_amt = df["amount"].replace(0, np.nan)
        result = ret_abs / safe_amt * 1e8
        return _trim_result(result, count)


# ── 6. flow_net_mom_20 (资金净流入动量) ──────────────────────


@FactorRegistry.register("flow_net_mom_20", aliases=["FLOW_NET_MOM_20"])
class FlowNetMom20Factor(FactorBase):
    """20 日资金净流入动量: net_inflow.fillna(0).rolling(20).sum().

    数据来源: money_flow Hive 分区 Parquet (net_inflow 列).
    资金流数据从 2025-09 起才有，早期日期返回空.
    fillna(0) 与 caching script (compute_all_defense_factors.py) 一致.
    """

    name = "flow_net_mom_20"
    category = "strategy_a"
    description = "20 日资金净流入动量 — 累计资金净流入"
    min_history = 70

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 120) if count else 120

        inflow = _fetch_money_flow(symbol, end_date=end_date, n_days=fetch_count)
        if inflow.empty:
            return pd.Series(dtype=float)

        # fillna(0) per caching script: NaN days contribute 0 to rolling sum
        result = inflow.fillna(0).rolling(window=20, min_periods=5).sum()
        if end_date is not None:
            result = result[result.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            result = result.tail(count)
        result.index = pd.RangeIndex(len(result))
        return result


# ── 7. strategy_a_composite (顶级复合) ─────────────────────────


@FactorRegistry.register(
    "strategy_a_composite", aliases=["STRATEGY_A", "strategy_a"]
)
class StrategyACompositeFactor(FactorBase):
    """Strategy A 顶级复合得分.

    权重:
        defense_profitability (40%)
        dim_quality           (30%)
        liquidity_amihud      (15%)  ← 取负
        flow_net_mom_20       (15%)

    计算模式 (与 portfolio_composite.py 一致):
        1. compute() → 调用 compute_batch 获取全市场截面
        2. compute_batch() → 对每个日期取排名打分 → 加权合成
    """

    name = "strategy_a_composite"
    category = "strategy_a"
    description = "Strategy A 复合得分 — 防御+质量+流动性+资金流"
    min_history = 1

    SUB_FACTORS: list[tuple[str, bool]] = [
        ("defense_profitability", False),
        ("dim_quality", False),
        ("liquidity_amihud", True),
        ("flow_net_mom_20", False),
    ]
    WEIGHTS: dict[str, float] = {
        "defense_profitability": 0.40,
        "dim_quality": 0.30,
        "liquidity_amihud": 0.15,
        "flow_net_mom_20": 0.15,
    }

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
        ser.index = pd.to_datetime(ser.index)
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
        """对全市场截面做排名打分 + 加权合成.

        从 data_cache/factors/ 读取子因子缓存进行合成.
        """
        from ..core.config import FACTOR_CACHE_DIR as _cache_dir

        cd = str(_cache_dir)
        dates = _resolve_dates(cd, start_date, end_date)
        if not dates:
            return pd.DataFrame()

        factor_names = [t[0] for t in self.SUB_FACTORS]
        reverse_names = [t[0] for t in self.SUB_FACTORS if t[1]]

        results: list[pd.DataFrame] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for dt in dates:
                panel = _read_date_panel(cd, dt, factor_names)
                if panel.empty or panel.shape[1] < 2:
                    continue
                score = _rank_and_weight(
                    panel, self.WEIGHTS, reverse_names
                )
                if score.empty:
                    continue
                row = score.to_frame(dt).T
                row.index.name = "date"
                results.append(row)

        if not results:
            return pd.DataFrame()
        return pd.concat(results).replace([np.inf, -np.inf], np.nan)


# ── 缓存读取工具 ────────────────────────────────────────────────


def _resolve_dates(
    cache_dir: str, start: str | None, end: str | None
) -> list[str]:
    base = pathlib.Path(cache_dir)
    found: set[str] = set()
    for yr in sorted(base.glob("*"), reverse=True):
        if yr.is_dir() and yr.name.isdigit() and len(yr.name) == 4:
            for d in sorted(yr.glob("*")):
                if d.is_dir() and any(
                    f.name.startswith("factors_")
                    for f in d.glob("*.parquet")
                ):
                    if start and d.name < start:
                        continue
                    if end and d.name > end:
                        continue
                    found.add(d.name)
    return sorted(found)


def _read_factor_values(
    cache_dir: str, date_str: str, col_name: str
) -> pd.Series | None:
    base = pathlib.Path(cache_dir)
    date_dir = None
    for yr in sorted(base.glob("*"), reverse=True):
        if yr.is_dir() and yr.name.isdigit() and len(yr.name) == 4:
            d = yr / date_str
            if d.exists():
                date_dir = d
                break
    if date_dir is None:
        return None

    for fp in sorted(date_dir.glob("factors_*.parquet")):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            continue
        try:
            cols = pq.read_schema(fp).names
        except Exception:
            continue
        target_col = None
        if col_name in cols:
            target_col = col_name
        else:
            for c in cols:
                if c.lower() == col_name.lower():
                    target_col = c
                    break
        if target_col is None:
            continue
        read_cols = (
            [target_col, "symbol"]
            if target_col != "symbol"
            else ["symbol"]
        )
        try:
            df = pd.read_parquet(fp, columns=read_cols)
            ser = df.set_index("symbol")[target_col]
            return ser.replace([np.inf, -np.inf], np.nan)
        except Exception:
            continue
    return None


def _read_date_panel(
    cache_dir: str, date_str: str, factor_names: list[str]
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for fn in factor_names:
        ser = _read_factor_values(cache_dir, date_str, fn)
        if ser is not None and not ser.empty:
            rows.append(ser.to_frame(fn))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, axis=1)


def _rank_and_weight(
    panel: pd.DataFrame,
    weights: dict[str, float],
    reverse_cols: list[str] | None = None,
) -> pd.Series:
    """截面百分比排名 + 加权合成.

    排名居中在 [-0.5, 0.5]，最后映射回 [0, 1].
    """
    reverse_cols = reverse_cols or []
    weighted_sum = pd.Series(0.0, index=panel.index)
    total_w = 0.0

    for col in panel.columns:
        if col not in weights:
            continue
        w = weights[col]
        ser = panel[col].dropna()
        if ser.empty:
            continue
        rk = ser.rank(ascending=(col not in reverse_cols), pct=True)
        rk_centered = rk - 0.5
        weighted_sum = weighted_sum.add(
            rk_centered.reindex(weighted_sum.index) * w,
            fill_value=0,
        )
        total_w += w

    if total_w == 0:
        return pd.Series(dtype=float)
    result = weighted_sum / total_w + 0.5
    return result.clip(0, 1)
 
 
# ── 1b. defense_accrual_proxy (应计利润 proxy) ──────────────


@FactorRegistry.register("defense_accrual_proxy", aliases=["DEFENSE_ACCRUAL_PROXY"])
class DefenseAccrualProxyFactor(FactorBase):
    """应计利润 proxy: 价格趋势 vs 成交量趋势的背离.

        mom_20.rank(pct=True) - (v / vol_ma20).rank(pct=True)
    """

    name = "defense_accrual_proxy"
    category = "strategy_a"
    description = "应计利润 proxy — 价格动量与成交量趋势的背离"
    min_history = 70

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df.empty:
            return pd.Series(dtype=float)
        mom_20 = df["close"].pct_change(20, fill_method=None)
        vol_ma20 = df["volume"].rolling(20).mean()
        price_rank = mom_20.rank(pct=True)
        vol_rank = (df["volume"] / vol_ma20.replace(0, np.nan)).rank(pct=True)
        result = price_rank - vol_rank
        return _trim_result(result, count)
 
 


# ── 8. yoy_eps_q ────────────────────────────────────────────────────────


def _load_financial_factor(
    start_ymd: str = "2024-01-01",
    end_ymd: str = "2026-06-30",
    factor_col: str = "yoy_eps_q",
) -> pd.DataFrame:
    """Load a factor column from data_cache/factors/ partitioned by date."""
    import glob as _glob

    years = sorted(d for d in _glob.glob(str(FACTOR_CACHE_DIR / "*/"))
                   if Path(d).name.isdigit())
    parts = []
    for year_dir in years:
        year = Path(year_dir).name
        if not (f"{year}-12-31" >= start_ymd and f"{year}-01-01" <= end_ymd):
            continue
        year_path = Path(year_dir)
        date_dirs = sorted(year_path.iterdir()) if year_path.is_dir() else []
        for dd in date_dirs:
            date_str = dd.name
            if not (start_ymd <= date_str <= end_ymd):
                continue
            fpath = dd / "factors_financial.parquet"
            if not fpath.exists():
                continue
            try:
                ddf = pd.read_parquet(fpath, columns=["date", "symbol", factor_col])
                parts.append(ddf)
            except Exception:
                pass
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    panel = df.pivot_table(index="date", columns="symbol", values=factor_col, aggfunc="first")
    panel = panel.sort_index().astype(float)
    panel.columns = panel.columns.str.lower()
    return panel


@FactorRegistry.register("yoy_eps_q", aliases=["YOY_EPS_Q"])
class YoyEpsQFactor(FactorBase):
    """EPS 同比增长（季度）— 从财务因子缓存加载."""

    name = "yoy_eps_q"
    category = "financials"
    description = "EPS 同比增长（季度）"
    min_history = 1
    cross_sectional = False

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """Single-symbol compute delegates to compute_batch."""
        sid = symbol.lower()
        kw = {k: v for k, v in kwargs.items() if k not in ("start_date",)}
        df = self.compute_batch([symbol], end_date=end_date, **kw)
        for col in df.columns:
            if col.lower() == sid:
                return df[col].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, **kwargs
    ):
        if start_date is None:
            start_date = "2024-01-01"
        if end_date is None:
            end_date = "2026-06-30"
        result = _load_financial_factor(start_ymd=start_date, end_ymd=end_date, factor_col="yoy_eps_q")
        return result.sort_index()
