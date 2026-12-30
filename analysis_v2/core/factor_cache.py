"""FactorCache — 因子/行情/Meta 数据的统一读取入口。

所有分析层（评估/挖掘/ML/脚本）统一从这里获取因子面板。
返回格式固定为 DataFrame(date × symbol)。

用法:
    from analysis_v2.core.factor_cache import FactorCache

    cache = FactorCache()
    ma5 = cache.get("close_max_div_min_1m", "2026-01-01", "2026-07-01")
    factors = cache.get_many(["pb_ratio", "pe_ratio"], "2026-01-01", "2026-07-01")
    factors, returns = cache.with_returns(
        ["pb_ratio", "pe_ratio"], "2026-01-01", "2026-07-01",
    )
    cache.list_available("2026-01-01", "2026-07-01")
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, overload

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core.data_quality_constants import (
    DEFAULT_PANELS_CACHE_MAXSIZE,
    MIN_SYMBOLS_PER_DATE,
    MIN_UNIQUE_RETURN_PER_DATE,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# 常用因子名别名 (不依赖 FactorRegistry, 避免循环导入)
_FACTOR_ALIASES: dict[str, str] = {
    # 波动率别名
    "vol_60d": "volatility_60",
    "vol_20d": "volatility_20",
    # GS 风险指标别名
    "gs_sterling_ratio": "gs_calmar_ratio",
}


logger = logging.getLogger(__name__)


class _DateRange(TypedDict):
    first_date: str
    last_date: str
    n_dates: int


class FactorCache:
    """统一因子缓存读取入口，从 data_cache/factors/ 读取 Parquet 因子面板。

    所有分析层（评估/挖掘/ML/脚本）统一走这个入口。
    返回格式：DataFrame(date × symbol)。
    """

    # Registered by the data layer. Resolve the active source on each call so
    # temporary and thread-local overrides also apply to existing cache objects.
    _source_getter: Callable[[], object] | None = None

    @classmethod
    def set_source_getter(cls, getter: Callable[[], object]) -> None:
        cls._source_getter = staticmethod(getter)

    @classmethod
    def _current_source(cls) -> object | None:
        return cls._source_getter() if cls._source_getter is not None else None

    def __init__(
        self,
        cache_dir: str = "data_cache",
        panels_cache_maxsize: int = DEFAULT_PANELS_CACHE_MAXSIZE,
    ):
        self._cache_dir = Path(cache_dir)
        # LRU 缓存：插入即淘汰最旧。避免长循环 (e.g. _trend_half_split --top-n=919)
        # 把每个因子面板永久驻留导致内存爆炸。
        self._panels_cache: OrderedDict[str, dict[str, pd.DataFrame]] = OrderedDict()
        self._panels_cache_maxsize = panels_cache_maxsize
        self._returns_cache: dict[str, pd.DataFrame] = {}
        # BUG 8 修复：缓存 _scan_date_dirs 结果，避免每次 get() 都重新 glob
        self._scan_cache: dict[tuple[pd.Timestamp, pd.Timestamp], list[Path]] = {}
        # 列名→文件类型索引缓存。_load_date_parquet 首次调用时构建，后续复用。
        self._column_file_index: dict[str, str] | None = None

    # ── Factor name resolution (case-insensitive) ──────────────────

    @staticmethod
    def _normalize_key(name: str) -> str:
        """Normalize a factor name for comparison: uppercase + no underscores."""
        return name.replace("_", "").upper()

    @staticmethod
    def _resolve_factor_name(
        panels: dict[str, pd.DataFrame],
        name: str,
    ) -> str | None:
        """Resolve a potentially case-mismatched factor name to the actual panel key.

        Tries, in order:
          1. Exact match (fast path)
          2. Case-insensitive match
          3. Strip underscores + case-insensitive (e.g. ``pb_ratio`` → ``PBRATIO``)
        """
        if name in panels:
            return name
        normalized_query = FactorCache._normalize_key(name)
        for panel_key in panels:
            if FactorCache._normalize_key(panel_key) == normalized_query:
                return panel_key
        # Second pass: strip underscores from query only
        for panel_key in panels:
            if FactorCache._normalize_key(panel_key) == name.upper().replace("_", ""):
                return panel_key
        return None

    # ── Public API ───────────────────────────────────────────────── ─────────────────────────────────────────────────

    def get(
        self,
        name: str,
        start: str,
        end: str,
        ffill_days: int = 5,
        ohlcv_fallback: bool = True,
    ) -> pd.DataFrame:
        """获取单个因子，返回 date × symbol 面板。

        Args:
            name: 因子名（如 ``pb_ratio``, ``close_max_div_min_1m``）
            start, end: 日期范围，格式 YYYY-MM-DD
            ffill_days: 前向填充最大天数（0 = 不填充）
            ohlcv_fallback: 缓存缺失时是否从行情数据回退计算

        Returns:
            DataFrame(index=date, columns=symbol)
        """
        panels = self._load_panels(start, end, factors=[name])
        panel = panels.get(name)

        # If exact match fails, try case-insensitive resolution
        if panel is None or panel.empty:
            resolved = self._resolve_factor_name(panels, name)
            if resolved is not None and resolved != name:
                logger.info("Factor name '%s' resolved to '%s'", name, resolved)
                panel = panels.get(resolved)

        if panel is None or panel.empty:
            if ohlcv_fallback:
                panel = self._ohlcv_fallback(name, start, end)
            if panel is None or panel.empty:
                logger.warning("Factor '%s' has no data in %s → %s", name, start, end)
                return pd.DataFrame()

        if ffill_days > 0:
            panel = self._forward_fill(panel, start, end, max_gap=ffill_days)

        return panel

    # `return_format` 决定返回的是 dict 还是单个 MultiIndex DataFrame。写成
    # `dict[...] | pd.DataFrame` 的联合返回时，调用方每一次 `panels[name]` 都会
    # 被 mypy 当成"可能是 DataFrame 取列"，于是 `panels[name].reindex(columns=)`
    # 报 "Series 没有 columns 参数"——约 80 个调用点全是这种假阳性。
    # 用 Literal 重载把运行时的字符串分支表达成类型分支：默认/显式 "dict" 得到
    # dict，"multipanel" 得到 DataFrame。运行时行为不变，只补类型信息。
    @overload
    def get_many(
        self,
        names: list[str],
        start: str,
        end: str,
        ffill_days: int = ...,
        ohlcv_fallback: bool = ...,
        return_format: Literal["dict"] = ...,
    ) -> dict[str, pd.DataFrame]: ...

    @overload
    def get_many(
        self,
        names: list[str],
        start: str,
        end: str,
        ffill_days: int,
        ohlcv_fallback: bool,
        return_format: Literal["multipanel"],
    ) -> pd.DataFrame: ...

    @overload
    def get_many(
        self,
        names: list[str],
        start: str,
        end: str,
        *,
        return_format: Literal["multipanel"],
    ) -> pd.DataFrame: ...

    def get_many(
        self,
        names: list[str],
        start: str,
        end: str,
        ffill_days: int = 5,
        ohlcv_fallback: bool = True,
        return_format: str = "dict",
    ) -> dict[str, pd.DataFrame] | pd.DataFrame:
        """获取多个因子。

        Args:
            names: 因子名列表
            start, end: 日期范围，格式 YYYY-MM-DD
            ffill_days: 前向填充最大天数（0 = 不填充）
            ohlcv_fallback: 缓存缺失时是否从行情数据回退计算
            return_format:
                ``"dict"`` → {name: DataFrame(date×symbol)}
                ``"multipanel"`` → DataFrame(MultiIndex(date,symbol), columns=factors)

        Returns:
            dict 或 MultiIndex DataFrame（依 return_format 而定）
        """
        panels = self._load_panels(start, end, factors=names)
        result: dict[str, pd.DataFrame] = {}

        for name in names:
            panel = panels.get(name)
            # If exact match fails, try case-insensitive resolution
            if panel is None or panel.empty:
                resolved = self._resolve_factor_name(panels, name)
                if resolved is not None and resolved != name:
                    logger.debug("Factor '%s' resolved to '%s'", name, resolved)
                    panel = panels.get(resolved)
            if panel is None or panel.empty:
                if ohlcv_fallback:
                    panel = self._ohlcv_fallback(name, start, end)
                if panel is None or panel.empty:
                    logger.debug(
                        "Factor '%s' not available in %s → %s", name, start, end
                    )
                    continue
            if ffill_days > 0:
                panel = self._forward_fill(panel, start, end, max_gap=ffill_days)
            result[name] = panel

        if return_format == "multipanel":
            return self._to_multipanel(result)
        return result

    def with_returns(
        self,
        names: list[str],
        start: str,
        end: str,
        ffill_days: int = 5,
        ohlcv_fallback: bool = True,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """获取因子面板 + 日收益率，日期自动对齐后返回。

        Returns:
            (factors_dict, returns_panel) 日期索引已对齐
        """
        factors = self.get_many(
            names,
            start,
            end,
            ffill_days=ffill_days,
            ohlcv_fallback=ohlcv_fallback,
            return_format="dict",
        )
        returns = self.daily_returns(start, end)

        if not returns.empty and factors:
            date_sets = [set(f.index) for f in factors.values()]
            date_sets.append(set(returns.index))
            common_dates = sorted(set.intersection(*date_sets))
            if common_dates:
                returns = returns.loc[common_dates]
                for name in factors:
                    factors[name] = factors[name].loc[common_dates]

        return factors, returns

    def daily_returns(self, start: str, end: str) -> pd.DataFrame:
        """获取日收益率（change_pct 转为小数），返回 date × symbol 面板。

        Fix: stock_daily 多数据源(akshare/tushare) schema 不一致，
        当 change_pct 列缺失时自动用 close/pre_close 计算。

        与 ``load_market_panel()["close"].shift(-1) / close - 1`` 的区别：
        - 读 stock_daily 中的 change_pct 列，是 tushare/akshare 已经做了
          前复权处理的官方日收益率；用 close.shift 算出的是后复权，不匹配
        - 内部缓存结果，多次调用不会重复扫描 parquet
        - 自动过滤低质量日期（MIN_SYMBOLS=500, MIN_UNIQUE=50）

        用于「需要日收益率面板时」的统一入口：因子 IC 评估、回测、分组收益等。
        """
        cache_key = f"returns|{start}|{end}"
        if cache_key in self._returns_cache:
            return self._returns_cache[cache_key]

        base = self._cache_dir / "market_data" / "daily" / "stock_daily"
        if not base.exists():
            logger.warning("Market data not found at %s", base)
            return pd.DataFrame()

        s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
        records = []

        # 1) Coarse bucket parquet files directly under stock_daily/
        for fp in sorted(f for f in base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
            try:
                schema = pq.read_schema(fp)
                col_set = {f.name for f in schema}
                if "date" not in col_set or "symbol" not in col_set:
                    continue
                if "change_pct" in col_set:
                    df = pd.read_parquet(fp, columns=["date", "symbol", "change_pct"])
                elif "close" in col_set and "pre_close" in col_set:
                    df = pd.read_parquet(fp, columns=["date", "symbol", "close", "pre_close"])
                    df["change_pct"] = (
                        (df["close"] - df["pre_close"])
                        / df["pre_close"].replace(0, float("nan"))
                        * 100.0
                    )
                    df = df[["date", "symbol", "change_pct"]]
                else:
                    continue
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df[(df["date"] >= s_dt) & (df["date"] <= e_dt)]
                if not df.empty:
                    df["symbol"] = df["symbol"].str.lower()
                    records.append(df)
            except Exception:
                continue

        # 2) Legacy Hive date=* partitions
        for pdir in sorted(base.glob("date=*")):
            try:
                dt = pd.to_datetime(pdir.name.replace("date=", ""))
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue
            for fp in pdir.glob("*.parquet"):
                try:
                    # stock_daily 来自多数据源:
                    # - tushare 源: 有 change_pct 列 (仅 ~12/3290 天)
                    # - akshare 源: 无 change_pct, 但有 close + pre_close
                    # 优先用 change_pct; 缺失时用 close/pre_close 计算
                    schema = pq.read_schema(fp)
                    col_set = {f.name for f in schema}

                    if "change_pct" in col_set:
                        df = pd.read_parquet(fp, columns=["symbol", "change_pct"])
                    elif "close" in col_set and "pre_close" in col_set:
                        df = pd.read_parquet(
                            fp, columns=["symbol", "close", "pre_close"]
                        )
                        # change_pct 原存储为百分比 (e.g. -2.31 = -2.31%)
                        # 用 close/pre_close 计算同样存为百分比
                        df["change_pct"] = (
                            (df["close"] - df["pre_close"])
                            / df["pre_close"].replace(0, float("nan"))
                            * 100
                        )
                        df = df.drop(columns=["close", "pre_close"])
                    else:
                        logger.debug(
                            "  skip %s: no change_pct/close/pre_close", pdir.name
                        )
                        continue

                    df["date"] = dt
                    df["symbol"] = df["symbol"].str.lower()
                    records.append(df[["date", "symbol", "change_pct"]])
                    break
                except Exception as e:
                    logger.debug("  skip %s: %s", pdir.name, e)
                    continue

        if not records:
            logger.warning("No return data loaded from %s (%s → %s)", base, start, end)
            return pd.DataFrame()

        raw = pd.concat(records, ignore_index=True)
        raw["date"] = pd.to_datetime(raw["date"])
        panel = raw.pivot_table(
            index="date",
            columns="symbol",
            values="change_pct",
            aggfunc="first",
        )
        panel = panel.apply(pd.to_numeric, errors="coerce")
        panel = panel.sort_index()

        # 过滤低质量日期
        bad_dates = []
        for dt in panel.index:
            row = panel.loc[dt].dropna()
            if len(row) < MIN_SYMBOLS_PER_DATE:
                bad_dates.append(dt)
            elif row.nunique() < MIN_UNIQUE_RETURN_PER_DATE:
                bad_dates.append(dt)
        if bad_dates:
            logger.warning(
                "Returns: removing %d/%d low-coverage dates",
                len(bad_dates),
                len(panel),
            )
            panel = panel.drop(index=bad_dates)

        # change_pct is stored as percentage in parquet (e.g., -2.31 = -2.31%)
        # Convert to decimal returns (e.g., -0.0231) for financial calculations
        panel = panel / 100.0

        logger.info(
            "Loaded daily returns: %d dates, %d symbols",
            len(panel),
            len(panel.columns),
        )
        self._returns_cache[cache_key] = panel
        return panel

    def list_available(
        self,
        start: str,
        end: str,
        min_pct: float = 0.1,
    ) -> list[str]:
        """列出日期范围内至少 *min_pct* 比例的日期有数据的因子。

        轻量扫描：只读 parquet schema（列名），不加载任何数据。
        通过统计每个因子在多少日期的 parquet 中有该列来判断可用性。
        """
        s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
        date_dirs = self._scan_date_dirs(s_dt, e_dt)
        if not date_dirs:
            return []

        total_dates = len(date_dirs)
        factor_count: dict[str, int] = {}

        for d in date_dirs:
            for fp in sorted(d.glob("factors_*.parquet")):
                try:
                    schema = pq.read_schema(fp)
                    for f in schema:
                        name = f.name
                        if name in ("date", "symbol"):
                            continue
                        factor_count[name] = factor_count.get(name, 0) + 1
                except Exception:
                    continue
            # Also scan consolidated_v3 files for additional factor columns
            cons_path = (
                d.parent.parent
                / "consolidated_v3"
                / d.name[:4]
                / f"factors_{d.name.replace('-', '')}.parquet"
            )
            if cons_path.exists():
                try:
                    schema = pq.read_schema(cons_path)
                    for f in schema:
                        name = f.name
                        if name in ("date", "symbol"):
                            continue
                        factor_count[name] = factor_count.get(name, 0) + 1
                except Exception:
                    continue

        min_dates = max(int(total_dates * min_pct), 1)
        return sorted(f for f, count in factor_count.items() if count >= min_dates)

    def list_available_with_dates(
        self,
        start: str,
        end: str,
    ) -> dict[str, _DateRange]:
        """列出日期范围内每个因子的 first_date / last_date / n_dates。

        轻量扫描：只读 parquet schema（列名），不加载任何数据。
        返回 {factor_name: {first_date, last_date, n_dates}}。
        """
        s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
        date_dirs = self._scan_date_dirs(s_dt, e_dt)
        if not date_dirs:
            return {}

        records: dict[str, _DateRange] = {}
        for d in date_dirs:
            ds = d.name  # date dir name (YYYY-MM-DD)
            for fp in sorted(d.glob("factors_*.parquet")):
                try:
                    schema = pq.read_schema(fp)
                    for f in schema:
                        name = f.name
                        if name in ("date", "symbol"):
                            continue
                        rec = records.get(name)
                        if rec is None:
                            records[name] = {
                                "first_date": ds,
                                "last_date": ds,
                                "n_dates": 1,
                            }
                        else:
                            rec["first_date"] = min(rec["first_date"], ds)
                            rec["last_date"] = max(rec["last_date"], ds)
                            rec["n_dates"] += 1
                except Exception:
                    continue
            # Also scan consolidated_v3 files for additional factor columns
            cons_path = (
                d.parent.parent
                / "consolidated_v3"
                / d.name[:4]
                / f"factors_{d.name.replace('-', '')}.parquet"
            )
            if cons_path.exists():
                try:
                    schema = pq.read_schema(cons_path)
                    for f in schema:
                        name = f.name
                        if name in ("date", "symbol"):
                            continue
                        rec = records.get(name)
                        if rec is None:
                            records[name] = {
                                "first_date": ds,
                                "last_date": ds,
                                "n_dates": 1,
                            }
                        else:
                            rec["first_date"] = min(rec["first_date"], ds)
                            rec["last_date"] = max(rec["last_date"], ds)
                            rec["n_dates"] += 1
                except Exception:
                    continue
        return records

    def symbol_universe(self, start: str, end: str) -> set[str]:
        """日期范围内缓存文件里出现过的全部 symbol。

        2026-08-14 加，给健康检查当**诚实的分母**用。`get()` 返回的是
        date × symbol 透视面板，里面只有**真的有值**的 symbol——全 NaN 的那些
        根本进不来。于是拿面板自己算 NaN 比例永远接近 0，哪怕这个因子只覆盖了
        1992 只里的 4 只（实测：`nan_ratio=0.0` 而真实覆盖率 0.2%，
        `factor monitor` 因此报"All 25 cached factors look healthy"）。

        只读 parquet 的 symbol 一列，不加载因子数据本身。
        """
        s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
        universe: set[str] = set()
        for d in self._scan_date_dirs(s_dt, e_dt):
            for fp in sorted(d.glob("factors_*.parquet")):
                try:
                    col = pq.read_table(fp, columns=["symbol"])["symbol"]
                except Exception as exc:
                    # 单个坏文件不该拖垮整份统计，但也不能一声不吭
                    logger.warning("symbol_universe: 读不了 %s: %s", fp, exc)
                    continue
                universe.update(col.to_pylist())
        return universe

    def availability(
        self,
        names: list[str],
        start: str,
        end: str,
    ) -> dict[str, dict]:
        """检查每个因子的数据可用性详情。

        Returns:
            {name: {matched, total, coverage, missing_dates, nan_ratio}}
        """
        panels = self._load_panels(start, end, factors=names)
        s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
        all_dates = pd.bdate_range(s_dt, e_dt)
        total = len(all_dates)

        result = {}
        for name in names:
            panel = panels.get(name, pd.DataFrame())
            if panel.empty:
                result[name] = {
                    "matched": 0,
                    "total": total,
                    "coverage": 0.0,
                    "missing_dates": [str(d.date()) for d in all_dates],
                    "nan_ratio": 1.0,
                }
                continue
            nan_ratio = float(panel.isna().mean().mean())
            non_empty = panel.dropna(how="all")
            matched_dates = set(non_empty.index.strftime("%Y-%m-%d"))
            missing = sorted(set(all_dates.strftime("%Y-%m-%d")) - matched_dates)
            result[name] = {
                "matched": len(matched_dates),
                "total": total,
                "coverage": len(matched_dates) / total if total > 0 else 0.0,
                "missing_dates": missing,
                "nan_ratio": round(nan_ratio, 4),
            }
        return result

    # ── Champion 25 集成 (ENB=25 注入) ─────────────────────────────

    def list_champion_factors(self) -> list[str]:
        """返回 ENB=25 因子集名字列表 (按 docs/research/factor_dedup_25_champions_20260722.md 顺序).

        来源: analysis_v2/core/champion_set.CHAMPION_25.
        """
        # 延迟 import 避免循环依赖
        from analysis_v2.core.champion_set import CHAMPION_25

        return [c["name"] for c in CHAMPION_25]

    def load_champion_panel(
        self,
        start: str,
        end: str,
        min_pct: float = 0.1,
        registered: set[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """批量加载 25 champion 因子面板.

        Args:
            start, end: 日期范围 YYYY-MM-DD
            min_pct: 至少多少比例日期有数据 (默认 10%)
            registered: 已注册因子名集合，传入则只保留交集（推荐）；
                        None=不按注册状态过滤，硬返回 25 个（部分可能无数据）。
                        名单从 `factors.champion_set_filter.registered_factors()`
                        取——本模块在 Layer 0，不能自己去 import factors
                        （2026-08-15 由 only_registered: bool 改成注入）。

        Returns:
            {factor_name: DataFrame(date×symbol)}, 只包含通过可用性过滤的因子
        """
        from analysis_v2.core.champion_set import CHAMPION_25

        names = [c["name"] for c in CHAMPION_25]
        if registered is not None:
            names = [n for n in names if n in registered]
        # list_available 内置了 min_pct 过滤; 直接复用
        available = set(self.list_available(start, end, min_pct=min_pct))
        names = [n for n in names if n in available]
        if not names:
            return {}
        return self.get_many(names, start, end, return_format="dict")

    def champion_coverage_report(self, start: str, end: str) -> pd.DataFrame:
        """25 champion 因子在日期范围内的覆盖度报告.

        Returns:
            DataFrame[factor, family, ic, ir, n_obs, coverage, missing_pct]
        """
        # 延迟 import
        from analysis_v2.core.champion_set import CHAMPION_25, family_of

        avail = set(self.list_available(start, end, min_pct=0.05))
        rows = []
        for c in CHAMPION_25:
            name = c["name"]
            rows.append(
                {
                    "factor": name,
                    "family": family_of(name) or "?",
                    "ic": c.get("ic"),
                    "ir": c.get("ir"),
                    "cluster_size": c.get("cluster_size"),
                    "available": name in avail,
                    "doc_ic_note": c.get("note", ""),
                }
            )
        return pd.DataFrame(rows)

    # ── 行情面板加载 ────────────────────────────────────────────

    def load_market_panel(
        self,
        start: str | None,
        end: str | None,
        columns: list[str] | None = None,
        min_symbols: int = 500,
    ) -> dict[str, pd.DataFrame]:
        """加载行情面板（OHLCV 等），返回 {column: DataFrame(date×symbol)}。

        用于「需要原始 OHLCV / turnover / volume 时」的统一入口，比如因子计算、
        信号生成、回测起价的 close 面板。若你只需要日收益率序列，应该改用
        ``daily_returns()`` —— 它读 stock_daily 中的 change_pct 列，避免重复扫
        描 daily 目录；也避免 close→shift 重算导致的除权除息口径不一致。

        Args:
            start, end: 日期范围，格式 YYYY-MM-DD
            columns: 需要加载的列。默认
                ["close","open","high","low","volume","amount","turnover_rate"]
            min_symbols: 每日最少股票数，低于此丢弃

        Returns:
            {col: DataFrame(date×symbol)}
        """
        if columns is None:
            columns = [
                "close",
                "open",
                "high",
                "low",
                "volume",
                "amount",
                "turnover_rate",
            ]

        base = self._cache_dir / "market_data" / "daily" / "stock_daily"
        if not base.exists():
            try:
                ds = self._current_source()
                if ds is not None and hasattr(ds, "get_market_panels"):
                    res = ds.get_market_panels(start=start, end=end, columns=columns)
                    if isinstance(res, dict) and len(res) > 0:
                        return res
            except Exception:
                logger.debug("Market fallback failed", exc_info=True)
            logger.warning("Market data not found at %s", base)
            return {}

        s_dt = pd.to_datetime(start) if start is not None else pd.Timestamp.min
        e_dt = pd.to_datetime(end) if end is not None else pd.Timestamp.max
        records = []

        # 1) Coarse bucket parquet files directly under stock_daily/
        for fp in sorted(f for f in base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
            try:
                need = list(dict.fromkeys(["date", "symbol", *columns]))
                try:
                    df = pd.read_parquet(fp, columns=list(dict.fromkeys([*need, "adjust"])))
                except Exception:
                    df = pd.read_parquet(fp, columns=need)
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df[(df["date"] >= s_dt) & (df["date"] <= e_dt)]
                if not df.empty:
                    df["symbol"] = df["symbol"].str.lower()
                    records.append(df)
            except Exception:
                continue

        # 2) Legacy Hive date=* partitions
        for pdir in sorted(base.glob("date=*")):
            try:
                dt = pd.to_datetime(pdir.name.replace("date=", ""))
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue
            for fp in pdir.glob("*.parquet"):
                try:
                    need = list({*columns, "symbol"})
                    try:
                        df = pd.read_parquet(fp, columns=[*need, "adjust"])
                    except Exception:
                        df = pd.read_parquet(fp, columns=need)
                    df["date"] = dt
                    df["symbol"] = df["symbol"].str.lower()
                    records.append(df)
                    break
                except Exception:
                    continue

        if not records:
            logger.warning("No market data loaded from %s (%s → %s)", base, start, end)
            return {}

        raw = pd.concat(records, ignore_index=True)
        raw["date"] = pd.to_datetime(raw["date"])

        # Bug fix (2026-07-25): 部分分区被 sync 写成每股 3 行 (adjust =
        # none/hfq/qfq 三个复权变体)。下游 pivot aggfunc="first" 依赖行序，
        # 偶发选中 hfq (价格×1e4) / 错尺度 qfq 行 → close 面板出现 1000x 尖刺，
        # IC (rank) 不受影响但 spread/turnover/score 全被污染。
        # 这里确定性去重：优先未复权 'none'，其次 'qfq'，最后 'hfq'。
        if "adjust" in raw.columns:
            _adj_priority = {"none": 0, "qfq": 1, "hfq": 2}
            raw["_adj_rank"] = (
                raw["adjust"].astype(str).str.lower().map(_adj_priority).fillna(3)
            )
            raw = raw.sort_values("_adj_rank", kind="stable")
            raw = raw.drop_duplicates(subset=["date", "symbol"], keep="first")
            raw = raw.drop(columns=["_adj_rank"])

        panels = {}
        for col in columns:
            if col not in raw.columns:
                logger.debug("Column '%s' not in market data, skipping", col)
                continue
            panel = raw.pivot_table(
                index="date",
                columns="symbol",
                values=col,
                aggfunc="first",
            )
            panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
            # 低质量日期过滤
            bad = [dt for dt in panel.index if panel.loc[dt].notna().sum() < min_symbols]
            if bad:
                panel = panel.drop(index=bad)
            panels[col] = panel

        logger.info(
            "Loaded market panel: %d columns, %d dates, %d symbols",
            len(panels),
            len(panels.get("close", pd.DataFrame())),
            len(panels.get("close", pd.DataFrame()).columns),
        )
        return panels

    # ── Meta 面板加载 ────────────────────────────────────────────

    def load_meta_panel(
        self,
        table: str,
        start: str | None = None,
        end: str | None = None,
        ignore_partition: bool = True,
        partition_key: str = "date",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """加载 meta 数据面板（估值、行业等）。

        Args:
            table: 表名，例如 ``stock_valuation``、``industry``
            start, end: 日期范围，仅对 date-partitioned 表生效
            ignore_partition: True → 返回 {date: DataFrame}; False → 返回 Path
            partition_key: 分区键名，默认 ``date``；dividend 等用 ``ex_date``

        Returns:
            pd.DataFrame（快照型表）或 dict[str, pd.DataFrame]（按日期分区表）
        """
        # ── 尝试 meta/ 路径（fetch_date=latest 快照型） ──
        meta_base = self._cache_dir / "market_data" / "meta" / table
        if meta_base.exists():
            # 先看是不是 fetch_date 快照或粗粒度单文件 data.parquet
            if any(meta_base.glob("fetch_date=*")) or any(
                f for f in meta_base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
            ):
                return self._load_meta_snapshot(meta_base, table)
            # 否则按自定义 partition_key 走日期分区
            if ignore_partition:
                return self._load_meta_partitions(
                    meta_base,
                    start,
                    end,
                    table,
                    partition_key=partition_key,
                )
            return meta_base  # type: ignore[return-value]

        # ── 尝试 daily/ 路径（date= 分区型） ──
        daily_base = self._cache_dir / "market_data" / "daily" / table
        if daily_base.exists():
            if ignore_partition:
                return self._load_meta_partitions(
                    daily_base,
                    start,
                    end,
                    table,
                    partition_key=partition_key,
                )
            return daily_base  # type: ignore[return-value]

        # ── Fallback: 从当前 DataSourceContext 获取（解除对本地 data_cache 硬编码路径的依赖）──
        try:
            ds = self._current_source()
            if ds is not None and hasattr(ds, "get_meta_panel"):
                res = ds.get_meta_panel(
                    table,
                    start=start,
                    end=end,
                    ignore_partition=ignore_partition,
                )
                if isinstance(res, dict) and len(res) > 0:
                    return res
                if isinstance(res, pd.DataFrame) and not res.empty:
                    return res
        except Exception:
            logger.debug("Metadata fallback failed", exc_info=True)

        logger.warning(
            "Meta table '%s' not found at %s or %s", table, meta_base, daily_base
        )
        return pd.DataFrame()

    def _load_meta_snapshot(
        self,
        base: Path,
        table: str,
    ) -> pd.DataFrame:
        """加载单快照 meta 表（例如 industry 的 fetch_date=latest）。"""
        dirs = sorted(base.glob("fetch_date=*"))
        if dirs:
            latest = dirs[-1]
            parquets = sorted(latest.glob("*.parquet"))
            source_label = latest.name
        else:
            parquets = sorted(
                f for f in base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
            )
            source_label = parquets[-1].name if parquets else ""
        if not parquets:
            return pd.DataFrame()
        try:
            df = pd.read_parquet(parquets[-1])
            if "symbol" in df.columns:
                df["symbol"] = df["symbol"].str.lower()
            logger.info(
                "Loaded meta snapshot '%s': %d rows from %s",
                table,
                len(df),
                source_label,
            )
            return df
        except Exception as e:
            logger.warning("Failed to load meta snapshot '%s': %s", table, e)
            return pd.DataFrame()

    def _load_meta_partitions(
        self,
        base: Path,
        start: str | None,
        end: str | None,
        table: str,
        partition_key: str = "date",
    ) -> dict[str, pd.DataFrame]:
        """加载按日期分区的 meta 表，返回 {date_str: DataFrame}。"""
        s_dt = pd.to_datetime(start) if start else pd.Timestamp.min
        e_dt = pd.to_datetime(end) if end else pd.Timestamp.max
        result = {}
        for pdir in sorted(base.glob(f"{partition_key}=*")):
            try:
                dt_str = pdir.name.replace(f"{partition_key}=", "")
                dt = pd.to_datetime(dt_str)
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue
            for fp in pdir.glob("*.parquet"):
                try:
                    df = pd.read_parquet(fp)
                    if "symbol" in df.columns:
                        df["symbol"] = df["symbol"].str.lower()
                    result[dt_str] = df
                    break
                except Exception:
                    continue
        logger.info(
            "Loaded meta partitions '%s': %d dates (sample: %s)",
            table,
            len(result),
            base,
        )
        return result

    # ── Internal: 因子面板加载 ─────────────────────────────────────

    def _load_panels(
        self, start: str, end: str, factors: list[str] | None = None
    ) -> dict[str, pd.DataFrame]:
        """加载并缓存因子面板（质量检查自动执行）。

        Args:
            start, end: 日期范围，格式 YYYY-MM-DD
            factors: 需要加载的因子列表。None 表示加载全部。
        """
        factor_set = set(factors) if factors is not None else None
        if factor_set:
            cache_key = f"sub|{start}|{end}|{'|'.join(sorted(factor_set))}"
        else:
            cache_key = f"panels|{start}|{end}"
        if cache_key in self._panels_cache:
            # LRU 命中：移到末尾（最近使用）
            self._panels_cache.move_to_end(cache_key)
            return self._panels_cache[cache_key]

        t0 = time.time()
        s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)

        date_dirs = self._scan_date_dirs(s_dt, e_dt)
        if not date_dirs:
            logger.warning("No factor directories for %s → %s", start, end)
            return {}

        all_merged = []
        for d in date_dirs:
            merged = self._load_date_parquet(d, factors=factor_set)
            if merged is not None:
                all_merged.append(merged)

        if not all_merged:
            return {}

        raw = pd.concat(all_merged, ignore_index=True)
        raw["symbol"] = raw["symbol"].str.lower()
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw.sort_values(["date", "symbol"])

        n_dates = raw["date"].nunique()
        n_symbols = raw["symbol"].nunique()

        # 选择性加载跳过质量检查（子集数据不足以做平板/零值检测）
        if factor_set is None:
            # 质量检查：平板日期
            flat = self._detect_flat_dates(date_dirs)
            if flat:
                logger.warning("Flat dates removed: %s .. %s", flat[0], flat[-1])
                raw = raw[~raw["date"].isin(pd.to_datetime(flat))]

            # 质量检查：零值日期
            zero = self._detect_zero_dates(raw)
            if zero:
                logger.warning("Zero dates removed: %s", zero)
                raw = raw[~raw["date"].isin(pd.to_datetime(zero))]

        # 构建面板
        panels = self._build_panels(raw, factors=factor_set)
        del raw  # 释放中间数据（约 17 GB）

        # 克隆日期检查只在全量加载时做
        if factor_set is None:
            clones = self._find_clone_dates(panels)
            if clones:
                logger.warning("Clone dates removed: %d dates", len(clones))
                for key in list(panels.keys()):
                    panels[key] = panels[key][
                        ~panels[key].index.isin(pd.to_datetime(clones))
                    ]

        logger.info(
            "Loaded %d factor panels, %d dates, %d symbols (%.1fs)",
            len(panels),
            n_dates,
            n_symbols,
            time.time() - t0,
        )

        self._panels_cache[cache_key] = panels
        # LRU 淘汰：超出容量则弹出最旧条目
        while len(self._panels_cache) > self._panels_cache_maxsize:
            self._panels_cache.popitem(last=False)
        return panels

    def _scan_date_dirs(
        self,
        s_dt: pd.Timestamp,
        e_dt: pd.Timestamp,
    ) -> list[Path]:
        """扫描日期范围内的因子缓存目录。

        结果按 (s_dt, e_dt) 缓存在实例上，避免每次 get() 都重新 glob。
        """
        cache_key = (s_dt, e_dt)
        cached = self._scan_cache.get(cache_key)
        if cached is not None:
            return cached

        base = self._cache_dir / "factors"
        if not base.exists():
            logger.warning("Factor cache not found at %s", base)
            return []
        dirs = []
        for yr in range(s_dt.year, e_dt.year + 1):
            yr_dir = base / str(yr)
            if not yr_dir.is_dir():
                continue
            for subdir in sorted(yr_dir.iterdir()):
                if not subdir.is_dir():
                    continue
                try:
                    dt = pd.to_datetime(subdir.name)
                    if s_dt <= dt <= e_dt:
                        dirs.append(subdir)
                except Exception:
                    continue
        self._scan_cache[cache_key] = dirs
        return dirs

    def _load_date_parquet(
        self, d: Path, factors: set[str] | None = None
    ) -> pd.DataFrame | None:
        """加载一个日期目录下的所有 parquet 文件并合并。

        Args:
            d: 日期目录路径
            factors: 需要加载的因子列集合。None 表示加载全部。
        """
        if factors is not None:
            parquets = self._load_date_parquet_with_index(d, factors)
        else:
            parquets = sorted(d.glob("factors_*.parquet"))
        if not parquets:
            # Even if no regular factor files match, check consolidated_v3
            if factors is not None:
                v3_df = self._try_consolidated_v3_fallback(d, factors)
                if v3_df is not None:
                    return v3_df
            return None

        dfs = []
        for fp in parquets:
            try:
                if factors is not None:
                    schema = pq.read_schema(fp)
                    avail_cols = {f.name for f in schema}
                    data_cols = avail_cols - {"date", "symbol"}
                    # 精确命中 + 大小写不敏感 fallback (talib 早期 mixed-case 入库):
                    #   1) factors 中精确匹配 data_cols 的, 直接采用
                    #   2) 剩余未命中的, 走 lower() 匹配 mixed-case 列
                    # 两路都做列剪枝, 只读请求的列, 不读整个 parquet 文件
                    exact = factors & data_cols
                    real_cols: set[str] = set(exact)
                    remaining = factors - exact
                    if remaining:
                        avail_lower = {c.lower(): c for c in data_cols}
                        for f in remaining:
                            rc = avail_lower.get(f.lower())
                            if rc is not None:
                                real_cols.add(rc)
                    if not real_cols:
                        continue
                    cols = ["date", "symbol", *sorted(real_cols)]
                    df = pd.read_parquet(fp, columns=cols)
                    # mixed-case 列名规范成小写, 与后期 reg 期望一致
                    rename_map = {
                        rc: rc.lower() for rc in real_cols if rc != rc.lower()
                    }
                    if rename_map:
                        df = df.rename(columns=rename_map)
                else:
                    df = pd.read_parquet(fp)
                    # 全量加载也做大小写规范化（talib_RSI_14 → talib_rsi_14）
                    talib_rename = {
                        c: c.lower()
                        for c in df.columns
                        if c.startswith("talib_") and c != c.lower()
                    }
                    if talib_rename:
                        df = df.rename(columns=talib_rename)
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                if "symbol" in df.columns:
                    df["symbol"] = df["symbol"].astype(str).str.lower()
                dfs.append(df)
            except Exception as e:
                logger.debug("  skip %s: %s", fp.name, e)

        if not dfs:
            # Even if all regular factor files were skipped, try consolidated_v3 fallback
            # before giving up (e.g. vol_60d exists only in consolidated_v3)
            if factors is not None:
                v3_df = self._try_consolidated_v3_fallback(d, factors)
                if v3_df is not None:
                    return v3_df
            return None

        merged = dfs[0]
        for df in dfs[1:]:
            existing = set(merged.columns) - {"date", "symbol"}
            overlap = existing & (set(df.columns) - {"date", "symbol"})
            if overlap:
                df = df.drop(columns=list(overlap))
            merged = merged.merge(df, on=["date", "symbol"], how="outer")

        # After merging regular factor files, check consolidated_v3 for any
        # remaining unfound factors (e.g., aroon_*, bbic, cci_* etc.)
        if factors is not None:
            existing_cols = set(merged.columns) - {"date", "symbol"}
            still_missing = factors - existing_cols
            if still_missing:
                v3_df = self._try_consolidated_v3_fallback(d, still_missing)
                if v3_df is not None:
                    merged = merged.merge(v3_df, on=["date", "symbol"], how="outer")
                    logger.debug(
                        "V3 merge: added %d missing cols from consolidated_v3",
                        len(set(v3_df.columns) - {"date", "symbol"}),
                    )

        return merged

    def _build_column_index(self, first_dir: Path) -> None:
        """扫描一个日期目录，构建列名→文件类型索引。"""
        index: dict[str, str] = {}
        for fp in sorted(first_dir.glob("factors_*.parquet")):
            try:
                schema = pq.read_schema(fp)
                ftype = fp.name.replace(".parquet", "")
                for field in schema:
                    col = field.name.lower()
                    if col in ("date", "symbol"):
                        continue
                    if col not in index:
                        index[col] = ftype
            except Exception:
                continue
        self._column_file_index = index
        logger.info(
            "Built column index: %d cols in %d file types",
            len(index),
            len(set(index.values())),
        )

    def _load_date_parquet_with_index(self, d: Path, factors: set[str]) -> list[Path]:
        """用列索引快速定位因子文件，避免逐文件扫描 schema。

        索引在首个日期目录构建后复用于整个区间。若请求的因子有任一不在索引中
        （可能构建索引的那天恰好缺该因子的文件），索引对本次请求不完整，退化为
        全量 glob 扫描——否则该因子会在整个日期区间被静默漏读。
        """
        if self._column_file_index is None:
            self._build_column_index(d)
        assert self._column_file_index is not None
        matched_types: set[str] = set()
        for f in factors:
            ft = self._column_file_index.get(f) or self._column_file_index.get(
                f.lower()
            )
            if ft is None:
                # 索引缺该因子 → 不可信，全量扫描保证不漏
                return sorted(d.glob("factors_*.parquet"))
            matched_types.add(ft)
        if not matched_types:
            return sorted(d.glob("factors_*.parquet"))
        return [
            fp
            for fp in sorted(d.glob("factors_*.parquet"))
            if fp.name.replace(".parquet", "") in matched_types
        ]

    def _build_panels(
        self,
        raw: pd.DataFrame,
        factors: set[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """从合并后数据构建 {name: DataFrame(date×symbol)} 字典。

        别名解析：如果请求的因子名不在数据列中，尝试 _FACTOR_ALIASES
        映射到规范列名再加载（如 vol_60d → volatility_60）。

        Args:
            raw: 合并后的长表, 至少含 date / symbol 列 + 任意因子列
            factors: 仅构建这些因子对应的面板（大小写不敏感）; None 表示全部
        """
        panels: dict[str, pd.DataFrame] = {}
        factor_cols = [c for c in raw.columns if c not in ("date", "symbol")]
        if factors is not None:
            wanted_lower = {f.lower() for f in factors}
            # Include alias canonical names in wanted set
            alias_canonical_lower = set()
            for f in factors:
                canon = _FACTOR_ALIASES.get(f)
                if canon is not None:
                    alias_canonical_lower.add(canon.lower())
            wanted_lower |= alias_canonical_lower
            factor_cols = [c for c in factor_cols if c.lower() in wanted_lower]
        for col in factor_cols:
            try:
                panel = raw.pivot_table(
                    index="date",
                    columns="symbol",
                    values=col,
                    aggfunc="first",
                )
                panel = panel.apply(pd.to_numeric, errors="coerce")
                panel.index = pd.to_datetime(panel.index)
                panel = panel.sort_index()
                panels[col] = panel
            except Exception:
                continue
        # Alias resolution: if a requested factor is not in panels but its
        # alias canonical name is, add it under the requested name
        if factors is not None:
            for f in factors:
                if f not in panels or panels[f].empty:
                    canon = _FACTOR_ALIASES.get(f)
                    if canon is not None and canon in panels:
                        panels[f] = panels[canon]
        return panels

    # ── 质量检查 ──────────────────────────────────────────────────

    def _detect_flat_dates(
        self,
        date_dirs: list[Path],
        n_consecutive: int = 3,
    ) -> list[str]:
        """检测平板日期：连续 *n_consecutive* 天截面均值完全一致。

        仅当 ≥2 个核心源同时平板才标记。
        """
        sources = [
            "factors_financial.parquet",
            "factors_risk_factors.parquet",
            "factors_sentiment.parquet",
            "factors_volume.parquet",
            "factors_technical.parquet",
        ]

        source_hashes: dict[str, dict[str, str]] = {s: {} for s in sources}

        for d in date_dirs:
            ds = d.name
            for src in sources:
                fp = d / src
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp)
                    num_cols = [
                        c
                        for c in df.columns
                        if df[c].dtype in ("float64", "float32", "int64", "int32")
                        and c not in ("symbol", "date")
                    ]
                    if not num_cols:
                        continue
                    means = tuple(
                        round(float(df[c].dropna().mean()), 8) for c in num_cols
                    )
                    source_hashes[src][ds] = hashlib.md5(
                        str(means).encode()
                    ).hexdigest()
                except Exception:
                    continue

        source_flat: dict[str, set[str]] = {s: set() for s in sources}
        for src in sources:
            daily = source_hashes[src]
            sorted_dates = sorted(daily.keys())
            cur: list[str] = []
            prev_h = None
            for ds in sorted_dates:
                h = daily[ds]
                if h == prev_h and prev_h is not None:
                    cur.append(ds)
                else:
                    if len(cur) >= n_consecutive:
                        source_flat[src].update(cur)
                    cur = [ds]
                prev_h = h
            if len(cur) >= n_consecutive:
                source_flat[src].update(cur)

        # 仅当 ≥2 个核心源同时平板
        core = [
            "factors_financial.parquet",
            "factors_sentiment.parquet",
            "factors_volume.parquet",
        ]
        flat_dates = set()
        for ds in set().union(*source_flat.values()):
            n_core_flat = sum(1 for s in core if ds in source_flat[s])
            if n_core_flat >= 2:
                flat_dates.add(ds)

        return sorted(flat_dates)

    @staticmethod
    def _detect_zero_dates(raw: pd.DataFrame) -> list[str]:
        """检测全零值日期。"""
        if raw.empty or "date" not in raw.columns:
            return []
        num_cols = [
            c
            for c in raw.columns
            if c not in ("date", "symbol")
            and raw[c].dtype in ("float64", "float32", "int64", "int32")
        ]
        if not num_cols:
            return []
        grouped = raw.groupby("date")[num_cols].sum()
        all_zero = grouped[(grouped.abs() < 1e-10).all(axis=1)]
        return [str(dt.date()) for dt in all_zero.index]

    def _find_clone_dates(
        self,
        panels: dict[str, pd.DataFrame],
        match_frac: float = 0.95,
    ) -> list[str]:
        """检测连续克隆日期：相邻日期 ≥95% 的因子截面均值一致。"""
        if not panels:
            return []
        first = next(iter(panels))
        all_dates = panels[first].index.sort_values()
        if len(all_dates) < 2:
            return []
        clones = []
        for i in range(len(all_dates) - 1):
            curr_dt, next_dt = all_dates[i], all_dates[i + 1]
            n_match = n_check = 0
            for panel in panels.values():
                if curr_dt not in panel.index or next_dt not in panel.index:
                    continue
                n_check += 1
                c_mean = float(panel.loc[curr_dt].dropna().mean())
                n_mean = float(panel.loc[next_dt].dropna().mean())
                if abs(c_mean - n_mean) < 1e-10:
                    n_match += 1
            if n_check >= 5 and (n_match / n_check) >= match_frac:
                clones.append(str(next_dt.date()))
        return sorted(set(clones))

    # ── Forward-fill with gap guard ────────────────────────────────

    @staticmethod
    def _forward_fill(
        panel: pd.DataFrame,
        start: str,
        end: str,
        max_gap: int = 5,
    ) -> pd.DataFrame:
        """前向填充，超出 *max_gap* 天的填充值置为 NaN。"""
        target = pd.date_range(start=start, end=end, freq="D")
        target = target[target.dayofweek < 5]
        if panel.empty:
            return panel.reindex(target)

        all_dates = panel.index.union(target)
        filled = panel.reindex(all_dates)
        valid = filled.notna()
        filled = filled.ffill()

        all_series = pd.Series(index=all_dates, data=all_dates)
        for col in filled.columns:
            col_valid = valid[col]
            if not col_valid.any():
                continue
            last_valid = all_series.where(col_valid).ffill()
            gap_days = (all_series - last_valid).dt.days.fillna(max_gap + 1)
            gap_days[col_valid] = 0
            over_limit = gap_days > max_gap
            if over_limit.any():
                filled.loc[over_limit, col] = np.nan

        return filled.reindex(target)

    # ── OHLCV fallback ────────────────────────────────────────────

    def _ohlcv_fallback(
        self,
        name: str,
        start: str,
        end: str,
    ) -> pd.DataFrame | None:
        """从行情/meta 数据加载缺失因子的回退。

        当前支持的 fallback 路径：
        - stock_valuation 表列名映射（pb_ratio, pe_ratio, market_cap 等）
        - stock_daily 列名映射（turnover_rate, volume, amount 等）
        """
        _FALLBACK_TABLES: dict[str, tuple[str, str]] = {
            "pb_ratio": ("stock_valuation", "pb_ratio"),
            "pe_ratio": ("stock_valuation", "pe_ratio"),
            "pe_ttm": ("stock_valuation", "pe_ttm"),
            "ps_ratio": ("stock_valuation", "ps_ratio"),
            "pcf_ratio": ("stock_valuation", "pcf_ratio"),
            "peg_ratio": ("stock_valuation", "peg_ratio"),
            "dv_ttm": ("stock_valuation", "dv_ttm"),
            "dv_ratio": ("stock_valuation", "dv_ratio"),
            "market_cap": ("stock_valuation", "market_cap"),
            "circulating_market_cap": ("stock_valuation", "circulating_market_cap"),
            "circulating_cap": ("stock_valuation", "circulating_cap"),
            "turnover_rate": ("stock_daily", "turnover_rate"),
            "volume": ("stock_daily", "volume"),
            "amount": ("stock_daily", "amount"),
            "amplitude": ("stock_daily", "amplitude"),
        }
        table_info = _FALLBACK_TABLES.get(name)
        if table_info is not None:
            table_name, col = table_info
            try:
                panel = self.load_meta_panel(table_name, start=start, end=end)
            except Exception as e:
                logger.warning(
                    "OHLCV fallback: load_meta_panel(%s) failed for '%s': %s",
                    table_name,
                    name,
                    e,
                )
                return None
            # isinstance 必须先判：load_meta_panel 可能返回 DataFrame，
            # 此时 `not panel` 会抛 "truth value of DataFrame is ambiguous"。
            if not isinstance(panel, dict) or not panel:
                return None
            rows = []
            for dt_, sub in panel.items():
                if col not in sub.columns:
                    continue
                sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
                row = sub_dedup.set_index("symbol")[col]
                row.name = pd.to_datetime(dt_)
                rows.append(row)
            if not rows:
                logger.info(
                    "OHLCV fallback: '%s' has no rows from %s.%s",
                    name,
                    table_name,
                    col,
                )
                return None
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            df.columns = df.columns.str.lower()
            logger.info(
                "OHLCV fallback: loaded '%s' from %s.%s — %d dates, %d symbols",
                name,
                table_name,
                col,
                len(df),
                len(df.columns),
            )
            return df
        logger.info(
            "OHLCV fallback: '%s' (%s → %s) — no fallback path configured",
            name,
            start,
            end,
        )
        return None

    # ── 工具 ──────────────────────────────────────────────────────

    @staticmethod
    def _to_multipanel(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """将 {name: DataFrame(date×symbol)} 转为 MultiIndex(date,symbol) × columns。"""
        if not panels:
            return pd.DataFrame()
        aligned = []
        for name, panel in panels.items():
            if panel.empty:
                continue
            stacked = panel.stack(future_stack=True).to_frame(name)
            aligned.append(stacked)
        if not aligned:
            return pd.DataFrame()
        result = pd.concat(aligned, axis=1)
        result.index.names = ["date", "symbol"]
        return result

    def _try_consolidated_v3_fallback(
        self,
        d: Path,
        factors: set[str],
    ) -> pd.DataFrame | None:
        """尝试从 consolidated_v3 加载因子列。

        先尝试原始名称，如果未找到则通过 _FACTOR_ALIASES 中的别名
        映射到规范名称再加载（如 vol_60d → volatility_60）。

        Returns:
            DataFrame(date, symbol, columns) 或 None（无匹配）
        """
        # 别名解析：将用户常用名映射到规范 parquet 列名
        resolved = set()
        for f in factors:
            resolved.add(f)
            canonical = _FACTOR_ALIASES.get(f)
            if canonical is not None:
                resolved.add(canonical)
        factors = resolved

        date_str = d.name  # e.g. "2026-01-05"
        year = date_str[:4]
        cons_path = (
            d.parent.parent
            / "consolidated_v3"
            / year
            / f"factors_{date_str.replace('-', '')}.parquet"
        )
        if not cons_path.exists():
            return None
        try:
            schema = pq.read_schema(cons_path)
            avail_cols = {f.name for f in schema}
            data_cols = avail_cols - {"date", "symbol"}
            exact = factors & data_cols
            real_cols: set[str] = set(exact)
            remaining = factors - exact
            if remaining:
                avail_lower = {c.lower(): c for c in data_cols}
                for f in remaining:
                    rc = avail_lower.get(f.lower())
                    if rc is not None:
                        real_cols.add(rc)
            if not real_cols:
                return None
            cons_cols = ["date", "symbol", *sorted(real_cols)]
            cons_df = pd.read_parquet(cons_path, columns=cons_cols)
            if "date" in cons_df.columns:
                cons_df["date"] = pd.to_datetime(cons_df["date"])
            if "symbol" in cons_df.columns:
                cons_df["symbol"] = cons_df["symbol"].astype(str).str.lower()
            rename_map = {rc: rc.lower() for rc in real_cols if rc != rc.lower()}
            if rename_map:
                cons_df = cons_df.rename(columns=rename_map)
            logger.debug(
                "V3 fallback: loaded %d cols from %s", len(real_cols), cons_path.name
            )
            return cons_df
        except Exception as e:
            logger.debug("V3 fallback error for %s: %s", cons_path, e)
            return None

    # ── 工具 ──────────────────────────────────────────────────────
