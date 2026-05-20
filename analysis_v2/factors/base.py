"""
因子计算基类与注册表
"""

from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import ast
from typing import TYPE_CHECKING, Any, TypeVar, overload

import contextlib
import contextvars
import numpy as np
import pandas as pd

# 线程本地上下文：防止 nested ThreadPool （Phase 2 → FactorRegistry → FactorBase 三层嵌套）
_in_batch_compute = threading.local()

from analysis_v2.core.config import DEFAULT_COUNT

from .context import DataContext
from .expression.evaluator import build_context, evaluate_expression
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import CodeType

logger = logging.getLogger(__name__)


def _normalize_index_daily_to_series(
    idf: pd.DataFrame | None, field: str
) -> pd.Series | None:
    """指数日线 → DatetimeIndex 排序后的 float Series（列名为 field）。"""
    if idf is None or getattr(idf, "empty", True):
        return None
    if field not in idf.columns:
        return None
    if isinstance(idf.index, pd.DatetimeIndex):
        ix = pd.to_datetime(idf.index, errors="coerce")
        return pd.Series(idf[field].astype(float).values, index=ix).sort_index()
    if "date" in idf.columns:
        ix = pd.to_datetime(idf["date"], errors="coerce")
        return pd.Series(idf[field].astype(float).values, index=ix).sort_index()
    return None


def _load_index_field_series_batch(
    data_source: Any,
    index_code: str,
    field: str,
    *,
    start_date: str | None,
    end_date: str | None,
    fetch_count: int,
) -> pd.Series | None:
    idx = str(index_code).strip()
    if not idx:
        return None
    if start_date and end_date:
        idf = data_source.get_index_daily(
            idx, start_date=start_date, end_date=end_date
        )
    else:
        nc = max(int(fetch_count or 300) + 400, 300)
        idf = data_source.get_index_daily(idx, end_date=end_date, count=nc)
    return _normalize_index_daily_to_series(idf, field)


def _process_batch(
    symbols: list[str], factor_name: str, end_date: str | None, kwargs: dict
) -> dict:
    """
    多进程批处理入口（顶层函数，pickle 可序列化）

    在子进程中重新初始化数据源，逐个计算因子并返回结果字典。
    """
    from analysis_v2.data.abstract_data_source import DataSourceContext

    _ds = DataSourceContext.get_data_source()
    DataSourceContext.set_data_source(_ds)

    # 延迟导入避免顺序问题
    from .base import FactorRegistry

    results = {}
    for sym in symbols:
        try:
            # FactorRegistry.get() 返回的是已创建好的实例
            factor_inst = FactorRegistry.get(factor_name)
            result = factor_inst.compute(sym, end_date=end_date, **kwargs)
            results[sym] = result
        except API_EXCEPTIONS:
            results[sym] = pd.Series(dtype=float)
    return results


class FactorBase(ABC):
    """
    因子基类

    大量工程因子（表达式、宏观族等）可**仅**继承本类并实现 ``compute``，与
    统一 ``Factor`` + ``evaluate`` 路线并存，并非「漏迁」。

    所有因子都应继承此类并实现 compute 方法。

    使用示例:
        @FactorRegistry.register("ma_5", aliases=["MA5"])
        class MA5Factor(FactorBase):
            name = "ma_5"
            category = "technical"
            description = "5日移动平均线"

            def compute(self, symbol, end_date=None, **kwargs):
                from ..data import get_stock_daily
                from ..indicators import ma
                df = get_stock_daily(symbol, end_date=end_date, count=DEFAULT_COUNT)
                return ma(df['close'], 5)
    """

    name: str = ""
    category: str = ""
    description: str = ""
    # 详细说明：经济含义、数据口径、符号约定、缺失与局限等（用于展示/文档化；description 保持简短不变）
    detail: str = ""
    aliases: list[str] | None = None

    # 最小数据行数：compute_batch 预检过滤，行数不足的 symbol 直接跳过不派发到线程池
    # 0 表示不检查（默认）。设置此值可避免大量 symbol 空跑线程池的开销。
    min_data_count: int = 0

    # 因子需要的最小历史天数（含 warmup）。
    # PanelStore 会取全量因子 max(min_history) + WARMUP_MARGIN 来加载面板。
    # 各因子覆盖此值 = 实际需要的 rolling 窗口。
    # 例如 MA20 -> 20, Vol250 -> 250, Sharpe60 -> 60, 52Week -> 250
    min_history: int = 0

    # 统一错误处理策略: "strict" 严格模式, "tolerant" 容错模式(默认)
    error_policy: str = "strict"

    @abstractmethod
    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series | pd.DataFrame:
        """
        计算因子值 — 时序计算，只负责单股/单时间序列

        注意: 此方法只做时序计算，不涉及截面操作（如中性化、排名等）。
        截面处理由 FactorPipeline 统一负责。

        Args:
            symbol: 股票代码
            end_date: 结束日期
            **kwargs: 其他参数

        Returns:
            因子值序列，索引为日期

        Raises:
            根据 error_policy 决定: strict 时抛出异常, tolerant 时返回空 Series
        """

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        use_process: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        批量计算因子值（默认实现为循环调用 compute）
        子类可重写此方法以利用数据源的批量获取能力进行优化。

        错误处理策略由 error_policy 类属性控制:
            - "strict":   任何错误直接 raise，中断整个批量计算
            - "tolerant": 单股错误记录日志，继续计算其他股票，返回空值占位

        Args:
            symbols: 股票代码列表
            end_date: 结束日期
            serial: True 时顺序执行（避免嵌套线程池 GIL 竞争）
            **kwargs: 其他参数

        Returns:
            因子值矩阵 (index=Date, columns=Symbols)
            如果因子返回 DataFrame（如 macd, kdj, boll, adx），会展开为多列
        """
        start_date_str = kwargs.pop("start_date", None)
        if start_date_str and "count" not in kwargs:
            start = pd.Timestamp(start_date_str)
            end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            estimated_trading_days = max(int((end - start).days * 0.7), 252)
            kwargs["count"] = estimated_trading_days * 4

        computed = {}
        errors = []
        error_lock = threading.Lock()
        from analysis_v2.data.abstract_data_source import DataSourceContext

        _main_ds = DataSourceContext.get_data_source()

        def _compute_one(sym: str):
            try:
                DataSourceContext.set_data_source(_main_ds)
                return sym, self.compute(sym, end_date=end_date, **kwargs), None
            except API_EXCEPTIONS as e:
                with error_lock:
                    errors.append({"symbol": sym, "error": str(e)})
                return sym, pd.Series(dtype=float), e

        if not serial and len(symbols) > 8:
            with contextlib.suppress(TypeError, ValueError):
                self.data_source.get_stock_daily(
                    symbols,
                    end_date=end_date,
                    count=kwargs.get("count"),
                )

        # 数据量预检：min_data_count > 0 时快速检查缓存，跳过数据不足的 symbol
        min_count = self.min_data_count
        if min_count > 0:
            sufficient = []
            _ds = self.data_source
            for sym in symbols:
                df = _ds.get_stock_daily(sym, end_date=end_date)
                if df is not None and not df.empty and len(df) >= min_count:
                    sufficient.append(sym)
                else:
                    computed[sym] = pd.Series(dtype=float)
            if len(sufficient) < len(symbols):
                logger.info(
                    "      %s: pre-filter %d→%d symbols (need ≥%d rows)",
                    self.name,
                    len(symbols),
                    len(sufficient),
                    min_count,
                )
                if not sufficient:
                    return pd.DataFrame()
                symbols = sufficient

        # 防止 nested ThreadPool：已在 batch compute 中时退化为 serial
        already_in_batch = getattr(_in_batch_compute, "active", False)
        if serial or already_in_batch:
            for i, s in enumerate(symbols):
                sym, result, err = _compute_one(s)
                computed[sym] = result
                if (i + 1) % 100 == 0:
                    logger.info(
                        "      %s: %d/%d symbols done (%.0f%%)",
                        self.name,
                        i + 1,
                        len(symbols),
                        (i + 1) / len(symbols) * 100,
                    )
        else:
            workers = max(1, (os.cpu_count() or 8) // 2)
            _done_count = 0
            _done_lock = threading.Lock()

            if use_process:
                # 多进程模式：绕过 GIL，适合 CPU 密集型计算
                # 使用 spawn 避免子进程继承父进程状态
                import multiprocessing as mp

                ctx = mp.get_context("spawn")
                # 分批处理避免序列化开销
                batch_size = max(10, len(symbols) // workers)
                batches = [
                    symbols[i : i + batch_size]
                    for i in range(0, len(symbols), batch_size)
                ]

                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                    futures = {
                        ex.submit(_process_batch, b, self.name, end_date, kwargs): b
                        for b in batches
                    }
                    for fut in as_completed(futures):
                        batch_results = fut.result()
                        for sym, result in batch_results.items():
                            computed[sym] = result
                        with _done_lock:
                            _done_count += len(batch_results)
                            if _done_count % 100 == 0:
                                logger.info(
                                    "      %s: %d/%d symbols done (%.0f%%)",
                                    self.name,
                                    _done_count,
                                    len(symbols),
                                    _done_count / len(symbols) * 100,
                                )
            else:
                # 线程模式：适合 I/O 密集型
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = {ex.submit(_compute_one, s): s for s in symbols}
                    for fut in as_completed(futures):
                        sym, result, _err = fut.result()
                        computed[sym] = result
                        with _done_lock:
                            _done_count += 1
                            if _done_count % 100 == 0:
                                logger.info(
                                    "      %s: %d/%d symbols done (%.0f%%)",
                                    self.name,
                                    _done_count,
                                    len(symbols),
                                    _done_count / len(symbols) * 100,
                                )

        if self.error_policy == "strict" and errors:
            msg = f"Factor '{self.name}' compute failed: {errors[0]['error']}"
            raise FactorComputeError(msg)

        results = {}
        is_multi_col = False
        sub_columns = None

        for symbol, result in computed.items():
            if isinstance(result, pd.DataFrame) and not result.empty:
                if sub_columns is None:
                    sub_columns = result.columns.tolist()
                    is_multi_col = True
                if result.columns.tolist() != sub_columns:
                    continue
                for col in sub_columns:
                    if col not in results:
                        results[col] = {}
                    results[col][symbol] = result[col]
            elif isinstance(result, pd.Series):
                results[symbol] = result
            elif isinstance(result, pd.DataFrame):
                if result.empty:
                    results[symbol] = pd.Series(dtype=float)
                elif len(result.columns) == 1:
                    results[symbol] = result.iloc[:, 0]
                else:
                    results[symbol] = pd.Series(
                        result.iloc[:, 0].values, index=result.index
                    )
            elif hasattr(result, "values"):
                results[symbol] = pd.Series(result.values)
            else:
                results[symbol] = pd.Series(result)

        if errors and self.error_policy == "tolerant":
            error_count = len(errors)
            total_count = len(symbols)
            logger.warning(
                "Factor '%s' computed with %d/%d errors. First 3: %s",
                self.name,
                error_count,
                total_count,
                errors[:3],
            )
            if error_count > 3:
                logger.debug(
                    "Factor '%s' full error list (%d errors): %s",
                    self.name,
                    error_count,
                    errors,
                )

        def _filter_by_start(df: pd.DataFrame) -> pd.DataFrame:
            if start_date_str and not df.empty:
                try:
                    if df.index.inferred_type != "datetime64":
                        df.index = pd.to_datetime(df.index, errors="coerce")
                    start_ts = pd.Timestamp(start_date_str)
                    df = df.loc[df.index >= start_ts]
                except API_EXCEPTIONS:
                    pass
            return df

        if is_multi_col:
            frames = []
            for col_name, symbol_dict in results.items():
                df = pd.DataFrame(symbol_dict)
                dups = df.index.duplicated(keep="last")
                if dups.any():
                    logger.warning(
                        "Factor '%s' col '%s': dropping %d duplicate index entries",
                        self.name,
                        col_name,
                        dups.sum(),
                    )
                    df = df.loc[~dups]
                df.columns = [f"{col_name}_{c}" for c in df.columns]
                frames.append(df)
            result = pd.concat(frames, axis=1)
            return _filter_by_start(result)
        if not results:
            return pd.DataFrame()

        series_list = []
        for symbol, series in results.items():
            if isinstance(series, pd.Series):
                s = series.rename(symbol)
            else:
                s = pd.Series(series, name=symbol)
            dups = s.index.duplicated(keep="last")
            if dups.any():
                logger.warning(
                    "Factor '%s' symbol '%s': dropping %d duplicate index entries",
                    self.name,
                    symbol,
                    dups.sum(),
                )
                s = s[~dups]
            series_list.append(s)

        if not series_list:
            return pd.DataFrame()

        concatenated = pd.concat(series_list, axis=1, sort=False)
        dups = concatenated.index.duplicated(keep="last")
        if dups.any():
            logger.warning(
                "Factor '%s': dropping %d duplicate index entries from concatenated result",
                self.name,
                dups.sum(),
            )
            concatenated = concatenated.loc[~dups]
        with contextlib.suppress(TypeError):
            concatenated = concatenated.sort_index()
        return _filter_by_start(concatenated)

    params: ClassVar[dict[str, Any]] = {}

    @property
    def data_source(self):
        """获取数据源"""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        return DataSourceContext.get_data_source()

    def batch_input_map(self) -> dict[str, tuple[str, str, str]]:
        """Phase1 批量路径用 inputs 声明；默认无（由子类 / 桥接覆盖）。"""
        return {}


class Factor(FactorBase):
    """统一因子基类：子类声明 inputs + 实现 evaluate(ctx)。

    **与 `FactorBase` 的分工**：`FactorBase` 保留 legacy ``compute``/``compute_batch`` 契约；
    `Factor` 在同一子类上增加向量化 ``evaluate`` 与 inputs，供 Phase1 批量路径使用。
    **并非**「尚未迁移的旧因子」标记；未迁子类可为纯 `FactorBase`（如 `ExpressionFactor`）。

    compute / compute_batch 默认通过取数 + DataContext 走 evaluate；财务/估值等
    Phase C 前需在 _fetch_inputs_single 中支持的来源或扩展数据立方体。
    """

    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {}

    def batch_input_map(self) -> dict[str, tuple[str, str, str]]:
        spec = getattr(type(self), "inputs", None) or {}
        return dict(spec) if spec else {}

    @abstractmethod
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        """向量化实现，返回与 ctx 行数对齐的 float 向量。"""

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series | pd.DataFrame:
        from ..core.config import WARMUP_MARGIN
        from ..core.utils import trim_result as trim_result_fn

        count = kwargs.get("count")
        fetch_count = max((count or 300) + WARMUP_MARGIN, 250)
        data, data_index = self._fetch_inputs_single(symbol, end_date, fetch_count, **kwargs)
        if data is None or data_index is None:
            return pd.Series(dtype=float)
        grp = np.full(len(data_index), symbol, dtype=object)
        ctx = DataContext(data, group_labels=grp, mode="single")
        raw = self.evaluate(ctx)
        arr = np.asarray(raw, dtype=float)
        series = pd.Series(arr, index=data_index, name=self.name)
        return trim_result_fn(series, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        use_process: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """批量：默认单次取数 + ``evaluate``。``use_process=True`` 时退回
        ``FactorBase.compute_batch``（多进程按票 ``compute``）。``serial`` 在向量路径上
        无额外线程池；如需严格顺序 + 多进程请使用 ``use_process`` 与 ``FactorBase`` 行为。
        """
        from ..core.config import WARMUP_MARGIN

        if use_process:
            return FactorBase.compute_batch(
                self,
                symbols,
                end_date=end_date,
                serial=serial,
                use_process=True,
                **kwargs,
            )
        count = kwargs.get("count")
        fetch_count = max((count or 300) + WARMUP_MARGIN, 250)
        if "start_date" not in kwargs and end_date:
            kwargs["start_date"] = (
                pd.Timestamp(end_date) - pd.offsets.BDay(fetch_count)
            ).strftime("%Y-%m-%d")
        combined = self._fetch_inputs_batch(symbols, end_date, fetch_count, **kwargs)
        if combined is None or combined.empty:
            return pd.DataFrame()
        ctx = DataContext.from_df(
            combined, self.batch_input_map(), mode="batch", symbol_col="symbol"
        )
        raw = self.evaluate(ctx)
        vec = np.asarray(raw, dtype=float)
        out: dict[str, pd.Series] = {}
        dates = pd.to_datetime(combined["date"])
        sym_col = combined["symbol"].astype(str).values
        for sym in symbols:
            mask = sym_col == sym
            if not np.any(mask):
                out[sym] = pd.Series(dtype=float)
                continue
            idx = dates[mask]
            out[sym] = pd.Series(vec[mask], index=idx)
        frame = pd.DataFrame(out)
        start_date_str = kwargs.get("start_date")
        if start_date_str and not frame.empty:
            try:
                start_ts = pd.Timestamp(start_date_str)
                frame = frame.loc[frame.index >= start_ts]
            except API_EXCEPTIONS:
                pass
        if count is not None and int(count) > 0 and not frame.empty:
            frame = frame.tail(int(count))
        return frame

    def _load_batch_ohlcv_frame(
        self, symbols: list[str], end_date: str | None, fetch_count: int
    ) -> pd.DataFrame | None:
        ohlcv_specs = [v for v in self.batch_input_map().values() if v[0] == "ohlcv"]
        if not ohlcv_specs:
            msg = (
                "Factor.compute_batch 需要至少一个 ohlcv 输入（Phase C 前仅支持 OHLCV）"
            )
            raise NotImplementedError(msg)
        _, _, adjust0 = ohlcv_specs[0]
        adj = adjust0 if adjust0 else "qfq"
        if any(
            (s[0] == "ohlcv" and (s[2] or "qfq") != adj)
            for s in self.batch_input_map().values()
        ):
            msg = "多复权口径的 ohlcv inputs 需 Phase C 数据立方体"
            raise NotImplementedError(msg)
        parts: list[pd.DataFrame] = []
        sym_list = list(symbols)
        raw = self.data_source.get_stock_daily(
            sym_list, end_date=end_date, count=fetch_count, adjust=adj
        )
        frames_iter: list[tuple[str, pd.DataFrame]] = []
        if isinstance(raw, dict):
            for s in sym_list:
                df = raw.get(s)
                if df is not None and not getattr(df, "empty", True):
                    frames_iter.append((str(s), df))
        elif isinstance(raw, pd.DataFrame) and not raw.empty:
            if "symbol" in raw.columns:
                sym_col = raw["symbol"].astype(str)
                for s in sym_list:
                    sub = raw.loc[sym_col == str(s)]
                    if sub.empty:
                        continue
                    frames_iter.append((str(s), sub))
            elif len(sym_list) == 1:
                frames_iter.append((str(sym_list[0]), raw))
        for sym, df in frames_iter:
            if df is None or getattr(df, "empty", True):
                continue
            idx_name = df.index.name
            has_date_col = "date" in df.columns
            if has_date_col and idx_name == "date":
                dfc = df.copy()
                dfc = dfc.rename_axis("_date").reset_index()
                dfc = dfc.drop(columns=["date"])
                dfc = dfc.rename(columns={"_date": "date"})
            else:
                dfc = df.reset_index()
                if dfc.columns[0] != "date":
                    dfc = dfc.rename(columns={dfc.columns[0]: "date"})
            if "symbol" not in dfc.columns:
                dfc["symbol"] = sym
            parts.append(dfc)
        if not parts:
            return None
        out = pd.concat(parts, axis=0, ignore_index=True)
        if "symbol" in out.columns:
            out["symbol"] = out["symbol"].astype(str)
        return out.sort_values(["symbol", "date"], kind="mergesort").reset_index(
            drop=True
        )

    @staticmethod
    def _tail_per_symbol_by_date(df: pd.DataFrame, n: int) -> pd.DataFrame:
        if df.empty or n <= 0:
            return df
        return (
            df.sort_values(["symbol", "date"], kind="mergesort")
            .groupby("symbol", sort=False, group_keys=False)
            .tail(int(n))
        )

    def _fetch_inputs_batch(  # noqa: C901, PLR0912, PLR0915
        self,
        symbols: list[str],
        end_date: str | None,
        fetch_count: int,
        **kwargs: Any,
    ) -> pd.DataFrame | None:
        """批量取数：优先从 DataCubeRegistry 读已注册的宽表，否则 OHLCV 走逐票加载。"""
        from analysis_v2.factor_batch.data_cube import DataCubeRegistry  # noqa: PLC0415

        specs = self.batch_input_map()
        if not specs:
            return None

        symbol_set = {str(s) for s in symbols}
        start_date = kwargs.get("start_date")

        ohlcv_specs = [v for v in specs.values() if v[0] == "ohlcv"]
        adj = (ohlcv_specs[0][2] or "qfq") if ohlcv_specs else "qfq"
        if ohlcv_specs and any(
            (s[0] == "ohlcv" and (s[2] or "qfq") != adj) for s in specs.values()
        ):
            msg = "多复权口径的 ohlcv inputs 需 Phase C 数据立方体"
            raise NotImplementedError(msg)

        base: pd.DataFrame | None = None

        # ── 推导财务/估值类数据的 start_date ──
        # 当没有 ohlcv specs（纯财务因子）时，从 end_date 往前推算日期范围
        # 确保 start_date 和 end_date 都有值，以便 _fetch_inputs_batch 通过 DataCubeRegistry 取数
        non_ohlcv_specs = [v for v in specs.values() if v[0] != "ohlcv"]
        if not ohlcv_specs and non_ohlcv_specs and end_date and not start_date:
            # 纯财务因子：往前推 250 个交易日（约 1 年），确保能覆盖年报季报窗口
            start_date = (
                pd.Timestamp(end_date) - pd.offsets.BDay(fetch_count)
            ).strftime("%Y-%m-%d")
            kwargs["start_date"] = start_date

        if ohlcv_specs:
            cached: pd.DataFrame | None = None
            if start_date and end_date:
                cached = DataCubeRegistry.get(
                    DataCubeRegistry.build_key("ohlcv", start_date, end_date, adj)
                )
            if cached is not None and not cached.empty:
                df = cached[cached["symbol"].isin(symbol_set)].copy()
                df = self._tail_per_symbol_by_date(df, fetch_count)
                base = df.sort_values(["symbol", "date"], kind="mergesort").reset_index(
                    drop=True
                )
            else:
                base = self._load_batch_ohlcv_frame(symbols, end_date, fetch_count)

        for inp_name, (source, field, adjust) in specs.items():
            if source == "ohlcv":
                continue
            if source == "index":
                if base is None or base.empty:
                    raise NotImplementedError(
                        "index inputs 需与 ohlcv 等主轴宽表同时使用（先有 date × symbol）"
                    )
                if "date" not in base.columns:
                    raise NotImplementedError("主轴宽表缺少 date 列，无法对齐指数序列")
                ser = _load_index_field_series_batch(
                    self.data_source,
                    str(adjust),
                    field,
                    start_date=start_date,
                    end_date=end_date,
                    fetch_count=fetch_count,
                )
                if ser is None or ser.empty:
                    base[inp_name] = np.nan
                    continue
                ser = ser.sort_index()
                uniq_d = pd.DatetimeIndex(
                    pd.to_datetime(base["date"], errors="coerce").unique()
                ).sort_values()
                ser_u = ser.reindex(uniq_d.union(ser.index)).sort_index().ffill()
                row_dt = pd.DatetimeIndex(
                    pd.to_datetime(base["date"], errors="coerce")
                )
                base[inp_name] = ser_u.reindex(row_dt).astype(float).to_numpy(
                    dtype=np.float64, copy=False
                )
                continue

            if source not in {
                "financial", "valuation", "market", "sentiment", "industry",
                "news", "analyst", "events", "external",
            }:
                msg = f"未知 inputs 来源: {source}"
                raise NotImplementedError(msg)
            if not start_date or not end_date:
                msg = (
                    f"数据源 '{source}' 的批量取数需要 start_date 与 end_date"
                    "（与 DataCubeRegistry 注册键一致）"
                )
                raise NotImplementedError(msg)
            subkey = adjust or ""
            key = DataCubeRegistry.build_key(source, start_date, end_date, subkey)
            part = DataCubeRegistry.get(key)
            if part is None:
                from analysis_v2.factor_batch.data_cube import (  # noqa: PLC0415
                    SUBKEY_ANALYST_FORECAST,
                    SUBKEY_EVENTS_DEFAULT,
                    SUBKEY_EXTERNAL_CSV,
                    SUBKEY_FINANCIAL_ANNUAL,
                    SUBKEY_FINANCIAL_QUARTERLY,
                    SUBKEY_MARKET_MACRO_BUNDLE,
                    SUBKEY_NEWS_DEFAULT,
                    SUBKEY_SENTIMENT_NORTH,
                    build_analyst_forecast_cube,
                    build_audit_opinion_cube,
                    build_dividend_cube,
                    build_equity_pledge_cube,
                    build_external_csv_cube,
                    build_financial_cube,
                    build_market_macro_broadcast_cube,
                    build_news_cube,
                    build_performance_forecast_cube,
                    build_repurchase_cube,
                    build_restricted_release_cube,
                    build_sentiment_north_money_cube,
                    build_shareholder_cube,
                    build_valuation_cube,
                )

                if base is not None and "date" in base.columns:
                    dtu = (
                        pd.to_datetime(base["date"], errors="coerce").dropna().unique()
                    )
                    tds = sorted(
                        pd.DatetimeIndex(dtu).strftime("%Y-%m-%d").tolist(),
                    )
                else:
                    tds = [
                        d.strftime("%Y-%m-%d")
                        for d in pd.bdate_range(start_date, end_date)
                    ]

                if source == "financial":
                    per = subkey or SUBKEY_FINANCIAL_QUARTERLY
                    if per not in (SUBKEY_FINANCIAL_QUARTERLY, SUBKEY_FINANCIAL_ANNUAL):
                        per = SUBKEY_FINANCIAL_QUARTERLY
                    part = build_financial_cube(
                        symbols=list(symbol_set),
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                        trading_dates=tds,
                        period=per,
                        fields=None,
                        normalize_tables=True,
                    )
                elif source == "valuation":
                    part = build_valuation_cube(
                        symbols=list(symbol_set),
                        start_date=start_date,
                        end_date=end_date,
                        trading_dates=tds,
                        data_source=self.data_source,
                        fields=None,
                    )
                elif source == "market":
                    if subkey and subkey != SUBKEY_MARKET_MACRO_BUNDLE:
                        msg = f"未注册数据立方体: {key}"
                        raise NotImplementedError(msg)
                    part = build_market_macro_broadcast_cube(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                    )
                elif source == "sentiment":
                    if subkey and subkey != SUBKEY_SENTIMENT_NORTH:
                        msg = f"未注册数据立方体: {key}"
                        raise NotImplementedError(msg)
                    part = build_sentiment_north_money_cube(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                    )
                elif source == "industry":
                    from analysis_v2.factor_batch.data_cube import (  # noqa: PLC0415
                        SUBKEY_INDUSTRY_SW_L1,
                        build_industry_cube,
                    )
                    per = subkey or SUBKEY_INDUSTRY_SW_L1
                    part = build_industry_cube(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        data_source=self.data_source,
                        level=per,
                    )
                elif source == "news":
                    part = build_news_cube(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                    )
                elif source == "analyst":
                    part = build_analyst_forecast_cube(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                    )
                elif source == "events":
                    evt_type = subkey or SUBKEY_EVENTS_DEFAULT
                    evt_builders = {
                        "shareholder": build_shareholder_cube,
                        "dividend": build_dividend_cube,
                        "pledge": build_equity_pledge_cube,
                        "restricted": build_restricted_release_cube,
                        "forecast": build_performance_forecast_cube,
                        "repurchase": build_repurchase_cube,
                        "audit": build_audit_opinion_cube,
                    }
                    builder = evt_builders.get(evt_type)
                    if builder is None:
                        msg = f"未注册数据立方体: {key}"
                        raise NotImplementedError(msg)
                    part = builder(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                    )
                elif source == "external":
                    import os as _os
                    csv_dir = _os.environ.get("ANALYSIS_AI_GEN_DIR")
                    part = build_external_csv_cube(
                        symbols=list(symbol_set),
                        trading_dates=tds,
                        start_date=start_date,
                        end_date=end_date,
                        data_source=self.data_source,
                        csv_dir=csv_dir,
                    )

            if part is None or part.empty:
                empty_df = (
                    part if part is not None
                    else pd.DataFrame(columns=["date", "symbol"])
                )
                DataCubeRegistry.register(key, empty_df)
                msg = f"无法构建数据立方体: {key}"
                raise NotImplementedError(msg)
            DataCubeRegistry.register(key, part)
            part_f = part[part["symbol"].isin(symbol_set)].copy()
            part_f = self._tail_per_symbol_by_date(part_f, fetch_count)
            merge_cols = [
                c
                for c in part_f.columns
                if c not in ("date", "symbol")
                and c not in (set(base.columns) if base is not None else set())
            ]
            sub = part_f[["date", "symbol", *merge_cols]]
            if base is None:
                base = sub.sort_values(
                    ["symbol", "date"], kind="mergesort"
                ).reset_index(drop=True)
            else:
                base = base.merge(sub, on=["date", "symbol"], how="left")

        if base is None or base.empty:
            return None
        if "symbol" in base.columns:
            base["symbol"] = base["symbol"].astype(str)
        return base

    def _fetch_inputs_single(
        self,
        symbol: str,
        end_date: str | None,
        fetch_count: int,
        **kwargs: Any,
    ) -> tuple[dict[str, np.ndarray], pd.Index] | tuple[None, None]:
        specs_items = list(self.batch_input_map().items())
        if not specs_items:
            return None, None

        data: dict[str, np.ndarray] = {}
        data_index: pd.Index | None = None
        cache: dict[tuple[str, str], pd.DataFrame] = {}
        phase1_specs = [(n, t) for n, t in specs_items if t[0] == "ohlcv"]
        phase2_specs = [(n, t) for n, t in specs_items if t[0] != "ohlcv"]

        # Phase A: 多 OHLCV（可不同复权）对齐为日期交集后取列
        start_date = kwargs.get("start_date")
        for _name, (source, field, adj) in phase1_specs:
            key = ("ohlcv", adj if adj else "qfq")
            if key not in cache:
                df: pd.DataFrame | None = None
                if start_date and end_date:
                    from analysis_v2.factor_batch.data_cube import DataCubeRegistry  # noqa: PLC0415
                    cube_key = DataCubeRegistry.build_key(
                        "ohlcv", start_date, end_date, key[1]
                    )
                    cube = DataCubeRegistry.get(cube_key)
                    if cube is not None and not cube.empty:
                        sub = cube[cube["symbol"].astype(str) == str(symbol)]
                        if not sub.empty:
                            sub = sub.sort_values("date").tail(fetch_count)
                            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
                            df = sub.set_index("date")
                if df is None or getattr(df, "empty", True):
                    df = self.data_source.get_stock_daily(
                        symbol,
                        end_date=end_date,
                        count=fetch_count,
                        adjust=key[1],
                    )
                if df is None or getattr(df, "empty", True):
                    return None, None
                cache[key] = df
        if phase1_specs:
            common: pd.Index | None = None
            for _name, (_source, _field, adj) in phase1_specs:
                key = ("ohlcv", adj if adj else "qfq")
                ix = cache[key].index
                common = ix if common is None else common.intersection(ix)
            if common is None or len(common) == 0:
                return None, None
            data_index = common.sort_values()
            for name, (_source, field, adj) in phase1_specs:
                key = ("ohlcv", adj if adj else "qfq")
                df = cache[key]
                if field not in df.columns:
                    return None, None
                ser = df[field].reindex(data_index)
                data[name] = ser.to_numpy(dtype=np.float32, copy=False)
        else:
            data_index = None

        # Phase B: 无 OHLCV 时用行情日历作主轴
        if data_index is None and phase2_specs:
            adf = self.data_source.get_stock_daily(
                symbol,
                end_date=end_date,
                count=fetch_count,
                adjust="qfq",
            )
            if adf is None or adf.empty:
                return None, None
            data_index = adf.index

        if data_index is None:
            return None, None

        master_dates = pd.DatetimeIndex(pd.to_datetime(data_index, errors="coerce"))
        trading_list = [pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in master_dates]
        start_s, end_s = trading_list[0], trading_list[-1]

        financial_fields_by_period: dict[str, set[str]] = {}
        valuation_field_union: set[str] = set()
        financial_cube_cache: dict[str, pd.DataFrame | None] = {}
        valuation_cube_wide: pd.DataFrame | None = None

        if phase2_specs:
            from analysis_v2.factor_batch.data_cube import (
                SUBKEY_ANALYST_FORECAST,
                SUBKEY_EVENTS_DEFAULT,
                SUBKEY_EXTERNAL_CSV,
                SUBKEY_FINANCIAL_ANNUAL,
                SUBKEY_FINANCIAL_QUARTERLY,
                SUBKEY_MARKET_MACRO_BUNDLE,
                SUBKEY_NEWS_DEFAULT,
                SUBKEY_SENTIMENT_NORTH,
                DataCubeRegistry,
                build_analyst_forecast_cube,
                build_audit_opinion_cube,
                build_dividend_cube,
                build_equity_pledge_cube,
                build_external_csv_cube,
                build_financial_cube,
                build_market_macro_broadcast_cube,
                build_news_cube,
                build_performance_forecast_cube,
                build_repurchase_cube,
                build_restricted_release_cube,
                build_sentiment_north_money_cube,
                build_shareholder_cube,
                build_valuation_cube,
            )

            # 单次 ``compute`` 路径：因子可能声明多个 valuation / financial 列。
            # 对每个 field 单独 build_*(..., fields={field}) 会得到「窄立方体」，其它列在该次
            # merge 中不存在→空表→误判失败；因此对同一主轴只构建一次联合列宽的立方体。
            financial_fields_by_period.clear()
            valuation_field_union.clear()
            for _, (src_i, fld_i, adj_i) in phase2_specs:
                if src_i == "valuation":
                    valuation_field_union.add(fld_i)
                elif src_i == "financial":
                    per_i = adj_i or SUBKEY_FINANCIAL_QUARTERLY
                    if per_i not in (
                        SUBKEY_FINANCIAL_QUARTERLY,
                        SUBKEY_FINANCIAL_ANNUAL,
                    ):
                        per_i = SUBKEY_FINANCIAL_QUARTERLY
                    financial_fields_by_period.setdefault(per_i, set()).add(fld_i)

        for name, (source, field, adjust) in phase2_specs:
            if source == "financial":
                per = adjust or SUBKEY_FINANCIAL_QUARTERLY
                if per not in (SUBKEY_FINANCIAL_QUARTERLY, SUBKEY_FINANCIAL_ANNUAL):
                    per = SUBKEY_FINANCIAL_QUARTERLY
                fkey = DataCubeRegistry.build_key("financial", start_s, end_s, per)
                cube_e = financial_cube_cache.get(per)
                if cube_e is None or getattr(cube_e, "empty", True):
                    cube_e = DataCubeRegistry.get(fkey)
                fld_union_fin = financial_fields_by_period.get(per, set())
                if cube_e is None or getattr(cube_e, "empty", True):
                    cube_e = build_financial_cube(
                        symbols=[symbol],
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                        trading_dates=trading_list,
                        period=per,
                        fields=set(fld_union_fin) if fld_union_fin else None,
                        normalize_tables=True,
                    )
                financial_cube_cache[per] = cube_e
                cube = cube_e
                if cube is None or cube.empty:
                    return None, None
                sub = cube[cube["symbol"].astype(str) == str(symbol)].copy()
                if sub.empty:
                    return None, None
                sub["_d"] = pd.to_datetime(sub["date"], errors="coerce")
                sub = sub.set_index("_d").reindex(master_dates)
                if field not in sub.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(sub[field].to_numpy(), dtype=np.float32)
            elif source == "valuation":
                vkey = DataCubeRegistry.build_key("valuation", start_s, end_s, "")
                vc = valuation_cube_wide
                if vc is None or getattr(vc, "empty", True):
                    vc = DataCubeRegistry.get(vkey)
                if vc is None or getattr(vc, "empty", True):
                    vc = build_valuation_cube(
                        symbols=[symbol],
                        start_date=start_s,
                        end_date=end_s,
                        trading_dates=trading_list,
                        data_source=self.data_source,
                        fields=valuation_field_union if valuation_field_union else None,
                    )
                valuation_cube_wide = vc
                if vc is None or vc.empty:
                    return None, None
                subv = vc[vc["symbol"].astype(str) == str(symbol)].copy()
                if subv.empty:
                    return None, None
                subv["_d"] = pd.to_datetime(subv["date"], errors="coerce")
                subv = subv.set_index("_d").reindex(master_dates)
                if field not in subv.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(subv[field].to_numpy(), dtype=np.float32)
            elif source == "market":
                subk = adjust or SUBKEY_MARKET_MACRO_BUNDLE
                if subk != SUBKEY_MARKET_MACRO_BUNDLE:
                    return None, None
                mk = DataCubeRegistry.build_key(
                    "market", start_s, end_s, SUBKEY_MARKET_MACRO_BUNDLE
                )
                mdf = DataCubeRegistry.get(mk)
                if mdf is None or mdf.empty:
                    mdf = build_market_macro_broadcast_cube(
                        symbols=[symbol],
                        trading_dates=trading_list,
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                    )
                if mdf is None or mdf.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subm = mdf[mdf["symbol"].astype(str) == str(symbol)].copy()
                if subm.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subm["_d"] = pd.to_datetime(subm["date"], errors="coerce")
                subm = subm.set_index("_d").reindex(master_dates)
                if field not in subm.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(subm[field].to_numpy(), dtype=np.float32)
            elif source == "sentiment":
                subk = adjust or SUBKEY_SENTIMENT_NORTH
                if subk != SUBKEY_SENTIMENT_NORTH:
                    return None, None
                sk = DataCubeRegistry.build_key(
                    "sentiment", start_s, end_s, SUBKEY_SENTIMENT_NORTH
                )
                sdf = DataCubeRegistry.get(sk)
                if sdf is None or sdf.empty:
                    sdf = build_sentiment_north_money_cube(
                        symbols=[symbol],
                        trading_dates=trading_list,
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                    )
                if sdf is None or sdf.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subs = sdf[sdf["symbol"].astype(str) == str(symbol)].copy()
                if subs.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subs["_d"] = pd.to_datetime(subs["date"], errors="coerce")
                subs = subs.set_index("_d").reindex(master_dates)
                if field not in subs.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(subs[field].to_numpy(), dtype=np.float32)
            elif source == "index":
                ser = _load_index_field_series_batch(
                    self.data_source,
                    str(adjust),
                    field,
                    start_date=start_s,
                    end_date=end_s,
                    fetch_count=fetch_count,
                )
                if ser is None or ser.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    ser = ser.sort_index()
                    ser_u = ser.reindex(
                        master_dates.union(ser.index)
                    ).sort_index().ffill()
                    data[name] = np.asarray(
                        ser_u.reindex(master_dates).astype(float).to_numpy(),
                        dtype=np.float32,
                    )
            elif source == "news":
                sk = DataCubeRegistry.build_key("news", start_s, end_s, SUBKEY_NEWS_DEFAULT)
                ndf = DataCubeRegistry.get(sk)
                if ndf is None or ndf.empty:
                    ndf = build_news_cube(
                        symbols=[symbol],
                        trading_dates=trading_list,
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                    )
                if ndf is None or ndf.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subn = ndf[ndf["symbol"].astype(str) == str(symbol)].copy()
                if subn.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subn["_d"] = pd.to_datetime(subn["date"], errors="coerce")
                subn = subn.set_index("_d").reindex(master_dates)
                if field not in subn.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(subn[field].to_numpy(), dtype=np.float32)
            elif source == "analyst":
                sk = DataCubeRegistry.build_key(
                    "analyst", start_s, end_s, SUBKEY_ANALYST_FORECAST,
                )
                adf = DataCubeRegistry.get(sk)
                if adf is None or adf.empty:
                    adf = build_analyst_forecast_cube(
                        symbols=[symbol],
                        trading_dates=trading_list,
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                    )
                if adf is None or adf.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                suba = adf[adf["symbol"].astype(str) == str(symbol)].copy()
                if suba.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                suba["_d"] = pd.to_datetime(suba["date"], errors="coerce")
                suba = suba.set_index("_d").reindex(master_dates)
                if field not in suba.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(suba[field].to_numpy(), dtype=np.float32)
            elif source == "events":
                evt_type = adjust or SUBKEY_EVENTS_DEFAULT
                evt_builders = {
                    "shareholder": build_shareholder_cube,
                    "dividend": build_dividend_cube,
                    "pledge": build_equity_pledge_cube,
                    "restricted": build_restricted_release_cube,
                    "forecast": build_performance_forecast_cube,
                    "repurchase": build_repurchase_cube,
                    "audit": build_audit_opinion_cube,
                }
                builder = evt_builders.get(evt_type)
                if builder is None:
                    return None, None
                sk = DataCubeRegistry.build_key("events", start_s, end_s, evt_type)
                edf = DataCubeRegistry.get(sk)
                if edf is None or edf.empty:
                    edf = builder(
                        symbols=[symbol],
                        trading_dates=trading_list,
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                    )
                if edf is None or edf.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                sube = edf[edf["symbol"].astype(str) == str(symbol)].copy()
                if sube.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                sube["_d"] = pd.to_datetime(sube["date"], errors="coerce")
                sube = sube.set_index("_d").reindex(master_dates)
                if field not in sube.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(sube[field].to_numpy(), dtype=np.float32)
            elif source == "external":
                import os as _os
                csv_dir = _os.environ.get("ANALYSIS_AI_GEN_DIR")
                sk = DataCubeRegistry.build_key("external", start_s, end_s, SUBKEY_EXTERNAL_CSV)
                xdf = DataCubeRegistry.get(sk)
                if xdf is None or xdf.empty:
                    xdf = build_external_csv_cube(
                        symbols=[symbol],
                        trading_dates=trading_list,
                        start_date=start_s,
                        end_date=end_s,
                        data_source=self.data_source,
                        csv_dir=csv_dir,
                    )
                if xdf is None or xdf.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subx = xdf[xdf["symbol"].astype(str) == str(symbol)].copy()
                if subx.empty:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                    continue
                subx["_d"] = pd.to_datetime(subx["date"], errors="coerce")
                subx = subx.set_index("_d").reindex(master_dates)
                if field not in subx.columns:
                    data[name] = np.full(len(master_dates), np.nan, dtype=np.float32)
                else:
                    data[name] = np.asarray(subx[field].to_numpy(), dtype=np.float32)

        return data, data_index


def _invalidate_auto_batch_groups_cache() -> None:
    """使 batch_engine 中 auto group 缓存失效。

    注册阶段不能 `import analysis_v2.factor_batch.batch_engine`：会经
    factor_batch/__init__.py 拉起 pipeline → config → FactorRegistry，与
    正在 `import analysis_v2.factors` 的半初始化状态形成环。若模块尚未加载
    则缓存本为 None，无需动作。
    """
    import sys

    m = sys.modules.get("analysis_v2.factor_batch.batch_engine")
    if m is None:
        return
    fn = getattr(m, "_invalidate_auto_groups_cache", None)
    if callable(fn):
        fn()


class ExpressionFactor(FactorBase):  # PERMANENT: expression engine uses FactorBase contract
    """表达式因子 - 通过字符串表达式计算因子

    **实现范式**：继承 `FactorBase`，由表达式引擎在 ``compute`` 中对单券 OHLCV
    求值；**不是**待迁移的 `Factor` + ``evaluate`` 路径，亦非 ``ComputeFallbackFactor``。

    支持的语法:
    1. 价格列: open, high, low, close, volume (以及 O, H, L, C, V)
    2. 技术指标: SMA, EMA, RSI, MACD, ATR, BBANDS, OBV, CCI, ADX 等
    3. 麦语言函数: REF, HHV, LLV, SUM, COUNT, CROSS, EVERY, EXIST, UP, DOWN, IF, BARSLAST 等
    4. 数学函数: np.log, np.abs, np.sqrt, np.power, np.maximum, np.minimum

    使用示例:
        # 注册表达式因子
        FactorRegistry.register_expression(
            name="momentum_20",
            expression="close / close.shift(20) - 1",
            description="20日动量因子"
        )

        # 使用
        factor = FactorRegistry.get("momentum_20")
        result = factor.compute("000001.SZ")
    """

    _expression_funcs: dict[str, Callable] = {}
    _expression_funcs_lock = threading.Lock()

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        dependencies: list[str] | None = None,
        detail: str = "",
    ):
        self.name = name
        self.expression = expression
        self.description = description
        self.category = category
        self.dependencies = dependencies or []
        self.detail = detail or getattr(type(self), "detail", "")
        self._compiled_code: CodeType | None = self._compile_expression(expression)

    @staticmethod
    def _compile_expression(expression: str) -> CodeType:
        """预编译表达式为 code object，避免运行时重复解析"""
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Lambda,
                    ast.Assign,
                    ast.AnnAssign,
                    ast.AugAssign,
                    ast.Delete,
                    ast.For,
                    ast.AsyncFor,
                    ast.While,
                    ast.If,
                    ast.With,
                    ast.AsyncWith,
                    ast.Try,
                    ast.Raise,
                    ast.Assert,
                    ast.Global,
                    ast.Nonlocal,
                    ast.Await,
                    ast.NamedExpr,
                ),
            ):
                msg = f"表达式包含禁止的操作: {type(node).__name__}"
                raise ValueError(msg)
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                msg = f"表达式访问私有属性: {node.attr}"
                raise ValueError(msg)
        return compile(tree, "<expression>", "eval")

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = DEFAULT_COUNT,
        **kwargs,
    ) -> pd.Series | pd.DataFrame:
        """
        计算表达式因子

        Args:
            symbol: 股票代码
            end_date: 结束日期
            count: 回溯数据数量
            **kwargs: 其他参数

        Returns:
            因子值序列
        """
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count + 50
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)

        result = self._evaluate_expression(df)

        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        elif isinstance(result, (int, float)):
            result = pd.Series([result] * len(df), index=df.index)

        return result

    def _evaluate_expression(self, df: pd.DataFrame) -> pd.Series:
        """使用预编译的 code object 计算表达式"""
        if self._compiled_code is None:
            return evaluate_expression(self.expression, df, self._expression_funcs)
        context = self._build_context(df)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = eval(self._compiled_code, {"__builtins__": {}}, context)
        if isinstance(result, tuple):
            result = result[0]
        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        elif isinstance(result, (int, float, np.number)):
            result = pd.Series([float(result)] * len(df), index=df.index)
        elif not isinstance(result, pd.Series):
            result = pd.Series(result)
        result = result.replace([np.inf, -np.inf], np.nan)
        return result.clip(lower=-1e15, upper=1e15)

    def _build_context(self, df: pd.DataFrame) -> dict[str, Any]:
        """委托给 expression.evaluator.build_context"""
        return build_context(df, ExpressionFactor._expression_funcs)

    _evaluate = _evaluate_expression

    @classmethod
    def register_func(cls, name: str, func: Callable) -> None:
        """
        注册表达式函数

        Args:
            name: 函数名称
            func: 函数对象
        """
        with cls._expression_funcs_lock:
            cls._expression_funcs[name] = func

    @classmethod
    def register_default_funcs(cls) -> None:
        """注册默认的表达式函数（从统一函数库导入）"""
        from .expression.functions import EXPRESSION_FUNCS

        cls._expression_funcs = dict(EXPRESSION_FUNCS)


ExpressionFactor.register_default_funcs()

TFactorCls = TypeVar("TFactorCls", bound=FactorBase)


class FactorRegistry:
    """
    因子注册表（线程安全）

    统一注册协议 — register() 支持四种调用方式:

        1. 装饰器:
            @FactorRegistry.register("my_factor", aliases=["MY_FACTOR"])
            class MyFactor(FactorBase): ...

        2. 实例注册:
            FactorRegistry.register("qlib_alpha158_BETA10", factor_instance)

        3. 类注册（自动实例化）:
            FactorRegistry.register("my_factor", MyFactorClass)

        4. 函数注册（自动包装为 IndicatorFactor）:
            FactorRegistry.register("talib_RSI_14", talib_RSI,
                                    inputs=["close"], params={"timeperiod": 14})

    获取因子:
        factor = FactorRegistry.get("my_factor")
        factors = FactorRegistry.list_factors()
    """

    __factors: dict[str, FactorBase] = {}
    __aliases: dict[str, str] = {}
    _lock = threading.RLock()

    @overload
    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls: None = None,
        aliases: list[str] | None = None,
        **kwargs: Any,
    ) -> Callable[[type[TFactorCls]], type[TFactorCls]]: ...

    @overload
    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls: type[TFactorCls] | FactorBase | Callable[..., Any],
        aliases: list[str] | None = None,
        **kwargs: Any,
    ) -> FactorBase: ...

    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls=None,
        aliases: list[str] | None = None,
        **kwargs: Any,
    ) -> FactorBase | Callable[[type[TFactorCls]], type[TFactorCls]]:
        """
        统一注册入口

        Args:
            name: 因子唯一标识
            factor_or_cls: 因子实例 / 因子类 / 可调用函数 / None（装饰器模式）
            aliases: 别名列表
            **kwargs: 函数注册时的额外参数（inputs, params, output_names, category, description, default_count）

        Returns:
            - 装饰器模式: 返回装饰器函数
            - 直接调用模式: 返回注册的因子实例
        """
        with cls._lock:
            if factor_or_cls is None:
                return cls._register_decorator(name, aliases)
            return cls._register_direct(name, factor_or_cls, aliases, **kwargs)

    @classmethod
    def _register_alias_locked(cls, alias_lower: str, canonical: str):
        """线程安全的别名注册，检测并警告冲突，跳过自我引用"""
        if alias_lower == canonical or alias_lower == canonical.lower():
            return  # 自我引用（别名键与因子名完全相同），避免冗余
        existing = cls.__aliases.get(alias_lower)
        if existing is not None and existing != canonical:
            logger.debug(
                "Alias conflict: '%s' was mapped to '%s', now overwritten by '%s'",
                alias_lower,
                existing,
                canonical,
            )
        cls.__aliases[alias_lower] = canonical

    @classmethod
    def _register_decorator(
        cls, name: str, aliases: list[str] | None = None
    ) -> Callable[[type[TFactorCls]], type[TFactorCls]]:
        """装饰器模式：注册因子类"""

        def decorator(factor_class: type[TFactorCls]) -> type[TFactorCls]:
            factor = factor_class()
            factor.name = name
            if factor.aliases is None:
                factor.aliases = []
            with cls._lock:
                if name in cls.__factors:
                    logger.debug("Factor '%s' already registered, overwriting", name)
                cls.__factors[name] = factor
                if name.lower() != name:
                    cls._register_alias_locked(name.lower(), name)
                if aliases:
                    for alias in aliases:
                        cls._register_alias_locked(alias.lower(), name)
            _invalidate_auto_batch_groups_cache()
            return factor_class

        return decorator

    @classmethod
    def _register_direct(
        cls, name: str, factor_or_cls, aliases: list[str] | None = None, **kwargs
    ):
        """直接调用模式：根据类型自动分发"""
        if isinstance(factor_or_cls, type) and issubclass(factor_or_cls, FactorBase):
            instance = factor_or_cls()
            instance.name = name
        elif callable(factor_or_cls) and not isinstance(factor_or_cls, FactorBase):
            from .factory import IndicatorFactor

            instance = IndicatorFactor(
                name=name,
                func=factor_or_cls,
                inputs=kwargs.pop("inputs", ["close"]),
                params=kwargs.pop("params", {}),
                output_names=kwargs.pop("output_names", None),
                category=kwargs.pop("category", "technical"),
                description=kwargs.pop("description", ""),
                detail=kwargs.pop("detail", ""),
                default_count=kwargs.pop("default_count", DEFAULT_COUNT),
            )
        else:
            instance = factor_or_cls
            instance.name = name

        if instance.aliases is None:
            instance.aliases = []

        with cls._lock:
            if name in cls.__factors:
                logger.debug("Factor '%s' already registered, overwriting", name)
            cls.__factors[name] = instance
            if name.lower() != name:
                cls._register_alias_locked(name.lower(), name)
            if aliases:
                for alias in aliases:
                    cls._register_alias_locked(alias.lower(), name)
        _invalidate_auto_batch_groups_cache()
        return instance

    @classmethod
    def register_expression(
        cls,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        aliases: list[str] | None = None,
        detail: str = "",
    ) -> ExpressionFactor:
        """
        注册表达式因子

        Args:
            name: 因子名称
            expression: 表达式字符串，如 "close / close.shift(20) - 1"
            description: 因子描述
            detail: 与 description 并列的详细说明（可选）
            category: 因子类别，默认 "expression"
            aliases: 别名列表

        Returns:
            创建的 ExpressionFactor 实例

        Raises:
            ValueError: 如果表达式语法无效

        使用示例:
            FactorRegistry.register_expression(
                name="momentum_20",
                expression="close / close.shift(20) - 1",
                description="20日动量因子"
            )

            # 或者使用表达式函数注册
            FactorRegistry.register_expression(
                name="rsi_14",
                expression="RSI(close, 14)",
                description="RSI指标"
            )
        """
        try:
            ast.parse(expression, mode="eval")
        except SyntaxError as e:
            msg = f"Expression syntax error for factor '{name}': {expression}\n{e}"
            raise ValueError(msg)

        factor = ExpressionFactor(
            name=name,
            expression=expression,
            description=description,
            category=category,
            detail=detail,
        )

        with cls._lock:
            if name in cls.__factors:
                logger.debug(
                    "Expression factor '%s' already registered, overwriting", name
                )
            cls.__factors[name] = factor
            if name.lower() != name:
                cls._register_alias_locked(name.lower(), name)

            if aliases:
                for alias in aliases:
                    cls._register_alias_locked(alias.lower(), name)

        _invalidate_auto_batch_groups_cache()
        return factor

    @classmethod
    def register_expression_func(cls, name: str, func: Callable) -> None:
        """
        注册表达式函数（全局可用）

        Args:
            name: 函数名称
            func: 函数对象

        使用示例:
            def custom_func(series):
                return series * 2

            FactorRegistry.register_expression_func("CUSTOM", custom_func)
        """
        ExpressionFactor.register_func(name, func)

    @classmethod
    def _lookup(cls, name: str) -> FactorBase | None:
        """Internal lookup — check __factors dict without triggering lazy load."""
        with cls._lock:
            name_lower = name.lower()
            resolved = cls.__aliases.get(name_lower, name_lower)
            return cls.__factors.get(resolved)

    @classmethod
    def get(cls, name: str) -> FactorBase:
        """
        获取因子（惰性加载：因子不在注册表时触发 lazy module import）

        Args:
            name: 因子名称或别名

        Returns:
            因子实例

        Raises:
            ValueError: 如果因子不存在
        """
        factor = cls._lookup(name)
        if factor is not None:
            return factor

        from ._lazy_loader import try_load_for_factor

        if try_load_for_factor(name):
            factor = cls._lookup(name)
            if factor is not None:
                return factor

        msg = f"Unknown factor: {name}"
        raise ValueError(msg)

    @classmethod
    def compute_batch(
        cls,
        name: str,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        批量计算指定因子
        """
        factor = cls.get(name)
        return factor.compute_batch(symbols, end_date=end_date, serial=serial, **kwargs)

    @classmethod
    def compute_factors_batch(
        cls,
        names: list[str],
        symbols: list[str],
        end_date: str | None = None,
        collect_errors: bool = False,
        serial: bool = False,
        **kwargs,
    ) -> dict[str, pd.DataFrame]:
        """
        批量计算多个因子

        Args:
            names: 因子名称列表
            symbols: 股票代码列表
            end_date: 结束日期
            collect_errors: 如果为True，返回结果中包含错误报告
            serial: True 时子因子顺序执行，避免嵌套线程池 GIL 竞争

        Returns:
            如果 collect_errors=False: {factor_name: DataFrame}
            如果 collect_errors=True: {"results": {factor_name: DataFrame}, "errors": [{"factor": str, "symbol": str, "error": str}]}
        """
        results = {}
        errors = []
        _timings: list[tuple[str, float]] = []
        _lock = threading.Lock()
        from analysis_v2.data.abstract_data_source import DataSourceContext

        _main_ds = DataSourceContext.get_data_source()
        n = len(names)

        def _comp(name):
            try:
                DataSourceContext.set_data_source(_main_ds)
                kwargs_ = dict(kwargs)
                kwargs_["serial"] = serial
                logger.info(
                    "      factor '%s' starting (%d symbols) ...",
                    name,
                    len(symbols),
                )
                t0 = time.perf_counter()
                df = cls.compute_batch(name, symbols, end_date=end_date, **kwargs_)
                elapsed = time.perf_counter() - t0
                logger.info(
                    "    factor '%s' took %.1fs (%d symbols)",
                    name,
                    elapsed,
                    len(symbols),
                )
                with _lock:
                    results[name] = df
                    _timings.append((name, elapsed))
            except API_EXCEPTIONS as e:
                logger.error("    factor '%s' FAILED: %s", name, e, exc_info=True)
                with _lock:
                    results[name] = pd.DataFrame()
                    _timings.append((name, 0.0))
                    if collect_errors:
                        errors.append(
                            {"factor": name, "symbol": "ALL", "error": str(e)}
                        )

        already_in_batch = getattr(_in_batch_compute, "active", False)
        if already_in_batch or n <= 4:
            for name in names:
                _comp(name)
        else:
            from concurrent.futures import (
                ThreadPoolExecutor,
                as_completed,
            )

            _in_batch_compute.active = True
            nw = min(n, 4, os.cpu_count() or 8)
            try:
                with ThreadPoolExecutor(max_workers=nw) as ex:
                    fs = [
                        ex.submit(contextvars.copy_context().run, _comp, name)
                        for name in names
                    ]
                    for f in as_completed(fs):
                        f.result()
            finally:
                _in_batch_compute.active = False

        if _timings:
            _timings.sort(key=lambda x: x[1], reverse=True)
            total = sum(t for _, t in _timings)
            detail = ", ".join(f"{n}={t:.1f}s" for n, t in _timings)
            logger.info("  factor timings [total=%.1fs]: %s", total, detail)

        if collect_errors:
            return {"results": results, "errors": errors}
        return results

    @classmethod
    def list_factors(cls, category: str | None = None) -> list[str]:
        """
        列出所有因子（触发全量加载）

        Args:
            category: 按类别筛选

        Returns:
            因子名称列表
        """
        from ._lazy_loader import ensure_all_loaded

        ensure_all_loaded()
        with cls._lock:
            factors = list(cls.__factors.keys())
            if category:
                factors = [f for f in factors if cls.__factors[f].category == category]
            return factors

    @classmethod
    def list_categories(cls) -> list[str]:
        """列出所有类别（触发全量加载)"""
        from ._lazy_loader import ensure_all_loaded

        ensure_all_loaded()
        with cls._lock:
            categories = set()
            for factor in cls.__factors.values():
                if factor.category:
                    categories.add(factor.category)
            return list(categories)

    @classmethod
    def get_aliases(cls, name: str) -> list[str]:
        """获取指定因子的所有注册别名

        Args:
            name: 因子的 canonical 名称或别名

        Returns:
            别名列表（首字母小写），不包含 canonical 名称本身
        """
        with cls._lock:
            canonical = cls.__aliases.get(name.lower(), name.lower())
            return sorted(
                alias
                for alias, canon in cls.__aliases.items()
                if canon == canonical and alias != canonical
            )

    @classmethod
    def clear(cls) -> None:
        """清除所有注册（用于测试）"""
        with cls._lock:
            cls.__factors.clear()
            cls.__aliases.clear()
        _invalidate_auto_batch_groups_cache()


def get_dynamic_factors(exclude_categories: list[str] | None = None) -> list:
    """运行时动态获取所有因子（包括 import 后注册的冠军因子）。

    与静态列表（import 时快照）不同，此函数每次调用都会重新查询
    FactorRegistry，因此包含运行时注册的冠军因子。
    """
    exclude = set(exclude_categories or [])
    result = []
    for f in FactorRegistry.list_factors():
        try:
            instance = FactorRegistry.get(f)
            if instance is not None and instance.category not in exclude:
                result.append(f)
        except ValueError:
            continue
    return [
        f
        for f in result
        if not f.startswith("ai_")
        and not f.startswith("qlib_alpha")
        and not f.startswith("alpha")
    ]


def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series:
    """
    计算单个因子

    Args:
        factor_name: 因子名称或别名
        symbol: 股票代码
        end_date: 结束日期
        **kwargs: 其他参数

    Returns:
        因子值序列

    使用示例:
        ma5 = compute_factor("ma_5", "000001.SZ")
        pe = compute_factor("PE", "000001.SZ")  # 使用别名
    """
    factor = FactorRegistry.get(factor_name)
    if factor is None:
        msg = f"Unknown factor: {factor_name}"
        raise ValueError(msg)
    return factor.compute(symbol, end_date, **kwargs)


def compute_factors(
    factor_names: list[str], symbol: str, end_date: str | None = None
) -> pd.DataFrame:
    """
    计算多个因子

    Args:
        factor_names: 因子名称列表
        symbol: 股票代码
        end_date: 结束日期

    Returns:
        DataFrame，每列为一个因子

    使用示例:
        factors = compute_factors(["ma_5", "rsi_14", "macd"], "000001.SZ")
    """
    result = {}
    for name in factor_names:
        try:
            factor = FactorRegistry.get(name)
            if factor is None:
                result[name] = pd.Series(dtype=float)
            else:
                computed = factor.compute(symbol, end_date)
                if isinstance(computed, pd.DataFrame):
                    for col in computed.columns:
                        result[f"{name}_{col}"] = computed[col]
                else:
                    result[name] = computed
        except API_EXCEPTIONS as e:
            logger.warning(
                "compute_factors: factor '%s' compute failed for %s: %s",
                name,
                symbol,
                e,
            )
            result[name] = pd.Series(dtype=float)

    return pd.DataFrame(result)


# ── 自定义异常 ────────────────────────────────────────────────────


class FactorComputeError(Exception):
    """因子计算异常

    当 error_policy='strict' 时，compute_batch 遇到错误会抛出此异常，
    便于调用方捕获和处理。

    Attributes:
        factor_name: 出错的因子名称
        symbol: 出错的股票代码
        original_error: 原始异常
    """
