"""
因子计算基类与注册表
"""

from __future__ import annotations

import ast
import inspect
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, TypedDict, TypeVar, overload

import pandas as pd

from ..core.config import DEFAULT_COUNT
from .expression.evaluator import build_context, evaluate_expression

logger = logging.getLogger(__name__)

# 装饰器模式下 register() 原样返回被装饰的类，用 TypeVar 保住具体类型，
# 否则下游拿到的是 `type` 而丢失类身份。
_FactorClsT = TypeVar("_FactorClsT", bound=type)


class FactorBase(ABC):
    """
    因子基类

    所有因子都应继承此类并实现 compute 方法。

    使用示例:
        @FactorRegistry.register("ma_5", aliases=["MA5"])
        class MA5Factor(FactorBase):
            name = "ma_5"
            category = "technical"
            description = "5日移动平均线"

            def compute(self, symbol, end_date=None, **kwargs):
                from ..data.context import DataSourceContext
                from ..indicators import ma
                df = DataSourceContext.get_data_source().get_stock_daily(symbol, end_date=end_date, count=DEFAULT_COUNT)
                return ma(df['close'], 5)
    """

    name: str = ""
    category: str = ""
    description: str = ""
    # 详细说明：经济含义、数据口径、符号约定、缺失与局限等（用于展示/文档化；description 保持简短不变）
    detail: str = ""
    aliases: list[str] | None = None

    # ── 生命周期 ──
    # Lifecycle status of this factor inside the registry.
    #   - "active":     默认；正常参与计算/评估/挖掘
    #   - "deprecated": 仅保留供历史回测可复现；不进入新挖掘 / 不写 catalog
    #   - "retired":    已下线；list_factors(status=None) 才会看到
    # FactorRegistry.list_factors 默认只返回 status == "active" 的因子。
    # 注册时可在 register(..., status="deprecated") 显式指定；不传则取 factor 实例
    # 自带的 status，再无则 "active"。
    status: Literal["active", "deprecated", "retired"] = "active"

    def __init__(self, **kwargs):
        super().__init__()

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

    # ── 管道编排元数据 ──
    # 计算相位：数字越小越先执行。0=基础因子, 1=截面衍生, 2=截面变换
    phase: int = 0
    # 是否需要跨日期回填（季报/年报驱动型因子在写入时做 ffill+bfill）
    needs_backfill: bool = False
    # 是否为截面因子（compute_batch 内需读取全市场截面数据）
    cross_sectional: bool = False
    # 截面因子依赖的输入列名列表
    depends_on: list[str] | None = None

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
        start_date: str | None = None,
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
            start_date: 起始日期（可选）。传入后返回 [start_date, end_date] 区间的因子值
            end_date: 结束日期
            serial: True 时顺序执行（避免嵌套线程池 GIL 竞争）
            **kwargs: 其他参数（如 count, _skip_precheck）

        Returns:
            因子值矩阵 (index=Date, columns=Symbols)
            如果因子返回 DataFrame（如 macd, kdj, boll, adx），会展开为多列
        """
        _skip_precheck = kwargs.pop("_skip_precheck", False)
        # 兼容旧调用方式（start_date 仍在 kwargs 中）
        kw_start = kwargs.pop("start_date", None)
        if kw_start is not None:
            if start_date is not None and start_date != kw_start:
                logger.warning(
                    "compute_batch received start_date both as positional arg (%s) "
                    "and in **kwargs (%s). Using positional value.",
                    start_date,
                    kw_start,
                )
            else:
                start_date = kw_start
        if start_date and "count" not in kwargs:
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            estimated_trading_days = max(int((end - start).days * 0.7), 252)
            kwargs["count"] = estimated_trading_days + self.min_history

        # The precheck narrows symbols but keeps empty columns for short histories.
        requested_symbols = list(symbols)
        computed = {}
        errors = []
        error_lock = threading.Lock()
        from ..data.context import DataSourceContext

        _main_ds = DataSourceContext.get_data_source()
        from ..data.session_cache import SessionDataSource as _SDS

        def _compute_one(sym: str):
            try:
                DataSourceContext.set_data_source(_main_ds)
                return sym, self.compute(sym, end_date=end_date, **kwargs), None
            except Exception as e:
                with error_lock:
                    errors.append({"symbol": sym, "error": str(e)})
                return sym, pd.Series(dtype=float), e

        if not _skip_precheck and not serial and len(symbols) > 8:
            ds = self.data_source
            if ds is not None:
                _cnt = kwargs.get("count")
                if _cnt is not None and end_date is not None and isinstance(ds, _SDS):
                    ds._precheck_batch_reload(symbols, end_date, _cnt)
                else:
                    try:
                        ds.get_stock_daily(
                            symbols,
                            end_date=end_date,
                            count=_cnt,
                        )
                    except (TypeError, ValueError):
                        pass

        # 数据量预检：min_data_count > 0 时快速检查缓存，跳过数据不足的 symbol
        min_count = self.min_data_count
        if min_count > 0:
            sufficient = []
            _ds = self.data_source
            if isinstance(_ds, _SDS) and end_date is not None:
                _effective_end = pd.Timestamp(end_date)
                for sym in symbols:
                    _cached = _ds._find_daily_in_cache(str(sym).lower(), "qfq")
                    if _cached is None:
                        sufficient.append(sym)
                    elif _cached.empty:
                        computed[sym] = pd.Series(dtype=float)
                    else:
                        _df = _cached[_cached.index <= _effective_end]
                        if len(_df) >= min_count:
                            sufficient.append(sym)
                        else:
                            computed[sym] = pd.Series(dtype=float)
            else:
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

        if serial:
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
            _DFLT_WORKERS = int(
                os.getenv(
                    "ANALYSIS_FACTOR_WORKERS", str(max(1, (os.cpu_count() or 8) // 2))
                )
            )
            workers = _DFLT_WORKERS
            _done_count = 0
            _done_lock = threading.Lock()
            logger.debug(
                "      %s: parallel compute %d symbols (%d workers) ...",
                self.name,
                len(symbols),
                workers,
            )
            from concurrent.futures import FIRST_COMPLETED
            from concurrent.futures import wait as fut_wait

            # 放宽超时：原 max(120, n//50) 对大 symbol 集太短。
            # 5328 symbols → 120s（不够，91% 被取消）。
            # 放宽超时：原 max(120, n//50) 对大 symbol 集太短。
            # 5328 symbols → 120s（不够，91% 被取消）。
            # 改为 max(600, n//10) 给出 532s，留足时间让慢 symbol（数据源 I/O）完成。
            _symbol_timeout = max(600, len(symbols) // 10)
            _pool_poisoned = False
            _timeout_remaining: list[str] = []

            ex = ThreadPoolExecutor(max_workers=workers)
            try:
                futures_map = {ex.submit(_compute_one, s): s for s in symbols}
                pending = set(futures_map)
                while pending:
                    done, pending = fut_wait(
                        pending, timeout=_symbol_timeout, return_when=FIRST_COMPLETED
                    )
                    if not done:
                        stuck = len(pending)
                        logger.warning(
                            "      %s: %d/%d symbols still pending after %ds — "
                            "extending wait (not cancelling); "
                            "slow symbols: %s",
                            self.name,
                            stuck,
                            len(symbols),
                            _symbol_timeout,
                            [futures_map[f] for f in list(pending)[:10]],
                        )
                        # 不取消：继续等下一轮 wait，让慢 symbol 完成。
                        # 仅当所有 symbol 均极慢（极端情况）时，
                        # 上一轮已完成的 symbol 会被保留 computed 字典。
                        continue
                    for fut in done:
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
            except RuntimeError as e:
                if "interpreter shutdown" in str(e):
                    logger.warning(
                        "      %s: ThreadPool poisoned, "
                        "falling back to serial for %d symbols",
                        self.name,
                        len(symbols),
                    )
                    _pool_poisoned = True
                else:
                    raise
            finally:
                ex.shutdown(wait=False, cancel_futures=True)

            # Serial fallback for expired symbols (timeout recovery)
            if _timeout_remaining:
                remaining = [s for s in _timeout_remaining if s not in computed]
                if remaining:
                    logger.info(
                        "      %s: serial fallback for %d timed-out symbols ...",
                        self.name,
                        len(remaining),
                    )
                    for i, s in enumerate(remaining):
                        try:
                            sym, result, _err = _compute_one(s)
                            if sym not in computed:
                                computed[sym] = result
                        except Exception as e:
                            logger.warning(
                                "      %s: symbol %s fallback failed: %s",
                                self.name,
                                s,
                                e,
                            )
                            computed[s] = pd.Series(dtype=float)
                        if (i + 1) % 100 == 0:
                            logger.info(
                                "      %s: %d/%d symbols done (serial, %.0f%%)",
                                self.name,
                                i + 1,
                                len(remaining),
                                (i + 1) / len(remaining) * 100,
                            )
                else:
                    logger.info(
                        "      %s: all %d timed-out symbols already computed",
                        self.name,
                        len(_timeout_remaining),
                    )

            if _pool_poisoned:
                remaining = [s for s in symbols if s not in computed]
                if remaining:
                    logger.info(
                        "      %s: serial fallback for %d symbols ...",
                        self.name,
                        len(remaining),
                    )
                for i, s in enumerate(remaining):
                    sym, result, _err = _compute_one(s)
                    computed[sym] = result
                    if (i + 1) % 100 == 0:
                        logger.info(
                            "      %s: %d/%d symbols done (serial, %.0f%%)",
                            self.name,
                            i + 1,
                            len(remaining),
                            (i + 1) / len(remaining) * 100,
                        )

        if self.error_policy == "strict" and errors:
            raise FactorComputeError(
                f"Factor '{self.name}' compute failed: {errors[0]['error']}"
            )

        results = {}
        is_multi_col = False
        sub_columns = None
        first_non_empty_seen = False

        # Futures finish out of order. Keep the API's requested symbol order
        # for both single-output and multi-output indicators.
        for symbol in requested_symbols:
            if symbol not in computed:
                continue
            result = computed[symbol]
            if isinstance(result, pd.DataFrame) and not result.empty:
                if not first_non_empty_seen:
                    sub_columns = result.columns.tolist()
                    is_multi_col = len(sub_columns) > 1
                    first_non_empty_seen = True
                if result.columns.tolist() != sub_columns:
                    raise FactorComputeError(
                        f'Factor "{self.name}" multi-column output mismatch: '
                        f"symbol {symbol} has columns {list(result.columns)} but expected {sub_columns}"
                    )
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
            # singular snapshot (start==end): skip filter — let compute()'s
            # internal _apply_filter handle end_date slicing.
            # quarterly-report factors (e.g. yoy_eps) have report_date index
            # that would otherwise all be < start_date='2026-07-22'.
            if start_date and end_date and start_date == end_date:
                return df
            if start_date and not df.empty:
                try:
                    if df.index.inferred_type != "datetime64":
                        df.index = pd.to_datetime(df.index, errors="coerce")
                    start_ts = pd.Timestamp(start_date)
                    df = df.loc[df.index >= start_ts]
                except Exception:
                    pass
            return df

        if is_multi_col:
            frames = []
            for col_name, symbol_dict in results.items():
                if not isinstance(symbol_dict, dict):
                    continue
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
        # keep="last": 容忍上游少量重复日期，保留最新值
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
        # keep="last": 容忍上游少量重复日期，保留最新值
        if dups.any():
            logger.warning(
                "Factor '%s': dropping %d duplicate index entries from concatenated result",
                self.name,
                dups.sum(),
            )
            concatenated = concatenated.loc[~dups]
        try:
            concatenated = concatenated.sort_index()
        except TypeError:
            pass
        return _filter_by_start(concatenated)

    @staticmethod
    def _standardize_daily(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """统一单只股票日线 DataFrame 格式：整数索引、确保 date 列、设置 symbol。"""
        if "date" in df.columns:
            df = df.reset_index(drop=True)
        else:
            df = df.reset_index()
            if df.columns[0] not in ("date", "symbol"):
                df = df.rename(columns={df.columns[0]: "date"})
        df["date"] = pd.to_datetime(df["date"], format="mixed")
        df["symbol"] = symbol
        return df

    @property
    def params(self) -> dict[str, Any]:
        """返回因子可调参数（子类可重写）"""
        return {}

    @staticmethod
    def current_data_source():
        """Resolve the active thread-local source for both panel and scalar factors."""
        from ..data.context import DataSourceContext

        return DataSourceContext.get_data_source()

    @property
    def data_source(self):
        """获取数据源"""
        return self.current_data_source()


class VectorizedFactorBase(FactorBase):
    """向量化（批量）因子基类。

    子类只需实现 ``compute_batch``（面板向量化计算），无需再写单股 ``compute``。
    这里给出默认 ``compute``：对单个 symbol 委托 ``compute_batch`` 后取该列，
    从而满足 FactorBase 的抽象方法契约（否则纯批量因子无法实例化/注册）。

    注意：子类必须覆写 ``compute_batch``，否则会与 FactorBase.compute_batch
    的默认实现（循环调用 ``compute``）互相无限递归。
    """

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series | pd.DataFrame:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty:
            return pd.Series(dtype=float)
        if symbol in df.columns:
            return df[symbol]
        # 单列输出（列名为因子名而非 symbol）时直接返回该列
        if df.shape[1] == 1:
            return df.iloc[:, 0]
        return pd.Series(dtype=float)


class ExpressionFactor(FactorBase):
    """
    表达式因子 - 通过字符串表达式计算因子

    支持的语法:
    1. 价格列: open, high, low, close, volume (以及 O, H, L, C, V)
    2. 技术指标: SMA, EMA, RSI, MACD, ATR, BBANDS, OBV, CCI, ADX 等
    3. 麦语言函数: REF, HHV, LLV, SUM, COUNT, CROSS, EVERY, EXIST, UP, DOWN, IF, BARSLAST 等
    4. 数学函数: np.log, np.abs, np.sqrt, np.power, np.maximum, np.minimum
    5. QuantGPT 风格算子 (单票 Series 级):
       - 元素: sign, exp, tanh, sigmoid, scale
       - 时序: ts_shift, ts_delta, decay_linear, ts_product, ts_av_diff,
         ts_zscore, ts_argmax, ts_argmin, ts_corr, ts_cov
       - 截面(降级): rank, zscore, group_rank, group_zscore
       - 特殊: trade_when, boll_upper/lower/mid, adv
       - Phase2: ts_skewness, ts_kurtosis, ts_ir, ts_backfill, ts_regression,
         normalize, quantile, pasteurize, bucket, days_from_last_change,
         vector_neut, group_neutralize, vec_avg/sum/min/max
       - 变量: vwap, returns, cap, day, weekday, month

    注意:
    - rank/zscore/group_rank/group_zscore 在单票模式为该股历史序列内变换，非全市场截面
    - 全市场截面请用 evaluate_panel_expression("rank(close)", panel, raw_columns=...)
    - trade_when 仅支持单票，不支持 Panel 批量表达式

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
        self._compiled_code: str | None = None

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
        """委托给 expression.evaluator.evaluate_expression"""
        return evaluate_expression(
            self.expression, df, ExpressionFactor._expression_funcs
        )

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


class CrossSectionalFactor(FactorBase):
    """横截面变换因子 — 依赖全市场截面数据。

    这种因子不按个股独立 compute，而是读取已有因子列的截面值，
    做截面运算（rank / zscore / OLS 残差 / FF3 回归）后输出新列。

    子类需设置:
    - cs_transform: 变换函数 (date, symbols, df_columns, data_source)
    - depends_on: 依赖的因子列名列表
    """

    name: str = ""
    category: str = "guosheng"
    cross_sectional: bool = True
    phase: int = 2
    description: str = ""

    # 变换函数签名: (date, symbols, df_columns, data_source=None) -> {col: Series}
    cs_transform = None
    depends_on: list[str] | None = None

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """通过 factor_store 读取依赖列，应用截面变换。

        从 kwargs 接收预加载的 _daily_df（包含 date, symbol, 及各因子列），
        或 _df_columns + _date_symbols，合并后做截面变换。
        此方法由 _phase_cross_sectional 调用（或直接通过 FactorRegistry）。
        """
        ds = self.data_source

        date_str = end_date or start_date

        daily: pd.DataFrame = kwargs.get("_daily_df")
        if daily is not None:
            df_columns = {
                c: daily[c].values for c in daily.columns if c not in ("date", "symbol")
            }
            date_symbols = list(daily["symbol"].values)
        else:
            df_columns = kwargs.get("_df_columns")
            date_symbols = kwargs.get("_date_symbols")
            if df_columns is None or date_symbols is None:
                return pd.DataFrame()

        if self.cs_transform is None:
            return pd.DataFrame()
        transform_fn = self.cs_transform
        if hasattr(transform_fn, "__func__"):
            transform_fn = transform_fn.__func__
        result_cols = transform_fn(date_str, date_symbols, df_columns, data_source=ds)
        if not result_cols:
            return pd.DataFrame()

        result = pd.DataFrame({"date": date_str, "symbol": date_symbols})
        for col_name, series in result_cols.items():
            result[col_name] = series.values
        return result[result["symbol"].isin(symbols)]


class AliasConflictError(ValueError):
    """别名冲突——同别名已映射到另一因子，或别名会遮蔽已注册因子。"""

    def __init__(self, alias: str, existing: str, new: str, kind: str) -> None:
        self.alias = alias
        self.existing = existing
        self.new = new
        self.kind = kind  # "remap" | "shadow"
        msg = (
            f"Alias conflict ({kind}): alias '{alias}' was mapped to "
            f"'{existing}', now overwritten by '{new}'. "
            f"Call FactorRegistry.set_strict_alias_check(False) to demote "
            f"to a warning, or fix the conflicting register() call."
        )
        super().__init__(msg)


class _RegistrySnapshot(TypedDict):
    factors: dict[str, FactorBase]
    aliases: dict[str, str]
    fully_loaded: bool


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
    _lazy_loader: Callable[[str], bool] | None = None
    _fully_loaded: bool = False

    # 别名冲突严格模式开关（默认 False 保持向后兼容）。
    # set_strict_alias_check(True) 后，任何新增冲突将直接 raise AliasConflictError，
    # 而不是只写 warning log。CI / pre-commit 可调用此 API 校验全 registry 无冲突。
    _strict_alias_check: bool = False
    # 已记录的冲突列表（每次冲突追加一条 {"alias","existing","new"} 字典），
    # 供 import 后做一次性审计。不会自动清空。
    _alias_conflicts: list[dict[str, str]] = []

    # PanelContext 跨调用缓存（避免重复加载/对齐财务/估值/分析师数据）
    _panel_ctx_cache: dict = {}
    _panel_ctx_cache_lock = threading.RLock()
    _MAX_PANEL_CTX_CACHE_SIZE = 1

    @overload
    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls: None = None,
        aliases: list[str] | None = None,
        **kwargs: Any,
    ) -> Callable[[_FactorClsT], _FactorClsT]: ...

    @overload
    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls: FactorBase | type | Callable[..., Any],
        aliases: list[str] | None = None,
        **kwargs: Any,
    ) -> FactorBase: ...

    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls: FactorBase | type | Callable[..., Any] | None = None,
        aliases: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        统一注册入口

        类型契约（见上方 @overload）：
        - ``factor_or_cls=None``（装饰器模式）→ 返回装饰器，原样透传被装饰的类。
          此前统一标注成 ``FactorBase | type``，导致每个
          ``@FactorRegistry.register(...)`` 都被 mypy 判为
          ``"FactorBase" not callable``（全仓 1312 条）。
        - 传入实例/类/函数（直接模式）→ 返回注册好的 FactorBase 实例。

        Args:
            name: 因子唯一标识
            factor_or_cls: 因子实例 / 因子类 / 可调用函数 / None（装饰器模式）
            aliases: 别名列表
            **kwargs: 函数注册时的额外参数
                - inputs, params, output_names, category, description, default_count
                - status: 因子生命周期状态（"active" / "deprecated" / "retired"），
                  覆盖实例自带 status；不传则沿用实例 status，再无则 "active"。
                  装饰器模式不支持（请直接在类体里覆盖 ``status``）。

        Returns:
            - 装饰器模式: 返回装饰器函数
            - 直接调用模式: 返回注册的因子实例
        """
        with cls._lock:
            if factor_or_cls is None:
                return cls._register_decorator(name, aliases)
            return cls._register_direct(name, factor_or_cls, aliases, **kwargs)

    @classmethod
    def set_strict_alias_check(cls, enabled: bool = True) -> None:
        """切换别名冲突严格模式。

        - True:  遇到冲突直接 raise AliasConflictError，注册中止
        - False: 只写 warning log，注册继续（旧行为，默认）
        """
        with cls._lock:
            cls._strict_alias_check = enabled

    @classmethod
    def get_alias_conflicts(cls) -> list[dict[str, str]]:
        """返回自模块导入以来累积的别名冲突列表（不会自动清空）。

        每条: {"alias": str, "existing": str, "new": str, "kind": "remap"|"shadow"}
        """
        with cls._lock:
            return list(cls._alias_conflicts)

    @classmethod
    def clear_alias_conflicts(cls) -> None:
        """手工清空累积的别名冲突日志。"""
        with cls._lock:
            cls._alias_conflicts.clear()

    @classmethod
    def _register_alias_locked(cls, alias_lower: str, canonical: str):
        """线程安全的别名注册，检测并跳过冲突，不遮蔽已注册因子。

        两种冲突情况：
        - shadow: 别名键与已注册因子同名 → 跳过（get() 优先查 __factors）
        - remap: 别名键已被映射到不同规范名 → 跳过（保留首次映射）
        """
        if alias_lower == canonical:
            return  # 自我引用，跳过冗余
        existing = cls.__aliases.get(alias_lower)
        if existing is not None and existing != canonical:
            cls._alias_conflicts.append(
                {
                    "alias": alias_lower,
                    "existing": existing,
                    "new": canonical,
                    "kind": "remap",
                }
            )
            if cls._strict_alias_check:
                raise AliasConflictError(alias_lower, existing, canonical, "remap")
            logger.debug(
                "Alias remap skipped: '%s' -> '%s' (existing: '%s')",
                alias_lower,
                canonical,
                existing,
            )
            return  # 跳过，保留首次映射
        if alias_lower in cls.__factors:
            # get() 优先查 __factors，所以同名别名不会影响查询结果
            cls._alias_conflicts.append(
                {
                    "alias": alias_lower,
                    "existing": alias_lower,
                    "new": canonical,
                    "kind": "shadow",
                }
            )
            if cls._strict_alias_check:
                raise AliasConflictError(alias_lower, alias_lower, canonical, "shadow")
            logger.debug(
                "Alias shadow skipped: '%s' is a registered factor, ignoring alias -> '%s'",
                alias_lower,
                canonical,
            )
            return  # 跳过，不遮蔽已注册因子
        cls.__aliases[alias_lower] = canonical

    @classmethod
    def _post_register(cls, instance: FactorBase, name: str) -> None:
        """Post-registration checks (e.g. cycle detection)."""
        from analysis_v2.core.oscillator_set import is_oscillator

        from .compound import CompoundExpressionFactor, _check_dependency_cycles

        # Cached panels and dynamically generated indicator columns may be
        # registered after the first sweep, sometimes with lowercase names.
        if is_oscillator(name) and instance.status == "active":
            instance.status = "deprecated"
        if isinstance(instance, CompoundExpressionFactor):
            _check_dependency_cycles(name)

    @classmethod
    def _register_decorator(cls, name: str, aliases: list[str] | None = None):
        """装饰器模式：注册因子类"""

        def decorator(factor_class: type) -> type:
            factor = factor_class()
            factor.name = name
            if factor.aliases is None:
                factor.aliases = []
            with cls._lock:
                if name in cls.__factors:
                    existing = cls.__factors[name]
                    existing_has_batch = (
                        type(existing).compute_batch is not FactorBase.compute_batch
                    )
                    new_has_batch = (
                        type(factor).compute_batch is not FactorBase.compute_batch
                    )
                    if existing_has_batch and not new_has_batch:
                        logger.debug(
                            "Factor '%s' keeps existing (has compute_batch), "
                            "skips non-batch overwrite from %s",
                            name,
                            factor_class.__name__,
                        )
                        if aliases:
                            for alias in aliases:
                                cls._register_alias_locked(alias.lower(), name)
                        return factor_class
                    logger.debug("Factor '%s' already registered, overwriting", name)
                cls.__factors[name] = factor
                cls._post_register(factor, name)
                if name.lower() != name:
                    cls._register_alias_locked(name.lower(), name)
                if aliases:
                    for alias in aliases:
                        cls._register_alias_locked(alias.lower(), name)
            return factor_class

        return decorator

    @classmethod
    def _register_direct(
        cls, name: str, factor_or_cls, aliases: list[str] | None = None, **kwargs
    ):
        """直接调用模式：根据类型自动分发"""
        # Lifecycle status override (kwargs 优先于实例自带，留下游显式 deprecated 注册)
        status_override = kwargs.pop("status", None)
        if status_override is not None and status_override not in (
            "active",
            "deprecated",
            "retired",
        ):
            raise ValueError(
                f"Invalid status={status_override!r} for factor '{name}'. "
                "Expected one of: 'active', 'deprecated', 'retired'."
            )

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

        if status_override is not None:
            instance.status = status_override

        if instance.aliases is None:
            instance.aliases = []

        with cls._lock:
            if name in cls.__factors:
                existing = cls.__factors[name]
                existing_has_batch = (
                    type(existing).compute_batch is not FactorBase.compute_batch
                )
                new_has_batch = (
                    type(instance).compute_batch is not FactorBase.compute_batch
                )
                if existing_has_batch and not new_has_batch:
                    logger.debug(
                        "Factor '%s' keeps existing (has compute_batch), "
                        "skips non-batch overwrite from %s",
                        name,
                        type(instance).__name__,
                    )
                    if aliases:
                        for alias in aliases:
                            cls._register_alias_locked(alias.lower(), name)
                    return existing
                logger.debug("Factor '%s' already registered, overwriting", name)
            cls.__factors[name] = instance
            cls._post_register(instance, name)
            if name.lower() != name:
                cls._register_alias_locked(name.lower(), name)
            if aliases:
                for alias in aliases:
                    cls._register_alias_locked(alias.lower(), name)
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
            raise ValueError(
                f"Expression syntax error for factor '{name}': {expression}\n{e}"
            )

        with cls._lock:
            if name in cls.__factors:
                existing = cls.__factors[name]
                if not isinstance(existing, ExpressionFactor):
                    logger.debug(
                        "Class-based factor '%s' already registered, skipping expression overwrite",
                        name,
                    )
                    if aliases:
                        for alias in aliases:
                            cls._register_alias_locked(alias.lower(), name)
                    return cls.__factors[name]
                logger.debug(
                    "Expression factor '%s' already registered, overwriting", name
                )

        factor = ExpressionFactor(
            name=name,
            expression=expression,
            description=description,
            category=category,
            detail=detail,
        )

        with cls._lock:
            cls.__factors[name] = factor
            if name.lower() != name:
                cls._register_alias_locked(name.lower(), name)

            if aliases:
                for alias in aliases:
                    cls._register_alias_locked(alias.lower(), name)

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
    def auto_discover(cls, directory: str | Path | None = None) -> int:
        """扫描目录树, 触发 @FactorRegistry.register 与 @register_plugin.

        Phase 1: 复用 mining.plugin.auto_discover 的扫描逻辑.
        Phase 3+ 迁移完成后, 同时也能直接发现 factors/ 目录下用 @FactorRegistry.register
        装饰的 PanelFactorBase 子类 — 不需要 _PLUGINS.

        Returns:
            新加载的 plugin / factor 数量.
        """
        from ..mining.plugin import auto_discover as _plugin_autodiscover
        from ..mining.plugin import plugin_count as _plugin_count

        if directory is None:
            # 默认扫描 analysis_v2/plugins/（向后兼容）
            directory = str(Path(__file__).resolve().parents[1] / "plugins")

        n_before = _plugin_count()
        _plugin_autodiscover(directory)
        n_after = _plugin_count()
        n_new = max(0, n_after - n_before)

        # 同时返回本轮新进入 FactorRegistry 的数量 (含传统 factor)
        # 注意: plugin 的 @register_plugin 已 Phase 2 改造, 会同时注册到 FactorRegistry
        logger.info(
            "FactorRegistry.auto_discover(%s): loaded %d new plugins (total %d in _PLUGINS)",
            directory,
            n_new,
            n_after,
        )
        return n_new

    @classmethod
    def set_lazy_loader(cls, loader: Callable[[str], bool]) -> None:
        """设置惰性加载回调。

        FactorRegistry.get() 在因子不存在时会调用此回调尝试加载更多模块。
        回调接收因子名（小写），返回 True 表示有新的模块被加载（应重试查找）。
        """
        cls._lazy_loader = loader

    @classmethod
    def get(cls, name: str) -> FactorBase:
        """
        获取因子

        Args:
            name: 因子名称或别名

        Returns:
            因子实例

        Raises:
            ValueError: 如果 name 为 None 或因子不存在
        """
        if name is None:
            msg = "FactorRegistry.get(): name must not be None"
            raise ValueError(msg)
        name_lower = name.lower()
        while True:
            with cls._lock:
                canonical = cls.__aliases.get(name_lower, name_lower)
                factor = cls.__factors.get(canonical)
            if factor is not None:
                return factor
            if cls._lazy_loader is not None and cls._lazy_loader(name_lower):
                continue
            break
        if name_lower.startswith("signal_"):
            # 2026-08-15：signal_* 桥接因子的注册责任从 factors 移到了 signals。
            # 以前 `factors/__init__.py` 的懒加载表里有一条指向
            # `factors/signal_factors.py` 存根的映射，由存根 `import *` 把
            # `signals/signal_factors.py` 拉起来——那让 L1 的 factors 静态依赖
            # 了 L2 的 signals。现在改由 `signals/__init__.py` 自己触发注册。
            # 代价是只 import factors 时这批因子不在表里，给个能直接照做的提示，
            # 而不是让人对着 "Unknown factor" 猜。
            msg = (
                f"Unknown factor: {name}。signal_* 因子由 analysis_v2.signals "
                f"在被 import 时注册，请先 `import analysis_v2.signals`（或直接 "
                f"`from analysis_v2.signals.signal_factors import ...`）后重试。"
            )
            raise ValueError(msg)
        raise ValueError(f"Unknown factor: {name}")

    @classmethod
    def get_meta(cls, name: str) -> dict | None:
        """快速获取因子元信息（category, cross_sectional），避免完整实例化。

        相比 get() 的优点是：
        - 只读取 __factors 字典中已有的因子，不触发额外计算/副作用
        - 返回 dict 而非 FactorBase 对象，适合批量遍历

        Returns:
            {"category": str, "cross_sectional": bool} | None
        """
        name_lower = name.lower()
        with cls._lock:
            canonical = cls.__aliases.get(name_lower, name_lower)
            factor = cls.__factors.get(canonical)
        if factor is None and cls._lazy_loader is not None:
            if cls._lazy_loader(name_lower):
                with cls._lock:
                    canonical = cls.__aliases.get(name_lower, name_lower)
                    factor = cls.__factors.get(canonical)
        if factor is None:
            return None
        return {
            "category": factor.category,
            "cross_sectional": getattr(factor, "cross_sectional", False),
        }

    @classmethod
    def compute_batch(
        cls,
        name: str,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        批量计算指定因子
        """
        kwargs.pop("_skip_precheck", None)
        factor = cls.get(name)
        return factor.compute_batch(
            symbols,
            end_date=end_date,
            serial=serial,
            start_date=start_date,
            **kwargs,
        )

    @classmethod
    def _build_shared_panel_ctx(
        cls,
        symbols: list[str],
        start_date: str | None,
        end_date: str | None,
        max_min_history: int,
        count: int | None = None,
        # ── 新增 ──
        include_financial: bool = False,
        include_valuation: bool = False,
        include_broadcast: bool = False,
        include_events: bool = False,
        include_industry: bool = False,
        include_analyst: bool = False,
    ):
        """构建共享 PanelContext，供 compute_factors_batch 中所有因子复用。

        一次性加载全量 OHLCV 面板数据（按 symbol/date 排序），
        所有因子通过 _ctx 参数共享，避免重复 I/O 和中间量重复计算。
        """
        from ..data.context import DataSourceContext
        from ._panel_ctx import PanelContext

        ds = DataSourceContext.get_data_source()

        if start_date and not count:
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            count = max(int((end - start).days * 0.7), 252) + max_min_history
        fetch_count = max((count or 300) + 50, 250)

        raw = ds.get_stock_daily(
            symbols, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        from ._vectorize import coerce_symbol_panel_to_dict

        raw_dict = coerce_symbol_panel_to_dict(raw)
        if raw_dict is None:
            return PanelContext(
                pd.DataFrame(
                    {
                        "date": pd.Series(dtype="datetime64[ns]"),
                        "symbol": pd.Series(dtype=str),
                    }
                ),
                count=count,
                start_date=start_date,
                include_financial=include_financial,
                include_valuation=include_valuation,
                include_broadcast=include_broadcast,
                include_events=include_events,
                include_industry=include_industry,
                include_analyst=include_analyst,
                symbols=symbols,
                data_source=ds,
            )

        # P1: parallelize standardize_daily (mostly I/O-bound, good for threads)
        _std_inputs = [(sym, raw_dict.get(sym)) for sym in symbols]
        _std_inputs = [
            (s, df) for s, df in _std_inputs if df is not None and not df.empty
        ]
        if len(_std_inputs) > 100:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=8) as _pool:
                parts = list(
                    _pool.map(
                        lambda args: FactorBase._standardize_daily(args[1], args[0]),
                        _std_inputs,
                    )
                )
        else:
            parts = [FactorBase._standardize_daily(df, sym) for sym, df in _std_inputs]

        if not parts:
            return PanelContext(
                pd.DataFrame(
                    {
                        "date": pd.Series(dtype="datetime64[ns]"),
                        "symbol": pd.Series(dtype=str),
                    }
                ),
                count=count,
                start_date=start_date,
                include_financial=include_financial,
                include_valuation=include_valuation,
                include_broadcast=include_broadcast,
                include_events=include_events,
                include_industry=include_industry,
                include_analyst=include_analyst,
                symbols=symbols,
                data_source=ds,
            )

        panel = pd.concat(parts, ignore_index=True)
        panel = panel.sort_values(["symbol", "date"], kind="mergesort").reset_index(
            drop=True
        )
        return PanelContext(
            panel,
            count=count,
            start_date=start_date,
            include_financial=include_financial,
            include_valuation=include_valuation,
            include_broadcast=include_broadcast,
            include_events=include_events,
            include_industry=include_industry,
            include_analyst=include_analyst,
            symbols=symbols,
            start_dt=pd.Timestamp(start_date) if start_date else None,
            end_dt=pd.Timestamp(end_date) if end_date else None,
            data_source=ds,
        )

    @classmethod
    def _build_shared_panel_ctx_cached(
        cls,
        symbols: list[str],
        start_date: str | None,
        end_date: str | None,
        max_min_history: int,
        count: int | None = None,
        include_financial: bool = False,
        include_valuation: bool = False,
        include_broadcast: bool = False,
        include_events: bool = False,
        include_industry: bool = False,
        include_analyst: bool = False,
    ):
        """_build_shared_panel_ctx 的缓存版本。"""
        # 缓存键：symbols/count/start_date/end_date/include_*。
        # start_date/end_date 会影响 _build_shared_panel_ctx 内按 count+end_date 反推的窗口，
        # 不同 end_date 会拉到不同数据，跨 chunk 的 count 相同也不共享 ctx。

        cache_key_parts = [
            tuple(sorted(symbols)),
            max_min_history,
            count or "",
            start_date or "",
            end_date or "",
            include_financial,
            include_valuation,
            include_broadcast,
            include_events,
            include_industry,
            include_analyst,
        ]
        cache_key = tuple(cache_key_parts)
        if cache_key in cls._panel_ctx_cache:
            return cls._panel_ctx_cache[cache_key]

        ctx = cls._build_shared_panel_ctx(
            symbols,
            start_date,
            end_date,
            max_min_history,
            count=count,
            include_financial=include_financial,
            include_valuation=include_valuation,
            include_broadcast=include_broadcast,
            include_events=include_events,
            include_industry=include_industry,
            include_analyst=include_analyst,
        )

        with cls._panel_ctx_cache_lock:
            if len(cls._panel_ctx_cache) >= cls._MAX_PANEL_CTX_CACHE_SIZE:
                cls._panel_ctx_cache.pop(next(iter(cls._panel_ctx_cache)))
            cls._panel_ctx_cache[cache_key] = ctx
        return ctx

    @classmethod
    def compute_factors_batch(
        cls,
        names: list[str],
        symbols: list[str],
        end_date: str | None = None,
        collect_errors: bool = False,
        serial: bool = False,
        start_date: str | None = None,
        skip_panel_ctx: bool = False,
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
            start_date: 起始日期（可选）
            skip_panel_ctx: True 时跳过共享 PanelContext 构建，
                因子回退到逐 symbol 调用 compute()（慢但内存低、易调试）

        Returns:
            如果 collect_errors=False: {factor_name: DataFrame}
            如果 collect_errors=True: {"results": {factor_name: DataFrame}, "errors": [{"factor": str, "symbol": str, "error": str}]}
        """
        results = {}
        errors = []
        _timings: list[tuple[str, float]] = []
        _lock = threading.Lock()
        from ..data.context import DataSourceContext

        _main_ds = DataSourceContext.get_data_source()
        factor_workers = kwargs.pop("factor_workers", None)

        # ── P0: Auto-wrap in SessionDataSource for large symbol sets ──
        _own_session = False
        if (
            len(symbols) > 50
            and end_date is not None
            and "SessionDataSource" not in type(_main_ds).__name__
        ):
            try:
                from ..data.session_cache import SessionDataSource

                _original_ds = _main_ds
                _main_ds = SessionDataSource(_original_ds, symbols, end_date)
                DataSourceContext.set_data_source(_main_ds)
                _own_session = True
                logger.info(
                    "  Auto-wrapped SessionDataSource (%d symbols, end=%s)",
                    len(symbols),
                    end_date,
                )
            except Exception:
                logger.warning("  Failed to wrap SessionDataSource", exc_info=True)

        # 注册共享 PanelContext builder（延迟构建，首个因子触发时才加载数据）
        max_min_history = 0
        _needs_panel_ctx = False
        for name in names:
            try:
                factor = cls.get(name)
                max_min_history = max(max_min_history, factor.min_history)
                if (
                    not _needs_panel_ctx
                    and "_ctx" in inspect.signature(factor.compute_batch).parameters
                ):
                    _needs_panel_ctx = True
            except ValueError:
                continue

        # Determine which non-OHLCV data types are needed based on factor categories
        category_data_map = {
            "financial": {"financial", "valuation"},
            "quality": {"financial", "valuation"},
            "valuation": {"valuation"},
            "defense_value": {"valuation"},
            "growth": {"financial", "valuation"},
            "guosheng": {"financial", "valuation"},
            "barra": {"financial", "valuation", "broadcast"},
            "macro": {"broadcast"},
            "sentiment": {"broadcast"},
            "news": {"broadcast"},
            "events": {"events"},
            "northbound": {"events", "broadcast"},
            "industry": {"industry"},
            "analyst": {"analyst"},
        }

        need_financial = False
        need_valuation = False
        need_broadcast = False
        need_events = False
        need_industry = False
        need_analyst = False

        for name in names:
            try:
                factor = cls.get(name)
                cat = factor.category or ""
                needed = category_data_map.get(cat, set())
                if "financial" in needed:
                    need_financial = True
                if "valuation" in needed:
                    need_valuation = True
                if "broadcast" in needed:
                    need_broadcast = True
                if "events" in needed:
                    need_events = True
                if "industry" in needed:
                    need_industry = True
                if "analyst" in needed:
                    need_analyst = True
            except ValueError:
                continue

        # 构建局部 LazyPanelCtx（闭包捕获，每个 compute_factors_batch 调用独立），
        # 避免模块级全局 _batch_ctx 在多线程并行时发生竞态覆盖/清空。
        from ._panel_ctx import LazyPanelCtx

        _local_batch_ctx: LazyPanelCtx | None = None
        if not skip_panel_ctx and _needs_panel_ctx:
            has_data_needs = (
                need_financial
                or need_valuation
                or need_broadcast
                or need_events
                or need_industry
                or need_analyst
            )
            if has_data_needs:
                _local_batch_ctx = LazyPanelCtx(
                    lambda: cls._build_shared_panel_ctx_cached(
                        symbols,
                        start_date,
                        end_date,
                        max_min_history,
                        count=kwargs.get("count"),
                        include_financial=need_financial,
                        include_valuation=need_valuation,
                        include_broadcast=need_broadcast,
                        include_events=need_events,
                        include_industry=need_industry,
                        include_analyst=need_analyst,
                    )
                )
            else:
                _local_batch_ctx = LazyPanelCtx(
                    lambda: cls._build_shared_panel_ctx_cached(
                        symbols,
                        start_date,
                        end_date,
                        max_min_history,
                        count=kwargs.get("count"),
                    )
                )

        # ── Batch-level precheck: call _precheck_batch_reload once for all factors ──
        if (
            "SessionDataSource" in type(_main_ds).__name__
            and end_date is not None
            and len(symbols) > 8
        ):
            try:
                _cnt = kwargs.get("count")
                if _cnt is None and start_date:
                    _start = pd.Timestamp(start_date)
                    _end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
                    _cnt = max(int((_end - _start).days * 0.7), 252) + max_min_history
                if _cnt is not None:
                    _main_ds._precheck_batch_reload(symbols, end_date, _cnt)
            except Exception:
                pass

        n = len(names)
        # P3: when using factor-level thread pool, force serial per-factor
        # to avoid nested ThreadPoolExecutor contention
        _use_parallel = n > 4

        def _comp(name):
            try:
                DataSourceContext.set_data_source(_main_ds)
                kwargs_ = dict(kwargs)
                kwargs_["serial"] = serial
                kwargs_["_skip_precheck"] = True
                # 显式传入 _ctx，仅对声明了 _ctx 参数的因子传递（并行安全）
                if _local_batch_ctx is not None:
                    factor = cls.get(name)
                    if "_ctx" in inspect.signature(factor.compute_batch).parameters:
                        kwargs_["_ctx"] = _local_batch_ctx
                logger.debug(
                    "      factor '%s' starting (%d symbols) ...",
                    name,
                    len(symbols),
                )
                t0 = time.perf_counter()
                df = cls.compute_batch(
                    name,
                    symbols,
                    end_date=end_date,
                    start_date=start_date,
                    **kwargs_,
                )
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
            except Exception as e:
                logger.error("    factor '%s' FAILED: %s", name, e, exc_info=True)
                with _lock:
                    results[name] = pd.DataFrame()
                    _timings.append((name, 0.0))
                    if collect_errors:
                        errors.append(
                            {"factor": name, "symbol": "ALL", "error": str(e)}
                        )

        try:
            if not _use_parallel:
                for name in names:
                    _comp(name)
            else:
                from concurrent.futures import FIRST_COMPLETED
                from concurrent.futures import wait as fut_wait

                # 单因子超时：120s/因子 是 alpha101/191 类向量化上限；
                # financial per-symbol 因子（adm_exp_ratio 535s 等）按本阈值超时，
                # 仅取消该因子、不影响同批其他因子。原逻辑用 len(names)*120 作为
                # 整批超时，一遇慢因子整批 15 个全废，2025 全量跑因此浪费 4h。
                _factor_timeout = max(120, 600)  # 600s/factor
                if factor_workers is not None and factor_workers > 0:
                    nw = min(n, factor_workers)
                else:
                    nw = min(n, max(2, (os.cpu_count() or 8) // 4))
                ex = ThreadPoolExecutor(max_workers=nw)
                try:
                    for i, name in enumerate(names, 1):
                        logger.debug("  queuing factor [%d/%d] '%s' ...", i, n)
                    fs = [ex.submit(_comp, name) for name in names]
                    name_by_future: dict[object, str] = {}
                    for f, name in zip(fs, names, strict=True):
                        name_by_future[f] = name
                    pending = set(fs)
                    while pending:
                        done, pending = fut_wait(
                            pending,
                            timeout=_factor_timeout,
                            return_when=FIRST_COMPLETED,
                        )
                        if not done:
                            # 单因子超时：仅取消这一批待 running 最久的因子，
                            # 其余 pending 继续等下一轮 wait。
                            stuck_names = [
                                name_by_future[f] for f in list(pending)[:10]
                            ]
                            logger.error(
                                "%d factors still pending after %ds (slow: %s) — "
                                "letting them continue; will skip individually "
                                "if they exceed 2x timeout)",
                                len(pending),
                                _factor_timeout,
                                stuck_names,
                            )
                            # 二次等待：再给一倍时间，仍未完成才单独跳过
                            done2, pending = fut_wait(
                                pending,
                                timeout=_factor_timeout,
                                return_when=FIRST_COMPLETED,
                            )
                            done |= done2
                            if not done2:
                                for f in pending:
                                    factor_name_t = name_by_future[f]
                                    logger.error(
                                        "factor '%s' TIMEOUT after %ds, "
                                        "skipping this factor only",
                                        factor_name_t,
                                        2 * _factor_timeout,
                                    )
                                    f.cancel()
                                    with _lock:
                                        results[factor_name_t] = pd.DataFrame()
                                break
                        for f in done:
                            _ = f.result()
                finally:
                    ex.shutdown(wait=False, cancel_futures=True)

            if _timings:
                _timings.sort(key=lambda x: x[1], reverse=True)
                total = sum(t for _, t in _timings)
                if total >= 0.1:
                    detail = ", ".join(f"{n}={t:.1f}s" for n, t in _timings)
                    logger.info("  factor timings [total=%.1fs]: %s", total, detail)

                slow_threshold = 30.0
                for name, t in _timings:
                    if t >= slow_threshold:
                        logger.warning(
                            "  SLOW factor '%s' took %.1fs (≥%.0fs threshold)",
                            name,
                            t,
                            slow_threshold,
                        )

                slow_ones = [(n, t) for n, t in _timings if t >= 1.0]
                if slow_ones:
                    detail = ", ".join(f"{n}={t:.1f}s" for n, t in slow_ones)
                    logger.info("  slow factors (>=1s): %s", detail)

            if collect_errors:
                return {"results": results, "errors": errors}
            return results
        finally:
            # P1-3: 每个 sub-batch 结束后清理 PanelContext 派生缓存
            if _local_batch_ctx is not None:
                try:
                    _local_batch_ctx._ensure().clear_derived()
                except Exception:
                    pass
            _local_batch_ctx = None
            if _own_session:
                try:
                    DataSourceContext.set_data_source(_original_ds)
                except Exception:
                    pass
                try:
                    _main_ds.close()
                except Exception:
                    pass

    @classmethod
    def _ensure_loaded(cls) -> None:
        """触发惰性加载，确保所有因子模块已导入。"""
        if not cls._fully_loaded and cls._lazy_loader is not None:
            cls._lazy_loader("")
            cls._fully_loaded = True
            # 加载完后 sweep oscillator 因子到 deprecated
            # (兜底机制: class 属性 + dynamic register 都能覆盖)
            try:
                from analysis_v2.factors.oscillator_sweep import (
                    mark_oscillators_deprecated,
                )

                mark_oscillators_deprecated()
            except Exception:
                # sweep 失败不应阻断因子加载, 但要让人看到
                # (否则 28 oscillator 会在 daily batch 静默复活)
                logger.exception(
                    "oscillator sweep failed; 28 oscillator factors will not "
                    "be deprecated - daily batch may recompute them"
                )

    @classmethod
    def list_factors(
        cls,
        category: str | None = None,
        status: str | None = None,
    ) -> list[str]:
        """
        列出所有因子

        Args:
            category: 按类别筛选
            status:   按生命周期筛选 ("active" / "deprecated" / "retired")。
                      默认 ``None`` 返回所有状态的因子，向后兼容。
                      下游新代码（mining / ml / catalog 生成）应显式传
                      ``status="active"`` 以避免退役因子混入。

        Returns:
            因子名称列表
        """
        cls._ensure_loaded()
        with cls._lock:
            factors = list(cls.__factors.keys())
            if category:
                factors = [f for f in factors if cls.__factors[f].category == category]
            if status:
                factors = [f for f in factors if cls.__factors[f].status == status]
            return factors

    @classmethod
    def list_categories(cls) -> list[str]:
        """列出所有类别"""
        cls._ensure_loaded()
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

    @classmethod
    def snapshot(cls) -> _RegistrySnapshot:
        """保存当前注册表状态，供 restore() 还原（用于测试隔离）。

        clear() 之后 _fully_loaded 仍是 True，惰性加载器不会重新触发（已
        导入的因子模块也不会因为再次 import_module() 而重新执行装饰器），
        所以 clear() 是不可逆的——调用过 clear() 的测试会让本进程余生的
        FactorRegistry 永久残缺。snapshot()/restore() 绕开这个问题：直接
        保存/还原内部字典和 _fully_loaded 标记，不依赖重新加载。
        """
        with cls._lock:
            return {
                "factors": dict(cls.__factors),
                "aliases": dict(cls.__aliases),
                "fully_loaded": cls._fully_loaded,
            }

    @classmethod
    def restore(cls, snapshot: _RegistrySnapshot) -> None:
        """从 snapshot() 的结果还原注册表状态（用于测试隔离）。"""
        with cls._lock:
            cls.__factors.clear()
            cls.__factors.update(snapshot["factors"])
            cls.__aliases.clear()
            cls.__aliases.update(snapshot["aliases"])
            cls._fully_loaded = snapshot["fully_loaded"]

    @classmethod
    def unregister(cls, name: str) -> bool:
        """注销一个因子。

        Args:
            name: 因子名称

        Returns:
            True 如果成功注销，False 如果因子不存在
        """
        with cls._lock:
            if name not in cls.__factors:
                return False
            cls.__factors.pop(name, None)
            alias_keys = [k for k, v in cls.__aliases.items() if v == name.lower()]
            for k in alias_keys:
                cls.__aliases.pop(k, None)
            return True


def get_dynamic_factors(
    exclude_categories: tuple[str, ...] | None = ("intraday",),
) -> list:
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
) -> pd.Series | pd.DataFrame:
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
    return factor.compute(symbol, end_date, **kwargs)


def compute_factors(
    factor_names: list[str],
    symbol: str,
    end_date: str | None = None,
    error_policy: Literal["strict", "tolerant"] = "tolerant",
) -> pd.DataFrame:
    """
    计算多个因子

    Args:
        factor_names: 因子名称列表
        symbol: 股票代码
        end_date: 结束日期
        error_policy: "strict" 时任意因子失败即抛出异常；
                      "tolerant" 时记入日志并返回空 Series (默认)

    Returns:
        DataFrame，每列为一个因子

    使用示例:
        factors = compute_factors(["ma_5", "rsi_14", "macd"], "000001.SZ")
    """
    result = {}
    for name in factor_names:
        try:
            factor = FactorRegistry.get(name)
            computed = factor.compute(symbol, end_date)
            if isinstance(computed, pd.DataFrame):
                for col in computed.columns:
                    result[f"{name}_{col}"] = computed[col]
            else:
                result[name] = computed
        except Exception as e:
            if error_policy == "strict":
                raise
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
