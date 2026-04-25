"""
因子计算基类与注册表
"""
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, Callable
import pandas as pd
import numpy as np
import ast
import logging
import threading

logger = logging.getLogger(__name__)


class FetchMixin:
    """
    统一的数据获取 Mixin。

    所有因子通过此 Mixin 获取数据，避免直接 import get_ohlcv。
    便于测试时 mock 和替换数据源。
    """

    def fetch_ohlcv(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: int = 100,
    ) -> pd.DataFrame:
        """获取 OHLCV 数据"""
        from ..data.fetcher import get_ohlcv
        return get_ohlcv(symbol, end_date=end_date, count=count)

    def fetch_ohlcv_batch(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        count: int = 100,
    ) -> Dict[str, pd.DataFrame]:
        """批量获取 OHLCV 数据"""
        from ..data.fetcher import get_ohlcv
        results = {}
        for symbol in symbols:
            results[symbol] = get_ohlcv(symbol, end_date=end_date, count=count)
        return results

    def fetch_valuation(
        self,
        symbol: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取估值数据"""
        ds = self.data_source
        if ds:
            return ds.get_valuation(symbol, end_date=end_date)
        return pd.DataFrame()

    def fetch_industry(
        self,
        symbols: List[str],
    ) -> pd.DataFrame:
        """获取行业分类数据"""
        ds = self.data_source
        if ds:
            return ds.get_industry_classification(symbols)
        return pd.DataFrame()


class FactorBase(ABC, FetchMixin):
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
                from ..data.fetcher import get_ohlcv
                from ..indicators import ma
                df = get_ohlcv(symbol, end_date=end_date, count=100)
                return ma(df['close'], 5)
    """

    name: str = ""
    category: str = ""
    description: str = ""
    aliases: List[str] = []
    
    # 统一错误处理策略: "strict" 严格模式(默认), "tolerant" 容错模式
    error_policy: str = "strict"

    @abstractmethod
    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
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
        pass

    def compute_batch(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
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
            **kwargs: 其他参数

        Returns:
            因子值矩阵 (index=Date, columns=Symbols)
            如果因子返回 DataFrame（如 macd, kdj, boll, adx），会展开为多列
        """
        results = {}
        errors = []
        is_multi_col = False
        sub_columns = None

        for symbol in symbols:
            try:
                result = self.compute(symbol, end_date=end_date, **kwargs)
                if isinstance(result, pd.DataFrame) and not result.empty:
                    if sub_columns is None:
                        sub_columns = result.columns.tolist()
                        is_multi_col = True
                    for col in sub_columns:
                        col_name = col
                        if col_name not in results:
                            results[col_name] = {}
                        results[col_name][symbol] = result[col].values
                else:
                    results[symbol] = result.values if hasattr(result, 'values') else result
            except Exception as e:
                if self.error_policy == "strict":
                    raise FactorComputeError(
                        f"Factor '{self.name}' compute failed for {symbol}: {e}"
                    ) from e
                else:
                    errors.append({"symbol": symbol, "error": str(e)})
                    results[symbol] = pd.Series(dtype=float)

        if errors and self.error_policy == "tolerant":
            logger.warning(
                "Factor '%s' computed with %d/%d errors. First 3: %s",
                self.name, len(errors), len(symbols), errors[:3]
            )

        if is_multi_col:
            frames = []
            for col_name, symbol_dict in results.items():
                df = pd.DataFrame(symbol_dict)
                df.columns = [f"{col_name}_{c}" for c in df.columns]
                frames.append(df)
            return pd.concat(frames, axis=1)
        else:
            return pd.DataFrame(results).sort_index()

    @property
    def data_source(self):
        """获取数据源"""
        from ..data.abstract_data_source import DataSourceContext
        return DataSourceContext.get_data_source()

    def _fetch_ohlcv(
        self,
        symbol: str,
        end_date: Optional[str],
        kwargs: dict,
        default_count: int = 100,
        warmup: int = 50,
    ) -> tuple:
        """Fetch OHLCV data with warmup buffer.
        
        Returns:
            (DataFrame, count) tuple
        """
        count = kwargs.get("count")
        fetch_count = max(count + warmup, default_count) if count else default_count
        return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


class ExpressionFactor(FactorBase):
    """
    表达式因子 - 通过字符串表达式计算因子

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

    _expression_funcs: Dict[str, Callable] = {}

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        dependencies: Optional[List[str]] = None,
    ):
        self.name = name
        self.expression = expression
        self.description = description
        self.category = category
        self.dependencies = dependencies or []
        self._compiled_code: Optional[str] = None

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: int = 100,
        **kwargs
    ) -> pd.Series:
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
        df = self.fetch_ohlcv(symbol, end_date=end_date, count=count + 50)
        if df is None or df.empty:
            return pd.Series(dtype=float)

        result = self._evaluate_expression(df)

        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        elif isinstance(result, (int, float)):
            result = pd.Series([result] * len(df), index=df.index)

        return result

    def _evaluate_expression(self, df: pd.DataFrame) -> Any:
        """
        在 DataFrame 上执行表达式

        使用 AST 验证 + 受限 exec 执行，替代不安全的 eval()。

        Args:
            df: OHLCV 数据

        Returns:
            计算结果
        """
        local_vars = self._build_context(df)

        try:
            tree = ast.parse(self.expression, mode='eval')
        except SyntaxError as e:
            raise ValueError(f"表达式语法错误: {self.expression}, 错误: {e}")

        self._validate_ast(tree)

        try:
            result = self._safe_eval(tree, local_vars)

            if isinstance(result, pd.DataFrame):
                result = result.iloc[:, 0]
            elif isinstance(result, (int, float, np.number)):
                result = pd.Series([float(result)] * len(df), index=df.index)
            elif not isinstance(result, (pd.Series, np.ndarray)):
                result = pd.Series(result)

            result = result.replace([np.inf, -np.inf], np.nan)

            return result
        except Exception as e:
            logger.error(f"表达式计算失败: {self.expression}, 错误: {e}")
            raise

    def _validate_ast(self, tree: ast.AST) -> None:
        """
        验证 AST 节点，禁止危险操作。

        允许的操作：属性访问、调用、二元/一元运算、比较、常量、名称、索引、切片等。
        禁止的操作：import、文件操作、系统调用等。
        """
        forbidden_nodes = (
            ast.Import,
            ast.ImportFrom,
            ast.Await,
        )

        for node in ast.walk(tree):
            if isinstance(node, forbidden_nodes):
                raise ValueError(f"表达式包含禁止的操作: {type(node).__name__}")

            if isinstance(node, ast.Attribute):
                if node.attr.startswith('_'):
                    raise ValueError(f"表达式访问私有属性: {node.attr}")

    def _safe_eval(self, tree: ast.Expression, context: Dict[str, Any]) -> Any:
        """
        在受限环境中执行 AST 表达式。

        使用 compile + eval 配合受限的 globals/locals。
        """
        code = compile(tree, '<expression>', 'eval')
        result = eval(code, {"__builtins__": {}}, context)
        return result

    def _build_context(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        构建表达式求值的上下文环境

        Args:
            df: OHLCV 数据

        Returns:
            上下文字典
        """
        context = {
            "df": df,
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "volume": df["volume"],
            "O": df["open"],
            "H": df["high"],
            "L": df["low"],
            "C": df["close"],
            "V": df["volume"],
            "np": np,
            "pd": pd,
            "int": int,
            "float": float,
            "bool": bool,
            "str": str,
            "list": list,
            "tuple": tuple,
            "dict": dict,
            "set": set,
            "len": len,
            "range": range,
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "any": any,
            "all": all,
            "round": round,
            "pow": pow,
        }

        context.update(ExpressionFactor._expression_funcs)

        return context

    @classmethod
    def register_func(cls, name: str, func: Callable) -> None:
        """
        注册表达式函数

        Args:
            name: 函数名称
            func: 函数对象
        """
        cls._expression_funcs[name] = func

    @classmethod
    def register_default_funcs(cls) -> None:
        """注册默认的表达式函数"""

        def SMA(series: pd.Series, timeperiod: int = 30, **kwargs) -> pd.Series:
            return series.rolling(window=timeperiod, min_periods=1).mean()

        def EMA(series: pd.Series, span: int = 30, **kwargs) -> pd.Series:
            return series.ewm(span=span, adjust=False).mean()

        def REF(series: pd.Series, n: int = 1) -> pd.Series:
            return series.shift(n)

        def HHV(series: pd.Series, n: int = 5) -> pd.Series:
            return series.rolling(window=n, min_periods=1).max()

        def LLV(series: pd.Series, n: int = 5) -> pd.Series:
            return series.rolling(window=n, min_periods=1).min()

        def SUM(series: pd.Series, n: int = 5) -> pd.Series:
            return series.rolling(window=n, min_periods=1).sum()

        def AVE(series: pd.Series, n: int = 5) -> pd.Series:
            return series.rolling(window=n, min_periods=1).mean()

        def STD(series: pd.Series, n: int = 5) -> pd.Series:
            return series.rolling(window=n, min_periods=1).std()

        def COUNT(condition, n: int = 5):
            if isinstance(condition, pd.Series):
                return condition.rolling(window=n, min_periods=1).sum()
            return pd.Series(condition).rolling(window=n, min_periods=1).sum()

        def EVERY(condition, n: int = 5):
            if isinstance(condition, pd.Series):
                return condition.rolling(window=n, min_periods=1).apply(
                    lambda x: np.all(x), raw=True
                )
            return pd.Series(condition).rolling(window=n, min_periods=1).apply(
                lambda x: np.all(x), raw=True
            )

        def EXIST(condition, n: int = 5):
            if isinstance(condition, pd.Series):
                return condition.rolling(window=n, min_periods=1).apply(
                    lambda x: np.any(x), raw=True
                )
            return pd.Series(condition).rolling(window=n, min_periods=1).apply(
                lambda x: np.any(x), raw=True
            )

        def CROSS(x, y):
            if isinstance(x, pd.Series) and isinstance(y, pd.Series):
                return (x > y) & (x.shift(1) <= y.shift(1))
            x_series = pd.Series(x)
            y_series = pd.Series(y)
            return (x_series > y_series) & (x_series.shift(1) <= y_series.shift(1))

        def UP(series, n: int = 1):
            if isinstance(series, pd.Series):
                return series > series.shift(n)
            return pd.Series(series) > pd.Series(series).shift(n)

        def DOWN(series, n: int = 1):
            if isinstance(series, pd.Series):
                return series < series.shift(n)
            return pd.Series(series) < pd.Series(series).shift(n)

        def IF(condition, true_value, false_value=0):
            if isinstance(condition, pd.Series):
                return pd.Series(
                    np.where(condition, true_value, false_value),
                    index=condition.index
                )
            return np.where(condition, true_value, false_value)

        def BETWEEN(series, lower, upper):
            if isinstance(series, pd.Series):
                return (series >= lower) & (series <= upper)
            return (pd.Series(series) >= lower) & (pd.Series(series) <= upper)

        def MAX(series1, series2):
            if isinstance(series1, pd.Series) and isinstance(series2, pd.Series):
                return series1.combine(series2, max)
            return np.maximum(series1, series2)

        def MIN(series1, series2):
            if isinstance(series1, pd.Series) and isinstance(series2, pd.Series):
                return series1.combine(series2, min)
            return np.minimum(series1, series2)

        def BARSLAST(condition):
            if not isinstance(condition, pd.Series):
                condition = pd.Series(condition)
            idx = np.arange(len(condition))
            true_idx = np.where(condition.values, idx, -1)
            last_true = np.maximum.accumulate(true_idx)
            result = np.where(last_true >= 0, idx - last_true, len(condition))
            return pd.Series(result, index=condition.index)

        def BARSLASTCOUNT(condition):
            if not isinstance(condition, pd.Series):
                condition = pd.Series(condition)
            result = np.zeros(len(condition), dtype=int)
            count = 0
            for i in range(len(condition)):
                if condition.iloc[i]:
                    count += 1
                    result[i] = count
                else:
                    count = 0
                    result[i] = 0
            return pd.Series(result, index=condition.index)

        def DIFF(series, n: int = 1):
            if isinstance(series, pd.Series):
                return series.diff(n)
            return pd.Series(series).diff(n).values

        def SLOPE(series, n: int):
            def _slope(x):
                if len(x) < 2:
                    return 0
                return np.polyfit(range(n), x, deg=1)[0]
            if isinstance(series, pd.Series):
                return series.rolling(window=n).apply(_slope, raw=True)
            return pd.Series(series).rolling(window=n).apply(_slope, raw=True).values

        def ABS(series):
            if isinstance(series, pd.Series):
                return series.abs()
            return np.abs(series)

        def SQRT(series):
            if isinstance(series, pd.Series):
                return np.sqrt(series)
            return np.sqrt(series)

        def LN(series):
            if isinstance(series, pd.Series):
                return np.log(series)
            return np.log(series)

        def POW(series, n):
            if isinstance(series, pd.Series):
                return np.power(series, n)
            return np.power(series, n)

        def DMA(series, alpha):
            if isinstance(alpha, (int, float)):
                if isinstance(series, pd.Series):
                    return series.ewm(alpha=alpha, adjust=False).mean()
                return pd.Series(series).ewm(alpha=alpha, adjust=False).mean().values
            else:
                alpha_array = np.array(alpha)
                alpha_array[np.isnan(alpha_array)] = 1.0
                result = np.zeros(len(series))
                series_array = series.values if isinstance(series, pd.Series) else series
                result[0] = series_array[0]
                for i in range(1, len(series_array)):
                    result[i] = alpha_array[i] * series_array[i] + (1 - alpha_array[i]) * result[i - 1]
                if isinstance(series, pd.Series):
                    return pd.Series(result, index=series.index)
                return result

        def RSI(series: pd.Series, timeperiod: int = 14) -> pd.Series:
            delta = series.diff()
            gain = delta.where(delta > 0, 0).rolling(window=timeperiod).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=timeperiod).mean()
            with np.errstate(divide='ignore', invalid='ignore'):
                rs = gain / loss
                rsi_value = 100 - (100 / (1 + rs))
                rsi_value = rsi_value.fillna(100)
                rsi_value = rsi_value.clip(0, 100)
            return rsi_value

        def MACD(series: pd.Series, fastperiod: int = 12, slowperiod: int = 26, signalperiod: int = 9):
            ema_fast = series.ewm(span=fastperiod, adjust=False).mean()
            ema_slow = series.ewm(span=slowperiod, adjust=False).mean()
            dif = ema_fast - ema_slow
            dea = dif.ewm(span=signalperiod, adjust=False).mean()
            macd_hist = (dif - dea) * 2
            return pd.DataFrame({"dif": dif, "dea": dea, "macd": macd_hist}, index=series.index)

        def ATR(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            tr1 = high - low
            tr2 = abs(high - close.shift(1))
            tr3 = abs(low - close.shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            return tr.rolling(window=timeperiod, min_periods=1).mean()

        def OBV(close: pd.Series, volume: pd.Series) -> pd.Series:
            direction = np.sign(close.diff())
            direction.iloc[0] = 1
            return (volume * direction).cumsum()

        def BBANDS(series: pd.Series, timeperiod: int = 20, nbdevup: float = 2, nbdevdn: float = 2):
            mid = series.rolling(window=timeperiod).mean()
            std = series.rolling(window=timeperiod).std()
            up = mid + nbdevup * std
            dn = mid - nbdevdn * std
            return (up, mid, dn)

        def CCI(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            tp = (high + low + close) / 3
            ma_tp = tp.rolling(window=timeperiod).mean()
            md = tp.rolling(window=timeperiod).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
            md_safe = md.replace(0, np.nan)
            cci_value = (tp - ma_tp) / (0.015 * md_safe)
            return cci_value

        def ADX(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            up_move = high - high.shift(1)
            down_move = low.shift(1) - low
            plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
            minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
            tr_val = ATR(high, low, close, 1)
            smoothed_tr = tr_val.ewm(alpha=1 / timeperiod, adjust=False).mean()
            smoothed_plus_dm = plus_dm.ewm(alpha=1 / timeperiod, adjust=False).mean()
            smoothed_minus_dm = minus_dm.ewm(alpha=1 / timeperiod, adjust=False).mean()
            smoothed_tr_safe = smoothed_tr.replace(0, np.nan)
            plus_di = 100 * smoothed_plus_dm / smoothed_tr_safe
            minus_di = 100 * smoothed_minus_dm / smoothed_tr_safe
            di_sum_safe = (plus_di + minus_di).replace(0, np.nan)
            dx = 100 * abs(plus_di - minus_di) / di_sum_safe
            adx_val = dx.rolling(window=timeperiod).mean()
            return adx_val

        def KDJ(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 9, m1: int = 3, m2: int = 3):
            low_n = low.rolling(window=n).min()
            high_n = high.rolling(window=n).max()
            denom = (high_n - low_n).replace(0, np.nan)
            rsv = (close - low_n) / denom * 100
            k = rsv.ewm(alpha=1/m1, adjust=False).mean()
            d = k.ewm(alpha=1/m2, adjust=False).mean()
            j = 3 * k - 2 * d
            return k

        def WR(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            high_n = high.rolling(window=timeperiod).max()
            low_n = low.rolling(window=timeperiod).min()
            denom = (high_n - low_n).replace(0, np.nan)
            wr_value = (high_n - close) / denom * -100
            return wr_value

        cls._expression_funcs = {
            "SMA": SMA,
            "MA": SMA,
            "EMA": EMA,
            "REF": REF,
            "HHV": HHV,
            "LLV": LLV,
            "SUM": SUM,
            "AVE": AVE,
            "STD": STD,
            "COUNT": COUNT,
            "EVERY": EVERY,
            "EXIST": EXIST,
            "CROSS": CROSS,
            "UP": UP,
            "DOWN": DOWN,
            "IF": IF,
            "BETWEEN": BETWEEN,
            "MAX": MAX,
            "MIN": MIN,
            "BARSLAST": BARSLAST,
            "BARSLASTCOUNT": BARSLASTCOUNT,
            "DIFF": DIFF,
            "SLOPE": SLOPE,
            "ABS": ABS,
            "SQRT": SQRT,
            "LN": LN,
            "POW": POW,
            "DMA": DMA,
            "RSI": RSI,
            "MACD": MACD,
            "ATR": ATR,
            "OBV": OBV,
            "BBANDS": BBANDS,
            "CCI": CCI,
            "ADX": ADX,
            "KDJ": KDJ,
            "WR": WR,
        }


ExpressionFactor.register_default_funcs()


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

    _factors: Dict[str, FactorBase] = {}
    _aliases: Dict[str, str] = {}
    _lock = threading.RLock()

    @classmethod
    def register(cls, name: str, factor_or_cls=None, aliases: Optional[List[str]] = None, **kwargs):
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
        if factor_or_cls is None:
            return cls._register_decorator(name, aliases)
        return cls._register_direct(name, factor_or_cls, aliases, **kwargs)

    @classmethod
    def _register_decorator(cls, name: str, aliases: Optional[List[str]] = None):
        """装饰器模式：注册因子类"""
        def decorator(factor_class: type) -> type:
            factor = factor_class()
            factor.name = name
            with cls._lock:
                cls._factors[name] = factor
                if aliases:
                    for alias in aliases:
                        cls._aliases[alias.lower()] = name
            return factor_class
        return decorator

    @classmethod
    def _register_direct(cls, name: str, factor_or_cls, aliases: Optional[List[str]] = None, **kwargs):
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
                default_count=kwargs.pop("default_count", 100),
            )
        else:
            instance = factor_or_cls
            instance.name = name

        with cls._lock:
            cls._factors[name] = instance
            if aliases:
                for alias in aliases:
                    cls._aliases[alias.lower()] = name
        return instance

    @classmethod
    def register_expression(
        cls,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        aliases: Optional[List[str]] = None,
    ) -> 'ExpressionFactor':
        """
        注册表达式因子

        Args:
            name: 因子名称
            expression: 表达式字符串，如 "close / close.shift(20) - 1"
            description: 因子描述
            category: 因子类别，默认 "expression"
            aliases: 别名列表

        Returns:
            创建的 ExpressionFactor 实例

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
        factor = ExpressionFactor(
            name=name,
            expression=expression,
            description=description,
            category=category,
        )

        with cls._lock:
            cls._factors[name] = factor

            if aliases:
                for alias in aliases:
                    cls._aliases[alias.lower()] = name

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
    def register_instance(
        cls,
        name: str,
        factor: FactorBase,
        aliases: Optional[List[str]] = None,
    ) -> None:
        """
        @deprecated: 使用 FactorRegistry.register(name, factor) 替代
        程序化注册因子实例（线程安全）
        """
        cls.register(name, factor, aliases=aliases)

    @classmethod
    def get(cls, name: str) -> Optional[FactorBase]:
        """
        获取因子

        Args:
            name: 因子名称或别名

        Returns:
            因子实例，如果不存在返回 None
        """
        name_lower = name.lower()
        name = cls._aliases.get(name_lower, name_lower)
        return cls._factors.get(name)

    @classmethod
    def compute_batch(
        cls,
        name: str,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        批量计算指定因子
        """
        factor = cls.get(name)
        if factor is None:
            raise ValueError(f"Unknown factor: {name}")
        return factor.compute_batch(symbols, end_date=end_date, **kwargs)

    @classmethod
    def compute_factors_batch(
        cls,
        names: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """
        批量计算多个因子
        返回字典: {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        results = {}
        for name in names:
            results[name] = cls.compute_batch(name, symbols, end_date=end_date, **kwargs)
        return results

    @classmethod
    def list_factors(cls, category: Optional[str] = None) -> List[str]:
        """
        列出所有因子

        Args:
            category: 按类别筛选

        Returns:
            因子名称列表
        """
        factors = list(cls._factors.keys())
        if category:
            factors = [f for f in factors if cls._factors[f].category == category]
        return factors

    @classmethod
    def list_categories(cls) -> List[str]:
        """列出所有类别"""
        categories = set()
        for factor in cls._factors.values():
            if factor.category:
                categories.add(factor.category)
        return list(categories)

    @classmethod
    def clear(cls) -> None:
        """清除所有注册（用于测试）"""
        cls._factors.clear()
        cls._aliases.clear()


def compute_factor(
    factor_name: str,
    symbol: str,
    end_date: Optional[str] = None,
    **kwargs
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
        raise ValueError(f"Unknown factor: {factor_name}")
    return factor.compute(symbol, end_date, **kwargs)


def compute_factors(
    factor_names: List[str],
    symbol: str,
    end_date: Optional[str] = None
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
        except Exception:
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
    pass