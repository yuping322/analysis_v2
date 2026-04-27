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
        from ..data.fetcher import get_stock_daily_batch
        return get_stock_daily_batch(symbols, end_date=end_date, count=count)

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
    aliases: Optional[List[str]] = None
    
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
                        results[col_name][symbol] = result[col]
                else:
                    # 统一存储为 Series，保留索引信息
                    if isinstance(result, pd.Series):
                        results[symbol] = result
                    elif hasattr(result, 'values'):
                        results[symbol] = pd.Series(result.values)
                    else:
                        results[symbol] = pd.Series(result)
            except Exception as e:
                if self.error_policy == "strict":
                    raise FactorComputeError(
                        f"Factor '{self.name}' compute failed for {symbol}: {e}"
                    ) from e
                else:
                    errors.append({"symbol": symbol, "error": str(e)})
                    # 失败时返回空 Series，不设置索引
                    results[symbol] = pd.Series(dtype=float)

        if errors and self.error_policy == "tolerant":
            error_count = len(errors)
            total_count = len(symbols)
            logger.warning(
                "Factor '%s' computed with %d/%d errors. First 3: %s",
                self.name, error_count, total_count, errors[:3]
            )
            if error_count > 3:
                logger.debug(
                    "Factor '%s' full error list (%d errors): %s",
                    self.name, error_count, errors
                )

        if is_multi_col:
            frames = []
            for col_name, symbol_dict in results.items():
                # 使用 concat 处理不同长度的 Series
                df = pd.DataFrame(symbol_dict)
                df.columns = [f"{col_name}_{c}" for c in df.columns]
                frames.append(df)
            return pd.concat(frames, axis=1)
        else:
            # 使用 concat 而不是 DataFrame 构造函数，避免长度不匹配问题
            if not results:
                return pd.DataFrame()
            
            # 将所有 Series 转换为 DataFrame 列
            series_list = []
            for symbol, series in results.items():
                if isinstance(series, pd.Series):
                    series_list.append(series.rename(symbol))
                else:
                    # 如果不是 Series，创建单列 DataFrame
                    series_list.append(pd.Series(series, name=symbol))
            
            if not series_list:
                return pd.DataFrame()
            
            return pd.concat(series_list, axis=1).sort_index()

    @property
    def params(self) -> Dict[str, Any]:
        """返回因子可调参数（子类可重写）"""
        return {}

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

    def _handle_high_nan_ratio(self, series: pd.Series, max_nan_ratio: float = 0.9) -> pd.Series:
        """Handle series with high NaN ratio by filling or returning neutral values.

        Args:
            series: Input series that may have high NaN ratio
            max_nan_ratio: Maximum allowed NaN ratio (default 90%)

        Returns:
            Series with NaN handling applied
        """
        if series.empty:
            return series

        nan_ratio = series.isna().mean()
        if nan_ratio > max_nan_ratio:
            # If too many NaNs, return neutral values instead
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"High NaN ratio ({nan_ratio:.1%}) in factor result, replacing with neutral values")
            return pd.Series(0.0, index=series.index, name=series.name)

        # For moderate NaN ratios, fill with forward/backward fill
        return series.fillna(method='ffill').fillna(method='bfill').fillna(0.0)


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

    DANGEROUS_ATTRS = frozenset({
        'read_csv', 'read_excel', 'read_pickle', 'read_sql', 'read_json',
        'read_feather', 'read_parquet', 'read_hdf', 'read_stata', 'read_sas',
        'to_csv', 'to_excel', 'to_pickle', 'to_sql', 'to_json',
        'to_feather', 'to_parquet', 'to_hdf', 'to_stata', 'to_sas',
        'open', 'exec', 'eval', 'compile', '__import__', 'getattr', 'setattr',
        'subprocess', 'os', 'sys', 'load', 'loads', 'dump', 'dumps',
        'makedirs', 'mkdir', 'remove', 'rmdir', 'listdir', 'walk',
        'system', 'popen', 'call', 'run', 'check_output',
        '__builtins__', '__class__', '__bases__', '__subclasses__',
        '__globals__', '__code__', '__dict__', '__module__',
    })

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
                if node.attr in ExpressionFactor.DANGEROUS_ATTRS:
                    raise ValueError(f"表达式包含危险的属性访问: {node.attr}")

    def _safe_eval(self, tree: ast.Expression, context: Dict[str, Any]) -> Any:
        """
        在受限环境中执行 AST 表达式。

        使用 compile + eval 配合受限的 globals/locals。
        """
        code = compile(tree, '<expression>', 'eval')
        result = eval(code, {"__builtins__": {}}, context)
        return result

    SAFE_NUMPY_FUNCS = {
        "abs": np.abs,
        "log": np.log,
        "sqrt": np.sqrt,
        "power": np.power,
        "exp": np.exp,
        "log10": np.log10,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "arcsin": np.arcsin,
        "arccos": np.arccos,
        "arctan": np.arctan,
        "mean": np.mean,
        "std": np.std,
        "var": np.var,
        "sum": np.sum,
        "max": np.maximum,
        "min": np.minimum,
        "median": np.median,
        "percentile": np.percentile,
        "corrcoef": np.corrcoef,
        "cov": np.cov,
        "where": np.where,
        "isnan": np.isnan,
        "isfinite": np.isfinite,
        "isinf": np.isinf,
        "nan_to_num": np.nan_to_num,
        "clip": np.clip,
        "sign": np.sign,
        "floor": np.floor,
        "ceil": np.ceil,
        "round": np.round,
        "cumsum": np.cumsum,
        "cumprod": np.cumprod,
        "diff": np.diff,
        "roll": np.roll,
        "concatenate": np.concatenate,
        "stack": np.stack,
        "array": np.array,
        "zeros": np.zeros,
        "ones": np.ones,
        "full": np.full,
        "arange": np.arange,
        "linspace": np.linspace,
        "pi": np.pi,
        "e": np.e,
        "inf": np.inf,
        "nan": np.nan,
    }

    def _build_context(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        构建表达式求值的上下文环境

        只暴露安全的函数子集，不暴露完整的 numpy/pandas 模块，
        防止通过 np.load()、pd.read_csv() 等进行沙箱逃逸。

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

        context.update(ExpressionFactor.SAFE_NUMPY_FUNCS)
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
        from ..indicators import rsi as _rsi, macd as _macd, atr as _atr
        from ..indicators import obv as _obv, cci as _cci, adx as _adx
        from ..indicators import kdj as _kdj, wr as _wr, boll as _boll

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
            return _rsi(series, window=timeperiod)

        def MACD(series: pd.Series, fastperiod: int = 12, slowperiod: int = 26, signalperiod: int = 9):
            return _macd(series, fast=fastperiod, slow=slowperiod, signal=signalperiod)

        def ATR(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            return _atr(high, low, close, window=timeperiod)

        def OBV(close: pd.Series, volume: pd.Series) -> pd.Series:
            return _obv(close, volume)

        def BBANDS(series: pd.Series, timeperiod: int = 20, nbdevup: float = 2, nbdevdn: float = 2):
            return _boll(series, window=timeperiod, num_std=nbdevup)

        def CCI(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            return _cci(high, low, close, window=timeperiod)

        def ADX(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            return _adx(high, low, close, window=timeperiod)

        def KDJ(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 9, m1: int = 3, m2: int = 3):
            return _kdj(high, low, close, n=n, m1=m1, m2=m2)

        def WR(high: pd.Series, low: pd.Series, close: pd.Series, timeperiod: int = 14) -> pd.Series:
            return _wr(high, low, close, window=timeperiod)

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
    def _register_alias_locked(cls, alias_lower: str, canonical: str):
        """线程安全的别名注册，检测并警告冲突，跳过自我引用"""
        if alias_lower == canonical:
            return  # 自我引用（别名键与因子名完全相同），避免冗余
        existing = cls._aliases.get(alias_lower)
        if existing is not None and existing != canonical:
            logger.warning(
                "Alias conflict: '%s' was mapped to '%s', now overwritten by '%s'",
                alias_lower, existing, canonical
            )
        cls._aliases[alias_lower] = canonical

    @classmethod
    def _register_decorator(cls, name: str, aliases: Optional[List[str]] = None):
        """装饰器模式：注册因子类"""
        def decorator(factor_class: type) -> type:
            factor = factor_class()
            factor.name = name
            if factor.aliases is None:
                factor.aliases = []
            with cls._lock:
                cls._factors[name] = factor
                if name.lower() != name:
                    cls._register_alias_locked(name.lower(), name)
                if aliases:
                    for alias in aliases:
                        cls._register_alias_locked(alias.lower(), name)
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

        if instance.aliases is None:
            instance.aliases = []

        with cls._lock:
            cls._factors[name] = instance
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
        collect_errors: bool = False,
        **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """
        批量计算多个因子

        Args:
            names: 因子名称列表
            symbols: 股票代码列表
            end_date: 结束日期
            collect_errors: 如果为True，返回结果中包含错误报告

        Returns:
            如果 collect_errors=False: {factor_name: DataFrame}
            如果 collect_errors=True: {"results": {factor_name: DataFrame}, "errors": [{"factor": str, "symbol": str, "error": str}]}
        """
        results = {}
        errors = []
        for name in names:
            try:
                results[name] = cls.compute_batch(name, symbols, end_date=end_date, **kwargs)
            except Exception as e:
                logger.warning("Factor '%s' compute failed for symbols=%s, end_date=%s", name, symbols, end_date)
                results[name] = pd.DataFrame()
                if collect_errors:
                    errors.append({"factor": name, "symbol": "ALL", "error": str(e)})

        if collect_errors:
            return {"results": results, "errors": errors}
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
        except Exception as e:
            logger.warning("compute_factors: factor '%s' failed for symbol %s: %s", name, symbol, e)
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