"""
基于 daily_job 缓存的因子查询接口

接口与 FactorAPI 完全一致，只读缓存，不做实时计算。

使用示例:
    from analysis_v2.factors import CachedFactorAPI

    api = CachedFactorAPI()

    # 方式1: 直接查询（和 FactorAPI 一模一样）
    result = api.get_factors(
        securities=["000001.SZ", "000002.SZ"],
        factors=["ma_5", "rsi_14", "macd"],
        end_date="2026-04-25",
        count=1,
    )

    # 方式2: 链式查询
    result = (
        api.query()
        .securities("000001.SZ", "000002.SZ")
        .factors("ma_5", "rsi_14")
        .date_range("2026-04-01", "2026-04-25")
        .winsorize()
        .standardize()
        .run()
    )

    # 方式3: 只传 count，自动找最近 N 个交易日
    result = api.get_factors(
        securities=["000001.SZ"],
        factors=["ma_5"],
        count=5,
    )

    # 结果用法和 FactorResult 完全一致
    df_wide = result.to_wide()
    df_long = result.to_long()
    df_panel = result.to_panel()
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

from ...core.cache import FactorStore
from .result import FactorResult

logger = logging.getLogger(__name__)

# 默认缓存目录，延迟解析以避免循环导入
_DEFAULT_CACHE_DIR = None

def _get_default_cache_dir():
    global _DEFAULT_CACHE_DIR
    if _DEFAULT_CACHE_DIR is None:
        from ...core.config import FACTOR_CACHE_DIR
        _DEFAULT_CACHE_DIR = FACTOR_CACHE_DIR
    return _DEFAULT_CACHE_DIR

# 多输出因子映射: 注册名 -> 缓存中的实际列名列表
MULTI_OUTPUT_MAP: Dict[str, List[str]] = {
    "macd": ["macd_dif", "macd_dea", "macd_hist"],
    "kdj": ["kdj_k", "kdj_d", "kdj_j"],
    "boll": ["boll_up", "boll", "boll_down", "boll_width"],
    "adx_14": ["adx_14", "plus_di_14", "minus_di_14"],
}

# 子列 -> 父因子名 反向映射
_SUBCOL_TO_PARENT: Dict[str, str] = {}
for _parent, _subs in MULTI_OUTPUT_MAP.items():
    for _s in _subs:
        _SUBCOL_TO_PARENT[_s] = _parent


class _PreprocessStep:
    """内部预处理的步骤定义"""

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs


def _expand_factors(factors: List[str]) -> List[str]:
    """展开多输出因子为缓存中的实际列名"""
    result = []
    for f in factors:
        result.extend(MULTI_OUTPUT_MAP.get(f, [f]))
    return result


def _resolve_factor_name(cache_col: str) -> str:
    """将缓存列名映射回因子注册名"""
    return _SUBCOL_TO_PARENT.get(cache_col, cache_col)


def _winsorize_series(s: pd.Series, scale: float = 3.0) -> pd.Series:
    """单序列 MAD 去极值"""
    median = s.median()
    mad = (s - median).abs().median()
    if mad == 0 or pd.isna(mad):
        return s
    upper = median + scale * 1.4826 * mad
    lower = median - scale * 1.4826 * mad
    return s.clip(lower, upper)


def _standardize_series(s: pd.Series, method: str = "zscore") -> pd.Series:
    """单序列标准化"""
    if method == "zscore":
        mean = s.mean()
        std = s.std()
        if std and std != 0:
            return (s - mean) / std
        return s - mean
    elif method == "minmax":
        min_val = s.min()
        max_val = s.max()
        if max_val > min_val:
            return (s - min_val) / (max_val - min_val)
        return s
    return s


class CachedFactorAPI:
    """
    基于 daily_job 缓存的因子查询，接口与 FactorAPI 完全一致。

    只读缓存，不做实时计算。适合看板、回测、截面分析等场景。
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self.store = FactorStore(cache_dir or _get_default_cache_dir())

    # ── 主查询接口 ────────────────────────────────────────────────

    def get_factors(
        self,
        securities: List[str],
        factors: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        winsorize: bool = False,
        winsorize_scale: float = 3.0,
        standardize: bool = False,
        forward_fill: bool = False,
    ) -> FactorResult:
        """
        从缓存读取因子数据，接口与 FactorAPI.get_factors 完全一致。

        Args:
            securities: 证券列表
            factors: 因子列表
            start_date: 起始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"
            count: 回溯交易日数量。不传日期时，自动找最近 count 个交易日。
            winsorize: 是否去极值
            winsorize_scale: MAD 倍数
            standardize: 是否标准化
            forward_fill: 是否 forward-fill 非交易日
        """
        builder = self.query()
        builder.securities(*securities)
        builder.factors(*factors)

        if start_date and end_date:
            builder.date_range(start_date, end_date)
        elif count:
            builder.count(count)
        elif end_date:
            builder.date_range(end_date, end_date)
        else:
            raise ValueError("Must provide start_date/end_date or count")

        if winsorize:
            builder.winsorize(scale=winsorize_scale)
        if standardize:
            builder.standardize()

        result = builder.run()

        if forward_fill and result.data:
            result = self._forward_fill_result(result, start_date, end_date)

        return result

    def _forward_fill_result(
        self,
        result: FactorResult,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> FactorResult:
        """对缓存结果应用 forward-fill"""
        from ...core.utils import forward_fill_to_calendar
        from ...data.abstract_data_source import DataSourceContext

        try:
            ds = DataSourceContext.get_data_source()
            cal = ds.get_trading_calendar(start_date=start_date, end_date=end_date)
        except Exception:
            return result

        if cal is None or len(cal) == 0:
            return result

        filled = {}
        for name, df in result.data.items():
            if df is not None and not df.empty:
                filled[name] = forward_fill_to_calendar(df, cal)
            else:
                filled[name] = df

        import datetime
        dates = [d.strftime("%Y-%m-%d") if isinstance(d, (pd.Timestamp, datetime.date)) else str(d)
                 for d in cal]
        return FactorResult(
            data=filled,
            securities=result.securities,
            factors=result.factors,
            dates=dates,
            metadata=result.metadata,
        )

    # ── 链式查询 ──────────────────────────────────────────────────

    def query(self) -> "CachedQueryBuilder":
        """创建缓存查询构建器"""
        return CachedQueryBuilder(self)

    # ── 元信息 ────────────────────────────────────────────────────

    def list_factors(self, category: Optional[str] = None) -> List[str]:
        """
        列出缓存中可用的因子（子列自动合并为父因子名）。

        Args:
            category: 暂不支持按 category 筛选，传入会忽略。
        """
        dates = self.store.list_dates()
        if not dates:
            return []

        # 取最新日期看有哪些列
        latest = dates[-1]
        path = self.store.base_dir / latest / "factors.parquet"
        if not path.exists():
            return []

        df = pd.read_parquet(path)
        cols = [c for c in df.columns if c not in ("date", "symbol")]

        # 反向映射子列
        result, seen = [], set()
        for c in cols:
            parent = _resolve_factor_name(c)
            if parent not in seen:
                seen.add(parent)
                result.append(parent)
        return result

    def list_categories(self) -> List[str]:
        """缓存中无 category 信息，返回空列表"""
        return []

    def list_dates(self) -> List[str]:
        """列出有缓存的日期"""
        return self.store.list_dates()

    def get_factor_info(self, factor: str) -> Dict[str, Any]:
        """
        获取因子元信息（缓存中信息有限）。

        Returns:
            包含 name, category, description 的字典
        """
        available = self.list_factors()
        if factor not in available:
            raise KeyError(f"Factor '{factor}' not found in cache")
        return {
            "name": factor,
            "category": "",
            "description": "",
            "aliases": [],
        }

    def get_all_factors(self) -> pd.DataFrame:
        """返回缓存中所有可用因子信息"""
        factors = self.list_factors()
        return pd.DataFrame({
            "factor": factors,
            "factor_intro": [""] * len(factors),
            "category": [""] * len(factors),
            "category_intro": [""] * len(factors),
        })

    def get_factor_kanban_values(
        self,
        date: str,
        factors: Optional[List[str]] = None,
        count: int = 100,
    ) -> pd.DataFrame:
        """
        因子看板：读取指定日期的截面因子值。

        Returns:
            DataFrame，index=证券代码，columns=因子名
        """
        path = self.store.base_dir / date / "factors.parquet"
        if not path.exists():
            return pd.DataFrame()

        df = pd.read_parquet(path)
        if df.empty:
            return pd.DataFrame()

        if factors:
            cache_cols = _expand_factors(factors)
            keep = ["symbol"] + [c for c in cache_cols if c in df.columns]
            df = df[[c for c in keep if c in df.columns]].copy()

        # 去重取第一个
        df = df.drop_duplicates(subset=["symbol"], keep="first")
        result = df.set_index("symbol")
        if "date" in result.columns:
            result = result.drop(columns=["date"])

        # 限制数量
        if len(result) > count:
            result = result.iloc[:count]

        # 列名映射回父因子名
        result.columns = [_resolve_factor_name(c) for c in result.columns]
        return result


class CachedQueryBuilder:
    """
    缓存查询构建器，接口与 QueryBuilder 完全一致。

    使用示例:
        result = (
            api.query()
            .securities("000001.SZ", "000002.SZ")
            .factors("ma_5", "rsi_14")
            .date_range("2026-04-01", "2026-04-25")
            .winsorize()
            .standardize()
            .run()
        )
    """

    def __init__(self, api: CachedFactorAPI):
        self._api = api
        self._securities: List[str] = []
        self._factors: List[str] = []
        self._start_date: Optional[str] = None
        self._end_date: Optional[str] = None
        self._count: Optional[int] = None
        self._preprocess_steps: List[_PreprocessStep] = []

    # ── 设置器 ────────────────────────────────────────────────────

    def securities(self, *codes: str) -> "CachedQueryBuilder":
        self._securities.extend(codes)
        return self

    def factors(self, *names: str) -> "CachedQueryBuilder":
        self._factors.extend(names)
        return self

    def factors_by_category(self, category: str) -> "CachedQueryBuilder":
        """缓存中无 category 信息，返回全部可用因子"""
        self._factors.extend(self._api.list_factors())
        return self

    def date_range(self, start: str, end: str) -> "CachedQueryBuilder":
        self._start_date = start
        self._end_date = end
        return self

    def count(self, n: int) -> "CachedQueryBuilder":
        """
        设置回溯交易日数量。

        不传日期时，自动从缓存目录找最近 n 个交易日。
        """
        self._count = n
        return self

    def force_update(self, flag: bool = True) -> "CachedQueryBuilder":
        """缓存读取不支持 force_update，此参数被忽略"""
        return self

    # ── 预处理链 ──────────────────────────────────────────────────

    def winsorize(self, scale: float = 3.0, axis: int = 0) -> "CachedQueryBuilder":
        self._preprocess_steps.append(_PreprocessStep("winsorize", scale=scale, axis=axis))
        return self

    def standardize(self, method: str = "zscore") -> "CachedQueryBuilder":
        self._preprocess_steps.append(_PreprocessStep("standardize", method=method))
        return self

    def filter_nan(self, threshold: float = 0.5) -> "CachedQueryBuilder":
        self._preprocess_steps.append(_PreprocessStep("filter_nan", threshold=threshold))
        return self

    # ── 执行 ──────────────────────────────────────────────────────

    def run(self) -> FactorResult:
        """
        执行查询，返回 FactorResult。

        内部将缓存的 long format 转为 FactorResult 所需的矩阵格式:
            {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        if not self._securities:
            raise ValueError("No securities specified. Call .securities() first.")
        if not self._factors:
            raise ValueError("No factors specified. Call .factors() first.")

        securities = list(dict.fromkeys(self._securities))
        factors = list(dict.fromkeys(self._factors))

        # 1. 确定日期范围
        dates = self._resolve_dates()
        if not dates:
            return FactorResult(
                data={},
                securities=securities,
                factors=factors,
                dates=[],
                metadata={"source": "cache", "dates_requested": len(dates)},
            )

        # 2. 读取缓存（long format）
        df = self._read_cache(dates, securities)
        if df.empty:
            return FactorResult(
                data={},
                securities=securities,
                factors=factors,
                dates=dates,
                metadata={"source": "cache", "cache_hit": False},
            )

        # 3. 转换为 FactorResult 格式
        data = self._to_factor_result_format(df, factors, securities)

        # 4. 应用预处理
        if self._preprocess_steps:
            data = self._apply_preprocess(data)

        return FactorResult(
            data=data,
            securities=securities,
            factors=factors,
            dates=dates,
            metadata={
                "source": "cache",
                "dates": dates,
                "preprocess_steps": [s.name for s in self._preprocess_steps],
            },
        )

    # ── 内部方法 ──────────────────────────────────────────────────

    def _resolve_dates(self) -> List[str]:
        """根据 date_range 或 count 确定要读取的日期列表"""
        all_dates = self._api.list_dates()
        if not all_dates:
            return []

        if self._start_date and self._end_date:
            return [d for d in all_dates if self._start_date <= d <= self._end_date]
        elif self._count:
            n = min(self._count, len(all_dates))
            return all_dates[-n:]
        else:
            return []

    def _read_cache(self, dates: List[str], symbols: List[str]) -> pd.DataFrame:
        """读取缓存数据（long format）"""
        frames = []
        for date in dates:
            path = self._api.store.base_dir / date / "factors.parquet"
            if not path.exists():
                continue
            try:
                df = pd.read_parquet(path)
                df = df[df["symbol"].isin(symbols)]
                if not df.empty:
                    frames.append(df)
            except Exception as e:
                logger.warning("Failed to read cache for %s: %s", date, e)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _to_factor_result_format(
        self,
        df: pd.DataFrame,
        factors: List[str],
        symbols: List[str],
    ) -> Dict[str, pd.DataFrame]:
        """
        将 long format 转为 FactorResult 格式:
            {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        if df.empty or "date" not in df.columns or "symbol" not in df.columns:
            return {}

        # 确保 date 是 datetime
        df["date"] = pd.to_datetime(df["date"])

        data = {}
        for factor in factors:
            cache_cols = MULTI_OUTPUT_MAP.get(factor, [factor])
            available_cols = [c for c in cache_cols if c in df.columns]

            if not available_cols:
                logger.warning("Factor '%s' not found in cache", factor)
                continue

            for col in available_cols:
                # 单输出因子：key = factor_name
                # 多输出因子：key = subcol_name（macd_dif, macd_dea...）
                key = col if len(available_cols) > 1 else factor

                pivot = df.pivot(index="date", columns="symbol", values=col)
                # 确保列顺序和请求的 securities 一致
                pivot = pivot.reindex(columns=symbols)
                pivot.index.name = "date"
                data[key] = pivot

        return data

    def _apply_preprocess(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """应用预处理"""
        for step in self._preprocess_steps:
            if step.name == "winsorize":
                scale = step.kwargs.get("scale", 3.0)
                for name, df in data.items():
                    data[name] = df.apply(lambda col: _winsorize_series(col, scale))

            elif step.name == "standardize":
                method = step.kwargs.get("method", "zscore")
                for name, df in data.items():
                    data[name] = df.apply(lambda col: _standardize_series(col, method))

            elif step.name == "filter_nan":
                threshold = step.kwargs.get("threshold", 0.5)
                for name, df in data.items():
                    # 移除缺失值过多的证券
                    valid = df.isna().mean() <= threshold
                    data[name] = df.loc[:, valid]

        return data
