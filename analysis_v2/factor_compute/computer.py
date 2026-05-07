"""因子计算器 - 使用 FactorRegistry 注册表 + batch_compute 向量化路径

性能优化：
- 对技术/量价等可向量化的因子，用 batch_compute（groupby + transform）一次算所有股票
- 对财务/质量等需要逐股票计算的因子，走 FactorRegistry 传统路径
- SessionDataSource 预缓存数据，避免重复 Parquet IO
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..factors.base import FactorRegistry
from ..factors.preprocess import Preprocessor, neutralize_cross_section
from ..factors.industry import INDUSTRY_FACTORS, NEUTRALIZE_SKIP_FACTORS, SKIP_NEUTRALIZE_FACTORS

logger = logging.getLogger(__name__)

# ── batch_compute 因子映射 ──────────────────────────────────────
# batch 覆盖的类别: technical, volume, momentum, volatility, return_derived
_BATCH_CATEGORIES = {"technical", "volume", "momentum", "volatility", "return_derived"}

# _compute_batch_factors 实际能计算的因子名（含子列名）
# 不在这个集合里的因子即使类别匹配也走 FactorRegistry 单独计算路径
# 注意：多输出因子如 macd/kdj/boll 只列出子列，父列名在结果中为 NaN（正常行为）
_BATCH_COMPUTABLE_FACTORS = {
    # MA
    "ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
    # EMA
    "ema_5", "ema_12", "ema_26",
    # RSI
    "rsi_6", "rsi_14",
    # MACD 子列（macd 父列名走 individual）
    "macd_dif", "macd_dea", "macd_hist",
    # KDJ 子列（kdj 父列名走 individual）
    "kdj_k", "kdj_d", "kdj_j",
    # Bollinger
    "boll_up", "boll", "boll_down", "boll_width",
    # ATR
    "atr_14", "atr_6",
    # Volatility
    "volatility_20", "volatility_60",
    # ROC
    "roc_6", "roc_12", "roc_20",
    # BIAS
    "bias_5", "bias_10", "bias_20",
    # Momentum
    "momentum_10", "momentum_20",
    # Volume MA
    "vol_ma_5", "vol_ma_10", "vol_ma_20",
    # Amount MA
    "amount_ma_5", "amount_ma_10", "amount_ma_20",
}


@dataclass
class FactorResult:
    """因子计算结果"""
    df: pd.DataFrame
    errors: List[dict] = field(default_factory=list)
    postprocess: Dict[str, str] = field(default_factory=dict)


class FactorComputer:
    """因子计算器

    使用 FactorRegistry 批量计算因子。
    数据通过 DataLoader 预加载，避免重复 API 请求。

    后处理标准流程:
        1. winsorize（去极值）
        2. neutralize（行业+市值中性化，size 因子自动跳过）
        3. standardize（标准化）
    """

    def __init__(
        self,
        factor_names: Optional[List[str]] = None,
        postprocess: Optional[dict] = None,
        lookback_days: int = 250,
    ):
        """初始化

        Args:
            factor_names: 要计算的因子列表，None 则使用 config 中的 ALL_FACTORS
            postprocess: 后处理配置
            lookback_days: 历史数据天数
        """
        from .config import ALL_FACTORS, POSTPROCESS

        self.factor_names = ALL_FACTORS if factor_names is None else factor_names
        self.postprocess = postprocess or POSTPROCESS
        self.lookback_days = lookback_days
        self.preprocessor = Preprocessor()

    def compute(
        self,
        date: str,
        symbols: List[str],
    ) -> FactorResult:
        """计算所有因子

        流程:
        1. 将因子分为"batch类别"和"逐因子类别"
        2. batch类别: 用 batch_compute 向量化计算（groupby + transform）
        3. 逐因子类别: 用 FactorRegistry 传统路径
        4. 合并两组结果

        Args:
            date: 目标日期 (YYYY-MM-DD)
            symbols: 股票列表

        Returns:
            FactorResult: 包含因子 DataFrame 和错误信息列表
        """
        logger.info("Computing %d factors for %d symbols on %s",
                    len(self.factor_names), len(symbols), date)

        # 1. 按类别分组
        # 优先走 batch 向量化路径，但只对 _compute_batch_factors 实际支持的因子
        # 不在 _BATCH_COMPUTABLE_FACTORS 里的因子即使类别匹配也走单独计算
        batch_names = []
        individual_names = []
        for name in self.factor_names:
            if name in _BATCH_COMPUTABLE_FACTORS:
                batch_names.append(name)
            else:
                individual_names.append(name)

        errors = []

        # 2. 计算 batch 因子
        batch_result = None
        if batch_names:
            try:
                batch_result = self._compute_batch_factors(
                    batch_names, symbols, date,
                )
            except Exception as e:
                logger.error("Batch factor computation failed: %s", e)
                for name in batch_names:
                    errors.append({"factor": name, "error": str(e)})

        # 3. 计算逐因子
        individual_result = None
        if individual_names:
            try:
                results = FactorRegistry.compute_factors_batch(
                    names=individual_names,
                    symbols=symbols,
                    end_date=date,
                    count=self.lookback_days,
                )
                individual_result = self._merge_results(results, date, symbols)
            except Exception as e:
                logger.error("Individual factor computation failed: %s", e)
                for name in individual_names:
                    errors.append({"factor": name, "error": str(e)})

        # 4. 合并结果
        if batch_result is not None and individual_result is not None:
            merged = batch_result.merge(
                individual_result, on=["date", "symbol"], how="outer",
            )
        elif batch_result is not None:
            merged = batch_result
        elif individual_result is not None:
            merged = individual_result
        else:
            merged = pd.DataFrame()

        if merged.empty and not errors:
            logger.warning("No factor results computed")
        elif merged.empty and errors:
            logger.warning("All factors failed: %s", errors[:5])

        pp_status = {}
        if not merged.empty:
            pp_status = self._apply_postprocess(merged, symbols, date)

        logger.info("Factor computation complete: %d rows, %d columns, %d errors",
                    len(merged), len(merged.columns) if not merged.empty else 0, len(errors))

        return FactorResult(df=merged, errors=errors, postprocess=pp_status)

    def _compute_batch_factors(
        self,
        factor_names: List[str],
        symbols: List[str],
        date: str,
    ) -> Optional[pd.DataFrame]:
        """用 batch_compute 向量化计算因子

        加载所有股票的日线行情，用 groupby + transform 一次算出所有技术因子。
        """
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            logger.warning("No data source for batch compute")
            return None

        # 加载日线数据
        lookback = self.lookback_days
        import datetime
        start = (pd.Timestamp(date) - pd.Timedelta(days=int(lookback * 1.5))).strftime("%Y-%m-%d")
        try:
            raw = ds.get_stock_daily(
                symbols, start_date=start, end_date=date,
            )
        except Exception as e:
            logger.error("Failed to load daily data for batch compute: %s", e)
            return None

        if isinstance(raw, dict):
            dfs = [v for v in raw.values() if isinstance(v, pd.DataFrame) and not v.empty]
            if not dfs:
                return None
            daily = pd.concat(dfs)
        elif isinstance(raw, pd.DataFrame) and not raw.empty:
            daily = raw
        else:
            return None

        if daily.empty:
            return None

        # 规范化: 确保有 date, symbol, open, high, low, close, volume, amount
        # 如果 index 是 date 且 columns 里也有 date，直接丢弃 index
        if "date" in daily.columns and daily.index.name == "date":
            daily = daily.reset_index(drop=True)
        elif "date" not in daily.columns:
            daily = daily.reset_index()
        for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
            if col not in daily.columns:
                daily[col] = np.nan

        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

        # 用 batch_compute
        from ..factors.batch_compute import (
            compute_ma, compute_ema, compute_rsi, compute_macd, compute_volatility,
            compute_momentum, compute_roc, compute_bias, compute_kdj,
            compute_boll, compute_atr, compute_cci, compute_obv,
        )

        result = daily[["date", "symbol"]].copy()

        # MA
        ma_windows = [5, 10, 20, 60, 120]
        ma_df = compute_ma(daily, windows=ma_windows)
        for w in ma_windows:
            if f"ma_{w}" in ma_df.columns:
                result[f"ma_{w}"] = ma_df[f"ma_{w}"]

        # EMA
        for w in [5, 12, 26]:
            ema_df = compute_ema(daily, span=w)
            if f"ema_{w}" in ema_df.columns:
                result[f"ema_{w}"] = ema_df[f"ema_{w}"]

        # RSI
        rsi_df = compute_rsi(daily, windows=[6, 14])
        for w in [6, 14]:
            if f"rsi_{w}" in rsi_df.columns:
                result[f"rsi_{w}"] = rsi_df[f"rsi_{w}"]

        # MACD
        macd_df = compute_macd(daily)
        for col in ["macd_dif", "macd_dea", "macd_hist"]:
            if col in macd_df.columns:
                result[col] = macd_df[col]

        # KDJ
        kdj_df = compute_kdj(daily)
        for col in ["kdj_k", "kdj_d", "kdj_j"]:
            if col in kdj_df.columns:
                result[col] = kdj_df[col]

        # Bollinger
        boll_df = compute_boll(daily)
        for col in ["boll_up", "boll", "boll_down", "boll_width"]:
            if col in boll_df.columns:
                result[col] = boll_df[col]

        # ATR
        atr_df = compute_atr(daily, window=14)
        if "atr_14" in atr_df.columns:
            result["atr_14"] = atr_df["atr_14"]
        atr6_df = compute_atr(daily, window=6)
        if "atr_6" in atr6_df.columns:
            result["atr_6"] = atr6_df["atr_6"]

        # Volatility
        for w in [20, 60]:
            vol_df = compute_volatility(daily, window=w)
            if f"volatility_{w}" in vol_df.columns:
                result[f"volatility_{w}"] = vol_df[f"volatility_{w}"]

        # ROC
        for w in [6, 12, 20]:
            roc_df = compute_roc(daily, window=w)
            if f"roc_{w}" in roc_df.columns:
                result[f"roc_{w}"] = roc_df[f"roc_{w}"]

        # BIAS
        for w in [5, 10, 20]:
            bias_df = compute_bias(daily, window=w)
            if f"bias_{w}" in bias_df.columns:
                result[f"bias_{w}"] = bias_df[f"bias_{w}"]

        # Momentum
        for w in [10, 20]:
            mom_df = compute_momentum(daily, window=w)
            if f"momentum_{w}" in mom_df.columns:
                result[f"momentum_{w}"] = mom_df[f"momentum_{w}"]

        # Volume MA
        for w in [5, 10, 20]:
            vol_ma = daily.groupby("symbol")["volume"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
            )
            result[f"vol_ma_{w}"] = vol_ma
            amt_ma = daily.groupby("symbol")["amount"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
            )
            result[f"amount_ma_{w}"] = amt_ma

        # 只保留目标日期的数据
        result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
        result = result[result["date"] == date].reset_index(drop=True)

        # 补齐缺失的因子列（batch 内部没算出但 caller 要求的，设为 NaN）
        missing = [name for name in factor_names if name not in result.columns]
        if missing:
            missing_df = pd.DataFrame(
                {name: np.nan for name in missing},
                index=result.index,
            )
            result = pd.concat([result, missing_df], axis=1)

        logger.info("Batch computed %d factors for %d symbols on %s",
                    len([c for c in result.columns if c not in ("date", "symbol")]),
                    len(result), date)
        return result

    def _merge_results(self, results: dict, date: str, symbols: List[str]) -> pd.DataFrame:
        """将 FactorRegistry 返回的 dict 合并为一个合并为一个 DataFrame

        FactorRegistry.compute_factors_batch 返回:
            {
                "ma_5": DataFrame(index=Date, columns=Symbols),
                "macd": DataFrame(index=Date, columns=["macd_dif_000001.SZ", ...]),
                ...
            }

        转换为:
            DataFrame: date, symbol, ma_5, macd_dif, macd_dea, macd_hist, ...
        """
        if not results:
            return pd.DataFrame()

        all_data = {}
        symbol_set = set(symbols)

        for factor_name, df in results.items():
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                continue

            if isinstance(df, pd.Series):
                df = df.to_frame(factor_name)

            if not isinstance(df, pd.DataFrame):
                continue

            columns = df.columns.tolist()

            if len(columns) == 0:
                continue

            is_multi_col = self._detect_multi_column(columns, symbol_set)

            if len(df) == 0:
                continue

            last_row = df.iloc[-1]

            if is_multi_col:
                for col in columns:
                    subcol, symbol = self._parse_multi_column(col, symbol_set)
                    if symbol is None:
                        continue
                    key = (date, symbol)
                    if key not in all_data:
                        all_data[key] = {"date": date, "symbol": symbol}
                    all_data[key][subcol] = last_row[col]
            else:
                for col in columns:
                    if col not in symbol_set:
                        continue
                    key = (date, col)
                    if key not in all_data:
                        all_data[key] = {"date": date, "symbol": col}
                    all_data[key][factor_name] = last_row[col]

        if not all_data:
            return pd.DataFrame()

        return pd.DataFrame(list(all_data.values()))

    def _detect_multi_column(self, columns: List[str], symbol_set: set) -> bool:
        """判断是否为多列因子（如 macd → macd_dif, macd_dea, macd_hist）

        多列因子的列名格式为: {subcol}_{symbol}
        单列因子的列名格式为: {symbol}
        """
        if len(columns) <= 1:
            return False

        for col in columns:
            # 优先检查完整匹配已知symbol的情况
            for symbol in symbol_set:
                if col.endswith(f"_{symbol}"):
                    return True

        return False

    def _parse_multi_column(self, col: str, symbol_set: set):
        """解析多列因子的列名，返回 (subcol, symbol)

        例如: "macd_dif_000001.SZ" → ("macd_dif", "000001.SZ")
        """
        # 优先检查完整匹配已知symbol的情况
        for symbol in symbol_set:
            if col.endswith(f"_{symbol}"):
                return col[:-len(f"_{symbol}")], symbol
                
        return col, None

    def _apply_postprocess(
        self,
        df: pd.DataFrame,
        symbols: List[str],
        date: str,
    ) -> Dict[str, str]:
        """应用后处理（winsorize → neutralize → standardize）

        标准流程:
            1. winsorize（去极值，skip size和industry因子）
            2. neutralize（行业+市值中性化，skip size和industry因子）
            3. standardize（标准化，skip industry因子）

        Returns:
            Dict with postprocessing status per step
        """
        factor_cols = self._get_factor_cols(df)
        status: Dict[str, str] = {}

        skip_postprocess = SKIP_NEUTRALIZE_FACTORS

        if self.postprocess.get("winsorize", {}).get("enabled"):
            winsorize_cols = [c for c in factor_cols if c not in skip_postprocess]
            if winsorize_cols:
                df = self._winsorize_cs(df, winsorize_cols)
                status["winsorize"] = "applied"
            else:
                status["winsorize"] = "skipped_all_cols"
        else:
            status["winsorize"] = "disabled"

        if self.postprocess.get("neutralize", {}).get("enabled", False):
            neutralize_cols = [c for c in factor_cols if c not in skip_postprocess]
            if neutralize_cols:
                df, neu_status = self._neutralize_cs(df, neutralize_cols, symbols, date)
                status["neutralize"] = neu_status
            else:
                status["neutralize"] = "skipped_all_cols"
        else:
            status["neutralize"] = "disabled"

        if self.postprocess.get("standardize", {}).get("enabled"):
            standardize_cols = [c for c in factor_cols if c not in INDUSTRY_FACTORS]
            if standardize_cols:
                df = self._standardize_cs(df, standardize_cols)
                status["standardize"] = "applied"
            else:
                status["standardize"] = "skipped_all_cols"
        else:
            status["standardize"] = "disabled"

        return status

    def _neutralize_cs(
        self,
        df: pd.DataFrame,
        factor_cols: List[str],
        symbols: List[str],
        date: str,
    ) -> tuple:
        """截面中性化（行业+市值）

        Returns:
            tuple of (DataFrame, status_string)
        """
        # 获取行业分类
        industry_series = self._get_industry_data(symbols)
        if industry_series is None:
            logger.error("Industry data not available, skipping neutralization for %s", date)
            return df, "skipped_no_industry"

        # 获取市值数据
        size_df = self._get_size_data(symbols)
        if size_df is None:
            logger.error("Market cap data not available, skipping neutralization for %s", date)
            return df, "skipped_no_market_cap"

        # 转为宽表格式
        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = neutralize_cross_section(
                        wide[col], industry_series, size_df
                    )
        else:
            wide = neutralize_cross_section(wide, industry_series, size_df)

        long = wide.stack().reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [c for c in df.columns if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")]
        if meta_cols:
            long = long.merge(df[["date", "symbol"] + meta_cols].drop_duplicates(),
                              on=["date", "symbol"], how="left")

        return long, "applied"

    def _get_industry_data(self, symbols: List[str]) -> Optional[pd.Series]:
        """获取行业分类数据"""
        try:
            from ..data.abstract_data_source import DataSourceContext
            ds = DataSourceContext.get_data_source()
            industry = ds.get_industry_classification(symbols)
            if isinstance(industry, pd.DataFrame):
                if industry.empty:
                    return None
                if "symbol" in industry.columns and "industry" in industry.columns:
                    series = industry.set_index("symbol")["industry"]
                else:
                    series = industry.iloc[:, 0]
                series.index = series.index.astype(str)
                return series
            return industry
        except Exception as e:
            logger.warning("Failed to load industry classification: %s", e)
            return None

    def _get_size_data(self, symbols: List[str]) -> Optional[pd.DataFrame]:
        """获取市值数据"""
        try:
            from ..data.abstract_data_source import DataSourceContext
            ds = DataSourceContext.get_data_source()
            size_data = ds.get_valuation(symbols)
            if isinstance(size_data, dict):
                size_matrix = {}
                for s, df in size_data.items():
                    if not df.empty and "market_cap" in df.columns:
                        size_matrix[s] = df["market_cap"]
                if size_matrix:
                    return pd.DataFrame(size_matrix)
            elif isinstance(size_data, pd.DataFrame):
                return size_data
            return None
        except Exception as e:
            logger.warning("Failed to load market cap data: %s", e)
            return None

    def _winsorize_cs(self, df: pd.DataFrame, factor_cols: List[str]) -> pd.DataFrame:
        """截面 winsorize，使用 Preprocessor.winsorize_cs 批量处理"""
        n = self.postprocess.get("winsorize", {}).get("n", 3.0)

        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = self.preprocessor.winsorize_cs(wide[col], n=n)
        else:
            wide = self.preprocessor.winsorize_cs(wide, n=n)

        long = wide.stack().reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [c for c in df.columns if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")]
        if meta_cols:
            long = long.merge(df[["date", "symbol"] + meta_cols].drop_duplicates(),
                              on=["date", "symbol"], how="left")

        return long

    def _standardize_cs(self, df: pd.DataFrame, factor_cols: List[str]) -> pd.DataFrame:
        """截面 standardize，使用 Preprocessor.standardize_cs 批量处理"""
        method = self.postprocess.get("standardize", {}).get("method", "zscore")
        winsorize_first = self.postprocess.get("winsorize", {}).get("enabled", True)
        winsorize_n = self.postprocess.get("winsorize", {}).get("n", 3.0)

        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = self.preprocessor.standardize_cs(
                        wide[col], method=method,
                        winsorize_first=winsorize_first, winsorize_n=winsorize_n,
                    )
        else:
            wide = self.preprocessor.standardize_cs(
                wide, method=method,
                winsorize_first=winsorize_first, winsorize_n=winsorize_n,
            )

        long = wide.stack().reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [c for c in df.columns if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")]
        if meta_cols:
            long = long.merge(df[["date", "symbol"] + meta_cols].drop_duplicates(),
                              on=["date", "symbol"], how="left")

        return long

    def _get_factor_cols(self, df: pd.DataFrame) -> List[str]:
        """获取因子列（排除 date, symbol 和 raw_ 前缀列）"""
        return [
            c for c in df.columns
            if c not in ["date", "symbol"] and not c.startswith("raw_")
        ]
