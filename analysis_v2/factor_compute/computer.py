"""因子计算器 - 使用 FactorRegistry 注册表 + batch_compute 向量化路径

性能优化：
- 对技术/量价等可向量化的因子，用 batch_compute（groupby + transform）一次算所有股票
- 对财务/质量等需要逐股票计算的因子，走 FactorRegistry 传统路径
- SessionDataSource 预缓存数据，避免重复 Parquet IO
"""

from __future__ import annotations

import gc
import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.config import LOOKBACK_DAYS
from ..factors.base import FactorRegistry
from ..factors.industry import (
    INDUSTRY_FACTORS,
    SKIP_NEUTRALIZE_FACTORS,
)
from ..factors.preprocess import Preprocessor, neutralize_cross_section

logger = logging.getLogger(__name__)

# ── batch_compute 因子映射 ──────────────────────────────────────
# batch 覆盖的类别: technical, volume, momentum, volatility, return_derived
_BATCH_CATEGORIES = {"technical", "volume", "momentum", "volatility", "return_derived"}

# Size-derived factors that require cross-sectional orthogonalization
_SIZE_DERIVED_FACTORS = {"cube_of_size", "non_linear_size"}

# _compute_batch_factors 实际能计算的因子名（含子列名）
# 不在这个集合里的因子即使类别匹配也走 FactorRegistry 单独计算路径
# 注意：多输出因子如 macd/kdj/boll 只列出子列，父列名在结果中为 NaN（正常行为）
_BATCH_COMPUTABLE_FACTORS = {
    # MA
    "ma_5",
    "ma_10",
    "ma_20",
    "ma_60",
    "ma_120",
    # EMA
    "ema_5",
    "ema_10",
    "ema_12",
    "ema_20",
    "ema_26",
    "ema_120",
    # RSI
    "rsi_6",
    "rsi_14",
    # MACD 子列（macd 父列名走 individual）
    "macd_dif",
    "macd_dea",
    "macd_hist",
    # KDJ 子列（kdj 父列名走 individual）
    "kdj_k",
    "kdj_d",
    "kdj_j",
    # Bollinger
    "boll_up",
    "boll",
    "boll_down",
    "boll_width",
    # ATR
    "atr_14",
    "atr_6",
    # Volatility
    "volatility_20",
    "volatility_60",
    # ROC
    "roc_6",
    "roc_12",
    "roc_20",
    "roc_60",
    "roc_120",
    # BIAS
    "bias_5",
    "bias_10",
    "bias_20",
    "bias_60",
    # Momentum
    "momentum_10",
    "momentum_20",
    "momentum_5",
    "momentum_60",
    "momentum_120",
    "MOM5",
    "MOM10",
    "MOM20",
    "MOM60",
    "MOM120",
    # Volume MA
    "vol_ma_5",
    "vol_ma_10",
    "vol_ma_20",
    # Amount MA
    "amount_ma_5",
    "amount_ma_10",
    "amount_ma_20",
    # ── Extended volume factors ──
    "vol_5",
    "vol_10",
    "vol_20",
    "vol_60",
    "vol_120",
    "vol_240",
    "davol_5",
    "davol_10",
    "davol_20",
    "vstd_10",
    "vstd_20",
    "vroc_6",
    "vroc_12",
    "vema_5",
    "vema_10",
    "vema_12",
    "vema_26",
    "vosc",
    "tvma_6",
    "tvma_20",
    "tvstd_6",
    "tvstd_20",
    "money_flow_20",
    # ── Extended technical factors ──
    "cci_5",
    "cci_10",
    "cci_15",
    "cci_20",
    "cci_88",
    "ar",
    "br",
    "arbr",
    "psy",
    "vr",
    "wvad",
    "mawvad",
    "vdiff",
    "vdea",
    "vmacd",
    "bear_power",
    "bull_power",
    "bear_power_raw",
    "bull_power_raw",
    "cr_20",
    "bbic",
    "boll_up_ratio",
    "boll_down_ratio",
    "mass",
    # ── Extended price factors ──
    "plrc_6",
    "plrc_12",
    "plrc_24",
    "trix_5",
    "trix_10",
    "trix_15",
    "trix_20",
    "price_1m",
    "price_3m",
    "price_1y",
    "single_day_vpt",
    "single_day_vpt_6",
    "single_day_vpt_12",
    "volume_1m",
    "rank_1m",
    "emac_5",
    "emac_10",
    "emac_12",
    "emac_20",
    "emac_26",
    "emac_60",
    "emac_120",
    "macdc",
    # ── Extended statistics ──
    "sharpe_ratio_20",
    "sharpe_ratio_60",
    "sharpe_ratio_120",
    "variance_20",
    "variance_60",
    "variance_120",
    "skewness_20",
    "skewness_60",
    "skewness_120",
    "kurtosis_20",
    "kurtosis_60",
    "kurtosis_120",
    "momentum",
    "cumulative_range",
    "historical_sigma",
    "fifty_two_week_close_rank",
    "average_share_turnover_annual",
    "share_turnover_monthly",
    # ── Volatility / Risk (new batch) ──
    "parkinson_vol_20",
    "garman_klass_vol_20",
    "rogers_satchell_vol",
    "downside_risk",
    "var_95_20",
    "volatility_120",
    "volatility_250",
    # ── Candlestick (new batch) ──
    "body_ratio",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "close_location_value",
    "high_low_ratio",
    "close_open_ratio",
    # ── Price Position (new batch) ──
    "percentile_20",
    "percentile_60",
    "distance_to_high_20",
    "distance_to_low_20",
    "breakout_strength_20",
    "max_drawdown_20",
    # ── Volume / Money Flow (new batch) ──
    "volume_zscore_20",
    "volume_ma_ratio",
    "cmf_20",
    "force_index",
    "atr_norm",
    # ── Momentum / Returns (new batch) ──
    "log_return_1",
    "log_return_5",
    "price_change_1",
    "price_change_5",
    "reversal_10",
    "momentum_acceleration",
    "price_momentum_strength",
    # ── Efficiency (new batch) ──
    "efficiency_ratio_20",
    "kama_ratio_20",
    "ma_multi_align",
    # ── Money Flow additional ──
    "force_index_ma",
    "vwma_20",
    "price_vwma_ratio",
    "obv_slope",
    "vwap",
    # ── Sortino ──
    "sortino_ratio_20",
    "sortino_ratio_60",
    "sortino_ratio_120",
    # ── Volume additional ──
    "vol_ratio",
    "amount_ratio",
    "vstd_6",
    # ── ROC / BIAS additional ──
    "roc_10",
    "bias_6",
    "bias_12",
    "bias_24",
    # ── Turnover ──
    "average_turnover_20d",
    "average_turnover_60d",
    "average_turnover_120d",
    "turnover_volatility",
    # ── GS Quant (batch-computable, pure pandas/numpy) ──
    "gs_volatility",
    "gs_downside_deviation",
    "gs_rolling_sharpe",
    "gs_rolling_sortino",
    "gs_rolling_returns",
    "gs_rolling_volatility",
    "gs_max_drawdown",
    "gs_cumulative_returns",
    "gs_cagr",
    "gs_drawdown_series",
    # ── OHLCV raw fields (from daily data) ──
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    # ── Aroon ──
    "aroon_up_25",
    "aroon_down_25",
    "aroon_down",
    # ── MAC ratio (MA/close) ──
    "MAC5",
    "MAC10",
    "MAC20",
    "MAC60",
    "MAC120",
    # ── ATR raw ──
    "ATR6_raw",
    "ATR14_raw",
    # ── Turnover ──
    "average_share_turnover_quarterly",
    # ── Growth ── (NOT batch-computable — require financial statement data,
    # NOT loaded in _compute_batch_factors. Routes through FactorRegistry.)
    # "earnings_growth", "revenue_growth",
    # "np_parent_growth",
    # ── Commercial alias names ──
    "VOL5",
    "VOL10",
    "VOL20",
    "VOL60",
    "VOL120",
    "VOL240",
    "DAVOL5",
    "DAVOL10",
    "DAVOL20",
    "VROC6",
    "VROC12",
    "VSTD10",
    "VSTD20",
    "VEMA5",
    "VEMA10",
    "VEMA12",
    "VEMA26",
    "VOSC",
    "TVMA6",
    "TVMA20",
    "TVSTD6",
    "TVSTD20",
    "TRIX5",
    "TRIX10",
    "MASS",
    "PSY",
    "VR",
    "Rank1M",
    "Price1M",
    "Price3M",
    "Price1Y",
    "Variance20",
    "Variance60",
    "Variance120",
    "Skewness20",
    "Skewness60",
    "Skewness120",
    "Kurtosis20",
    "Kurtosis60",
    "Kurtosis120",
    "BIAS5",
    "BIAS10",
    "BIAS20",
    "BIAS60",
    "ROC6",
    "ROC10",
    "ROC12",
    "ROC20",
    "ROC60",
    "ROC120",
    "CCI10",
    "CCI15",
    "CCI20",
    "CCI88",
    "ATR14",
    "ATR6",
    "EMA5",
    "AR",
    "BR",
    "ARBR",
    "CR20",
    "PLRC6",
    "PLRC12",
    "PLRC24",
    "MAWVAD",
    "VDEA",
    "VDIFF",
    "VMACD",
    "WVAD",
    "BBIC",
    "MACDC",
    "EMAC10",
    "EMAC12",
    "EMAC20",
    "EMAC26",
    "EMAC60",
    "EMAC120",
    "single_day_VPT",
    "single_day_VPT_6",
    "single_day_VPT_12",
    "Volume1M",
    # ⚠️ These valuation/fundamental factors are NOT batch-computable.
    # They require get_valuation()/get_financial() which _compute_batch_factors
    # does NOT call. They MUST route through the FactorRegistry individual path.
    # Keeping them in _BATCH_COMPUTABLE_FACTORS causes them to be NaN-filled,
    # and run_fast_batch_recompute.py can overwrite valid cached data with NaN.
    # "circulating_market_cap", "market_cap",
    # "natural_log_of_market_cap", "cube_of_size",
    # "price_no_fq",
    "arron_up_25",
    "arron_down_25",
    # ── RSRS ──
    "zscore",
    "zscore_slope",
    # ── Williams %R ──
    "willr_14",
    # ── Money Flow Index ──
    "mfi_14",
}


class _BatchCollector:
    """收集列赋值，最后一次性 concat，避免 pandas 碎片化"""

    def __init__(self, base_df: pd.DataFrame):
        self._base = base_df
        self._data: dict[str, np.ndarray] = {}
        self._idx = base_df.index

    @property
    def index(self):
        return self._idx

    @property
    def columns(self):
        return self._base.columns.tolist() + list(self._data.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._data or key in self._base.columns

    def __getitem__(self, key: str):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        return self._base[key]

    def __setitem__(self, key: str, value):
        if isinstance(value, pd.Series):
            self._data[key] = value.to_numpy(copy=False)
        elif isinstance(value, np.ndarray):
            self._data[key] = value
        else:
            self._data[key] = np.asarray(value)

    def get(self, key: str, default=None):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        if key in self._base.columns:
            return self._base[key]
        return default

    def build(self) -> pd.DataFrame:
        base = self._base.reset_index(drop=True)
        if not self._data:
            return base
        data_df = pd.DataFrame(
            {k: pd.Series(v, index=self._idx) for k, v in self._data.items()},
        ).reset_index(drop=True)
        return pd.concat([base, data_df], axis=1)


@dataclass
class FactorResult:
    """因子计算结果"""

    df: pd.DataFrame
    errors: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    postprocess: dict[str, str] = field(default_factory=dict)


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
        factor_names: list[str] | None = None,
        postprocess: dict | None = None,
        lookback_days: int | None = None,
        adjust: str | None = None,
    ):
        """初始化

        Args:
            factor_names: 要计算的因子列表，None 则使用 config 中的 ALL_FACTORS
            postprocess: 后处理配置
            lookback_days: 历史数据天数
            adjust: 复权类型 ("qfq"/"hfq"/"none")，None 则使用 config 默认值
        """
        # 确保所有因子模块都已注册
        from .config import BATCH_ADJUST, POSTPROCESS, get_dynamic_factors

        self._qlib_loaded = False

        self.factor_names = (
            get_dynamic_factors(exclude_categories={"intraday"})
            if factor_names is None
            else factor_names
        )
        self.postprocess = postprocess or POSTPROCESS
        self.lookback_days = (
            lookback_days if lookback_days is not None else LOOKBACK_DAYS
        )
        self.adjust = adjust if adjust is not None else BATCH_ADJUST
        self.preprocessor = Preprocessor()

    def _ensure_qlib_loaded(self):
        if not self._qlib_loaded:
            from ..factors import qlib_alpha, qlib_factors  # noqa: F401

            self._qlib_loaded = True

    def _validate_trade_date(self, date: str) -> str:
        """校验并退避交易日。

        如果 date 不是交易日，自动退避到最近的前一个交易日并记录 warning。
        """
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            logger.warning("No data source available, skipping trade date validation")
            return date

        try:
            cal = ds.get_trading_calendar(end_date=date, count=1)
        except Exception:
            logger.debug("Cannot fetch trading calendar for date validation, skipping")
            return date

        if cal is None or len(cal) == 0:
            return date

        last_trade_date = str(cal[-1].date())
        if last_trade_date != date:
            logger.info("%s 非交易日 → %s", date, last_trade_date)
            return last_trade_date
        return date

    def _validate_symbols(
        self, symbols: list[str]
    ) -> tuple[list[str], list[str], list[str]]:
        """校验股票代码列表。

        Returns:
            (valid_symbols, invalid_symbols, warnings): 有效代码、无效代码、告警信息
        """
        from ..core.config import CACHE_DIR
        from ..core.symbols import _get_symbols_with_data

        stock_list = _get_symbols_with_data(str(CACHE_DIR / "market_data"), min_days=1)
        valid_set = {s["symbol"] for s in stock_list}

        if not valid_set:
            logger.warning("Empty stock pool, skipping symbol validation")
            return symbols, [], []

        ok = [s for s in symbols if s in valid_set]
        bad = [s for s in symbols if s not in valid_set]
        warn_list = []

        if bad:
            msg = f"跳过 {len(bad)}/{len(symbols)} 个不在数据缓存中的代码: {bad[:5]}{'...' if len(bad) > 5 else ''}"
            logger.warning(msg)
            warn_list.append(msg)

        if not ok:
            logger.warning("所有股票代码都不在数据缓存中，计算将返回空结果")

        return ok, bad, warn_list

    def compute(
        self,
        date: str,
        symbols: list[str],
        retries: int = 0,
    ) -> FactorResult:
        """计算所有因子

        流程:
        0. 交易日校验 + 股票代码校验
        1. 将因子分为"batch类别"和"逐因子类别"
        2. batch类别: 用 batch_compute 向量化计算（groupby + transform）
        3. 逐因子类别: 用 FactorRegistry 传统路径
        4. 合并两组结果

        Args:
            date: 目标日期 (YYYY-MM-DD)
            symbols: 股票列表
            retries: 失败重试次数 (0 = 不重试, 每次重试前会 gc.collect())

        Returns:
            FactorResult: 包含因子 DataFrame 和错误信息列表
        """
        all_warnings: list[str] = []

        # 0a. 交易日校验
        date = self._validate_trade_date(date)

        # 0b. 股票代码校验
        symbols, invalid_symbols, sym_warnings = self._validate_symbols(symbols)
        all_warnings.extend(sym_warnings)

        if not symbols:
            logger.warning("No valid symbols after validation, returning empty result")
            return FactorResult(
                df=pd.DataFrame(),
                errors=[],
                warnings=all_warnings,
            )

        logger.info(
            "Computing %d factors for %d symbols on %s",
            len(self.factor_names),
            len(symbols),
            date,
        )

        # 1. 按类别分组
        # 优先走 batch 向量化路径，但只对 _compute_batch_factors 实际支持的因子
        # 不在 _BATCH_COMPUTABLE_FACTORS 里的因子即使类别匹配也走单独计算
        batch_names = []
        size_derived_names = []
        individual_names = []
        expr_names = []  # 表达式因子：可在 batch df 上直接计算
        from analysis_v2.factors import FactorRegistry as _FR

        for name in self.factor_names:
            if name in _BATCH_COMPUTABLE_FACTORS:
                batch_names.append(name)
            elif name in _SIZE_DERIVED_FACTORS:
                size_derived_names.append(name)
            else:
                try:
                    f = _FR.get(name)
                except ValueError:
                    # 只在 batch 也不支持时才 warn（避免大小写别名误报）
                    logger.warning("Factor '%s' not registered, skipping", name)
                    continue
                if hasattr(f, "expression") and f.expression and f.expression.strip():
                    expr_names.append(name)
                else:
                    individual_names.append(name)

        # ── 重试循环 ──
        attempt = 0
        max_retries = retries + 1  # retries=0 → 1 attempt, retries=2 → 3 attempts
        last_error: Exception | None = None

        while attempt < max_retries:
            if attempt > 0:
                gc.collect()
                logger.warning(
                    "Retry attempt %d/%d for %s (%d symbols, %d factors)",
                    attempt,
                    retries,
                    date,
                    len(symbols),
                    len(self.factor_names),
                )

            try:
                return self._compute_impl(
                    date,
                    symbols,
                    batch_names,
                    size_derived_names,
                    individual_names,
                    expr_names,
                    all_warnings,
                )
            except Exception as e:
                last_error = e
                attempt += 1
                if attempt >= max_retries:
                    logger.error(
                        "Factor computation failed after %d retries: %s", retries, e
                    )
                    raise
                logger.warning("Attempt %d/%d failed: %s", attempt, retries, e)

        raise last_error  # type: ignore[misc]

    def _compute_impl(
        self,
        date: str,
        symbols: list[str],
        batch_names: list[str],
        size_derived_names: list[str],
        individual_names: list[str],
        expr_names: list[str],
        all_warnings: list[str],
    ) -> FactorResult:
        errors = []

        # 2. 计算 batch 因子
        batch_result = None
        if batch_names:
            try:
                batch_result = self._compute_batch_factors(
                    batch_names,
                    symbols,
                    date,
                )
            except Exception as e:
                logger.error("Batch factor computation failed: %s", e)
                for name in batch_names:
                    errors.append({"factor": name, "error": str(e)})

        # 3. 计算表达式因子 — 在批处理结果 df 上直接求值，避免独立取数
        expr_result = None
        _deferred_expr: set[str] = set()
        if expr_names and batch_result is not None and not batch_result.empty:
            try:
                expr_result, _deferred_expr = self._compute_expr_on_batch(
                    expr_names,
                    batch_result,
                    date,
                    symbols,
                )
            except Exception as e:
                logger.error("Expression factor computation on batch failed: %s", e)
                _deferred_expr = set(expr_names)
                for name in expr_names:
                    errors.append({"factor": name, "error": str(e)})

        if _deferred_expr:
            individual_names = list(individual_names) + list(_deferred_expr)

        # 4. 计算 size-derived 因子（截面正交化）
        size_derived_result = None
        if size_derived_names:
            try:
                size_derived_result = self._compute_size_derived_factors(
                    size_derived_names,
                    symbols,
                    date,
                )
            except Exception as e:
                logger.error("Size-derived factor computation failed: %s", e)
                for name in size_derived_names:
                    errors.append({"factor": name, "error": str(e)})

        # 5. 计算逐因子（非表达式）
        individual_result = None
        if individual_names:
            self._ensure_qlib_loaded()
            try:
                results = FactorRegistry.compute_factors_batch(
                    names=individual_names,
                    symbols=symbols,
                    end_date=date,
                    count=self.lookback_days,
                    serial=True,
                )
                individual_result = self._merge_results(results, date, symbols)
            except Exception as e:
                logger.error("Individual factor computation failed: %s", e)
                for name in individual_names:
                    errors.append({"factor": name, "error": str(e)})

        # 6. 合并结果
        all_results = []
        if batch_result is not None and not batch_result.empty:
            all_results.append(batch_result)
        if expr_result is not None and not expr_result.empty:
            all_results.append(expr_result)
        if size_derived_result is not None and not size_derived_result.empty:
            all_results.append(size_derived_result)
        if individual_result is not None and not individual_result.empty:
            all_results.append(individual_result)
        if len(all_results) > 1:
            merged = all_results[0]
            for other in all_results[1:]:
                merged = merged.merge(other, on=["date", "symbol"], how="outer")
            # deduplicate: merge suffixes _x (batch) and _y (individual)
            y_cols = [c for c in merged.columns if c.endswith("_y")]
            x_cols = [c for c in merged.columns if c.endswith("_x")]
            x_base = {c[:-2] for c in x_cols}
            to_drop = [c for c in y_cols if c[:-2] in x_base]
            if to_drop:
                merged = merged.drop(columns=to_drop)
                rename = {
                    c: c[:-2]
                    for c in merged.columns
                    if c.endswith("_x") and c[:-2] in x_base
                }
                if rename:
                    merged = merged.rename(columns=rename)
        elif len(all_results) == 1:
            merged = all_results[0]
        else:
            merged = pd.DataFrame()

        if merged.empty and not errors:
            logger.warning("No factor results computed")
        elif merged.empty and errors:
            logger.warning("All factors failed: %s", errors[:5])

        pp_status = {}
        if not merged.empty:
            pp_status = self._apply_postprocess(merged, symbols, date)

        # 过滤全空列：避免将 all-NaN 的因子列写入存储层
        if not merged.empty:
            nan_cols = [
                c
                for c in merged.columns
                if c not in ("date", "symbol")
                and not c.startswith("raw_")
                and merged[c].isna().all()
            ]
            if nan_cols:
                merged = merged.drop(columns=nan_cols)
                logger.warning(
                    "Dropped %d all-NaN factor columns: %s",
                    len(nan_cols),
                    nan_cols[:10],
                )

        logger.info(
            "Factor computation complete: %d rows, %d columns, %d errors",
            len(merged),
            len(merged.columns) if not merged.empty else 0,
            len(errors),
        )

        return FactorResult(
            df=merged, errors=errors, warnings=all_warnings, postprocess=pp_status
        )

    def _compute_batch_factors(
        self,
        factor_names: list[str],
        symbols: list[str],
        date: str,
    ) -> pd.DataFrame | None:
        """用 batch_compute 向量化计算因子

        加载所有股票的日线行情，用 groupby + transform 一次算出所有技术因子。
        """
        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            logger.warning("No data source for batch compute")
            return None

        # 加载日线数据（Price1Y 需要 >252 个交易日，用 550 个自然日确保足够）
        cal_days = max(int(self.lookback_days * 1.5), 550)
        start = (pd.Timestamp(date) - pd.Timedelta(days=cal_days)).strftime("%Y-%m-%d")
        try:
            raw = ds.get_stock_daily(
                symbols,
                start_date=start,
                end_date=date,
                adjust=self.adjust,
            )
        except Exception as e:
            logger.error("Failed to load daily data for batch compute: %s", e)
            return None

        if isinstance(raw, dict):
            dfs = [
                v for v in raw.values() if isinstance(v, pd.DataFrame) and not v.empty
            ]
            if not dfs:
                logger.warning(
                    "Batch compute: all symbols returned empty data for %s", date
                )
                return None
            daily = pd.concat(dfs, ignore_index=False)
        elif isinstance(raw, pd.DataFrame) and not raw.empty:
            daily = raw
        else:
            if isinstance(raw, pd.DataFrame) and raw.empty:
                logger.warning(
                    "Batch compute: empty DataFrame returned for %s (no data in range)",
                    date,
                )
            else:
                logger.warning(
                    "Batch compute: unexpected raw data type %s for %s",
                    type(raw).__name__,
                    date,
                )
            return None

        # 去重：源数据中同一 symbol+date+adjust 可能有多条记录
        dedup_cols = [c for c in ["symbol", "date", "adjust"] if c in daily.columns]
        if dedup_cols:
            before = len(daily)
            daily = daily.drop_duplicates(subset=dedup_cols, keep="last")
            if len(daily) < before:
                logger.info(
                    "Deduplicated %d rows (duplicates in %s)",
                    before - len(daily),
                    dedup_cols,
                )

        # 规范化: 确保 date 是列而不是索引
        if isinstance(daily.index, pd.DatetimeIndex):
            if "date" in daily.columns:
                daily = daily.reset_index(drop=True)
            else:
                daily = daily.reset_index()
        for col in [
            "date",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
        ]:
            if col not in daily.columns:
                daily[col] = np.nan

        # 量纲统一: 适配器返回的 volume 单位为"手"(1手=100股)，
        # 商业数据源使用"股"，乘以 VOLUME_SCALE_FACTOR 统一量纲
        from .config import VOLUME_SCALE_FACTOR

        daily["volume"] = daily["volume"] * VOLUME_SCALE_FACTOR

        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

        # 用 batch_compute
        from ..factors.batch_compute import (
            compute_atr,
            compute_atr_norm,
            compute_bias,
            compute_boll,
            compute_breakout_strength,
            compute_candlestick,
            compute_cmf,
            compute_distance_to_high,
            compute_distance_to_low,
            compute_downside_risk,
            compute_efficiency_ratio,
            compute_ema,
            compute_force_index,
            compute_force_index_ma,
            compute_garman_klass_volatility,
            compute_kama_ratio,
            compute_kdj,
            compute_log_return,
            compute_ma,
            compute_ma_multi_align,
            compute_macd,
            compute_max_drawdown,
            compute_momentum,
            compute_momentum_acceleration,
            compute_obv_slope,
            compute_parkinson_volatility,
            compute_percentile,
            compute_price_change,
            compute_price_momentum_strength,
            compute_reversal,
            compute_roc,
            compute_rogers_satchell_volatility,
            compute_rolling_beta,
            compute_rsi,
            compute_sortino_ratio,
            compute_var_95,
            compute_volatility,
            compute_volatility_ext,
            compute_volume_ma_ratio,
            compute_volume_zscore,
            compute_vwap,
            compute_zscore,
        )

        result = _BatchCollector(daily[["date", "symbol"]].copy())

        # ── Pre-compute frequently used groupby objects ──
        grp = daily.groupby("symbol")
        grp_close = grp["close"]
        grp_high = grp["high"]
        grp_low = grp["low"]
        grp_volume = grp["volume"]
        grp_amount = grp["amount"]

        # MA
        ma_windows = [5, 10, 20, 60, 120]
        ma_df = compute_ma(daily, windows=ma_windows)
        for w in ma_windows:
            if f"ma_{w}" in ma_df.columns:
                result[f"ma_{w}"] = ma_df[f"ma_{w}"]

        # EMA
        for w in [5, 10, 12, 20, 26, 120]:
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

        # Bollinger (compute_boll returns all bands as ratios to close)
        boll_df = compute_boll(daily)
        for col in ["boll_up", "boll", "boll_down", "boll_width"]:
            if col in boll_df.columns:
                result[col] = boll_df[col]

        # ATR (existing - Wilder's EMA alpha=1/N, keeps backward compat)
        atr_df = compute_atr(daily, window=14)
        if "atr_14" in atr_df.columns:
            result["atr_14"] = atr_df["atr_14"]
        atr6_df = compute_atr(daily, window=6)
        if "atr_6" in atr6_df.columns:
            result["atr_6"] = atr6_df["atr_6"]

        # ATR raw (Wilder's SMMA: alpha=1/N, matching commercial data source)
        def _atr_raw_transform(df, window):
            h = df["high"]
            low = df["low"]
            c = df["close"]
            prev_c = c.groupby(df["symbol"]).shift(1)
            tr = pd.concat(
                [(h - low).abs(), (h - prev_c).abs(), (low - prev_c).abs()], axis=1
            ).max(axis=1)
            return tr.groupby(df["symbol"]).transform(
                lambda x: x.ewm(
                    alpha=1 / window, adjust=False, min_periods=window
                ).mean()
            )

        for w, name in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
            result[name] = _atr_raw_transform(daily, w)

        # 2. Replace ATR_raw with HFQ-based values (commercial uses hfq prices)
        try:
            raw_hfq = ds.get_stock_daily(
                symbols,
                start_date=start,
                end_date=date,
                adjust="hfq",
            )
            if isinstance(raw_hfq, dict):
                dfs = [
                    v
                    for v in raw_hfq.values()
                    if isinstance(v, pd.DataFrame) and not v.empty
                ]
                hfq_daily = pd.concat(dfs) if dfs else pd.DataFrame()
            elif isinstance(raw_hfq, pd.DataFrame):
                hfq_daily = raw_hfq
            else:
                hfq_daily = pd.DataFrame()

            if not hfq_daily.empty:
                for col in ["date", "symbol", "open", "high", "low", "close"]:
                    if col not in hfq_daily.columns:
                        hfq_daily[col] = np.nan
                hfq_daily = hfq_daily.sort_values(["symbol", "date"]).reset_index(
                    drop=True
                )
                for w, name in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
                    hfq_atr = _atr_raw_transform(hfq_daily, w)
                    hfq_aligned = hfq_atr.reindex(result.index)
                    result[name] = hfq_aligned.where(hfq_aligned.notna(), result[name])
                logger.info("ATR computed on HFQ data (%d rows)", len(hfq_daily))
        except Exception as e:
            logger.warning("HFQ ATR fallback to QFQ: %s", e)

        # ATR norm
        atr_norm_df = compute_atr_norm(daily)
        if "atr_norm" in atr_norm_df.columns:
            result["atr_norm"] = atr_norm_df["atr_norm"]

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

        # Momentum (MOM = close - close.shift(w))
        for w in [5, 10, 20, 60, 120]:
            mom_df = compute_momentum(daily, window=w)
            col_name = f"momentum_{w}"
            if col_name in mom_df.columns:
                result[col_name] = mom_df[col_name]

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

        # ── Volatility / Risk ──
        pk_df = compute_parkinson_volatility(daily, window=20)
        if "parkinson_vol_20" in pk_df.columns:
            result["parkinson_vol_20"] = pk_df["parkinson_vol_20"]
        gk_df = compute_garman_klass_volatility(daily, window=20)
        if "garman_klass_vol_20" in gk_df.columns:
            result["garman_klass_vol_20"] = gk_df["garman_klass_vol_20"]

        # ── Extended ROC / BIAS ──
        from ..factors.batch_compute import compute_bias as _batch_bias
        from ..factors.batch_compute import compute_roc as _batch_roc

        for w in [60, 120]:
            rdf = _batch_roc(daily, window=w)
            if f"roc_{w}" in rdf.columns:
                result[f"roc_{w}"] = rdf[f"roc_{w}"]
        for w in [60]:
            bdf = _batch_bias(daily, window=w)
            if f"bias_{w}" in bdf.columns:
                result[f"bias_{w}"] = bdf[f"bias_{w}"]

        # ── Volume base: prefer turnover_rate (换手率) to match commercial data & FactorRegistry path (volume.py:29) ──
        if "turnover_rate" in daily.columns and daily["turnover_rate"].notna().any():
            _vol_base = daily["turnover_rate"]
        elif "turnover" in daily.columns:
            _vol_base = daily["turnover"] * 100
        elif "outstanding_share" in daily.columns:
            os_safe = daily["outstanding_share"].replace(0, np.nan)
            _vol_base = daily["volume"] / os_safe * 100
        else:
            # fallback: volume(股) is not a valid turnover_rate proxy;
            # only reached when turnover_rate/turnover/outstanding_share all unavailable
            _vol_base = daily["volume"]

        # ── Volume: rolling mean of vol_base (commercial standard VOL5～VOL240)
        for w in [5, 10, 20, 60, 120, 240]:
            result[f"vol_{w}"] = _vol_base.groupby(daily["symbol"]).transform(
                lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
            )

        # ── DAVOL ── VOL_w / VOL120 (volume-based, commercial standard)
        vol_ma_120 = (
            _vol_base.groupby(daily["symbol"])
            .transform(lambda x: x.rolling(120, min_periods=1).mean())
            .replace(0, np.nan)
        )
        for w in [5, 10, 20]:
            result[f"davol_{w}"] = (
                result.get(
                    f"vol_{w}",
                    _vol_base.groupby(daily["symbol"]).transform(
                        lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
                    ),
                )
                / vol_ma_120
            )

        # ── VSTD ── (turnover_rate-based, matching FactorRegistry path)
        for w in [10, 20]:
            result[f"vstd_{w}"] = _vol_base.groupby(daily["symbol"]).transform(
                lambda x, ww=w: x.rolling(ww, min_periods=2).std()
            )

        # ── VROC ── (volume/turnover-based, matching commercial)
        for w in [6, 12]:
            shifted = _vol_base.groupby(daily["symbol"]).transform(
                lambda x, ww=w: x.shift(ww - 1)
            )
            shifted = shifted.replace(0, np.nan)
            result[f"vroc_{w}"] = (_vol_base - shifted) / shifted * 100

        # ── VEMA ── (turnover_rate-based, matching FactorRegistry path)
        for w in [5, 10, 12, 26]:
            result[f"vema_{w}"] = _vol_base.groupby(daily["symbol"]).transform(
                lambda x, ww=w: x.ewm(span=ww, adjust=False).mean()
            )

        # ── VOSC ── (turnover_rate based, matching commercial standard)
        v12 = _vol_base.groupby(daily["symbol"]).transform(
            lambda x: x.ewm(span=12, adjust=False).mean()
        )
        v26 = (
            _vol_base.groupby(daily["symbol"])
            .transform(lambda x: x.ewm(span=26, adjust=False).mean())
            .replace(0, np.nan)
        )
        result["vosc"] = (v12 - v26) / v26 * 100

        # ── TVMA / TVSTD ──
        for w in [6, 20]:
            result[f"tvma_{w}"] = daily.groupby("symbol")["amount"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
            )
            result[f"tvstd_{w}"] = daily.groupby("symbol")["amount"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=2).std()
            )

        # ── Money Flow ── (rolling SUM of amount, commercial standard)
        result["money_flow_20"] = daily.groupby("symbol")["amount"].transform(
            lambda x: x.rolling(20, min_periods=1).sum()
        )

        # ── CCI ──
        from ..factors.batch_compute import compute_cci as _batch_cci

        tp = (daily["high"] + daily["low"] + daily["close"]) / 3
        daily["_tp"] = tp
        for w in [5, 10, 15, 20, 88]:
            cci_df = _batch_cci(daily, window=w)
            if cci_df is not None and not cci_df.empty:
                target_col = f"cci_{w}"
                if target_col in cci_df.columns:
                    result[target_col] = cci_df[target_col]
                else:
                    result[target_col] = cci_df.iloc[:, 0]

        # ── Williams %R (14) ──
        grp = daily.groupby("symbol")
        hh = grp["high"].transform(lambda x: x.rolling(14, min_periods=14).max())
        ll = grp["low"].transform(lambda x: x.rolling(14, min_periods=14).min())
        result["willr_14"] = (hh - daily["close"]) / (hh - ll).replace(0, np.nan) * -100

        # ── MFI (Money Flow Index, 14) ──
        tp = (daily["high"] + daily["low"] + daily["close"]) / 3
        mf = tp * daily["volume"]
        tp_diff = tp.groupby(daily["symbol"]).diff()
        pmf = (
            mf.where(tp_diff > 0, 0)
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(14, min_periods=14).sum())
        )
        nmf = (
            mf.where(tp_diff < 0, 0)
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(14, min_periods=14).sum())
        )
        result["mfi_14"] = 100 - (100 / (1 + pmf / nmf.replace(0, np.nan)))

        # ── AR / BR / ARBR ──
        ho_sum = (
            (daily["high"] - daily["open"])
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(26, min_periods=1).sum())
        )
        ol_sum = (
            (daily["open"] - daily["low"])
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(26, min_periods=1).sum())
            .replace(0, np.nan)
        )
        result["ar"] = ho_sum / ol_sum * 100

        prev_close = daily.groupby("symbol")["close"].shift(1)
        hc = daily["high"] - prev_close
        lc = prev_close - daily["low"]
        br_num = hc.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(26, min_periods=1).sum()
        )
        br_den = (
            lc.groupby(daily["symbol"])
            .transform(lambda x: x.rolling(26, min_periods=1).sum())
            .replace(0, np.nan)
        )
        result["br"] = br_num / br_den * 100
        result["arbr"] = result["ar"] - result["br"]

        # ── PSY ──
        result["psy"] = daily.groupby("symbol")["close"].transform(
            lambda x: x.diff().gt(0).rolling(12, min_periods=1).sum() / 12 * 100
        )

        # ── VR ──
        daily["_vr_up"] = daily["volume"].where(daily["close"].diff() > 0, 0)
        daily["_vr_down"] = daily["volume"].where(daily["close"].diff() < 0, 0)
        vup = daily.groupby("symbol")["_vr_up"].transform(
            lambda x: x.rolling(26, min_periods=1).sum()
        )
        vdn = daily.groupby("symbol")["_vr_down"].transform(
            lambda x: x.rolling(26, min_periods=1).sum()
        )
        result["vr"] = vup / vdn.replace(0, np.nan) * 100
        del daily["_vr_up"], daily["_vr_down"]

        # ── WVAD / MAWVAD ── SUM((C-O)/(H-L)*v, 6) rolling
        cr = (daily["close"] - daily["open"]) / daily["high"].sub(daily["low"]).replace(
            0, np.nan
        )
        wvad = (
            (cr * daily["volume"])
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(6, min_periods=1).sum())
        )
        result["wvad"] = wvad
        result["mawvad"] = wvad.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(6, min_periods=1).mean()
        )

        # ── VDIFF / VDEA / VMACD ──
        vema12 = (
            result["vema_12"].copy()
            if "vema_12" in result.columns
            else pd.Series(np.nan, index=result.index)
        )
        vema26 = (
            result["vema_26"].copy()
            if "vema_26" in result.columns
            else pd.Series(np.nan, index=result.index)
        )
        vdiff = vema12 - vema26
        result["vdiff"] = vdiff.values
        result["vdea"] = (
            vdiff.groupby(daily["symbol"])
            .transform(lambda x: x.ewm(span=9, adjust=False).mean())
            .values
        )
        result["vmacd"] = (vdiff - result["vdea"].values).values

        # ── Amount Ratio / Volume Ratio ──
        result["amount_ratio"] = daily["amount"] / daily.groupby("symbol")[
            "amount"
        ].transform(lambda x: x.rolling(5, min_periods=1).mean()).replace(0, np.nan)
        result["vol_ratio"] = daily["volume"] / daily.groupby("symbol")[
            "volume"
        ].transform(lambda x: x.rolling(5, min_periods=1).mean()).replace(0, np.nan)

        # ── Bear/Bull Power (ratio to close, matching commercial) ──
        ema13 = daily.groupby("symbol")["close"].transform(
            lambda x: x.ewm(span=13, adjust=False).mean()
        )
        result["bull_power_raw"] = daily["high"] - ema13
        result["bear_power_raw"] = daily["low"] - ema13
        result["bull_power"] = (daily["high"] - ema13) / daily["close"]
        result["bear_power"] = (daily["low"] - ema13) / daily["close"]

        # ── CR20 / BBIC ──
        prev_mid = (
            daily.groupby("symbol")["high"].transform(lambda x: x.shift(1))
            + daily.groupby("symbol")["low"].transform(lambda x: x.shift(1))
        ) / 2
        rise = (daily["high"] - prev_mid).clip(lower=0)
        fall = (prev_mid - daily["low"]).clip(lower=0)
        rise_sum = rise.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(20).sum()
        )
        fall_sum = (
            fall.groupby(daily["symbol"])
            .transform(lambda x: x.rolling(20).sum())
            .replace(0, np.nan)
        )
        result["cr_20"] = rise_sum / fall_sum * 100
        # BBIC = BBI/close = (MA3+MA6+MA12+MA24)/4/close (commercial standard)
        ma3 = daily.groupby("symbol")["close"].transform(
            lambda x: x.rolling(3, min_periods=3).mean()
        )
        ma6 = daily.groupby("symbol")["close"].transform(
            lambda x: x.rolling(6, min_periods=6).mean()
        )
        ma12 = daily.groupby("symbol")["close"].transform(
            lambda x: x.rolling(12, min_periods=12).mean()
        )
        ma24 = daily.groupby("symbol")["close"].transform(
            lambda x: x.rolling(24, min_periods=24).mean()
        )
        bbi = (ma3 + ma6 + ma12 + ma24) / 4
        result["bbic"] = bbi / daily["close"]

        # ── PLRC ── (normalized linear regression slope: polyfit(t,close/mean(close),N).slope)
        for w in [6, 12, 24]:

            def _plrc_norm(col, ww=w):
                def _norm_slope(x):
                    if len(x) < ww:
                        return np.nan
                    mean_x = np.mean(x)
                    if np.abs(mean_x) < 1e-10:
                        return np.nan
                    y = x / mean_x
                    return np.polyfit(np.arange(len(y)), y, 1)[0]

                return col.rolling(ww, min_periods=ww).apply(_norm_slope, raw=True)

            result[f"plrc_{w}"] = daily.groupby("symbol")["close"].transform(_plrc_norm)

        # ── TRIX ──
        for w in [5, 10, 15, 20]:

            def _trix_transform(col, ww=w):
                e1 = col.ewm(span=ww, adjust=False).mean()
                e2 = e1.ewm(span=ww, adjust=False).mean()
                e3 = e2.ewm(span=ww, adjust=False).mean()
                return (e3 - e3.shift(1)) / e3.shift(1) * 100

            result[f"trix_{w}"] = daily.groupby("symbol")["close"].transform(
                _trix_transform
            )

        # ── Price 1M / 3M / 1Y ──
        # Price1M = C/SMA(C,21)-1, Price3M = C/SMA(C,63)-1, Price1Y = C/SMA(C,250)-1
        for d, name in [(21, "price_1m"), (63, "price_3m")]:
            sma = daily.groupby("symbol")["close"].transform(
                lambda x, dd=d: x.rolling(dd, min_periods=dd).mean()
            )
            result[name] = daily["close"] / sma - 1
        sma_250 = daily.groupby("symbol")["close"].transform(
            lambda x: x.rolling(250, min_periods=250).mean()
        )
        result["price_1y"] = daily["close"] / sma_250 - 1

        # ── Single Day VPT (single-day, matching commercial) ──
        grp_vpt = daily.groupby("symbol")
        _pc = grp_vpt["close"].transform(lambda x: x.pct_change().fillna(0))
        _vpt_single = _pc * daily["volume"]
        result["single_day_vpt"] = _vpt_single
        result["single_day_vpt_6"] = _vpt_single.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(6, min_periods=1).mean()
        )
        result["single_day_vpt_12"] = _vpt_single.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(12, min_periods=1).mean()
        )

        # ── Rank 1M ── 1 - pct_rank(ret_21), cross-sectional percentile rank
        ret_21 = daily.groupby("symbol")["close"].transform(
            lambda x: x / x.shift(21) - 1
        )
        result["rank_1m"] = 1.0 - ret_21.groupby(daily["date"]).transform(
            lambda x: x.rank(pct=True, na_option="bottom")
        )

        # ── EMAC ── EMA / close (commercial standard: ratio of EMA to current price)
        for w in [5, 10, 12, 20, 26, 60, 120]:
            ema_val = daily.groupby("symbol")["close"].transform(
                lambda x, ww=w: x.ewm(span=ww, adjust=False).mean()
            )
            result[f"emac_{w}"] = ema_val / daily["close"]

        # ── MACDC ── (MACD histogram / close, commercial standard)
        ema12 = daily.groupby("symbol")["close"].transform(
            lambda x: x.ewm(span=12, adjust=False).mean()
        )
        ema26 = daily.groupby("symbol")["close"].transform(
            lambda x: x.ewm(span=26, adjust=False).mean()
        )
        dif = ema12 - ema26
        dea = dif.groupby(daily["symbol"]).transform(
            lambda x: x.ewm(span=9, adjust=False).mean()
        )
        result["macdc"] = (dif - dea) * 2 / daily["close"].replace(0, np.nan)

        # ── Mass Index ── SUM(EMA(HL,9)/EMA(EMA(HL,9),9), 25)
        hl = daily["high"] - daily["low"]
        hl_grp = hl.groupby(daily["symbol"])
        ema1 = hl_grp.transform(lambda x: x.ewm(span=9, adjust=False).mean())
        ema2 = (
            ema1.groupby(daily["symbol"])
            .transform(lambda x: x.ewm(span=9, adjust=False).mean())
            .replace(0, np.nan)
        )
        result["mass"] = (
            (ema1 / ema2)
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(25, min_periods=1).sum())
        )

        # ── Statistics (Sharpe, Variance, Skewness, Kurtosis) ──
        _ret = daily.groupby("symbol")["close"].transform(lambda x: x.pct_change())
        _rf_daily = 0.03 / 252
        for w in [20, 60, 120]:
            grp_w = _ret.groupby(daily["symbol"])
            result[f"sharpe_ratio_{w}"] = grp_w.transform(
                lambda x, ww=w: (
                    (x.rolling(ww, min_periods=2).mean() - _rf_daily)
                    / x.rolling(ww, min_periods=2).std().replace(0, np.nan)
                )
                * np.sqrt(252)
            )
            result[f"variance_{w}"] = grp_w.transform(
                lambda x, ww=w: x.rolling(ww, min_periods=2).var() * 252
            )
            result[f"skewness_{w}"] = grp_w.transform(
                lambda x, ww=w: x.rolling(ww, min_periods=5).skew()
            )
            result[f"kurtosis_{w}"] = grp_w.transform(
                lambda x, ww=w: x.rolling(ww, min_periods=5).kurt()
            )

        # ── Momentum (Barra: lag=21, halflife=126) ──
        _log_ret = daily.groupby("symbol")["close"].transform(
            lambda x: np.log(x / x.shift(1))
        )
        _lagged_ret = _log_ret.groupby(daily["symbol"]).transform(lambda x: x.shift(21))
        result["momentum"] = _lagged_ret.groupby(daily["symbol"]).transform(
            lambda x: x.ewm(halflife=126).mean()
        )

        # ── Cumulative Range ── mean((H-L)/prev_close, 120)
        prev_close = (
            daily.groupby("symbol")["close"]
            .transform(lambda x: x.shift(1))
            .replace(0, np.nan)
        )
        daily_range = (daily["high"] - daily["low"]) / prev_close
        result["cumulative_range"] = daily_range.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(120, min_periods=1).mean()
        )

        # ── Historical Sigma ──
        def _hist_sigma_transform(col):
            ret = col.pct_change()
            return ret.rolling(252, min_periods=2).std() * np.sqrt(252)

        result["historical_sigma"] = daily.groupby("symbol")["close"].transform(
            _hist_sigma_transform
        )

        # ── Fifty-two week close rank ──

        # ── Aroon ──
        try:
            from ..factors.batch_compute import compute_aroon

            aroon_df = compute_aroon(daily, window=25)
            if aroon_df is not None and not aroon_df.empty:
                for col in aroon_df.columns:
                    if col not in result:
                        result[col] = aroon_df[col]
            # aroon_down alias (same as aroon_down_25)
            if "aroon_down_25" in result and "aroon_down" not in result:
                result["aroon_down"] = result["aroon_down_25"]
        except ImportError:
            pass

        # ── RSRS Z-Score / Slope (rolling beta high~low) ──
        try:
            beta_df = compute_rolling_beta(daily, window=18)
            if "zscore_slope" in beta_df.columns:
                result["zscore_slope"] = beta_df["zscore_slope"]
        except Exception:
            pass
        try:
            zscore_df = compute_zscore(daily, window=18)
            if "zscore" in zscore_df.columns:
                result["zscore"] = zscore_df["zscore"]
        except Exception:
            pass

        # ── Rogers-Satchell Volatility ──
        rs_df = compute_rogers_satchell_volatility(daily, window=20)
        if "rogers_satchell_vol" in rs_df.columns:
            result["rogers_satchell_vol"] = rs_df["rogers_satchell_vol"]

        # ── Downside Risk ──
        dr_df = compute_downside_risk(daily, window=20)
        if "downside_risk" in dr_df.columns:
            result["downside_risk"] = dr_df["downside_risk"]

        # ── VaR 95 ──
        var_df = compute_var_95(daily, window=20)
        if "var_95_20" in var_df.columns:
            result["var_95_20"] = var_df["var_95_20"]

        # ── Extended Volatility (120, 250) ──
        for w in [120, 250]:
            vol_ext_df = compute_volatility_ext(daily, window=w)
            if f"volatility_{w}" in vol_ext_df.columns:
                result[f"volatility_{w}"] = vol_ext_df[f"volatility_{w}"]

        # ── Candlestick ──
        cs_df = compute_candlestick(daily)
        for col in [
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_location_value",
            "high_low_ratio",
            "close_open_ratio",
        ]:
            if col in cs_df.columns:
                result[col] = cs_df[col]

        # ── Price Position ──
        for w in [20, 60]:
            pctl_df = compute_percentile(daily, window=w)
            if f"percentile_{w}" in pctl_df.columns:
                result[f"percentile_{w}"] = pctl_df[f"percentile_{w}"]
        dth_df = compute_distance_to_high(daily, window=20)
        if "distance_to_high_20" in dth_df.columns:
            result["distance_to_high_20"] = dth_df["distance_to_high_20"]
        dtl_df = compute_distance_to_low(daily, window=20)
        if "distance_to_low_20" in dtl_df.columns:
            result["distance_to_low_20"] = dtl_df["distance_to_low_20"]
        brk_df = compute_breakout_strength(daily, window=20)
        if "breakout_strength_20" in brk_df.columns:
            result["breakout_strength_20"] = brk_df["breakout_strength_20"]
        mdd_df = compute_max_drawdown(daily, window=20)
        if "max_drawdown_20" in mdd_df.columns:
            result["max_drawdown_20"] = mdd_df["max_drawdown_20"]

        # ── Volume / Money Flow ──
        vz_df = compute_volume_zscore(daily, window=20)
        if "volume_zscore_20" in vz_df.columns:
            result["volume_zscore_20"] = vz_df["volume_zscore_20"]
        vmr_df = compute_volume_ma_ratio(daily, window=20)
        if "volume_ma_ratio" in vmr_df.columns:
            result["volume_ma_ratio"] = vmr_df["volume_ma_ratio"]
        cmf_df = compute_cmf(daily, window=20)
        if "cmf_20" in cmf_df.columns:
            result["cmf_20"] = cmf_df["cmf_20"]
        fi_df = compute_force_index(daily)
        if "force_index" in fi_df.columns:
            result["force_index"] = fi_df["force_index"]
        fi_ma_df = compute_force_index_ma(daily)
        if "force_index_ma" in fi_ma_df.columns:
            result["force_index_ma"] = fi_ma_df["force_index_ma"]

        # ── VWAP / VWMA / OBV Slope ──
        vwap_df = compute_vwap(daily, window=20)
        if "vwap_20" in vwap_df.columns:
            result["vwap"] = vwap_df["vwap_20"]
            result["vwma_20"] = vwap_df["vwap_20"]
            result["price_vwma_ratio"] = daily["close"] / vwap_df["vwap_20"].replace(
                0, np.nan
            )
        obv_df = compute_obv_slope(daily)
        if "obv_slope" in obv_df.columns:
            result["obv_slope"] = obv_df["obv_slope"]

        # ── Log Returns / Price Change ──
        for w in [1, 5]:
            lr_df = compute_log_return(daily, window=w)
            if f"log_return_{w}" in lr_df.columns:
                result[f"log_return_{w}"] = lr_df[f"log_return_{w}"]
            pc_df = compute_price_change(daily, window=w)
            if f"price_change_{w}" in pc_df.columns:
                result[f"price_change_{w}"] = pc_df[f"price_change_{w}"]

        # ── Reversal / Momentum Acceleration / Price Momentum Strength ──
        rev_df = compute_reversal(daily, window=10)
        if "reversal_10" in rev_df.columns:
            result["reversal_10"] = rev_df["reversal_10"]
        ma_df = compute_momentum_acceleration(daily)
        if "momentum_acceleration" in ma_df.columns:
            result["momentum_acceleration"] = ma_df["momentum_acceleration"]
        pms_df = compute_price_momentum_strength(daily, window=20)
        if "price_momentum_strength" in pms_df.columns:
            result["price_momentum_strength"] = pms_df["price_momentum_strength"]

        # ── Efficiency / KAMA / MA Multi-Align ──
        er_df = compute_efficiency_ratio(daily, window=20)
        if "efficiency_ratio_20" in er_df.columns:
            result["efficiency_ratio_20"] = er_df["efficiency_ratio_20"]
        kr_df = compute_kama_ratio(daily, window=20)
        if "kama_ratio_20" in kr_df.columns:
            result["kama_ratio_20"] = kr_df["kama_ratio_20"]
        mma_df = compute_ma_multi_align(daily)
        if "ma_multi_align" in mma_df.columns:
            result["ma_multi_align"] = mma_df["ma_multi_align"]

        # ── Sortino Ratio ──
        for w in [20, 60, 120]:
            sr_df = compute_sortino_ratio(daily, window=w)
            if f"sortino_ratio_{w}" in sr_df.columns:
                result[f"sortino_ratio_{w}"] = sr_df[f"sortino_ratio_{w}"]

        # ── Extended Volume / Turnover factors ──
        result["vstd_6"] = daily.groupby("symbol")["volume"].transform(
            lambda x: x.rolling(6, min_periods=2).std()
        )
        roc10_df = compute_roc(daily, window=10)
        if "roc_10" in roc10_df.columns:
            result["roc_10"] = roc10_df["roc_10"]
        for w in [6, 12, 24]:
            bias_df = compute_bias(daily, window=w)
            if f"bias_{w}" in bias_df.columns:
                result[f"bias_{w}"] = bias_df[f"bias_{w}"]

        # ── Fifty-two week close rank (percentile rank, inverted) ──
        result["fifty_two_week_close_rank"] = 1 - daily.groupby("symbol")[
            "close"
        ].transform(lambda x: x.rolling(252, min_periods=1).rank(pct=True))
        result["volume_1m"] = daily.groupby("symbol")["volume"].transform(
            lambda x: x.rolling(21, min_periods=1).sum()
        )

        # ── Turnover-based averages ──
        # _tr chain: turnover_rate(%) → turnover(decimal→%) → volume/outstanding_share(%) → volume(股)
        if "turnover_rate" in daily.columns and daily["turnover_rate"].notna().any():
            daily["_tr"] = daily["turnover_rate"]
        elif "turnover" in daily.columns:
            daily["_tr"] = daily["turnover"] * 100
        elif "outstanding_share" in daily.columns:
            os_safe = daily["outstanding_share"].replace(0, np.nan)
            daily["_tr"] = daily["volume"] / os_safe * 100
        else:
            # fallback: volume(股) is not a valid turnover_rate proxy;
            # only reached when turnover_rate/turnover/outstanding_share all unavailable
            daily["_tr"] = daily["volume"]
        for w, name in [
            (20, "average_turnover_20d"),
            (60, "average_turnover_60d"),
            (120, "average_turnover_120d"),
        ]:
            result[name] = daily.groupby("symbol")["_tr"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
            )
        result["turnover_volatility"] = daily.groupby("symbol")["_tr"].transform(
            lambda x: x.rolling(20, min_periods=2).std()
        )
        result["average_share_turnover_annual"] = daily.groupby("symbol")[
            "_tr"
        ].transform(lambda x: x.rolling(252, min_periods=1).mean())
        result["share_turnover_monthly"] = daily.groupby("symbol")["_tr"].transform(
            lambda x: x.rolling(21, min_periods=1).mean()
        )
        result["average_share_turnover_quarterly"] = daily.groupby("symbol")[
            "_tr"
        ].transform(lambda x: x.rolling(60, min_periods=1).mean())

        # ── MAC ratio: MA/close (commercial standard) ──
        for w in [5, 10, 20, 60, 120]:
            ma_val = daily.groupby("symbol")["close"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()
            )
            result[f"MAC{w}"] = ma_val / daily["close"]

        # ── GS Quant factors (fast vectorized, avoid rolling.apply) ──
        _ret_grp = daily.groupby("symbol")["close"].transform(
            lambda x: x.pct_change().fillna(0)
        )
        for _w, _nm in [
            (20, "gs_volatility"),
            (20, "gs_rolling_volatility"),
            (60, "gs_rolling_sharpe"),
            (60, "gs_rolling_sortino"),
            (20, "gs_downside_deviation"),
        ]:
            _std = _ret_grp.groupby(daily["symbol"]).transform(
                lambda x, ww=_w: x.rolling(ww, min_periods=2).std()
            )
            if "sharpe" in _nm:
                _mn = _ret_grp.groupby(daily["symbol"]).transform(
                    lambda x, ww=_w: x.rolling(ww, min_periods=ww).mean()
                )
                result[_nm] = (
                    (_mn - 0.03 / 252) / _std.replace(0, np.nan) * np.sqrt(252)
                )
            elif "sortino" in _nm:
                _dn_ret = _ret_grp.clip(upper=0)
                _dn_std = (_dn_ret**2).groupby(daily["symbol"]).transform(
                    lambda x, ww=_w: x.rolling(ww, min_periods=2).mean()
                ) ** 0.5
                _mn = _ret_grp.groupby(daily["symbol"]).transform(
                    lambda x, ww=_w: x.rolling(ww, min_periods=ww).mean()
                )
                result[_nm] = (
                    (_mn - 0.03 / 252) / _dn_std.replace(0, np.nan) * np.sqrt(252)
                )
            elif "downside" in _nm:
                result[_nm] = (_ret_grp.clip(upper=0) ** 2).groupby(
                    daily["symbol"]
                ).transform(lambda x, ww=_w: x.rolling(ww, min_periods=2).mean()) ** 0.5
            else:
                result[_nm] = _std * np.sqrt(252)
        result["gs_rolling_returns"] = _ret_grp.groupby(daily["symbol"]).transform(
            lambda x: x.rolling(20, min_periods=5).mean()
        )
        _close_grp = daily.set_index("date").groupby("symbol")["close"]
        result["gs_max_drawdown"] = daily.groupby("symbol")["close"].transform(
            lambda x: (x / x.expanding().max() - 1).rolling(252, min_periods=20).min()
        )
        result["gs_cumulative_returns"] = daily.groupby("symbol")["close"].transform(
            lambda x: x / x.shift(20) - 1
        )
        result["gs_cagr"] = daily.groupby("symbol")["close"].transform(
            lambda x: (x / x.shift(252)) - 1
        )
        result["gs_drawdown_series"] = daily.groupby("symbol")["close"].transform(
            lambda x: x / x.cummax() - 1
        )

        # ── OHLCV raw fields (from daily data, for commercial CSV alignment) ──
        for col in ["close", "open", "high", "low", "volume", "amount"]:
            result[col] = daily[col].reindex(result.index).values

        # ── Alias mapping: our names → commercial column names ──
        _ALIAS_MAP = {
            "vol_5": "VOL5",
            "vol_10": "VOL10",
            "vol_20": "VOL20",
            "vol_60": "VOL60",
            "vol_120": "VOL120",
            "vol_240": "VOL240",
            "davol_5": "DAVOL5",
            "davol_10": "DAVOL10",
            "davol_20": "DAVOL20",
            "vroc_6": "VROC6",
            "vroc_12": "VROC12",
            "vema_5": "VEMA5",
            "vema_10": "VEMA10",
            "vema_12": "VEMA12",
            "vema_26": "VEMA26",
            "vosc": "VOSC",
            "tvma_6": "TVMA6",
            "tvma_20": "TVMA20",
            "tvstd_6": "TVSTD6",
            "tvstd_20": "TVSTD20",
            "trix_5": "TRIX5",
            "trix_10": "TRIX10",
            "trix_15": "TRIX15",
            "trix_20": "TRIX20",
            "mass": "MASS",
            "psy": "PSY",
            "vr": "VR",
            "rank_1m": "Rank1M",
            "price_1m": "Price1M",
            "price_3m": "Price3M",
            "price_1y": "Price1Y",
            "variance_20": "Variance20",
            "variance_60": "Variance60",
            "variance_120": "Variance120",
            "skewness_20": "Skewness20",
            "skewness_60": "Skewness60",
            "skewness_120": "Skewness120",
            "kurtosis_20": "Kurtosis20",
            "kurtosis_60": "Kurtosis60",
            "kurtosis_120": "Kurtosis120",
            "sharpe_ratio_20": "sharpe_ratio_20",
            "sharpe_ratio_60": "sharpe_ratio_60",
            "sharpe_ratio_120": "sharpe_ratio_120",
            "bear_power": "bear_power",
            "bull_power": "bull_power",
            "boll_up_ratio": "boll_up_ratio",
            "boll_down_ratio": "boll_down_ratio",
            "bbic": "BBIC",
            "macdc": "MACDC",
            "emac_10": "EMAC10",
            "emac_12": "EMAC12",
            "emac_20": "EMAC20",
            "emac_26": "EMAC26",
            "emac_60": "EMAC60",
            "emac_120": "EMAC120",
            "circulating_market_cap": "circulating_market_cap",
            "market_cap": "market_cap",
            "natural_log_of_market_cap": "natural_log_of_market_cap",
            "cube_of_size": "cube_of_size",
            "fifty_two_week_close_rank": "fifty_two_week_close_rank",
            "money_flow_20": "money_flow_20",
            "average_share_turnover_annual": "average_share_turnover_annual",
            "share_turnover_monthly": "share_turnover_monthly",
            "single_day_vpt": "single_day_VPT",
            "single_day_vpt_6": "single_day_VPT_6",
            "single_day_vpt_12": "single_day_VPT_12",
            "volume_1m": "Volume1M",
            "aroon_up_25": "arron_up_25",
            "aroon_down_25": "arron_down_25",
            "boll_up": "boll_up",
            "boll_down": "boll_down",
            "bias_5": "BIAS5",
            "bias_10": "BIAS10",
            "bias_20": "BIAS20",
            "bias_60": "BIAS60",
            "roc_6": "ROC6",
            "roc_12": "ROC12",
            "roc_20": "ROC20",
            "roc_60": "ROC60",
            "roc_120": "ROC120",
            "momentum_5": "MOM5",
            "momentum_10": "MOM10",
            "momentum_20": "MOM20",
            "momentum_60": "MOM60",
            "momentum_120": "MOM120",
            "cci_5": "CCI5",
            "cci_10": "CCI10",
            "cci_15": "CCI15",
            "cci_20": "CCI20",
            "cci_88": "CCI88",
            "ar": "AR",
            "br": "BR",
            "arbr": "ARBR",
            "cr_20": "CR20",
            "plrc_6": "PLRC6",
            "plrc_12": "PLRC12",
            "plrc_24": "PLRC24",
            "mawvad": "MAWVAD",
            "vdea": "VDEA",
            "vdiff": "VDIFF",
            "vmacd": "VMACD",
            "wvad": "WVAD",
            "ATR14_raw": "ATR14",
            "ATR6_raw": "ATR6",
            "atr_14": "ATR14",
            "atr_6": "ATR6",
            "atr_norm": "atr_norm",
            "vol_ratio": "vol_ratio",
            "amount_ratio": "amount_ratio",
            "efficiency_ratio_20": "efficiency_ratio_20",
            "kama_ratio_20": "kama_ratio_20",
            "ma_multi_align": "ma_multi_align",
            "vwma_20": "vwma_20",
            "price_vwma_ratio": "price_vwma_ratio",
            "obv_slope": "obv_slope",
            "vwap": "vwap",
            "rogers_satchell_vol": "rogers_satchell_vol",
            "downside_risk": "downside_risk",
            "var_95_20": "var_95_20",
            "body_ratio": "body_ratio",
            "upper_shadow_ratio": "upper_shadow_ratio",
            "lower_shadow_ratio": "lower_shadow_ratio",
            "close_location_value": "close_location_value",
            "high_low_ratio": "high_low_ratio",
            "close_open_ratio": "close_open_ratio",
            "percentile_20": "percentile_20",
            "percentile_60": "percentile_60",
            "distance_to_high_20": "distance_to_high_20",
            "distance_to_low_20": "distance_to_low_20",
            "breakout_strength_20": "breakout_strength_20",
            "max_drawdown_20": "max_drawdown_20",
            "volume_zscore_20": "volume_zscore_20",
            "volume_ma_ratio": "volume_ma_ratio",
            "cmf_20": "cmf_20",
            "force_index": "force_index",
            "force_index_ma": "force_index_ma",
            "log_return_1": "log_return_1",
            "log_return_5": "log_return_5",
            "price_change_1": "price_change_1",
            "price_change_5": "price_change_5",
            "reversal_10": "reversal_10",
            "momentum_acceleration": "momentum_acceleration",
            "price_momentum_strength": "price_momentum_strength",
            "sortino_ratio_20": "sortino_ratio_20",
            "sortino_ratio_60": "sortino_ratio_60",
            "sortino_ratio_120": "sortino_ratio_120",
            "volatility_120": "volatility_120",
            "volatility_250": "volatility_250",
            "vstd_6": "VSTD6",
            "vstd_10": "VSTD10",
            "vstd_20": "VSTD20",
            "roc_10": "ROC10",
            "bias_6": "BIAS6",
            "bias_12": "BIAS12",
            "bias_24": "BIAS24",
            "average_turnover_20d": "average_turnover_20d",
            "average_turnover_60d": "average_turnover_60d",
            "average_turnover_120d": "average_turnover_120d",
            "turnover_volatility": "turnover_volatility",
            "emac_5": "EMA5",
            "ema_120": "EMA120",
            "ema_5": "a_ema_5",
            "willr_14": "WILLR14",
            "mfi_14": "MFI14",
            "price_no_fq": "price_no_fq",
        }

        # 1) 把 _BatchCollector 里收集的所有列一次性 concat 成 DataFrame
        result = result.build()

        # 2) 别名映射也批量 concat，避免逐列插入碎片化
        _alias_updates = {}
        for our_name, comm_name in _ALIAS_MAP.items():
            if our_name == comm_name:
                continue
            if our_name in result.columns:
                if comm_name not in result.columns:
                    _alias_updates[comm_name] = result[our_name]
                else:
                    _alias_updates[comm_name] = result[comm_name].fillna(
                        result[our_name]
                    )
        if _alias_updates:
            result = pd.concat(
                [result, pd.DataFrame(_alias_updates, index=result.index)],
                axis=1,
            )

        # 3) 强制覆盖：确保 batch compute 版本优先于 FactorRegistry 版本
        #    商业桥接 (commercial_bridge.py) 可能注册了冲突的 IndicatorFactor/
        #    ExpressionFactor，这些单窗口值会错误地覆盖 batch 的多窗口计算
        _FORCE_OVERWRITE = {
            "vstd_10": "VSTD10",
            "vstd_20": "VSTD20",
            "skewness_20": "Skewness20",
            "skewness_60": "Skewness60",
            "skewness_120": "Skewness120",
            "kurtosis_20": "Kurtosis20",
            "kurtosis_60": "Kurtosis60",
            "kurtosis_120": "Kurtosis120",
            "sharpe_ratio_20": "sharpe_ratio_20",
            "sharpe_ratio_60": "sharpe_ratio_60",
            "sharpe_ratio_120": "sharpe_ratio_120",
            "cci_10": "CCI10",
            "cci_15": "CCI15",
            "cci_20": "CCI20",
            "cci_88": "CCI88",
            "momentum_5": "MOM5",
            "momentum_10": "MOM10",
            "momentum_20": "MOM20",
            "momentum_60": "MOM60",
            "momentum_120": "MOM120",
            "ema_120": "EMA120",
            "willr_14": "WILLR14",
            "mfi_14": "MFI14",
            "cci_5": "CCI5",
            "trix_15": "TRIX15",
            "trix_20": "TRIX20",
        }
        for src, dst in _FORCE_OVERWRITE.items():
            if src in result.columns:
                result[dst] = result[src]
            elif src.lower() in result.columns:
                result[dst] = result[src.lower()]

        # Direct aliases: one-to-many mappings (volatility_20 -> historical_sigma, daily_standard_deviation)
        if "volatility_20" in result.columns:
            for _alias in ("historical_sigma", "daily_standard_deviation"):
                if _alias not in result.columns:
                    result[_alias] = result["volatility_20"]

        # 只保留目标日期（当天/最接近前一天）的数据
        result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
        result = result[result["date"] <= date]
        if not result.empty:
            actual_date_map = result.groupby("symbol")["date"].max()
            result = (
                result.sort_values(["symbol", "date"])
                .groupby("symbol")
                .tail(1)
                .reset_index(drop=True)
            )
            stale = result["symbol"].isin(
                actual_date_map[actual_date_map != date].index
            )
            if stale.any():
                stale_pct = stale.mean()
                stale_list = result.loc[stale, "symbol"].tolist()
                logger.warning(
                    "Batch compute: %d/%d (%.1f%%) symbols fell back to prior date (target=%s): %s...",
                    stale.sum(),
                    len(result),
                    stale_pct * 100,
                    date,
                    stale_list[:3],
                )
            result["date"] = date

        # 补齐缺失的因子列（batch 内部没算出但 caller 要求的，设为 NaN）
        missing = [name for name in factor_names if name not in result.columns]
        if missing:
            missing_df = pd.DataFrame(
                dict.fromkeys(missing, np.nan),
                index=result.index,
            )
            result = pd.concat([result, missing_df], axis=1)

        logger.info(
            "Batch computed %d factors for %d symbols on %s",
            len([c for c in result.columns if c not in ("date", "symbol")]),
            len(result),
            date,
        )
        return result

    def _merge_results(
        self, results: dict, date: str, symbols: list[str]
    ) -> pd.DataFrame:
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

            last_row = df.apply(
                lambda col: col.dropna().iloc[-1] if col.notna().any() else np.nan
            )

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

    def _compute_expr_on_batch(
        self,
        expr_names: list[str],
        batch_df: pd.DataFrame,
        date: str,
        symbols: list[str],
    ) -> tuple[pd.DataFrame, set[str]]:
        """在批处理结果 df 上直接求值简单表达式因子。

        简单表达式（纯列引用/算术）直接求值，返回 (result_df, deferred_set)。
        含滚动函数的表达式放入 deferred_set，由调用方走 individual 路径。
        """
        from analysis_v2.factors import FactorRegistry as _FR
        from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS

        _ROLLING_FUNCS = {k.lower() for k in EXPRESSION_FUNCS}
        _BUILTINS = {
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "np",
            "abs",
            "int",
            "float",
            "min",
            "max",
            "len",
            "range",
            "sum",
            "round",
            "any",
            "all",
            "pow",
            "str",
            "list",
            "bool",
            "tuple",
        }
        results = {}
        deferred: set[str] = set()

        for name in expr_names:
            f = _FR.get(name)
            expr = f.expression.strip()
            tokens = re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)\b", expr)
            has_func = any(
                t.lower() in _ROLLING_FUNCS
                for t in tokens
                if t.lower() not in _BUILTINS
            )
            if has_func:
                deferred.add(name)
                continue

            try:
                result_series = f._evaluate_expression(batch_df)
                if isinstance(result_series, pd.Series):
                    result_series.index = batch_df.index
                results[name] = pd.Series(result_series.values, index=batch_df.index)
            except Exception as e:
                logger.warning(
                    "Expression %s eval on batch failed (%s), deferring", name, e
                )
                deferred.add(name)

        if not results:
            return pd.DataFrame(), deferred

        return self._merge_results(results, date, symbols), deferred

    def _detect_multi_column(self, columns: list[str], symbol_set: set) -> bool:
        """判断是否为多列因子（如 macd → macd_dif, macd_dea, macd_hist）

        多列因子的列名格式为: {subcol}_{symbol}
        单列因子的列名格式为: {symbol}
        """
        if len(columns) <= 1:
            return False

        for col in columns:
            for symbol in symbol_set:
                if col.endswith(f"_{symbol}"):
                    return True

        return False

    def _compute_size_derived_factors(
        self,
        factor_names: list[str],
        symbols: list[str],
        date: str,
    ) -> pd.DataFrame | None:
        """Compute size-derived factors with cross-sectional orthogonalization.

        These factors (cube_of_size, non_linear_size) require all stocks'
        market_cap data for a given date to compute z-scores and residuals.
        The raw per-symbol FactorRegistry approach cannot do this.

        Formula (matches commercial reference data):
          1. z = zscore(ln(market_cap)) across all symbols
          2. cube_of_size = residuals(z^3 ~ z)  [orthogonalized cube]
          3. non_linear_size = z^3 - 0.5 * z  [Barra/Axioma formula]
        """
        if not factor_names:
            return None

        from ..data.abstract_data_source import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            logger.warning("No data source for size-derived factors")
            return None

        # Load market_cap for all symbols (batch)
        try:
            mc_data = {}
            val_dict = ds.get_valuation(symbols, end_date=date)
            if isinstance(val_dict, dict):
                for sym, val in val_dict.items():
                    if isinstance(val, pd.DataFrame) and not val.empty:
                        if "market_cap" in val.columns:
                            mc = val["market_cap"].dropna()
                            if not mc.empty:
                                mc_data[sym] = mc.iloc[-1]
            else:
                single = val_dict
                if isinstance(single, pd.DataFrame) and not single.empty:
                    if "market_cap" in single.columns:
                        mc = single["market_cap"].dropna()
                        if not mc.empty:
                            mc_data[symbols[0]] = mc.iloc[-1]
        except Exception as e:
            logger.warning("Failed to load market_cap for size-derived: %s", e)
            return None

        if not mc_data:
            logger.warning("No market_cap data for size-derived factors")
            return None

        mc_series = pd.Series(mc_data, dtype=float)
        mc_series = mc_series[mc_series > 0]
        if len(mc_series) < 5:
            return None

        ln_mc = np.log(mc_series)
        mu = ln_mc.mean()
        sigma = ln_mc.std()

        z = (ln_mc - mu) / sigma
        z3 = z**3

        # Orthogonalize z^3 against z: residual = z^3 - (alpha + beta * z)
        X = np.column_stack([np.ones(len(z)), z.values])
        coeff, _, _, _ = np.linalg.lstsq(X, z3.values, rcond=None)
        resid = z3.values - X @ coeff

        # BUGFIX: non_linear_size 不应等于 cube_of_size
        # Barra 公式: non_linear_size = z^3 - 0.5*z
        non_linear = z3.values - 0.5 * z.values

        # Build result DataFrame
        valid_syms = [s for s in symbols if s in mc_series.index]
        if not valid_syms:
            return None
        valid_indices = mc_series.index.get_indexer(valid_syms)

        result = pd.DataFrame({"date": date, "symbol": valid_syms})
        if "cube_of_size" in factor_names:
            result["cube_of_size"] = resid[valid_indices].astype(float)
        if "non_linear_size" in factor_names:
            result["non_linear_size"] = non_linear[valid_indices].astype(float)
        logger.info(
            "Computed %d size-derived factors for %d symbols on %s "
            "(ln_mc mean=%.3f, std=%.3f)",
            len(factor_names),
            len(result),
            date,
            mu,
            sigma,
        )
        return result

    def _parse_multi_column(self, col: str, symbol_set: set):
        """解析多列因子的列名，返回 (subcol, symbol)

        例如: "macd_dif_000001.SZ" → ("macd_dif", "000001.SZ")
        """
        # 优先检查完整匹配已知symbol的情况
        for symbol in symbol_set:
            if col.endswith(f"_{symbol}"):
                return col[: -len(f"_{symbol}")], symbol

        return col, None

    def _apply_postprocess(
        self,
        df: pd.DataFrame,
        symbols: list[str],
        date: str,
    ) -> dict[str, str]:
        """应用后处理（winsorize → neutralize → standardize）

        标准流程:
            1. winsorize（去极值，skip size和industry因子）
            2. neutralize（行业+市值中性化，skip size和industry因子）
            3. standardize（标准化，skip industry因子）

        Returns:
            Dict with postprocessing status per step
        """
        factor_cols = self._get_factor_cols(df)
        status: dict[str, str] = {}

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
        factor_cols: list[str],
        symbols: list[str],
        date: str,
    ) -> tuple:
        """截面中性化（行业+市值）

        Returns:
            tuple of (DataFrame, status_string)
        """
        # 获取行业分类
        industry_series = self._get_industry_data(symbols)
        if industry_series is None:
            logger.error(
                "Industry data not available, skipping neutralization for %s", date
            )
            return df, "skipped_no_industry"

        # 获取市值数据
        size_df = self._get_size_data(symbols)
        if size_df is None:
            logger.error(
                "Market cap data not available, skipping neutralization for %s", date
            )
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

        meta_cols = [
            c
            for c in df.columns
            if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")
        ]
        if meta_cols:
            long = long.merge(
                df[["date", "symbol"] + meta_cols].drop_duplicates(),
                on=["date", "symbol"],
                how="left",
            )

        return long, "applied"

    def _get_industry_data(self, symbols: list[str]) -> pd.Series | None:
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

    def _get_size_data(self, symbols: list[str]) -> pd.DataFrame | None:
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

    def _winsorize_cs(self, df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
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

        meta_cols = [
            c
            for c in df.columns
            if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")
        ]
        if meta_cols:
            long = long.merge(
                df[["date", "symbol"] + meta_cols].drop_duplicates(),
                on=["date", "symbol"],
                how="left",
            )

        return long

    def _standardize_cs(self, df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
        """截面 standardize，使用 Preprocessor.standardize_cs 批量处理"""
        method = self.postprocess.get("standardize", {}).get("method", "zscore")
        winsorize_first = self.postprocess.get("winsorize", {}).get("enabled", True)
        winsorize_n = self.postprocess.get("winsorize", {}).get("n", 3.0)

        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = self.preprocessor.standardize_cs(
                        wide[col],
                        method=method,
                        winsorize_first=winsorize_first,
                        winsorize_n=winsorize_n,
                    )
        else:
            wide = self.preprocessor.standardize_cs(
                wide,
                method=method,
                winsorize_first=winsorize_first,
                winsorize_n=winsorize_n,
            )

        long = wide.stack().reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [
            c
            for c in df.columns
            if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")
        ]
        if meta_cols:
            long = long.merge(
                df[["date", "symbol"] + meta_cols].drop_duplicates(),
                on=["date", "symbol"],
                how="left",
            )

        return long

    def _get_factor_cols(self, df: pd.DataFrame) -> list[str]:
        """获取因子列（排除 date, symbol 和 raw_ 前缀列）"""
        return [
            c
            for c in df.columns
            if c not in ["date", "symbol"] and not c.startswith("raw_")
        ]
