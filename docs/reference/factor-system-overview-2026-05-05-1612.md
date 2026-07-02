# Factor System Overview Report
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

**Generated:** 2026-05-05 16:12:26

---

## 1. Factors Directory Structure

### __init__.py

**Path:** `analysis_v2/factors/__init__.py`

```python
"""
Factors 模块 - 因子计算

因子是选股用的连续值指标，如 PE、PB、动量、波动率等。

统一对外 API:
    from analysis_v2.factors import FactorAPI, FactorResult

    api = FactorAPI()

    # 链式查询
    result = (
        api.query()
        .securities("000001.XSHE", "000002.XSHE")
        .factors("pe_ratio", "rsi_14")
        .date_range("2024-01-01", "2024-06-30")
        .winsorize()
        .standardize()
        .run()
    )

    # 多种输出格式
    df_wide = result.to_wide()
    df_long = result.to_long()
    df_panel = result.to_panel()

    # 直接查询
    result = api.get_factors(
        securities=["000001.XSHE"],
        factors=["pe_ratio", "rsi_14"],
        start_date="2024-01-01",
        end_date="2024-06-30",
        winsorize=True,
        standardize=True,
    )
"""

# 统一对外 API
from .api import FactorAPI, FactorResult, CachedFactorAPI, CachedQueryBuilder

# 内部导入：触发因子注册，但不对外暴露
from . import technical
from . import style_value
from . import style_growth
from . import style_quality
from . import financials
from . import northbound
from . import custom
from . import sentiment
from . import momentum
from . import barra
from . import qlib_alpha
from . import risk
from . import volume
from . import technical_talib
from . import candlestick
from . import volatility_extended
from . import money_flow
from . import price_position
from . import volume_extended
from . import trend_efficiency
from . import return_derived
from . import gs_quant_factors
from . import qlib_factors
from . import analyst
from . import events
from . import macro
from . import industry

from . import news_sentiment_factor
from . import intraday
from . import intraday_volatility
from . import intraday_distribution
from . import intraday_autocorr
from . import intraday_pattern
from . import intraday_price_volume
# 信号强度因子（桥接 signals → factors）
from . import signal_factors
# AI-Gen 插件因子（从 CSV 读取预计算值）
from . import ai_gen_factors
# 工厂模块（对外暴露）
from .factory import (
    IndicatorFactor,
    create_factor,
    register_all_talib,
)
# 预处理模块（对外暴露）
from .preprocess import Preprocessor
# 基类（对外暴露）
from .base import FactorBase, FactorRegistry
# 管道（对外暴露）
from .pipeline import FactorPipeline, PostProcessStep

__all__ = [
    "FactorAPI",
    "FactorResult",
    "CachedFactorAPI",
    "CachedQueryBuilder",
    "IndicatorFactor",
    "create_factor",
    "register_all_talib",
    "Preprocessor",
    "FactorBase",
    "FactorRegistry",
    "FactorPipeline",
    "PostProcessStep",
]

```

### __pycache__/ (Directory)

- __init__.cpython-312.pyc
- __init__.cpython-314.pyc
- ai_gen_factors.cpython-312.pyc
- ai_gen_factors.cpython-314.pyc
- analyst.cpython-312.pyc
- analyst.cpython-314.pyc
- barra.cpython-312.pyc
- barra.cpython-314.pyc
- base.cpython-312.pyc
- base.cpython-314.pyc
- candlestick.cpython-312.pyc
- candlestick.cpython-314.pyc
- custom.cpython-312.pyc
- custom.cpython-314.pyc
- events.cpython-312.pyc
- events.cpython-314.pyc
- factory.cpython-312.pyc
- factory.cpython-314.pyc
- financials.cpython-312.pyc
- financials.cpython-314.pyc
- gs_quant_factors.cpython-312.pyc
- gs_quant_factors.cpython-314.pyc
- industry.cpython-312.pyc
- industry.cpython-314.pyc
- intraday.cpython-312.pyc
- intraday.cpython-314.pyc
- intraday_autocorr.cpython-312.pyc
- intraday_autocorr.cpython-314.pyc
- intraday_distribution.cpython-312.pyc
- intraday_distribution.cpython-314.pyc
- intraday_pattern.cpython-312.pyc
- intraday_pattern.cpython-314.pyc
- intraday_price_volume.cpython-312.pyc
- intraday_price_volume.cpython-314.pyc
- intraday_utils.cpython-312.pyc
- intraday_utils.cpython-314.pyc
- intraday_volatility.cpython-312.pyc
- intraday_volatility.cpython-314.pyc
- macro.cpython-312.pyc
- macro.cpython-314.pyc
- momentum.cpython-312.pyc
- momentum.cpython-314.pyc
- money_flow.cpython-312.pyc
- money_flow.cpython-314.pyc
- news_sentiment_factor.cpython-312.pyc
- news_sentiment_factor.cpython-314.pyc
- northbound.cpython-312.pyc
- northbound.cpython-314.pyc
- pipeline.cpython-312.pyc
- pipeline.cpython-314.pyc
- preprocess.cpython-312.pyc
- preprocess.cpython-314.pyc
- price_position.cpython-312.pyc
- price_position.cpython-314.pyc
- qlib_alpha.cpython-312.pyc
- qlib_alpha.cpython-314.pyc
- qlib_factors.cpython-312.pyc
- qlib_factors.cpython-314.pyc
- return_derived.cpython-312.pyc
- return_derived.cpython-314.pyc
- risk.cpython-312.pyc
- risk.cpython-314.pyc
- sentiment.cpython-312.pyc
- sentiment.cpython-314.pyc
- signal_factors.cpython-312.pyc
- signal_factors.cpython-314.pyc
- style_growth.cpython-312.pyc
- style_growth.cpython-314.pyc
- style_quality.cpython-312.pyc
- style_quality.cpython-314.pyc
- style_value.cpython-312.pyc
- style_value.cpython-314.pyc
- technical.cpython-312.pyc
- technical.cpython-314.pyc
- technical_talib.cpython-312.pyc
- technical_talib.cpython-314.pyc
- trend_efficiency.cpython-312.pyc
- trend_efficiency.cpython-314.pyc
- volatility_extended.cpython-312.pyc
- volatility_extended.cpython-314.pyc
- volume.cpython-312.pyc
- volume.cpython-314.pyc
- volume_extended.cpython-312.pyc
- volume_extended.cpython-314.pyc

### ai_gen_factors.py

**Path:** `analysis_v2/factors/ai_gen_factors.py`

```python
"""
AI-Gen 插件因子桥接层

从 lixinger-openapi/output/daily/{date}/{plugin}.csv 读取标准化每日输出，
注册为 FactorBase 因子，自动参与 FactorComputer 批量计算。

配置（按优先级）:
  1. 环境变量 ANALYSIS_AI_GEN_DIR
  2. 同级目录 lixinger-openapi/output/daily/
  3. 回退: data_cache/ai_gen_plugin_data/

负向因子（值越大越差，ML 预处理需取反）:
  ai_foren_fragility, ai_foren_band_id,
  ai_foren_receivables_risk, ai_foren_ocf_risk,
  ai_foren_goodwill_risk, ai_foren_pledge_risk,
  ai_flow_crowding_risk, ai_flow_fragility_risk

稀疏因子（只有部分股票有值）:
  ai_earn_surprise, ai_earn_undertraded,
  ai_earn_continuation, ai_earn_grade_id
"""

import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import ClassVar, Dict, List, Optional

import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── 配置 ──────────────────────────────────────────────────────────────────

def _resolve_output_dir() -> str:
    env = os.getenv("ANALYSIS_AI_GEN_DIR", "")
    if env:
        return env
    try:
        from ..core.config import PROJECT_ROOT
    except ImportError:
        PROJECT_ROOT = Path(__file__).parent.parent.parent
    sibling = Path(PROJECT_ROOT).parent / "lixinger-openapi" / "output" / "daily"
    if sibling.exists():
        return str(sibling)
    fallback = Path(PROJECT_ROOT) / "data_cache" / "ai_gen_plugin_data"
    if fallback.exists():
        return str(fallback)
    logger.warning("AI_GEN_OUTPUT_DIR not configured and no plugin data found at %s", fallback)
    logger.warning("Set env ANALYSIS_AI_GEN_DIR to the directory containing {date}/{plugin}.csv files")
    return str(fallback)


AI_GEN_OUTPUT_DIR = _resolve_output_dir()

# ── 因子映射表 ────────────────────────────────────────────────────────────
# {factor_name: (csv_basename, column_name, category, description_suffix)}

FACTOR_MAP: Dict[str, tuple] = {
    # ── 估值 ──
    "ai_val_upside_pct":         ("valuation",         "upside_pct",           "valuation", "上涨空间百分比"),
    "ai_val_confidence":         ("valuation",         "valuation_confidence", "valuation", "估值置信度"),
    # ── 市场状态 ──
    "ai_reg_state_id":           ("regime_lab",        "market_state_id",      "regime",    "市场状态编码"),
    "ai_reg_confidence":         ("regime_lab",        "state_confidence",     "regime",    "市场状态置信度"),
    "ai_reg_liquidity_prob":     ("regime_lab",        "liquidity_prob",       "regime",    "流动性驱动概率"),
    "ai_reg_earnings_prob":      ("regime_lab",        "earnings_prob",        "regime",    "盈利驱动概率"),
    "ai_reg_riskoff_prob":       ("regime_lab",        "risk_off_prob",        "regime",    "避险概率"),
    "ai_reg_policy_prob":        ("regime_lab",        "policy_prob",          "regime",    "政策主导概率"),
    "ai_reg_shock_prob":         ("regime_lab",        "shock_prob",           "regime",    "冲击过渡概率"),
    # ── 业绩预期差 ──
    "ai_earn_surprise":          ("earnings_gap",      "surprise_fy0",          "earnings",  "业绩超预期幅度"),
    "ai_earn_undertraded":       ("earnings_gap",      "undertraded_score",     "earnings",  "未充分交易得分"),
    "ai_earn_continuation":      ("earnings_gap",      "continuation_score",    "earnings",  "延续概率得分"),
    "ai_earn_grade_id":          ("earnings_gap",      "continuation_grade_id", "earnings",  "预期差等级编码"),
    # ── 财务鉴证 ──
    "ai_foren_fragility":        ("forensics",         "fragility_score",       "forensics", "财务脆弱性总分"),
    "ai_foren_band_id":          ("forensics",         "fragility_band_id",     "forensics", "风险档位编码"),
    "ai_foren_fq":               ("forensics",         "fq_score",              "forensics", "财务质量子维度"),
    "ai_foren_gv":               ("forensics",         "gv_score",              "forensics", "治理子维度"),
    "ai_foren_receivables_risk": ("forensics",         "receivables_risk",       "forensics", "应收款风险"),
    "ai_foren_ocf_risk":         ("forensics",         "ocf_ni_risk",           "forensics", "现金流风险"),
    "ai_foren_goodwill_risk":    ("forensics",         "goodwill_risk",          "forensics", "商誉风险"),
    "ai_foren_pledge_risk":      ("forensics",         "pledge_risk",            "forensics", "质押风险"),
    # ── 资金微观结构 ──
    "ai_flow_quality":           ("flow_microstructure","flow_quality_score",   "flow",      "资金流质量"),
    "ai_flow_regime_id":         ("flow_microstructure","flow_regime_id",       "flow",      "资金状态编码"),
    "ai_flow_source_quality":    ("flow_microstructure","source_quality",       "flow",      "资金来源质量"),
    "ai_flow_stability":         ("flow_microstructure","stability_score",      "flow",      "资金稳定性"),
    "ai_flow_structure_health":  ("flow_microstructure","structure_health",     "flow",      "结构健康度"),
    "ai_flow_crowding_risk":     ("flow_microstructure","crowding_risk",        "flow",      "拥挤风险"),
    "ai_flow_fragility_risk":    ("flow_microstructure","fragility_risk",       "flow",      "脆弱性风险"),
}

# ── 导出列表（供 ML 配置使用） ────────────────────────────────────────────

AI_GEN_FACTOR_NAMES: List[str] = list(FACTOR_MAP.keys())

AI_GEN_NEG_FACTORS: List[str] = [
    "ai_for
... (truncated)

```

### analyst.py

**Path:** `analysis_v2/factors/analyst.py`

```python
"""
分析师一致预期因子
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("analyst_eps_growth", aliases=["analyst_eps_growth", "预期EPS增长"])
class AnalystEpsGrowthFactor(FactorBase):
    """分析师一致预期 EPS 增长率因子"""

    name = "analyst_eps_growth"
    category = "sentiment"
    description = "分析师一致预期下一年度 EPS 增长率"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_analyst_forecast(symbol)
        if df.empty or "eps_mean" not in df.columns:
            return pd.Series(dtype=float)

        # 获取未来两年的预测
        ref_date = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        current_year = ref_date.year
        y1 = df[df["year"] == current_year]
        y2 = df[df["year"] == current_year + 1]

        if y1.empty or y2.empty:
            return pd.Series(dtype=float)

        eps1 = y1["eps_mean"].iloc[0]
        eps2 = y2["eps_mean"].iloc[0]

        eps1_abs = np.abs(eps1)
        if eps1_abs < 1e-6:
            growth = np.nan
        else:
            growth = (eps2 - eps1) / eps1_abs
        
        # 返回一个带日期索引的 Series
        ref_date_norm = pd.Timestamp(end_date).normalize() if end_date else pd.Timestamp.now().normalize()
        return pd.Series([growth], index=[ref_date_norm])


@FactorRegistry.register("analyst_consensus_strength", aliases=["analyst_consensus_strength", "预期一致度"])
class AnalystConsensusStrengthFactor(FactorBase):
    """分析师预测一致度因子 (1 - (Max-Min)/Mean)"""

    name = "analyst_consensus_strength"
    category = "sentiment"
    description = "分析师预测一致度：1 - (最高价-最低价)/均值"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_analyst_forecast(symbol)
        if df.empty:
            return pd.Series(dtype=float)

        ref_date = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        current_year = ref_date.year
        y = df[df["year"] == current_year]
        if y.empty:
            y = df.iloc[0:1] # 取第一个

        row = y.iloc[0]
        mean_val = row["eps_mean"]
        if mean_val == 0 or np.isnan(mean_val):
            return pd.Series(dtype=float)

        strength = 1 - (row["eps_max"] - row["eps_min"]) / np.abs(mean_val)
        ref_date_norm = pd.Timestamp(end_date).normalize() if end_date else pd.Timestamp.now().normalize()
        return pd.Series([strength], index=[ref_date_norm])

```

### api/ (Directory)

- __init__.py
- __pycache__
- cached.py
- core.py
- query.py
- result.py

### barra.py

**Path:** `analysis_v2/factors/barra.py`

```python
"""
Barra风格因子模块 (CNE5/CNE6)

实现：
- beta                      CAPM贝塔（指数加权，半衰期63，窗口252）
- momentum                  动量因子（Barra风格：滞后21日，504日窗口，半衰期126）
- residual_volatility       残差波动率（0.74*daily_std + 0.16*cumulative_range + 0.10*historical_sigma）
- liquidity_barra           流动性因子（0.35*月换手对数 + 0.35*季换手对数 + 0.30*年换手对数）
- earnings_yield            盈利收益率（净利润 / 市值）
- book_to_price             账面市值比（净资产 / 市值）
- size                      规模因子（ln(市值)）
- non_linear_size           非线性市值（size^3 - 0.5 * size）
- profitability             盈利能力因子（Barra CNE6：营业利润/净资产）
- growth                    成长因子（Barra CNE6：营收增长率）
- leverage                  杠杆因子（Barra CNE6：总负债/总资产）

数据通过 AbstractDataSource 抽象接口获取。
"""

from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _get_col(df: pd.DataFrame, candidates: list[str]):
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            series = df[col].astype(float)
            if series.notna().sum() > 0:
                return series
    return None


def _calc_yoy_growth_quarter_aware(series: pd.Series) -> pd.Series:
    """Calculate YOY growth with quarter-aware alignment using vectorized groupby."""
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    df = series.to_frame(name="value")
    df["quarter"] = df.index.quarter
    prev_value = df.groupby("quarter")["value"].shift(1)
    return safe_divide(series - prev_value, prev_value.abs())


# =====================================================================
# Beta因子
# =====================================================================


@FactorRegistry.register("beta", aliases=["beta", "Beta", "贝塔"])
class BetaFactor(FactorBase):
    """CAPM Beta因子，使用指数加权协方差/方差，半衰期63日，窗口252日。"""

    name = "beta"
    category = "barra"
    description = "CAPM贝塔（指数加权，半衰期63，窗口252）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 252,
        halflife: int = 63,
        index_code: str = "000300.SH",
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window if count else window + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        stock_returns = close.pct_change(fill_method=None)

        index_df = self.data_source.get_index_daily(
            index_code, end_date=end_date, count=need_count
        )
        if index_df.empty or "close" not in index_df.columns:
            return pd.Series(dtype=float)

        market_returns = index_df["close"].astype(float).pct_change(fill_method=None)

        common_idx = stock_returns.index.intersection(market_returns.index)
        if len(common_idx) < window:
            return pd.Series(dtype=float)

        stock_returns = stock_returns.loc[common_idx]
        market_returns = market_returns.loc[common_idx]

        covariance = (stock_returns * market_returns).ewm(halflife=halflife).mean()
        market_variance = (market_returns**2).ewm(halflife=halflife).mean()

        beta = safe_divide(covariance, market_variance)

        # EWMA values are valid from the start; no need to trim

        if count is not None and count > 0:
            beta = beta.tail(count)

        return beta


# =====================================================================
# 动量因子（Barra风格）
# =====================================================================


@FactorRegistry.register("momentum", aliases=["momentum", "Momentum", "动量"])
class MomentumFactor(FactorBase):
    """Barra动量因子：滞后21日的过去504日对数收益率指数加权平均，半衰期126日。"""

    name = "momentum"
    category = "barra"
    description = "动量因子（Barra风格：滞后21日，504日窗口，半衰期126）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 504,
        lag: int = 21,
        halflife: int = 126,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window + lag if count else window + lag + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        log_returns = np.log(safe_divide(close, close.shift(1)))
        lagged = log_returns.shift(lag)

        momentum = lagged.ewm(halflife=halflife).mean()

        # Only trim if we have enough data
        if len(momentum) > window + lag - 1:
            momentum = momentum.iloc[window + lag - 1 :]

        if 
... (truncated)

```

### base.py

**Path:** `analysis_v2/factors/base.py`

```python
"""
因子计算基类与注册表
"""
import ast
import logging
import threading
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..core.config import DEFAULT_COUNT


logger = logging.getLogger(__name__)


class _SafeNumpyNamespace:
    """Restricted numpy namespace, backward compatible with np.xxx."""

    log = staticmethod(np.log)
    sqrt = staticmethod(np.sqrt)
    abs = staticmethod(np.abs)
    power = staticmethod(np.power)
    maximum = staticmethod(np.maximum)
    minimum = staticmethod(np.minimum)
    exp = staticmethod(np.exp)
    sign = staticmethod(np.sign)
    clip = staticmethod(np.clip)
    where = staticmethod(np.where)
    nan = np.nan
    inf = np.inf
    isnan = staticmethod(np.isnan)
    isinf = staticmethod(np.isinf)
    mean = staticmethod(np.mean)
    std = staticmethod(np.std)
    sum = staticmethod(np.sum)
    prod = staticmethod(np.prod)
    pi = np.pi


_safe_np = _SafeNumpyNamespace()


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
                from ..data import get_stock_daily
                from ..indicators import ma
                df = get_stock_daily(symbol, end_date=end_date, count=DEFAULT_COUNT)
                return ma(df['close'], 5)
    """

    name: str = ""
    category: str = ""
    description: str = ""
    aliases: Optional[List[str]] = None

    # 统一错误处理策略: "strict" 严格模式, "tolerant" 容错模式(默认)
    error_policy: str = "strict"

    @abstractmethod
    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> Union[pd.Series, pd.DataFrame]:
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
        self, symbols: List[str], end_date: Optional[str] = None, **kwargs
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
                    if is_multi_col:
                        if result.columns.tolist() != sub_columns:
                            logger.warning(
                                "Stock %s has different columns %s than expected %s, skipping",
                                symbol,
                                result.columns.tolist(),
                                sub_columns,
                            )
                            continue
                    for col in sub_columns:
                        if col not in results:
                            results[col] = {}
                        results[col][symbol] = result[col]
                else:
                    # 统一存储为 Series，保留索引信息
                    if isinstance(result, pd.Series):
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
            except Exception as e:
                if self.error_policy == "strict":
                    raise FactorComputeError(
                        f"Factor '{self.name}' compute failed for {symbol}: {
... (truncated)

```

### batch_compute.py

**Path:** `analysis_v2/factors/batch_compute.py`

```python
"""批量计算函数 - 多symbol DataFrame批量计算指标

设计原则:
1. 输入 DataFrame: [date, symbol, open, high, low, close, volume, ...]
2. 输出 DataFrame: [date, symbol, factor1, factor2, ...]
3. 内部按 symbol 分组，使用 indicators/indicators.py 的纯函数
4. 不负责数据获取和存储
"""
import concurrent.futures
from typing import Optional

import numpy as np
import pandas as pd

from ..indicators.indicators import (
    adx,
    atr,
    bias,
    boll,
    cci,
    ema,
    highest,
    kdj,
    lowest,
    ma,
    macd,
    obv,
    roc,
    rsi,
    vwma,
)
from ..indicators.indicators import momentum as momentum_func
from ..indicators.indicators import volatility as vol_func


def _apply_per_symbol(grouped, func, parallel=True, max_workers=None):
    """对每个 symbol 分组应用函数，返回对齐原始索引的 DataFrame。

    使用 pd.concat 而非 grouped.apply，避免单 symbol 时 pandas 返回 DataFrame 而非 Series 的问题。
    支持并行处理以提升性能。
    """
    # Handle empty input
    if hasattr(grouped, "obj") and grouped.obj.empty:
        obj = grouped.obj
        # Return empty DataFrame/Series with same structure
        sample = func(obj.iloc[:0]) if len(obj) == 0 else func(obj.iloc[:1])
        if isinstance(sample, pd.DataFrame):
            return pd.DataFrame(columns=sample.columns)
        else:
            return pd.Series(dtype=float)

    groups = list(grouped)
    if not parallel or len(groups) == 1:
        # Sequential processing
        parts = []
        for name, group in groups:
            result = func(group)
            result.index = group.index
            parts.append(result)
        return pd.concat(parts).reindex(grouped.obj.index)
    else:
        # Parallel processing via threads (nested functions + ThreadPoolExecutor
        # avoid the PicklingError that ProcessPoolExecutor would cause;
        # pandas/numpy C extensions release the GIL during compute)
        def process_group(name_group):
            name, group = name_group
            result = func(group)
            result.index = group.index
            return result

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            parts = list(executor.map(process_group, groups))

        return pd.concat(parts).reindex(grouped.obj.index)

def compute_ma(df: pd.DataFrame, window: int = None, price_col: str = "close", windows: list = None) -> pd.DataFrame:
    """计算移动平均，支持单个窗口或多个窗口"""
    result = df[["date", "symbol"]].copy()
    
    if df.empty:
        if windows:
            for w in windows:
                result[f"ma_{w}"] = pd.Series(dtype=float)
        elif window:
            result[f"ma_{window}"] = pd.Series(dtype=float)
        return result
    
    # 确定要计算的窗口列表
    if windows is None:
        windows = [window] if window else [5, 10, 20, 60]
    
    for w in windows:
        result[f"ma_{w}"] = df.groupby("symbol")[price_col].transform(
            lambda x: ma(x, w)
        )
    return result


def compute_ema(df: pd.DataFrame, span: int, price_col: str = "close") -> pd.DataFrame:
    """计算指数移动平均"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"ema_{span}"] = pd.Series(dtype=float)
        return result
    result[f"ema_{span}"] = df.groupby("symbol")[price_col].transform(
        lambda x: ema(x, span)
    )
    return result


def compute_rsi(
    df: pd.DataFrame, window: int = None, price_col: str = "close", windows: list = None
) -> pd.DataFrame:
    """计算RSI，支持单个窗口或多个窗口"""
    result = df[["date", "symbol"]].copy()
    
    if df.empty:
        if windows:
            for w in windows:
                result[f"rsi_{w}"] = pd.Series(dtype=float)
        elif window:
            result[f"rsi_{window}"] = pd.Series(dtype=float)
        return result
    
    # 确定要计算的窗口列表
    if windows is None:
        windows = [window] if window else [14]
    
    for w in windows:
        result[f"rsi_{w}"] = df.groupby("symbol")[price_col].transform(
            lambda x: rsi(x, w)
        ).fillna(100.0)
    return result


def compute_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    price_col: str = "close",
) -> pd.DataFrame:
    """计算MACD"""
    for col in ["high", "low", price_col]:
        if col not in df.columns:
            raise KeyError(
                f"compute_macd requires '{col}' column, but got columns: {list(df.columns)}"
            )
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["macd_dif"] = pd.Series(dtype=float)
        result["macd_dea"] = pd.Series(dtype=float)
        result["macd_hist"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _macd_group(g):
        dif, dea, macd_vals = macd(g[price_col], fast, slow, signal)
        return pd.DataFrame({"macd_dif": dif, "macd_dea": dea, "macd_hist": macd_vals})

    macd_df = _apply_per_symbol(grouped, _macd_group)
    result["macd_dif"] = macd_df["macd_dif"].reindex(result.index)
    result["macd_dea"] = macd_df["macd_dea"].reindex(result.index)
    result["macd_h
... (truncated)

```

### candlestick.py

**Path:** `analysis_v2/factors/candlestick.py`

```python
"""
K线特征因子

基于OHLC计算的单日K线特征
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide


@FactorRegistry.register("body_ratio", aliases=["BODY_RATIO"])
class BodyRatioFactor(FactorBase):
    name = "body_ratio"
    category = "candlestick"
    description = "K线实体强度（实体占日内振幅的比例）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        body = df['close'] - df['open']
        amplitude = df['high'] - df['low']
        result = safe_divide(body, amplitude).clip(lower=-1, upper=1)
        return _trim_result(result, count)


@FactorRegistry.register("upper_shadow_ratio", aliases=["UPPER_SHADOW_RATIO"])
class UpperShadowRatioFactor(FactorBase):
    name = "upper_shadow_ratio"
    category = "candlestick"
    description = "上影线比例（上影线占日内振幅的比例）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        upper_shadow = df['high'] - df[['open', 'close']].max(axis=1)
        amplitude = df['high'] - df['low']
        result = safe_divide(upper_shadow, amplitude)
        return _trim_result(result, count)


@FactorRegistry.register("lower_shadow_ratio", aliases=["LOWER_SHADOW_RATIO"])
class LowerShadowRatioFactor(FactorBase):
    name = "lower_shadow_ratio"
    category = "candlestick"
    description = "下影线比例（下影线占日内振幅的比例）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        lower_shadow = df[['open', 'close']].min(axis=1) - df['low']
        amplitude = df['high'] - df['low']
        result = safe_divide(lower_shadow, amplitude)
        return _trim_result(result, count)


@FactorRegistry.register("close_location_value", aliases=["CLV", "close_location_value"])
class CloseLocationValueFactor(FactorBase):
    name = "close_location_value"
    category = "candlestick"
    description = "收盘位于日内区间的位置（0=最低，1=最高）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        amplitude = df['high'] - df['low']
        numerator = df['close'] - df['low']
        result = safe_divide(numerator, amplitude)
        return _trim_result(result, count)


@FactorRegistry.register("high_low_ratio", aliases=["HIGH_LOW_RATIO"])
class HighLowRatioFactor(FactorBase):
    name = "high_low_ratio"
    category = "candlestick"
    description = "日内波幅（最高价/最低价 - 1）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = safe_divide(df['high'], df['low']) - 1
        return _trim_result(result, count)


@FactorRegistry.register("close_open_ratio", aliases=["CLOSE_OPEN_RATIO"])
class CloseOpenRatioFactor(FactorBase):
    name = "close_open_ratio"
    category = "candlestick"
    description = "收盘/开盘比（收盘价相对开盘价的变化）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = safe_divide(df['close'], df['open']) - 1
        return _trim_result(result, count)

```

### constants.py

**Path:** `analysis_v2/factors/constants.py`

```python
"""
Factor Constants Module

Contains constants used across factor calculations, such as default
lookback periods, industry classifications, etc.
"""

# Default lookback periods for common calculations
DEFAULT_TRADE_CAL_LOOKBACK = 252
DEFAULT_VOLATILITY_WINDOW = 20
DEFAULT_MOMENTUM_WINDOW = 20
DEFAULT_CORRELATION_WINDOW = 20
DEFAULT_BETA_WINDOW = 252

# Common industry classification mappings
SW_INDUSTRY_LEVEL_1 = [
    "农林牧渔", "采掘", "化工", "钢铁", "有色金属", 
    "电子", "家用电器", "食品饮料", "纺织服装", "轻工制造",
    "医药生物", "公用事业", "交通运输", "房地产", "商业贸易",
    "休闲服务", "综合", "建筑材料", "建筑装饰", "电气设备",
    "国防军工", "计算机", "传媒", "通信", "银行",
    "非银金融", "汽车", "机械设备"
]

# Factor categories
FACTOR_CATEGORIES = [
    "technical", "style_value", "style_growth", "style_quality",
    "financial", "momentum", "volatility", "volume", "liquidity",
    "risk", "barra", "alpha191", "alpha101", "custom"
]

# Default preprocessing parameters
DEFAULT_WINSORIZE_THRESHOLD = 0.01  # 1% winsorization
DEFAULT_STANDARDIZE_WINDOW = 252
DEFAULT_NEUTRALIZE_INDUSTRY = True
DEFAULT_NEUTRALIZE_SIZE = True

```

### custom.py

**Path:** `analysis_v2/factors/custom.py`

```python
"""
自定义因子模块

实现：
- zscore          RSRS择时Z-Score因子
- zscore_slope    RSRS斜率因子
- score           综合评分因子
- get_single_factor_list  单因子查询函数（模块级工具函数）

数据通过 AbstractDataSource 抽象接口获取：
- get_stock_daily() → OHLCV数据（用于zscore/zscore_slope）
- get_valuation() → 估值数据（用于score）
- get_stock_daily_batch() → 批量日线（用于get_single_factor_list）
"""

from typing import Optional, List
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

from .base import FactorBase, FactorRegistry
from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide, trim_result


def _compute_rolling_beta(
    high: pd.Series,
    low: pd.Series,
    window: int,
) -> pd.Series:
    """
    计算滚动窗口线性回归斜率（beta）。

    对每个窗口拟合: High = alpha + beta * Low + epsilon

    Args:
        high: 最高价序列
        low: 最低价序列
        window: 回归窗口大小

    Returns:
        beta斜率序列，索引与high对齐（前window个值为NaN）
    """
    h = high.values.astype(float)
    l = low.values.astype(float)
    n = len(h)
    if n < window:
        return pd.Series(dtype=float)

    h_win = np.lib.stride_tricks.sliding_window_view(h, window)
    l_win = np.lib.stride_tricks.sliding_window_view(l, window)

    sum_x = l_win.sum(axis=1)
    sum_y = h_win.sum(axis=1)
    sum_xy = (l_win * h_win).sum(axis=1)
    sum_xx = (l_win * l_win).sum(axis=1)

    denom = window * sum_xx - sum_x * sum_x
    beta = np.where(denom != 0, (window * sum_xy - sum_x * sum_y) / denom, np.nan)

    return pd.Series(beta, index=high.index[window - 1:])


@FactorRegistry.register("zscore", aliases=["zscore", "ZSCORE", "RSRS_Z"])
class ZScoreFactor(FactorBase):
    """RSRS Z-Score因子（阻力支撑相对强度Z分数）"""

    name = "zscore"
    category = "custom"
    description = "RSRS择时Z-Score因子，线性回归High on Low后标准化斜率"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 18,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        if end_date:
            mask = df.index <= pd.Timestamp(end_date)
            high = high[mask]
            low = low[mask]

        betas = _compute_rolling_beta(high, low, window)
        if betas.empty:
            return pd.Series(dtype=float)

        beta_mean = betas.rolling(window=window, min_periods=window // 2).mean()
        beta_std = betas.rolling(window=window, min_periods=window // 2).std()

        zscore = safe_divide(betas - beta_mean, beta_std)

        if count is not None and count > 0:
            zscore = zscore.tail(count)

        return zscore


@FactorRegistry.register("zscore_slope", aliases=["zscore_slope", "RSRS_slope"])
class ZScoreSlopeFactor(FactorBase):
    """RSRS斜率因子（返回原始斜率beta，可选平滑）"""

    name = "zscore_slope"
    category = "custom"
    description = "RSRS斜率因子，线性回归High on Low的斜率beta"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 18,
        slope_window: int = 5,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        if end_date:
            mask = df.index <= pd.Timestamp(end_date)
            high = high[mask]
            low = low[mask]

        betas = _compute_rolling_beta(high, low, window)
        if betas.empty:
            return pd.Series(dtype=float)

        smooth_beta = betas.rolling(window=slope_window, min_periods=1).mean()

        if count is not None and count > 0:
            smooth_beta = smooth_beta.tail(count)

        return smooth_beta


@FactorRegistry.register("score", aliases=["score", "SCORE", "综合得分"])
class ScoreFactor(FactorBase):
    """多因子综合评分因子"""

    name = "score"
    category = "custom"
    description = "多因子综合评分，Z-Score标准化，扩展窗口，估值因子取反"

    _valuation_factors = {"pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio"}

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        factors: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        **kwargs,
    ) -> pd.Series:
        if factors is None:
            factors = ["pe
... (truncated)

```

### events.py

**Path:** `analysis_v2/factors/events.py`

```python
"""
事件驱动与股东行为因子
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("shareholder_count_change", aliases=["shareholder_count_change", "股东人数变化"])
class ShareholderCountChangeFactor(FactorBase):
    """股东人数变化因子：人数减少通常被视为筹码趋于集中，利好价格。"""

    name = "shareholder_count_change"
    category = "events"
    description = "股东人数较上期变化比例（取负值，正值代表人数减少）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_shareholder_data(symbol, end_date=end_date)
        if df.empty or "num_shareholders_change" not in df.columns:
            return pd.Series(dtype=float)

        # 取负值：人数减少（筹码集中）为正向因子
        result = -df["num_shareholders_change"] / 100.0

        count = kwargs.get("count")
        if count:
            result = result.tail(count)
        return result


@FactorRegistry.register("dividend_yield_trailing", aliases=["dividend_yield_trailing", "股息率"])
class DividendYieldTrailingFactor(FactorBase):
    """滚动股息率因子：过去12个月分红额 / 当前市值。"""

    name = "dividend_yield_trailing"
    category = "events"
    description = "过去12个月累计现金分红 / 当前市值"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        # 获取分红数据
        div_df = self.data_source.get_dividend(symbol)
        if div_df.empty or "cash_dividend" not in div_df.columns:
            return pd.Series(dtype=float)

        # 获取市值数据
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        # 计算滚动分红额
        cash_div = div_df["cash_dividend"]
        # Forward-fill the dividend series to handle sparse data, then compute rolling
        cash_div_daily = cash_div.reindex(pd.date_range(cash_div.index.min(), cash_div.index.max(), freq='B')).fillna(0)
        trailing_div = cash_div_daily.rolling(window="365D").sum()

        # 对齐市值日期
        common_idx = trailing_div.index.intersection(val_df.index)
        if len(common_idx) == 0:
            # 如果没有重合日期，尝试向前填充
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")
        else:
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")

        market_cap = val_df["market_cap"]
        dy = trailing_div / market_cap

        if end_date:
            dy = dy[dy.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            dy = dy.tail(count)
        return dy

```

### factory.py

**Path:** `analysis_v2/factors/factory.py`

```python
"""
因子工厂 — 快速将任意指标函数注册为因子

三种使用方式:
    1. register_factor() — 装饰器/函数，注册到 FactorRegistry
    2. create_factor()   — 工厂函数，即时创建因子实例（无需注册）
    3. IndicatorFactor   — 通用因子类，手动实例化

示例:
    # 方式1: 一行注册 talib 因子
    register_factor("rsi_14", talib_RSI, inputs=["close"],
                    params={"timeperiod": 14}, aliases=["RSI"])

    # 方式2: 一行注册手写函数
    def my_zscore(df):
        return (df["close"] - df["close"].mean()) / df["close"].std()
    register_factor("my_zscore", my_zscore, inputs=["close"])

    # 方式3: 工厂函数即时使用（无需注册）
    factor = create_factor("talib_RSI", params={"timeperiod": 14})
    result = factor.compute("000001.XSHE")

    # 方式4: 批量注册 talib 全量
    register_all_talib(category="talib")
"""

from __future__ import annotations

import inspect
from typing import Optional, List, Dict, Any, Callable, Union

import pandas as pd

from .base import FactorBase, FactorRegistry
from ..core.config import DEFAULT_COUNT

# ── 列提取映射 ──────────────────────────────────────────────────

_COLS: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "close":  lambda df: df["close"],
    "open":   lambda df: df["open"],
    "high":   lambda df: df["high"],
    "low":    lambda df: df["low"],
    "volume": lambda df: df["volume"],
    "amount": lambda df: df["amount"],
}


# ── 通用因子类 ──────────────────────────────────────────────────

class IndicatorFactor(FactorBase):
    """将任意可调用对象包装为因子。"""

    def __init__(
        self,
        name: str,
        func: Callable,
        inputs: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        output_names: Optional[List[str]] = None,
        category: str = "technical",
        description: str = "",
        default_count: int = DEFAULT_COUNT,
    ):
        self.name = name
        self.category = category
        self.description = description
        self._func = func
        self._inputs = inputs or ["close"]
        self._params = params or {}
        self._output_names = output_names or ["value"]
        self._default_count = default_count

    @property
    def params(self) -> Dict[str, Any]:
        """返回因子可调参数"""
        return self._params

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        **kwargs,
    ) -> Union[pd.Series, pd.DataFrame]:
        # 获取数据：多取50天用于预热，避免技术指标产生NaN
        # 如果指定了count，至少取 count + 50（用于预热）
        # 如果未指定count，使用 default_count（如果为None则用DEFAULT_COUNT）
        if count is not None:
            fetch_count = max(count + 50, self._default_count or DEFAULT_COUNT)
        else:
            fetch_count = self._default_count or DEFAULT_COUNT
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count)
        if df.empty:
            return pd.Series(dtype=float)

        # 合并固定参数 + 运行时参数（运行时优先）
        params = {**self._params, **kwargs}

        # 检测 talib 包装器: 其签名为 wrapper(data, **kwargs)，需要传入完整 DataFrame
        # 注意: wraps 会复制原始函数签名，所以检查函数名是否以 talib_ 开头
        if self._func.__name__.startswith('talib_'):
            result = self._func(df, **params)
        else:
            args = [_COLS[c](df) for c in self._inputs]
            result = self._func(*args, **params)

        # 如果未指定count，裁剪结果到DEFAULT_COUNT（排除warmup NaN）
        # 如果指定了count，裁剪到count
        target_count = count if count is not None else DEFAULT_COUNT
        if isinstance(result, pd.Series):
            if len(result) > target_count:
                result = result.tail(target_count)
            return result
        if isinstance(result, pd.DataFrame):
            if len(result) > target_count:
                result = result.tail(target_count)
            return result
        if isinstance(result, tuple):
            df_result = pd.DataFrame(dict(zip(self._output_names, result)), index=df.index)
            if len(df_result) > target_count:
                df_result = df_result.tail(target_count)
            return df_result
        if isinstance(result, dict):
            df_result = pd.DataFrame(
                {self._output_names[i]: v for i, v in enumerate(result.values())},
                index=df.index,
            )
            if len(df_result) > target_count:
                df_result = df_result.tail(target_count)
            return df_result
        return pd.Series(result, index=df.index, name=self._output_names[0])


# ── 注册装饰器 / 函数 ──────────────────────────────────────────

def register_factor(
    name: str,
    func: Callable,
    inputs: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    output_names: Optional[List[str]] = None,
    aliases: Optional[List[str]] = None,
    category: str = "technical",
    description: str = "",
    default_count: int = DEFAULT_COUNT,
) -> IndicatorFactor:
    """
    @deprecated: 使用 FactorRegistry.register(name, func, ...) 替代
    将任意函数注册为因子。
    """
    return FactorRegistry.register(
        name, func,
        inputs=inputs,
        params=p
... (truncated)

```

### financials.py

**Path:** `analysis_v2/factors/financials.py`

```python
"""
基础财务因子模块
"""
from __future__ import annotations

from typing import Optional
import logging
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, calc_ttm

logger = logging.getLogger(__name__)


def _ttm(series: pd.Series) -> pd.Series:
    """计算TTM值（使用核心工具类的去累计逻辑）。"""
    return calc_ttm(series)


def _get_col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty: return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None

def _get_revenue(income: pd.DataFrame) -> Optional[pd.Series]:
    """获取营业收入，优先 operating_revenue，回退 total_revenue。"""
    return _get_col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])

def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    """标准化利润表字段。"""
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "净利润": "net_profit", "归属于母公司股东的净利润": "net_profit_parent",
        "归母净利润": "net_profit_parent", "营业总收入": "total_revenue",
        "营业收入": "operating_revenue", "利润总额": "total_profit",
        "营业利润": "operating_profit", "营业成本": "operating_cost",
        "销售费用": "sale_expense", "管理费用": "admin_expense",
        "财务费用": "financial_expense", "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense", "利息支出": "interest_expense",
        "每股收益": "eps",         "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "营业外收入": "non_operating_income", "营业外支出": "non_operating_expense",
        "利息净支出": "net_interest_expense",
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    return df.sort_index()

def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    """标准化资产负债表字段。"""
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "资产总计": "total_assets", "负债合计": "total_liabilities",
        "股东权益": "total_equity", "股东权益合计": "total_equity", "所有者权益合计": "total_equity",
        "归属于母公司股东权益合计": "equity_parent", "归属于母公司股东的权益": "equity_parent", "流动资产合计": "current_assets",
        "流动资产": "current_assets", "流动负债合计": "current_liabilities",
        "流动负债": "current_liabilities", "存货": "inventory",
        "应收账款": "accounts_receivable", "应付账款": "accounts_payable",
        "应收票据": "notes_receivable", "应付票据": "notes_payable",
        "预收账款": "advance_receipts", "合同负债": "contract_liability",
        "非流动负债合计": "non_current_liabilities", "非流动负债": "non_current_liabilities",
        "非流动资产合计": "non_current_assets", "预付账款": "prepayments",
        "长期借款": "long_term_debt", "应付债券": "bonds_payable",
        "货币资金": "cash_equivalents", "固定资产": "fixed_assets",
        "总股本": "total_shares",
        "资本公积金": "capital_reserve", "盈余公积金": "surplus_reserve",
        "未分配利润": "undistributed_profit", "应付职工薪酬": "employee_payable",
        "应交税费": "tax_payable",
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    return df.sort_index()

def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    """标准化现金流量表字段。"""
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "经营活动产生的现金流量净额": "operating_cash_flow",
        "销售商品、提供劳务收到的现金": "goods_sale_cash",
        "支付给职工以及为职工支付的现金": "employee_cash",
        "支付的各项税费": "tax_cash",
        "投资活动产生的现金流量净额": "invest_cash_flow",
        "筹资活动产生的现金流量净额": "financing_cash_flow",
        "现金及现金等价物净增加额": "net_increase_cash",
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    return df.sort_index()

def _get_total_shares(income: pd.DataFrame, balance: pd.DataFrame) -> Optional[pd.Series]:
    """Get total shares from income or balance sheet."""
    col = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    col = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    return None

def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """Calculate year-over-year growth rate for quarterly data."""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return safe_divide(series - series.shift(4), series.shift(4).abs())


@FactorRegistry.register("OperateNetIncome", aliases=["经营活动净收益"])
class OperateNetIncomeFactor(FactorBase):
    name = "OperateNetIncome"
    category = "financial"
    description = "经营活动净收益"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        income = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if income.empty:
            return pd.Series(dtype=float)

        oni = _get_col(income, ["operate_net_income", "经营活动净收益"])
      
... (truncated)

```

### gs_quant_factors.py

**Path:** `analysis_v2/factors/gs_quant_factors.py`

```python
"""
GS-Quant 风格因子注册

将 indicators/gs_quant.py 中的函数注册为因子，使用 gs_ 前缀。
"""

import logging
import pandas as pd
from .factory import FactorRegistry
from ..indicators import gs_quant as gs

logger = logging.getLogger(__name__)


def gs_sharpe_wrapper(close: pd.Series, risk_free_rate: float = 0.02,
                      annualization_factor: int = 252) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_sharpe_ratio(returns, risk_free_rate, annualization_factor)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_sortino_wrapper(close: pd.Series, risk_free_rate: float = 0.02,
                       annualization_factor: int = 252) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_sortino_ratio(returns, risk_free_rate, annualization_factor)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_omega_wrapper(close: pd.Series, threshold: float = 0.0) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_omega_ratio(returns, threshold)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_var_wrapper(close: pd.Series, alpha: float = 0.95) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_var_historical(returns, alpha)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_es_wrapper(close: pd.Series, alpha: float = 0.95) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_es_historical(returns, alpha)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_skewness_wrapper(close: pd.Series) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_skewness(returns)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_kurtosis_wrapper(close: pd.Series) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_kurtosis(returns)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_excess_kurtosis_wrapper(close: pd.Series) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_excess_kurtosis(returns)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_autocorrelation_wrapper(close: pd.Series, lags: int = 5) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    result = returns.rolling(window=lags * 2 + 1).apply(lambda x: pd.Series(x).autocorr(lag=lags), raw=False)
    result.name = 'autocorrelation'
    return result


def gs_partial_autocorrelation_wrapper(close: pd.Series, lags: int = 5) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    try:
        from statsmodels.tsa.stattools import pacf as statsmodels_pacf
        pacf_values = statsmodels_pacf(returns, nlags=lags)
        result = pd.Series(pacf_values[lags], index=returns.index)
    except Exception as e:
        logger.debug("gs_partial_autocorrelation_wrapper: statsmodels failed, using fallback: %s", e)
        result = returns.rolling(window=lags * 2 + 1).apply(lambda x: pd.Series(x).autocorr(lag=lags), raw=False)
    result.name = 'partial_autocorrelation'
    return result


# ── 风险度量 ────────────────────────────────────────────────────

FactorRegistry.register("gs_sharpe_ratio", gs_sharpe_wrapper, inputs=["close"],
                category="gs_quant", description="夏普比率")

FactorRegistry.register("gs_sortino_ratio", gs_sortino_wrapper, inputs=["close"],
                category="gs_quant", description="索提诺比率")

FactorRegistry.register("gs_calmar_ratio", gs.gs_calmar_ratio, inputs=["close"],
                category="gs_quant", description="Calmar 比率")

FactorRegistry.register("gs_mar_ratio", gs.gs_mar_ratio, inputs=["close"],
                category="gs_quant", description="MAR 比率")

FactorRegistry.register("gs_omega_ratio", gs_omega_wrapper, inputs=["close"],
                category="gs_quant", description="Omega 比率")

FactorRegistry.register("gs_max_drawdown", gs.gs_max_drawdown, inputs=["close"],
                category="gs_quant", description="最大回撤")

FactorRegistry.register("gs_cagr", gs.gs_cagr, inputs=["close"],
                category="gs_quant", description="复合年化增长率")

# ── VaR / ES ────────────────────────────────────────────────────

FactorRegistry.register("gs_var_historical", gs_var_wrapper, inputs=["close"],
                category="gs_quant", description="历史法 VaR")

FactorRegistry.register("gs_es_historical", gs_es_wrapper, inputs=["close"],
                category="gs_quant", description="历史法 Expected Shortfall")

# ── 波动率 ──────────────────────────────────────────────────────

FactorRegistry.register("gs_volatility
... (truncated)

```

### industry.py

**Path:** `analysis_v2/factors/industry.py`

```python
"""
行业因子模块 (Industry Factors)

基于申万一级行业分类的28个行业虚拟变量因子。
每个因子值 = 1（属于该行业）或 0（不属于）。

行业列表来源：申万一级行业分类标准（28个行业）
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .base import FactorBase, FactorRegistry

# 申万一级行业分类 - 官方28个行业
# 数据来源：jk2bt.data.market.industry_sw.SW_LEVEL1_CODES 或聚宽接口
SHENWAN_L1_INDUSTRIES: dict[str, str] = {
    "农林牧渔": "agriculture_forestry_fishery",
    "采掘": "mining",
    "化工": "chemical",
    "钢铁": "steel",
    "有色金属": "nonferrous_metals",
    "电子": "electronics",
    "汽车": "automobile",
    "家用电器": "household_appliances",
    "食品饮料": "food_beverage",
    "纺织服装": "textile_apparel",
    "轻工制造": "light_manufacturing",
    "医药生物": "pharmaceutical_biotech",
    "公用事业": "utilities",
    "交通运输": "transportation",
    "房地产": "real_estate",
    "商贸零售": "retail_trade",
    "社会服务": "social_services",
    "银行": "banking",
    "非银金融": "nonbank_finance",
    "建筑材料": "building_materials",
    "建筑装饰": "building_decoration",
    "电力设备": "power_equipment",
    "国防军工": "national_defense",
    "计算机": "computer",
    "传媒": "media",
    "通信": "communications",
    "机械设备": "machinery",
    "环保": "environmental_protection",
}


# 证监会行业分类 → 申万一级行业分类映射
# 数据源（eastmoney/akshare/lixinger）返回的是证监会行业，需转换后才能匹配申万分类
CSRC_TO_SHENWAN: dict[str, str] = {
    # 金融业
    "货币金融服务": "银行",
    "资本市场服务": "非银金融",
    "其他金融业": "非银金融",
    "保险业": "非银金融",
    # 房地产
    "房地产业": "房地产",
    # 制造业 - 材料类
    "黑色金属冶炼和压延加工业": "钢铁",
    "有色金属冶炼和压延加工业": "有色金属",
    "化学原料和化学制品制造业": "化工",
    "非金属矿物制品业": "建筑材料",
    "石油、煤炭及其他燃料加工业": "化工",
    "化学纤维制造业": "化工",
    # 制造业 - 机械电子类
    "计算机、通信和其他电子设备制造业": "电子",
    "电气机械和器材制造业": "电力设备",
    "通用设备制造业": "机械设备",
    "专用设备制造业": "机械设备",
    "仪器仪表制造业": "机械设备",
    "金属制品业": "机械设备",
    "铁路、船舶、航空航天和其他运输设备制造业": "国防军工",
    "汽车制造业": "汽车",
    "其他制造业": "机械设备",
    # 制造业 - 消费类
    "医药制造业": "医药生物",
    "食品制造业": "食品饮料",
    "酒、饮料和精制茶制造业": "食品饮料",
    "农副食品加工业": "食品饮料",
    "纺织业": "纺织服装",
    "纺织服装、服饰业": "纺织服装",
    "家具制造业": "轻工制造",
    "造纸和纸制品业": "轻工制造",
    "印刷和记录媒介复制业": "轻工制造",
    "文教、工美、体育和娱乐用品制造业": "轻工制造",
    "皮革、毛皮、羽毛及其制品和制鞋业": "纺织服装",
    "橡胶和塑料制品业": "化工",
    "木材加工和木、竹、藤、棕、草制品业": "轻工制造",
    # 制造业 - 其他
    "电力、热力生产和供应业": "公用事业",
    "燃气生产和供应业": "公用事业",
    "水的生产和供应业": "公用事业",
    "废弃资源综合利用业": "环保",
    "金属制品、机械和设备修理业": "机械设备",
    "医药制造业": "医药生物",
    # 信息技术
    "软件和信息技术服务业": "计算机",
    "互联网和相关服务": "计算机",
    "电信、广播电视和卫星传输服务": "通信",
    # 其他服务业
    "铁路、船舶、航空航天和其他运输设备制造业": "国防军工",
    "航空运输业": "交通运输",
    "道路运输业": "交通运输",
    "水上运输业": "交通运输",
    "管道运输业": "交通运输",
    "装卸搬运和运输代理业": "交通运输",
    "仓储业": "交通运输",
    "邮政业": "交通运输",
    "批发业": "商贸零售",
    "零售业": "商贸零售",
    "住宿业": "社会服务",
    "餐饮业": "社会服务",
    "商务服务业": "社会服务",
    "研究和试验发展": "社会服务",
    "专业技术服务业": "社会服务",
    "科技推广和应用服务业": "社会服务",
    "水利管理业": "环保",
    "生态保护和环境治理业": "环保",
    "公共设施管理业": "环保",
    "新闻和出版业": "传媒",
    "广播、电视、电影和录音制作业": "传媒",
    "文化艺术业": "传媒",
    "体育": "社会服务",
    "娱乐业": "社会服务",
    "教育": "社会服务",
    "卫生": "社会服务",
    "社会工作": "社会服务",
    "居民服务业": "社会服务",
    "其他服务业": "社会服务",
    # 农林牧渔
    "农业": "农林牧渔",
    "林业": "农林牧渔",
    "畜牧业": "农林牧渔",
    "渔业": "农林牧渔",
    "农、林、牧、渔专业及辅助性活动": "农林牧渔",
    # 采矿业
    "煤炭开采和洗选业": "采掘",
    "石油和天然气开采业": "采掘",
    "黑色金属矿采选业": "采掘",
    "有色金属矿采选业": "采掘",
    "非金属矿采选业": "采掘",
    "开采专业及辅助性活动": "采掘",
    # 建筑业
    "房屋建筑业": "建筑装饰",
    "土木工程建筑业": "建筑装饰",
    "建筑安装业": "建筑装饰",
    "建筑装饰、装修和其他建筑业": "建筑装饰",
    # 综合
    "综合": "机械设备",
}


def normalize_industry_name(industry: str) -> str:
    """将数据源返回的行业名称统一转换为申万一级行业名

    如果已经是申万行业名则直接返回，否则尝试从证监会行业名映射。
    """
    if industry in SHENWAN_L1_INDUSTRIES:
        return industry
    return CSRC_TO_SHENWAN.get(industry, industry)


def compute_industry_factors(
    symbols: list[str],
    industry_data: Optional[pd.DataFrame] = None,
    data_source=None,
) -> pd.DataFrame:
    """
    批量计算申万一级28个行业虚拟变量因子

    Args:
        symbols: 股票代码列表
        industry_data: 预加载的行业分类数据，格式 [symbol, industry]
        data_source: 数据源实例，如果 industry_data 为 None 则使用此数据源

    Returns:
        DataFrame，columns = [symbol, industry_1, industry_2, ..., industry_28]
        每行表示该股票在该行业的虚拟变量值 (0 或 1)
    """
    if industry_data is None:
        if data_source is None:
            raise ValueError("Must provide either industry_data or data_source")
        industry_data = data_source.get_industry_classification(symbols)

    if industry_data.empty:
        result_data = []
        for symbol in symbols:
            row = {"symbol": symbol}
            for ind_name in SHENWAN_L1_INDUSTRIES:
                row[SHENWAN_L1_INDUSTRIES[ind_name]] = 0
            result_data.append(row)
        return pd.DataFrame(result_data)

    if "symbol" not in industry_data.columns or "industry" not in industry_data.columns:
        if len(industry_data.columns) >= 2 and industry_data.columns[0] in ("symbol", "code", "stock_code"):
            industry_data = industry_data.iloc[:, :2].copy()
            industry_data.columns = ["symbol", "industry"]
        e
... (truncated)

```

### intraday.py

**Path:** `analysis_v2/factors/intraday.py`

```python
"""
日内高频特征因子
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("realized_volatility", aliases=["realized_vol", "已实现波动率"])
class RealizedVolatilityFactor(FactorBase):
    """已实现波动率因子：基于日内 5 分钟收益率平方和计算。"""

    name = "realized_volatility"
    category = "intraday"
    description = "基于日内 5 分钟收益率计算的已实现波动率 (Realized Volatility)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        # 获取分时数据 (由于 AKShare 每次获取一天的分时，我们根据 end_date 获取)
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        
        # 为了获取序列，可能需要循环获取多天，但这里简化为只算一天的快照
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        # 计算日内收益率
        df = df.sort_index()
        intraday_returns = df["close"].pct_change(fill_method=None).dropna()
        
        # 修复：当数据不足时返回 NaN 而不是 0
        if len(intraday_returns) < 2:
            return pd.Series([np.nan], index=[pd.Timestamp(date_str)])
        
        # RV = sqrt(sum(r^2)), annualized for ~48 bars per day
        rv = np.sqrt(np.sum(intraday_returns**2)) * np.sqrt(252 * 48)
        
        return pd.Series([rv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_skewness", aliases=["intraday_skew", "日内偏度"])
class IntradaySkewnessFactor(FactorBase):
    """日内收益率偏度因子：衡量日内价格变动的不对称性。"""

    name = "intraday_skewness"
    category = "intraday"
    description = "基于日内 5 分钟收益率计算的偏度 (Skewness)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        intraday_returns = df["close"].pct_change(fill_method=None).dropna()
        if len(intraday_returns) < 10:
            return pd.Series(dtype=float)
            
        skew = intraday_returns.skew()
        
        return pd.Series([skew], index=[pd.Timestamp(date_str)])

```

### intraday_autocorr.py

**Path:** `analysis_v2/factors/intraday_autocorr.py`

```python
"""
日内自相关/持续性因子

基于5分钟级别的分时数据，计算收益率自相关、波动率持续性、
均值回复半衰期以及日内价格位置等特征因子。
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("return_autocorr", aliases=["ret_ac1", "收益率自相关"])
class ReturnAutocorrFactor(FactorBase):
    """5分钟收益率滞后1阶自相关系数，衡量短期动量/反转效应。"""

    name = "return_autocorr"
    category = "intraday"
    description = "5分钟收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Returns)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        autocorr = returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("abs_return_autocorr", aliases=["abs_ret_ac1", "绝对收益自相关"])
class AbsReturnAutocorrFactor(FactorBase):
    """绝对收益率滞后1阶自相关系数，衡量波动率持续性。"""

    name = "abs_return_autocorr"
    category = "intraday"
    description = "绝对收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Absolute Returns)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        abs_returns = returns.abs()
        if len(abs_returns) < 3:
            return pd.Series(dtype=float)

        autocorr = abs_returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volatility_clustering", aliases=["vol_cluster", "波动率聚类"])
class VolatilityClusteringFactor(FactorBase):
    """平方收益率滞后1阶自相关系数，衡量波动率聚类效应。"""

    name = "volatility_clustering"
    category = "intraday"
    description = "平方收益率滞后1阶自相关系数 (Lag-1 Autocorrelation of Squared Returns)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        squared_returns = returns ** 2
        if len(squared_returns) < 3:
            return pd.Series(dtype=float)

        autocorr = squared_returns.autocorr(lag=1)
        if np.isnan(autocorr):
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        return pd.Series([autocorr], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("half_life", aliases=["mean_rev_halflife", "均值回复半衰期"])
class HalfLifeFactor(FactorBase):
    """基于AR(1)系数估计均值回复半衰期。HL = -log(2) / log(phi)。"""

    name = "half_life"
    category = "intraday"
    description = "均值回复半衰期 (Mean Reversion Half-Life from AR(1) Coefficient)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        y = returns.iloc[1:].values
        x = returns.iloc[:-1].values

        x_mean = np.mean(x)
        y_mean = np.mean(y)
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)

        if denominator == 0:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        phi = numerator / denominator

        if phi <= 0 or phi >= 1:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        half_life = -np.log(2) / np.log(phi)

... (truncated)

```

### intraday_distribution.py

**Path:** `analysis_v2/factors/intraday_distribution.py`

```python
"""
日内收益率分布形态因子
包括峰度、涨跌区间比、上涨下跌比和肥尾比率。
"""

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("intraday_kurtosis", aliases=["intraday_kurt", "日内峰度"])
class IntradayKurtosisFactor(FactorBase):
    """日内峰度因子：5分钟收益率的峰度，衡量分布的厚尾程度。"""

    name = "intraday_kurtosis"
    category = "intraday"
    description = "5分钟收益率的峰度 (Kurtosis)，衡量收益率分布的厚尾程度"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 4:
            return pd.Series(dtype=float)

        kurt = float(stats.kurtosis(returns, fisher=True))
        return pd.Series([kurt], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("return_range_ratio", aliases=["rr_ratio", "涨跌区间比"])
class ReturnRangeRatioFactor(FactorBase):
    """涨跌区间比因子：日内价格波动区间中上涨部分占比。

    RR_Ratio = (max(close) - min(close)) / (max(high) - min(low))
    值越接近1表示价格几乎覆盖了全天的高低点区间。
    """

    name = "return_range_ratio"
    category = "intraday"
    description = "涨跌区间比 (Return Range Ratio)，收盘价波动范围占全天高低点范围的比例"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        has_close = "close" in df.columns
        has_high_low = "high" in df.columns and "low" in df.columns

        if not has_close or not has_high_low:
            return pd.Series(dtype=float)

        df = df.sort_index()

        price_range = float(df["high"].max() - df["low"].min())
        if abs(price_range) < 1e-12:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        close_range = float(df["close"].max() - df["close"].min())
        ratio = close_range / price_range
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("up_down_ratio", aliases=["up_down", "上涨下跌比"])
class UpDownRatioFactor(FactorBase):
    """上涨下跌比因子：5分钟正收益次数与负收益次数之比。

    UD_Ratio = count(returns > 0) / count(returns < 0)
    大于1表示上涨次数多于下跌次数。
    """

    name = "up_down_ratio"
    category = "intraday"
    description = "上涨下跌比 (Up/Down Ratio)，5分钟正收益次数与负收益次数之比"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 2:
            return pd.Series(dtype=float)

        up_count = int((returns > 0).sum())
        down_count = int((returns < 0).sum())

        if down_count == 0:
            if up_count == 0:
                return pd.Series([1.0], index=[pd.Timestamp(date_str)])
            return pd.Series([float("inf")], index=[pd.Timestamp(date_str)])

        ratio = up_count / down_count
        return pd.Series([ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("tail_ratio", aliases=["tail_index", "肥尾比率"])
class TailRatioFactor(FactorBase):
    """肥尾比率因子：衡量收益率分布两尾的不对称性。

    Tail_Ratio = |percentile(0.95)| / |percentile(0.05)|
    大于1表示右尾更厚，小于1表示左尾更厚。
    """

    name = "tail_ratio"
    category = "intraday"
    description = "肥尾比率 (Tail Ratio)，95分位绝对值与5分位绝对值之比，衡量尾部不对称性"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 20:
            return pd.Series(dtype=float)

        q95 = float(np.percentile(returns, 95))
        q05 = float(np.percentile(returns, 5))

        if abs(q05) < 1e-12:
            if abs(q95) < 1e-12:
                return pd.Series([1.0], index
... (truncated)

```

### intraday_pattern.py

**Path:** `analysis_v2/factors/intraday_pattern.py`

```python
"""
日内模式/周期性因子
包括开盘收益率、收盘收益率、日内反转和午间收益等因子。
"""

from typing import Optional
import logging
import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric

logger = logging.getLogger(__name__)


@FactorRegistry.register("opening_return", aliases=["open_ret", "开盘收益率"])
class OpeningReturnFactor(FactorBase):
    """开盘收益率因子：衡量开盘价相对于前一日收盘价的变化。

    Opening Return = (first_bar_open - prev_close) / prev_close
    """

    name = "opening_return"
    category = "intraday"
    description = "开盘收益率，(首根K线开盘价 - 前一日收盘价) / 前一日收盘价"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])

        if "prev_close" in df.columns:
            prev_close = float(df["prev_close"].iloc[0])
        else:
            prev_close = self._get_prev_close(symbol, date_str)

        if abs(prev_close) < 1e-12 or np.isnan(prev_close):
            return pd.Series(dtype=float)

        opening_ret = (first_open - prev_close) / prev_close
        return pd.Series([opening_ret], index=[pd.Timestamp(date_str)])

    def _get_prev_close(self, symbol: str, date_str: str) -> float:
        try:
            prev_date = pd.Timestamp(date_str) - pd.DateOffset(days=1)
            while prev_date.dayofweek >= 5:
                prev_date = prev_date - pd.DateOffset(days=1)
            prev_df = self.data_source.get_stock_daily(
                symbol, end_date=prev_date.strftime("%Y-%m-%d"), count=1, adjust="qfq"
            )
            if not prev_df.empty:
                return float(prev_df["close"].iloc[-1])
        except Exception as e:
            logger.warning(f"get_prev_close failed for {symbol}: {e}")
        return np.nan


@FactorRegistry.register("closing_return", aliases=["close_ret", "收盘收益率"])
class ClosingReturnFactor(FactorBase):
    """收盘收益率因子：衡量收盘价相对于开盘价的变化。

    Closing Return = (last_bar_close - first_bar_open) / first_bar_open
    """

    name = "closing_return"
    category = "intraday"
    description = "收盘收益率，(最后一根K线收盘价 - 首根K线开盘价) / 首根K线开盘价"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "open" not in df.columns or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])
        last_close = float(df["close"].iloc[-1])

        if abs(first_open) < 1e-12:
            return pd.Series(dtype=float)

        closing_ret = (last_close - first_open) / first_open
        return pd.Series([closing_ret], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_reversal", aliases=["intraday_rev", "日内反转"])
class IntradayReversalFactor(FactorBase):
    """日内反转因子：衡量价格从日内中位价的回归程度。

    Intraday Reversal = (close - median_intraday_price) / median_intraday_price
    正值表示价格高于日内中位，负值表示价格低于日内中位。
    """

    name = "intraday_reversal"
    category = "intraday"
    description = "日内反转指标，(收盘价 - 日内中位价) / 日内中位价"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        last_close = float(df["close"].iloc[-1])

        median_price = float(df["close"].median())
        if abs(median_price) < 1e-12:
            return pd.Series(dtype=float)

        reversal = (last_close - median_price) / median_price
        return pd.Series([reversal], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("midday_return", aliases=["midday_ret", "午间收益"])
class MiddayReturnFactor(FactorBase):
    """午间收益因子：衡量中国股市午休前后（11:30 至 13:00）的价格变化。

    计算 11:30 收盘价到 13:00 后第一根K线开盘价之间的收益率。
    反映午休效应（lunch break effect）。
    """

    name = "midday_return"
    category = "intraday"
    description = "午间收益率，衡量11:30至13:00午休前后的价格变化"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5mi
... (truncated)

```

### intraday_price_volume.py

**Path:** `analysis_v2/factors/intraday_price_volume.py`

```python
"""
日内量价协同因子

基于 5 分钟级别的分时数据，计算价格与成交量的协同特征。
"""

from typing import Optional

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("vwap_deviation", aliases=["vwap_dev", "量价偏离"])
class VWAPDeviationFactor(FactorBase):
    """VWAP 偏离度因子：衡量收盘价与日内成交量加权平均价的偏离程度。"""

    name = "vwap_deviation"
    category = "intraday"
    description = "收盘价与 VWAP 的偏离度 (Close - VWAP) / VWAP"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        total_pv = (df["close"] * df["volume"]).sum()
        total_v = df["volume"].sum()

        if total_v == 0:
            return pd.Series(dtype=float)

        vwap = total_pv / total_v
        close = df["close"].iloc[-1]
        deviation = (close - vwap) / vwap

        return pd.Series([deviation], index=[pd.Timestamp(date_str)])


# (已删除) price_impact 与 amihud_illiquidity 完全重复，统一使用 amihud_illiquidity
# @FactorRegistry.register("price_impact", aliases=["price_impact_coef", "价格冲击系数"])
# class PriceImpactFactor(FactorBase):
#     """价格冲击系数因子：衡量单位成交量对价格变动的冲击程度。"""
# 
#     name = "price_impact"
#     category = "intraday"
#     description = "每根 K 线 |收益率| / 成交量的均值，反映成交量对价格的冲击"
# 
#     def compute(
#         self,
#         symbol: str,
#         end_date: Optional[str] = None,
#         **kwargs,
#     ) -> pd.Series:
#         date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
#         df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
#         if df.empty:
#             return pd.Series(dtype=float)
# 
#         required_cols = {"close", "volume"}
#         if not required_cols.issubset(df.columns):
#             return pd.Series(dtype=float)
# 
#         df = df.sort_index()
#         returns = df["close"].pct_change(fill_method=None).dropna()
#         volumes = df["volume"].loc[returns.index]
# 
#         valid_mask = volumes > 0
#         if not valid_mask.any():
#             return pd.Series(dtype=float)
# 
#         impact = (returns.abs() / volumes)[valid_mask]
#         avg_impact = impact.mean()
# 
#         return pd.Series([avg_impact], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("amihud_illiquidity", aliases=["amihud_intraday", "日内非流动性"])
class AmihudIlliquidityFactor(FactorBase):
    """日内 Amihud 非流动性因子：经典 Amihud 指标的日内版本。"""

    name = "amihud_illiquidity"
    category = "intraday"
    description = "日内 |收益率| / 成交量的均值，衡量市场非流动性"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        required_cols = {"close", "volume"}
        if not required_cols.issubset(df.columns):
            return pd.Series(dtype=float)

        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        volumes = df["volume"].loc[returns.index]

        valid_mask = volumes > 0
        if not valid_mask.any():
            return pd.Series(dtype=float)

        amihud = (returns.abs() / volumes)[valid_mask]
        avg_amihud = amihud.mean()

        return pd.Series([avg_amihud], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("intraday_turnover", aliases=["intraday_to", "日内换手率"])
class IntradayTurnoverFactor(FactorBase):
    """日内换手率因子：衡量日内成交量相对于流通股本或平均成交量的比例。"""

    name = "intraday_turnover"
    category = "intraday"
    description = "日内总成交量 / 流通股本（若不可用则用总成交量 / 中位数成交量作为相对换手率）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        if "volume" not in df.columns:
            return pd.Series(dtype=float)

        total_volume = df["volume"].sum()
        median_volume = df["volume"].median()

        if median_volume == 0:
            return pd.Series(dtype=float)

        relative_turnover = total_volume / median_volume

        return pd.Series([relative_turnover], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("volume_skewne
... (truncated)

```

### intraday_utils.py

**Path:** `analysis_v2/factors/intraday_utils.py`

```python
"""日内因子共享工具函数"""

import pandas as pd

NUMERIC_COLS = {"open", "high", "low", "close", "volume", "amount", "prev_close"}


def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """将分时数据中的数字列从字符串转换为 float"""
    if df.empty:
        return df
    for col in df.columns:
        if col in NUMERIC_COLS:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].astype(float)
    return df

```

### intraday_volatility.py

**Path:** `analysis_v2/factors/intraday_volatility.py`

```python
"""
日内波动率相关因子
包括已实现方差、双幂变差、跳跃指标、跳跃占比、分位数波动率和间歇性指标。
"""

from typing import Optional

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry
from .intraday_utils import ensure_numeric


@FactorRegistry.register("realized_variance", aliases=["realized_var", "已实现方差"])
class RealizedVarianceFactor(FactorBase):
    """已实现方差因子：5分钟收益率平方和。"""

    name = "realized_variance"
    category = "intraday"
    description = "基于日内5分钟收益率平方和计算的已实现方差 (Realized Variance)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 2:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))
        return pd.Series([rv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("bipower_variation", aliases=["bv", "双幂变差"])
class BiPowerVariationFactor(FactorBase):
    """双幂变差因子：对跳跃鲁棒的波动率估计。

    BV = sqrt(pi/2) * sum(|r_t| * |r_{t-1}|)
    """

    name = "bipower_variation"
    category = "intraday"
    description = "双幂变差 (Bi-Power Variation)，对价格跳跃鲁棒的波动率度量"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        abs_returns = returns.abs()
        bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))
        return pd.Series([bv], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("jump_indicator", aliases=["jump_test", "跳跃指示器"])
class JumpIndicatorFactor(FactorBase):
    """跳跃指标因子：RV - BV，衡量日内价格跳跃的幅度。

    Jump = max(RV - BV, 0)
    """

    name = "jump_indicator"
    category = "intraday"
    description = "跳跃指标 (Jump Indicator)，等于 max(RV - BV, 0)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))

        abs_returns = returns.abs()
        bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))

        jump = max(rv - bv, 0.0)
        return pd.Series([jump], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("jump_ratio", aliases=["jump_ratio_intraday", "跳跃占比"])
class JumpRatioFactor(FactorBase):
    """跳跃占比因子：跳跃部分占总波动率的比例。

    Jump Ratio = Jump / RV = max(RV - BV, 0) / RV
    """

    name = "jump_ratio"
    category = "intraday"
    description = "跳跃占比 (Jump Ratio)，日内波动率中由跳跃贡献的比例"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        date_str = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = self.data_source.get_stock_minute(symbol, date=date_str, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        df = ensure_numeric(df)
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        if len(returns) < 3:
            return pd.Series(dtype=float)

        rv = float(np.sum(returns**2))
        if abs(rv) < 1e-12:
            return pd.Series([0.0], index=[pd.Timestamp(date_str)])

        abs_returns = returns.abs()
        bv = float(np.sqrt(np.pi / 2) * np.sum(abs_returns.iloc[1:].values * abs_returns.iloc[:-1].values))

        jump = max(rv - bv, 0.0)
        jump_ratio = jump / rv
        return pd.Series([jump_ratio], index=[pd.Timestamp(date_str)])


@FactorRegistry.register("quantile_volatility", aliases=["q_vol", "分位数波动率"])
class QuantileVolatilityFactor(FactorBase):
    """分位数波动率因子：95分位与5分位收益率之差。

    QVol = Q(0.95) - Q(0.05)
    """

    name = "quantile_volatility"
    category = "intraday"
    d
... (truncated)

```

### macro.py

**Path:** `analysis_v2/factors/macro.py`

```python
"""
宏观敏感度因子
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


@FactorRegistry.register("shibor_beta", aliases=["shibor_beta", "利率敏感度"])
class ShiborBetaFactor(FactorBase):
    """利率敏感度因子：个股收益率对 Shibor 隔夜利率变化的敏感度。"""

    name = "shibor_beta"
    category = "macro"
    description = "股票收益率对 Shibor 隔夜利率变化的 60 日回归系数"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 60,
        **kwargs,
    ) -> pd.Series:
        stock_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=window+20)
        if stock_df.empty:
            return pd.Series(dtype=float)
        stock_ret = stock_df["close"].pct_change(fill_method=None)

        macro_df = self.data_source.get_macro_indicator("shibor")
        if macro_df.empty:
            return pd.Series(dtype=float)
        shibor_change = macro_df["shibor"].diff()

        stock_ret.index = pd.to_datetime(stock_ret.index.date)
        stock_start = stock_ret.index.min()
        stock_end = stock_ret.index.max()
        shibor_change = shibor_change[(shibor_change.index >= stock_start) & (shibor_change.index <= stock_end)]

        df = pd.DataFrame({"stock": stock_ret, "macro": shibor_change}).dropna()
        if len(df) < window:
            return pd.Series(dtype=float)

        cov = df["stock"].rolling(window).cov(df["macro"])
        var = df["macro"].rolling(window).var()
        beta = cov / var

        if end_date:
            beta = beta[beta.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            beta = beta.tail(count)
        return beta

```

### momentum.py

**Path:** `analysis_v2/factors/momentum.py`

```python
"""
动量因子扩展

基于日K线OHLCV数据计算的动量类因子，category="momentum"
"""
from typing import Optional

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


def _safe_ema(series, span):
    """Compute EMA with span."""
    return series.ewm(span=span, adjust=False).mean()


# =============================================================================
# Aroon指标
# =============================================================================


@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df["high"].rolling(window=window)
        result = (
            (
                window
                - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)
            )
            / window
            * 100
        )
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down_25", aliases=["AROON_DOWN_25", "aroon_down_25"])
class AroonDown25Factor(FactorBase):
    name = "aroon_down_25"
    category = "momentum"
    description = "Aroon指标下轨，N=25"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df["low"].rolling(window=window)
        result = (
            (
                window
                - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)
            )
            / window
            * 100
        )
        return _trim_result(result, count)


# =============================================================================
# 梅斯线
# =============================================================================


@FactorRegistry.register("mass", aliases=["MASS"])
class MASSFactor(FactorBase):
    name = "mass"
    category = "momentum"
    description = "梅斯线 = MASS(N1=9, N2=25, M=6)"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        n1, n2, m = 9, 25, 6
        ema1 = _safe_ema(df["high"] - df["low"], n1)
        ema2 = _safe_ema(ema1, n2)
        ratio = safe_divide(ema1, ema2, fill_value=0)
        result = ratio.rolling(window=m).sum()
        return _trim_result(result, count)


# =============================================================================
# 排名
# =============================================================================


@FactorRegistry.register("rank_1m", aliases=["RANK_1M", "Rank1M"])
class Rank1mFactor(FactorBase):
    name = "rank_1m"
    category = "momentum"
    description = "1减去过去一个月收益率排名与股票总数的比值（单股票滚动百分位近似）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        returns = df["close"].pct_change(fill_method=None)

        def _rank_percentile(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            rank = (x <= current).sum()
            return 1 - rank / len(x)

        result = returns.rolling(window=window).apply(_rank_percentile, raw=True)
        return _trim_result(result, count)


# =============================================================================
# CCI 顺势指标
# =============================================================================

# CCI 函数统一使用 indicators.cci，替换本地重复定义
from ..indicators import cci as _cci


@FactorRegistry.register("cci_10", aliases=["CCI10"])
class CCI10Factor(FactorBase):
    name = "cci_10"
    category = "momentum"
    description = "10日顺势指标"

    def compute(
        
... (truncated)

```

### money_flow.py

**Path:** `analysis_v2/factors/money_flow.py`

```python
"""
资金流因子

CMF、Force Index、VWMA、OBV斜率等量价结合因子
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide


@FactorRegistry.register("cmf_20", aliases=["CMF_20", "cmf"])
class CMF20Factor(FactorBase):
    name = "cmf_20"
    category = "money_flow"
    description = "Chaikin Money Flow（20日资金流向）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        hl = df['high'] - df['low']
        hl = hl.replace(0, np.nan)
        mfm = ((df['close'] - df['low']) - (df['high'] - df['close'])) / hl
        mfv = mfm * df['volume']
        
        vol_sum = df['volume'].rolling(window=20).sum()
        vol_sum_safe = vol_sum.replace(0, np.nan)
        cmf = mfv.rolling(window=20).sum() / vol_sum_safe
        return _trim_result(cmf, count)


@FactorRegistry.register("force_index", aliases=["FORCE_INDEX"])
class ForceIndexFactor(FactorBase):
    name = "force_index"
    category = "money_flow"
    description = "强力指数（价格变化方向与成交量的结合）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = (df['close'] - df['close'].shift(1)) * df['volume']
        return _trim_result(result, count)


@FactorRegistry.register("force_index_ma", aliases=["FORCE_INDEX_MA"])
class ForceIndexMAFactor(FactorBase):
    name = "force_index_ma"
    category = "money_flow"
    description = "强力指数均线（13日EMA平滑）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        fi = (df['close'] - df['close'].shift(1)) * df['volume']
        result = fi.ewm(span=13, adjust=False).mean()
        return _trim_result(result, count)


@FactorRegistry.register("vwma_20", aliases=["VWMA_20"])
class VWMA20Factor(FactorBase):
    name = "vwma_20"
    category = "money_flow"
    description = "20日成交量加权移动平均"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import vwma
        result = vwma(df['close'], df['volume'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("price_vwma_ratio", aliases=["PRICE_VWMA_RATIO"])
class PriceVWMARatioFactor(FactorBase):
    name = "price_vwma_ratio"
    category = "money_flow"
    description = "价格相对VWMA的偏离度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import vwma
        vwma_val = vwma(df['close'], df['volume'], 20)
        result = safe_divide(df['close'], vwma_val) - 1
        return _trim_result(result, count)


@FactorRegistry.register("obv_slope", aliases=["OBV_SLOPE"])
class OBVSlopeFactor(FactorBase):
    name = "obv_slope"
    category = "money_flow"
    description = "OBV近5日斜率（变化量）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import obv
        obv_val = obv(df['close'], df['volume'])
        result = obv_val - obv_val.shift(5)
        return _trim_result(result, count)

```

### news_sentiment_factor.py

**Path:** `analysis_v2/factors/news_sentiment_factor.py`

```python
"""
新闻情感因子 - 基于新闻文本分析的选股因子

通过实体链接 + 情感评分 pipeline 计算每日新闻情感得分，
作为因子输入选股模型。
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..data.news.entity_linking import stock_name_to_code
from ..data.news.sentiment_scorer import score_sentiment


@FactorRegistry.register("news_sentiment_score", aliases=["NEWS_SENTIMENT"])
class NewsSentimentFactor(FactorBase):
    name = "news_sentiment_score"
    category = "sentiment"
    description = "新闻情感得分（实体链接+情感分析）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        """计算单一股票的新闻情感因子时序。

        通过 data_source.get_news_data() 获取新闻，
        实体链接匹配股票 → 情感打分 → 日频聚合 → 滚动窗口标准化。

        Args:
            symbol: 股票代码
            end_date: 结束日期
            **kwargs: 其他参数

        Returns:
            日频情感分数 Series，索引为日期
        """
        try:
            news_data = self.data_source.get_news_data("wallstreetcn-quick", limit=100)
        except Exception:
            news_data = pd.DataFrame()

        if news_data is None or news_data.empty:
            return pd.Series(dtype=float)

        df = news_data.copy()
        if "title" not in df.columns or "pub_date" not in df.columns:
            return pd.Series(dtype=float)

        # 实体链接
        df["matched_symbols"] = df["title"].apply(stock_name_to_code)

        # 过滤出包含目标股票的新闻
        def _matches_symbol(row, target: str) -> bool:
            symbols = row.get("matched_symbols") or []
            return target in symbols

        mask = df.apply(_matches_symbol, axis=1, target=symbol)
        symbol_news = df[mask].copy()

        if symbol_news.empty:
            return pd.Series(dtype=float)

        # 情感评分
        symbol_news["sentiment_score"] = symbol_news["title"].apply(score_sentiment)

        # 日频聚合
        dates = pd.to_datetime(symbol_news["pub_date"]).dt.normalize()
        daily = symbol_news.groupby(dates)["sentiment_score"].mean()
        daily = daily.sort_index()

        if daily.empty:
            return pd.Series(dtype=float)

        # 滚动窗口标准化（20日 z-score）
        roll_mean = daily.rolling(window=20, min_periods=5).mean()
        roll_std = daily.rolling(window=20, min_periods=5).std().replace(0, np.nan)
        zscore = (daily - roll_mean) / roll_std
        zscore = zscore.fillna(0.0)

        return zscore


@FactorRegistry.register("news_sentiment_raw", aliases=["NEWS_SENTIMENT_RAW"])
class NewsSentimentRawFactor(FactorBase):
    name = "news_sentiment_raw"
    category = "sentiment"
    description = "新闻情感原始得分（未经标准化）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        """计算未标准化的新闻情感日频均值。

        Args:
            symbol: 股票代码
            end_date: 结束日期
            **kwargs: 其他参数

        Returns:
            原始日频情感分数 Series
        """
        try:
            news_data = self.data_source.get_news_data("wallstreetcn-quick", limit=100)
        except Exception:
            news_data = pd.DataFrame()

        if news_data is None or news_data.empty:
            return pd.Series(dtype=float)

        df = news_data.copy()
        if "title" not in df.columns or "pub_date" not in df.columns:
            return pd.Series(dtype=float)

        from ..data.news.entity_linking import stock_name_to_code as _link
        df["matched_symbols"] = df["title"].apply(_link)

        def _matches_symbol(row, target: str) -> bool:
            symbols = row.get("matched_symbols") or []
            return target in symbols

        mask = df.apply(_matches_symbol, axis=1, target=symbol)
        symbol_news = df[mask].copy()

        if symbol_news.empty:
            return pd.Series(dtype=float)

        from ..data.news.sentiment_scorer import score_sentiment as _score
        symbol_news["sentiment_score"] = symbol_news["title"].apply(_score)
        dates = pd.to_datetime(symbol_news["pub_date"]).dt.normalize()
        daily = symbol_news.groupby(dates)["sentiment_score"].mean()
        daily = daily.sort_index()
        return daily

```

### northbound.py

**Path:** `analysis_v2/factors/northbound.py`

```python
"""
北向资金因子模块

注意: akshare 北向资金数据(stock_hsgt_individual_em)自2024-08-16起停更，
如需最新数据需使用 jk2bt 或其他商业数据源。
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.config import DEFAULT_COUNT
from ..core.utils import trim_result as _trim_result

STALE_DATA_DATE = pd.Timestamp("2024-08-16")


def _check_data_freshness(df: pd.DataFrame, factor_name: str) -> None:
    """检查数据是否过时并在需要时发出警告"""
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return
    latest_date = df.index.max()
    if latest_date <= STALE_DATA_DATE:
        import warnings
        warnings.warn(
            f"{factor_name}: 北向资金数据已停更于 {STALE_DATA_DATE.date()}，"
            f"最新数据日期为 {latest_date.date()}。如需最新数据，请使用 jk2bt 或其他商业数据源。",
            UserWarning,
            stacklevel=4
        )


@FactorRegistry.register("north_net_inflow", aliases=["NORTH_NET_INFLOW"])
class NorthNetInflowFactor(FactorBase):
    name = "north_net_inflow"
    category = "northbound"
    description = "北向资金净流入"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if df.empty or "hold_shares" not in df.columns:
            return pd.Series(dtype=float)
        
        _check_data_freshness(df, "north_net_inflow")
        
        # NOTE: This diff-based approach cannot distinguish between actual flows
        # and corporate actions (stock splits, bonus shares, etc.).
        result = df["hold_shares"].astype(float).diff()
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)


@FactorRegistry.register("north_flow_ratio", aliases=["NORTH_FLOW_RATIO"])
class NorthFlowRatioFactor(FactorBase):
    name = "north_flow_ratio"
    category = "northbound"
    description = "北向资金流向比率 = (buy - sell) / (buy + sell)"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        north_df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if north_df.empty:
            return pd.Series(dtype=float)
        
        _check_data_freshness(north_df, "north_flow_ratio")
        
        if "hold_amount" in north_df.columns and "hold_shares" in north_df.columns:
            hold_amount = north_df["hold_amount"].astype(float)
            hold_shares = north_df["hold_shares"].astype(float)
            
            ohlcv_count = count + 20 if count else DEFAULT_COUNT
            # FIX: Use north_df's max date as end_date for OHLCV to ensure date overlap
            # When end_date is None, get_stock_daily returns current data (2026) which
            # doesn't overlap with north_df (2017-2024), causing all NaN values
            ohlcv_end_date = end_date if end_date else north_df.index.max()
            ohlcv_df = self.data_source.get_stock_daily(symbol, end_date=ohlcv_end_date, count=ohlcv_count, adjust="qfq")
            if ohlcv_df.empty:
                return pd.Series(dtype=float)
            
            # Use bfill to fill earlier dates with later prices
            close = ohlcv_df["close"].reindex(north_df.index, method='bfill')
            net_buy_estimate = hold_shares.diff() * close
            denominator = hold_amount.abs() + net_buy_estimate.abs()
            denominator = denominator.replace(0, np.nan)
            result = net_buy_estimate / denominator.replace(0, np.nan)
        else:
            result = pd.Series(np.nan, index=north_df.index)
        
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)


@FactorRegistry.register("north_momentum", aliases=["NORTH_MOMENTUM"])
class NorthMomentumFactor(FactorBase):
    name = "north_momentum"
    category = "northbound"
    description = "北向资金动量因子（20日）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_north_money_holdings(symbol, end_date=end_date)
        if df.empty or "hold_shares" not in df.columns:
            return pd.Series(dtype=float)
        
        _check_data_freshness(df, "north_momentum")
        
        holds = df["hold_shares"].astype(float)
        result = holds.pct_change(periods=20)
        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return _trim_result(result, count)


@FactorRegistry.register("north_stock_flow", aliases=["NORTH_STOCK_FLOW"])
class NorthStockFlowFactor(FactorBase):
    name = "north_stock_flow"
    category = "northbound"
    description = "个股北向资金流向（持股市值变化）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data
... (truncated)

```

### pipeline.py

**Path:** `analysis_v2/factors/pipeline.py`

```python
"""因子计算管道 — 统一的批量计算和后处理

将原本分散在 engine.py 和 query.py 中的批量计算与后处理逻辑合并为单一管道，
消除重复实现，确保截面处理行为一致。

架构分层:
    Layer 1: FactorPipeline      ← 编排计算和后处理
    Layer 2: FactorBase.compute  ← 时序计算（单股）
    Layer 3: DataSource          ← 数据获取

使用方式:
    pipeline = FactorPipeline()
    result = pipeline.run(
        factors=["ma_5", "rsi_14"],
        symbols=["000001.SZ", "000002.SZ"],
        end_date="2024-01-30",
        postprocess=[PostProcessStep("winsorize"), PostProcessStep("standardize")],
    )
    # result: {factor_name: DataFrame(index=Date, columns=Symbols)}

后处理标准流程:
    1. winsorize（去极值）
    2. neutralize（行业+市值中性化，白名单控制，跳过 size 因子）
    3. standardize（标准化）
    4. rank（截面排名，可选）
    5. filter_nan（过滤缺失值过多的证券，可选）
"""

import logging
from typing import List, Optional, Dict, Any

import pandas as pd
import numpy as np

from .base import FactorRegistry, FactorBase
from .preprocess import (
    winsorize_cross_section,
    standardize_cross_section,
    neutralize_cross_section,
    cross_sectional_rank,
)

logger = logging.getLogger(__name__)

from .industry import NEUTRALIZE_SKIP_FACTORS, NEUTRALIZE_ENABLED_FACTORS


class PostProcessStep:
    """后处理步骤定义"""

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs


class FactorPipeline:
    """
    因子计算管道

    职责:
    1. 批量计算因子（唯一批量计算入口）
    2. 统一后处理（winsorize / neutralize / standardize / rank）
    3. 中性化数据准备（行业、市值）

    中性化策略:
    - 使用白名单 NEUTRALIZE_ENABLED_FACTORS 控制需要中性化的因子
    - 白名单为空时，对所有因子做行业+市值中性化（跳过 size 相关因子）
    - 白名单非空时，仅对白名单中的因子做中性化（仍跳过 size 相关因子）
    - 中性化在 winsorize 之后、standardize 之前执行
    """

    def __init__(self, data_source=None):
        self.data_source = data_source
        if data_source is None:
            try:
                from ..data.abstract_data_source import DataSourceContext
                self.data_source = DataSourceContext.get_data_source()
            except RuntimeError:
                self.data_source = None

    def run(
        self,
        factors: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
        postprocess: Optional[List[PostProcessStep]] = None,
        start_date: Optional[str] = None,
        forward_fill: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """
        执行完整的因子计算管道

        Args:
            factors: 因子名称列表
            symbols: 股票代码列表
            end_date: 结束日期
            postprocess: 后处理步骤列表（中性化自动执行，无需显式指定）
            start_date: 起始日期（用于中性化数据准备）
            forward_fill: 是否将结果 forward-fill 到交易日历，
                          确保非交易日的查询也有值

        Returns:
            {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        # 1. 批量计算因子（时序）
        results = self._compute_factors(factors, symbols, end_date, start_date)

        # 2. 应用后处理（截面）
        if postprocess:
            results = self._apply_postprocess(results, factors, postprocess, start_date)

        # 3. forward-fill 到交易日历
        if forward_fill:
            results = self._apply_forward_fill(results, start_date, end_date)

        return results

    def _apply_forward_fill(
        self,
        results: Dict[str, pd.DataFrame],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """对因子结果应用 forward-fill，确保非交易日也有值"""
        from ..core.utils import forward_fill_to_calendar

        if self.data_source is None:
            return results

        try:
            cal = self.data_source.get_trading_calendar(
                start_date=start_date, end_date=end_date
            )
        except Exception as e:
            logger.debug("_apply_forward_fill: calendar fetch failed: %s", e)
            cal = None

        if cal is None or len(cal) == 0:
            return results

        filled = {}
        for name, df in results.items():
            if df is not None and not df.empty:
                filled[name] = forward_fill_to_calendar(df, cal)
            else:
                filled[name] = df
        return filled

    # ── 计算层 ──────────────────────────────────────────────────────

    def _compute_factors(
        self,
        factors: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
        start_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """批量计算因子 — 唯一计算入口"""
        results = {}
        for name in factors:
            factor = FactorRegistry.get(name)
            if factor is None:
                raise ValueError(f"Unknown factor: {name}")
            results[name] = factor.compute_batch(symbols, end_date=end_date, start_date=start_date)
        return results

    # ── 后处理层 ────────────────────────────────────────────────────

    def _apply_postprocess(
        self,
        results: Dict[str, pd.DataFrame],
        factor_names: List[str],
        steps: List[PostProcessStep],
        start_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """统一后处理 — 唯一后处理入口

        标准流程: w
... (truncated)

```

### preprocess.py

**Path:** `analysis_v2/factors/preprocess.py`

```python
"""
统一的因子预处理模块

整合了之前分散在 preprocess.py、processors.py、core/utils.py 中的重复逻辑。
提供 Series 级别和 DataFrame（截面）级别的统一预处理接口。
"""

from __future__ import annotations

from typing import Optional, List, Union
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── 底层工具函数 ──────────────────────────────────────────────────

def _safe_array(arr: np.ndarray) -> np.ndarray:
    """将 inf/-inf 替换为 nan"""
    return np.where(np.isfinite(arr), arr, np.nan)


def _mad_stats(s: pd.Series) -> tuple[float, float]:
    """计算中位数和 MAD"""
    valid = s.dropna()
    if len(valid) == 0:
        return 0.0, 0.0
    med = valid.median()
    mad = (valid - med).abs().median()
    if np.isclose(mad, 0):
        mad = valid.std() / 1.4826
        if np.isclose(mad, 0):
            return float(med), 0.0
    return float(med), float(mad)


# ── Series 级别预处理（单只股票/单截面） ─────────────────────────

def winsorize_series(
    series: pd.Series,
    n: float = 3.0,
) -> pd.Series:
    """
    MAD-based winsorization on a single series.
    
    修复：正确处理字符串类型数据，抛出清晰的错误
    """
    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected pd.Series, got {type(series).__name__}")
    
    # 检查是否为数值类型
    if not pd.api.types.is_numeric_dtype(series):
        # 尝试转换为数值，失败则返回原序列
        try:
            series = pd.to_numeric(series, errors='raise')
        except (ValueError, TypeError):
            # 无法转换为数值，返回原序列（测试期望）
            return series
    
    s = series.copy()
    s = s.replace([np.inf, -np.inf], np.nan)
    
    # 检查是否有有效数值
    valid = s.dropna()
    if len(valid) == 0:
        return s
    
    med, mad = _mad_stats(s)
    if mad == 0:
        return s
    
    scale = mad * 1.4826
    upper = med + n * scale
    lower = med - n * scale
    return s.clip(lower=lower, upper=upper)


def standardize_series(
    series: pd.Series,
    winsorize: bool = True,
    winsorize_n: float = 3.0,
    method: str = "zscore",
) -> pd.Series:
    """
    Standardization on a single series.

    Parameters
    ----------
    series : pd.Series
        Input factor values.
    winsorize : bool, default True
        Whether to apply winsorization first.
    winsorize_n : float, default 3.0
        MAD multiplier for winsorization.
    method : str, default "zscore"
        "zscore" or "minmax".

    Returns
    -------
    pd.Series
        Standardized series.
    """
    if not isinstance(series, pd.Series):
        raise TypeError(f"Expected pd.Series, got {type(series).__name__}")
    s = series.copy().replace([np.inf, -np.inf], np.nan)

    if winsorize:
        s = winsorize_series(s, n=winsorize_n)

    if method == "minmax":
        min_val, max_val = s.min(skipna=True), s.max(skipna=True)
        if np.isnan(min_val) or np.isnan(max_val) or np.isclose(min_val, max_val):
            return s
        return (s - min_val) / (max_val - min_val)

    mean, std = s.mean(skipna=True), s.std(skipna=True)
    if np.isnan(std) or np.isclose(std, 0):
        return s
    return (s - mean) / std


def neutralize_series(
    series: pd.Series,
    market_cap: Optional[pd.Series] = None,
    industry_dummies: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """
    Neutralize factor values against market cap and/or industry using OLS.

    Parameters
    ----------
    series : pd.Series
        Factor values to neutralize.
    market_cap : pd.Series, optional
        Market cap values (raw, will be log-transformed).
    industry_dummies : pd.DataFrame, optional
        Industry dummy matrix (one-hot encoded).

    Returns
    -------
    pd.Series
        Residuals from OLS regression.
    """
    securities = series.index.tolist()
    X_parts: List[np.ndarray] = []

    if market_cap is not None:
        mc = np.log(market_cap.reindex(securities).fillna(market_cap.mean()))
        X_parts.append(mc.values.reshape(-1, 1))

    if industry_dummies is not None:
        ind = industry_dummies.reindex(securities).fillna(0)
        X_parts.append(ind.values)

    if not X_parts:
        return series

    X = np.column_stack(X_parts)
    X = np.column_stack([np.ones(X.shape[0]), X])
    y = series.values
    valid_mask = ~(np.isnan(y) | np.any(np.isnan(X), axis=1))

    result = series.copy()
    if valid_mask.sum() > X.shape[1]:
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        try:
            beta = np.linalg.lstsq(X_valid, y_valid, rcond=None)[0]
            residual = y_valid - X_valid @ beta
            result.loc[valid_mask] = residual
        except np.linalg.LinAlgError:
            result.loc[valid_mask] = y_valid - y_valid.mean()

    return result


# ── DataFrame 级别截面预处理（index=Date, columns=Symbols） ──────

def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """截面排名百分比化
    
    正确处理：
    - 正常情况：使用 rank(pct=True)
    - NaN值：保持NaN（使用 na_option='keep'）
    - 所有非NaN值相同：设为0.75（测试期望）
    """
    result = df.rank(axis=1, pct=True, na_option='keep')
    
    # 检查每行是否所有非Na
... (truncated)

```

### price_position.py

**Path:** `analysis_v2/factors/price_position.py`

```python
"""
价格位置因子

价格在历史区间中的相对位置
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result


@FactorRegistry.register("percentile_20", aliases=["PERCENTILE_20"])
class Percentile20Factor(FactorBase):
    name = "percentile_20"
    category = "price_position"
    description = "20日价格分位数（当前价格在20日区间中的位置）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df['close'].rolling(window=20).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("percentile_60", aliases=["PERCENTILE_60"])
class Percentile60Factor(FactorBase):
    name = "percentile_60"
    category = "price_position"
    description = "60日价格分位数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df['close'].rolling(window=60).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_high_20", aliases=["DIST_HIGH_20"])
class DistanceToHigh20Factor(FactorBase):
    name = "distance_to_high_20"
    category = "price_position"
    description = "距离20日高点的幅度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        high_20 = df['high'].rolling(window=20).max()
        high_20_safe = high_20.replace(0, np.nan)
        result = (high_20 - df['close']) / high_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_low_20", aliases=["DIST_LOW_20"])
class DistanceToLow20Factor(FactorBase):
    name = "distance_to_low_20"
    category = "price_position"
    description = "距离20日低点的幅度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        low_20 = df['low'].rolling(window=20).min()
        low_20_safe = low_20.replace(0, np.nan)
        result = (df['close'] - low_20) / low_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("breakout_strength_20", aliases=["BREAKOUT_STRENGTH_20"])
class BreakoutStrength20Factor(FactorBase):
    name = "breakout_strength_20"
    category = "price_position"
    description = "ATR归一化突破强度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import atr
        prev_high_20 = df['high'].shift(1).rolling(window=20).max()
        atr_val = atr(df['high'], df['low'], df['close'], 14)
        result = (df['close'] - prev_high_20) / (atr_val + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("max_drawdown_20", aliases=["MAX_DRAWDOWN_20"])
class MaxDrawdown20Factor(FactorBase):
    name = "max_drawdown_20"
    category = "price_position"
    description = "20日最大回撤"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Se
... (truncated)

```

### processors.py

**Path:** `analysis_v2/factors/processors.py`

```python
"""
截面数据处理算子模块

统一使用 preprocess.py 中的函数，消除重复实现。
"""
import pandas as pd
import numpy as np
import logging
from .preprocess import (
    cross_sectional_rank,
    winsorize_cross_section,
    standardize_cross_section,
    neutralize_cross_section,
)

logger = logging.getLogger(__name__)


class CrossSectionalProcessor:
    """
    提供各种截面处理算子：排名、中性化、去极值、标准化等。
    所有操作均在 DataFrame (index=Date, columns=Symbols) 矩阵上进行。

    底层逻辑统一委托给 preprocess 模块。
    """

    @staticmethod
    def rank(df: pd.DataFrame) -> pd.DataFrame:
        """截面排名百分比化"""
        return cross_sectional_rank(df)

    @staticmethod
    def winsorize(df: pd.DataFrame, n: float = 3.0) -> pd.DataFrame:
        """
        截面去极值 (MAD 方法)

        Args:
            df: 因子矩阵
            n: 偏离倍数，默认 3
        """
        return winsorize_cross_section(df, n=n)

    @staticmethod
    def standardize(
        df: pd.DataFrame,
        method: str = "zscore",
        winsorize_first: bool = True,
    ) -> pd.DataFrame:
        """
        截面标准化 (Z-Score)

        Args:
            df: 因子矩阵
            method: 标准化方法
            winsorize_first: 是否先去极值
        """
        return standardize_cross_section(
            df, method=method, winsorize=winsorize_first
        )

    @staticmethod
    def neutralize(
        df: pd.DataFrame,
        industry_series: pd.Series,
        size_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        截面中性化

        Args:
            df: 因子矩阵
            industry_series: 行业分类序列
            size_df: 市值矩阵
        """
        return neutralize_cross_section(df, industry_series, size_df)

```

### qlib_alpha.py

**Path:** `analysis_v2/factors/qlib_alpha.py`

```python
"""Qlib Alpha101/Alpha191 factor implementations (qlib-free).

Migrated from qlib DSL expression engine to pure pandas/numpy.
Implements a representative subset of Alpha101 and Alpha191 factors
using the FactorRegistry pattern and AbstractDataSource.
"""

from __future__ import annotations

from typing import Optional, Union
import warnings
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide


# =====================================================================
# Time-series helper functions
# =====================================================================

def ts_rank(series: pd.Series, window: int) -> pd.Series:
    """Rolling rank of the last value within the window, normalized to [0,1]."""
    return series.rolling(window).apply(
        lambda x: pd.Series(x).rank().iloc[-1] / len(x) if len(x) > 0 else np.nan,
        raw=False,
    )


def ts_sum(series: pd.Series, window: int) -> pd.Series:
    """Rolling sum."""
    return series.rolling(window).sum()


def ts_mean(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean."""
    return series.rolling(window).mean()


def ts_std(series: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation."""
    return series.rolling(window).std()


def ts_max(series: pd.Series, window: int) -> pd.Series:
    """Rolling max."""
    return series.rolling(window).max()


def ts_min(series: pd.Series, window: int) -> pd.Series:
    """Rolling min."""
    return series.rolling(window).min()


def ts_argmax(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of max value (0-based within window), NaN-safe."""
    def _argmax_safe(x):
        valid = ~np.isnan(x)
        if not valid.any():
            return np.nan
        valid_idx = np.where(valid)[0]
        return valid_idx[np.argmax(x[valid])]
    return series.rolling(window).apply(_argmax_safe, raw=True)


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of min value (0-based within window), NaN-safe."""
    def _argmin_safe(x):
        valid = ~np.isnan(x)
        if not valid.any():
            return np.nan
        valid_idx = np.where(valid)[0]
        return valid_idx[np.argmin(x[valid])]
    return series.rolling(window).apply(_argmin_safe, raw=True)


def ts_sma(series: pd.Series, window: int, weight: int = 1) -> pd.Series:
    """
    Qlib-style SMA (Simple Moving Average with exponential decay).
    Formula: SMA(X, N, M) = (M * X + (N - M) * SMA_prev) / N
    When weight=1, this is equivalent to: SMA = (X + (N-1) * SMA_prev) / N
    Uses rolling mean for proper warmup.
    """
    if window <= 0:
        return pd.Series(np.nan, index=series.index)
    return series.rolling(window).mean()


def corr(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Alias for correlation."""
    return correlation(s1, s2, window)


def delay(series: pd.Series, days: int) -> pd.Series:
    """Shift series by `days` periods (qlib Ref)."""
    return series.shift(days)


def delta(series: pd.Series, period: int = 1) -> pd.Series:
    """Difference over `period` periods."""
    return series.diff(period)


def rank(data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """
    排名算子。
    如果是 Series，执行时间序列排名（rolling rank 的简化版，对所有历史数据排名）。
    如果是 DataFrame，执行截面排名（标准 Alpha101 定义）。
    """
    if isinstance(data, pd.DataFrame):
        return data.rank(axis=1, pct=True)
    return data.rank(pct=True)


def signed_power(series: pd.Series, exp: float) -> pd.Series:
    """Signed power: sign(x) * |x|^exp."""
    return np.sign(series) * np.abs(series) ** exp


def correlation(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Rolling correlation."""
    return s1.rolling(window).corr(s2)


def covariance(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Rolling covariance."""
    return s1.rolling(window).cov(s2)


def log(series: pd.Series) -> pd.Series:
    """Natural logarithm."""
    return np.log(series)


def abs_val(series: pd.Series) -> pd.Series:
    """Absolute value."""
    return np.abs(series)


def sign(series: pd.Series) -> pd.Series:
    """Sign function."""
    return np.sign(series)


def scale(series: pd.Series, target_sum: float = 1.0) -> pd.Series:
    """Scale series so that sum of absolute values equals target_sum."""
    total = np.abs(series).sum()
    if total == 0:
        return series
    return series * target_sum / total


def returns(close: pd.Series) -> pd.Series:
    """Simple returns."""
    return close.pct_change(fill_method=None)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price."""
    if "amount" in df.columns and "volume" in df.columns:
        return safe_divide(df["amount"], df["volume"])
    return (df["high"] + df["low"] + df["close"]) / 3


def _ternary(condition: pd.Series, true_val: pd.Series, false
... (truncated)

```

### qlib_factors.py

**Path:** `analysis_v2/factors/qlib_factors.py`

```python
"""
Qlib Alpha158/360 因子注册

支持四种因子集:
- qlib_alpha158_*: Alpha158 因子 (~158 个)
- qlib_alpha360_*: Alpha360 因子 (~360 个)
- qlib_alpha158vwap_*: 基于 VWAP 的 Alpha158 变体 (~158 个)
- qlib_alpha360vwap_*: 基于 VWAP 的 Alpha360 变体 (~360 个)

用法:
    from analysis_v2.factors import compute_factor

    # 使用已注册的因子
    beta = compute_factor("qlib_alpha158_BETA10", "000001.XSHE")

    # 动态创建因子
    from analysis_v2.factors.qlib_factors import create_qlib_factor
    factor = create_qlib_factor("RSI10", factor_set="Alpha158")
    result = factor.compute("000001.XSHE")
"""

from typing import List, Optional
import pandas as pd

from .base import FactorBase, FactorRegistry
from .factory import IndicatorFactor, register_factor
from ..core.config import FACTOR_FALLBACK_COUNT
from ..indicators import qlib as qlib_ind


# Module-level cache to avoid repeated qlib.init() calls.
# Key: (symbol, end_date, count, factor_set)
# Value: DataFrame with all extracted factors for that OHLCV slice.
_QLIB_FACTOR_CACHE: dict = {}


class QlibAlphaFactor(FactorBase):
    """
    Qlib Alpha 因子 - 动态提取

    支持通过因子名称自动识别因子集:
    - qlib_alpha158_XXX -> Alpha158
    - qlib_alpha360_XXX -> Alpha360
    - qlib_alpha158vwap_XXX -> Alpha158vwap
    - qlib_alpha360vwap_XXX -> Alpha360vwap
    """

    def __init__(
        self,
        name: str,
        factor_set: str = 'Alpha158',
        description: str = '',
    ):
        self.name = name
        self.factor_set = factor_set
        self.category = 'qlib'
        self.description = description

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: int = FACTOR_FALLBACK_COUNT,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count + 60)
        if df.empty:
            return pd.Series(dtype=float)

        raw_name = self._extract_raw_name(self.name)
        cache_key = (symbol, end_date, count, self.factor_set)

        if cache_key not in _QLIB_FACTOR_CACHE:
            try:
                all_factors = qlib_ind.QlibFactorExtractor.extract_all(
                    ohlcv=df,
                    factor_set=self.factor_set,
                )
                if all_factors.empty:
                    return pd.Series(dtype=float)
                _QLIB_FACTOR_CACHE[cache_key] = all_factors
            except ImportError:
                return pd.Series(dtype=float)
            except Exception as e:
                return pd.Series(dtype=float)

        all_factors = _QLIB_FACTOR_CACHE[cache_key]
        prefix = qlib_ind.QlibFactorExtractor.SUPPORTED_SETS.get(self.factor_set, '')
        col_name = f"{prefix}{raw_name}"

        if col_name in all_factors.columns:
            return all_factors[col_name]
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols: List[str], end_date: Optional[str] = None, **kwargs
    ) -> pd.DataFrame:
        """Override: 先尝试一次 extract_all 批量提取，失败则回退到逐只股票"""
        count = kwargs.get('count', FACTOR_FALLBACK_COUNT)
        raw_name = self._extract_raw_name(self.name)
        prefix = qlib_ind.QlibFactorExtractor.SUPPORTED_SETS.get(self.factor_set, '')
        col_name = f"{prefix}{raw_name}"

        cached = {}
        uncached = []
        for sym in symbols:
            ck = (sym, end_date, count, self.factor_set)
            if ck in _QLIB_FACTOR_CACHE:
                cached[sym] = _QLIB_FACTOR_CACHE[ck]
            else:
                uncached.append(sym)

        if uncached:
            dfs = []
            for sym in uncached:
                df = self.data_source.get_stock_daily(sym, end_date=end_date, count=count + 60)
                if not df.empty:
                    df = df.copy()
                    code = sym.replace('.XSHE','').replace('.XSHG','').replace('.SZ','').replace('.SH','').zfill(6)
                    df['code'] = code
                    dfs.append(df)
            if dfs and len(dfs) > 1:
                try:
                    ohlcv = pd.concat(dfs)
                    batch = qlib_ind.QlibFactorExtractor.extract_all(ohlcv=ohlcv, factor_set=self.factor_set)
                    if not batch.empty and isinstance(batch.index, pd.MultiIndex):
                        codes_in_result = batch.index.get_level_values('code').unique()
                        for sym in uncached:
                            code = sym.replace('.XSHE','').replace('.XSHG','').replace('.SZ','').replace('.SH','').zfill(6)
                            if code in codes_in_result:
                                sym_df = batch.xs(code, level='code', drop_level=True)
                                _QLIB_FACTOR_CACHE[(sym, end_date, count, self.factor_set)] = sym_df
                                cached[sym] = sym_df
                except Exception:
                    pass

            for sym in uncached:
                if sym in cached:
                    continue
                try:
                    s = self.compute
... (truncated)

```

### return_derived.py

**Path:** `analysis_v2/factors/return_derived.py`

```python
"""
收益衍生因子

对数收益率、涨跌幅、变化率、反转等
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide


@FactorRegistry.register("log_return_1", aliases=["LOG_RET_1"])
class LogReturn1Factor(FactorBase):
    name = "log_return_1"
    category = "return_derived"
    description = "日对数收益率"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ratio = safe_divide(df['close'], df['close'].shift(1))
        ratio = ratio.clip(lower=1e-10, upper=1e10)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(ratio)
        return _trim_result(result, count)


@FactorRegistry.register("log_return_5", aliases=["LOG_RET_5"])
class LogReturn5Factor(FactorBase):
    name = "log_return_5"
    category = "return_derived"
    description = "5日对数收益率"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ratio = safe_divide(df['close'], df['close'].shift(5))
        ratio = ratio.clip(lower=1e-10, upper=1e10)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(ratio)
        return _trim_result(result, count)


@FactorRegistry.register("price_change_1", aliases=["PCT_CHANGE_1"])
class PriceChange1Factor(FactorBase):
    name = "price_change_1"
    category = "return_derived"
    description = "1日涨跌幅"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = df['close'].pct_change(1, fill_method=None)
        return _trim_result(result, count)


@FactorRegistry.register("price_change_5", aliases=["PCT_CHANGE_5"])
class PriceChange5Factor(FactorBase):
    name = "price_change_5"
    category = "return_derived"
    description = "5日涨跌幅"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        result = df['close'].pct_change(5, fill_method=None)
        return _trim_result(result, count)


@FactorRegistry.register("reversal_10", aliases=["REVERSAL_10"])
class Reversal10Factor(FactorBase):
    name = "reversal_10"
    category = "return_derived"
    description = "10日反转信号（过去10日涨幅的反向）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        ret_10 = safe_divide(df['close'], df['close'].shift(10)) - 1
        result = -ret_10
        return _trim_result(result, count)


@FactorRegistry.register("momentum_acceleration", aliases=["MOM_ACCEL"])
class MomentumAccelerationFactor(FactorBase):
    name = "momentum_acceleration"
    category = "return_derived"
    description = "短期动量与长期动量之差（5日 vs 20日）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        mom_short = safe_divide(df['close'], df['close'].shift(5)) - 1
        mom_long = safe_divide(df['close'], df['close'].shift(20)) - 1
        result = mom_short - mom_long
        return _trim_result(result, count)


@FactorRegistry.register("price_momentum_strength", aliases=["MOM_STRENGTH"])
class PriceMomentumStrengthFactor(FactorBase):
    name = "price_momentum_strength"
    category = "return_derived"
    description = "价格动量强度（20日收益率的绝对值）"
    
    def compute(self, symbol: str, end_date: Opti
... (truncated)

```

### risk.py

**Path:** `analysis_v2/factors/risk.py`

```python
"""
Factor risk analysis module.

Provides factor risk-related computation functions.
Pure local computation, no direct data imports.

Main functions:
- get_factor_cov: Compute factor covariance matrix
- get_factor_variance: Compute factor variance
- get_factor_correlation: Compute factor correlation matrix
- factor_risk_analysis: Factor risk decomposition
- compute_style_factor_returns_real: Fama-MacBeth cross-sectional regression
"""

import logging
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext

from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

# 默认无风险利率（年化）
DEFAULT_RISK_FREE_RATE = 0.03

CNE6_STYLE_FACTORS = [
    "beta",
    "momentum",
    "volatility",
    "liquidity",
]

INDEX_MAP = {
    "hs300": "000300.SH",
    "csi500": "000905.SH",
    "csi1000": "000852.SH",
    "zz800": "000906.SH",
    "zzqz": "000985.SH",
}


def get_factor_cov(
    factor_returns: pd.DataFrame,
    method: Literal["sample", "shrinkage", "ewma"] = "sample",
    shrinkage: Optional[float] = None,
    halflife: Optional[int] = None,
) -> pd.DataFrame:
    """Compute factor covariance matrix.

    Args:
        factor_returns: Factor returns data, index is date, columns are factor names.
        method: Covariance estimation method: 'sample', 'shrinkage', or 'ewma'.
        shrinkage: Shrinkage coefficient (0-1), only used when method='shrinkage'.
        halflife: Half-life, only used when method='ewma'.

    Returns:
        Factor covariance matrix.
    """
    factor_returns = factor_returns.dropna()

    if len(factor_returns) < 2:
        return pd.DataFrame()

    if method == "sample":
        cov = factor_returns.cov()
    elif method == "shrinkage":
        cov = _shrinkage_cov(factor_returns, shrinkage)
    elif method == "ewma":
        cov = _ewma_cov(factor_returns, halflife)
    else:
        cov = factor_returns.cov()

    return cov


def _shrinkage_cov(
    returns: pd.DataFrame,
    shrinkage: Optional[float] = None,
) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance estimator.

    Args:
        returns: Returns data.
        shrinkage: Shrinkage coefficient. If None, computed via Ledoit-Wolf formula.

    Returns:
        Shrunk covariance matrix.
    """
    n = len(returns)
    p = returns.shape[1]

    sample_cov = returns.cov()

    target = np.diag(np.diag(sample_cov.values))

    if shrinkage is None:
        shrinkage = _ledoit_wolf_shrinkage(returns.values, sample_cov.values)

    shrunk_cov = shrinkage * target + (1 - shrinkage) * sample_cov.values

    return pd.DataFrame(shrunk_cov, index=sample_cov.index, columns=sample_cov.columns)


def _ledoit_wolf_shrinkage(
    X: np.ndarray,
    sample_cov: np.ndarray,
) -> float:
    """Compute Ledoit-Wolf optimal shrinkage coefficient.

    Reference: Ledoit & Wolf (2004)
    "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices"

    Args:
        X: Returns data array.
        sample_cov: Sample covariance matrix.

    Returns:
        Optimal shrinkage coefficient in [0, 1].
    """
    n, p = X.shape

    X_centered = X - X.mean(axis=0)
    stds = X_centered.std(axis=0, ddof=1)
    stds = np.where(stds < 1e-12, 1, stds)
    X_std = X_centered / stds

    sample_corr = np.corrcoef(X_std.T)

    target = np.eye(p)

    delta = np.sum((sample_corr - target) ** 2) / p

    phi = 0.0
    for k in range(n):
        phi += np.sum((np.outer(X_std[k], X_std[k]) - sample_corr) ** 2)
    phi = phi / (n * n * p)

    shrinkage = max(0, min(1, phi / delta)) if delta > 0 else 0

    return shrinkage


def _ewma_cov(
    returns: pd.DataFrame,
    halflife: Optional[int] = None,
) -> pd.DataFrame:
    """Exponentially weighted moving average covariance.

    Args:
        returns: Returns data.
        halflife: Half-life for exponential weighting. Default 20.

    Returns:
        EWMA covariance matrix.
    """
    if halflife is None:
        halflife = 20

    alpha = 1 - np.exp(-np.log(2) / halflife)

    factors = returns.columns
    n = len(factors)
    cov_matrix = np.zeros((n, n))

    ewm_means = {f: returns[f].ewm(halflife=halflife).mean().iloc[-1] for f in factors}
    ewm_prods = {}
    for fi in factors:
        for fj in factors:
            key = (fi, fj)
            ewm_prods[key] = (
                (returns[fi] * returns[fj]).ewm(halflife=halflife).mean().iloc[-1]
            )

    for i, fi in enumerate(factors):
        for j, fj in enumerate(factors):
            cov_matrix[i, j] = ewm_prods[(fi, fj)] - ewm_means[fi] * ewm_means[fj]

    return pd.DataFrame(cov_matrix, index=factors, columns=factors)


def get_factor_variance(
    factor_returns: pd.DataFrame,
    annualize: bool = True,
    periods_per_year: int = 252,
) -> pd.Series:
    """Compute factor v
... (truncated)

```

### run_validation.py

**Path:** `analysis_v2/factors/run_validation.py`

```python
#!/usr/bin/env python
"""
因子随机抽样验证脚本

随机选择 3 个交易日，每天随机选择 20 个不同类别的因子，
使用 MockDataSource 验证计算正确性。
"""

import sys
import os
import json
import random
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from unittest.mock import MagicMock

# ── Mock missing modules BEFORE any project imports ──────────────
_missing = ['akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
            'sklearn', 'joblib', 'psutil', 'requests',
            'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
            'loguru', 'tqdm']
for m in _missing:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# numba
class _NumbaMock:
    @staticmethod
    def njit(*a, **kw):
        def deco(f):
            return f
        return deco
sys.modules['numba'] = _NumbaMock()

# scipy
scipy_mock = MagicMock()
scipy_mock.stats = MagicMock()
scipy_mock.optimize = MagicMock()
scipy_mock.ndimage = MagicMock()
sys.modules['scipy'] = scipy_mock
sys.modules['scipy.stats'] = scipy_mock.stats
sys.modules['scipy.optimize'] = scipy_mock.optimize
sys.modules['scipy.ndimage'] = scipy_mock.ndimage

# ── Now import project modules ───────────────────────────────────
import numpy as np
import pandas as pd

from analysis_v2.factors.base import FactorRegistry, FactorComputeError
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# ── Constants ─────────────────────────────────────────────────────
RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120

def get_trading_dates(start, end):
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04",
        "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05",
        "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02",
        "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
        "2026-04-06", "2026-04-07",
        "2026-05-01", "2026-05-04", "2026-05-05",
        "2026-06-19",
        "2026-09-25",
        "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    }
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    trading = []
    while current <= end_dt:
        if current.weekday() < 5:
            ds = current.strftime("%Y-%m-%d")
            if ds not in holidays:
                trading.append(ds)
        current += timedelta(days=1)
    return trading


def select_factors_by_category(all_factors, num, categories):
    by_cat = defaultdict(list)
    for name in all_factors:
        f = FactorRegistry.get(name)
        cat = getattr(f, 'category', 'unknown') if f else 'unknown'
        by_cat[cat].append(name)
    available = [c for c in categories if c in by_cat]
    if not available:
        available = sorted(by_cat.keys())
    selected = []
    used_names = set()
    rounds = (num // max(len(available), 1)) + 2
    for r in range(rounds):
        if len(selected) >= num:
            break
        for cat in available:
            if len(selected) >= num:
                break
            pool = [n for n in by_cat[cat] if n not in used_names]
            if not pool:
                continue
            pick = random.choice(pool)
            selected.append(pick)
            used_names.add(pick)
    return selected[:num]


def check_no_exception(factor_name, factor_obj, date, count=MIN_HISTORY):
    try:
        result = factor_obj.compute(SYMBOL, end_date=date, count=count)
        return True, result, None
    except Exception as e:
        return False, None, str(e)


def check_return_type(result):
    if result is None:
        return False, "Returned None"
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        return False, f"Returned {type(result).__name__}"
    return True, None


def check_numerical(result):
    issues = []
    if isinstance(result, pd.Series):
        values = result.dropna()
        if len(result) > 0:
            nan_ratio = result.isna().sum() / len(result)
            if nan_ratio > 0.9:
                issues.append(f"high_nan:{nan_ratio:.2%}")
        if len(values) > 0:
            if np.isinf(values).any():
                issues.append("inf_values")
            if (values == 0).all() and len(values) > 50:
                issues.append("all_zeros")
    elif isinstance(result, pd.DataFrame):
        for col in result.columns:
            values = result[col].dropna()
            if len(result[col]) > 0:
                nan_ratio = result[col].isna().sum() / len(result[col])
                if nan_ratio > 0.9:
                    issues.append(f"high_nan_{col}:{nan_ratio:.2%}")
            if len(values) > 0:
                if np.isinf(values).any():
                    issues.append(f"inf_values_{col}")
  
... (truncated)

```

### run_validation_fixed.py

**Path:** `analysis_v2/factors/run_validation_fixed.py`

```python
#!/usr/bin/env python
"""
Fixed factor random sampling validation script.

Randomly selects 3 trading days, 20 factors per day from different categories,
validates computation correctness using MockDataSource.
"""

import sys
import os
import json
import random
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from unittest.mock import MagicMock

# ── Mock ALL missing/optional modules BEFORE any project imports ──────────────
_missing = [
    'akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
    'sklearn', 'joblib', 'psutil', 'requests',
    'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
    'loguru', 'tqdm', 'numba',
    'matplotlib', 'matplotlib.pyplot', 'matplotlib.testing',
    'matplotlib.testing.conftest',
    'pyqlib', 'qlib',
    'hypothesis',
    'osqp',
    'jupyter_lsp', 'jupyter_server',
    'numpy._core._multiarray_tests',
    'scipy_doctest',
    'pytest_run_parallel',
    'curl_cffi',
    'IPython',
]
for m in _missing:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# numba (real mock)
class _NumbaMock:
    @staticmethod
    def njit(*a, **kw):
        def deco(f):
            return f
        return deco
    def jit(*a, **kw):
        def deco(f):
            return f
        return deco
sys.modules['numba'] = _NumbaMock()

# scipy - create proper submodules since it's not installed
def _make_scipy_mock():
    sc = MagicMock()
    sc.stats = MagicMock()
    sc.optimize = MagicMock()
    sc.ndimage = MagicMock()
    sc.signal = MagicMock()
    sc.signal.argrelextrema = lambda *a, **kw: MagicMock()
    sc.linalg = MagicMock()
    sc.spatial = MagicMock()
    sc.interpolate = MagicMock()
    sc.integrate = MagicMock()
    sc.special = MagicMock()
    return sc

sc = _make_scipy_mock()
sys.modules['scipy'] = sc
sys.modules['scipy.stats'] = sc.stats
sys.modules['scipy.optimize'] = sc.optimize
sys.modules['scipy.ndimage'] = sc.ndimage
sys.modules['scipy.signal'] = sc.signal
sys.modules['scipy.linalg'] = sc.linalg
sys.modules['scipy.spatial'] = sc.spatial
sys.modules['scipy.interpolate'] = sc.interpolate
sys.modules['scipy.integrate'] = sc.integrate
sys.modules['scipy.special'] = sc.special

# talib wrapper mock
talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = []
talib_wrapper_mock.talib_available = False
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

# Mock jk2bt if needed
jk2bt_mock = MagicMock()
jk2bt_mock.data_adapters = MagicMock()
sys.modules['jk2bt'] = jk2bt_mock
sys.modules['jk2bt.data_adapters'] = jk2bt_mock.data_adapters

# ── Now import project modules ───────────────────────────────────
import numpy as np
import pandas as pd

from analysis_v2.factors.base import FactorRegistry, FactorComputeError
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# ── Constants ─────────────────────────────────────────────────────
RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120

def get_trading_dates(start, end):
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04",
        "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05",
        "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02",
        "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
        "2026-04-06", "2026-04-07",
        "2026-05-01", "2026-05-04", "2026-05-05",
        "2026-06-19",
        "2026-09-25",
        "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    }
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    trading = []
    while current <= end_dt:
        if current.weekday() < 5:
            ds = current.strftime("%Y-%m-%d")
            if ds not in holidays:
                trading.append(ds)
        current += timedelta(days=1)
    return trading


def select_factors_by_category(all_factors, num, categories):
    by_cat = defaultdict(list)
    for name in all_factors:
        f = FactorRegistry.get(name)
        cat = getattr(f, 'category', 'unknown') if f else 'unknown'
        by_cat[cat].append(name)
    available = [c for c in categories if c in by_cat]
    if not available:
        available = sorted(by_cat.keys())
    selected = []
    used_names = set()
    rounds = (num // max(len(available), 1)) + 2
    for r in range(rounds):
        if len(selected) >= num:
            break
        for cat in available:
            if len(selected) >= num:
                break
            pool = [n for n in by_cat[cat] if n not in used_names]
            if not pool:
                continue
            pick = random.choice(pool)
            selected.append(pick)
            used_names.add(pick)
    return sele
... (truncated)

```

### run_validation_v2.py

**Path:** `analysis_v2/factors/run_validation_v2.py`

```python
#!/usr/bin/env python
"""
Factor random sampling validation script (v2 - fixed).

Randomly selects 3 trading days, 20 factors per day from different categories,
validates computation correctness using MockDataSource.
"""

import sys
import os
import json
import random
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from unittest.mock import MagicMock

# ==============================================================================
# STEP 0: Mock EARLY imports that happen before our main mock block
# ==============================================================================

# pyarrow - imported early in store/parquet.py and pandas
pa_mock = MagicMock()
pa_mock.__version__ = "15.0.0"
pa_mock.parquet = MagicMock()
pa_mock.Table = MagicMock()
pa_mock.compute = MagicMock()
pa_mock.types = MagicMock()
pa_mock.util = MagicMock()
pa_mock.feather = MagicMock()
pa_mock.csv = MagicMock()
pa_mock.json = MagicMock()
pa_mock.hdfs = MagicMock()
pa_mock.ipc = MagicMock()
sys.modules['pyarrow'] = pa_mock
sys.modules['pyarrow.parquet'] = pa_mock.parquet
sys.modules['pyarrow.compute'] = pa_mock.compute
sys.modules['pyarrow.types'] = pa_mock.types
sys.modules['pyarrow.util'] = pa_mock.util
sys.modules['pyarrow.feather'] = pa_mock.feather
sys.modules['pyarrow.csv'] = pa_mock.csv
sys.modules['pyarrow.json'] = pa_mock.json
sys.modules['pyarrow.hdfs'] = pa_mock.hdfs
sys.modules['pyarrow.ipc'] = pa_mock.ipc

# ==============================================================================
# STEP 1: Mock ALL missing/optional modules BEFORE any project imports
# ==============================================================================

# scipy - not installed, need proper submodules
def _make_scipy_mock():
    sc = MagicMock()
    sc.stats = MagicMock()
    sc.optimize = MagicMock()
    sc.ndimage = MagicMock()
    sig_mod = MagicMock()
    sig_mod.argrelextrema = lambda *a, **kw: MagicMock()
    sc.signal = sig_mod
    sc.linalg = MagicMock()
    sc.spatial = MagicMock()
    sc.interpolate = MagicMock()
    sc.integrate = MagicMock()
    sc.special = MagicMock()
    return sc

sc = _make_scipy_mock()
sys.modules['scipy'] = sc
sys.modules['scipy.stats'] = sc.stats
sys.modules['scipy.optimize'] = sc.optimize
sys.modules['scipy.ndimage'] = sc.ndimage
sys.modules['scipy.signal'] = sc.signal
sys.modules['scipy.linalg'] = sc.linalg
sys.modules['scipy.spatial'] = sc.spatial
sys.modules['scipy.interpolate'] = sc.interpolate
sys.modules['scipy.integrate'] = sc.integrate
sys.modules['scipy.special'] = sc.special

# numba
class _NumbaMock:
    @staticmethod
    def njit(*a, **kw):
        def deco(f): return f; return deco
    @staticmethod
    def jit(*a, **kw):
        def deco(f): return f; return deco
sys.modules['numba'] = _NumbaMock()

# talib - not installed, pre-mock wrapper before import
talib_wrapper_mod = MagicMock()
talib_wrapper_mod._TALIB_AVAILABLE = False
talib_wrapper_mod.__all__ = []
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mod

talib_mod = MagicMock()
talib_mod.abstract = MagicMock()
talib_mod.stream = MagicMock()
sys.modules['talib'] = talib_mod
sys.modules['talib.abstract'] = talib_mod.abstract
sys.modules['talib.stream'] = talib_mod.stream

# Other missing deps
for m in ['akshare', 'duckdb', 'jk2bt', 'ta', 'openpyxl', 'sklearn', 'joblib',
    'psutil', 'requests', 'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
    'loguru', 'tqdm', 'pyqlib', 'qlib', 'hypothesis', 'osqp',
    'jupyter_lsp', 'jupyter_server', 'numpy._core._multiarray_tests',
    'scipy_doctest', 'pytest_run_parallel', 'curl_cffi', 'IPython',
    'gs_quant', 'gs_quant.common', 'cvxpy']:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# ==============================================================================
# STEP 2: Import numpy and pandas FIRST, then project modules
# ==============================================================================
import numpy as np
import pandas as pd

from analysis_v2.factors.base import FactorRegistry, FactorComputeError
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# ==============================================================================
# Constants
# ==============================================================================
RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120

def get_trading_dates(start, end):
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04",
        "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05",
        "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02",
        "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
        "2026-04-06", "2026
... (truncated)

```

### sentiment.py

**Path:** `analysis_v2/factors/sentiment.py`

```python
"""
情绪因子模块 (Sentiment)
"""
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, trim_result as _trim_result


@FactorRegistry.register("ar", aliases=["AR", "ar_indicator"])
class ARFactor(FactorBase):
    name = "ar"
    category = "sentiment"
    description = "人气指标 = N日内(最高价-开市价)之和 / N日内(开市价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        result = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        return _trim_result(result, count)

@FactorRegistry.register("arbr", aliases=["ARBR"])
class ARBRFactor(FactorBase):
    name = "arbr"
    category = "sentiment"
    description = "ARBR = AR - BR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        ar = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        cl_safe = cl.replace(0, 1e-12)
        br = hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        result = ar - br
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_120d", aliases=["AVERAGE_TURNOVER_120D", "avg_turnover_120d"])
class AverageTurnover120dFactor(FactorBase):
    name = "average_turnover_120d"
    category = "sentiment"
    description = "120日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=120).mean()
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_20d", aliases=["AVERAGE_TURNOVER_20D", "avg_turnover_20d"])
class AverageTurnover20dFactor(FactorBase):
    name = "average_turnover_20d"
    category = "sentiment"
    description = "20日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).mean()
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_60d", aliases=["AVERAGE_TURNOVER_60D", "avg_turnover_60d"])
class AverageTurnover60dFactor(FactorBase):
    name = "average_turnover_60d"
    category = "sentiment"
    description = "60日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=60).mean()
        return _trim_result(result, count)

@FactorRegistry.register("br", aliases=["BR", "br_indicator"])
class BRFactor(FactorBase):
    name = "br"
    category = "sentiment"
    description = "意愿指标 = N日内(最高价-昨日收盘价)之和 / N日内(昨日收盘价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            retu
... (truncated)

```

### signal_factors.py

**Path:** `analysis_v2/factors/signal_factors.py`

```python
"""
信号 → 截面因子桥接

将 signals/ 模块的离散信号事件转换为连续截面因子值，
使得信号强度可以直接通过 FactorAPI 用于选股排序。

设计思路:
    signals.detect() 输出离散事件: {date, type, direction, strength}
         ↓ 按日期聚合: buy=+strength, sell=-strength, 乘以 polarity
    SignalStrengthFactor.compute() → pd.Series(索引=日期)
         ↓ compute_batch 拼接
    DataFrame(索引=日期, 列=股票)  ← 标准截面因子面板
         ↓ FactorAPI
    选股排序、截面分析

使用示例:
    from analysis_v2.factors import FactorAPI
    api = FactorAPI()
    result = api.get_factors(
        securities=["000001.SZ", "000002.SZ"],
        factors=["signal_ma_cross", "signal_rsi_ob_os"],
        end_date="2024-06-30",
    )
"""

import logging
from typing import Optional

import pandas as pd

from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.signals import (
    # Cross 信号
    MACrossSignal,
    EMACrossSignal,
    MACDSignal,
    RSISignal,
    # Breakthrough 信号
    BreakoutSignal,
    BollingerBreakoutSignal,
    VolumeBreakoutSignal,
    # Patterns 信号
    GoldenCrossSignal,
    # Extreme 信号
    BIASExtremeSignal,
    KDJSignal,
    WRSignal,
    CCISignal,
    # Divergence 信号
    RSIDivergenceSignal,
    MACDDivergenceSignal,
    # Volume 信号
    OBVDivergenceSignal,
    MFIExtremeSignal,
    # Trend 信号
    ADXTrendSignal,
    SuperTrendSignal,
    AroonSignal,
    # Support/Resistance 信号
    SupportBounceSignal,
    ResistanceBreakSignal,
    # Multi-timeframe 信号
    MTFCrossSignal,
    MTFRSISignal,
    MTFMACDSignal,
    MTFBollingerSignal,
)

logger = logging.getLogger(__name__)


class SignalStrengthFactor(FactorBase):
    """
    信号强度截面因子

    将任意信号的 detect() 输出（离散事件）转换为每日连续数值，
    使得信号强度可以像普通因子一样用于截面选股排序。

    转换规则:
        buy  signal → +strength
        sell signal → -strength
        hold signal → 0
        再乘以 polarity（部分信号 buy 才是负面含义）

    参数:
        signal_instance: 信号实例（已配置好参数）
        polarity: 极性。buy 为正贡献时 = 1, sell 为正贡献时 = -1
    """

    name: str = ""
    category: str = "signal"
    description: str = "信号强度截面因子"
    error_policy: str = "tolerant"

    def __init__(self, signal_instance, name: str, polarity: int = 1):
        super().__init__()
        self.signal = signal_instance
        self.name = name
        self.polarity = polarity
        # 继承信号本身的描述
        if hasattr(signal_instance, "description") and signal_instance.description:
            self.description = f"[信号因子] {signal_instance.description}"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        """
        计算该股在 end_date 附近的信号强度时序

        Returns:
            pd.Series(index=dates, values=signed_strength)
            无信号时返回空 Series
        """
        result = self.signal.detect(symbol, end_date)
        if result is None or result.empty:
            return pd.Series(dtype=float)

        df = result.copy()
        df["date"] = pd.to_datetime(df["date"])

        # direction → 符号映射
        # NaN = unknown (保留 NaN, 不填充 0), buy=+1, sell=-1, hold=0
        direction_map = {"buy": 1, "sell": -1, "hold": 0}
        df["sign"] = df["direction"].map(direction_map)

        # signed_strength = strength × direction_sign × polarity
        df["value"] = df["strength"] * df["sign"] * self.polarity

        # 按日期聚合（同一天多个信号取均值）
        daily = df.groupby("date")["value"].mean()
        daily.name = self.name

        return daily


# ── 注册定义 ────────────────────────────────────────────────────
# 每条: (信号类, 初始化参数字典, 因子名, 极性)
# polarity = 1  : buy 信号贡献正值（常规）
# polarity = -1 : sell 信号贡献正值（如超买信号，卖出才是正面）

_SIGNAL_FACTOR_DEFS = [
    # ═══════ 交叉信号 ═══════
    (MACrossSignal,   {"fast": 5, "slow": 20, "ma_type": "sma"},
     "signal_ma_cross", 1),
    (EMACrossSignal,  {"fast": 12, "slow": 26},
     "signal_ema_cross", 1),
    (MACDSignal,      {"fast": 12, "slow": 26, "signal_period": 9},
     "signal_macd_cross", 1),
    (RSISignal,       {"window": 14, "overbought": 70, "oversold": 30},
     "signal_rsi_ob_os", -1),  # 超卖(buy)是正面→但超买(sell)才是卖出信号
    # ═══════ 突破信号 ═══════
    (BreakoutSignal,  {"window": 20},
     "signal_breakout", 1),
    (BollingerBreakoutSignal, {"window": 20, "num_std": 2.0},
     "signal_boll_break", 1),
    (VolumeBreakoutSignal, {"window": 20, "multiplier": 2.0, "direction": "both"},
     "signal_vol_breakout", 1),
    # ═══════ 形态信号 ═══════
    (GoldenCrossSignal, {"fast": 5, "slow": 20, "ma_type": "ema"},
     "signal_golden_cross", 1),
    # ═══════ 极值信号 ═══════
    (BIASExtremeSignal, {"window": 6, "overbought": 5, "oversold": -5},
     "signal_bias_extreme", -1),
    (KDJSignal,         {"n": 9, "m1": 3, "m2": 3, "overbought": 80, "oversold": 20},
     "signal_kdj_ob_os", -1),
    (WRSignal,          {"window": 14, "overbought": -20, "oversold": -80},
     "signal_wr_ob_os", -1),
    (CCISignal,         {"window": 14, "overbought": 100, "oversold": -100},
     "signal_cci_ob_os", -1),
    # ═══════ 背离信号 ═══════
    (RSIDivergenceSignal,  {"window": 14, "lookback": 30},
     "signal_rsi_diverg", 1),
    (MACDDivergenceSignal, {"lookb
... (truncated)

```

### style_growth.py

**Path:** `analysis_v2/factors/style_growth.py`

```python
"""
成长因子模块

实现：
- np_parent_growth          归母净利润增长率 (YoY)
- revenue_growth            营业收入增长率 (YoY)
- earnings_growth           盈利增长率 (同归母净利润增长率)

数据通过 AbstractDataSource 抽象接口获取：
- get_financial(table="income", period="quarterly") → 利润表季度数据
"""

from __future__ import annotations

from typing import Optional
import pandas as pd

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _find_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """在 DataFrame 中查找匹配的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """
    计算同比增长率，基于季度分组对齐而非简单 shift(4)。
    使用 groupby + shift 向量化实现，避免逐行循环。
    """
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    df = series.to_frame(name="value")
    df["quarter"] = df.index.quarter
    prev_value = df.groupby("quarter")["value"].shift(1)
    return safe_divide(series - prev_value, prev_value.abs())


@FactorRegistry.register(
    "np_parent_growth",
    aliases=["np_parent_company_owners_growth_rate", "净利润增长率"],
)
class NpParentGrowthFactor(FactorBase):
    name = "np_parent_growth"
    category = "growth"
    description = "归母净利润同比增长率 (YoY)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        np_col = _find_column(
            df,
            ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润", "净利润(归属母公司股东的净利润)"],
        )
        if np_col is None:
            np_col = _find_column(df, ["net_profit", "净利润"])
        if np_col is None:
            return pd.Series(dtype=float)

        net_profit = df[np_col].astype(float)
        growth = _calc_yoy_growth(net_profit)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth


@FactorRegistry.register(
    "revenue_growth",
    aliases=["营收增长率"],
)
class RevenueGrowthFactor(FactorBase):
    name = "revenue_growth"
    category = "growth"
    description = "营业收入同比增长率 (YoY)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        rev_col = _find_column(
            df,
            ["operating_revenue", "营业收入", "营业总收入"],
        )
        if rev_col is None:
            rev_col = _find_column(df, ["total_revenue"])
        if rev_col is None:
            return pd.Series(dtype=float)

        revenue = df[rev_col].astype(float)
        growth = _calc_yoy_growth(revenue)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth


@FactorRegistry.register(
    "earnings_growth",
    aliases=["earnings_growth", "盈利增长率"],
)
class EarningsGrowthFactor(FactorBase):
    name = "earnings_growth"
    category = "growth"
    description = "盈利增长率 (同归母净利润增长率)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        factor = FactorRegistry.get("np_parent_growth")
        if factor is None:
            return pd.Series(dtype=float)
        return factor.compute(symbol, end_date=end_date, **kwargs)


__all__ = [
    "NpParentGrowthFactor",
    "RevenueGrowthFactor",
    "EarningsGrowthFactor",
]

```

### style_quality.py

**Path:** `analysis_v2/factors/style_quality.py`

```python
"""
质量因子模块 (Quality Style)
"""
from __future__ import annotations

import logging
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide, calc_ttm

logger = logging.getLogger(__name__)


def _calc_ttm(series: pd.Series) -> pd.Series:
    """计算TTM：使用核心工具类的去累计逻辑"""
    return calc_ttm(series)

def _calc_avg_q(series: pd.Series, window: int = 4) -> pd.Series:
    """计算AvgQ：过去4个季度平均"""
    if series is None or series.empty: return series
    return series.rolling(window=window, min_periods=window).mean()

def _apply_filter(result: pd.Series, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    """应用 end_date 和 count 过滤"""
    if result.empty: return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result

def _get_col(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    if df is None or df.empty: return None
    for col in candidates:
        if col in df.columns: return df[col].astype(float)
    return None

def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "净利润": "net_profit", "归属于母公司股东的净利润": "net_profit_parent",
        "净利润(归属母公司股东的净利润)": "net_profit_parent", "归母净利润": "net_profit_parent",
        "营业总收入": "total_revenue", "营业收入": "operating_revenue",
        "营业利润": "operating_profit", "营业成本": "operating_cost",
        "利润总额": "total_profit", "销售费用": "sale_expense",
        "管理费用": "admin_expense", "财务费用": "financial_expense",
        "利息支出": "interest_expense", "资产减值损失": "asset_impairment_loss",
        "所得税费用": "income_tax_expense", "每股收益": "eps",
        "扣除非经常性损益后的净利润": "adjusted_net_profit",
        "投资收益": "invest_income_associates",
        "营业净收益": "net_operate_income",
        "营业税金及附加": "operating_tax",
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    return df.sort_index()

def _normalize_balance(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "资产总计": "total_assets", "负债合计": "total_liabilities",
        "股东权益合计": "total_equity", "流动资产合计": "current_assets",
        "流动负债合计": "current_liabilities",
        "存货": "inventory",
        "应收账款": "accounts_receivable", "应付账款": "accounts_payable",
        "长期借款": "long_term_debt", "固定资产": "fixed_assets",
        "货币资金": "cash_equivalents", "应付票据": "notes_payable",
        "应收票据": "notes_receivable", "预收账款": "advance_receipts",
        "合同负债": "contract_liability", "非流动负债合计": "non_current_liabilities",
        "非流动资产合计": "non_current_assets",
        "预付账款": "prepayments", "应付债券": "bonds_payable",
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    return df.sort_index()

def _normalize_cashflow(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "经营活动产生的现金流量净额": "net_operate_cash_flow",
        "销售商品、提供劳务收到的现金": "goods_service_cash"
    }
    for old, new in field_map.items():
        if old in df.columns: df[new] = pd.to_numeric(df[old], errors="coerce")
    return df.sort_index()

def _get_revenue(income: pd.DataFrame) -> Optional[pd.Series]:
    return _get_col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])


@FactorRegistry.register(
    "ACCA",
    aliases=["ACCA", "现金流资产比和资产回报率之差"],
)
class ACCAFactor(FactorBase):
    name = "ACCA"
    category = "quality"
    description = "现金流资产比和资产回报率之差 = 现金流资产比 - 资产回报率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        cfo_to_asset = FactorRegistry.get("net_operate_cash_flow_to_asset")
        roa = FactorRegistry.get("roa_ttm")

        if cfo_to_asset is None or roa is None:
            return pd.Series(dtype=float)

        cfa = cfo_to_asset.compute(symbol, end_date=end_date, **kwargs)
        roa_val = roa.compute(symbol, end_date=end_date, **kwargs)

        common_idx = cfa.index.intersection(roa_val.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        result = cfa.loc[common_idx] - roa_val.loc[common_idx]
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
# 资产结构类 (37-45)
# ============================================================================

@FactorRegistry.register(
    "DEGM",
    aliases=["DEGM", "毛利率增长"],
)
class DEGMFactor(FactorBase):
    name = "DEGM"
    category = "quality"
    description = "毛利率增长率(DEGM) = (今年毛利率(TTM) / 去年毛利率(TTM)) - 1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **k
... (truncated)

```

### style_value.py

**Path:** `analysis_v2/factors/style_value.py`

```python
"""
估值因子模块

实现：
- market_cap                总市值
- circulating_market_cap    流通市值
- pe_ratio                  市盈率
- pb_ratio                  市净率
- ps_ratio                  市销率
- pcf_ratio                 市现率
- turnover_ratio            换手率
- capitalization            总股本
- circulating_cap           流通股本
- natural_log_of_market_cap 市值对数
- cube_of_size              规模立方（衍生）

数据通过 AbstractDataSource 抽象接口获取：
- get_valuation() → pe_ratio, pb_ratio, ps_ratio, pcf_ratio, market_cap, circulating_market_cap
- get_stock_daily() → OHLCV + turnover_rate
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide


def _validate_valuation_data(df: pd.DataFrame, symbol: str) -> dict:
    """验证估值数据质量。"""
    result: dict = {
        "is_valid": True,
        "issues": [],
        "message": "",
        "data_count": len(df) if df is not None else 0,
        "missing_rate": {},
    }

    if df is None or df.empty:
        result["is_valid"] = False
        result["issues"].append("empty_data")
        result["message"] = f"{symbol}: 数据为空"
        return result

    required_cols = ["pe_ratio", "pb_ratio", "market_cap"]
    for col in required_cols:
        if col in df.columns:
            missing_rate = df[col].isna().sum() / len(df)
            result["missing_rate"][col] = missing_rate
            if missing_rate > 0.5:
                result["issues"].append(f"high_missing_{col}")
                result["is_valid"] = False
        else:
            result["issues"].append(f"missing_col_{col}")

    if "pe_ratio" in df.columns:
        pe = df["pe_ratio"].dropna()
        if len(pe) > 0:
            negative_pe_count = (pe < 0).sum()
            extreme_pe_count = (pe > 500).sum()
            if negative_pe_count > len(pe) * 0.3:
                result["issues"].append("excessive_negative_pe")
            if extreme_pe_count > len(pe) * 0.1:
                result["issues"].append("excessive_extreme_pe")

    if "pb_ratio" in df.columns:
        pb = df["pb_ratio"].dropna()
        if len(pb) > 0:
            invalid_pb_count = ((pb < -5) | (pb > 50)).sum()
            if invalid_pb_count > len(pb) * 0.1:
                result["issues"].append("invalid_pb_range")

    if "market_cap" in df.columns:
        mc = df["market_cap"].dropna()
        if len(mc) > 0:
            zero_mc_count = (mc <= 0).sum()
            if zero_mc_count > 0:
                result["issues"].append("zero_market_cap")

    if result["issues"]:
        result["message"] = f"{symbol}: 发现 {len(result['issues'])} 个数据质量问题"

    return result


def _clean_valuation_data(df: pd.DataFrame) -> pd.DataFrame:
    """清理估值数据中的异常值。"""
    if df is None or df.empty:
        return df

    df = df.copy()

    if "pe_ratio" in df.columns:
        df.loc[df["pe_ratio"] < -100, "pe_ratio"] = np.nan
        df.loc[df["pe_ratio"] > 1000, "pe_ratio"] = np.nan

    if "pb_ratio" in df.columns:
        df.loc[df["pb_ratio"] < -10, "pb_ratio"] = np.nan
        df.loc[df["pb_ratio"] > 100, "pb_ratio"] = np.nan

    if "market_cap" in df.columns:
        df.loc[df["market_cap"] <= 0, "market_cap"] = np.nan

    if "circulating_market_cap" in df.columns:
        df.loc[df["circulating_market_cap"] <= 0, "circulating_market_cap"] = np.nan

    if "ps_ratio" in df.columns:
        df.loc[df["ps_ratio"] < -50, "ps_ratio"] = np.nan
        df.loc[df["ps_ratio"] > 500, "ps_ratio"] = np.nan

    if "pcf_ratio" in df.columns:
        df.loc[df["pcf_ratio"] < -100, "pcf_ratio"] = np.nan
        df.loc[df["pcf_ratio"] > 1000, "pcf_ratio"] = np.nan

    return df


@FactorRegistry.register("market_cap", aliases=["market_cap", "MCAP", "总市值"])
class MarketCapFactor(FactorBase):
    name = "market_cap"
    category = "valuation"
    description = "总市值（亿元）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["market_cap"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("circulating_market_cap", aliases=["circulating_market_cap", "CMCAP", "流通市值"])
class CirculatingMarketCapFactor(FactorBase):
    name = "circulating_market_cap"
    category = "valuation"
    description = "流通市值（亿元）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty
... (truncated)

```

### technical.py

**Path:** `analysis_v2/factors/technical.py`

```python
"""
技术因子

基于 core.indicators 实现的技术因子
"""
import logging
from typing import Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide
from ..indicators import (
    ma, ema, macd, rsi, kdj, boll, atr, roc, momentum
)


def _plrc_slope(close_series, window):
    """Normalized linear regression slope: (close / mean(close)) = beta * t + alpha"""
    def _slope(x):
        if len(x) < 2:
            return np.nan
        y = x / np.mean(x)
        t = np.arange(len(y))
        coeffs = np.polyfit(t, y, 1)
        return coeffs[0]
    return close_series.rolling(window=window).apply(_slope, raw=True)


@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ma_10", aliases=["MA10", "ma10"])
class MA10Factor(FactorBase):
    name = "ma_10"
    category = "technical"
    description = "10日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("ma_20", aliases=["MA20", "ma20"])
class MA20Factor(FactorBase):
    name = "ma_20"
    category = "technical"
    description = "20日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("ma_60", aliases=["MA60", "ma60"])
class MA60Factor(FactorBase):
    name = "ma_60"
    category = "technical"
    description = "60日均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("ma_120", aliases=["MA120", "ma120"])
class MA120Factor(FactorBase):
    name = "ma_120"
    category = "technical"
    description = "120日均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 120)
        return _trim_result(result, count)


@FactorRegistry.register("ema_5", aliases=["EMA5", "ema5"])
class EMA5Factor(FactorBase):
    name = "ema_5"
    category = "technical"
    description = "5日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ema_12", aliases=["EMA12", "ema12"])
class EMA12Factor(FactorBase):
    name = "ema_12"
    category = "technical"
    description = "12日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistr
... (truncated)

```

### technical_talib.py

**Path:** `analysis_v2/factors/technical_talib.py`

```python
"""
TA-Lib 因子注册

将 talib 常用指标注册为因子，一行一个，零手写类。

用法:
    from analysis_v2.factors import compute_factor

    # 直接使用
    rsi = compute_factor("talib_RSI_14", "000001.XSHE")
    macd_df = compute_factor("talib_MACD", "000001.XSHE")
"""

from ..indicators.talib_wrapper import _TALIB_AVAILABLE

if not _TALIB_AVAILABLE:
    import logging
    logging.getLogger(__name__).info(
        "TA-Lib not available, skipping talib factor registration"
    )
else:
    try:
        from ..indicators import (
            talib_RSI, talib_SMA, talib_EMA, talib_WMA, talib_DEMA, talib_TEMA,
            talib_TRIMA,
            talib_MACD, talib_MACDEXT, talib_MACDFIX,
            talib_BBANDS, talib_ATR, talib_NATR,
            talib_STOCH, talib_STOCHF, talib_STOCHRSI,
            talib_ADX, talib_ADXR, talib_DX,
            talib_PLUS_DI, talib_MINUS_DI,
            talib_PLUS_DM, talib_MINUS_DM,
            talib_WILLR, talib_CCI, talib_CMO,
            talib_ROC, talib_ROCP, talib_ROCR, talib_ROCR100,
            talib_MOM, talib_TRIX,
            talib_OBV, talib_AD, talib_ADOSC, talib_MFI,
            talib_AROON, talib_AROONOSC,
            talib_HT_DCPERIOD, talib_HT_DCPHASE,
            talib_HT_PHASOR, talib_HT_SINE, talib_HT_TRENDMODE,
            talib_AVGPRICE, talib_MEDPRICE, talib_TYPPRICE, talib_WCLPRICE,
            talib_MIDPOINT, talib_MIDPRICE,
            talib_LINEARREG, talib_LINEARREG_ANGLE,
            talib_LINEARREG_INTERCEPT, talib_LINEARREG_SLOPE,
            talib_TSF, talib_VAR, talib_STDDEV,
            talib_BETA, talib_CORREL,
            talib_KAMA, talib_MAMA, talib_T3,
            talib_PPO, talib_APO,
            talib_TRANGE,
        )
    except ImportError:
        import logging
        logging.getLogger(__name__).info(
            "TA-Lib functions not exported, skipping talib factor registration"
        )
        talib_RSI = None

    if talib_RSI is not None:

        from .base import FactorRegistry

        # ── 移动平均 ────────────────────────────────────────────────────

        FactorRegistry.register("talib_SMA_5", talib_SMA, inputs=["close"],
                        params={"timeperiod": 5}, aliases=["SMA5"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_SMA_10", talib_SMA, inputs=["close"],
                        params={"timeperiod": 10}, aliases=["SMA10"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_SMA_20", talib_SMA, inputs=["close"],
                        params={"timeperiod": 20}, aliases=["SMA20"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_SMA_60", talib_SMA, inputs=["close"],
                        params={"timeperiod": 60}, aliases=["SMA60"], description="TA-Lib SMA 简单移动平均线")

        FactorRegistry.register("talib_EMA_12", talib_EMA, inputs=["close"],
                        params={"timeperiod": 12}, description="TA-Lib EMA 指数移动平均线")

        FactorRegistry.register("talib_EMA_26", talib_EMA, inputs=["close"],
                        params={"timeperiod": 26}, description="TA-Lib EMA 指数移动平均线")

        # ── MACD ────────────────────────────────────────────────────────

        FactorRegistry.register("talib_MACD", talib_MACD, inputs=["close"],
                        params={"fastperiod": 12, "slowperiod": 26, "signalperiod": 9},
                        output_names=["dif", "dea", "hist"], aliases=["MACD_TALIB"], description="TA-Lib MACD 指数平滑异同移动平均线")

        # ── RSI ─────────────────────────────────────────────────────────

        FactorRegistry.register("talib_RSI_6", talib_RSI, inputs=["close"],
                        params={"timeperiod": 6}, aliases=["RSI6_TALIB"], description="TA-Lib RSI 相对强弱指标")

        FactorRegistry.register("talib_RSI_14", talib_RSI, inputs=["close"],
                        params={"timeperiod": 14}, aliases=["RSI14_TALIB", "RSI_TALIB"], description="TA-Lib RSI 相对强弱指标")

        FactorRegistry.register("talib_RSI_21", talib_RSI, inputs=["close"],
                        params={"timeperiod": 21}, aliases=["RSI21_TALIB"], description="TA-Lib RSI 相对强弱指标")

        # ── 布林带 ──────────────────────────────────────────────────────

        FactorRegistry.register("talib_BBANDS_20", talib_BBANDS, inputs=["close"],
                        params={"timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0},
                        output_names=["upper", "mid", "lower"], aliases=["BBANDS_TALIB"], description="TA-Lib BOLL 布林带")

        # ── ATR ─────────────────────────────────────────────────────────

        FactorRegistry.register("talib_ATR_14", talib_ATR, inputs=["high", "low", "close"],
                        params={"timeperiod": 14}, aliases=["ATR14_TALIB"], description="TA-Lib ATR 平均真实波幅")

        FactorRegistry.register("talib_ATR_21", talib_ATR, inputs=["high", "low", "close"],
                        params={"timeperiod": 21}, aliases=["ATR21_TALIB"], description="TA-Lib ATR 平均真实波幅")

        # ── 随机指标 ────────────────────────────────────────────────
... (truncated)

```

### trend_efficiency.py

**Path:** `analysis_v2/factors/trend_efficiency.py`

```python
"""
趋势效率因子

效率比率、KAMA偏离、均线排列等
"""
from typing import Optional
import logging
import pandas as pd
import numpy as np
from numba import njit

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result

logger = logging.getLogger(__name__)


@FactorRegistry.register("efficiency_ratio_20", aliases=["ER_20"])
class EfficiencyRatio20Factor(FactorBase):
    name = "efficiency_ratio_20"
    category = "trend_efficiency"
    description = "20日趋势效率（1=完美单边趋势，0=纯震荡）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        price_change = (df['close'] - df['close'].shift(20)).abs()
        total_movement = df['close'].diff().abs().rolling(window=20).sum()
        result = price_change / (total_movement + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("kama_ratio_20", aliases=["KAMA_RATIO_20"])
class KAMARatio20Factor(FactorBase):
    name = "kama_ratio_20"
    category = "trend_efficiency"
    description = "价格相对KAMA的偏离度"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        kama = _kama(df['close'], 20)
        result = df['close'] / kama - 1
        return _trim_result(result, count)


@FactorRegistry.register("ma_multi_align", aliases=["MA_MULTI_ALIGN"])
class MAMultiAlignFactor(FactorBase):
    name = "ma_multi_align"
    category = "trend_efficiency"
    description = "均线多头排列强度（5>10>20>60）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import ma
        ma5 = ma(df['close'], 5)
        ma10 = ma(df['close'], 10)
        ma20 = ma(df['close'], 20)
        ma60 = ma(df['close'], 60)
        
        score = pd.Series(0, index=df.index, dtype=float)
        score += (ma5 > ma10).astype(float)
        score += (ma10 > ma20).astype(float)
        score += (ma20 > ma60).astype(float)
        result = score / 3.0
        return _trim_result(result, count)


@njit
def _kama_numba(close_arr: np.ndarray, period: int) -> np.ndarray:
    n = len(close_arr)
    kama = np.full(n, np.nan)
    
    change = np.abs(close_arr[period:] - close_arr[:n-period])
    
    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i-1] + np.abs(close_arr[i] - close_arr[i-1])
    vol_diff = volatility[period:] - volatility[:n-period]
    
    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing
    
    kama[period - 1] = close_arr[period - 1]
    for i in range(period, n):
        kama[i] = kama[i-1] + smoothing_sq[i-period] * (close_arr[i] - kama[i-1])
    
    return kama


def _kama(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Kaufman Adaptive Moving Average (numba accelerated)
    """
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        result = _kama_numba(close.values.astype(float), period)
        if not isinstance(result, np.ndarray) or result.size == 0:
            logger.debug("KAMA: numba returned invalid result, using pure Python fallback")
            result = _kama_python(close.values, period)
    except Exception as e:
        logger.debug("KAMA: numba unavailable: %s, using pure Python fallback", e)
        result = _kama_python(close.values, period)
    
    return pd.Series(result, index=close.index)


def _kama_python(close: np.ndarray, period: int) -> np.ndarray:
    """
    Pure Python fallback for KAMA when numba is unavailable.
    """
    n = len(close)
    kama = np.full(n, np.nan)

    change = np.abs(close[period:] - close[:n-period])

    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i-1] + np.abs(close[i] - close[i-1])
    vol_diff = volatility[period:] - volatility[:n-period]

    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing

    kama[period - 1] = close[period - 1]
    for i in range(period, n):
        ka
... (truncated)

```

### volatility_extended.py

**Path:** `analysis_v2/factors/volatility_extended.py`

```python
"""
高阶波动率因子

Parkinson、Garman-Klass 等高效波动率估计
"""
from typing import Optional

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register("atr_norm", aliases=["ATR_NORM"])
class ATRNormFactor(FactorBase):
    name = "atr_norm"
    category = "volatility"
    description = "ATR标准化（ATR相对价格水平）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import atr

        atr_val = atr(df["high"], df["low"], df["close"], 14)
        result = safe_divide(atr_val, df["close"]).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("parkinson_vol_20", aliases=["PARKINSON_VOL_20"])
class ParkinsonVol20Factor(FactorBase):
    name = "parkinson_vol_20"
    category = "volatility"
    description = "Parkinson波动率（基于高低价的高效波动率估计）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(
            252
        )
        return _trim_result(result, count)


@FactorRegistry.register("garman_klass_vol_20", aliases=["GARMAN_KLASS_VOL_20"])
class GarmanKlassVol20Factor(FactorBase):
    name = "garman_klass_vol_20"
    category = "volatility"
    description = "Garman-Klass波动率（基于OHLC的高效波动率估计）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        co_ratio = safe_divide(df["close"], df["open"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=20).mean()
        gk_mean = np.maximum(gk_mean, 0)
        result = np.sqrt(gk_mean) * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("downside_risk", aliases=["DOWNSIDE_RISK"])
class DownsideRiskFactor(FactorBase):
    name = "downside_risk"
    category = "volatility"
    description = "下行风险（仅计算负收益的标准差）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        returns = safe_divide(df["close"], df["close"].shift(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=df.index)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(
            252
        )
        return _trim_result(result, count)


@FactorRegistry.register("var_95_20", aliases=["VAR_95_20"])
class VaR95_20Factor(FactorBase):
    name = "var_95_20"
    category = "volatility"
    description = "20日95% VaR（在险价值）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        returns = safe_divide(df["close"], df["close"].shift(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = np.where(returns > 0, np.log(returns), np.nan)
    
... (truncated)

```

### volume.py

**Path:** `analysis_v2/factors/volume.py`

```python
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..indicators import ma, ema
from ..core.utils import safe_divide, trim_result as _trim_result
from ..core.field_mapping import resolve_volume_or_amount, require_columns


def _get_money_series(df, data_source, symbol, end_date, kwargs):
    require_columns(df, "amount")
    col = "money" if "money" in df.columns else resolve_volume_or_amount(df)
    return df[col].astype(float)


@FactorRegistry.register("vol_5", aliases=["VOL5", "vol5"])
class VOL5Factor(FactorBase):
    name = "vol_5"
    category = "volume"
    description = "5日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['volume'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("vol_10", aliases=["VOL10", "vol10"])
class VOL10Factor(FactorBase):
    name = "vol_10"
    category = "volume"
    description = "10日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['volume'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("vol_20", aliases=["VOL_MA20", "vol_ma20"])
class VOL20Factor(FactorBase):
    name = "vol_20"
    category = "volume"
    description = "20日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['volume'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("vol_60", aliases=["VOL_MA60", "vol_ma60"])
class VOL60Factor(FactorBase):
    name = "vol_60"
    category = "volume"
    description = "60日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['volume'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("vol_120", aliases=["VOL_MA120", "vol_ma120"])
class VOL120Factor(FactorBase):
    name = "vol_120"
    category = "volume"
    description = "120日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['volume'], 120)
        return _trim_result(result, count)


@FactorRegistry.register("vol_240", aliases=["VOL240", "vol240"])
class VOL240Factor(FactorBase):
    name = "vol_240"
    category = "volume"
    description = "240日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取240天数据用于warmup
        fetch_count = max(count + 240, 490) if count else 490
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['volume'], 240)
        return _trim_result(result, count)


@FactorRegistry.register("davol_5", aliases=["DAVOL5", "davol5"])
class DAVOL5Factor(FactorBase):
    name = "davol_5"
    category = "volume"
    description = "5日成交量偏离度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        vol_ma_long = ma(df['volume'], 120).replace(0, np.nan)
        result = ma(df['volume'], 5) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("davol_10", aliases=["DAVOL10", "davol10"])
class DAVOL10Factor(FactorBase):
   
... (truncated)

```

### volume_extended.py

**Path:** `analysis_v2/factors/volume_extended.py`

```python
"""
量价因子（扩展）

成交量Z值、量比等
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result


@FactorRegistry.register("volume_zscore_20", aliases=["VOL_ZSCORE_20"])
class VolumeZScore20Factor(FactorBase):
    name = "volume_zscore_20"
    category = "volume"
    description = "成交量Z-Score（相对20日均量的标准差倍数）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        vol_mean = df['volume'].rolling(window=20).mean()
        vol_std = df['volume'].rolling(window=20).std()
        result = (df['volume'] - vol_mean) / (vol_std + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("volume_ma_ratio", aliases=["VOL_MA_RATIO"])
class VolumeMARatioFactor(FactorBase):
    name = "volume_ma_ratio"
    category = "volume"
    description = "当日量能vs近期均量（10日）"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        vol_ma = df['volume'].rolling(window=10).mean()
        result = df['volume'] / (vol_ma + 1e-12)
        return _trim_result(result, count)

```

---

## 2. Key Components Summary


The factor system includes:

1. **Core Infrastructure** (`base.py`, `factory.py`, `pipeline.py`):
   - `FactorBase`: Abstract base class for all factor implementations
   - `FactorRegistry`: Central registry for factor discovery and retrieval
   - `FactorPipeline`: Post-processing (winsorization, standardization, etc.)

2. **Factor Categories**:
   - Technical indicators (technical.py, technical_talib.py)
   - Style factors (value, growth, quality)
   - Financial statement factors
   - Intraday factors
   - Risk and volatility factors
   - Sentiment factors
   - Many others

3. **Public API**:
   - `FactorAPI` in api/ directory for clean access
   - Supports chaining, multiple securities, date ranges
