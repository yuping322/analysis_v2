"""
Qlib Alpha158/360 因子注册

支持四种因子集:
- qlib_alpha158_*: Alpha158 因子 (~158 个)
- qlib_alpha360_*: Alpha360 因子 (~360 个)
- qlib_alpha158vwap_*: 基于 VWAP 的 Alpha158 变体 (~158 个)
- qlib_alpha360vwap_*: 基于 VWAP 的 Alpha360 变体 (~360 个)

每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。

用法:
    from analysis_v2.factors import compute_factor

    # 使用已注册的因子
    beta = compute_factor("qlib_alpha158_BETA10", "000001.XSHE")

    # 动态创建因子
    from analysis_v2.factors.qlib_factors import create_qlib_factor
    factor = create_qlib_factor("RSI10", factor_set="Alpha158")
    result = factor.compute("000001.XSHE")
"""

from __future__ import annotations

import logging
import threading

import pandas as pd

from ..core.config import FACTOR_FALLBACK_COUNT
from ..indicators import qlib as qlib_ind
from .base import FactorBase, FactorRegistry

# Module-level cache to avoid repeated qlib.init() calls.
# Key: (symbol, end_date, count, factor_set)
# Value: DataFrame with all extracted factors for that OHLCV slice.
logger = logging.getLogger(__name__)
_QLIB_FACTOR_CACHE: dict = {}
_QLIB_FACTOR_CACHE_LOCK = threading.Lock()


class QlibAlphaFactor(FactorBase):
    """
    Qlib Alpha 因子 - 动态提取

    支持通过因子名称自动识别因子集:
    - qlib_alpha158_XXX -> Alpha158
    - qlib_alpha360_XXX -> Alpha360
    - qlib_alpha158vwap_XXX -> Alpha158vwap
    - qlib_alpha360vwap_XXX -> Alpha360vwap
    """

    detail = (
        "数据来源：qlib数据源，通过get_stock_daily获取个股日线OHLCV数据\n"
        "构造/计算方法：通过QlibFactorExtractor.extract_all()批量计算整个因子集，再按列名提取单个因子值；"
        "支持Alpha158/Alpha360/Alpha158vwap/Alpha360vwap四种因子集，缓存已计算的因子集避免重复计算\n"
        "经济含义：因子提取动态计算，实际含义取决于具体的因子名称和因子集；BETA测量市场风险暴露度，"
        "RSI衡量超买超卖，MOM/ROC测量动量，VOL/STD测量波动率，MA/VMA测量趋势\n"
        "符号处理/解读：值取决于具体因子，符号直接反映指标方向；需查阅对应因子集的原始定义获得准确解读\n"
        "缺失处理：首次计算时调用extract_all缓存整个因子集，后续直接读取缓存；数据不足60日时返回空Series\n"
        "使用场景/局限：适用于需要完整qlib Alpha因子集的场景；依赖qlib环境（pip install qlib），"
        "因子释义需参考qlib官方文档"
    )

    def __init__(
        self,
        name: str,
        factor_set: str = "Alpha158",
        description: str = "Qlib Alpha 因子",
    ):
        self.name = name
        self.factor_set = factor_set
        self.category = "qlib"
        self.description = description

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = FACTOR_FALLBACK_COUNT,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count + 60
        )
        if df.empty:
            return pd.Series(dtype=float)

        raw_name = self._extract_raw_name(self.name)
        cache_key = (symbol, end_date, count, self.factor_set)

        with _QLIB_FACTOR_CACHE_LOCK:
            if cache_key in _QLIB_FACTOR_CACHE:
                all_factors = _QLIB_FACTOR_CACHE[cache_key]
            else:
                all_factors = None

        if all_factors is None:
            try:
                all_factors = qlib_ind.QlibFactorExtractor.extract_all(
                    ohlcv=df,
                    factor_set=self.factor_set,
                )
                if all_factors.empty:
                    return pd.Series(dtype=float)
                with _QLIB_FACTOR_CACHE_LOCK:
                    _QLIB_FACTOR_CACHE[cache_key] = all_factors
            except ImportError:
                return pd.Series(dtype=float)
            except Exception:
                return pd.Series(dtype=float)
        prefix = qlib_ind.QlibFactorExtractor.SUPPORTED_SETS.get(self.factor_set, "")
        col_name = f"{prefix}{raw_name}"

        if col_name in all_factors.columns:
            return all_factors[col_name]
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols: list[str], end_date: str | None = None, **kwargs
    ) -> pd.DataFrame:
        """Override: 先尝试一次 extract_all 批量提取，失败则回退到逐只股票"""
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        raw_name = self._extract_raw_name(self.name)
        prefix = qlib_ind.QlibFactorExtractor.SUPPORTED_SETS.get(self.factor_set, "")
        col_name = f"{prefix}{raw_name}"

        cached = {}
        uncached = []
        with _QLIB_FACTOR_CACHE_LOCK:
            for sym in symbols:
                ck = (sym, end_date, count, self.factor_set)
                if ck in _QLIB_FACTOR_CACHE:
                    cached[sym] = _QLIB_FACTOR_CACHE[ck]
                else:
                    uncached.append(sym)

        if uncached:
            dfs = []
            for sym in uncached:
                df = self.data_source.get_stock_daily(
                    sym, end_date=end_date, count=count + 60
                )
                if not df.empty:
                    df = df.copy()
                    code = (
                        sym.replace(".XSHE", "")
                        .replace(".XSHG", "")
                        .replace(".SZ", "")
                        .replace(".SH", "")
                        .zfill(6)
                    )
                    df["code"] = code
                    dfs.append(df)
            if dfs and len(dfs) > 1:
                try:
                    ohlcv = pd.concat(dfs)
                    min_rows = max(count // 2, 10)
                    rows_per_code = ohlcv.groupby("code").size()
                    insufficient = rows_per_code[rows_per_code < min_rows].index
                    if len(insufficient) > 0:
                        logger.warning(
                            "Skipping %d symbols with insufficient data (<%d rows)",
                            len(insufficient),
                            min_rows,
                        )
                        ohlcv = ohlcv[~ohlcv["code"].isin(insufficient)]
                    if ohlcv.empty:
                        msg = "No symbols have sufficient data for qlib batch"
                        raise ValueError(
                            msg
                        )
                    batch = qlib_ind.QlibFactorExtractor.extract_all(
                        ohlcv=ohlcv, factor_set=self.factor_set
                    )
                    if not batch.empty and isinstance(batch.index, pd.MultiIndex):
                        codes_in_result = batch.index.get_level_values("code").unique()
                        for sym in uncached:
                            code = (
                                sym.replace(".XSHE", "")
                                .replace(".XSHG", "")
                                .replace(".SZ", "")
                                .replace(".SH", "")
                                .zfill(6)
                            )
                            if code in codes_in_result:
                                sym_df = batch.xs(code, level="code", drop_level=True)
                                with _QLIB_FACTOR_CACHE_LOCK:
                                    _QLIB_FACTOR_CACHE[
                                        (sym, end_date, count, self.factor_set)
                                    ] = sym_df
                                cached[sym] = sym_df
                except Exception:
                    logger.warning(
                        "Failed to fetch batch factor data, falling back to individual compute",
                        exc_info=True,
                    )

            for sym in uncached:
                if sym in cached:
                    continue
                try:
                    s = self.compute(sym, end_date=end_date, count=count)
                    if not s.empty:
                        with _QLIB_FACTOR_CACHE_LOCK:
                            cached[sym] = _QLIB_FACTOR_CACHE.get(
                                (sym, end_date, count, self.factor_set), pd.DataFrame()
                            )
                except Exception:
                    logger.warning(
                        "Failed to compute factor for %s", sym, exc_info=True
                    )

        result = {}
        for sym in symbols:
            data = cached.get(sym)
            if data is not None and col_name in data.columns:
                result[sym] = data[col_name]
        return pd.DataFrame(result) if result else pd.DataFrame()

    @staticmethod
    def _extract_raw_name(full_name: str) -> str:
        """从完整因子名提取原始因子名"""
        for prefix in [
            "qlib_alpha360vwap_",
            "qlib_alpha158vwap_",
            "qlib_alpha360_",
            "qlib_alpha158_",
        ]:
            if full_name.startswith(prefix):
                return full_name[len(prefix) :]
        return full_name

    @staticmethod
    def _detect_factor_set(full_name: str) -> str:
        """从因子名自动检测因子集"""
        if "alpha360vwap" in full_name.lower():
            return "Alpha360vwap"
        if "alpha158vwap" in full_name.lower():
            return "Alpha158vwap"
        if "alpha360" in full_name.lower():
            return "Alpha360"
        return "Alpha158"


def create_qlib_factor(
    factor_name: str,
    factor_set: str = "Alpha158",
    description: str = "",
) -> QlibAlphaFactor:
    """
    动态创建 Qlib 因子

    Args:
        factor_name: 因子名称（如 'BETA10' 或 'qlib_alpha158_BETA10'）
        factor_set: 因子集 (Alpha158, Alpha360, Alpha158vwap, Alpha360vwap)
        description: 描述

    Returns:
        QlibAlphaFactor 实例

    Examples:
        factor = create_qlib_factor("BETA10", "Alpha158")
        result = factor.compute("000001.XSHE")

        factor = create_qlib_factor("qlib_alpha158_BETA10")
        result = factor.compute("000001.XSHE")
    """
    if factor_name.startswith("qlib_"):
        detected_set = QlibAlphaFactor._detect_factor_set(factor_name)
        return QlibAlphaFactor(
            name=factor_name,
            factor_set=detected_set,
            description=description or f"Qlib {detected_set} 因子",
        )

    full_name = f"qlib_{factor_set.lower()}_{factor_name}"
    return QlibAlphaFactor(
        name=full_name,
        factor_set=factor_set,
        description=description or f"Qlib {factor_set} 因子: {factor_name}",
    )


def clear_qlib_cache():
    """Clear the qlib factor cache. Call between dates to free memory."""
    with _QLIB_FACTOR_CACHE_LOCK:
        _QLIB_FACTOR_CACHE.clear()


def register_qlib_factors(
    factor_set: str = "Alpha158",
    factor_names: list | None = None,
) -> list:
    """
    批量注册 Qlib 因子

    Args:
        factor_set: 因子集名称
        factor_names: 因子名称列表，None 则使用常用因子

    Returns:
        已注册的因子名列表
    """
    if factor_names is None:
        factor_names = _get_common_qlib_factors(factor_set)

    prefix = qlib_ind.QlibFactorExtractor.SUPPORTED_SETS.get(factor_set, "")
    registered = []

    for name in factor_names:
        full_name = f"{prefix}{name}"
        factor = QlibAlphaFactor(
            name=full_name,
            factor_set=factor_set,
            description=f"Qlib {factor_set} 因子: {name}",
        )
        FactorRegistry.register(full_name, factor)
        registered.append(full_name)

    return registered


def _get_common_qlib_factors(factor_set: str) -> list:
    """获取常用 Qlib 因子名称"""
    common = {
        "Alpha158": [
            "BETA10",
            "BETA20",
            "BETA30",
            "BETA60",
            "RSI10",
            "RSI14",
            "RSI20",
            "MOM5",
            "MOM10",
            "MOM20",
            "MOM30",
            "ROC10",
            "ROC20",
            "ROC30",
            "VOL10",
            "VOL20",
            "VOL30",
            "STD5",
            "STD10",
            "STD20",
            "SKEW10",
            "SKEW20",
            "KURT10",
            "KURT20",
            "MAX5",
            "MAX10",
            "MAX20",
            "MIN5",
            "MIN10",
            "MIN20",
            "QTLU10",
            "QTLU20",
            "QTLD10",
            "QTLD20",
            "RANK10",
            "RANK20",
            "RESI10",
            "RESI20",
            "MA5",
            "MA10",
            "MA20",
            "MA30",
            "MA60",
            "IMAX5",
            "IMAX10",
            "IMAX20",
            "IMIN5",
            "IMIN10",
            "IMIN20",
            "IMXD5",
            "IMXD10",
            "IMXD20",
            "CORR5",
            "CORR10",
            "CORR20",
            "CORD5",
            "CORD10",
            "CORD20",
            "CNTP10",
            "CNTP20",
            "CNTN10",
            "CNTN20",
            "CNTD10",
            "CNTD20",
            "SUMP5",
            "SUMP10",
            "SUMP20",
            "SUMN5",
            "SUMN10",
            "SUMN20",
            "SUMD5",
            "SUMD10",
            "SUMD20",
            "VMA5",
            "VMA10",
            "VMA20",
            "VSTD5",
            "VSTD10",
            "VSTD20",
            "WVMA5",
            "WVMA10",
            "WVMA20",
            "VSUMP5",
            "VSUMP10",
            "VSUMP20",
            "VSUMN5",
            "VSUMN10",
            "VSUMN20",
            "VSUMD5",
            "VSUMD10",
            "VSUMD20",
            "VMEAN5",
            "VMEAN10",
            "VMEAN20",
        ],
        "Alpha360": [
            "OPEN0",
            "HIGH0",
            "LOW0",
            "CLOSE0",
            "VOLUME0",
            "VWAP0",
            "CNTD10",
            "CNTD20",
            "CNTD30",
            "CNTN10",
            "CNTN20",
            "CNTN30",
            "CNTP10",
            "CNTP20",
            "CNTP30",
            "VSTD10",
            "VSTD20",
            "VSTD30",
            "LOW5",
            "LOW10",
            "LOW20",
            "HIGH5",
            "HIGH10",
            "HIGH20",
            "RSV5",
            "RSV10",
            "RSV20",
            "IMAX5",
            "IMAX10",
            "IMAX20",
            "IMIN5",
            "IMIN10",
            "IMIN20",
            "IMXD5",
            "IMXD10",
            "IMXD20",
            "KMID",
            "KLEN",
            "KMID2",
            "KUP",
            "KUP2",
            "KLOW",
            "KLOW2",
            "KSFT",
            "KSFT2",
        ],
        "Alpha158vwap": [
            "BETA10",
            "BETA20",
            "RSI10",
            "RSI14",
            "MOM5",
            "MOM10",
            "MOM20",
            "VOL10",
            "VOL20",
            "STD10",
            "STD20",
            "MA5",
            "MA10",
            "MA20",
            "MA60",
        ],
        "Alpha360vwap": [
            "OPEN0",
            "HIGH0",
            "LOW0",
            "CLOSE0",
            "VOLUME0",
            "VWAP0",
            "CNTD10",
            "CNTN10",
            "CNTP10",
        ],
    }
    return common.get(factor_set, [])


register_qlib_factors("Alpha158")
# Alpha360/vwap 仅在 Python<3.13+完整环境可用，此处省略
# register_qlib_factors('Alpha360')
# register_qlib_factors('Alpha158vwap')
# register_qlib_factors('Alpha360vwap')
