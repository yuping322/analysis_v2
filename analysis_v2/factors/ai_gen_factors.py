"""
AI-Gen 插件因子桥接层

从 lixinger-openapi/output/daily/{date}/{plugin}.csv 读取标准化每日输出，
注册为 FactorBase 因子，自动参与 FactorComputer 批量计算。

每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。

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

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import ClassVar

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
    logger.warning(
        "AI_GEN_OUTPUT_DIR not configured and no plugin data found at %s", fallback
    )
    logger.warning(
        "Set env ANALYSIS_AI_GEN_DIR to the directory containing {date}/{plugin}.csv files"
    )
    return str(fallback)


AI_GEN_OUTPUT_DIR = _resolve_output_dir()

# ── 因子映射表 ────────────────────────────────────────────────────────────
# {factor_name: (csv_basename, column_name, category, description_suffix)}

FACTOR_MAP: dict[str, tuple] = {
    # ── 估值 ──
    "ai_val_upside_pct": ("valuation", "upside_pct", "valuation", "上涨空间百分比"),
    "ai_val_confidence": (
        "valuation",
        "valuation_confidence",
        "valuation",
        "估值置信度",
    ),
    # ── 市场状态 ──
    "ai_reg_state_id": ("regime_lab", "market_state_id", "regime", "市场状态编码"),
    "ai_reg_confidence": ("regime_lab", "state_confidence", "regime", "市场状态置信度"),
    "ai_reg_liquidity_prob": (
        "regime_lab",
        "liquidity_prob",
        "regime",
        "流动性驱动概率",
    ),
    "ai_reg_earnings_prob": ("regime_lab", "earnings_prob", "regime", "盈利驱动概率"),
    "ai_reg_riskoff_prob": ("regime_lab", "risk_off_prob", "regime", "避险概率"),
    "ai_reg_policy_prob": ("regime_lab", "policy_prob", "regime", "政策主导概率"),
    "ai_reg_shock_prob": ("regime_lab", "shock_prob", "regime", "冲击过渡概率"),
    # ── 业绩预期差 ──
    "ai_earn_surprise": ("earnings_gap", "surprise_fy0", "earnings", "业绩超预期幅度"),
    "ai_earn_undertraded": (
        "earnings_gap",
        "undertraded_score",
        "earnings",
        "未充分交易得分",
    ),
    "ai_earn_continuation": (
        "earnings_gap",
        "continuation_score",
        "earnings",
        "延续概率得分",
    ),
    "ai_earn_grade_id": (
        "earnings_gap",
        "continuation_grade_id",
        "earnings",
        "预期差等级编码",
    ),
    # ── 财务鉴证 ──
    "ai_foren_fragility": (
        "forensics",
        "fragility_score",
        "forensics",
        "财务脆弱性总分",
    ),
    "ai_foren_band_id": ("forensics", "fragility_band_id", "forensics", "风险档位编码"),
    "ai_foren_fq": ("forensics", "fq_score", "forensics", "财务质量子维度"),
    "ai_foren_gv": ("forensics", "gv_score", "forensics", "治理子维度"),
    "ai_foren_receivables_risk": (
        "forensics",
        "receivables_risk",
        "forensics",
        "应收款风险",
    ),
    "ai_foren_ocf_risk": ("forensics", "ocf_ni_risk", "forensics", "现金流风险"),
    "ai_foren_goodwill_risk": ("forensics", "goodwill_risk", "forensics", "商誉风险"),
    "ai_foren_pledge_risk": ("forensics", "pledge_risk", "forensics", "质押风险"),
    # ── 资金微观结构 ──
    "ai_flow_quality": (
        "flow_microstructure",
        "flow_quality_score",
        "flow",
        "资金流质量",
    ),
    "ai_flow_regime_id": (
        "flow_microstructure",
        "flow_regime_id",
        "flow",
        "资金状态编码",
    ),
    "ai_flow_source_quality": (
        "flow_microstructure",
        "source_quality",
        "flow",
        "资金来源质量",
    ),
    "ai_flow_stability": (
        "flow_microstructure",
        "stability_score",
        "flow",
        "资金稳定性",
    ),
    "ai_flow_structure_health": (
        "flow_microstructure",
        "structure_health",
        "flow",
        "结构健康度",
    ),
    "ai_flow_crowding_risk": (
        "flow_microstructure",
        "crowding_risk",
        "flow",
        "拥挤风险",
    ),
    "ai_flow_fragility_risk": (
        "flow_microstructure",
        "fragility_risk",
        "flow",
        "脆弱性风险",
    ),
}

# ── 导出列表（供 ML 配置使用） ────────────────────────────────────────────

AI_GEN_FACTOR_NAMES: list[str] = list(FACTOR_MAP.keys())

AI_GEN_NEG_FACTORS: list[str] = [
    "ai_foren_fragility",
    "ai_foren_band_id",
    "ai_foren_receivables_risk",
    "ai_foren_ocf_risk",
    "ai_foren_goodwill_risk",
    "ai_foren_pledge_risk",
    "ai_flow_crowding_risk",
    "ai_flow_fragility_risk",
]

AI_GEN_SPARSE_FACTORS: list[str] = [
    "ai_earn_surprise",
    "ai_earn_undertraded",
    "ai_earn_continuation",
    "ai_earn_grade_id",
]

# ── FactorBase 实现 ───────────────────────────────────────────────────────


class AiGenFactor(FactorBase):
    """AI-Gen 插件因子 — 从预生成的 CSV 文件读取值。

    重写 compute_batch() 批量计算时只读一次 CSV，
    将 300 次 IO 降为 1 次。

    当 CSV 文件不存在或 stock 不在文件中时，对应位置为 NaN。
    """

    detail = (
        "数据来源：从lixinger-openapi/output/daily/{date}/{csv_basename}.csv读取预生成的标准化因子数据\n"
        "构造/计算方法：\n"
        "CSV路径格式：{AI_GEN_OUTPUT_DIR}/{YYYY-MM-DD}/{csv_basename}.csv\n"
        "读取步骤：\n"
        "1. 根据日期解析CSV文件路径：date_str = end_date.strftime('%Y-%m-%d')\n"
        "2. 读取CSV：pd.read_csv(csv_path, dtype={'symbol': str})，index='symbol'\n"
        "3. 提取值：df.loc[symbol, csv_column]\n"
        "4. 批量优化：compute_batch()一次读取CSV，所有symbols共享（将300次IO降为1次）\n"
        "经济含义：由AI-Gen插件生成的另类数据因子，涵盖估值、市场状态、业绩预期差、财务鉴证、资金微观结构等维度\n"
        "符号处理/解读：具体含义取决于因子子类别；部分因子为负向因子（值越大越差），ML预处理需取反\n"
        "缺失处理：CSV文件不存在或股票不在文件中时对应位置为NaN；稀疏因子仅部分股票有值\n"
        "使用场景/局限：作为传统量价因子的互补信号，AI生成数据可能存在模型偏差和过拟合风险"
    )

    error_policy: ClassVar[str] = "tolerant"

    def __init__(
        self,
        name: str,
        csv_basename: str,
        csv_column: str,
        sub_category: str = "",
        description_suffix: str = "",
    ):
        self.name = name
        self._csv_basename = csv_basename
        self._csv_column = csv_column
        self.category = "ai_gen"
        self.description = f"AI-Gen {sub_category}.{csv_column}: {description_suffix}"

    # 内存缓存 {(date, csv_basename) -> DataFrame(index=symbol)} — LRU
    _csv_cache: ClassVar[OrderedDict] = OrderedDict()
    _CACHE_MAXSIZE: ClassVar[int] = 500

    def _resolve_dir(self) -> str:
        """运行时解析目录：优先 env var（可在 import 后修改），其次 import 时路径。"""
        env_dir = os.getenv("ANALYSIS_AI_GEN_DIR", "")
        return env_dir or AI_GEN_OUTPUT_DIR

    def _read_csv(self, end_date) -> pd.DataFrame | None:
        if end_date is None:
            return None
        date_str = pd.Timestamp(end_date).strftime("%Y-%m-%d")
        cache_key = (date_str, self._csv_basename)
        if cache_key in self._csv_cache:
            self._csv_cache.move_to_end(cache_key)
            return self._csv_cache[cache_key]
        return None

    @classmethod
    def preload_dates(
        cls, dates: list[str], base_dir: str | None = None
    ) -> int:
        base_dir = base_dir or AI_GEN_OUTPUT_DIR
        if not base_dir or not Path(base_dir).exists():
            return 0
        loaded = 0
        basenames = {v[0] for v in FACTOR_MAP.values()}
        for date_str in dates:
            for basename in basenames:
                cache_key = (date_str, basename)
                if cache_key in cls._csv_cache:
                    continue
                csv_path = Path(base_dir) / date_str / f"{basename}.csv"
                if not csv_path.exists():
                    continue
                try:
                    df = pd.read_csv(csv_path, dtype={"symbol": str})
                    if "symbol" not in df.columns:
                        continue
                    df = df.set_index("symbol")
                    cls._csv_cache[cache_key] = df
                    cls._csv_cache.move_to_end(cache_key)
                    while len(cls._csv_cache) > cls._CACHE_MAXSIZE:
                        cls._csv_cache.popitem(last=False)
                    loaded += 1
                except Exception:
                    logger.warning(
                        "Failed to read %s", csv_path, exc_info=True
                    )
                    continue
        if loaded:
            logger.info("Preloaded %d AI-Gen CSV files into cache", loaded)
        return loaded

    def compute(self, symbol: str, end_date=None, **kwargs) -> pd.Series:
        result = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if result.empty or symbol not in result.columns:
            return pd.Series(dtype=float)
        return result[symbol]

    def compute_batch(
        self, symbols: list[str], end_date=None, **kwargs
    ) -> pd.DataFrame:
        if end_date is None:
            start_date = kwargs.get("start_date")
            if start_date is not None:
                return self._compute_batch_range(symbols, start_date, start_date)
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols)
        date = pd.Timestamp(end_date)
        start_date = kwargs.get("start_date")
        if start_date is not None and pd.Timestamp(start_date) < date:
            return self._compute_batch_range(symbols, start_date, end_date)
        df = self._read_csv(end_date)
        values: dict[str, float] = {}
        for sym in symbols:
            if df is not None and sym in df.index:
                val = df.loc[sym, self._csv_column]
                if isinstance(val, pd.Series):
                    val = val.iloc[0]
                values[sym] = float(val)
        if not values:
            return pd.DataFrame(index=[date], columns=symbols)
        result = pd.DataFrame(values, index=[date])
        for sym in symbols:
            if sym not in result.columns:
                result[sym] = float("nan")
        return result[symbols]

    def _compute_batch_range(self, symbols, start_date, end_date):
        dates = pd.date_range(start_date, end_date, freq="B")
        dfs = []
        for d in dates:
            df = self._read_csv(d)
            values: dict[str, float] = {}
            for sym in symbols:
                if df is not None and sym in df.index:
                    val = df.loc[sym, self._csv_column]
                    if isinstance(val, pd.Series):
                        val = val.iloc[0]
                    values[sym] = float(val)
            if values:
                row = pd.DataFrame(values, index=[pd.Timestamp(d)])
                for sym in symbols:
                    if sym not in row.columns:
                        row[sym] = float("nan")
                dfs.append(row[symbols])
        if not dfs:
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols)
        return pd.concat(dfs)

    @classmethod
    def clear_cache(cls):
        cls._csv_cache.clear()


# ── 自动注册 ──────────────────────────────────────────────────────────────


def register_ai_gen_factors():
    for factor_name, (basename, col, sub_cat, desc) in FACTOR_MAP.items():
        instance = AiGenFactor(factor_name, basename, col, sub_cat, desc)
        try:
            FactorRegistry.register(factor_name, instance)
            logger.debug("Registered ai_gen factor: %s", factor_name)
        except Exception:
            logger.warning("Failed to register factor %s", factor_name, exc_info=True)


def unregister_ai_gen_factors():
    for name in FACTOR_MAP:
        FactorRegistry.unregister(name)
    AiGenFactor.clear_cache()


register_ai_gen_factors()
