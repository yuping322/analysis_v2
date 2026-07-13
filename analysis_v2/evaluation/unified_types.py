"""
UnifiedEvaluator 统一类型定义

FactorSpec  → 统一输入
FactorCertificate → 统一输出
GateResult  → 单一 Gate 输出
GateContext → Gate 运行时上下文
UnifiedConfig → 运行时配置

统计专用类型见 statistics._types（ICResult, QualityGateResult, EvaluationResult 等）。

三个"证书"的关系：
    FactorCertificate（本文件，总证书，UnifiedEvaluator 的最终输出）
        ⊃ OOSCertificate（reporting/oos_certificate.py，OOS 环节的子证书，
          是 FactorCertificate 里 OOS gate 那部分结果的详细版）
        → CertificatePackage（evaluation/protocol/package.py，落盘打包格式，
          把证书 + 因子面板一起序列化成可分发的文件）
protocol/v1.yaml 是这些证书评判口径（阈值、benchmark、成本模型等）的契约来源。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, model_validator

from analysis_v2.core.eval_config import QualityGateConfig


# ═══════════════════════════════════════════════════════════════
# 统一输入
# ═══════════════════════════════════════════════════════════════


@dataclass
class FactorSpec:
    """因子的统一输入描述。

    三种形态（三选一）:
    1. expression: 因子表达式字符串, 如 "rank(ts_corr(close, volume, 20))"
    2. panel: 预计算好的因子值 (date × symbol)
    3. strategy_config: 策略模板参数字典
    """

    name: str
    expression: str | None = None
    panel: Any | None = None  # pd.DataFrame, lazy import
    strategy_config: dict[str, Any] | None = None
    universe: str = "csi500"
    direction: int = 1
    horizon: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def resolve(self) -> Any:
        """将 spec 解析为 factor_data (pd.DataFrame, date×symbol)。"""
        import pandas as pd
        if self.panel is not None:
            return self.panel
        if self.expression is not None:
            from analysis_v2.core import FactorCache
            from analysis_v2.factors.expression.evaluator import evaluate_expression

            cache = FactorCache()
            ohlcv = cache.load_market_panel("2018-01-01", "2026-06-11")
            if not ohlcv:
                raise ValueError(
                    f"FactorCache.load_market_panel() returned empty data. "
                    f"This usually means cache is not available. "
                    f"Run `analysis-v2 data sync daily` to populate."
                )
            df = ohlcv["close"].copy()  # placeholder; expression engine reads from multi-col df
            # Build a flat (long) frame compatible with the expression evaluator
            df = df.stack().reset_index()
            df.columns = ["trade_date", "stock_code", "close"]
            # Merge OHLCV columns back
            for _col in ["open", "high", "low", "volume", "amount", "vwap"]:
                if _col in ohlcv:
                    _extra = ohlcv[_col].stack().reset_index()
                    _extra.columns = ["trade_date", "stock_code", _col]
                    df = df.merge(_extra, on=["trade_date", "stock_code"], how="left")
            # Resolve merge-suffix conflicts (moneyflow vs factor-cache overlap)
            for _col in ["margin_balance", "margin_buy_amount", "margin_repay_amount"]:
                if _col not in df.columns:
                    for _sfx in ["_y", "_x"]:
                        _c = _col + _sfx
                        if _c in df.columns:
                            df[_col] = df[_c]
                            break
            # Column aliases for expression compatibility
            _COL_ALIASES = {
                "rzye": "margin_balance",
            }
            for alias, target in _COL_ALIASES.items():
                if target in df.columns and alias not in df.columns:
                    df[alias] = df[target]
            # Compute market_cap if missing: close * outstanding shares
            if "market_cap" not in df.columns and "close" in df.columns and "outstanding_share" in df.columns:
                df["market_cap"] = df["close"] * df["outstanding_share"]
            result = evaluate_expression(self.expression, df)
            # Convert Series (flat index) to DataFrame panel (date * symbol)
            if isinstance(result, pd.Series) and "trade_date" in df.columns and "stock_code" in df.columns:
                result = result.copy()
                result.index = pd.MultiIndex.from_arrays(
                    [df["trade_date"], df["stock_code"]], names=["date", "symbol"]
                )
                result = result.unstack("symbol")
            return result
        if self.strategy_config is not None:
            from analysis_v2.core import FactorCache
            from analysis_v2.factor_batch.batch_engine import compute_factor

            cache = FactorCache()
            ohlcv = cache.load_market_panel("2018-01-01", "2026-06-11")
            if not ohlcv:
                raise ValueError(
                    f"FactorCache.load_market_panel() returned empty data. "
                    f"Run `analysis-v2 data sync daily` to populate."
                )
            df = ohlcv["close"].copy()
            df = df.stack().reset_index()
            df.columns = ["trade_date", "stock_code", "close"]
            for _col in ["open", "high", "low", "volume", "amount", "vwap"]:
                if _col in ohlcv:
                    _extra = ohlcv[_col].stack().reset_index()
                    _extra.columns = ["trade_date", "stock_code", _col]
                    df = df.merge(_extra, on=["trade_date", "stock_code"], how="left")
            return compute_factor(self.strategy_config, df)
        msg = "FactorSpec must have one of: expression, panel, strategy_config"
        raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.expression:
            d["expression"] = self.expression
        if self.strategy_config:
            d["strategy_config"] = self.strategy_config
        d["universe"] = self.universe
        d["direction"] = self.direction
        d["horizon"] = self.horizon
        if self.meta:
            d["meta"] = self.meta
        return d


# ═══════════════════════════════════════════════════════════════
# Gate 相关
# ═══════════════════════════════════════════════════════════════


@dataclass
class GateResult:
    """单个 Gate 的评估结果。"""
    gate_name: str
    passed: bool
    score: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


@dataclass
class GateContext:
    """Gate 运行时上下文，由 UnifiedEvaluator 构建并传入每个 Gate。"""
    factor_panel: Any  # pd.DataFrame
    close_data: Any   # pd.DataFrame
    returns_panel: dict[int, Any]  # {period: pd.DataFrame}
    universe: str
    config: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════
# 统一输出证书
# ═══════════════════════════════════════════════════════════════


@dataclass
class FactorCertificate:
    """因子评估统一输出证书。"""
    factor_name: str
    spec: FactorSpec

    # 状态
    status: str = "PENDING"       # PASS / WATCH / FAIL
    grade: str = ""               # A+ / A / A- / ... / D
    score: float = 0.0

    # 核心 IC / 分组分析（来自 QualityGate）
    quality_gate_result: Any = None   # QualityGateResult
    score_result: Any = None          # FactorScore

    # OOS 证书
    oos_certificate: Any = None       # OOSCertificate

    # 各 Gate 结果
    gates: dict[str, GateResult] = field(default_factory=dict)

    # 过拟合 / 对抗 / 稳健性
    overfitting_result: Any = None
    adversarial_result: Any = None
    anti_overfit_result: Any = None

    # 回测
    backtest_result: Any = None       # UnifiedBacktestResult

    # 报告
    report_path: str | None = None

    # 建议 / 警告
    recommendations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # 失败原因（status=FAIL 时）
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "factor_name": self.factor_name,
            "status": self.status,
            "grade": self.grade,
            "score": self.score,
            "spec": self.spec.to_dict(),
            "recommendations": self.recommendations,
            "warnings": self.warnings,
            "failure_reasons": self.failure_reasons,
        }
        if self.report_path:
            d["report_path"] = self.report_path
        # Gate 摘要
        d["gates"] = {
            name: {
                "passed": g.passed,
                "score": g.score,
                "warnings": g.warnings,
            }
            for name, g in self.gates.items()
        }
        return d

    def summary(self) -> dict[str, Any]:
        """简要摘要卡片。"""
        gate_summary = {
            name: "\u2705" if g.passed else "\u274c"
            for name, g in self.gates.items()
        }
        return {
            "factor": self.factor_name,
            "status": self.status,
            "grade": self.grade,
            "score": self.score,
            "gates": gate_summary,
            "n_warnings": len(self.warnings),
            "n_recommendations": len(self.recommendations),
        }


# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════


class UnifiedConfig(BaseModel):
    """UnifiedEvaluator 运行时配置。"""
    periods: tuple[int, ...] = (1, 5, 10, 20)
    do_backtest: bool = True
    report_dir: str | None = None
    export_json: bool = True
    export_html: bool = True

    # 各 Gate 开关
    enabled_gates: list[str] | None = None  # None = 全部启用

    # QualityGate 配置覆盖（评估参数单一真相源）
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    # OOS 配置覆盖
    oos_cfg: dict[str, Any] = Field(default_factory=dict)
    # 回测配置覆盖
    backtest_cfg: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _sync_periods(self) -> 'UnifiedConfig':
        """同步 periods 与 quality_gate.ic.return_horizons。

        - 若调用方显式传了 periods 但没传 quality_gate，把 periods 同步到 quality_gate。
        - 若调用方显式传了 quality_gate，以 quality_gate 为唯一真相源，覆盖 periods。
        - 两条路径都传时，quality_gate 优先。
        """
        had_explicit_periods = 'periods' in self.model_fields_set
        had_explicit_qg = 'quality_gate' in self.model_fields_set

        if had_explicit_periods and not had_explicit_qg:
            # 通过 periods 设置：同步到 quality_gate
            self.quality_gate.ic.return_horizons = tuple(self.periods)
        elif had_explicit_qg:
            # 通过 quality_gate 设置：以其为真相源
            qg_periods = tuple(self.quality_gate.ic.return_horizons)
            if self.periods != qg_periods:
                self.periods = qg_periods
        return self
