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
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from analysis_v2.core.eval_config import QualityGateConfig

# ═══════════════════════════════════════════════════════════════
# 统一输入
# ═══════════════════════════════════════════════════════════════


@dataclass
class FactorSpec:
    """因子的统一输入描述。

    两种形态（二选一）:
    1. expression: 因子表达式字符串, 如 "rank(ts_corr(close, volume, 20))"
    2. panel: 预计算好的因子值 (date × symbol)

    2026-08-15 去掉了第三种 `strategy_config`（策略模板参数字典）：
    它的 resolve 分支要调 `factor_batch.batch_engine.compute_factor`，
    而 factor_batch 在 Layer 2、evaluation 在 Layer 1——契约对象自己
    向上够计算，tach 判违规。核实后确认这条路是死的：全仓没有任何一处
    用 `strategy_config=` 构造 FactorSpec，protocol 的 yaml 里也没有这个键，
    没有测试覆盖。与其为一条没人走的路搭注入脚手架，不如删掉。
    """

    name: str
    expression: str | None = None
    panel: Any | None = None  # pd.DataFrame, lazy import
    universe: str = "csi500"
    direction: int = 1
    horizon: int = 1
    start: str | None = None  # 数据起始日期，None 时默认近 3 个月
    end: str | None = None  # 数据结束日期，None 时默认昨天
    meta: dict[str, Any] = field(default_factory=dict)

    def resolve(self) -> Any:
        """将 spec 解析为 factor_data (pd.DataFrame, date×symbol)。"""
        from datetime import date, timedelta

        import pandas as pd

        # 默认日期范围：近 3 个月
        _end = self.end or date.today().isoformat()
        _start = self.start or (date.today() - timedelta(days=92)).isoformat()

        if self.panel is not None:
            return self.panel
        if self.expression is not None:
            from analysis_v2.core import FactorCache
            from analysis_v2.factors.base import FactorRegistry

            # 优先从 FactorCache 加载已注册因子
            if FactorRegistry.get_meta(self.expression) is not None:
                cache = FactorCache()
                panel = cache.get(self.expression, _start, _end)
                if panel is not None and not panel.empty:
                    return panel
                # 因子已注册但缓存无数据 → 报错，引导用户补算
                msg = (
                    f"因子 '{self.expression}' 已注册但缓存中无数据 "
                    f"({_start} ~ {_end})。"
                    f"请先运行: analysis-v2 factor compute --name {self.expression}"
                )
                raise ValueError(msg)

            # 未注册 → 作为表达式求值
            cache = FactorCache()
            from analysis_v2.factors.expression.evaluator import evaluate_expression

            ohlcv = cache.load_market_panel(_start, _end)
            if not ohlcv:
                msg_0 = (
                    "FactorCache.load_market_panel() returned empty data. "
                    "This usually means cache is not available. "
                    "Run `analysis-v2 data sync daily` to populate."
                )
                raise ValueError(
                    msg_0
                )
            df = ohlcv[
                "close"
            ].copy()  # placeholder; expression engine reads from multi-col df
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
            if (
                "market_cap" not in df.columns
                and "close" in df.columns
                and "outstanding_share" in df.columns
            ):
                df["market_cap"] = df["close"] * df["outstanding_share"]
            result = evaluate_expression(self.expression, df)
            # Convert Series (flat index) to DataFrame panel (date * symbol)
            if (
                isinstance(result, pd.Series)
                and "trade_date" in df.columns
                and "stock_code" in df.columns
            ):
                result = result.copy()
                result.index = pd.MultiIndex.from_arrays(
                    [df["trade_date"], df["stock_code"]], names=["date", "symbol"]
                )
                result = result.unstack("symbol")
            return result
        msg = "FactorSpec must have one of: expression, panel"
        raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.expression:
            d["expression"] = self.expression
        d["universe"] = self.universe
        d["direction"] = self.direction
        d["horizon"] = self.horizon
        if self.meta:
            d["meta"] = self.meta
        return d


# ═══════════════════════════════════════════════════════════════
# Gate 相关
# ═══════════════════════════════════════════════════════════════


#: Gate 的最终判定态。PASSED/SKIPPED 不影响裁决；WARNED 总是产生 WEAK 级别的
#: 影响；FAILED/ERROR 的影响取决于 Gate.severity（blocking → FAIL，advisory → WEAK）。
GateStatus = str  # "PASSED" | "WARNED" | "FAILED" | "SKIPPED" | "ERROR"

#: Gate 的阻塞级别。blocking 的 FAILED/ERROR 会让证书 FAIL；advisory 的只降到 WEAK。
GateSeverity = str  # "blocking" | "advisory"


@dataclass
class GateResult:
    """单个 Gate 的评估结果。

    status/severity 是裁决的唯一依据（见 UnifiedEvaluator._consolidate）。
    status 为空时按 passed 自动推导，兼容只传 passed 的旧调用方式。
    severity 为空时由 UnifiedEvaluator 从 Gate 类的 `severity` 属性回填。
    payload 承载 Gate 内部产出的原始领域对象（QualityGateResult / OOSCertificate 等），
    供 UnifiedEvaluator 在证书回填阶段读取，取代此前 ctx.cache 的魔法字符串键。
    """

    gate_name: str
    passed: bool
    score: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    status: GateStatus = ""
    severity: GateSeverity = ""
    payload: Any = None

    def __post_init__(self) -> None:
        if not self.status:
            self.status = "PASSED" if self.passed else "FAILED"


@dataclass
class GateContext:
    """Gate 运行时上下文，由 UnifiedEvaluator 构建并传入每个 Gate。"""

    factor_panel: Any  # pd.DataFrame
    close_data: Any  # pd.DataFrame
    returns_panel: dict[int, Any]  # {period: pd.DataFrame}
    universe: str
    factor_name: str = ""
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

    # 状态（与 protocol/v1.yaml 的 certificate.levels 一致）
    status: str = "PENDING"  # PASS / WEAK / FAIL
    grade: str = ""  # A+ / A / A- / ... / D
    score: float = 0.0

    # 账本回执（record=True 时由 UnifiedEvaluator.evaluate 写入）
    ledger_hash: str | None = None

    # True 表示 record=True 但 ledger.append() 失败——这次评估没有真正计入
    # 账本，DSR 后续读到的 n_trials 会悄悄偏少一次。旧版本只把这个失败记
    # 一行 warning 日志，证书本身看起来和正常记账的证书没有区别；现在这个
    # 字段让报告/dashboard 能看见"这次的审计轨迹是不完整的"。
    audit_degraded: bool = False

    # 核心 IC / 分组分析（来自 QualityGate）
    quality_gate_result: Any = None  # QualityGateResult
    score_result: Any = None  # FactorScore

    # OOS 证书
    oos_certificate: Any = None  # OOSCertificate

    # 各 Gate 结果
    gates: dict[str, GateResult] = field(default_factory=dict)

    # 过拟合 / 对抗 / 稳健性
    overfitting_result: Any = None
    adversarial_result: Any = None
    anti_overfit_result: Any = None

    # 回测（简化 quantile 路径，见 UnifiedEvaluator._run_backtest）
    backtest_result: Any = None  # UnifiedBacktestResult

    # 策略回测（top_k/rebalance/成本精确路径，见 UnifiedEvaluator._run_strategy_backtest；
    # 仅 config.do_strategy_bt=True 时填充）
    strategy_backtest: Any = None  # FactorStrategyBacktest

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
        """简要摘要卡片（返回 dict；调用方常在其上追加字段后直接落盘 JSON，
        见 fast_batch_evaluator.py）。"""
        gates = {
            name: ("\u2705" if g.passed else "\u274c") for name, g in self.gates.items()
        }
        return {
            "factor": self.factor_name,
            "status": self.status,
            "grade": self.grade,
            "score": self.score,
            "gates": gates,
            "n_warnings": len(self.warnings),
            "n_recommendations": len(self.recommendations),
        }


# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════


#: 协议 window.walk_forward 用"月"表述训练/测试/embargo 窗口；
#: Gate 层运行在交易日粒度，这里用整数月-日换算做唯一的转换点。
_TRADING_DAYS_PER_MONTH = 21

#: protocol fdr.method → FDRController correction_method 的映射。
_FDR_METHOD_MAP = {
    "BH": "benjamini_hochberg",
    "BHY": "benjamini_yekutieli",
    "bonferroni": "bonferroni",
    "holm": "holm",
}


class StrategyConfig(BaseModel):
    """精确策略回测配置——与 backtesting/factor_strategy.FactorStrategyConfig 同语义。

    走 UnifiedEvaluator._run_strategy_backtest（通过 backtest_hooks.STRATEGY_RUNNER
    注入，不直接 import backtesting——evaluation 在 Layer 1、backtesting 在
    Layer 2，见 core/backtest_hooks.py）。区别于 do_backtest 走的简化 quantile
    路径（UnifiedEvaluator._run_backtest）。
    """

    top_k: int = 30
    rebalance: Literal["daily", "weekly", "monthly"] = "weekly"
    direction: Literal["long", "short", "long_short"] = "long"
    commission: float = 0.0003
    slippage: float = 0.001
    stamp_tax: float = 0.001


class UnifiedConfig(BaseModel):
    """UnifiedEvaluator 运行时配置。"""

    periods: tuple[int, ...] = (1, 5, 10, 20)
    do_backtest: bool = True
    do_strategy_bt: bool = False
    strategy_config: StrategyConfig | None = None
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
    # 按 gate 名的构造参数覆盖（由 from_protocol 填充，供 GateRegistry.instantiate_all 使用）
    gate_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # 账本路径覆盖（测试/隔离场景用；None = Ledger 默认路径）
    ledger_path: str | None = None
    # 来源协议版本（None = 未从协议构造）
    protocol_version: str | None = None

    @classmethod
    def from_protocol(cls, version: str = "v1", **overrides: Any) -> UnifiedConfig:
        """从冻结的 EvalProtocol（protocol/<version>.yaml）构造运行时配置。

        这是 Gate 阈值的唯一来源：train/test/embargo 窗口、DSR 阈值、FDR alpha/method、
        中性化 IC 因子与阈值、成本模型，均从协议文件解析，不在各 Gate 里手写默认值。
        """
        from analysis_v2.evaluation.protocol import load_protocol

        proto = load_protocol(version)
        wf = proto["window"]["walk_forward"]
        st = proto["statistical_tests"]

        gate_configs: dict[str, dict[str, Any]] = {
            "oos": {
                "train_days": int(wf["train_months"]) * _TRADING_DAYS_PER_MONTH,
                "test_days": int(wf["test_months"]) * _TRADING_DAYS_PER_MONTH,
                "embargo_days": int(wf["embargo_months"]) * _TRADING_DAYS_PER_MONTH,
            },
            "dsr": {
                "threshold": float(st["overfitting"]["dsr_threshold"]),
            },
            "fdr": {
                "alpha": float(st["fdr"]["max_q"]),
                "correction_method": _FDR_METHOD_MAP.get(
                    st["fdr"]["method"], "benjamini_yekutieli"
                ),
            },
            "neutralized_ic": {
                "min_ic": float(st["neutralized_ic"]["min_ic"]),
                "factors": list(st["neutralized_ic"]["factors"]),
            },
            "cost": dict(proto["cost"]),
        }
        merged = {**gate_configs, **overrides.pop("gate_configs", {})}
        return cls(gate_configs=merged, protocol_version=version, **overrides)

    @model_validator(mode="after")
    def _sync_periods(self) -> UnifiedConfig:
        """同步 periods 与 quality_gate.ic.return_horizons。

        - 若调用方显式传了 periods 但没传 quality_gate，把 periods 同步到 quality_gate。
        - 若调用方显式传了 quality_gate，以 quality_gate 为唯一真相源，覆盖 periods。
        - 两条路径都传时，quality_gate 优先。
        """
        had_explicit_periods = "periods" in self.model_fields_set
        had_explicit_qg = "quality_gate" in self.model_fields_set

        if had_explicit_periods and not had_explicit_qg:
            # 通过 periods 设置：同步到 quality_gate
            self.quality_gate.ic.return_horizons = tuple(self.periods)
        elif had_explicit_qg:
            # 通过 quality_gate 设置：以其为真相源
            qg_periods = tuple(self.quality_gate.ic.return_horizons)
            if self.periods != qg_periods:
                self.periods = qg_periods
        return self
