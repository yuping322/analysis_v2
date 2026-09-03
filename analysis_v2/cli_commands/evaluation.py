from __future__ import annotations

import argparse
import json
import logging
import pathlib
import tempfile

# Lazy imports (domain modules loaded on demand, not at module level)
# See individual _cmd_* functions for import
from dataclasses import asdict, dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd

# ── 评估输出证书类型 ─────────────────────────────────────
CertificateStatus = Literal["pass", "weak", "fail"]


@dataclass
class FactorEvaluationCertificate:
    factor_id: str
    factor_name: str
    status: CertificateStatus
    grade: str
    ic: dict[str, Any] = field(default_factory=dict)
    oos: dict[str, Any] = field(default_factory=dict)
    backtest: dict[str, Any] = field(default_factory=dict)
    cost_capacity: dict[str, Any] = field(default_factory=dict)
    robustness: dict[str, Any] = field(default_factory=dict)
    orthogonality: dict[str, Any] = field(default_factory=dict)
    pit_audit: dict[str, Any] = field(default_factory=dict)
    neutralized_ic: dict[str, Any] = field(default_factory=dict)
    qsearch_metrics: dict[str, Any] = field(default_factory=dict)
    final_score: float = 0.0
    failure_reasons: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_gate(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchEvaluationReport:
    certificates: list[FactorEvaluationCertificate]
    n_candidates: int
    n_pass: int
    n_weak: int
    n_fail: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_certificates(
        cls,
        certificates: list[FactorEvaluationCertificate],
        metadata: dict[str, Any] | None = None,
    ) -> BatchEvaluationReport:
        return cls(
            certificates=certificates,
            n_candidates=len(certificates),
            n_pass=sum(c.status == "pass" for c in certificates),
            n_weak=sum(c.status == "weak" for c in certificates),
            n_fail=sum(c.status == "fail" for c in certificates),
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["certificates"] = [c.to_dict() for c in self.certificates]
        return data


# ── CLI 入口 ──────────────────────────────────────────────────


logger = logging.getLogger(__name__)


def _cmd_evaluate_batch(args: argparse.Namespace) -> int:
    # Lazy imports to avoid module-level hang on heavy backtesting dependencies
    from analysis_v2.core.panel import build_factor_panel
    from analysis_v2.evaluation.protocol.package import (
        CertificatePackage,
        PackageIO,
    )
    from analysis_v2.evaluation.reporting.oos_certificate import OOSGateConfig
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.statistics.audit.eval_directory import EvalDirectory
    from analysis_v2.evaluation.statistics.candidate import FactorCandidate
    from analysis_v2.evaluation.unified_types import (
        FactorSpec,
        StrategyConfig,
        UnifiedConfig,
    )

    eval_dir = EvalDirectory(args.eval_root) if args.eval_root else None
    package_dir = pathlib.Path(args.package_dir) if args.package_dir else None

    batch_id = args.batch_id
    if not batch_id:
        if eval_dir:
            batch_id = eval_dir.pick_next_incoming()
            if not batch_id:
                logger.error("No incoming batches found")
                return 1
            package_dir = eval_dir.processing_path(batch_id)
        elif package_dir:
            pkg = PackageIO.read_candidate_package(package_dir)
            batch_id = pkg.manifest.batch_id
        else:
            logger.error("Provide --package-dir, --eval-root, or --batch-id")
            return 1

    try:
        if not package_dir:
            package_dir = (
                eval_dir.processing_path(batch_id)
                if eval_dir and eval_dir.has_batch(batch_id)
                else pathlib.Path(batch_id)
            )
        candidate_pkg = PackageIO.read_candidate_package(package_dir)
    except Exception:
        logger.exception("Failed to read candidate package from %s", package_dir)
        return 1

    logger.info(
        "Loaded candidate package: batch_id=%s, n_candidates=%d",
        candidate_pkg.manifest.batch_id,
        len(candidate_pkg.candidates),
    )

    try:
        evaluator = UnifiedEvaluator(
            config=UnifiedConfig(
                periods=(1, 5, 10, 20),
                do_backtest=False,
                # 精确策略回测（top_k/rebalance/成本）走 Step 4.5，通过
                # backtest_hooks.STRATEGY_RUNNER 委托 run_factor_strategy_backtest
                # （见 reporting/unified.py._run_strategy_backtest），不再由 CLI
                # 自己单独调用——这样它才会被 evaluate_batch() 的批量流程一起
                # record 进 report/ledger。
                do_strategy_bt=True,
                strategy_config=StrategyConfig(
                    top_k=args.top_k,
                    rebalance=args.rebalance,
                    direction="long",
                    commission=args.commission,
                    slippage=args.slippage,
                    stamp_tax=args.stamp_tax,
                ),
                # "oos" 现在留在 enabled_gates 里，走 UnifiedEvaluator 内置的
                # OOS walk-forward gate（cert.gates["oos"] / cert.oos_certificate），
                # 而不是 CLI 另起一次 generate_oos_certificate() —— 阈值通过
                # gate_configs["oos"] 覆盖，效果等价，但结果会正确参与
                # cert.status 的裁决（旧写法算出来的 OOS 结果只是摆在旁边，
                # 从不影响 unified_cert.status）。
                enabled_gates=[
                    "quality_gate",
                    "fdr",
                    "regime",
                    "calendar",
                    "dsr",
                    "pbo",
                    "oos",
                    # 前视/未来函数检测（blocking）——evaluate-batch 是正式候选
                    # 认证路径，一个有未来函数泄漏的候选不应该能拿到 PASS。
                    "lookahead",
                ],
                gate_configs={
                    "oos": {
                        "gate_config": OOSGateConfig(
                            min_oos_sharpe=args.min_oos_sharpe,
                        ),
                    },
                },
            ),
        )

        candidates = [FactorCandidate.from_dict(c) for c in candidate_pkg.candidates]
        close_data = _load_close_data(args)
        factors_data = _load_factors_data(args, candidate_pkg, candidates)

        # ── 构建候选规格，未评估的先出证书（数据缺失/因子面板构建失败） ──
        certificates: list[FactorEvaluationCertificate] = []
        evaluable: dict[int, FactorCandidate] = {}
        specs: list[FactorSpec] = []
        for cand in candidates:
            if cand.name not in factors_data:
                certificates.append(
                    FactorEvaluationCertificate(
                        factor_id=cand.factor_id,
                        factor_name=cand.name,
                        status="fail",
                        grade="F",
                        qsearch_metrics=cand.qsearch_metrics,
                        failure_reasons=[f"factor data not found: {cand.name}"],
                        metadata=cand.metadata,
                    )
                )
                continue
            try:
                factor_panel = build_factor_panel(factors_data, cand.name)
                factor_panel = factor_panel * cand.direction
                spec = FactorSpec(
                    name=cand.name,
                    panel=factor_panel,
                    horizon=int(cand.horizon or 1),
                )
                evaluable[id(spec)] = cand
                specs.append(spec)
            except Exception as exc:
                logger.warning(
                    "Failed to build factor panel for %s: %s", cand.name, exc
                )
                certificates.append(
                    FactorEvaluationCertificate(
                        factor_id=cand.factor_id,
                        factor_name=cand.name,
                        status="fail",
                        grade="F",
                        qsearch_metrics=cand.qsearch_metrics,
                        failure_reasons=[str(exc)],
                        metadata=cand.metadata,
                    )
                )

        # ── 一次性批量评估：只有这样 scope="batch" 的 fdr gate 才会真正执行
        # （它只在 evaluate_batch()/_apply_batch_gates() 里跑，逐个调用
        # evaluate() 永远不会触发它——这是此前 evaluate-batch 配置了 "fdr"
        # 却从未真正校正过的根因）。record=True：evaluate-batch 是正式候选评估
        # 路径，记账（此前只有 `submit` 记账，导致 DSR 的账本 N 系统性低估——
        # 见 eval-pipeline-coherence-design.md D3）。ledger/report 的写入被
        # UnifiedEvaluator 推迟到 fdr 改判之后，磁盘上不会再出现"FDR 判了 FAIL
        # 但报告文件仍写着 PASS"的不一致。 ──
        unified_certs = evaluator.evaluate_batch(specs, close_data=close_data, record=True)

        for unified_cert in unified_certs:
            cand = evaluable[id(unified_cert.spec)]
            try:
                cert = _build_evaluation_certificate(
                    cand, unified_cert, min_coverage=args.min_coverage
                )
                certificates.append(cert)
            except Exception as exc:
                logger.debug(
                    "Certificate conversion failed for %s: %s", cand.name, exc
                )
                certificates.append(
                    FactorEvaluationCertificate(
                        factor_id=cand.factor_id,
                        factor_name=cand.name,
                        status="fail",
                        grade="F",
                        qsearch_metrics=cand.qsearch_metrics,
                        failure_reasons=[str(exc)],
                        metadata=cand.metadata,
                    )
                )

        report = BatchEvaluationReport.from_certificates(certificates)
        cp = CertificatePackage(
            batch_id=candidate_pkg.manifest.batch_id,
            certificates=[c.to_dict() for c in certificates],
            batch_report={
                "n_candidates": report.n_candidates,
                "n_pass": report.n_pass,
                "n_weak": report.n_weak,
                "n_fail": report.n_fail,
                "pass_rate": round(report.n_pass / max(report.n_candidates, 1), 4),
            },
            manifest=candidate_pkg.manifest,
            metadata={"config": {"top_k": args.top_k, "rebalance": args.rebalance}},
        )

        if eval_dir:
            dst = eval_dir.completed_path(candidate_pkg.manifest.batch_id)
            PackageIO.write_certificate_package(cp, dst)
            eval_dir.complete_batch(candidate_pkg.manifest.batch_id)
            logger.info("Certificate package written to %s", dst)
        else:
            dst = pathlib.Path(args.output_dir or tempfile.mkdtemp(prefix="cert_"))
            PackageIO.write_certificate_package(cp, dst)
            logger.info("Certificate package written to %s", dst)

        print(
            json.dumps(
                {
                    "batch_id": candidate_pkg.manifest.batch_id,
                    "n_candidates": report.n_candidates,
                    "n_pass": report.n_pass,
                    "n_weak": report.n_weak,
                    "n_fail": report.n_fail,
                    "output_dir": str(dst),
                },
                indent=2,
            )
        )
        return 0
    except Exception as e:
        logger.exception("Batch evaluation failed")
        if eval_dir:
            eval_dir.fail_batch(batch_id, str(e))
        print(json.dumps({"error": str(e)}))
        return 1


def _cmd_preview(args: argparse.Namespace) -> int:
    from analysis_v2.evaluation.statistics.audit.eval_directory import EvalDirectory

    eval_dir = EvalDirectory(args.eval_root)
    batches = eval_dir.list_batches()
    if not batches:
        print("No batches found.")
        return 0
    print(f"{'Batch ID':<40} {'Status':<12} {'Source':<12} {'Created':<30}")
    print("-" * 94)
    for b in batches:
        print(f"{b.batch_id:<40} {b.status:<12} {b.source:<12} {b.created_at:<30}")
    return 0


def _load_close_data(args: argparse.Namespace) -> pd.DataFrame:
    if args.close_data_path:
        path = pathlib.Path(args.close_data_path)
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col=0, parse_dates=True)
    try:
        from analysis_v2.core.config import MARKET_DATA_DIR

        stock_dir = pathlib.Path(str(MARKET_DATA_DIR)) / "daily" / "stock_daily"
        if stock_dir.exists():
            files = sorted(stock_dir.glob("*.parquet"))[:100]
            if files:
                dfs = {}
                for f in files:
                    code = f.stem
                    df = pd.read_parquet(f)
                    if "close" in df.columns:
                        dfs[code] = df["close"]
                if dfs:
                    panel = pd.DataFrame(dfs)
                    panel.index = pd.to_datetime(panel.index)
                    return panel
    except ImportError:
        pass
    logger.warning("No close data found, generating synthetic data")
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2023-01-01", periods=504)
    cols = [f"s{i:03d}" for i in range(100)]
    data = 100 * (1 + rng.normal(scale=0.015, size=(len(idx), len(cols)))).cumprod(
        axis=0
    )
    return pd.DataFrame(data, index=idx, columns=cols)


def _load_factors_data(args: argparse.Namespace, pkg, candidates: list) -> dict:
    if pkg.factors_data:
        result: dict = {}
        for name, raw in pkg.factors_data.items():
            if (
                isinstance(raw, dict)
                and "index" in raw
                and "columns" in raw
                and "values" in raw
            ):
                idx = pd.to_datetime(raw["index"])
                cols = raw["columns"]
                data = np.array(raw["values"])
                result[name] = pd.DataFrame(data, index=idx, columns=cols)
            else:
                logger.warning("Skipping factor %s: unsupported format", name)
        return result
    logger.warning(
        "candidate package has no factors_data — generating synthetic (Gaussian "
        "noise) factor panels for %d candidate(s); resulting certificates are "
        "evaluated against fabricated data, not real factor values",
        len(candidates),
    )
    rng = np.random.default_rng(42)
    close = _load_close_data(args)
    result: dict = {}
    for c in candidates:
        name = (
            c.name
            if hasattr(c, "name")
            else c.get("name", c.get("factor_id", "factor"))
        )
        if name not in result:
            result[name] = pd.DataFrame(
                rng.normal(size=(len(close), len(close.columns))),
                index=close.index,
                columns=close.columns,
            )
    return result


def _clip_score(value: float, low: float, high: float) -> float:
    if not np.isfinite(value) or high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _grade(score: float) -> str:
    if score >= 85:
        return "A"
    if score >= 70:
        return "B"
    if score >= 55:
        return "C"
    return "D"


def _coverage_ratio(qg: Any) -> float:
    """`qg.capacity_analysis` 可以在 `qg` 非空时仍然是 None（见
    `evaluation/statistics/quality_gate.py` 的空面板分支），单独判空一次，
    别处直接叠 `qg.capacity_analysis.coverage_ratio if qg else 0.0` 在这种
    情况下会抛 AttributeError。"""
    if qg is None or getattr(qg, "capacity_analysis", None) is None:
        return 0.0
    return float(qg.capacity_analysis.coverage_ratio)


def _extra_failure_reasons(
    bt: Any,
    oos: Any,
    diagnostics: dict[str, Any],
    *,
    min_coverage: float,
    coverage: float,
) -> list[str]:
    """CLI 自己额外把关的几项（回撤/费后 Sharpe/持仓数/覆盖率）。

    quality_gate/fdr/regime/calendar/dsr/pbo/oos 这些 Gate 自己的失败原因
    不在这里重算——它们已经在 `unified_cert.failure_reasons` 里，见
    `_build_evaluation_certificate`。这个函数只补 UnifiedEvaluator 不知道、
    只有 CLI（因为它知道 strategy backtest 的成本/持仓细节）能判断的部分。
    """
    failures = []
    if coverage < min_coverage:
        failures.append(f"coverage {coverage:.1%} < {min_coverage:.0%}")
    if oos is not None and not oos.pass_gate:
        failures.extend(oos.failure_reasons)
    if bt.max_drawdown is not None and bt.max_drawdown < -0.5:
        failures.append(f"max drawdown {bt.max_drawdown:.1%}")
    if bt.sharpe_ratio is not None and bt.sharpe_ratio <= 0.0:
        failures.append(f"cost-adjusted Sharpe {bt.sharpe_ratio:.2f}")
    if diagnostics.get("avg_names", 0.0) < 10:
        failures.append("avg holdings < 10")
    return failures


def _recommendations(oos: Any, diagnostics: dict[str, Any]) -> list[str]:
    recommendations = []
    if oos is not None and oos.oos_data_insufficient:
        recommendations.append("extend evaluation history before production use")
    if diagnostics.get("avg_turnover", 0.0) > 1.0:
        recommendations.append("turnover high; test lower rebalance frequency")
    return recommendations


def _final_score(
    unified_cert: Any, bt: Any, oos: Any, diagnostics: dict[str, Any]
) -> float:
    """evaluate-batch 专属的候选排序分——不是第五份 FactorScorer 的重复实现，
    是唯一同时看得到 OOS walk-forward 结果和精确策略回测（top_k/rebalance/
    成本）诊断的评分点，FactorScorer 拿不到这两项输入。`unified_cert.status`
    仍然是裁决的准绳（见 `_build_evaluation_certificate`：这个 score 只用来
    在 PASS 内部排序/定档，不能让 gate 已经判定的 FAIL/WEAK 翻盘）。"""
    qg = unified_cert.quality_gate_result
    ic_score = _clip_score(abs(qg.ic_analysis.ic_ir if qg else 0.0), 0.0, 1.0)
    oos_sharpe = oos.oos_sharpe if oos is not None else 0.0
    oos_score = _clip_score(oos_sharpe, 0.0, 1.5)
    dd_score = _clip_score(1.0 + (bt.max_drawdown or 0.0), 0.5, 1.0)
    direction_consistency = oos.direction_consistency if oos is not None else 0.0
    consistency_score = _clip_score(direction_consistency, 0.5, 1.0)
    coverage_score = _clip_score(_coverage_ratio(qg), 0.0, 1.0)
    turnover = diagnostics.get("avg_turnover", 0.0)
    turnover_score = _clip_score(1.0 - min(turnover, 1.0), 0.0, 1.0)
    return float(
        100.0
        * (
            0.25 * ic_score
            + 0.25 * oos_score
            + 0.15 * dd_score
            + 0.15 * consistency_score
            + 0.1 * coverage_score
            + 0.1 * turnover_score
        )
    )


_EMPTY_BACKTEST_RESULT = SimpleNamespace(
    total_return=0.0,
    annual_return=0.0,
    sharpe_ratio=0.0,
    max_drawdown=0.0,
    win_rate=0.0,
    trades=0,
)


def _build_evaluation_certificate(
    candidate: FactorCandidate,  # noqa: F821
    unified_cert: Any,
    *,
    min_coverage: float = 0.3,
) -> FactorEvaluationCertificate:
    """把 UnifiedEvaluator 的 `FactorCertificate` 转成 CLI 的
    `FactorEvaluationCertificate`——只做字段格式转换，不重新判定。

    `unified_cert.status`/`.gates`/`.failure_reasons` 已经由
    `UnifiedEvaluator._consolidate()` 汇总了每一个 enabled_gates 里的 Gate
    （quality_gate/fdr/regime/calendar/dsr/pbo/oos），这里直接继承，不再像
    旧版本那样只读 `quality_gate_result` 单独重算一遍——那样等于把 fdr/dsr/
    pbo/oos 的裁决全部丢弃，即使它们确实跑过。
    """
    qg = unified_cert.quality_gate_result
    strategy_bt = unified_cert.strategy_backtest
    oos = unified_cert.oos_certificate
    bt = strategy_bt.result if strategy_bt is not None else _EMPTY_BACKTEST_RESULT
    diagnostics = strategy_bt.diagnostics if strategy_bt is not None else {}
    coverage = _coverage_ratio(qg)

    extra_failures = _extra_failure_reasons(
        bt, oos, diagnostics, min_coverage=min_coverage, coverage=coverage
    )
    # unified_cert.failure_reasons 已经包含每个 blocking/weak gate 的
    # "Gate[xxx]: STATUS score=..." 条目；CLI 只追加它独有的判定项。
    failure_reasons = list(unified_cert.failure_reasons) + extra_failures
    recommendations = list(unified_cert.recommendations) + _recommendations(
        oos, diagnostics
    )
    score = _final_score(unified_cert, bt, oos, diagnostics)

    # status 以 unified_cert.status（Gate 裁决）为准，CLI 的 extra_failures
    # 和 score>=70 门槛只能让它变差，不能让一个已经被 Gate 判 FAIL/WEAK 的
    # 因子在这里被判回 pass。
    if unified_cert.status == "FAIL" or extra_failures:
        status = "fail"
    elif unified_cert.status == "WEAK":
        status = "weak"
    elif score >= 70 and (oos is None or oos.pass_gate):
        status = "pass"
    else:
        status = "weak"
    grade = _grade(score) if status != "fail" else "F"

    ic_data: dict[str, Any] = {}
    if qg:
        ic = qg.ic_analysis
        grp = qg.group_analysis
        ic_data = {
            "ic_mean": ic.ic_mean,
            "ic_ir": ic.ic_ir,
            "ic_positive_ratio": ic.ic_positive_ratio,
            "ic_decay": ic.ic_decay,
            "ic_half_life": ic.ic_half_life,
            "spread_return": grp.spread_return,
            "annualized_spread": grp.annualized_spread,
            "monotonicity": grp.monotonicity,
            "quality_status": qg.status,
        }

    return FactorEvaluationCertificate(
        factor_id=candidate.factor_id,
        factor_name=candidate.name,
        status=status,
        grade=grade,
        ic=ic_data,
        oos=oos.to_dict() if oos is not None else {},
        backtest={
            "total_return": bt.total_return,
            "annual_return": bt.annual_return,
            "sharpe_ratio": bt.sharpe_ratio,
            "max_drawdown": bt.max_drawdown,
            "win_rate": bt.win_rate,
            "trades": bt.trades,
        },
        cost_capacity={"coverage_ratio": coverage},
        qsearch_metrics=candidate.qsearch_metrics,
        final_score=score,
        failure_reasons=failure_reasons,
        recommendations=recommendations,
        metadata=candidate.metadata
        | {
            "source": candidate.source,
            "expr": candidate.expr,
            "universe": candidate.universe,
            "horizon": candidate.horizon,
        },
    )


# ══════════════════════════════════════════════════════════════════
# eval submit — 正式提交
# ══════════════════════════════════════════════════════════════════


def _cmd_submit(args: argparse.Namespace) -> int:
    """正式提交因子评估——跑 UnifiedEvaluator + 写账本 + 出证书。

    账本写入现在由 UnifiedEvaluator.evaluate(record=True) 内部完成（唯一记账口，
    见 reporting/unified.py._record_to_ledger），CLI 不再自己调 Ledger.append，
    避免出现"只有这条 CLI 路径记账"的旧问题。
    """
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    spec = FactorSpec(
        name=args.factor,
        universe=args.pool,
        expression=args.factor,  # 按因子名传递给表达式引擎
        start=getattr(args, "start", None) or None,
        end=getattr(args, "end", None) or None,
    )
    config = UnifiedConfig.from_protocol()
    evaluator = UnifiedEvaluator(config=config)
    cert = evaluator.evaluate(spec, record=True)

    cert_status = getattr(cert, "status", "FAIL")
    cert_score = getattr(cert, "score", None)
    cert_hash = (cert.ledger_hash or "")[:12]

    if getattr(args, "json", None):
        import json as _json

        out = {
            "factor": args.factor,
            "cert": cert_status,
            "score": cert_score,
            "ledger_hash": cert_hash,
        }
        print(_json.dumps(out, ensure_ascii=False))
    else:
        print(f"Factor: {args.factor}")
        print(f"Status: {cert_status}")
        print(f"Score:  {cert_score}")
        print(f"Ledger: {cert_hash}")
    return 0


# ══════════════════════════════════════════════════════════════════
# eval ledger — 查账本
# ══════════════════════════════════════════════════════════════════


def _cmd_ledger(args: argparse.Namespace) -> int:
    """查看评估账本。"""
    from analysis_v2.evaluation.statistics.audit.ledger import Ledger

    ledger = Ledger()

    if getattr(args, "verify", None):
        ok = ledger.verify_chain()
        print(f"Chain verification: {'PASS' if ok else 'FAIL'}")
        print(f"Total entries: {ledger.count()}")
        return 0 if ok else 1

    factor = getattr(args, "factor", None)
    n = getattr(args, "tail", 10)

    if factor:
        entries = ledger.entries_by_factor(factor)
        print(f"Ledger entries for factor '{factor}': {len(entries)}")
        for e in entries[-n:]:
            print(
                f"  {e['timestamp'][:19]} | {e['cert']:5s} | hash={e['content_hash'][:12]}..."
            )
    else:
        entries = ledger.tail(n)
        print(f"Ledger (last {len(entries)} of {ledger.count()}):")
        for e in reversed(entries):
            print(
                f"  {e['timestamp'][:19]} | {e['factor']:20s} | {e['cert']:5s} | {e['content_hash'][:12]}..."
            )
    return 0


# ══════════════════════════════════════════════════════════════════
# eval baseline — 跑 BASELINE-1
# ══════════════════════════════════════════════════════════════════


def _cmd_baseline(args: argparse.Namespace) -> int:
    """运行 BASELINE-1 端到端评估，输出报告。"""
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    print("Running BASELINE-1: low_vol + quality + ind_mom (equal-weight rank sum)")
    print("Universe: ZZ800 (PIT) | Neutralize: [log_market_cap, sw_industry_l1]")
    print("Rebalance: monthly | Portfolio: Top 50 equal-weight long-only")
    print("Benchmark: 中证800全收益 | Cost: v1 protocol")
    print()

    # 构建三个因子规格
    baseline_spec = FactorSpec(
        name="BASELINE-1",
        universe="ZZ800",
        expression="rank_sum(-rank(volatility_60), rank(roe_ttm) + rank(-ACCA), rank(industry_momentum_3m))",
    )
    config = UnifiedConfig.from_protocol()
    evaluator = UnifiedEvaluator(config=config)
    cert = evaluator.evaluate(baseline_spec, record=True)

    # 展示 BASELINE-1 四数
    print()
    print(f"BASELINE-1 Certificate: {getattr(cert, 'status', '?')}")
    print(f"  Annualized Excess: {getattr(cert, 'annualized_excess', 'N/A'):>8s}")
    print(f"  IR:                {getattr(cert, 'ir', 'N/A'):>8s}")
    print(f"  Max Drawdown:      {getattr(cert, 'max_drawdown', 'N/A'):>8s}")
    print(f"  Turnover:          {getattr(cert, 'turnover', 'N/A'):>8s}")
    return 0


# ══════════════════════════════════════════════════════════════════
# eval scan — 快速粗筛（不写账本）
# ══════════════════════════════════════════════════════════════════


def _cmd_scan(args: argparse.Namespace) -> int:
    """快速粗筛因子——从缓存加载面板评估，不写账本，结果不具证据效力。"""
    import logging
    from pathlib import Path

    from analysis_v2.core.config import CACHE_DIR as _CACHE_DIR
    from analysis_v2.evaluation.pipeline.loader import DataLoader
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    logger = logging.getLogger(__name__)
    factor_name = args.factor

    # Load factor panel from cache via DataLoader
    factor_dir = Path(_CACHE_DIR) / "factors"
    market_dir = Path(_CACHE_DIR) / "market_data" / "daily" / "stock_daily"
    loader = DataLoader(factor_dir, market_dir)
    panels = loader.load_factor_panels([factor_name])

    if factor_name not in panels:
        logger.warning(
            "Factor '%s' not found in cache. Run 'analysis-v2 factor pool' first.",
            factor_name,
        )
        print(f"[SCAN] Factor: {factor_name}")
        print("[SCAN] Status: NOT_FOUND (not in cache)")
        return 0

    factor_panel = panels[factor_name]
    spec = FactorSpec(name=factor_name, panel=factor_panel, universe=args.pool)

    config = UnifiedConfig.from_protocol()
    evaluator = UnifiedEvaluator(config=config)
    cert = evaluator.evaluate(spec, record=False)  # scan 不具证据效力，不写账本

    cert_status = getattr(cert, "status", "FAIL")

    if getattr(args, "json", None):
        import json as _json

        out = {
            "factor": factor_name,
            "cert": cert_status,
            "scan": True,
            "disclaimer": "scan only, no evidentiary weight",
        }
        print(_json.dumps(out, ensure_ascii=False))
    else:
        print(f"[SCAN] Factor: {factor_name}")
        print(f"[SCAN] Status: {cert_status}")
        print("[SCAN] ⚠ 结果不具证据效力（scan mode，未写账本）")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("evaluation", help="因子评估认证：批量评估、证书管理")
    sub = p.add_subparsers(dest="action", required=True)

    eb = sub.add_parser("evaluate-batch", help="批量评估候选因子并生成证书")
    eb.add_argument(
        "--batch-id", type=str, default="", help="批次ID（默认从candidate package读取）"
    )
    eb.add_argument(
        "--package-dir", type=str, default="", help="candidate package目录路径"
    )
    eb.add_argument("--eval-root", type=str, default="", help="共享评估目录根路径")
    eb.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="证书输出目录（不指定则使用eval-root）",
    )
    eb.add_argument(
        "--close-data-path",
        type=str,
        default="",
        help="close价格数据路径（parquet/csv）",
    )
    eb.add_argument("--top-k", type=int, default=30, help="topK持仓数")
    eb.add_argument(
        "--rebalance",
        type=str,
        default="weekly",
        choices=["daily", "weekly", "monthly"],
    )
    eb.add_argument("--commission", type=float, default=0.0003)
    eb.add_argument("--slippage", type=float, default=0.0005)
    eb.add_argument("--stamp-tax", type=float, default=0.001)
    eb.add_argument("--min-oos-sharpe", type=float, default=0.3)
    eb.add_argument("--min-coverage", type=float, default=0.3)
    eb.set_defaults(handler=_cmd_evaluate_batch)

    pl = sub.add_parser("list", help="查看评估目录中所有批次状态")
    pl.add_argument("--eval-root", type=str, default=".", help="共享评估目录根路径")
    pl.set_defaults(handler=_cmd_preview)
    # ── eval submit — 正式提交因子评估 ──────────────────────────
    es = sub.add_parser("submit", help="正式提交因子评估（写账本+出证书）")
    es.add_argument("--factor", "-f", type=str, required=True, help="因子名")
    es.add_argument("--pool", type=str, default="ZZ800", help="股票池")
    es.add_argument("--start", type=str, default="2015-01-01", help="起始日期")
    es.add_argument("--end", type=str, default=None, help="终止日期")
    es.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    es.set_defaults(handler=_cmd_submit)

    # ── eval ledger — 查账本 ─────────────────────────────────
    el = sub.add_parser("ledger", help="查看评估账本")
    el.add_argument("--tail", type=int, default=10, help="显示最后 N 条")
    el.add_argument("--factor", type=str, default=None, help="按因子过滤")
    el.add_argument("--verify", action="store_true", help="验证哈希链完整性")
    el.set_defaults(handler=_cmd_ledger)

    # ── eval baseline — 跑基线 ───────────────────────────────
    eb = sub.add_parser("baseline", help="运行 BASELINE-1 端到端评估")
    eb.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    eb.set_defaults(handler=_cmd_baseline)

    # ── eval scan — 粗筛（不写账本）──────────────────────────
    esc = sub.add_parser("scan", help="快速粗筛（不写账本，结果不具证据效力）")
    esc.add_argument("--factor", "-f", type=str, required=True, help="因子名")
    esc.add_argument("--pool", type=str, default="ZZ800", help="股票池")
    esc.add_argument("--start", type=str, default="2015-01-01", help="起始日期")
    esc.add_argument("--end", type=str, default=None, help="终止日期")
    esc.add_argument("--json", action="store_true", help="输出 JSON 到 stdout")
    esc.set_defaults(handler=_cmd_scan)

    # ── eval comprehensive — 全面因子评估 ─────────────────────
    ec = sub.add_parser(
        "comprehensive",
        help="全面因子评估（IC/分组收益/IC衰减），替代 comprehensive_factor_eval_v1..v7",
    )
    ec.add_argument("--factor", "-f", type=str, required=True, help="因子名")
    ec.add_argument("--start", type=str, required=True, help="起始日期 YYYY-MM-DD")
    ec.add_argument("--end", type=str, required=True, help="终止日期 YYYY-MM-DD")
    ec.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["ic", "group", "decay", "all"],
        help="评估模式（默认 all）",
    )
    ec.add_argument("--n-groups", type=int, default=5, help="分组收益组数（默认 5）")
    ec.add_argument(
        "--max-lag", type=int, default=20, help="IC 衰减最大 lag（默认 20）"
    )
    ec.add_argument(
        "--output", type=str, default="", help="输出目录（默认 TEMP_EVALUATION_DIR）"
    )
    ec.set_defaults(handler=_cmd_comprehensive)


def _cmd_comprehensive(args: argparse.Namespace) -> int:
    """全面因子评估——IC / 分组收益 / IC 衰减。

    替代 comprehensive_factor_eval_v1..v7 + framework_evaluate_v2..v6。
    输出 data_cache/temp/evaluation/eval_comprehensive_<run_id>/ 下标准三件套。
    """
    import subprocess as _sp
    from datetime import timezone as _tz

    from analysis_v2.core.config import TEMP_EVALUATION_DIR as _EVAL_DIR
    from analysis_v2.core.run_context import (
        get_run_context,
        has_run_context,
        init_run_context,
    )

    if not has_run_context():
        init_run_context(domain="eval", command="comprehensive")
    ctx = get_run_context()
    output_dir = pathlib.Path(args.output) if args.output else ctx.output_dir(_EVAL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    sentinel = output_dir / ".started"
    sentinel.touch()
    try:
        now = datetime.now(_tz.utc)

        _load_and_run_comprehensive(args, output_dir, now)

        git_sha: str = ""
        try:
            git_sha = _sp.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=_sp.DEVNULL, text=True
            ).strip()
        except Exception:
            git_sha = "unknown"

        with (output_dir / "manifest.json").open("w") as f:
            manifest = {
                "command": "eval comprehensive",
                "args": {
                    "factor": args.factor,
                    "start": args.start,
                    "end": args.end,
                    "mode": args.mode,
                    "n_groups": args.n_groups,
                    "max_lag": args.max_lag,
                },
                "exit_code": 0,
                "run_id": ctx.run_id,
                "time": now.isoformat(),
                "git_sha": git_sha,
            }
            json.dump(manifest, f, indent=2)

        sentinel.unlink(missing_ok=True)
        print(
            json.dumps(
                {"output_dir": str(output_dir), "status": "ok", "mode": args.mode}
            )
        )
        return 0
    except BaseException:
        try:
            if not any(output_dir.iterdir()):
                output_dir.rmdir()
            else:
                sentinel.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_and_run_comprehensive(
    args: argparse.Namespace,
    output_dir: pathlib.Path,
    now: datetime,
) -> None:
    from analysis_v2.core import FactorCache
    from analysis_v2.evaluation.statistics.facade import FactorEval

    cache = FactorCache()
    ohlcv = cache.load_market_panel(args.start, args.end)
    close = ohlcv["close"]
    returns = close.pct_change().iloc[1:]

    factor_panel = cache.get(args.factor, args.start, args.end)
    if factor_panel is None or factor_panel.empty:
        print(json.dumps({"error": f"Factor '{args.factor}' not found in cache"}))
        return

    common_dates = factor_panel.index.intersection(returns.index)
    common_symbols = factor_panel.columns.intersection(returns.columns)
    factor_panel = factor_panel.loc[common_dates, common_symbols]
    returns = returns.loc[common_dates, common_symbols]

    evaluator = FactorEval()
    result: dict[str, Any] = {}
    mode = args.mode

    if mode in ("ic", "all"):
        ic_series = evaluator.ic(factor_panel, returns)
        summary = evaluator.ic_summary(ic_series)
        result["ic"] = summary

    if mode in ("group", "all"):
        grp = FactorEval.group_returns(factor_panel, returns, n_groups=args.n_groups)
        if not grp.empty:
            result["group_returns"] = grp.to_dict(orient="records")

    if mode in ("decay", "all"):
        decay = evaluator.ic_decay(factor_panel, close, max_lag=args.max_lag)
        if not decay.empty:
            result["ic_decay"] = decay.to_dict(orient="index")

    with (output_dir / "result.json").open("w") as f:
        json.dump(result, f, indent=2, default=str)

    _write_comprehensive_report(output_dir, args, result, now)


def _write_comprehensive_report(
    output_dir: pathlib.Path,
    args: argparse.Namespace,
    result: dict[str, Any],
    now: datetime,
) -> None:
    lines: list[str] = [
        f"# 全面因子评估: {args.factor}",
        "",
        f"- **时间区间**: {args.start} → {args.end}",
        f"- **评估模式**: {args.mode}",
        f"- **运行 ID**: `{args.run_id if hasattr(args, 'run_id') else ''}`",
        "",
    ]

    if "ic" in result:
        ic = result["ic"]
        lines += [
            "## IC 评估",
            "",
            "| 指标 | 值 |",
            "|---|---|",
            f"| Mean IC | {ic['mean_ic']:.6f} |",
            f"| Std IC | {ic['std_ic']:.6f} |",
            f"| IR | {ic['ir']:.4f} |",
            f"| t-stat | {ic['t_stat']:.4f} |",
            f"| p-value | {ic['p_value']:.6f} |",
            f"| Positive % | {ic['pos_pct']:.2%} |",
            f"| N Days | {ic['n_days']} |",
            "",
        ]

    if "group_returns" in result:
        grp = result["group_returns"]
        monotonic = "yes" if any(g.get("monotonicity", False) for g in grp) else "no"
        lines += [
            "## 分组收益",
            "",
            "| Group | Mean | Std | Sharpe | N Dates | Cum Return |",
            "|---|---|---|---|---|---|",
        ]
        for g in grp:
            lines.append(
                f"| {g['group']} | {g['mean']:.6f} | {g['std']:.6f} "
                f"| {g['sharpe']:.4f} | {g['n_dates']} | {g['cum_return']:.4%} |"
            )
        lines += ["", f"**单调性**: {monotonic}", ""]

    if "ic_decay" in result:
        dd = result["ic_decay"]
        lines += [
            "## IC 衰减",
            "",
            "| Lag | IC Mean | IC Std | Pos % | N Days |",
            "|---|---|---|---|---|",
        ]
        for lag, d in dd.items():
            lines.append(
                f"| {lag} | {d['ic_mean']:.6f} | {d['ic_std']:.6f} "
                f"| {d['ic_pos_pct']:.2%} | {d['n_days']} |"
            )
        lines += [""]

    lines += [
        "---",
        f"_Generated: {now.isoformat()}_",
    ]

    with (output_dir / "report.md").open("w") as f:
        f.write("\n".join(lines) + "\n")
