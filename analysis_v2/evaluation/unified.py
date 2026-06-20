"""
UnifiedEvaluator — 因子评估统一入口

整合 QualityGate, OOS, 可插拔 Gates, Adversarial, AntiOverfit, Backtest
为一个统一管道，从 FactorSpec → FactorCertificate。

使用示例:
    from analysis_v2.evaluation.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec

    evaluator = UnifiedEvaluator()
    spec = FactorSpec(
        name="my_factor",
        expression="rank(ts_corr(close, volume, 20))",
        universe="csi500",
    )
    cert = evaluator.evaluate(spec)
    print(cert.status, cert.grade)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.panel_utils import build_factor_panel, build_returns_panel
from analysis_v2.evaluation.unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class UnifiedEvaluator:
    """因子统一评估器。

    Parameters
    ----------
    config : UnifiedConfig | dict | None
        运行时配置
    gates : list[Gate] | None
        插件 Gate 列表。None = 使用 GateRegistry 中所有已注册 Gate。
    """

    def __init__(
        self,
        config: UnifiedConfig | dict[str, Any] | None = None,
        gates: list[Any] | None = None,
    ):
        if config is None:
            self.config = UnifiedConfig()
        elif isinstance(config, dict):
            self.config = UnifiedConfig(**config)
        else:
            self.config = config

        # 加载 Gate
        if gates is not None:
            self._gates = gates
        else:
            from analysis_v2.evaluation.gates import GateRegistry
            self._gates = GateRegistry.instantiate_all()

        # 按 enabled_gates 过滤
        if self.config.enabled_gates is not None and len(self.config.enabled_gates) > 0:
            self._gates = [
                g for g in self._gates
                if g.name in self.config.enabled_gates
            ]

        # 延迟初始化内部组件
        self._evaluator: Any = None
        self._scorer: Any = None
        self._backtest_runner: Any = None

    # ── 内部懒加载 ──────────────────────────────────────────────

    def _get_evaluator(self) -> Any:
        if self._evaluator is None:
            from analysis_v2.evaluation.core import Evaluator
            self._evaluator = Evaluator(
                config=self.config.quality_gate_cfg,
            )
        return self._evaluator

    def _get_scorer(self) -> Any:
        if self._scorer is None:
            from analysis_v2.evaluation.scoring import FactorScorer
            self._scorer = FactorScorer()
        return self._scorer

    def _get_backtest_runner(self) -> Any:
        if self._backtest_runner is None:
            from analysis_v2.backtesting.runner import BacktestRunner
            from analysis_v2.backtesting.types import BacktestConfig
            cfg = BacktestConfig(**(self.config.backtest_cfg or {}))
            self._backtest_runner = BacktestRunner(config=cfg)
        return self._backtest_runner

    # ── 核心评估 ────────────────────────────────────────────────

    def evaluate(
        self,
        spec: FactorSpec | dict[str, Any],
        close_data: pd.DataFrame | None = None,
        *,
        benchmark: pd.Series | None = None,
    ) -> FactorCertificate:
        """单因子完整评估。

        Args:
            spec: 因子描述 (FactorSpec 或 dict)
            close_data: 收盘价 (date × symbol)。None 时自动从 spec.universe 加载。
            benchmark: 基准收益序列。

        Returns:
            FactorCertificate
        """
        if isinstance(spec, dict):
            spec = FactorSpec(**spec)

        logger.info("Evaluating factor '%s' on universe=%s", spec.name, spec.universe)

        cert = FactorCertificate(factor_name=spec.name, spec=spec)

        try:
            # ── Step 0: Resolve — 获取因子数据 ──
            factor_panel = spec.resolve()

            # ── Step 1: 数据准备 ──
            if close_data is None:
                close_data = self._load_close(spec.universe)
            returns_panel = build_returns_panel(
                close_data, periods=list(self.config.periods)
            )

            # 构建 GateContext
            ctx = GateContext(
                factor_panel=factor_panel,
                close_data=close_data,
                returns_panel=returns_panel,
                universe=spec.universe,
                config={
                    "horizon": spec.horizon,
                    "direction": spec.direction,
                            "periods": self.config.periods,
                },
            )

            # ── Step 2: QualityGate (always on) ──
            logger.info("Step 2: Running QualityGate...")
            evaluator = self._get_evaluator()
            result = evaluator.evaluate(
                factor_panel,
                close_data,
                factor_name=spec.name,
                periods=self.config.periods,
                do_adversarial=False,
                do_anti_overfit=False,
            )
            cert.evaluation_result = result
            cert.quality_gate_result = result.quality_gate

            # FactorScorer
            scorer = self._get_scorer()
            score = scorer.score(
                result.quality_gate,
                period=self.config.periods[0],
                factor_name=spec.name,
            )
            cert.score_result = score
            cert.score = score.total_score
            cert.grade = score.grade

            # ── Step 3: OOS Gate ──
            if self.config.enabled_gates is not None and len(self.config.enabled_gates) > 0 and "oos" not in self.config.enabled_gates:
                pass
            else:
                logger.info("Step 3: Running OOS validation...")
            self._run_oos(cert, factor_panel, close_data, spec)

            # ── Step 4: Pluggable Gates ──
            logger.info("Step 4: Running %d pluggable gates...", len(self._gates))
            for gate in self._gates:
                gate_name = gate.name
                # 跳过内置已经跑过的 gate
                if gate_name in ("quality_gate", "oos"):
                    continue
                try:
                    gate_result: GateResult = gate.evaluate(ctx)
                    cert.gates[gate_name] = gate_result
                except Exception as e:
                    logger.warning("Gate '%s' failed: %s", gate_name, e)
                    cert.gates[gate_name] = GateResult(
                        gate_name=gate_name,
                        passed=False,
                        score=0.0,
                        warnings=[str(e)],
                    )

            # ── Step 5: Adversarial + AntiOverfit ──
            logger.info("Step 5: Running adversarial + anti-overfit...")
            self._run_adversarial(cert, factor_panel, result, spec)

            # ── Step 6: Backtest ──
            if self.config.do_backtest:
                logger.info("Step 6: Running backtest...")
                self._run_backtest(cert, factor_panel, close_data, spec, benchmark)

            # ── Step 7: Consolidation ──
            logger.info("Step 7: Consolidating results...")
            self._consolidate(cert, spec)

            # ── Step 8: Report ──
            logger.info("Step 8: Generating report...")
            self._generate_report(cert, spec)

        except Exception as e:
            logger.exception("Evaluation of '%s' failed", spec.name)
            cert.status = "FAIL"
            cert.failure_reasons.append(str(e))

        return cert

    def evaluate_batch(
        self,
        specs: list[FactorSpec | dict[str, Any]],
        close_data: pd.DataFrame | None = None,
    ) -> list[FactorCertificate]:
        """批量评估多个因子。"""
        import concurrent.futures

        results: list[FactorCertificate] = []
        n = len(specs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n, 8)) as pool:
            fut = {
                pool.submit(self.evaluate, spec, close_data): i
                for i, spec in enumerate(specs)
            }
            for f in concurrent.futures.as_completed(fut):
                try:
                    results.append(f.result())
                except Exception as e:
                    idx = fut[f]
                    logger.error("Batch item %d failed: %s", idx, e)
                    spec = specs[idx]
                    name = getattr(spec, "name", str(spec))
                    results.append(
                        FactorCertificate(
                            factor_name=name,
                            spec=spec if isinstance(spec, FactorSpec) else FactorSpec(name=name),
                            status="FAIL",
                            failure_reasons=[str(e)],
                        )
                    )
        return results

    def quick_scan(
        self,
        expression: str,
        universe: str = "csi500",
        name: str = "quick_factor",
    ) -> dict[str, Any]:
        """快速扫描：只跑 IC + 分组收益，适合探索阶段。"""
        spec = FactorSpec(name=name, expression=expression, universe=universe)
        close_data = self._load_close(universe)
        from analysis_v2.evaluation.core import Evaluator
        eval_ = Evaluator()
        factor_panel = spec.resolve()
        result = eval_.evaluate(factor_panel, close_data, factor_name=name)
        return {
            "factor_name": name,
            "universe": universe,
            "ic_mean": result.quality_gate.ic_analysis.ic_mean,
            "ic_ir": result.quality_gate.ic_analysis.ic_ir,
            "ic_positive_ratio": result.quality_gate.ic_analysis.ic_positive_ratio,
            "spread_return": result.quality_gate.group_analysis.spread_return,
            "grade": result.score.grade if result.score else "",
            "score": result.score.total_score if result.score else 0.0,
        }

    # ── 内部方法 ────────────────────────────────────────────────

    def _load_close(self, universe: str) -> Any:
        """从数据源加载指定池的收盘价，返回 date×symbol 宽表。"""
        import pandas as pd
        from quantgpt.data.provider import DataProvider
        try:
            dp = DataProvider()
            df = dp.load_price_data(universe, "2018-01-01", "2026-06-11")
            # Pivot from long format (trade_date, stock_code, ...) to wide (date × symbol)
            if "trade_date" in df.columns and "stock_code" in df.columns:
                close_wide = df.pivot_table(
                    index="trade_date", columns="stock_code", values="close", aggfunc="first"
                )
                close_wide.index = pd.DatetimeIndex(close_wide.index)
                close_wide.index.name = "date"
                return close_wide
            return df
        except Exception as e:
            logger.warning("_load_close failed for universe=%s: %s", universe, e)
        logger.warning("Cannot load close data for universe=%s, using empty DataFrame", universe)
        return pd.DataFrame()

    def _run_oos(
        self,
        cert: FactorCertificate,
        factor_panel: Any,
        close_data: Any,
        spec: FactorSpec,
    ) -> None:
        """运行 OOS walk-forward 验证。"""
        try:
            from analysis_v2.evaluation.oos_certificate import (
                OOSGateConfig,
                OOSValidationConfig,
                generate_oos_certificate,
            )
            oos_cfg = self.config.oos_cfg or {}
            oos = generate_oos_certificate(
                factor_panel,
                close_data,
                config=OOSValidationConfig(
                    horizon=max(int(spec.horizon), 1),
                    gate_config=OOSGateConfig(
                        min_windows=oos_cfg.get("min_windows", 3),
                        min_oos_sharpe=oos_cfg.get("min_oos_sharpe", 0.3),
                        max_decay=oos_cfg.get("max_decay", 0.7),
                        min_direction_consistency=oos_cfg.get("min_direction_consistency", 0.6),
                    ),
                ),
            )
            cert.oos_certificate = oos
            cert.gates["oos"] = GateResult(
                gate_name="oos",
                passed=oos.pass_gate,
                score=oos.oos_sharpe,
                evidence={
                    "oos_sharpe": oos.oos_sharpe,
                    "oos_return": oos.oos_return,
                    "is_sharpe": oos.is_sharpe,
                    "sharpe_decay_rate": oos.sharpe_decay_rate,
                    "n_windows": oos.n_windows,
                    "ic_decay_rate": oos.ic_decay_rate,
                },
            )
        except Exception as e:
            logger.warning("OOS validation failed: %s", e)
            cert.gates["oos"] = GateResult(
                gate_name="oos", passed=False, score=0.0, warnings=[str(e)]
            )

    def _run_adversarial(
        self,
        cert: FactorCertificate,
        factor_panel: Any,
        eval_result: Any,
        spec: FactorSpec,
    ) -> None:
        """运行 Adversarial + AntiOverfit。"""
        if self.config.do_adversarial:
            try:
                from analysis_v2.evaluation.adversarial import AdversarialValidator
                returns_panel = eval_result.returns if eval_result and hasattr(eval_result, 'returns') else None
                if returns_panel is not None:
                    validator = AdversarialValidator(factor_panel, returns_panel)
                    cert.adversarial_result = validator.run_all()
            except Exception as e:
                logger.warning("Adversarial failed: %s", e)

        if self.config.do_anti_overfit:
            try:
                from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector
                returns_panel = eval_result.returns if eval_result and hasattr(eval_result, 'returns') else None
                if returns_panel is not None:
                    detector = AntiOverfitDetector(factor_panel, returns_panel)
                    cert.anti_overfit_result = detector.run_all()
            except Exception as e:
                logger.warning("Anti-overfit failed: %s", e)

    def _run_backtest(
        self,
        cert: FactorCertificate,
        factor_panel: Any,
        close_data: Any,
        spec: FactorSpec,
        benchmark: Any,
    ) -> None:
        """运行策略回测。"""
        try:
            runner = self._get_backtest_runner()
            result = runner.run(
                ohlcv=close_data,
                factor=factor_panel,
                benchmark=benchmark,
            )
            cert.backtest_result = result
        except Exception as e:
            logger.warning("Backtest failed: %s", e)

    def _consolidate(
        self,
        cert: FactorCertificate,
        spec: FactorSpec,
    ) -> None:
        """汇总所有证据，确定最终状态和推荐。"""
        if cert.status == "FAIL":
            return

        warnings: list[str] = []
        recs: list[str] = []

        # 1. QualityGate 状态
        qg = cert.quality_gate_result
        if qg:
            if qg.status == "FAILED":
                cert.failure_reasons.append("QualityGate: " + " | ".join(qg.warnings))
                cert.status = "FAIL"
            elif qg.status == "WARNING":
                warnings.extend(qg.warnings)
                recs.extend(qg.recommendations)

        # 2. OOS 状态
        oos = cert.oos_certificate
        if oos is not None and hasattr(oos, "pass_gate") and not oos.pass_gate:
            cert.failure_reasons.append(
                f"OOS: sharpe={oos.oos_sharpe:.3f}, decay={oos.sharpe_decay_rate:.3f}"
            )
            if cert.status == "PENDING":
                cert.status = "FAIL"

        # 3. Gate 检查
        for gate_name, gr in cert.gates.items():
            if not gr.passed:
                cert.failure_reasons.append(f"Gate[{gate_name}]: score={gr.score:.3f}")
                if gr.warnings:
                    warnings.extend(gr.warnings)
                if gr.recommendations:
                    recs.extend(gr.recommendations)

        # 4. 综合判定
        if cert.status == "PENDING":
            n_fail = len(cert.failure_reasons)
            if n_fail == 0:
                cert.status = "PASS"
            elif n_fail <= 2:
                cert.status = "WATCH"
            else:
                cert.status = "FAIL"

        # 5. Grade override
        if cert.status == "FAIL":
            cert.grade = "D"
        elif cert.status == "WATCH" and cert.grade in ("A+", "A", "A-", "B+"):
            cert.grade = "B"

        cert.warnings = warnings
        cert.recommendations = recs

    def _generate_report(
        self,
        cert: FactorCertificate,
        spec: FactorSpec,
    ) -> None:
        """生成 HTML 报告 + JSON 导出。"""
        report_dir = self.config.report_dir
        if report_dir is None:
            from analysis_v2.core.config import TEMP_DIR
            report_dir = str(Path(TEMP_DIR) / "unified_reports")

        base_dir = Path(report_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = spec.name.replace("/", "_").replace("\\", "_")
        stem = f"{ts}_{safe_name}"

        # JSON 导出
        if self.config.export_json:
            json_path = base_dir / f"{stem}.json"
            with open(json_path, "w") as f:
                json.dump(cert.to_dict(), f, indent=2, default=str)
            cert.report_path = str(json_path)

        # HTML 导出 (尝试)
        if self.config.export_html:
            try:
                html_path = base_dir / f"{stem}.html"
                self._write_html_report(cert, html_path)
                cert.report_path = str(html_path)
            except Exception as e:
                logger.warning("HTML report generation failed: %s", e)

    def _write_html_report(
        self,
        cert: FactorCertificate,
        path: Path,
    ) -> None:
        """生成简版 HTML 报告。"""
        gate_rows = "".join(
            f"<tr><td>{name}</td><td>{'✅' if g.passed else '❌'}</td>"
            f"<td>{g.score:.3f}</td><td>{'; '.join(g.warnings[:2])}</td></tr>"
            for name, g in cert.gates.items()
        )

        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{cert.factor_name}</title>
<style>
body {{ font-family: sans-serif; margin: 2em; }}
h1 {{ color: #333; }}
.status {{ font-size: 1.5em; padding: 0.5em; border-radius: 4px; }}
.status.PASS {{ background: #d4edda; color: #155724; }}
.status.WATCH {{ background: #fff3cd; color: #856404; }}
.status.FAIL {{ background: #f8d7da; color: #721c24; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background: #f5f5f5; }}
</style></head><body>
<h1>{cert.factor_name}</h1>
<div class="status {cert.status}">
  Status: {cert.status} | Grade: {cert.grade} | Score: {cert.score:.1f}
</div>
<h2>Gates</h2>
<table><tr><th>Gate</th><th>Passed</th><th>Score</th><th>Warnings</th></tr>
{gate_rows}
</table>
<h2>Recommendations</h2>
<ul>{"".join(f"<li>{r}</li>" for r in cert.recommendations)}</ul>
<h2>Failure Reasons</h2>
<ul>{"".join(f"<li>{r}</li>" for r in cert.failure_reasons)}</ul>
</body></html>"""
        path.write_text(html, encoding="utf-8")
