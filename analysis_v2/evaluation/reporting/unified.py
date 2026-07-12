"""
UnifiedEvaluator — 因子评估统一入口

整合 QualityGate, OOS, 可插拔 Gates, Adversarial, AntiOverfit, Backtest
为一个统一管道，从 FactorSpec → FactorCertificate。

使用示例:
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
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
import numpy as np
from pathlib import Path
from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.panel_utils import build_returns_panel
from analysis_v2.evaluation.unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)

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
            # Forward quality_gate to GateRegistry so QualityGateWrapper receives config
            gate_config = {}
            qg_dict = self.config.quality_gate.to_quality_gate_dict()
            if qg_dict:
                gate_config["quality_gate"] = qg_dict
            self._gates = GateRegistry.instantiate_all(gate_config)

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

    def _get_scorer(self) -> Any:
        if self._scorer is None:
            from analysis_v2.evaluation.statistics.scoring import FactorScorer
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
            if close_data is None or close_data.empty:
                logger.warning("No close data for '%s' (universe=%s), returns will be empty", spec.name, spec.universe)
                close_data = pd.DataFrame()
            returns_panel = build_returns_panel(
                close_data, periods=list(self.config.periods)
            )

            # 构建 GateContext
            # cache["expression"] is read by CrossPoolGate and WQGate (live
            # mode); without it they always fall through to their
            # factor_not_available / missing-expression paths.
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
                cache={"expression": spec.expression or ""},
            )

            # ── Step 2: 统一运行所有 Gates（quality_gate, oos, adversarial, anti_overfit, plus 外置 Gate）──
            logger.info("Step 2: Running %d gates uniformly...", len(self._gates))
            for gate in self._gates:
                try:
                    gate_result: GateResult = gate.evaluate(ctx)
                    cert.gates[gate.name] = gate_result
                except Exception as e:
                    logger.warning("Gate '%s' failed: %s", gate.name, e)
                    cert.gates[gate.name] = GateResult(
                        gate_name=gate.name,
                        passed=False,
                        score=0.0,
                        warnings=[str(e)],
                    )

            # ── Step 3: 从 ctx.cache 提取原始结果填充证书字段 ──
            # QualityGate → cert.quality_gate_result + cert.score/grade
            if "quality_gate_raw_result" in ctx.cache:
                qg_raw = ctx.cache["quality_gate_raw_result"]
                cert.quality_gate_result = qg_raw
                if "quality_gate_score_result" in ctx.cache:
                    _score = ctx.cache["quality_gate_score_result"]
                    cert.score_result = _score
                    cert.score = _score.total_score
                    cert.grade = _score.grade
                else:
                    _scorer = self._get_scorer()
                    _score = _scorer.score(qg_raw, period=self.config.periods[0], factor_name=spec.name)
                    cert.score_result = _score
                    cert.score = _score.total_score
                    cert.grade = _score.grade

            # OOS → cert.oos_certificate
            if "oos_raw_result" in ctx.cache:
                cert.oos_certificate = ctx.cache["oos_raw_result"]

            # Adversarial → cert.adversarial_result
            if "adversarial_result" in ctx.cache:
                cert.adversarial_result = ctx.cache["adversarial_result"]

            # AntiOverfit → cert.anti_overfit_result
            if "anti_overfit_result" in ctx.cache:
                cert.anti_overfit_result = ctx.cache["anti_overfit_result"]

            # ── Step 4: Backtest ──
            if self.config.do_backtest:
                logger.info("Step 4: Running backtest...")
                self._run_backtest(cert, factor_panel, close_data, spec, benchmark)

            # ── Step 5: Consolidation ──
            logger.info("Step 5: Consolidating results...")
            self._consolidate(cert, spec)

            # ── Step 6: Report ──
            logger.info("Step 6: Generating report...")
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
        from analysis_v2.evaluation.statistics.quality_gate import QualityGate
        from analysis_v2.evaluation.statistics.scoring import FactorScorer

        spec = FactorSpec(name=name, expression=expression, universe=universe)
        close_data = self._load_close(universe)
        factor_panel = spec.resolve()
        returns_panel = build_returns_panel(close_data, periods=[1])

        qg = QualityGate()
        result = qg.validate_factor(factor_panel, returns_panel, factor_name=name)

        scorer = FactorScorer()
        score = scorer.score(result, period=1, factor_name=name)

        return {
            "factor_name": name,
            "universe": universe,
            "ic_mean": result.ic_analysis.ic_mean,
            "ic_ir": result.ic_analysis.ic_ir,
            "ic_positive_ratio": result.ic_analysis.ic_positive_ratio,
            "spread_return": result.group_analysis.spread_return,
            "grade": score.grade,
            "score": score.total_score,
        }

    # ── 内部方法 ────────────────────────────────────────────────

    def _load_close(self, universe: str) -> Any:
        """从数据源加载指定池的收盘价，返回 date×symbol 宽表。"""
        import logging
        import traceback
        from pathlib import Path
        
        import pandas as pd
        
        try:
            from analysis_v2.core import FactorCache
            cache = FactorCache()
            ohlcv = cache.load_market_panel("2020-01-01", "2030-12-31")
            if ohlcv and "close" in ohlcv:
                close = ohlcv["close"].sort_index().sort_index(axis=1)
                close.index = pd.to_datetime(close.index)
                close.index.name = "date"
                if not close.empty:
                    logger.info("_load_close via FactorCache: %s", close.shape)
                    return close
        except Exception as e:
            logger.debug("FactorCache._load_close failed, falling back: %s", e)

        import pyarrow.parquet as pq
        
        stock_daily = Path(__file__).resolve().parent.parent.parent.parent / "data_cache" / "market_data" / "daily" / "stock_daily"
        if not stock_daily.exists() or not stock_daily.is_dir():
            logger.warning("_load_close failed for universe=%s: stock_daily cache not found at %s", universe, stock_daily)
            logger.warning("Cannot load close data for universe=%s, using empty DataFrame", universe)
            return pd.DataFrame()
        
        try:
            date_dirs = sorted(
                d for d in stock_daily.iterdir()
                if d.is_dir() and d.name.startswith("date=")
            )
            date_dirs = date_dirs[-500:]
            close_series = {}
            for ddir in date_dirs:
                date_str = ddir.name.replace("date=", "")
                parquet_file = ddir / "data.parquet"
                if not parquet_file.exists():
                    continue
                try:
                    schema = pq.read_schema(str(parquet_file))
                    col_names = schema.names
                    if "close" not in col_names or "symbol" not in col_names:
                        continue
                    df = pd.read_parquet(parquet_file, columns=["symbol", "close"])
                    df["symbol"] = df["symbol"].str.upper()
                    df["symbol"] = df["symbol"].str.upper()  # Normalize symbol case
                except Exception:
                    continue
                
                # Deduplicate and store
                try:
                    s = df.set_index("symbol")["close"]
                    if len(s) == 0:
                        continue
                    # Drop duplicate symbols (keep last occurrence)
                    if s.index.duplicated().any():
                        s = s[~s.index.duplicated(keep="last")]
                    close_series[date_str] = s.astype(float)
                except Exception:
                    continue
            
            if not close_series:
                logger.warning("No close data found for universe=%s", universe)
                return pd.DataFrame()
            
            close_wide = pd.DataFrame(close_series).T.sort_index()
            close_wide.index = pd.DatetimeIndex(close_wide.index)
            close_wide.index.name = "date"
            logger.info("Loaded close data for universe=%s: %d dates x %d symbols", universe, close_wide.shape[0], close_wide.shape[1])
            return close_wide
        except Exception as e:
            logger.warning("_load_close failed for universe=%s: %s", universe, e)
            logger.debug("_load_close traceback: %s", traceback.format_exc())
            logger.warning("Cannot load close data for universe=%s, using empty DataFrame", universe)
            return pd.DataFrame()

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

        # ── 月度 IC 时序一致性检查 ──
        if qg is not None and qg.ic_analysis is not None and qg.ic_analysis.monthly_ic is not None:
            monthly = qg.ic_analysis.monthly_ic
            all_vals = monthly.values.flatten()
            all_vals = all_vals[~np.isnan(all_vals)]
            if len(all_vals) > 0:
                month_pass_rate = float((all_vals > 0.02).mean())
                if month_pass_rate < 0.4:
                    cert.failure_reasons.append(
                        f"月度 IC 仅在 {month_pass_rate:.0%} 的月份超过 0.02，时序不稳定"
                    )
                    if cert.status == "PENDING":
                        cert.status = "WATCH"
                elif month_pass_rate < 0.6:
                    recs.append(
                        f"月度 IC 有效月份占比 {month_pass_rate:.0%}，建议关注时序稳定性"
                    )
                # 连续失效月份检测
                pos_mask = all_vals > 0.02
                neg_streaks = np.diff(np.concatenate(([False], ~pos_mask, [False])))
                starts = np.where(neg_streaks == 1)[0]
                ends = np.where(neg_streaks == -1)[0]
                longest_neg = int((ends - starts).max()) if len(starts) > 0 and len(ends) > 0 else 0
                if longest_neg >= 3:
                    recs.append(f"存在连续 {longest_neg} 个月 IC 低于 0.02")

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
