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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import backtest_hooks
from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.evaluation.panel_utils import build_returns_panel
from analysis_v2.evaluation.unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)

logger = logging.getLogger(__name__)


def _prune_old_unified_reports(report_dir, factor_name, max_runs=3):
    """Remove old reports for same factor, keeping only ``max_runs`` most recent.

    Returns number of files deleted.
    """
    import re as _re

    deleted = 0
    for ext in ("html", "json"):
        pattern = _re.compile(
            r"^(\d{8}_\d{6})_" + _re.escape(factor_name) + r"\." + ext + r"$"
        )
        candidates = []
        for f in report_dir.glob("*." + ext):
            m = pattern.match(f.name)
            if m:
                candidates.append((m.group(1), f))
        if len(candidates) <= max_runs:
            continue
        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, f in candidates[max_runs:]:
            try:
                f.unlink()
                deleted += 1
            except OSError:
                pass
    return deleted


def _gate_impact(gr: GateResult) -> str | None:
    """把单个 GateResult 映射为对证书裁决的影响：None / "WEAK" / "FAIL"。

    PASSED/SKIPPED  → 无影响。
    WARNED          → 总是 WEAK（不管 gate 的 severity 是什么——WARNED 就是
                       "没到硬失败但也不干净"，与 blocking/advisory 无关）。
    FAILED/ERROR    → blocking severity 时 FAIL；advisory 时降级为 WEAK。
    """
    if gr.status in ("PASSED", "SKIPPED"):
        return None
    if gr.status == "WARNED":
        return "WEAK"
    return "FAIL" if gr.severity == "blocking" else "WEAK"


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
            # 默认构造走冻结协议——阈值的唯一来源是 protocol/v1.yaml，
            # 不在这里或各 Gate 里手写默认值。见 UnifiedConfig.from_protocol。
            self.config = UnifiedConfig.from_protocol()
        elif isinstance(config, dict):
            self.config = UnifiedConfig(**config)
        else:
            self.config = config

        # 加载 Gate
        if gates is not None:
            all_gates = gates
        else:
            from analysis_v2.evaluation.gates import GateRegistry

            # Forward quality_gate + 协议派生的 gate_configs 给 GateRegistry
            gate_config: dict[str, dict[str, Any]] = dict(self.config.gate_configs)
            qg_dict = self.config.quality_gate.to_quality_gate_dict()
            if qg_dict:
                gate_config["quality_gate"] = qg_dict
            if self.config.ledger_path:
                dsr_cfg = dict(gate_config.get("dsr", {}))
                dsr_cfg["ledger_path"] = self.config.ledger_path
                gate_config["dsr"] = dsr_cfg
            all_gates = GateRegistry.instantiate_all(gate_config)

        # 按 enabled_gates 过滤（对 all_gates 整体过滤，保留 batch-scope gate 的可见性）
        if self.config.enabled_gates is not None and len(self.config.enabled_gates) > 0:
            all_gates = [g for g in all_gates if g.name in self.config.enabled_gates]

        # scope="factor" 的 Gate 在单因子 evaluate() 循环里跑；
        # scope="batch" 的 Gate（如 fdr）只能在 evaluate_batch() 里跑多因子的批级检验。
        self._gates = [
            g for g in all_gates if getattr(g, "scope", "factor") == "factor"
        ]
        self._batch_gates = [
            g for g in all_gates if getattr(g, "scope", "factor") == "batch"
        ]

        # 延迟初始化内部组件
        self._evaluator: Any = None
        self._scorer: Any = None
        self._backtest_runner: Any = None
        self.last_shadow_report: dict[str, Any] | None = None
        self.last_batch_shadow: dict[str, Any] | None = None

    # ── 内部懒加载 ──────────────────────────────────────────────

    def _get_scorer(self) -> Any:
        if self._scorer is None:
            from analysis_v2.evaluation.statistics.scoring import FactorScorer

            self._scorer = FactorScorer()
        return self._scorer

    def _get_backtest_runner(self) -> Any:
        if self._backtest_runner is None:
            BacktestRunner = backtest_hooks.require(backtest_hooks.RUNNER)
            BacktestConfig = backtest_hooks.require(backtest_hooks.CONFIG)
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
        record: bool = False,
        shadow_compare: bool = False,
    ) -> FactorCertificate:
        """单因子完整评估。

        Args:
            spec: 因子描述 (FactorSpec 或 dict)
            close_data: 收盘价 (date × symbol)。None 时自动从 spec.universe 加载。
            benchmark: 基准收益序列。
            record: True 时把这次评估写入研究账本（Ledger），作为 DSR 多重检验 N
                的真实来源，也是该因子"正式接受过评估"的唯一证据。默认 False——
                探索性调用（scan/quick_scan/临时脚本）不应默默污染账本；正式提交
                路径（CLI `evaluation submit`/`evaluate-batch`/`baseline`）显式传 True。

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
                logger.warning(
                    "No close data for '%s' (universe=%s), returns will be empty",
                    spec.name,
                    spec.universe,
                )
                close_data = pd.DataFrame()
            returns_panel = build_returns_panel(
                close_data, periods=list(self.config.periods)
            )

            # Normalize factor column case to uppercase for alignment with returns_panel
            if hasattr(factor_panel.columns, "str"):
                factor_panel.columns = factor_panel.columns.str.upper()

            # Load industry and market_cap panels for neutralized_ic gate
            industry_panel, market_cap_panel = self._load_neutralize_panels(
                factor_panel, close_data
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
                factor_name=spec.name,
                config={
                    "horizon": spec.horizon,
                    "direction": spec.direction,
                    "periods": self.config.periods,
                },
                cache={
                    "expression": spec.expression or "",
                    "industry_panel": industry_panel,
                    "market_cap_panel": market_cap_panel,
                },
            )

            # ── Step 2: 统一运行所有 factor-scope Gates（quality_gate, oos,
            # dsr, pbo, neutralized_ic, adversarial, anti_overfit, plus 外置 Gate）
            # batch-scope 的 fdr 不在这里跑，见 evaluate_batch() ──
            logger.info("Step 2: Running %d gates uniformly...", len(self._gates))
            for gate in self._gates:
                try:
                    gate_result: GateResult = gate.evaluate(ctx)
                except Exception as e:
                    logger.warning("Gate '%s' failed: %s", gate.name, e)
                    gate_result = GateResult(
                        gate_name=gate.name,
                        passed=False,
                        status="ERROR",
                        score=0.0,
                        warnings=[str(e)],
                    )
                # severity 未被 Gate 显式设置时，从 Gate 类属性回填——
                # 各 Gate 实现只需声明一次 `severity = "advisory"`，不用在每个
                # return 语句里重复写。
                if not gate_result.severity:
                    gate_result.severity = getattr(gate, "severity", "blocking")
                cert.gates[gate.name] = gate_result

            # ── Step 3: 从各 Gate 的 payload 提取原始结果填充证书字段 ──
            # （不再依赖 ctx.cache 的魔法字符串键——payload 是 GateResult 的正式字段）
            qg_gate = cert.gates.get("quality_gate")
            if qg_gate is not None and isinstance(qg_gate.payload, dict):
                qg_raw = qg_gate.payload.get("quality_gate_result")
                _score = qg_gate.payload.get("score_result")
                if qg_raw is not None:
                    cert.quality_gate_result = qg_raw
                if _score is not None:
                    cert.score_result = _score
                    cert.score = _score.total_score
                    cert.grade = _score.grade
                elif qg_raw is not None:
                    _scorer = self._get_scorer()
                    _score = _scorer.score(
                        qg_raw, period=self.config.periods[0], factor_name=spec.name
                    )
                    cert.score_result = _score
                    cert.score = _score.total_score
                    cert.grade = _score.grade

            oos_gate = cert.gates.get("oos")
            if oos_gate is not None and oos_gate.payload is not None:
                cert.oos_certificate = oos_gate.payload

            adv_gate = cert.gates.get("adversarial")
            if adv_gate is not None and adv_gate.payload is not None:
                cert.adversarial_result = adv_gate.payload

            antiof_gate = cert.gates.get("anti_overfit")
            if antiof_gate is not None and antiof_gate.payload is not None:
                cert.anti_overfit_result = antiof_gate.payload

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

            # ── M5 Read-Only Shadow Compare (never writes ledger or mutates cert) ──
            if shadow_compare and returns_panel:
                try:
                    from analysis_v2.evaluation.migration._factor_eval_bridge import (
                        shadow_compare_quality_gate,
                    )

                    primary_h = int(self.config.periods[0])
                    primary_ret = returns_panel.get(primary_h)
                    if primary_ret is not None and not primary_ret.empty:
                        qg_cfg = self.config.quality_gate.to_quality_gate_dict()
                        self.last_shadow_report = shadow_compare_quality_gate(
                            factor_panel,
                            primary_ret,
                            cert.quality_gate_result,
                            factor_name=spec.name,
                            min_observations=int(qg_cfg.get("min_stocks", 30)),
                            min_dates=int(qg_cfg.get("min_periods", 10)),
                            groups=int(qg_cfg.get("groups", 5)),
                            horizon=primary_h,
                        )
                except Exception as _shadow_exc:
                    logger.debug(
                        "M5 shadow_compare skipped for '%s': %s", spec.name, _shadow_exc
                    )
                    self.last_shadow_report = None
            elif not shadow_compare:
                self.last_shadow_report = None

        except Exception as e:
            logger.exception("Evaluation of '%s' failed", spec.name)
            cert.status = "FAIL"
            cert.failure_reasons.append(str(e))

        if record:
            self._record_to_ledger(cert, spec)

        return cert

    def _record_to_ledger(self, cert: FactorCertificate, spec: FactorSpec) -> None:
        """把这次评估写入研究账本——是 evaluate(record=True) 的唯一记账口。

        无论最终裁决是 PASS/WEAK/FAIL 都记录：DSR 的 N 要反映"看过多少个候选"，
        FAIL 掉的尝试同样是搜索空间的一部分，不记录会低估多重检验偏差。
        """
        try:
            from analysis_v2.evaluation.statistics.audit.ledger import Ledger

            ledger = Ledger(path=self.config.ledger_path)
            cert.ledger_hash = ledger.append(
                factor=spec.name,
                cert=cert.status,
                pool=spec.universe,
                score=cert.score,
            )
        except Exception as e:
            logger.warning("Ledger append failed for '%s': %s", spec.name, e)

    def evaluate_batch(
        self,
        specs: list[FactorSpec | dict[str, Any]],
        close_data: pd.DataFrame | None = None,
        *,
        record: bool = False,
        shadow_compare: bool = False,
    ) -> list[FactorCertificate]:
        """批量评估多个因子，随后跑批级 Gate（目前是 fdr）。

        FDR 多重检验校正天然是批级操作——需要这批因子各自的 IC 显著性 p 值
        一起做 BH/BHY 校正，因此不在单因子 evaluate() 里跑（见 FDRGate 文档字符串），
        而是在这里收集完所有证书后统一执行一次，再把结果回填进各证书的
        cert.gates['fdr']，并按其 severity 重新计算裁决。
        """
        import concurrent.futures

        results: list[FactorCertificate] = []
        n = len(specs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(n, 8)) as pool:
            fut = {
                pool.submit(self.evaluate, spec, close_data, record=record): i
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
                            spec=spec
                            if isinstance(spec, FactorSpec)
                            else FactorSpec(name=name),
                            status="FAIL",
                            failure_reasons=[str(e)],
                        )
                    )

        self._apply_batch_gates(results)
        if shadow_compare:
            from analysis_v2.evaluation.migration._factor_eval_bridge import (
                shadow_batch_bhy,
                shadow_compare_quality_gate,
            )

            batch_reports: dict[str, dict[str, Any]] = {}
            nw_pvalues: dict[str, float] = {}
            primary_h = int(self.config.periods[0])
            qg_cfg = self.config.quality_gate.to_quality_gate_dict()
            for cert in results:
                try:
                    fp = cert.spec.resolve()
                    cd = (
                        close_data
                        if close_data is not None
                        else self._load_close(cert.spec.universe)
                    )
                    if cd is None or cd.empty:
                        continue
                    rp = build_returns_panel(cd, periods=[primary_h]).get(primary_h)
                    if rp is None or rp.empty:
                        continue
                    rep = shadow_compare_quality_gate(
                        fp,
                        rp,
                        cert.quality_gate_result,
                        factor_name=cert.factor_name,
                        min_observations=int(qg_cfg.get("min_stocks", 30)),
                        min_dates=int(qg_cfg.get("min_periods", 10)),
                        groups=int(qg_cfg.get("groups", 5)),
                        horizon=primary_h,
                    )
                    batch_reports[cert.factor_name] = rep
                    p_val = rep["v1_summary"].get("ic_nw_p_value")
                    if p_val is not None and pd.notna(p_val):
                        nw_pvalues[cert.factor_name] = float(p_val)
                except Exception as exc:
                    logger.debug(
                        "M5 batch shadow failed for '%s': %s", cert.factor_name, exc
                    )
            self.last_batch_shadow = {
                "reports": batch_reports,
                "batch_bhy": shadow_batch_bhy(nw_pvalues),
            }
        else:
            self.last_batch_shadow = None
        return results

    def _apply_batch_gates(self, certs: list[FactorCertificate]) -> None:
        """对一批证书运行 scope="batch" 的 Gate（当前只有 fdr），回填裁决。"""
        for batch_gate in self._batch_gates:
            if batch_gate.name == "fdr":
                self._apply_fdr_batch_gate(batch_gate, certs)

    @staticmethod
    def _apply_fdr_batch_gate(fdr_gate: Any, certs: list[FactorCertificate]) -> None:
        pvalues: dict[str, float] = {}
        for cert in certs:
            qg = cert.quality_gate_result
            p = getattr(getattr(qg, "ic_analysis", None), "ic_nw_p_value", None)
            if p is not None and p == p:  # not NaN
                pvalues[cert.factor_name] = float(p)

        if len(pvalues) < 2:
            return

        try:
            fdr_results = fdr_gate.evaluate_batch(pvalues)
        except Exception as e:
            logger.warning("Batch FDR gate failed: %s", e)
            return

        for cert in certs:
            fdr_result = fdr_results.get(cert.factor_name)
            if fdr_result is None:
                continue
            if not fdr_result.severity:
                fdr_result.severity = fdr_gate.severity
            cert.gates["fdr"] = fdr_result
            impact = _gate_impact(fdr_result)
            if impact == "FAIL" and cert.status != "FAIL":
                cert.status = "FAIL"
                cert.grade = "D"
                cert.failure_reasons.append(
                    f"Gate[fdr]: {fdr_result.status} score={fdr_result.score:.3f}"
                )
            elif impact == "WEAK" and cert.status == "PASS":
                cert.status = "WEAK"
                if cert.grade in ("A+", "A", "A-", "B+"):
                    cert.grade = "B"
                cert.failure_reasons.append(
                    f"Gate[fdr]: {fdr_result.status} score={fdr_result.score:.3f}"
                )
            cert.warnings.extend(fdr_result.warnings)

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

    def _protocol_window_start(self) -> str | None:
        """协议 window.total_start（如 '2015-01-01'），加载失败返回 None。"""
        try:
            from analysis_v2.evaluation.protocol import load_protocol

            proto = load_protocol(self.config.protocol_version or "v1")
            return proto.get("window", {}).get("total_start")
        except Exception:
            return None

    def _apply_pool_filters(self, close_wide: Any) -> Any:
        """给协议 pool.filters（120d/涨跌停/ST/停牌）一个真实的执行点。

        ST/停牌面板目前没有统一数据接入点，evaluation/pool_filters.py 在
        缺失时会原样跳过那两项——这里只是接上入口，不在此处伪造数据。
        """
        try:
            from analysis_v2.evaluation.pool_filters import apply_pool_filters
            from analysis_v2.evaluation.protocol import load_protocol

            proto = load_protocol(self.config.protocol_version or "v1")
            return apply_pool_filters(close_wide, proto)
        except Exception as e:
            logger.warning("_apply_pool_filters skipped: %s", e)
            return close_wide

    def _load_close(self, universe: str) -> Any:
        """从数据源加载指定池的收盘价，返回 date×symbol 宽表。"""

        import pandas as pd
        import pyarrow.parquet as pq

        try:
            # Scan stock_daily/date=YYYY-MM-DD/data.parquet for close prices
            stock_daily = MARKET_DATA_DIR / "daily" / "stock_daily"
            date_dirs = sorted(
                d
                for d in stock_daily.iterdir()
                if d.is_dir() and d.name.startswith("date=")
            )
            # 窗口下界来自协议 window.total_start（2015-01-01，见 protocol/v1.yaml），
            # 不再硬编码"最近 500 个交易日"——那个窗口和协议要求的 2015 至今历史
            # 及分年段报告互相矛盾。协议不可用时退回旧的 500 天窗口兜底。
            total_start = self._protocol_window_start()
            if total_start:
                filtered = [
                    d for d in date_dirs if d.name.replace("date=", "") >= total_start
                ]
                date_dirs = filtered or date_dirs[-500:]
            else:
                date_dirs = date_dirs[-500:]
            close_series = {}
            # Coarse bucket parquet files directly under stock_daily/
            for cf in sorted(
                f for f in stock_daily.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
            ):
                try:
                    schema = pq.read_schema(str(cf))
                    col_names = set(schema.names)
                    if not {"date", "symbol", "close"}.issubset(col_names):
                        continue
                    df = pd.read_parquet(cf, columns=["date", "symbol", "close"])
                    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                    if total_start:
                        df = df[df["date"] >= total_start]
                    df["symbol"] = df["symbol"].str.upper()
                    for date_str, grp in df.dropna(subset=["date"]).groupby("date"):
                        s = grp.set_index("symbol")["close"]
                        if s.index.duplicated().any():
                            s = s[~s.index.duplicated(keep="last")]
                        close_series[str(date_str)] = s.astype(float)
                except Exception:
                    continue

            for ddir in date_dirs:
                date_str = ddir.name.replace("date=", "")
                # 兼容 data.parquet / data_0.parquet / data_N.parquet 三种命名
                parquet_files = sorted(p for p in ddir.glob("data*.parquet"))
                if not parquet_files:
                    continue
                parquet_file = parquet_files[0]
                try:
                    # Check columns from parquet schema (num_columns was removed in pyarrow 23+)
                    schema = pq.read_schema(str(parquet_file))
                    col_names = schema.names
                    if "close" not in col_names or "symbol" not in col_names:
                        continue
                    # Only load the columns we need
                    df = pd.read_parquet(parquet_file, columns=["symbol", "close"])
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
            close_wide = self._apply_pool_filters(close_wide)
            logger.info(
                "Loaded close data for universe=%s: %d dates x %d symbols",
                universe,
                close_wide.shape[0],
                close_wide.shape[1],
            )
            return close_wide
        except Exception as e:
            logger.debug("FactorCache._load_close failed: %s", e)
            logger.warning("Cannot load close data for universe=%s: %s", universe, e)
            return pd.DataFrame()

    def _load_neutralize_panels(
        self, factor_panel: Any, close_data: Any
    ) -> tuple[Any, Any]:
        """Load industry and market_cap panels for neutralized_ic gate."""
        import pandas as pd

        industry_panel = None
        market_cap_panel = None

        try:
            # Load industry classification
            industry_base = MARKET_DATA_DIR / "meta" / "industry"
            # Merge all fetch_date snapshots + root file
            frames = []
            for root_file in sorted(
                f for f in industry_base.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
            ):
                df = pd.read_parquet(root_file)
                if "symbol" in df.columns:
                    df["symbol"] = df["symbol"].str.upper()
                frames.append(df)
            for snap_dir in sorted(industry_base.glob("fetch_date=*")):
                pf = snap_dir / "data.parquet"
                if pf.exists():
                    df = pd.read_parquet(pf)
                    if "symbol" in df.columns:
                        df["symbol"] = df["symbol"].str.upper()
                    frames.append(df)
            if frames:
                industry_df = pd.concat(frames, ignore_index=True)
                # Keep only symbol + industry_l1, deduplicate by symbol
                if (
                    "symbol" in industry_df.columns
                    and "industry_l1" in industry_df.columns
                ):
                    industry_df = industry_df[
                        ["symbol", "industry_l1"]
                    ].drop_duplicates("symbol")
                    # Convert industry to panel format: 1 row (dummy date) x symbols
                    # Each cell contains the industry_l1 string for that symbol
                    industry_series = industry_df.set_index("symbol")["industry_l1"]
                    # Convert to a DataFrame with a dummy date row
                    industry_panel = pd.DataFrame([industry_series.to_dict()])
                    industry_panel.index = pd.DatetimeIndex(
                        [pd.Timestamp("2020-01-01")]
                    )
                    industry_panel.index.name = "date"
                    logger.info(
                        "Loaded industry panel: %d symbols", len(industry_series)
                    )
        except Exception as e:
            logger.debug("Failed to load industry panel: %s", e)

        try:
            # Load market_cap from stock_valuation
            stock_val_dir = MARKET_DATA_DIR / "daily" / "stock_valuation"
            if (
                stock_val_dir.exists()
                and close_data is not None
                and not close_data.empty
            ):
                date_dirs = sorted(
                    d
                    for d in stock_val_dir.iterdir()
                    if d.is_dir() and d.name.startswith("date=")
                )
                # Filter to dates in close_data range
                close_dates = set(str(d)[:10] for d in close_data.index)
                mc_series = {}
                for cf in sorted(
                    f for f in stock_val_dir.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")
                ):
                    try:
                        df = pd.read_parquet(cf, columns=["date", "symbol", "market_cap"])
                        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                        df = df[df["date"].isin(close_dates)]
                        df["symbol"] = df["symbol"].str.upper()
                        for date_str, grp in df.groupby("date"):
                            s = grp.set_index("symbol")["market_cap"]
                            s = s[~s.index.duplicated(keep="last")]
                            mc_series[str(date_str)] = s
                    except Exception:
                        continue
                for ddir in date_dirs:
                    date_str = ddir.name.replace("date=", "")
                    if date_str not in close_dates:
                        continue
                    pf = ddir / "data.parquet"
                    if not pf.exists():
                        continue
                    try:
                        df = pd.read_parquet(pf, columns=["symbol", "market_cap"])
                        df["symbol"] = df["symbol"].str.upper()
                        s = df.set_index("symbol")["market_cap"]
                        s = s[~s.index.duplicated(keep="last")]
                        mc_series[date_str] = s
                    except Exception:
                        continue
                if mc_series:
                    market_cap_panel = pd.DataFrame(mc_series).T.sort_index()
                    market_cap_panel.index = pd.DatetimeIndex(market_cap_panel.index)
                    market_cap_panel.index.name = "date"
                    # Log-transform
                    market_cap_panel = np.log(market_cap_panel.replace(0, np.nan))
                    logger.info(
                        "Loaded market_cap panel: %d dates x %d symbols",
                        market_cap_panel.shape[0],
                        market_cap_panel.shape[1],
                    )
        except Exception as e:
            logger.debug("Failed to load market_cap panel: %s", e)

        return industry_panel, market_cap_panel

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
        """汇总所有证据，确定最终状态和推荐。

        裁决唯一依据 cert.gates 里各 GateResult 的 status/severity（见模块级
        _gate_impact）——不再对 quality_gate/oos 做特判，因为它们本身也是
        cert.gates 里的普通条目，特判只会制造和这里重复的第二套判定逻辑。
        状态词汇对齐 protocol/v1.yaml 的 certificate.levels: PASS / WEAK / FAIL。
        """
        if cert.status == "FAIL":
            return

        warnings: list[str] = []
        recs: list[str] = []
        fail_gates: list[str] = []
        weak_gates: list[str] = []

        for gate_name, gr in cert.gates.items():
            impact = _gate_impact(gr)
            if impact == "FAIL":
                fail_gates.append(gate_name)
                cert.failure_reasons.append(
                    f"Gate[{gate_name}]: {gr.status} score={gr.score:.3f}"
                )
            elif impact == "WEAK":
                weak_gates.append(gate_name)
                cert.failure_reasons.append(
                    f"Gate[{gate_name}]: {gr.status} score={gr.score:.3f}"
                )
            if gr.warnings:
                warnings.extend(gr.warnings)
            if gr.recommendations:
                recs.extend(gr.recommendations)

        # ── 月度 IC 时序一致性检查（quality_gate 内部证据，非独立 gate）──
        qg = cert.quality_gate_result
        if (
            qg is not None
            and qg.ic_analysis is not None
            and qg.ic_analysis.monthly_ic is not None
        ):
            monthly = qg.ic_analysis.monthly_ic
            all_vals = monthly.values.flatten()
            all_vals = all_vals[~np.isnan(all_vals)]
            if len(all_vals) > 0:
                month_pass_rate = float((all_vals > 0.02).mean())
                if month_pass_rate < 0.4:
                    cert.failure_reasons.append(
                        f"月度 IC 仅在 {month_pass_rate:.0%} 的月份超过 0.02，时序不稳定"
                    )
                    weak_gates.append("monthly_ic_stability")
                elif month_pass_rate < 0.6:
                    recs.append(
                        f"月度 IC 有效月份占比 {month_pass_rate:.0%}，建议关注时序稳定性"
                    )
                # 连续失效月份检测
                pos_mask = all_vals > 0.02
                neg_streaks = np.diff(np.concatenate(([False], ~pos_mask, [False])))
                starts = np.where(neg_streaks == 1)[0]
                ends = np.where(neg_streaks == -1)[0]
                longest_neg = (
                    int((ends - starts).max())
                    if len(starts) > 0 and len(ends) > 0
                    else 0
                )
                if longest_neg >= 3:
                    recs.append(f"存在连续 {longest_neg} 个月 IC 低于 0.02")

        # ── 综合判定：任一 blocking gate FAIL → FAIL；否则任一 WEAK 影响 → WEAK；否则 PASS ──
        if cert.status == "PENDING":
            if fail_gates:
                cert.status = "FAIL"
            elif weak_gates:
                cert.status = "WEAK"
            else:
                cert.status = "PASS"

        # Grade override
        if cert.status == "FAIL":
            cert.grade = "D"
        elif cert.status == "WEAK" and cert.grade in ("A+", "A", "A-", "B+"):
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

        # Retention
        _prune_old_unified_reports(base_dir, safe_name, max_runs=3)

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
.status.WEAK {{ background: #fff3cd; color: #856404; }}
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
