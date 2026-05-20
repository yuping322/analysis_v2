"""
PanelFactor 统一因子接口 + FactorEngine 编排层。

替代旧的 FactorBase / Factor 双轨设计：
  - PanelFactor(ABC)   — 因子作者只需实现 compute(self, panel: PanelData) -> PanelData
  - FactorEngine       — 编排层负责调度、缓存、结果收集

设计原则：
  - PanelData 是唯一的输入/输出数据契约
  - 因子不关心单券 vs 多券、并行调度、日期对齐
  - 编排层不要超过 100 行
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from analysis_v2.core.panel import PanelData
from analysis_v2.factors.expression.evaluator import evaluate_expression

logger = logging.getLogger(__name__)


class PanelFactor(ABC):
    """因子统一接口 — 只关注计算逻辑。

    子类需要：
    1. 声明类属性: name, category, min_history
    2. 实现 compute(self, panel: PanelData) -> PanelData

    示例:
        class Momentum20(PanelFactor):
            name = "momentum_20"
            category = "momentum"
            min_history = 20

            def compute(self, panel: PanelData) -> PanelData:
                close = panel.get("close")
                result = (
                    close.groupby(panel.to_pandas()["symbol"])
                    .transform(lambda x: x.pct_change(20))
                )
                return panel.assign(self.name, result)
    """

    name: str = ""
    category: str = ""
    description: str = ""
    detail: str = ""
    min_history: int = 0

    @abstractmethod
    def compute(self, panel: PanelData) -> PanelData:
        """接收 PanelData，返回填充了因子值的 PanelData。"""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, category={self.category!r})"


class ExpressionPanelFactor(PanelFactor):
    """表达式因子 — 在 PanelData 上逐票计算表达式。

    复用现有的 expression.evaluator 引擎，与旧的 ExpressionFactor 共享函数注册表。
    """

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        detail: str = "",
    ):
        self.name = name
        self.expression = expression
        self.description = description
        self.category = category
        self.detail = detail

    def compute(self, panel: PanelData) -> PanelData:
        """对每只股票独立计算表达式，结果合并为 PanelData。"""
        from analysis_v2.factors.base import ExpressionFactor

        funcs = ExpressionFactor._expression_funcs

        results: list[pd.DataFrame] = []
        pdf = panel.to_pandas()
        dc = panel.date_col
        sc = panel.symbol_col
        for symbol, group in pdf.groupby(sc, sort=False):
            sym_df = group.set_index(dc).sort_index()
            sym_df = sym_df.drop(columns=[sc], errors="ignore")
            series = evaluate_expression(self.expression, sym_df, funcs)
            tmp = pd.DataFrame(
                {dc: series.index, sc: symbol, self.name: series.to_numpy()},
            )
            results.append(tmp)

        if not results:
            return PanelData(
                pd.DataFrame(columns=[dc, sc, self.name]),
                symbol_col=sc, date_col=dc, copy=False,
            )

        return PanelData(
            pd.concat(results, ignore_index=True),
            symbol_col=sc, date_col=dc, copy=False,
        )


class FactorEngine:
    """编排层 — 在 PanelData 上计算一个或多个因子。

    用法:
        engine = FactorEngine()
        panel = PanelData(df)

        # 单因子
        result = engine.compute_single(my_factor, panel)

        # 多因子
        results = engine.compute_batch([f1, f2, f3], panel)

        # 多因子（容错）
        out = engine.compute_batch(factors, panel, collect_errors=True)
        for name, panel in out["results"].items(): ...
    """

    def __init__(self, parallel: bool = False):
        self.parallel = parallel

    def compute_single(
        self, factor: PanelFactor, panel: PanelData
    ) -> PanelData:
        """计算单个因子。"""
        t0 = time.perf_counter()
        result = factor.compute(panel)
        elapsed = time.perf_counter() - t0
        logger.info(
            "  factor %s: %.1fs (%d symbols, %d dates)",
            factor.name, elapsed,
            panel.n_symbols, panel.n_dates,
        )
        return result

    def compute_batch(
        self,
        factors: list[PanelFactor],
        panel: PanelData,
        *,
        collect_errors: bool = False,
    ) -> dict[str, Any]:
        """批量计算多个因子。

        Args:
            factors: PanelFactor 列表
            panel: 统一面板数据
            collect_errors: True 时返回 {"results": ..., "errors": [...]}
        """
        results: dict[str, PanelData] = {}
        errors: list[dict[str, Any]] = []
        n = len(factors)

        for i, factor in enumerate(factors):
            logger.info(
                "[%d/%d] computing factor '%s' ...", i + 1, n, factor.name
            )
            try:
                t0 = time.perf_counter()
                out = factor.compute(panel)
                elapsed = time.perf_counter() - t0
                results[factor.name] = out
                logger.info(
                    "  [%d/%d] %s: %.1fs -> PanelData(%s)",
                    i + 1, n, factor.name, elapsed, out.shape,
                )
            except Exception as e:
                logger.error("  [%d/%d] %s FAILED: %s", i + 1, n, factor.name, e)
                errors.append({"factor": factor.name, "error": str(e)})
                if not collect_errors:
                    raise

        if collect_errors:
            return {"results": results, "errors": errors}
        return results
