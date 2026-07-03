"""FactorEvaluatorComponent — 候选因子评估 Component。

对 GA 产生的候选因子计算 IC/IR/过拟合等指标。
依赖面板: ga_candidates, factor_panel, returns_panel, close_panel (可选)
产出面板: evaluation (评估结果表)

按照分层契约(Layer 2 → Layer 1):
  - 只做编排: 读 Context → 调用 Layer 1 纯函数 → 返回 DataFrame
  - 不直接调用 core.ic_core
  - 使用 evaluators.dedup.dedup_by_ic + evaluators.full_evaluator.evaluate_factor
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic
from analysis_v2.ml.platform.evaluators.full_evaluator import cross_sectional_ic_safe, evaluate_factor
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor
from analysis_v2.ml.platform.primitives.expression_utils import (
    count_expression_complexity,
)

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class FactorEvaluatorComponent(ComponentBase):
    """对候选因子计算 IC/IR/过拟合等评估指标并去重。

    编排模式 (三明治):
      1. 从 Context 读取 ga_candidates / factor_panel / returns_panel
      2. 计算 IC 序列 → dedup_by_ic() 去重 → evaluate_factor() 逐因子评分
      3. 将 FactorEvalResult 转换为 DataFrame 写回 Context
    """

    meta = ComponentMeta(
        name="evaluation",
        category="evaluation",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("factor_panel", "returns_panel", "ga_candidates"),
        description="Evaluate GA candidate factors (IC/IR/AO, delegate to Layer 1)",
    )

    def __init__(self, corr_threshold: float = 0.7):
        self.corr_threshold = corr_threshold

    def __call__(self, ctx: Context) -> pd.DataFrame:
        candidates_df: pd.DataFrame = ctx.panel("ga_candidates")
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")
        cp = ctx.panel("close_panel") if ctx.has_panel("close_panel") else None

        candidates = candidates_df.to_dict(orient="records")
        if not candidates:
            logger.warning("No GA candidates to evaluate")
            return pd.DataFrame()

        # Step 1: 计算 IC 序列用于去重
        r_wide = rp["future_return_1d"].unstack(level=1)
        ic_series_dict: dict[str, pd.Series] = {}
        for c in candidates:
            expr = c.get("expression", "")
            if not expr:
                continue
            try:
                f_w = safe_eval_factor(expr, fp, extra_panel=cp)
                if f_w is None:
                    continue
                common_d = f_w.index.intersection(r_wide.index)
                common_s = f_w.columns.intersection(r_wide.columns)
                ic = (
                    cross_sectional_ic_safe(
                        f_w.loc[common_d, common_s],
                        r_wide.loc[common_d, common_s],
                    )
                ).dropna()
                if len(ic) > 20:
                    ic_series_dict[expr] = ic
            except Exception:
                continue

        # Step 1b: IC 去重（Layer 1 纯函数）
        deduped = dedup_by_ic(
            candidates,
            ic_series_dict,
            threshold=self.corr_threshold,
            compute_complexity=True,
            complexity_penalty=0.05,
        )
        logger.info("After dedup: %d / %d candidates", len(deduped), len(candidates))

        # Step 2: 对去重后候选调用 evaluate_factor() 评分
        results = []
        for i, c in enumerate(deduped):
            expr = c.get("expression", "")
            if not expr:
                continue

            f_w = safe_eval_factor(expr, fp, extra_panel=cp)
            if f_w is None:
                continue

            common_d = f_w.index.intersection(r_wide.index)
            common_s = f_w.columns.intersection(r_wide.columns)
            f_aligned = f_w.loc[common_d, common_s]
            r_aligned = r_wide.loc[common_d, common_s]

            complexity = c.get("complexity", count_expression_complexity(expr))
            name = f"ga_candidate_{i + 1:03d}"

            # 委托 Layer 1 pure function — 全指标、评分、分级一站式
            eval_result = evaluate_factor(
                name=name,
                expression=expr,
                factor_wide=f_aligned,
                returns_wide=r_aligned,
                complexity=complexity,
            )

            # 扁平化 FactorEvalResult → dict (保留 evaluate_factor 全部字段)
            row = eval_result.to_dict()
            # 序列化 dict 字段 (yearly_means) 使其能被 DataFrame 存储和哈希
            for k, v in list(row.items()):
                if isinstance(v, dict):
                    row[k] = json.dumps(v, ensure_ascii=False)
            # 补充 GA 追踪字段
            row["ga_rank"] = c.get("rank", 0)
            row["fitness"] = float(c.get("fitness", 0.0))
            results.append(row)

        logger.info(
            "Evaluated %d candidates (%.1f%% passed data gate)",
            len(results),
            100.0 * sum(1 for r in results if not r.get("error")) / len(results)
            if results
            else 0.0,
        )
        return pd.DataFrame(results)
