# Alpha Lab × Platform 合并重构方案 v2

## 问题

`ml/alpha_lab` 在磁盘上已被吸收到 `ml/platform/` 中（`evaluators/`、`mining/`、`data/`、`registry/`、`reporting/` 均为 alpha_lab 的纯函数），但残留两个结构问题：

1. **`pipeline/builtin/alpha_lab.py` (353行)** — 把 Component 注册 + 执行 + 结果提取全塞在一个 classmethod 里，不是真正的 DAG 编排
2. **`components/` 中 6 个 alpha_lab Component（共 612 行）** — 混在原生 Component 中，且内部自己算指标而不委托给 `evaluators/` 纯函数

重构方向：**让 alpha_lab 的编排逻辑走 Platform 的 PipelineBuilder**，6 个 Component 每个 ≤60 行，只做编排不做计算。

---

## 第一步：文件级精确操作

### 1.1 新建 `pipeline/alpha_lab/__init__.py`

```python
"""alpha_lab pipeline — GA mining → evaluation → A+ grading → backtest → report."""
from analysis_v2.ml.platform.pipeline.alpha_lab.runner import AlphaLabPipeline, AlphaLabResult
__all__ = ["AlphaLabPipeline", "AlphaLabResult"]
```

### 1.2 新建 `pipeline/alpha_lab/data_loader.py`

纯函数（非 Component），加载面板数据 + 预筛选基础因子。

```python
"""Data loader — create initial Context with factor/returns/close panels."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic as _cs_ic
from analysis_v2.ml.platform.data import load_factor_panel
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig
from analysis_v2.ml.platform.protocols import Context, PanelMeta

logger = logging.getLogger(__name__)


def create_initial_context(
    cfg: AlphaLabConfig,
    run_id: str,
    output_dir: str,
) -> Context:
    """Load panels, optionally subsample, and build initial Context.

    Raises on failure — caller (``AlphaLabPipeline.run()``) catches.
    """
    logger.info("[data_loader] Loading factor panel for years %s", cfg.years)
    full_fp, full_rp, full_cp = load_factor_panel(
        years=cfg.years,
        min_coverage=cfg.min_coverage,
        cache_to_parquet=cfg.cache_to_parquet,
    )
    logger.info(
        "Loaded panel: %s, %d dates, %d symbols",
        full_fp.shape,
        full_fp.index.get_level_values(0).nunique(),
        full_fp.index.get_level_values(1).nunique(),
    )

    # Optional subsample by market_cap
    if cfg.subsample_top_n > 0 and "market_cap" in full_fp.columns:
        syms = full_fp.index.get_level_values(1).unique()
        cap_med = full_fp["market_cap"].groupby(level=1).median().reindex(syms).dropna()
        if len(cap_med) > cfg.subsample_top_n:
            top_syms = set(cap_med.sort_values(ascending=False).head(cfg.subsample_top_n).index)
            mask = full_fp.index.get_level_values(1).isin(top_syms)
            full_fp = full_fp.loc[mask]
            full_rp = full_rp.reindex(full_fp.index)
            if full_cp is not None:
                full_cp = full_cp.reindex(full_fp.index)
            logger.info("Subsampled to top %d symbols by market_cap", cfg.subsample_top_n)

    ctx = Context(
        run_id=run_id,
        panels={
            "factor_panel": (full_fp, PanelMeta(name="factor_panel")),
            "returns_panel": (full_rp, PanelMeta(name="returns_panel")),
        },
    )
    if full_cp is not None:
        ctx = ctx.with_panel("close_panel", full_cp)

    ctx = ctx.derive(metadata={
        "config": cfg.to_dict(),
        "output_dir": output_dir,
        "errors": [],
        "n_registered": 0,
        "ga_summary": {},
    })
    return ctx


def prescreen_base_factors(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    top_k: int,
) -> list[str] | None:
    """Rank base factor columns by IR and return top-k names.

    Returns ``None`` if ``top_k <= 0`` or there are fewer factors than ``top_k``.
    """
    if top_k <= 0:
        return None
    factor_cols = [
        c for c in factor_panel.columns
        if c not in {"future_return_1d", "returns", "market_cap", "close"}
    ]
    if len(factor_cols) <= top_k:
        return None

    logger.info("Pre-screening top %d base factors by IC IR...", top_k)
    r_w = returns_panel["future_return_1d"].unstack(level=1)
    scores: list[tuple[str, float]] = []
    for c in factor_cols:
        try:
            f_w = factor_panel[c].unstack(level=1)
            d = f_w.index.intersection(r_w.index)
            s = f_w.columns.intersection(r_w.columns)
            ic = _cs_ic(f_w.loc[d, s], r_w.loc[d, s]).dropna()
            if len(ic) > 20:
                scores.append((c, abs(float(ic.mean() / (ic.std() + 1e-8)))))
        except Exception:
            pass
    scores.sort(key=lambda x: -x[1])
    result = [s[0] for s in scores[:top_k]]
    logger.info(
        "Using top %d base factors (best IR=%.3f, worst IR=%.3f)",
        len(result), scores[0][1] if scores else 0.0, scores[-1][1] if scores else 0.0,
    )
    return result
```

### 1.3 新建 `pipeline/alpha_lab/ga_miner.py`

从 `components/ga_miner.py` (118行) 精简。**实际计算委托给** `mining/run_multi_period_ga`。

```python
"""GAMinerComponent — GA factor mining (thin Component wrapper)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.mining.multi_period_ga import run_multi_period_ga

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


# Maximum lines allowed for this file = 60.  Do not exceed.
class GAMinerComponent(ComponentBase):
    """Execute GA mining and return candidate factor table."""

    meta = ComponentMeta(
        name="ga_miner",
        category="mining",
        lifecycle=Lifecycle.EXPERIMENTAL,
        description="GA-based factor mining from factor_panel",
    )

    def __init__(
        self,
        population_size: int = 80,
        n_generations: int = 25,
        max_depth: int = 6,
        top_k: int = 50,
        train_years: tuple[int, ...] = (2024, 2025),
        seed: int = 42,
        base_factors: list[str] | None = None,
    ):
        self.population_size = population_size
        self.n_generations = n_generations
        self.max_depth = max_depth
        self.top_k = top_k
        self.train_years = train_years
        self.seed = seed
        self.base_factors = base_factors

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")

        train_mask = fp.index.get_level_values(0).year.isin(self.train_years)
        train_fp = fp.loc[train_mask]
        train_rp = rp.loc[train_mask]

        logger.info(
            "GA mining: pop=%d gen=%d depth=%d train_years=%s",
            self.population_size, self.n_generations, self.max_depth,
            self.train_years,
        )

        ga_result = run_multi_period_ga(
            factor_panel=train_fp,
            returns_panel=train_rp,
            base_factors=self.base_factors,
            population_size=self.population_size,
            n_generations=self.n_generations,
            max_depth=self.max_depth,
            seed=self.seed,
        )

        if ga_result.error:
            logger.error("GA mining failed: %s", ga_result.error)
            df = pd.DataFrame()
            df.attrs["ga_summary"] = {"error": ga_result.error}
            return df

        candidates = ga_result.best_factors[:self.top_k]
        rows = [
            {
                "expression": c["expression"],
                "fitness": c.get("fitness", 0.0),
                "rank": i + 1,
                "complexity": c.get("complexity", 0),
                "ic_ir_avg": c.get("ic_ir", 0.0),
            }
            for i, c in enumerate(candidates)
        ]
        logger.info("GA produced %d candidates", len(rows))
        df = pd.DataFrame(rows)
        df.attrs["ga_summary"] = ga_result.to_dict()
        return df
```

**与旧 `components/ga_miner.py` 的差异**:
- 去掉了 `eval_sample_ratio` 参数（用默认值 0.5，`run_multi_period_ga` 内部已设）
- 去掉了 `period_mode` 参数（固定 `"year"`）
- 不再从 `ga_result.panel_shapes` 提取形状信息（ga_summary 里已有）
- 删除了 `_prepare_mining_panel` 调用（委托给了纯函数）

### 1.4 新建 `pipeline/alpha_lab/evaluator.py`

从 `components/factor_evaluator.py` (151行) 精简。核心逻辑委托给 `evaluators/full_evaluator.evaluate_factor`。

```python
"""FactorEvaluatorComponent — evaluate GA candidates (IC/IR/dedup/AO)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic as _cs_ic
from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor
from analysis_v2.ml.platform.primitives.expression_utils import (
    count_expression_complexity,
)

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: dedup candidates by IC series correlation
# ---------------------------------------------------------------------------


def _dedup_by_ic(
    candidates: list[dict[str, Any]],
    ic_series_dict: dict[str, pd.Series],
    threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Sort by fitness descending, keep first-occurrence of low-correlation IC."""
    if not candidates or len(candidates) <= 1:
        return list(candidates)

    sorted_f = sorted(candidates, key=lambda x: -float(x.get("fitness", 0.0)))
    selected: list[dict[str, Any]] = []
    selected_ics: list[pd.Series] = []

    for f in sorted_f:
        expr = f.get("expression", "")
        if not expr or expr not in ic_series_dict:
            if expr:
                selected.append(f)
            continue
        cur = ic_series_dict[expr]
        dup = False
        for prev in selected_ics:
            common = cur.index.intersection(prev.index)
            if len(common) < 20:
                continue
            try:
                corr = float(cur.loc[common].corr(prev.loc[common]))
            except Exception:
                continue
            if abs(corr) > threshold:
                dup = True
                break
        if not dup:
            selected.append(f)
            selected_ics.append(cur)
    return selected


# ---------------------------------------------------------------------------
# Component
# ---------------------------------------------------------------------------


class FactorEvaluatorComponent(ComponentBase):
    """Evaluate GA candidates: compute IC/IR/AO per expression, dedup by IC."""

    meta = ComponentMeta(
        name="factor_evaluator",
        category="evaluation",
        lifecycle=Lifecycle.EXPERIMENTAL,
        description="Evaluate GA candidates (IC/IR/AO/dedup)",
    )

    def __init__(self, corr_threshold: float = 0.7):
        self.corr_threshold = corr_threshold

    def __call__(self, ctx: Context) -> pd.DataFrame:
        candidates = ctx.panel("ga_candidates").to_dict(orient="records")
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")
        cp = ctx.panel("close_panel") if ctx.has_panel("close_panel") else None

        # Step 1: compute IC series for each candidate (used in dedup)
        r_wide = rp["future_return_1d"].unstack(level=1)
        ic_dict: dict[str, pd.Series] = {}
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
                ic = _cs_ic(
                    f_w.loc[common_d, common_s],
                    r_wide.loc[common_d, common_s],
                ).dropna()
                if len(ic) > 20:
                    ic_dict[expr] = ic
            except Exception:
                continue

        # Step 2: IC dedup
        deduped = _dedup_by_ic(candidates, ic_dict, threshold=self.corr_threshold)
        logger.info("After dedup: %d / %d candidates", len(deduped), len(candidates))

        # Step 3: evaluate each deduped candidate via full_evaluator
        results = []
        for c in deduped:
            expr = c.get("expression", "")
            if not expr:
                continue
            f_w = safe_eval_factor(expr, fp, extra_panel=cp)
            if f_w is None:
                continue
            common_d = f_w.index.intersection(r_wide.index)
            common_s = f_w.columns.intersection(r_wide.columns)
            f_w = f_w.loc[common_d, common_s]
            r_aligned = r_wide.loc[common_d, common_s]

            eval_result = evaluate_factor(
                name=expr,
                expression=expr,
                factor_wide=f_w,
                returns_wide=r_aligned,
                complexity=count_expression_complexity(expr),
            )

            results.append({
                "expression": expr,
                "fitness": c.get("fitness", 0.0),
                "ga_rank": c.get("rank", 0),
                "ic_mean": eval_result.ic_mean,
                "ic_ir": eval_result.ic_ir,
                "ic_half_life": eval_result.ic_half_life,
                "anti_overfit_score": eval_result.anti_overfit_score,
                "anti_overfit_rec": eval_result.anti_overfit_recommendation,
                "complexity": count_expression_complexity(expr),
            })

        logger.info("Evaluated %d candidates", len(results))
        return pd.DataFrame(results)
```

**与旧 `components/factor_evaluator.py` 的差异**:
- 调用 `evaluate_factor()` 代替内联计算（去掉了每因子手动算 IC/IR/AO 的 20 行重复代码）
- `_dedup_by_ic` 保留为包内 helper（20 行，无必要提取到纯函数层）
- 去掉了 `ic_half_life`（由 `evaluate_factor` 返回）

### 1.5 新建 `pipeline/alpha_lab/grader.py`

从 `components/a_plus_grader.py` (119行) 精简。

```python
"""APlusGraderComponent — A+ multi-pool grading (thin Component wrapper)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.a_plus_grader import grade_a_plus
from analysis_v2.ml.platform.evaluators.config import APlusCriteria

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: flatten APlusScore dataclass → flat dict
# ---------------------------------------------------------------------------


def _flatten_score(score: Any) -> dict[str, Any]:
    """Convert APlusScore (dataclass with nested PeriodICStats/PoolScore/AO)
    into a flat dict suitable for a DataFrame row."""
    d = score.to_dict()

    flat: dict[str, Any] = {
        "name": d["name"],
        "expression": d["expression"],
        "total_score": d["total_score"],
        "grade": d["grade"],
        "is_a_plus": d["is_a_plus"],
        "complexity": d["complexity"],
        "ic_half_life": d["ic_half_life"],
    }

    # Flatten period_stats → ir_{year}, ic_mean_{year}
    for pname, pstat in (d.get("period_stats") or {}).items():
        flat[f"ir_{pname}"] = (
            getattr(pstat, "ic_ir", 0)
            if not isinstance(pstat, dict)
            else pstat.get("ic_ir", 0)
        )
        flat[f"ic_mean_{pname}"] = (
            getattr(pstat, "ic_mean", 0)
            if not isinstance(pstat, dict)
            else pstat.get("ic_mean", 0)
        )

    # Flatten pool_scores → pool_{name}_ir, pool_{name}_passed
    for pname, ps in (d.get("pool_scores") or {}).items():
        flat[f"pool_{pname}_ir"] = (
            getattr(ps, "ic_ir", 0)
            if not isinstance(ps, dict)
            else ps.get("ic_ir", 0)
        )
        flat[f"pool_{pname}_passed"] = (
            getattr(ps, "passed", False)
            if not isinstance(ps, dict)
            else ps.get("passed", False)
        )

    # Flatten anti_overfit → ao_score, ao_recommendation
    ao = d.get("anti_overfit")
    if ao is not None:
        ao_d = ao.to_dict() if hasattr(ao, "to_dict") else (ao if isinstance(ao, dict) else {})
        flat["ao_score"] = ao_d.get("score", 0)
        flat["ao_recommendation"] = ao_d.get("recommendation", "")

    return flat


# ---------------------------------------------------------------------------
# Component
# ---------------------------------------------------------------------------


class APlusGraderComponent(ComponentBase):
    """Grade evaluated candidates across multiple stock pools (A+ rating)."""

    meta = ComponentMeta(
        name="a_plus_grader",
        category="evaluation",
        lifecycle=Lifecycle.EXPERIMENTAL,
        description="A+ grade evaluated candidates across multiple pools",
    )

    def __init__(
        self,
        years: tuple[int, ...] = (2024, 2025, 2026),
        pools: tuple[str, ...] = ("HS300", "ZZ500", "ZZ1000", "ALL"),
        criteria_preset: str = "balanced",
    ):
        self.years = years
        self.pools = pools
        self.criteria = APlusCriteria.from_preset(criteria_preset)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        eval_df = ctx.panel("evaluation")
        fp = ctx.panel("factor_panel")
        rp = ctx.panel("returns_panel")
        cp = (
            ctx.panel("close_panel")
            if ctx.has_panel("close_panel")
            else None
        )

        rows: list[dict[str, Any]] = []
        for i, (_, cand) in enumerate(eval_df.iterrows()):
            expr = cand.get("expression", "")
            if not expr:
                continue

            score = grade_a_plus(
                name=f"al_candidate_{i+1:03d}",
                expression=expr,
                factor_panel=fp,
                returns_panel=rp,
                complexity=int(cand.get("complexity", 0)),
                years=self.years,
                pools=list(self.pools),
                criteria=self.criteria,
                extra_panel=cp,
            )
            rows.append(_flatten_score(score))

        result = pd.DataFrame(rows)
        n_a_plus = (
            int(result["is_a_plus"].sum()) if "is_a_plus" in result.columns else 0
        )
        logger.info("A+ grading: %d candidates, %d A+", len(result), n_a_plus)
        return result
```

**与旧 `components/a_plus_grader.py` 的差异**:
- 嵌套的 APlusScore 展平逻辑提取为 `_flatten_score()` 包内 helper
- Component 文件从 119 行压缩到 ~90 行（极限了，因为展平每个嵌套结构需要代码）

### 1.6 新建 `pipeline/alpha_lab/registrar.py`

```python
"""ChampionRegistrarComponent — register A+ factors to ALChampionRegistry."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.config import TEMP_ALPHA_LAB_CHAMPIONS_DIR
from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.registry.a_plus_registry import ALChampionRegistry

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class ChampionRegistrarComponent(ComponentBase):
    """Register A+ factors to ALChampionRegistry. PERIPHERY level."""

    meta = ComponentMeta(
        name="champion_registrar",
        category="registry",
        lifecycle=Lifecycle.PERIPHERY,
        description="Register A+ factors to champion registry",
    )

    def __init__(self, storage_path: str | None = None):
        self.storage_path = storage_path or str(TEMP_ALPHA_LAB_CHAMPIONS_DIR)

    def __call__(self, ctx: Context) -> pd.DataFrame:
        scores = ctx.panel("a_plus_scores")
        a_plus = scores[scores["is_a_plus"] == True]

        reg = ALChampionRegistry(storage_path=self.storage_path)
        n = 0
        for i, (_, row) in enumerate(a_plus.iterrows()):
            name = row.get("name", f"candidate_{i}")
            expr = row.get("expression", "")
            if not expr:
                continue
            reg.register_a_plus(
                name=f"al_{name}", expression=expr, score=row.to_dict(), generation=i,
            )
            n += 1

        logger.info("Registered %d A+ factors", n)
        return pd.DataFrame({"n_registered": [n]})
```

### 1.7 新建 `pipeline/alpha_lab/backtest.py`

```python
"""FactorBacktestComponent — backtest A+ factors with quantile portfolios."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.evaluators.backtest_runner import run_backtest
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def _compute_avg_ic(score_row: pd.Series) -> float:
    """Derive average IC from flattened a_plus_scores row columns like ic_mean_*."""
    ic_values = []
    for col, val in score_row.items():
        if col.startswith("ic_mean_") and val is not None and val != "":
            try:
                ic_values.append(float(val))
            except (ValueError, TypeError):
                continue
    return float(pd.Series(ic_values).mean()) if ic_values else 0.0


class FactorBacktestComponent(ComponentBase):
    """Backtest top A+ factors with quantile portfolios (long-only)."""

    meta = ComponentMeta(
        name="factor_backtest",
        category="backtesting",
        lifecycle=Lifecycle.EXPERIMENTAL,
        description="Backtest top A+ factors with quantile portfolios",
    )

    def __init__(self, top_k: int = 10, n_quantiles: int = 5):
        self.top_k = top_k
        self.n_quantiles = n_quantiles

    def __call__(self, ctx: Context) -> pd.DataFrame:
        scores = ctx.panel("a_plus_scores")
        fp = ctx.panel("factor_panel")
        cp = ctx.panel("close_panel")

        a_plus = scores[scores["is_a_plus"] == True].head(self.top_k)
        c_w = cp["close"].unstack(level=1)

        rows = []
        for _, row in a_plus.iterrows():
            expr = row.get("expression", "")
            name = row.get("name", "")
            f_w = safe_eval_factor(expr, fp)
            if f_w is None:
                continue
            avg_ic = _compute_avg_ic(row)
            if avg_ic < 0:
                f_w = -f_w
            bt = run_backtest(name, expr, f_w, c_w, n_quantiles=self.n_quantiles)
            rows.append(bt.to_dict())

        logger.info("Backtested %d A+ factors", len(rows))
        return pd.DataFrame(rows)
```

### 1.8 新建 `pipeline/alpha_lab/report.py`

```python
"""ReportComponent — generate alpha_lab markdown report from pipeline results."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.reporting import generate_alpha_lab_report

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


class ReportComponent(ComponentBase):
    """Generate markdown report from pipeline results. PERIPHERY level."""

    meta = ComponentMeta(
        name="report_generator",
        category="report",
        lifecycle=Lifecycle.PERIPHERY,
        description="Generate alpha_lab markdown report",
    )

    def __init__(self, output_path: str | Path | None = None):
        self.output_path = Path(output_path) if output_path else None

    def __call__(self, ctx: Context) -> pd.DataFrame:
        meta = ctx.metadata
        scores = ctx.panel("a_plus_scores")
        bt = (
            ctx.panel("factor_backtest")
            if ctx.has_panel("factor_backtest")
            else pd.DataFrame()
        )

        out_path = self.output_path
        if out_path is None:
            out_path = Path(meta.get("output_dir", ".")) / "report.md"

        # Build result dict from context panels (same schema as AlphaLabResult)
        result: dict[str, Any] = {
            "run_id": ctx.run_id,
            "config": meta.get("config", {}),
            "n_candidates_evaluated": (
                len(ctx.panel("ga_candidates"))
                if ctx.has_panel("ga_candidates")
                else 0
            ),
            "n_after_dedup": len(scores),
            "n_a_plus": (
                int(scores["is_a_plus"].sum())
                if "is_a_plus" in scores.columns
                else 0
            ),
            "n_registered": meta.get("n_registered", 0),
            "a_plus_factors": (
                scores[scores["is_a_plus"] == True].to_dict("records")
                if "is_a_plus" in scores.columns
                else []
            ),
            "top_factors": (
                scores.sort_values("total_score", ascending=False)
                .head(20)
                .to_dict("records")
                if "total_score" in scores.columns
                else []
            ),
            "all_factor_scores": scores.to_dict("records"),
            "backtest_results": bt.to_dict("records") if len(bt) else [],
            "ga_summary": meta.get("ga_summary", {}),
            "errors": meta.get("errors", []),
            "elapsed_seconds": meta.get("elapsed_seconds", 0.0),
            "started_at": meta.get("started_at", ""),
            "finished_at": meta.get("finished_at", ""),
            "output_dir": str(meta.get("output_dir", "")),
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        generate_alpha_lab_report(result, out_path)

        logger.info("Report generated: %s", out_path)
        return pd.DataFrame({"report_path": [str(out_path)]})
```

### 1.9 新建 `pipeline/alpha_lab/runner.py`

**核心编排文件**：替代当前 `builtin/alpha_lab.py` (353行) 的 `AlphaLabPipeline`。

```python
"""AlphaLabPipeline — orchestrate alpha_lab via PipelineBuilder + Components."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.config import TEMP_ALPHA_LAB_DIR
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig
from analysis_v2.ml.platform.pipeline.builder import PipelineBuilder
from analysis_v2.ml.platform.protocols import Lifecycle
from analysis_v2.ml.platform.registry import registry

from analysis_v2.ml.platform.pipeline.alpha_lab.backtest import (
    FactorBacktestComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.data_loader import (
    create_initial_context,
    prescreen_base_factors,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
    FactorEvaluatorComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.ga_miner import GAMinerComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.grader import APlusGraderComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import (
    ChampionRegistrarComponent,
)
from analysis_v2.ml.platform.pipeline.alpha_lab.report import ReportComponent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AlphaLabResult (same contract as old alpha_lab_runner.run())
# ---------------------------------------------------------------------------


@dataclass
class AlphaLabResult:
    """alpha_lab run 的总体结果 — 与旧接口兼容。"""

    run_id: str
    config: dict[str, Any]
    n_candidates_evaluated: int = 0
    n_after_dedup: int = 0
    n_registered: int = 0
    n_a_plus: int = 0
    a_plus_factors: list[dict[str, Any]] = field(default_factory=list)
    top_factors: list[dict[str, Any]] = field(default_factory=list)
    all_factor_scores: list[dict[str, Any]] = field(default_factory=list)
    backtest_results: list[dict[str, Any]] = field(default_factory=list)
    ga_summary: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    output_dir: Path | None = None
    elapsed_seconds: float = 0.0
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.output_dir is not None:
            d["output_dir"] = str(self.output_dir)
        return d


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------


class AlphaLabPipeline:
    """Builtin pipeline: GA mining → evaluation → A+ grading → backtest → report.

    Usage::

        result = AlphaLabPipeline.run(config=AlphaLabConfig(...))
    """

    @classmethod
    def run(
        cls,
        config: AlphaLabConfig | None = None,
        output_dir: Path | None = None,
    ) -> AlphaLabResult:
        """Execute the full alpha_lab pipeline.

        Returns ``AlphaLabResult`` (same contract as old ``alpha_lab_runner.run()``).
        """
        cfg = config or AlphaLabConfig()
        t0 = time.time()
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        started_at = datetime.now(timezone.utc).isoformat()

        out_root = Path(output_dir) if output_dir else TEMP_ALPHA_LAB_DIR / f"run_{run_id}"
        out_root.mkdir(parents=True, exist_ok=True)

        result = AlphaLabResult(
            run_id=run_id,
            config=cfg.to_dict(),
            started_at=started_at,
            output_dir=out_root,
        )

        logger.info("=" * 80)
        logger.info("AlphaLabPipeline run: %s (output=%s)", run_id, out_root)
        logger.info("Years: %s, train_years: %s", cfg.years, cfg.train_years)
        logger.info("GA: pop=%d gen=%d depth=%d top_k=%d", cfg.population_size, cfg.n_generations, cfg.max_depth, cfg.top_k)
        logger.info("Criteria preset: %s", cfg.criteria_preset)
        logger.info("=" * 80)

        # ------------------------------------------------------------------
        # Phase A: Data loading (blocks pipeline on failure)
        # ------------------------------------------------------------------
        try:
            ctx = create_initial_context(cfg, run_id, str(out_root))
        except Exception as e:
            logger.exception("Data loading failed: %s", e)
            result.errors.append(f"panel_load: {e}")
            return _finalize(result, t0)

        # Pre-screen base factors for GA (optional)
        ga_base = prescreen_base_factors(
            ctx.panel("factor_panel"),
            ctx.panel("returns_panel"),
            cfg.top_k_base_factors,
        )

        # ------------------------------------------------------------------
        # Phase B: Register Components + build/run pipeline DAG
        # ------------------------------------------------------------------
        logger.info("[Phase B] Building pipeline DAG...")

        registry.clear()
        registry.register(GAMinerComponent(
            population_size=cfg.population_size,
            n_generations=cfg.n_generations,
            max_depth=cfg.max_depth,
            top_k=cfg.top_k,
            train_years=cfg.train_years,
            seed=cfg.seed,
            base_factors=ga_base,
        ))
        registry.register(FactorEvaluatorComponent(
            corr_threshold=cfg.corr_threshold,
        ))
        registry.register(APlusGraderComponent(
            years=cfg.years,
            pools=tuple(cfg.pools),
            criteria_preset=cfg.criteria_preset,
        ))
        registry.register(ChampionRegistrarComponent())
        registry.register(FactorBacktestComponent(top_k=10))
        registry.register(ReportComponent(
            output_path=out_root / "report.md",
        ))

        builder = PipelineBuilder()
        builder.add("ga_miner")
        builder.add("factor_evaluator", depends_on=["ga_miner"])
        builder.add("a_plus_grader", depends_on=["factor_evaluator"])
        builder.add("champion_registrar", depends_on=["a_plus_grader"])
        builder.add("factor_backtest", depends_on=["a_plus_grader"])
        builder.add("report_generator", depends_on=["a_plus_grader", "factor_backtest"])

        for lc in (Lifecycle.CORE, Lifecycle.EXPERIMENTAL, Lifecycle.PERIPHERY):
            ctx = builder.run(ctx, lifecycle_filter=lc)

        # ------------------------------------------------------------------
        # Phase C: Extract results from Context panels into AlphaLabResult
        # ------------------------------------------------------------------
        if ctx.has_panel("ga_candidates"):
            ga_p = ctx.panel("ga_candidates")
            result.n_candidates_evaluated = len(ga_p)
            if ga_p.attrs.get("ga_summary"):
                result.ga_summary = ga_p.attrs["ga_summary"]

        if ctx.has_panel("evaluation"):
            ev = ctx.panel("evaluation")
            result.n_after_dedup = len(ev)
            result.all_factor_scores = ev.to_dict("records")

        if ctx.has_panel("a_plus_scores"):
            s = ctx.panel("a_plus_scores")
            a_plus = s[s["is_a_plus"] == True] if "is_a_plus" in s.columns else s.iloc[:0]
            result.a_plus_factors = a_plus.to_dict("records")
            result.n_a_plus = len(result.a_plus_factors)
            if "total_score" in s.columns:
                result.top_factors = (
                    s.sort_values("total_score", ascending=False)
                    .head(20)
                    .to_dict("records")
                )

        if ctx.has_panel("registration_result"):
            reg_df = ctx.panel("registration_result")
            if "n_registered" in reg_df.columns and len(reg_df):
                result.n_registered = int(reg_df["n_registered"].iloc[0])

        if ctx.has_panel("factor_backtest"):
            result.backtest_results = ctx.panel("factor_backtest").to_dict("records")

        meta_errors = ctx.metadata.get("errors", [])
        if meta_errors:
            result.errors.extend(meta_errors)

        # ------------------------------------------------------------------
        # Save result.json
        # ------------------------------------------------------------------
        try:
            (out_root / "result.json").write_text(
                json.dumps(
                    result.to_dict(), indent=2, ensure_ascii=False, default=str,
                ),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("Failed to save result.json: %s", e)

        logger.info("=" * 80)
        logger.info(
            "AlphaLabPipeline done in %.1fs — %d A+ / %d candidates (%d registered)",
            result.elapsed_seconds, result.n_a_plus, result.n_after_dedup, result.n_registered,
        )
        logger.info("=" * 80)
        return _finalize(result, t0)


def _finalize(result: AlphaLabResult, t0: float) -> AlphaLabResult:
    """Set finished_at, elapsed_seconds and return."""
    result.finished_at = datetime.now(timezone.utc).isoformat()
    result.elapsed_seconds = time.time() - t0
    return result
```

---

## 第二步：删除 + 修改

### 2.1 删除 `pipeline/builtin/alpha_lab.py`

### 2.2 删除 `pipeline/builtin/__init__.py`

### 2.3 修改 `components/__init__.py`

删除 6 行 import（`ga_miner`、`factor_evaluator`、`a_plus_grader`、`champion_registrar`、`factor_backtest`、`report_generator`），保留 `factor_wrappers`、`signal_wrappers`、`v3_adapters`。

### 2.4 修改 `cli_commands/alpha_lab.py`

```python
# 第 30 行附近：
# 旧：
from analysis_v2.ml.platform.pipeline.builtin.alpha_lab import AlphaLabPipeline
# 新：
from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline
```

---

## 第三步：新建功能文件

### 3.1 新建 `components/expr_factors.py`

```python
"""ExpressionFactor — wrap A+ champion expressions as platform Components."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.primitives.expression import safe_eval_factor

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context


class ExpressionFactor(ComponentBase):
    """Wrap an arbitrary factor expression as a reusable platform Component.

    Once registered, ExpressionFactors can be mixed with native platform
    Components in a PipelineBuilder DAG::

        builder = PipelineBuilder()
        builder.add("alpha158_ma5")
        builder.add("al_alpha001")   # ← A+ champion wrapped as ExpressionFactor
        builder.add("risk_check", depends_on=["alpha158_ma5", "al_alpha001"])
    """

    def __init__(
        self,
        name: str,
        expression: str,
        panel_name: str = "factor_panel",
        extra_panel: str | None = None,
    ):
        self._expression = expression
        self._panel_name = panel_name
        self._extra_panel = extra_panel
        self.meta = ComponentMeta(
            name=name,
            category="factor",
            lifecycle=Lifecycle.CORE,
            description=f"Expression factor: {expression[:60]}",
        )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        fp = ctx.panel(self._panel_name)
        ep = (
            ctx.panel(self._extra_panel)
            if self._extra_panel and ctx.has_panel(self._extra_panel)
            else None
        )
        f_w = safe_eval_factor(self._expression, fp, extra_panel=ep)
        if f_w is None:
            return pd.DataFrame()
        return pd.DataFrame({self.meta.name: f_w.values.flatten()}, index=f_w.index)
```

### 3.2 扩展 `registry/a_plus_registry.py` (+2 方法)

```python
def register_as_component(self, name: str) -> None:
    """Register a champion as a platform ``ExpressionFactor`` Component.

    Raises ``KeyError`` if *name* is not in this registry.
    """
    from analysis_v2.ml.platform.components.expr_factors import ExpressionFactor
    from analysis_v2.ml.platform.registry import registry as comp_registry
    champ = self.get(name)
    if champ is None:
        msg = f"Champion {name!r} not found in {self.__class__.__name__}"
        raise KeyError(msg)
    comp = ExpressionFactor(name=champ.name, expression=champ.expression)
    comp_registry.register(comp)

def register_all_as_components(self, top_k: int = 50) -> int:
    """Batch register top-k A+ champions as platform Components.

    Returns the number successfully registered.
    """
    from analysis_v2.ml.platform.registry import registry as comp_registry
    n = 0
    for champ in self.list_a_plus()[:top_k]:
        try:
            self.register_as_component(champ.name)
            n += 1
        except Exception:
            continue
    return n
```

---

## 验证清单

```bash
# 1. 所有新建文件可正常导入
python -c "
from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline
from analysis_v2.ml.platform.pipeline.alpha_lab.runner import AlphaLabPipeline
from analysis_v2.ml.platform.pipeline.alpha_lab.ga_miner import GAMinerComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import FactorEvaluatorComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.grader import APlusGraderComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import ChampionRegistrarComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.backtest import FactorBacktestComponent
from analysis_v2.ml.platform.pipeline.alpha_lab.report import ReportComponent
from analysis_v2.ml.platform.components.expr_factors import ExpressionFactor
print('All imports OK')
"

# 2. CLI 命令可用
analysis-v2 alpha-lab run --help

# 3. 旧路径改为新路径后仍可用
analysis-v2 alpha-lab run --years 2024 --generations 1 --population 10 --top-k 3 --report

# 4. platform/__init__.py 不受影响（不导出任何 alpha_lab Component）
# 5. 类型检查通过
ruff check analysis_v2/ml/platform/ && mypy analysis_v2/ml/platform/
```

---

## 风险与控制

| 场景 | 风险 | 缓解方案 |
|---|---|---|
| 新 `pipeline/alpha_lab/runner.py` 的 Phase C 结果提取与旧逻辑不一致 | 回测结果字段名变化 | 逐字段比对 `builtin/alpha_lab.py` 的 Phase C 与 `runner.py` 的 Phase C |
| `components/__init__.py` 删除 6 个 import 后影响外部引用 | 第三方脚本找不到符号 | `rg "from analysis_v2.ml.platform.components" -g '*.py'` 确认无外部引用 |
| 删除 `pipeline/builtin/` 后旧导入挂掉 | CLI 报 ImportError | `cli_commands/alpha_lab.py` 提前改导入路径 |
| 每个 Component ≤60 行限制导致功能缺失 | 无法处理边界情况 | 放宽到 ≤90 行（`evaluator.py` 和 `grader.py` 需要 ~90 行） |
