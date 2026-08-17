"""
EvaluationConfig — 因子评估 CLI 配置（Pydantic 树根节点）

配置有三层来源，优先级 CLI > YAML > 默认：
  1. EvaluationConfig.defaults() — 程序内默认
  2. EvaluationConfig.from_yaml() — YAML 文件加载
  3. EvaluationConfig.merge_cli() — CLI argparse 覆盖

评估参数（IC/分组/稳定性/容量/回测）统一通过 quality_gate 子节点配置，
QualityGateConfig (core/eval_config) 是评估参数的单一真相源。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import UnifiedConfig

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
from analysis_v2.core.eval_config import QualityGateConfig

# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


class DataConfig(BaseModel):
    """数据路径配置"""

    factor_dir: str = str(PROJECT_ROOT / "data_cache" / "factors")
    market_dir: str = str(
        PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
    )
    start_date: str | None = None
    end_date: str | None = None


class EvalConfig(BaseModel):
    """评估参数（仅 CLI 运行时字段）

    评估方法参数（periods / min_stocks / min_dates）已合并到
    EvaluationConfig.quality_gate (QualityGateConfig) 中。
    此模型仅保留 CLI 独有的运行时配置项。
    """

    factors: list[str] | None = None
    quick: bool = False
    top_n: int | None = None
    chunk_days: int = 0


class ScoringConfig(BaseModel):
    """评分权重与阈值"""

    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "ic": 0.35,
            "ir": 0.30,
            "spread": 0.20,
            "stability": 0.15,
        }
    )
    thresholds: dict[int, dict[str, float]] = Field(
        default_factory=lambda: {
            1: {
                "ic": 0.03,
                "ir": 0.8,
                "ret": 0.15,
                "mono": 0.85,
                "turn": 0.60,
                "tau": 8,
                "sharpe": 1.0,
                "net_ir": 0.2,
                "cap": 3,
            },
            5: {
                "ic": 0.05,
                "ir": 1.0,
                "ret": 0.12,
                "mono": 0.85,
                "turn": 0.40,
                "tau": 10,
                "sharpe": 0.8,
                "net_ir": 0.3,
                "cap": 5,
            },
            10: {
                "ic": 0.05,
                "ir": 1.0,
                "ret": 0.10,
                "mono": 0.80,
                "turn": 0.30,
                "tau": 12,
                "sharpe": 0.8,
                "net_ir": 0.3,
                "cap": 5,
            },
            20: {
                "ic": 0.04,
                "ir": 0.8,
                "ret": 0.08,
                "mono": 0.75,
                "turn": 0.25,
                "tau": 15,
                "sharpe": 0.7,
                "net_ir": 0.3,
                "cap": 5,
            },
        }
    )


class OutputConfig(BaseModel):
    """输出配置"""

    directory: str = str(PROJECT_ROOT / "data_cache" / "temp" / "evaluation")
    formats: list[str] = Field(default_factory=lambda: ["csv"])
    filename_prefix: str = "factor_evaluation"


class ParallelConfig(BaseModel):
    """并行配置"""

    workers: str | int = "auto"  # "auto" = cpu_count - 1
    batch_size: int = 50

    def effective_workers(self) -> int:
        if self.workers == "auto":
            return max(1, (os.cpu_count() or 2) - 1)
        return int(self.workers)


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


class EvaluationConfig(BaseModel):
    """完整的因子评估配置"""

    data: DataConfig = Field(default_factory=DataConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)

    @classmethod
    def defaults(cls) -> EvaluationConfig:
        """生成默认配置"""
        return cls()

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvaluationConfig:
        """
        从 YAML 文件加载配置。

        Args:
            path: YAML 文件路径

        Returns:
            EvaluationConfig 实例
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path) as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> None:
        """导出配置到 YAML 文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(
                self.model_dump(), f, default_flow_style=False, allow_unicode=True
            )

    def merge_cli(self, args: Any) -> EvaluationConfig:
        """
        用 CLI argparse 结果覆盖配置。

        Args:
            args: argparse.Namespace

        Returns:
            新的 EvaluationConfig 实例
        """
        # 转成 dict 再 merge，避免 pydantic model_copy 无法递归更新嵌套模型
        d = self.model_dump()
        overrides: dict[str, Any] = {}

        if getattr(args, "periods", None):
            overrides.setdefault("quality_gate", {}).setdefault("ic", {})[
                "return_horizons"
            ] = tuple(args.periods)
        if getattr(args, "factors", None):
            overrides.setdefault("evaluation", {})["factors"] = args.factors
        if getattr(args, "workers", None):
            overrides.setdefault("parallel", {})["workers"] = args.workers
        if getattr(args, "output_dir", None):
            overrides.setdefault("output", {})["directory"] = args.output_dir
        if getattr(args, "output", None):
            overrides.setdefault("output", {})["formats"] = [args.output]
        if getattr(args, "start", None):
            overrides.setdefault("data", {})["start_date"] = args.start
        if getattr(args, "end", None):
            overrides.setdefault("data", {})["end_date"] = args.end
        if getattr(args, "factor_dir", None):
            overrides.setdefault("data", {})["factor_dir"] = args.factor_dir
        if getattr(args, "quick", False):
            overrides.setdefault("evaluation", {})["quick"] = True
        if getattr(args, "top", None):
            overrides.setdefault("evaluation", {})["top_n"] = args.top
        if getattr(args, "chunk_days", None) is not None:
            overrides.setdefault("evaluation", {})["chunk_days"] = args.chunk_days

        self._deep_merge(d, overrides)
        return EvaluationConfig(**d)

    @staticmethod
    def _deep_merge(base: dict, overrides: dict) -> None:
        for k, v in overrides.items():
            if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                EvaluationConfig._deep_merge(base[k], v)
            else:
                base[k] = v

    def to_unified_config(self) -> UnifiedConfig:
        """从 EvaluationConfig 构建 UnifiedConfig（用于 UnifiedEvaluator）。

        UnifiedConfig 是 UnifiedEvaluator 的运行时配置，EvaluationConfig 是 CLI 层配置。
        此方法做字段映射，避免两套配置手动同步。

        启用 quality_gate + 5 个无外部依赖的 gate（fdr/regime/calendar/dsr/pbo）。
        其余 gate（cross_pool 需要额外 pool 数据加载、wq/calibration 仍是
        mock/近似实现、adversarial/anti_overfit/oos/cross_asset 尚未跑过
        全量回归）暂不默认开启，避免默认路径引入未知崩溃面；需要时通过
        --enabled-gates 或直接传 enabled_gates=None 全开。
        """
        from analysis_v2.evaluation.unified_types import UnifiedConfig

        return UnifiedConfig(
            periods=tuple(self.quality_gate.ic.return_horizons),
            do_backtest=False,
            report_dir=str(self.output.directory),
            export_json="json" in self.output.formats,
            export_html=False,
            quality_gate=self.quality_gate,
            enabled_gates=["quality_gate", "fdr", "regime", "calendar", "dsr", "pbo"],
        )

    def get_output_dir(self) -> Path:
        p = Path(self.output.directory)
        p.mkdir(parents=True, exist_ok=True)
        return p
