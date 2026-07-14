# Evaluation 整治技术方案（实施细则）

> 本文是 `evaluation_consolidation_plan.md` 的实施细则，落到文件、符号、命令级。
> 所有调用方数量均为 2026-07-13 实测（`grep -rn` 范围：`analysis_v2/` + `tests/` + `scripts/`）。

---

## 通用约定

### 垫片（shim）统一写法

所有旧路径保留的转发垫片用同一模板，便于阶段 6 统一检索和退役：

```python
"""[SHIM] 已迁移至 analysis_v2.evaluation.statistics.ic.neutralized_ic — 计划 v0.x 删除。"""
import warnings

warnings.warn(
    "analysis_v2.evaluation.neutralized_ic 已迁移至 "
    "analysis_v2.evaluation.statistics.ic.neutralized_ic，旧路径将在 v0.x 移除",
    DeprecationWarning,
    stacklevel=2,
)
from analysis_v2.evaluation.statistics.ic.neutralized_ic import *  # noqa: F401,F403
```

要点：
- 首行 docstring 固定以 `[SHIM]` 开头 → 阶段 6 用 `rg -l '^"""\[SHIM\]'` 一键盘点。
- 每个垫片建档到 `docs/refactor/evaluation_shim_register.md`（阶段 6 建立）。
- 类别名垫片（如 `QualityGate = QualityAnalyzer`）同样加 `[SHIM]` 注释行。

### 提交粒度

一个阶段一个（或数个）独立 commit，每个 commit 内保证 `pytest -m "not slow"` 绿。
移动文件一律 `git mv`（保留 blame 历史），移动与逻辑修改不混在同一个 commit。

### 每阶段统一验收

```bash
pytest -v -m "not slow" && ruff check . && mypy analysis_v2/
python scripts/debug/smoke_import_evaluation.py   # 阶段 0 创建，见下
```

---

## 阶段 0：机器守门（新增 2 个文件，不动业务代码）

### 0.1 新建 `tests/evaluation/test_architecture_rules.py`

用 `ast` 静态扫描（不执行 import，快且无副作用），三条规则：

```python
"""Evaluation 模块架构守门测试 — 违反分层规则即 CI 失败。"""
import ast
from pathlib import Path

EVAL_ROOT = Path(__file__).parents[2] / "analysis_v2" / "evaluation"

# 规则 1：statistics/ 与 gates/ 禁止依赖上层
FORBIDDEN_PREFIXES = (
    "analysis_v2.evaluation.reporting",
    "analysis_v2.backtesting",
    "analysis_v2.mining",
    "analysis_v2.ml",
)
# 已知例外（函数级 lazy import，见 evaluation_reorganization.md「设计决策」）
WHITELIST = {
    "gates/oos_gate.py",
    "statistics/fast_batch_evaluator.py",
}

def iter_imports(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):          # walk 覆盖函数体内的 lazy import
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Import):
            yield from (a.name for a in node.names)

def test_layer1_no_upward_imports():
    violations = []
    for sub in ("statistics", "gates"):
        for f in (EVAL_ROOT / sub).rglob("*.py"):
            rel = f.relative_to(EVAL_ROOT).as_posix()
            if rel in WHITELIST:
                continue
            for mod in iter_imports(f):
                if mod.startswith(FORBIDDEN_PREFIXES):
                    violations.append(f"{rel}: {mod}")
    assert not violations, "\n".join(violations)

# 规则 2：evaluation/ 根目录冻结（阶段 3 完成后收紧到空集）
ALLOWED_ROOT_MODULES = {
    "__init__", "_compat", "_constants", "_utils", "unified_types",
    # 以下为阶段 3 待迁出项，迁出一个删一行：
    "panel_utils", "conditional_ic", "rolling_ic", "event_study",
    "cost_adjustment", "curated_factors", "quarterly_reeval",
}

def test_no_new_root_modules():
    actual = {f.stem for f in EVAL_ROOT.glob("*.py")}
    assert actual <= ALLOWED_ROOT_MODULES, f"新增根目录模块: {actual - ALLOWED_ROOT_MODULES}"

# 规则 3：公开 API 上限
def test_public_api_cap():
    import analysis_v2.evaluation as ev
    assert len(ev.__all__) <= 20, "evaluation.__all__ 超上限，新导出请走子包路径"
```

### 0.2 新建 `scripts/debug/smoke_import_evaluation.py`

把当前全部外部调用方的 import 路径过一遍（下列各阶段的「调用方清单」即数据来源），
每阶段改完跑一次，保证没有断链。核心内容是一个 import 语句列表 + try/except 汇报。

---

## 阶段 1：入口收口

### 1a. 合并两个统一入口

**现状**：`unified/evaluator.py` 的 `FactorEval` 有 14 个静态方法（`ic`, `ir`, `ic_summary`,
`ic_decay`, `quality`, `long_short`, `significance`, `group_returns`, `compute_decay_weights`,
`decay_detector`, `neutralized_ic`, `conditional_ic`, `factor_correlation_matrix` + 私有
`_apply_fdr`），全部是对 `statistics/` 与 `core/ic_core` 的薄封装 → 它就是 statistics 的门面。

**操作**：

| # | 操作 | 命令/说明 |
|---|------|----------|
| 1 | `git mv analysis_v2/evaluation/unified/evaluator.py analysis_v2/evaluation/statistics/facade.py` | 类名 `FactorEval` 不变 |
| 2 | `statistics/__init__.py` 追加 `from .facade import FactorEval` 并入 `__all__` | 新推荐路径：`from analysis_v2.evaluation.statistics import FactorEval` |
| 3 | `unified/__init__.py` 与 `unified/evaluator.py` 改为 `[SHIM]` 垫片 | 两个文件都要留：调用方两种深度的路径都有 |
| 4 | 更新包内调用方（见下表）到新路径 | 同一 commit 完成 |

**调用方清单（import `evaluation.unified`，共 13 个源文件 + 4 个测试文件）**：

| 文件 | 处数 | 形态 |
|------|------|------|
| `cli_commands/task.py` | 1 | `from ...unified import FactorEval` |
| `cli_commands/signal_dt.py` | 1 | 同上 |
| `cli_commands/factor/_cache_cmds.py` | 1 | 函数内 |
| `cli_commands/market_report.py` | 1 | 函数内 |
| `cli_commands/doctor.py` | 1 | 提示字符串（同步改文案） |
| `cli_commands/_discover_groups.py` | 2 | 函数内 |
| `cli_commands/pipeline_cli.py` | 1 | 函数内 |
| `cli_commands/_weekly_cmds.py` | 1 | `from ...unified.evaluator import FactorEval` |
| `mining/composite_optimizer.py` | 1 | 顶层 |
| `api.py` | 4 | `from ...unified.evaluator import FactorEval`（函数内） |
| `visualization/easy_plot.py` | 1 | 顶层，`unified.evaluator` 深路径 |
| `signals/sentiment_cycle_pipeline.py` | 1 | 顶层，深路径 |
| `tests/test_factor_cache_extended.py` | 17 | 函数内 |
| `tests/test_fix_bugs.py` 等 3 个 | 各 1 | — |

### 1b. 拆 `evaluation/__init__.py`

**新建 `evaluation/_compat.py`**：承接现 `__init__.py` 中除核心 15 项外的全部导出。
结构为一张「符号 → (模块路径, 属性名)」映射表 + `resolve()` 函数：

```python
# evaluation/_compat.py
"""[SHIM] evaluation 包根的历史导出兼容层。新代码请用子包路径（见各条目注释）。"""
_COMPAT: dict[str, tuple[str, str]] = {
    # 符号: (canonical 模块, 属性)。canonical 路径就是 DeprecationWarning 里提示的路径。
    "QualityGate":  (".statistics.quality_gate", "QualityGate"),
    "FactorScorer": (".statistics.scoring", "FactorScorer"),
    "align_panels": ("analysis_v2.core.panel", "align_panels"),
    # ... 现 __init__.py 里 from .statistics import (...) 的全部 60+ 项
    # ... 现 _LAZY 字典的全部 13 项原样并入
}

def resolve(name: str):
    import importlib, warnings
    mod_path, attr = _COMPAT[name]
    warnings.warn(
        f"from analysis_v2.evaluation import {name} 已弃用，"
        f"请改用 {mod_path}.{attr}", DeprecationWarning, stacklevel=3)
    mod = importlib.import_module(mod_path, "analysis_v2.evaluation")
    return getattr(mod, attr)
```

**改写 `evaluation/__init__.py`** 为约 40 行：

- docstring = 五步流水线图（量→判→报→串）+ 每个子包一句话；
- 直接导出 15 项：`UnifiedEvaluator`, `FactorSpec`, `FactorCertificate`, `UnifiedConfig`,
  `Gate`, `GateRegistry`, `register_gate`, `GateResult`, `GateContext`, `FactorEval`,
  `OOSCertificate`, `generate_oos_certificate`, `load_protocol` 等（≤20，受规则 3 约束）;
- 末尾：`def __getattr__(name): from ._compat import resolve; return resolve(name)`。

**行为变化说明**：原来 `from .statistics import (...)` 是急切导入，拆分后这 60+ 符号变懒加载。
`import analysis_v2.evaluation` 的耗时会下降；副作用是原先 import 时就暴露的错误延迟到
首次取属性——`tests/evaluation/test_eval_backward_compat.py` 已覆盖典型旧路径，跑通即可。

### 1c. 命名去重（两项独立 commit）

**QualityGate → QualityAnalyzer**（本阶段只改类名，文件移动留给阶段 2，避免双重折腾）：

1. `statistics/quality_gate.py`：`class QualityGate` → `class QualityAnalyzer`，
   `QualityGateResult` → `QualityAnalysisResult`；文件尾追加别名
   `QualityGate = QualityAnalyzer`、`QualityGateResult = QualityAnalysisResult`（带 `[SHIM]` 注释）。
2. 更新使用点（8 个源文件）：`reporting/unified.py:269`、`gates/quality_gate.py`、
   `cli/engine.py`、`backtesting/multi_factor.py`、`cli_commands/factor/eval_by_index.py`、
   `mining/orchestrator.py`（×2）、`evaluation/README.md`、`_compat.py` 映射表。
   测试文件（5 处）经由别名继续可用，不强制改。

**evaluation/cli/ → evaluation/pipeline/**：

1. `git mv analysis_v2/evaluation/cli analysis_v2/evaluation/pipeline`；
2. 重建 `evaluation/cli/__init__.py` 为 `[SHIM]` 垫片（转发 6 个公开符号：
   `cmd_evaluate`, `EvaluationConfig`, `FactorDiscovery`, `EvaluationEngine`, `DataLoader`,
   `ReportGenerator`）；
3. 更新外部调用方 6 个文件共 17 处：`cli_commands/_discover_groups.py`(6)、
   `cli_commands/factor/_eval_cmds.py`(5)、`cli_commands/factor/_report_cmds.py`(2)、
   `cli_commands/research.py`(2)、`cli_commands/evaluation.py`(1)、`tests/test_loader_memory.py`(1)。

---

## 阶段 2：statistics/ 内部按主题成组

### 2.1 移动清单（全部 `git mv`，旧路径留 `[SHIM]` 垫片）

| 目标子包 | 迁入文件（现 `statistics/` 下） |
|---|---|
| `ic/` | `neutralized_ic.py`, `ic_stability.py`, `factor_correlation.py`, `orthogonality.py`, `factor_returns.py` +（阶段 3 迁入根目录的 `conditional_ic.py`, `rolling_ic.py`） |
| `significance/` | `fdr.py`, `dsr.py`, `thresholds.py` |
| `robustness/` | `overfitting.py`, `anti_overfit.py`, `adversarial.py`, `pbo.py`, `decay_detection.py` |
| `quality/` | `factor_quality/` → `quality/factor/`，`data_quality/` → `quality/data/`，`quality_gate.py` → `quality/analyzer.py` |
| `audit/` | `audit.py`, `batch_audit.py`, `pit_audit.py`, `trace.py`, `ledger.py`, `eval_directory.py` |
| `scoring/` | `scoring.py` → `scoring/core.py`, `temporal_scoring.py`, `pool_selection.py`, `dimension_mapping.py`, `family_map.py` |
| `calibration/` | `calibration.py` → `calibration/core.py`, `calibration_drift.py` → `calibration/drift.py` |
| 不动 | `regime/`, `composite/`, `factor_comparison/`, `_types.py`, `registry.py`, `candidate.py`, `fast_batch_evaluator.py`, `monitoring.py`, `facade.py`, 其余暂留包根 |

### 2.2 机械步骤（每个子包一轮，可拆多个 commit）

1. 建子包目录 + `__init__.py`（`__init__` 重导出该主题的公开符号 = 主题门面；
   `robustness/__init__.py` 的 docstring 必须写清四个检测器分工：
   `OverfittingDetector`=模型级 IS/OOS 交叉验证、`AntiOverfitDetector`=因子 IC 级 4 项统计检验、
   `AdversarialValidator`=数据破坏对抗检验、`pbo`=Bootstrap 回测过拟合概率）。
2. `git mv` 文件；修文件内相对导入（如 `from ._types import` → `from .._types import`）。
3. 旧路径写 `[SHIM]` 垫片。
4. `statistics/__init__.py` 的 24 条 `from .xxx import` 改指新路径——**该文件是稳定门面，
   外部经它导入的调用方零改动**。
5. 跑验收命令。

### 2.3 直连深路径的调用方

经 `statistics/__init__` 走的调用方不受影响；直连模块深路径的（如
`backtesting/multi_factor.py` → `statistics.quality_gate`、`mining/orchestrator.py`、
`cli_commands/factor/eval_by_index.py`）由垫片兜住，但应在同一阶段顺手改到新路径，
垫片只为 `scripts/` 里的研究脚本兜底。

---

## 阶段 3：根目录散件归位

| 文件 | 包内调用方 | scripts/ 调用方 | 处置 |
|---|---|---|---|
| `rolling_ic.py` | 0 | **有**（`temporal_factor_analysis.py` 等） | 移入 `statistics/ic/`，留垫片。**不能删**（scripts 在用） |
| `curated_factors.py` | 0 | **有**（`compute_top5_composite.py`、`strategy_5factor_v3.py` 等 10+ 脚本） | 移入 `statistics/scoring/`，留垫片。**不能删** |
| `conditional_ic.py` | 2 | — | 移入 `statistics/ic/`，更新调用方 + 垫片 |
| `event_study.py` | 3 | — | 移入 `statistics/`（独立主题，暂放包根），更新 `_compat` 中 3 个 lazy 条目 |
| `quarterly_reeval.py` | 1（`_compat` lazy） | — | 移入 `statistics/scoring/`，更新 `_compat` 条目 |
| `cost_adjustment.py` | 1 | — | 移入 `statistics/`，更新调用方 |
| `panel_utils.py` | 8 个源文件 + 7 个测试 | — | 已是 `core/panel` 转发层。包内 8 处改直连 `analysis_v2.core.panel`（`reporting/unified.py`、`reporting/oos_certificate.py`、`pipeline/loader.py`、`pipeline/engine.py`、`cli_commands/` 4 处），根文件保留垫片入册 |
| 根 `market_assessment/` | `cli_commands/market_4d.py` + 5 个测试 | — | `_pipeline.py`/`_presets.py` 移入 `evaluation/pipeline/market_assessment/`，更新 6 个调用方，原包留垫片 |

完成后：把 `test_architecture_rules.py` 的 `ALLOWED_ROOT_MODULES` 收紧到
`{"__init__", "_compat", "_constants", "_utils", "unified_types", "panel_utils", ...垫片名}`，
垫片退役时同步删行。

---

## 阶段 4：reporting/ 减重与维度统一

### 4.1 `evaluate_defense_alpha_theme.py`（2009 行）拆分

`cli_commands/research.py:3558` 从中导入约 15 个 `add_*_factors` 函数 + `KNOWN_BAD_DATES` +
`_load_cached_factors` —— 这部分是可复用逻辑，脚本主体（`main`/argparse/打印）才是单课题产物。

1. 可复用部分抽到 `reporting/defense_factors.py`（`add_*` 系列 + 常量 + 加载器）；
2. 脚本主体移 `scripts/research/evaluate_defense_alpha_theme.py`，改为 import 上述模块；
3. 原路径留 `[SHIM]` 垫片转发可复用符号（research.py 同步改到新路径后，垫片仅兜 scripts）。

### 4.2 `market_assessment/factor_loader.py`（1815 行）拆分

按现有职责切三块：`loader.py`（Parquet 读取与 `load_dimensions`）、`alignment.py`
（面板对齐/复权处理）、`presets.py`（`DIMENSION_FACTOR_MAP` 迁出，见 4.3）。
`four_dim_report.py`/`run_all.py` 的内部 import 同步更新，原文件留垫片。

### 4.3 维度统一（先审计后动刀）

三套现状：`statistics/dimension_mapping.py` 的 `_DIMENSIONS`（13 维）+ `_CATEGORY_DIM_MAP`、
`reporting/eight_dimensions.py` 的 `EIGHT_DIMENSIONS`、
`reporting/market_assessment/factor_loader.py` 的 `DIMENSION_FACTOR_MAP`（4 维用）。

1. **审计步（必须先做）**：写一次性脚本输出三套体系的交叉对照表
   （每个因子在三套体系里各归哪个维度），人工确认 13→8、13→4 的聚合关系是否成立、
   冲突因子逐个定归属。审计结论落到 `docs/refactor/dimension_taxonomy_audit.md`。
2. 定稿后：`statistics/scoring/dimensions.py` 作为唯一事实源——13 维清单 + 因子→维度映射 +
   两张聚合表 `AGG_13_TO_8`、`AGG_13_TO_4`；
3. `EIGHT_DIMENSIONS` / `DIMENSION_FACTOR_MAP` 改为从事实源派生的模块级视图
   （保留原变量名，消费代码零改动）。

---

## 阶段 5：证书与协议对齐

1. `unified_types.py` 模块 docstring 补三证书关系图：
   `FactorCertificate`（总证书）⊃ `OOSCertificate`（OOS 子证书）→ `CertificatePackage`（落盘打包）；
   `protocol/v1.yaml` 为阈值/口径契约（benchmark、cost、pool、statistical_tests 等）。
2. `git mv reporting/package_protocol.py protocol/package.py`（4 个类：
   `CandidatePackageManifest`, `CandidatePackage`, `CertificatePackage`, `PackageIO`）。
   调用方 3 处：`reporting/__init__.py`、`_compat.py` 映射（4 个符号）、
   `cli_commands/evaluation.py`；`tests/test_integration_e2e.py` 走垫片。
   `protocol/__init__.py` 导出 `load_protocol` + 4 个包类。
3. 原 `reporting/package_protocol.py` 留 `[SHIM]` 垫片。

---

## 阶段 6：垫片退役登记

新建 `docs/refactor/evaluation_shim_register.md`：

| 垫片路径 | 转发目标 | 引入 | 计划删除 | 备注 |
|---|---|---|---|---|
| `evaluation/unified/`（2 文件） | `statistics/facade.py` | 阶段 1a | 下下个清理周期 | |
| `evaluation/cli/__init__.py` | `evaluation/pipeline/` | 阶段 1c | 同上 | |
| `evaluation/panel_utils.py` | `core/panel.py` | 2026-07-03（历史遗留） | **优先清理** | 已超一年 |
| …（阶段 2/3/4/5 产生的每个垫片一行） | | | | |

盘点命令：`rg -l '^"""\[SHIM\]' analysis_v2/`。每季度对照 `DeprecationWarning`
触发情况（测试日志 + scripts 运行日志）清理一轮；删垫片时同步更新
`test_architecture_rules.py` 的 `ALLOWED_ROOT_MODULES` 与本登记表。

---

## 风险与回滚

| 风险 | 缓解 |
|---|---|
| scripts/ 下研究脚本断链（不在 CI 覆盖内） | 所有移动一律留垫片；smoke_import 脚本把 scripts 的 import 也纳入 |
| `__init__` 拆分把急切导入变懒加载，掩盖导入期错误 | `test_eval_backward_compat.py` + smoke_import 全量过一遍属性访问 |
| 维度聚合关系实际不成立（13 维拆不出 8/4 维） | 4.3 强制先审计后动刀；审计不通过则三套映射只做"注明关系"不做合并 |
| 移动文件与逻辑修改混在一起难 review | 约定：`git mv` 与内容修改分 commit |

每个阶段是独立 commit（组），任何阶段出问题 `git revert` 该组即可，不影响已完成阶段。
