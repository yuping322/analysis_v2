# alpha_lab × platform 合并方案

## 1. 背景

### 1.1 两份冗余代码

`analysis_v2/ml/` 下有两套独立的"因子生成策略"抽象：

| 代码库 | 状态 | 说明 |
|--------|------|------|
| `ml/alpha_lab/` | ❌ 已删除 | 旧系统：`pipeline/alpha_lab_runner.py` 中一个 447 行的单体 `run()` 函数 |
| `ml/platform/` | ✅ 活跃 | 新框架：Component + PipelineBuilder + Context + Lifecycle 体系 |

**关键发现**：`ml/alpha_lab/` 目录在文件系统上已不存在。其子包（`data/`、`mining/`、`evaluators/`、`registry/`、`reporting/`）**已被逐包吸收**到 `ml/platform/` 的同名子包中。

但吸收不彻底 —— 残留了三块"alpha_lab 碎片"：

```
alpha_lab 残留碎片                   platform 已有代码
┌─────────────────────┐            ┌──────────────────────┐
│ alpha_lab_runner.py │ ── 重复──→ │ 6 个 Component 类    │
│ (单体 run(), 447行)  │            │ (ga_miner, evaluator, │
│                     │            │  a_plus_grader, ...)  │
│ cli_commands/       │            │ 但从未被任何管线使用！ │
│   alpha_lab.py      │            │                      │
│                     │            │ PipelineBuilder       │
│                     │            │ (DAG 编排引擎)        │
└─────────────────────┘            └──────────────────────┘
```

### 1.2 核心矛盾

- **逻辑重复**：`alpha_lab_runner.py` 的 `run()` 函数和 6 个 Component 类做了同一件事 —— 从数据加载到 GA 挖掘到 A+ 评级到回测
- **Component 从未被使用**：`GAMinerComponent`、`FactorEvaluatorComponent`、`APlusGraderComponent`、`ChampionRegistrarComponent`、`FactorBacktestComponent`、`ReportComponent` 六个类已经写好，但没有任何管线将它们连接起来
- **维护负担**：改动需要在两个地方同步

---

## 2. 合并策略

### 2.1 核心思路

> **把 alpha_lab 变成一个 platform 的 builtin pipeline。**

不再保留 `alpha_lab_runner.py` 的单体 `run()`，而是用 `PipelineBuilder` + 6 个现有 Component 构建一个 `AlphaLabPipeline` 类，放在 `platform/pipeline/builtin/` 下。

### 2.2 目标架构

```
AlphaLabPipeline.run(cfg, output_dir=None)
│
├── Phase A: 数据加载 (非 Component)
│   ├── load_factor_panel() → factor_panel, returns_panel, close_panel
│   ├── 可选 subsample (market_cap top-N)
│   └── 可选 pre-screen base_factors (按 IC IR 排名)
│   └── → Context(factor_panel, returns_panel, close_panel, metadata)
│
├── Phase B: PipelineBuilder 编排 (分 Lifecycle 执行)
│   │
│   │   CORE:        ── (无)
│   │
│   │   EXPERIMENTAL: ga_miner ──→ factor_evaluator ──→ a_plus_grader
│   │                                                ├──→ factor_backtest
│   │                                                │
│   │   PERIPHERY:                                   ├──→ champion_registrar
│   │                                                └──→ report_generator
│   │
│   └── 每个 Component 从 Context 读输入面板，写输出面板
│
└── Phase C: 结果提取
    ├── ctx.panel("ga_candidates")     → n_candidates_evaluated
    ├── ctx.panel("evaluation")        → n_after_dedup
    ├── ctx.panel("a_plus_scores")     → n_a_plus, a_plus_factors, top_factors
    ├── ctx.panel("registration_result") → n_registered
    ├── ctx.panel("factor_backtest")   → backtest_results
    └── → AlphaLabResult → result.json
```

### 2.3 DAG 依赖关系

```
ga_miner ───────────────────────────────────── (从 Context 读 factor_panel)
    │
    ▼
factor_evaluator ─── depends_on=["ga_miner"] ─ (读 ga_candidates 面板)
    │
    ▼
a_plus_grader ────── depends_on=["factor_evaluator"] ─ (读 evaluation 面板)
    │
    ├──→ champion_registrar ── depends_on=["a_plus_grader"] ─ (读 a_plus_scores)
    ├──→ factor_backtest ───── depends_on=["a_plus_grader"] ─ (读 a_plus_scores + factor_panel)
    └──→ report_generator ──── depends_on=["a_plus_grader", "factor_backtest"]
```

---

## 3. 核心设计决策

### 决策 1: Phase A 不做 Component

**理由**：数据加载是管线的前置条件。失败时**必须阻止整个管线**，不能被 Component 的错误处理机制（跳过/降级）消化掉。

```
Phase A (不注册为 Component)
  try: load_factor_panel(...)
  except: → 填充 AlphaLabResult.errors → return
```

### 决策 2: depends_on 必须显式传，不能用 meta 默认值

**问题**：Component 的 `meta.depends_on` 存的是**面板名**（如 `"factor_panel"`、`"returns_panel"`），但 `PipelineBuilder._get()` 在注册表里查的是 **Component 名**。面板名不在注册表中，会抛 `RegistryError`。

**方案**：`builder.add()` 时总是传 `depends_on=["ga_miner"]` 这样的 Component 名列表，覆盖 meta 默认值。

```python
# ❌ 会失败：meta.depends_on = ("factor_panel", "returns_panel", "ga_candidates")
#    PipelineBuilder 试图 _get("factor_panel")，不在注册表里
builder.add("factor_evaluator")

# ✅ 正确：显式传 Component 名
builder.add("factor_evaluator", depends_on=["ga_miner"])
```

### 决策 3: 分三层 Lifecycle 执行

Pipeline 按 `CORE → EXPERIMENTAL → PERIPHERY` 顺序分三次 `builder.run()`：

| Lifecycle | 包含 | 行为 |
|-----------|------|------|
| `CORE` | (无) | 失败抛异常 |
| `EXPERIMENTAL` | ga_miner, factor_evaluator, a_plus_grader, factor_backtest | 失败跳过（记录 warning） |
| `PERIPHERY` | champion_registrar, report_generator | 静默跳过，不缓存 |

**目的**：即使回测或注册失败，主要结果（A+ 评分）仍然可用。

### 决策 4: GAMinerComponent 新增 base_factors 参数

旧 `run()` 支持 `top_k_base_factors` 预筛选——在 GA 挖掘前按 IC IR 排名的因子作为种子。这个逻辑在 Phase A 完成，结果通过 `GAMinerComponent(base_factors=...)` 传入。

同时新增 `eval_sample_ratio` 参数和 `.attrs["ga_summary"]` 输出，让管线外部可以提取 GA 运行的元信息。

### 决策 5: 保留 AlphaLabResult 契约

旧的 `AlphaLabResult` dataclass 及其 `to_dict()` 方法**完全保留**。所有消费方（CLI 输出、报告生成、外部脚本）不受影响。

---

## 4. 文件变更清单

| 文件 | 操作 | 说明 |
|------|------|------|
| **新增** | | |
| `pipeline/builtin/alpha_lab.py` | CREATE | `AlphaLabPipeline` 类 (353 行) + `AlphaLabResult` dataclass + `_prescreen_base_factors` |
| `pipeline/builtin/__init__.py` | UPDATE | 导出 `AlphaLabPipeline`、`AlphaLabResult` |
| | | |
| **修改** | | |
| `components/ga_miner.py` | PATCH | 新增 `base_factors`、`eval_sample_ratio` 构造参数；输出 DataFrame 设置 `.attrs["ga_summary"]` |
| `cli_commands/alpha_lab.py` | PATCH | 移除 `from ...alpha_lab_runner import run`；改为 `from ...builtin.alpha_lab import AlphaLabPipeline` |
| | | |
| **删除** | | |
| `pipeline/alpha_lab_runner.py` | DELETE | 447 行单体 `run()` 已由 `AlphaLabPipeline` 替代 |

**未修改文件**：

```
platform/components/factor_evaluator.py  — 不变（IC dedup + 评估）
platform/components/a_plus_grader.py     — 不变（A+ 评级）
platform/components/champion_registrar.py — 不变（注册）
platform/components/factor_backtest.py   — 不变（回测）
platform/components/report_generator.py  — 不变（报告生成）
platform/pipeline/builder.py             — 不变
platform/protocols/*.py                  — 不变
platform/registry/*.py                   — 不变
```

---

## 5. 验证方案

### 5.1 导入验证（已完成 ✓）

```bash
python -c "from analysis_v2.ml.platform.pipeline.builtin.alpha_lab import AlphaLabPipeline; print('OK')"
python -c "from analysis_v2.cli_commands.alpha_lab import cmd_run; print('OK')"
python -c "from analysis_v2.ml.platform.components.ga_miner import GAMinerComponent; print('OK')"
```

### 5.2 运行时验证

```bash
# 测试管线构造（不加载真实数据，验证 DAG 拓扑正确）
python -c "
from analysis_v2.ml.platform.pipeline.builtin.alpha_lab import AlphaLabPipeline
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig

# 验证 run() 签名与原版兼容
assert callable(AlphaLabPipeline.run)

# 验证 AlphaLabResult.to_dict() 存在
from analysis_v2.ml.platform.pipeline.builtin.alpha_lab import AlphaLabResult
r = AlphaLabResult(run_id='test', config={})
assert hasattr(r, 'to_dict')
print('API 兼容性验证通过')
"
```

### 5.3 集成验证（需要真实数据）

```bash
# 完整管线
analysis-v2 research alpha-lab run --years 2025 --train-years 2025 \
  --population 20 --generations 5 --top-k 10

# 如果 alpha-lab 未注册为主域名，直接调用 Python 入口
python -c "
from analysis_v2.ml.platform.pipeline.builtin.alpha_lab import AlphaLabPipeline
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig
cfg = AlphaLabConfig(years=(2025,), train_years=(2025,), population_size=20, n_generations=5, top_k=10)
result = AlphaLabPipeline.run(cfg)
print(f'Done: {result.n_a_plus} A+ factors in {result.elapsed_seconds:.1f}s')
"
```

---

## 6. 未来工作

### 6.1 CLI 注册（低优先级）

`cli_commands/alpha_lab.py` 的 `register()` 函数定义了 `alpha-lab` 子命令，但当前未被注册到主 CLI 的 `_domain_names` 中。如需通过 `analysis-v2 alpha-lab run` 调用，需要将 `"alpha_lab"` 加入 `cli_commands/__init__.py` 的 `_domain_names` 元组。

### 6.2 更多 Builtin Pipeline

此次合并在 `pipeline/builtin/` 下建立了"预置管线"模式，后续其他工作流（如 ML 因子训练、周报生成）可沿用同一模式：写一个 Builtin Pipeline 类，内部用 `PipelineBuilder` + 现有 Components 编排。

### 6.3 Component 注册自动化

当前 `AlphaLabPipeline.run()` 需要手动 `registry.register()` 所有 Component。后续可考虑 `registry.bulk_register()` 或基于类扫描的自动注册。

---

## 附录：文件路径参考

全部路径相对于项目根目录 `analysis_v2/`：

```
# 新增
analysis_v2/ml/platform/pipeline/builtin/alpha_lab.py
analysis_v2/ml/platform/pipeline/builtin/__init__.py

# 修改
analysis_v2/ml/platform/components/ga_miner.py
analysis_v2/cli_commands/alpha_lab.py

# 删除
analysis_v2/ml/platform/pipeline/alpha_lab_runner.py

# 未变动（供参考）
analysis_v2/ml/platform/components/factor_evaluator.py
analysis_v2/ml/platform/components/a_plus_grader.py
analysis_v2/ml/platform/components/champion_registrar.py
analysis_v2/ml/platform/components/factor_backtest.py
analysis_v2/ml/platform/components/report_generator.py
analysis_v2/ml/platform/pipeline/builder.py
analysis_v2/ml/platform/protocols/context.py
analysis_v2/ml/platform/protocols/component.py
analysis_v2/ml/platform/registry/__init__.py
analysis_v2/core/config.py
```
