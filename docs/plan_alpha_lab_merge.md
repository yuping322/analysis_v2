# Alpha Lab + Platform 合并——最终目录结构

## ┃ 当前状态 → 目标状态

```
current/                                              target/
platform/                                             platform/
├── protocols/                    ────                 ├── protocols/
├── primitives/                   ────                 ├── primitives/
├── adapters/                     ────                 ├── adapters/
├── scenarios/                    ────                 ├── scenarios/
├── ml/                           ────                 ├── ml/
│                                                      │
├── components/                   ────                 ├── components/
│   ├── factor_wrappers.py                              │   ├── factor_wrappers.py
│   ├── signal_wrappers.py                              │   ├── signal_wrappers.py
│   └── v3_adapters.py                                  │   └── v3_adapters.py
│                                                    ───│   + expr_factors.py  ← NEW
│                                                      │      ExpressionFactor(ComponentBase)
│                                                      │      A+ 表达式 → platform Component
│                                                      │
├── pipeline/                   ────     ──            ├── pipeline/
│   ├── builder.py                                       │   ├── builder.py
│   └── alpha_lab_runner.py ← 447行 MONOLITH            │   └── alpha_lab/     ← NEW DIR
│                                                    ── │       ├── __init__.py
│                                                      │       ├── runner.py    AlphaLabPipeline
│                                                      │       ├── data_loader.py
│                                                      │       ├── ga_miner.py   GAMinerComponent
│                                                      │       ├── evaluator.py  FactorEvaluatorComponent
│                                                      │       ├── grader.py     APlusGraderComponent
│                                                      │       ├── registrar.py  ChampionRegistrarComponent
│                                                      │       ├── backtest.py   BacktestComponent
│                                                      │       └── report.py     ReportComponent
│                                                      │
├── evaluators/        ← 9 files (纯函数)  ────        ├── evaluation/    ← 改名, 不改代码
├── mining/            ← 2 files (纯函数)  ────        ├── mining/
├── data/              ← 3 files (纯函数)  ────        ├── data/
├── reporting/         ← 1 file  (纯函数)  ────        ├── reporting/
│                                                      │
├── registry/                                          ├── registry/
│   ├── __init__.py            ────                    │   ├── __init__.py
│   └── a_plus_registry.py                             │   └── a_plus_registry.py
│                                                    ───│       + register_as_component()  ← NEW METHOD
│                                                      │       + register_all_as_components()
│                                                      │
├── __init__.py                                         ├── __init__.py
└── README.md + ROADMAP.md                              └── README.md + ROADMAP.md
```

## ┃ 两个关键改动（只改 2 个地方，其余 14 个文件不动）

### 改动 1: 创建平台/pipeline/alpha_lab/（把 monolith 拆成 8 个文件）

删除:   `platform/pipeline/alpha_lab_runner.py`  (447 行)
新增:   `platform/pipeline/alpha_lab/`
         ├── runner.py       AlphaLabPipeline 编排类
         ├── data_loader.py  create_initial_context()  ← 非 Component
         ├── ga_miner.py     GAMinerComponent
         ├── evaluator.py    FactorEvaluatorComponent
         ├── grader.py       APlusGraderComponent
         ├── registrar.py    ChampionRegistrarComponent
         ├── backtest.py     BacktestComponent
         └── report.py       ReportComponent

**每个 Component = 一个文件，不超过 80 行。**
各 Component 内部调用 `evaluators/*.py` 和 `mining/*.py`（纯函数）完成实际计算。
Platform 的 `protocols/`、`pipeline/builder.py` 全都不动。

### 改动 2: 创建平台/components/expr_factors.py + 扩展 registry（2 个新增）

新增:   `platform/components/expr_factors.py`
         ExpressionFactor(ComponentBase) — 将 A+ 因子表达式包装为 Component

修改:   `platform/registry/a_plus_registry.py`
         + register_as_component(name) — 注册单个 A+ 为 Component
         + register_all_as_components() — 批量注册

---

## ┃ 代码变化——用户日常使用的角度

### 今天（alpha_lab_runner.py 是 monolith）

```python
# CLI 调用
analysis-v2 alpha-lab run --years 2026 --generations 5

# 内部: 447行的 run() 做7件事, 不可拆分
from analysis_v2.ml.platform.pipeline.alpha_lab_runner import run
result = run(config)
```

### 重构后（Pipeline 编排 Component）

```python
# CLI 调用 (不变)
analysis-v2 alpha-lab run --years 2026 --generations 5

# 内部: PipelineBuilder 调度 Component DAG
from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline

pipeline = AlphaLabPipeline(config)
result = pipeline.run()                     # ← 完全兼容旧接口
```

### 真正的新能力

```python
# 1. A+ 因子可注册为 Component
reg.register_all_as_components()            # 一次性注册所有冠军因子

# 2. 可与任意策略 Component 混用
builder = PipelineBuilder()
builder.add("al_alpha001")                  # ← A+ 因子从 GA 挖掘来的
builder.add("golden_cross")                 # ← platform 原生 Component
builder.add("risk_check", depends_on=["al_alpha001", "golden_cross"])

# 3. 可单独测试某个步骤
from analysis_v2.ml.platform.pipeline.alpha_lab.ga_miner import GAMinerComponent
miner = GAMinerComponent(config)
result = miner(ctx_with_panels)
```

---

## ┃ 那 14 个不动文件是什么

| 目录 | 文件数 | 现状 | 变更 |
|------|--------|------|------|
| `protocols/` | 3 | component.py, context.py, order.py | 不动 |
| `primitives/` | 6 | ma.py, percentile.py, returns.py, rolling_stats.py, expression.py, expression_utils.py | 不动 |
| `adapters/` | 1 | parquet.py | 不动 |
| `scenarios/` | 2 | loader.py, demo_components.py | 不动 |
| `ml/` | 3 | init, label_builder.py, model_pipeline.py | 不动 |
| `components/` | 3 | factor_wrappers.py, signal_wrappers.py, v3_adapters.py | 不动 |
| `evaluators/` | 9 | a_plus_grader.py 等 | 不动（改名 evaluation/） |
| `mining/` | 2 | ga_runner.py, multi_period_ga.py | 不动 |
| `data/` | 3 | panel_loader.py, universe.py, wide_panel.py | 不动 |
| `reporting/` | 1 | alpha_lab_report.py | 不动 |
| `registry/` | 2 | __init__.py, a_plus_registry.py | + 增加两个方法 |

这 14 个目录/文件的代码完全不改动。alpha_lab 的逻辑（评分公式、IC 计算、GA 挖掘）全部保留在现有纯函数里，Component 只是调用它们的外壳。

---

## ┃ 实施顺序

```
第1步:
  └─ 创建 pipeline/alpha_lab/ 目录 + runner/ga_miner/evaluator/grader 4 个文件
  ✓ analysis-v2 alpha-lab run 正常执行

第2步:
  └─ 创建 registrar/backtest/report 3 个文件
  ✓ 完整管线走通

第3步:
  └─ 删除 alpha_lab_runner.py
  ✓ 无死代码

第4步:
  └─ 创建 components/expr_factors.py + 修改 registry/a_plus_registry.py
  ✓ builder.add("al_*") 可执行
```

---

## 到底变了什么——一句话总结

**把 `alpha_lab_runner.py` 里 447 行的 `run()` 拆成 8 个独立的 Component 文件。其余代码一个字不改。A+ 因子自动变成 platform Component。**

三个数字：
- **8** 个文件新建（每个 ≤80 行）
- **14** 个文件不动
- **1** 个文件删除 (`alpha_lab_runner.py`)
