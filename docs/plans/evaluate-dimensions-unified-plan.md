# UnifiedEvaluator × 12 Gates × 4D/8D/10D — 架构收敛与 CLI 命令方案

> **状态**: 草案 | **类别**: 架构 | **更新**: 2026-07-03

---

## 1. 现状诊断

### 1.1 核心问题：三条 PRESET_8D 定义互相矛盾

| 位置 | 8D 定义 | 状态 |
|------|---------|------|
| `statistics/market_assessment/_presets.py:26` | 4D + **VolumePrice, VolatilityRisk, Pattern, Flow** | ✅ 正确 |
| `reporting/market_assessment/factor_loader.py:217` | 4D + **CashFlow, Leverage, Efficiency, Liquidity** | ❌ 过期（因子列表为空） |
| `reporting/market_assessment/__init__.py:87` | 4D + **CashFlow, Leverage, Efficiency, Liquidity** | ❌ 过期（同上） |

**根因**：`factor_loader.py` 同时包含 `DIMENSION_FACTOR_MAP`（真·因子清单）和它自己的一套 `PRESETS` 字典。
`statistics/` 层 import 了 `DIMENSION_FACTOR_MAP`，然后用自己的 `_presets.py` 覆盖了 PRESETS。
但 `reporting/__init__.py` 和 `factor_loader.py` 里的旧 PRESETS 还在——被 `market_assessment.py`（旧 CLI）用到。

**为什么 `active` 能用而 `8d` 不能**：`build_active_preset()` 检查每个维度的 `factors[]` 是否非空，
CashFlow/Leverage/Efficiency/Liquidity 的 `factors: []` → 被排除 → `active` 正确。
而 `8d` 预设硬编码了 CashFlow/Leverage/Efficiency/Liquidity → 0 个 factor 匹配。

### 1.2 架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CLI Commands                                 │
├──────────────────┬──────────────────┬───────────────────────────────┤
│ analysis-v2      │ analysis-v2      │ analysis-v2                   │
│ market           │ research [...]   │ evaluation                    │
│ (market_4d.py)   │ (research.py)    │ evaluate-batch/submit/scan    │
│ ╚→ statistics/   │ ❌ NO evaluate-  │ ╚→ UnifiedEvaluator           │
│    market_       │   dimensions     │                               │
│    assessment/   │   command        │                               │
└──────────────────┴──────────────────┴───────────────────────────────┘
         │                    │                       │
         ▼                    ▼                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        Evaluation Layer                             │
├──────────────────────┬──────────────────────────────────────────────┤
│ statistics/          │ reporting/                                   │
│ market_assessment/   │ market_assessment/ ← DIMENSION_FACTOR_MAP    │
│  ├─ _presets.py ✅   │  ├─ __init__.py (PRESET_8D ❌)              │
│  ├─ _pipeline.py     │  ├─ factor_loader.py (PRESETS ❌)            │
│  ╚→ assess()        │  ├─ dim_metrics.py                           │
│                      │  ├─ four_dim_report.py                       │
│  UnifiedEvaluator    │  ╚→ run_all.py                               │
│  ├─ evaluate()       │ unified.py                                   │
│  ├─ gates/ (12)      │ unified_types.py                             │
│  ╚→ FactorCertificate│                                             │
└──────────────────────┴──────────────────────────────────────────────┘
```

### 1.3 脚本散落情况

`scripts/` 中有至少 6 个脚本在做**应该通过 CLI 完成**的评估工作：

| 脚本 | 行数 | 问题 |
|------|------|------|
| `scripts/eight_dim_eval.py` | 78 | 调用 `evaluate_new_factors()` + `add_eight_dim_composites()`，应吸收进 CLI |
| `scripts/eval_factors_all.py` | ~300 | 全量因子评估，应吸收进 CLI |
| `scripts/eval_four_dimensions.py` | ~200 | 直接调用 `core.ic_core`，没有用 evaluation 模块 |
| `scripts/comprehensive_factor_eval_v1..7.py` | ~1500 | 7 个版本，ad-hoc 数据加载和评估逻辑混在一起 |
| `scripts/print_four_dimension_summary.py` | ~100 | 显示逻辑，应属于 CLI report |
| `scripts/framework_evaluate_v2..6.py` | ~1000 | 框架评估脚本，迭代了 5 个版本 |

---

## 2. 方案：新增 CLI 命令 `analysis-v2 research evaluate-dimensions`

### 2.1 命令设计

```bash
# 基本用法：评估 8 维度，全部 12 个 Gate
analysis-v2 research evaluate-dimensions --preset 8d

# 指定门控子集 + 自定义区间
analysis-v2 research evaluate-dimensions --preset 4d \
  --gates quality,oos,fdr,regime --start 2026-01-01 --end 2026-06-30

# 自动检测有因子的维度（过滤空维度）
analysis-v2 research evaluate-dimensions --preset active

# 输出 JSON 供程序读取
analysis-v2 research evaluate-dimensions --preset 15d --gates quality --json
```

### 2.2 数据流

```
CLI args ──→ evaluate_dimensions() ──────────────────────────────────┐
                      │                                                │
                      ▼                                                │
         1. preset = get_resolved_preset(preset_name)                  │
            (从 statistics/market_assessment/_presets 解析)            │
                      │                                                │
                      ▼                                                │
         2. dim_factors = factor_loader.load_dimensions(               │
              dims, start_date, end_date)                              │
            (每个维度 → factor_name → DataFrame(date×symbol))         │
                      │                                                │
                      ▼                                                │
         3. ret_panel = factor_loader.load_daily_returns()             │
            dim_factors = forward_fill_factor_panels(...)              │
                      │                                                │
                      ▼                                                │
         4. dim_alpha = dim_metrics.compute_dim_daily_alpha(           │
              dim_factors, ret_panel=ret_panel)                        │
            (每个维度 → 1 个 long-short 收益序列)                     │
                      │                                                │
                      ▼                                                │
         5. 对每个维度 d 的 alpha 序列:                                 │
            spec = FactorSpec(name=d, panel=dim_alpha[[d]], ...)       │
            cert = UnifiedEvaluator(gates=[...]).evaluate(spec)        │
                      │                                                │
                      ▼                                                │
         6. 结果聚合：                                                 │
            {d: FactorCertificate for d in dims}                       │
            + 统计摘要 (FDR/mean/t)                                    │
            + 输出 result.json + report.md + manifest.json             │
```

### 2.3 与现有 `market` 命令的关系

`market` 命令（`market_4d.py`）做的是**维度 alpha 的统计检验**（t-test + FDR）和**市场状态判断**。
不跑 Gate，面向"市场状态监控"场景。

`evaluate-dimensions` 做的是**每个维度的全面 Gate 评估**（quality, OOS, adversarial, regime…），
面向"因子研究"场景。两个命令互补。

```
market 命令场景:
  分析-v2 market --preset active
  → 输出: 维度收益表 + FDR 显著 + 市场状态（防御/进攻/震荡）
  → 消费者: 投研人员每日看盘

evaluate-dimensions 命令场景:
  分析-v2 research evaluate-dimensions --preset 8d --gates quality,oos,fdr,regime
  → 输出: 每个维度的 FactorCertificate（IC/回测/OOS/过拟合检验/市场体制适应性）
  → 消费者: 量化研究员选因子维度
```

### 2.4 实现文件计划

| 文件 | 动作 | 说明 |
|------|------|------|
| `analysis_v2/cli_commands/research.py` | **追加** | 新增 `_cmd_evaluate_dimensions()` + `register()` 中注册 `evaluate-dimensions` subparser |
| `analysis_v2/evaluation/statistics/market_assessment/__init__.py` | **新增** | `assess_dimension_gates()` 函数——桥接 stats 的 dim alpha + UnifiedEvaluator |
| `analysis_v2/evaluation/reporting/market_assessment/factor_loader.py` | **清理** | 删除 PRSETS dict，仅保留 DIMENSION_FACTOR_MAP |
| `analysis_v2/evaluation/reporting/market_assessment/__init__.py` | **清理** | 删除 PRESET_4D/8D/15D 等，委托给 `_presets.py` |
| `scripts/eight_dim_eval.py` | **废弃** | 添加 `DeprecationWarning` 指向新 CLI 命令 |
| `scripts/eval_four_dimensions.py` | **废弃** | 同上 |
| `docs/design/eval-backtest-refactor-design.md` | **更新** | 记录新命令 |

---

## 3. Phase 0：修复 8D 预设问题

### 3.1 单一事实源梳理

现有 3 个 PRESET 源头需要收敛到唯一：

```
❌ reporting/market_assessment/factor_loader.py  → PRESETS (delete)
❌ reporting/market_assessment/__init__.py        → PRESET_4D/8D/15D (delete)
✅ statistics/market_assessment/_presets.py       → PRESETS (keep as single source)
```

### 3.2 具体操作

**文件 1：`factor_loader.py`**
- 删除 L217-225 的 `PRESETS` dict
- 删除 L240-248 的 `get_preset()` 和 `list_available_presets()` 函数
- 保留 `DIMENSION_FACTOR_MAP`（这是真·事实源）
- 保留 `DEPRECATED_DIMS`

**文件 2：`reporting/__init__.py`**
- 删除 L61-67 的 `DIMENSION_8`、`DIMENSION_13`（它们已不在 `_presets.py` 中定义）
- 删除 L87-110 的 `PRESET_4D`、`PRESET_8D`、`PRESET_15D`、`PRESET_NAMES`、`DIMENSION_PRESETS`
- 删除 `get_preset_dimensions()` 和 `list_presets()` 函数
- 改为从 `statistics/market_assessment/_presets` 转发

**文件 3：`statistics/market_assessment/_presets.py`（已有，完美）**
- 不变。已经是正确的单一事实源。

**文件 4：`statistics/market_assessment/__init__.py`**
- 其 `get_preset_dimensions()` 和 `list_presets()` 已经委托给 `_presets.py` → 不用改

**文件 5：`cli_commands/market_assessment.py`**（旧的、仍然 import reporting 的脚本）
- 改为 import 自 `statistics/market_assessment`，停止直接 import reporting
- 或者直接废弃，因为 `market_4d.py` 已经是更好的替代

---

## 4. Phase 1：新增 `assess_dimension_gates()` —— 桥接函数

### 4.1 新增到 `statistics/market_assessment/__init__.py`

```python
def assess_dimension_gates(
    preset: str | list[str] = "4d",
    gates: list[str] | None = None,  # None = 全部 12 Gates
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    桥接函数：维度 alpha 计算 + UnifiedEvaluator 全面 Gate 评估。
    
    同 assess() 的前 3 步（load_dimensions → fill → compute_dim_daily_alpha），
    但后续不是只跑 t-test，而是对每个维度的 alpha 序列创建 FactorSpec，
    交给 UnifiedEvaluator 跑完整 Gates，返回 FactorCertificate 字典。
    """
```

### 4.2 核心逻辑

```python
def assess_dimension_gates(...):
    # ... 复用 assess() 的前 3 步 ...
    dim_alpha = compute_dim_daily_alpha(dim_factors, ret_panel=ret_panel)
    
    # 初始化 UnifiedEvaluator（过滤 gate 列表）
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig
    
    config = UnifiedConfig()
    if gates is not None:
        config.enabled_gates = gates
    
    evaluator = UnifiedEvaluator(config=config)
    
    # 每个维度单独评估
    certificates = {}
    for dim in dim_alpha.columns:
        # 把维度 alpha 序列包装成 FactorSpec
        panel = dim_alpha[[dim]].copy()
        spec = FactorSpec(
            name=dim,
            panel=panel,
            universe="ALL",
            horizon=1,
        )
        # 不需要 close_data（dim alpha 已经是收益序列）
        cert = evaluator.evaluate(spec, close_data=None)
        certificates[dim] = cert
    
    # 聚合结果
    return {
        "output_dir": out_dir,
        "dim_alpha": dim_alpha,
        "certificates": certificates,
        "summary": _build_gate_summary(certificates),
        ...
    }
```

### 4.3 注意事项

- **dim alpha 不是因子因子值**，而是 long-short 收益序列——所以 `Close_data` 不应该传入
- 当前的 `QualityGate` 期待因子值 + 收益面板来做 IC/分组分析 → 对 dim alpha 可能不适用，需要调整 gate 行为
- 或者：**对维度内的每个因子跑 Gate**（而不是对维度 alpha 序列跑 Gate），然后聚合因子级 Gate 结果到维度级

**哪种方式更合理**？

方式 A（对维度 alpha 序列跑 Gate）：轻量，但 QualityGate/OOSGate 期望的是 因子值(factor values)，不是收益序列

方式 B（对维度内每个因子跑 Gate，再聚合）：更合理，但计算量大（如果有 ~150 个因子，每个跑 12 个 Gate）

建议：**方式 A + 精简 Gate 集**：
- 只选出 4-5 个对"收益序列"有意义的 Gate：RegimeGate, CalendarGate, DSRGate, AntiOverfitGate
- QualityGate 和 OOSGate 设计上就对因子值有假设，可以跳过
- 或对每个因子跑 QualityGate，结果聚合到维度级

让我重新考虑这个：

维度的评估不是"维度 alpha 这个因子好不好"，而是"这个维度的因子构成是否合理"。
所以更合适的做法是：

1. 对维度内每个组成因子跑 QualityGate（IC/IR/分组收益/覆盖度等）
2. 对维度 alpha 序列跑 Gate（体制适应性、时序过拟合、日历效应）
3. 输出因子级评估 + 维度级评估的组合报告

### 4.4 修订后的数据流

```
CLI args → evaluate_dimensions()
  │
  ├─ Step 1: 解析 preset → dims
  ├─ Step 2: load_dimensions(dims, ...) 
  │           → {dim: {factor_name: DataFrame(date×symbol)}}
  │
  ├─ Step 3: 对每个维度 d:
  │   ├─ 3a: 获取该维度的所有因子 panels
  │   ├─ 3b: 对每个因子 f:
  │   │     └─ spec = FactorSpec(name=f, panel=panel, ...)
  │   │     └─ cert = UnifiedEvaluator(gates=[quality, oos, fdr, adversarial]).evaluate(spec)
  │   │     └─ certs[f] = cert
  │   ├─ 3c: 聚合因子级 certs → 维度级 summary
  │   └─ dim_results[d] = {certs, summary}
  │
  ├─ Step 4: compute_dim_daily_alpha(dim_factors) → dim_alpha
  │   └─ 对每个维度 alpha 序列:
  │     └─ spec = FactorSpec(name=d, panel=alpha_series, ...)
  │     └─ cert = UnifiedEvaluator(gates=[regime, calendar, dsr, anti_overfit]).evaluate(spec)
  │     └─ dim_certificates[d] = cert
  │
  └─ Step 5: 输出 result.json + report.md + manifest.json
```

---

## 5. Phase 2：脚本吸收与清理

### 5.1 直接废弃的脚本

| 脚本 | 替代 |
|------|------|
| `scripts/eight_dim_eval.py` | `analysis-v2 research evaluate-dimensions --preset 8d` |
| `scripts/print_four_dimension_summary.py` | `analysis-v2 research evaluate-dimensions --preset 4d --gates quality --json` |

添加 `DeprecationWarning` 并指向新命令。

### 5.2 需要吸收但暂缓的脚本

| 脚本 | 说明 |
|------|------|
| `scripts/eval_factors_all.py` | 全量因子评估，涉及 Phase 3 才能完整吸收。暂留 |
| `scripts/eval_four_dimensions.py` | 直接调用 `core.ic_core`。**需要 Phase 3**（IC 收敛到统一实现）才能完全吸收 |
| `scripts/framework_evaluate_v2..6.py` | 框架评估。如果有用户，先添加 `DeprecationWarning` |

---

## 6. Phase 3（后续）：架构收敛扩展

### 6.1 `reporting/__init__.py` 瘦身

删除所有 DIMENSION 常量和 PRESET 定义，仅保留路径相关的函数（`create_output_dir`、`discover_inputs`、`verify_run_output`）。

### 6.2 `market_4d.py` vs `market_assessment.py` 合并

两个 CLI 命令功能重叠：
- `analysis-v2 market` → `market_4d.py`（新的标准化版）
- `analysis-v2 market-assessment` → `market_assessment.py`（旧版，import reporting/）

建议：`market_assessment.py` 加 DeprecationWarning，指向 `market`。

### 6.3 Gate 对"收益序列"输入的适配

部分 Gate（QualityGate、OOSGate）在传入 dim alpha（收益序列而非因子值）时会需要特殊处理。
建议作为 Phase 3，不影响 CLI 命令的初次可用性。

---

## 7. 推进顺序

| Phase | 内容 | 验证方式 |
|-------|------|---------|
| **P0** | 修复 8D 预设（删除两条 stale PRESET_8D） | `active` 和 `8d` 返回一致的结果 |
| **P1** | 新增 `assess_dimension_gates()` 桥接函数 | `assess_dimension_gates("4d")` 返回正确 FactorCertificate |
| **P1** | 新增 CLI `evaluate-dimensions` 命令 | `analysis-v2 research evaluate-dimensions --preset 8d --help` |
| **P1** | 脚本废弃 + `DeprecationWarning` | `scripts/eight_dim_eval.py` 打印指向新命令的警告 |
| **P2** | `reporting/__init__.py` 瘦身 | 不再 import PRESET_4D/8D/15D |
| **P2** | `market_assessment.py` 废弃 | 不再 import reporting/market_assessment |
| **P3** | Gate 对收益序列输入的适配 | 所有 12 个 Gate 在 dim alpha 上通过测试 |

---

## 8. 文件改动清单

| 文件 | 改动类型 | 行数变化 |
|------|---------|---------|
| `analysis_v2/evaluation/reporting/market_assessment/factor_loader.py` | 删除 PRESETS dict、get_preset()、list_available_presets() | -30 |
| `analysis_v2/evaluation/reporting/market_assessment/__init__.py` | 删除 PRESET_4D/8D/15D、DIMENSION_8/13、get_preset_dimensions()、list_presets() | -60 |
| `analysis_v2/evaluation/statistics/market_assessment/__init__.py` | 新增 `assess_dimension_gates()` 函数 | +100 |
| `analysis_v2/cli_commands/research.py` | 新增 `evaluate-dimensions` subparser + handler | +80 |
| `scripts/eight_dim_eval.py` | 添加 DeprecationWarning + 入口转发 | +5 |
| `scripts/eval_four_dimensions.py` | 添加 DeprecationWarning | +5 |
| `docs/plans/evaluate-dimensions-unified-plan.md` | 本文 | — |

---

## 附录：关键文件引用

```
analysis_v2/evaluation/
├── reporting/
│   └── market_assessment/
│       ├── __init__.py        # ❌ PRESET_4D/8D/15D (需删除)
│       ├── factor_loader.py   # ❌ PRESETS dict (需删除)
│       │                      # ✅ DIMENSION_FACTOR_MAP (保留)
│       ├── dim_metrics.py     # compute_dim_daily_alpha() (复用)
│       └── ...
├── statistics/
│   └── market_assessment/
│       ├── __init__.py        # assess(), assess_4d(), ... (扩写)
│       ├── _presets.py        # ✅ 单一事实源 PRESETS (保留)
│       └── _pipeline.py       # run_assessment() (复用)
└── gates/
    ├── __init__.py            # 12 Gates 注册
    ├── base.py                # GateRegistry
    ├── quality_gate.py
    ├── oos_gate.py
    └── ... (10 个更多 Gate)

analysis_v2/cli_commands/
├── research.py                # research 命令 (扩写)
├── market_4d.py               # ⚠️ 标准化市场评估 (保留)
└── market_assessment.py       # ⚠️ 旧版 (待废弃)

scripts/
├── eight_dim_eval.py          # ❌ 待废弃
├── eval_four_dimensions.py    # ❌ 待废弃
└── ... (其余暂留)
```
