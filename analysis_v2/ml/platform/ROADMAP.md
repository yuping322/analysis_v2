# Platform Roadmap — 从 v2/v3/v4 到 platform 的能力迁移

> **⚠️ 已废止（Deprecated）— 见 ADR-0009。**
>
> 本路线图规划"platform 吞并 evaluation/backtesting/timing 等主链能力、
> 最终自成体系"，与 ADR-0003（策略唯一家）、ADR-0005（唯一执行核心）方向
> 相反，已作废。ml 的正确定位是**独立分数工厂**：训练模型、产出
> ScorePanel/Weights（以文件契约交付主链，见 `ml/contract.py`）、管理模型
> 生命周期（训练→注册→打分→监控→再训练）。platform 的组件框架
> （Component/PipelineBuilder）继续为分数工厂服务，不再以替代主链为目标。
>
> 通用能力的迁出方向与进度见 ADR-0009 Phase 4/5（例如通用评估数学已迁至
> `evaluation/robustness/`）。以下内容仅作历史记录保留。

## 现状

```
ml/
├── platform/         # 新主干: 1856 行代码, 24 组件, 107 测试
├── v2/               # 89 文件, 将被废弃
├── v3/               # 84 文件, 将被废弃
└── v4/               # 12 文件, 将被废弃
```

## 差距分析: v2/v3/v4 → platform 缺失的功能

### Tier 1: 核心（P0，必须搬运）

| 功能 | 来源 | platform 状态 | 工作量 |
|------|------|--------------|--------|
| **1. ML 模型训练** | `v3/ml/model_training.py` | ❌ 无 | 中 |
| **2. ML 特征工程** | `v3/ml/feature_store.py`, `v3/ml/label_builder.py` | ❌ 无 | 中 |
| **3. ML 模型推理** | `v3/ml/model_inference.py`, `v3/ml/train_daily_model.py` | ❌ 无 | 中 |
| **4. 因子评估 (IC/IR)** | `evaluation/` (~30 文件) | ❌ 无 | 大 |
| **5. 因子批量计算** | `factor_batch/pipeline.py` | ❌ 无 | 中 |
| **6. 日内数据特征** | `v3/factors/event_features.py` | ⚠️ 仅有 `V3EventTradingRules` adapter, 未深入 | 小 |
| **7. 回测引擎** | `backtesting/` (~20 文件) | ⚠️ 仅有 `PipelineBacktest` bridge | 大 |
| **8. 日历/数据对齐** | `signals/calendar.py`, `v3/common/` | ❌ 无 | 小 |

### Tier 2: 重要（P1，建议搬运）

| 功能 | 来源 | platform 状态 | 工作量 |
|------|------|--------------|--------|
| **9. 因子去重/家族分析** | `v2/family/redundancy.py` | ❌ 无 | 中 |
| **10. 规则引擎** | `v2/rule_library/engine.py` | ❌ 无 | 中 |
| **11. 规则诊断** | `v3/rules/rule_diagnostics.py` | ❌ 无 | 小 |
| **12. 风控规则** | `v3/rules/risk_guard_rules.py`, `constraint_rules.py`, `tradability_rules.py` | ❌ 无 | 中 |
| **13. 择时引擎** | `timing_engine/` | ❌ 无 | 大 |
| **14. 跟踪误差分析** | `evaluation/attribution.py` | ❌ 无 | 中 |
| **15. 滚动回测** | `v3/pipelines/rolling_backtest.py` | ❌ 无 | 中 |
| **16. TA-Lib 指标** | `indicators/talib_wrapper.py`, `indicators/qlib.py` | ❌ 无 | 小 |

### Tier 3: 外围（P2，用完再搬）

| 功能 | 来源 | platform 状态 |
|------|------|--------------|
| 研究脚本 | `v2/research/*` (~20 单次脚本) | 保持原地, 标记 DEPRECATED |
| 敏感性分析 | `v2/rule_library/sensitivity_analysis.py` | 搬或不搬 |
| 可视化 | `visualization/` | 作为 PERIPHERY 组件 |
| 报表 | `v3/evaluation/report_daily.py` | 作为 PERIPHERY 组件 |

## 推荐迁移策略

```
Phase 1 (P0):   ML 管道  → platform/ml/
Phase 2 (P0):   因子评估 → platform/evaluation/
Phase 3 (P1):   风控规则 → platform/components/risk/
Phase 4 (P1):   择时引擎 → platform/components/timing/
Phase 5 (P2):   可视化   → platform/components/viz/
Phase 6:        删 v2/v3/v4 目录
```

### Phase 1 建议顺序

1. `v3/ml/feature_store.py` → `platform/ml/feature_store.py` (无改动 adapter)
2. `v3/ml/label_builder.py` → `platform/ml/label_builder.py`
3. `v3/ml/model_training.py` → `platform/ml/model_training.py`
4. `v3/ml/model_inference.py` → `platform/ml/model_inference.py`
5. 创建 `MLPipeline` Component — 包装 ML 训练+推理为平台组件

### Phase 2 建议顺序

1. `evaluation/` 中 `IC/IR` 核心函数 → `platform/evaluation/`
2. 创建 `FactorEvaluator` Component
3. 创建 `BatchEvalPipeline` — 批量评估 + 报告

## 当前 platform 已覆盖的能力（无需搬运）

| 能力 | 覆盖情况 |
|------|---------|
| 协议层 (Component/Context/Order) | ✅ 完整 |
| PipelineBuilder (拓扑排序+lifecycle+缓存) | ✅ 完整 |
| 组件库 (24 个指标/信号) | ✅ 完整 |
| Scenarios (YAML 加载) | ✅ 完整 |
| Backtest Bridge | ✅ 基础 |
| Parquet Adapter | ✅ 基础 |
| 基础原语 (MA/returns/percentile) | ✅ 完整 |
| 注册表 | ✅ 完整 |
| V3 adapter (部分) | ✅ 4 个 |

## 文件建议

建议把 `docs/platform_roadmap.md` 改为 `analysis_v2/ml/platform/ROADMAP.md`，
每次完成一个 Phase 就更新状态（🔄 进行中 / ✅ 完成 / ❌ 待做）。
