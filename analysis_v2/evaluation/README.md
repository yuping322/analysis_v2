# `evaluation/` — 因子评估模块

## 评估管道（唯一裁决路径）

```
                    protocol/v1.yaml  ←── tests/test_protocol_freeze.py（锁数值）
                          │ UnifiedConfig.from_protocol()   + test_protocol_is_wired.py（锁接线）
                          ▼
        ┌─────────────────┴──────────────────┐
        ▼                                     ▼
  UnifiedEvaluator._load_close          Gate 实例化（阈值全部来自协议 gate_configs）
  + pool_filters（ST/停牌/涨跌停/120d）  ├─ scope=factor: quality_gate/oos/dsr/pbo/
        │                               │   neutralized_ic（blocking）+ regime/calendar/
        ▼                               │   cross_pool/cross_asset/wq/calibration/cost/
  UnifiedEvaluator.evaluate(spec)       │   adversarial/anti_overfit（advisory）
        │                               └─ scope=batch: fdr（只在 evaluate_batch 里跑）
        ▼
  FactorCertificate（status ∈ PASS/WEAK/FAIL；见 unified_types.GateResult 的
        │            status/severity 如何决定裁决——reporting/unified._gate_impact）
        ▼
  evaluate(record=True) → Ledger.append（DSR 的 N 的唯一来源）
```

三条架构不变式，各有一个守护测试（改坏了就会挂，而不是悄悄退化）：

| 不变式 | 守护测试 |
|--------|----------|
| 阈值只有一个来源（protocol/v1.yaml） | `tests/evaluation/test_protocol_is_wired.py` |
| 裁决词汇只有一个来源（PASS/WEAK/FAIL/SKIP） | `tests/evaluation/test_verdict_vocabulary.py` |
| 产出证书的评估路径必然可记账 | `tests/evaluation/test_ledger_recording.py` |

## 入口效力对照表

同一个因子走不同入口，结果的证据效力不同——用之前先确认想要哪一种：

| 入口 | 走什么 | 记账（DSR 计入 N）？ | 用途 |
|------|--------|:---:|------|
| `analysis-v2 evaluation submit` | `UnifiedEvaluator.evaluate(record=True)` | ✅ | 正式提交，出证书 |
| `analysis-v2 evaluation evaluate-batch` | 同上，批量 + 批级 `fdr` | ✅ | 候选因子批量评估 |
| `analysis-v2 evaluation baseline` | 同上 | ✅ | BASELINE-1 参考基线 |
| `analysis-v2 evaluation scan` | `UnifiedEvaluator.evaluate(record=False)` | ❌ | 探索性粗筛，结果无证据效力 |
| `evaluator.evaluate(spec)`（直接调 API，默认参数） | 同上，`record` 默认 `False` | ❌ | 需要显式传 `record=True` 才计入账本 |
| `evaluator.quick_scan(expr)` | `QualityGate` 直算，不出证书 | ❌ | 探索阶段快速看 IC，不走 Gate 管道 |
| `evaluation/cli/` (`EvaluationEngine`) | 独立的批量因子缓存评估管道 | ❌ | 大规模离线因子普查报告；**不产出 FactorCertificate**，与上面几行的证书不可直接比较 |

`scripts/` 下的 `eval_*.py`/`assess_*.py` 一次性脚本各自为政，没有统一效力——
新脚本前请先看 `analysis-v2 evaluation`/`analysis-v2 eval` 能否覆盖
（`tests/test_scripts_governance.py` 冻结了脚本数量基线，逼这个决策）。

## 子包结构

```
evaluation/
├── statistics/      Layer 1: 纯因子统计
├── gates/           Layer 1: 质量门 (only statistics + core)
├── reporting/       Layer 1→2: 报告、证书、研究
├── cli/             编排层
├── protocol/        序列化契约
└── (root)           公共API + 向后兼容垫片
```

## 模块责任

| 子包 | 可依赖 | 不可依赖 | 示例文件 |
|------|--------|----------|----------|
| `statistics/` | `core/`, `data/` | `backtesting/`, `reporting/` | IC, FDR, DSR, scoring, orthogonality |
| `gates/` | `statistics/`, `core/` | `reporting/`, `backtesting/` | OOSGate, FDRGate, QualityGate |
| `reporting/` | `statistics/`, `gates/`, `backtesting/` | 无限制 | FactorReport, OOSCertificate |
| `cli/` | 所有 | 无限制 | cmd_evaluate, reporter |

## 关键分层规则

```python
# ✅ 合法: reporting/ 引用 statistics/
from analysis_v2.evaluation.statistics.quality_gate import QualityGate

# ✅ 合法: cli_commands 通过完整路径引用
from analysis_v2.evaluation.reporting.oos_certificate import OOSCertificate

# ✅ 合法: 通过 evaluation.__init__ 公共 API
from analysis_v2.evaluation import QualityGate, FactorMonitor

# ❌ 禁止: statistics/ 引用 reporting/
from analysis_v2.evaluation.reporting.oos_certificate import ...  # NO
```

## 向后兼容

通过 `evaluation/__init__.py` 的 `__getattr__` 机制提供 lazy imports。
旧式导入 `from analysis_v2.evaluation import fast_ic_eval` 仍然可用但会触发 deprecation warning。
