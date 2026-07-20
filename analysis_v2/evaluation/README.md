# `evaluation/` — 因子评估模块

## 一句话

输入一个因子，输出一张证书（PASS/WEAK/FAIL），中间所有的数值阈值、裁决口径、账本记录都被协议和守护测试锁住，没有第二个真相源。

## 评估管道全貌

```
                    protocol/v1.yaml  ←  阈值/接线契约
                          │
                          │  UnifiedConfig.from_protocol() 加载
                          ▼
        ┌─────────────────┴──────────────────┐
        ▼                                     ▼
   UnifiedEvaluator                    Gate 实例化（所有阈值都来自协议）
   ├─ _load_close()                      │
   │   加载收盘价面板                     ├─ 单因子级（scope=factor）：
   ├─ _apply_pool_filters()               │   quality_gate、oos、dsr、pbo、
   │   剔除 ST/停牌/涨跌停/上市<120d       │   neutralized_ic（阻断式裁决）；
   └─ evaluate(spec)                     │   regime、calendar、cross_pool、
        │                                 │   cross_asset、wq、calibration、
        │                                 │   cost、adversarial、anti_overfit
        │                                 │   （建议式裁决）
        │                                 │
        │                                 └─ 批次级（scope=batch）：
        │                                     fdr，只在 evaluate_batch() 里跑
        ▼
   FactorCertificate（裁决 ∈ PASS/WEAK/FAIL；
        │                 由 GateResult.status/severity 决定，
        │                 详见 reporting/unified._gate_impact）
        ▼
   Ledger.append()  ←  唯一记账点；DSR 多重检验用的 N 就是账本里的提交数
```

**守护测试**（任何一条改坏了就挂，不会悄悄退化）：

| 不变式 | 守护测试 |
|--------|----------|
| 阈值只有一个来源（`protocol/v1.yaml`） | `tests/evaluation/test_protocol_is_wired.py` |
| 裁决词汇只有一个来源（PASS/WEAK/FAIL/SKIP） | `tests/evaluation/test_verdict_vocabulary.py` |
| 出证书的评估路径必然可记账 | `tests/evaluation/test_ledger_recording.py` |

## 入口对照表

同一因子走不同入口，证据效力完全不同——选入口前先想清楚你要什么：

| 入口 | 走什么 | 记账？ | 用途 |
|------|--------|:---:|------|
| `analysis-v2 evaluation submit` | `UnifiedEvaluator.evaluate(record=True)` | ✅ | 正式提交，出证书 |
| `analysis-v2 evaluation evaluate-batch` | 同上 + 批级 `fdr` | ✅ | 批量评估候选因子 |
| `analysis-v2 evaluation baseline` | 同上 | ✅ | 跑 BASELINE-1 参考基线 |
| `analysis-v2 evaluation scan` | `UnifiedEvaluator.evaluate(record=False)` | ❌ | 探索性粗筛，**无证据效力** |
| `evaluator.evaluate(spec)`（直接调 API） | 同上，`record` 默认 `False` | ❌ | 想记账必须显式传 `record=True` |
| `evaluator.quick_scan(expr)` | 只过 `QualityGate`，不出证书 | ❌ | 探索阶段快速看一眼 IC，不走 Gate 管道 |
| `evaluation/cli/` (`EvaluationEngine`) | 独立的大规模离线因子普查管道 | ❌ | 出报告；**不出 FactorCertificate**，与上面几行的证书不可直接比较 |

> `scripts/` 下的 `eval_*.py`/`assess_*.py` 一次性脚本各自为政，没有统一效力。
> 写新脚本前先看 `analysis-v2 evaluation` / `analysis-v2 eval` 能不能覆盖——
> `tests/test_scripts_governance.py` 冻结了脚本数量基线，逼这个决策。

## 子包结构

```
evaluation/
├── statistics/    Layer 1: 纯统计（IC、FDR、DSR、scoring、orthogonality）
├── gates/         Layer 1: 质量门（只用 statistics + core）
├── reporting/     Layer 1→2: 报告、证书、研究编排
├── robustness/    Layer 1: 稳健性数学（bootstrap、walk-forward、capacity、redundancy）
├── cli/           编排层：批量因子缓存评估管道
├── protocol/      序列化契约（v1.yaml + 加载器）
└── (root)         公共 API + 向后兼容垫片
```

## 子包依赖矩阵

| 子包 | 可以依赖 | 不能依赖 | 代表文件 |
|------|----------|----------|----------|
| `statistics/` | `core/`, `data/` | `backtesting/`, `reporting/` | IC、FDR、DSR、scoring、orthogonality |
| `gates/` | `statistics/`, `core/` | `reporting/`, `backtesting/` | OOSGate、FDRGate、QualityGate |
| `robustness/` | `statistics/`, `core/` | `reporting/`, `gates/`, `backtesting/` | bootstrap、walk_forward、capacity、redundancy |
| `reporting/` | `statistics/`, `gates/`, `backtesting/` | 无限制 | FactorReport、OOSCertificate、UnifiedEvaluator |
| `cli/` | 全部 | 无限制 | evaluate_batch、reporter |

## 分层规则示例

```python
# ✅ 合法：reporting/ 引用 statistics/
from analysis_v2.evaluation.statistics.quality_gate import QualityGate

# ✅ 合法：cli_commands 用完整路径
from analysis_v2.evaluation.reporting.oos_certificate import OOSCertificate

# ✅ 合法：用 evaluation/__init__ 的公共 API
from analysis_v2.evaluation import QualityGate, FactorMonitor

# ❌ 禁止：statistics/ 反过来引用 reporting/
from analysis_v2.evaluation.reporting.oos_certificate import ...  # NO
```

## 向后兼容

`evaluation/__init__.py` 用 `__getattr__` 做 lazy import——
旧式写法 `from analysis_v2.evaluation import fast_ic_eval` 仍能用，但会触发 deprecation warning。
