# `evaluation/` — 因子评估模块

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
