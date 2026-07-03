# Evaluation 模块重组：完成状态

> 原计划: 将 `evaluation/` 按 Layer 1 (纯因子统计) / Layer 2-3 (报告与证书) 分层，
> 消除 `gates/` → `reporting/` 反向依赖，把不属于 `statistics/` 的模块移入 `reporting/`。

---

## 完成项

### ✅ 子包结构创建

| 子包 | 状态 | 说明 |
|------|------|------|
| `evaluation/statistics/` | ✅ 完成 | Layer 1 纯因子统计 |
| `evaluation/reporting/`  | ✅ 完成 | Layer 1→2 报告与证书 |
| `evaluation/gates/`     | ✅ 完成 | 可插拔质量门 |
| `evaluation/cli/`       | ✅ 完成 | CLI 编排 |
| `evaluation/protocol/`  | ✅ 完成 | 序列化契约 |

### ✅ 文件移动: statistics/ → reporting/

2026-07-03 完成以下迁移：

| 源文件 | 目标 | 行数 |
|--------|------|------|
| `statistics/market_assessment/` | `reporting/market_assessment/` | ~3,600 |
| `statistics/eight_dimensions.py` | `reporting/eight_dimensions.py` | 578 |
| `statistics/evaluate_defense_alpha_theme.py` | `reporting/evaluate_defense_alpha_theme.py` | 2,000 |
| `statistics/package_protocol.py` | `reporting/package_protocol.py` | 336 |
| `statistics/certificate.py` | `reporting/certificate.py` | 73 |

### ✅ 外部导入路径更新

| 文件 | 旧路径 → 新路径 |
|------|----------------|
| `cli_commands/evaluation.py` | `statistics.certificate` → `reporting.certificate` |
| `cli_commands/evaluation.py` | `statistics.package_protocol` → `reporting.package_protocol` |
| `cli_commands/market_assessment.py` | `statistics.market_assessment` → `reporting.market_assessment` |
| `cli_commands/market_4d.py` | `statistics.market_assessment` → `reporting.market_assessment` |
| `cli_commands/research.py` | `statistics.eight_dimensions` → `reporting.eight_dimensions` |
| `cli_commands/research.py` | `statistics.evaluate_defense_alpha_theme` → `reporting.evaluate_defense_alpha_theme` |

### ✅ 内部导入路径更新 (moved files 内的自我引用)

| 文件 | 旧路径 → 新路径 |
|------|----------------|
| `market_assessment/` → 7 个文件 | `statistics.market_assessment` → `reporting.market_assessment` |
| `evaluate_defense_alpha_theme.py` | `from .fast_batch_evaluator` → `from analysis_v2.evaluation.statistics.fast_batch_evaluator` |

### ✅ `core/panel.py` — 面板工具下沉

`evaluation/panel_utils.py` 的 5 个纯函数 (build_factor_panel, build_returns_panel, align_panels,
panel_to_multiindex, multiindex_to_panel) 已下沉到 `core/panel.py`。
`evaluation/panel_utils.py` 保留为薄转发层。

### ✅ `data/panel_loader.py` — 缓存读取下沉

`mining/factor_panel.build_factor_panel()` 的缓存读取逻辑抽出为 `data/panel_loader.py`。
`mining/factor_panel.py` 保留为向后兼容转发层。
消除 `evaluation/ic_stability.py` 和 `evaluation/cap_stratification.py` 对 `mining/` 的反向依赖。

### ✅ 向后兼容

- `evaluation/__init__.py` 通过 `__getattr__` 提供 lazy imports
- 旧式导入如 `from analysis_v2.evaluation import fast_ic_eval` 触发 deprecation warning 但仍然工作
- lazy import 路径已更新: `.statistics.certificate` → `.reporting.certificate`
- lazy import 路径已更新: `.statistics.package_protocol` → `.reporting.package_protocol`
- `gates/__init__.py` 已修复: 所有 12 个 Gate 注册 + 公开别名

### ✅ Gate 注册修复

- 新增 `register_gate(_ADV)` 和 `register_gate(_ANTIOF)` (之前遗漏)
- 添加 12 个 Gate 的公开别名 (OOSGateWrapper, QualityGateWrapper, FDRGate, …)
- `__all__` 扩展: 从 4 个 → 12 个 Gate 全部导出
- 注册 8 个之前缺失的 Gate (CrossPoolGate, CrossAssetGate, WQGate, CalibrationGate, DSRGate, AntiOverfitGate, AdversarialGate, RegimeGate)

### ✅ `scoring/portfolio/evaluate.py` 旧式导入修复

`fast_ic_eval` 和 `compute_factor_correlation` 已从 `from analysis_v2.evaluation import fast_ic_eval`
改为直接路径：
- `from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval`
- `from analysis_v2.evaluation.statistics.factor_correlation import compute_factor_correlation`

### ✅ 删除 `statistics/market_assessment/` 残留副本

`market_assessment/` 迁移到 `reporting/` 后，`statistics/` 中残留了原始副本。
该副本通过内部 lazy import 引用 `reporting/market_assessment/`，违反了 Layer 1 → Layer 2 规则。
已删除，`reporting/market_assessment/` 为唯一正本。

## 设计决策

### ℹ️ OOS Gate 反向依赖

`gates/oos_gate.py` 通过 `TYPE_CHECKING` + 函数级 lazy import 引用 `reporting/oos_certificate.py`。

这是分层规则中唯一的例外：
- 运行时不导入，仅类型检查时使用
- `fast_batch_evaluator.py` 对 `reporting.unified` 的引用也采用相同模式（函数级 lazy import）
- 已在 `docs/refactor/evaluation_split.md` 中明确记录为可接受
- 备选方案（提取纯统计函数到 `statistics/oos.py`）可在未来需要时实施

## CI 验证命令

```bash
# Layer 1 → Layer 2: 预期只命中已知例外
rg "^from.*analysis_v2\.evaluation\.reporting" analysis_v2/evaluation/statistics/ -g '*.py'
rg "^from.*analysis_v2\.evaluation\.reporting" analysis_v2/evaluation/gates/ -g '*.py'

# Layer 1 → 应用层: 预期全清
rg "from.*(backtesting|mining|ml)" analysis_v2/evaluation/statistics/ -g '*.py'
rg "from.*(backtesting|mining|ml)" analysis_v2/evaluation/gates/ -g '*.py'

# 旧统计路径: 预期全清
rg "statistics\.(certificate|package_protocol|market_assessment|eight_dimensions|evaluate_defense_alpha_theme)" analysis_v2/ -g '*.py'

# Layer 2 → Layer 1: 允许
rg "from.*evaluation\.(statistics|gates)" analysis_v2/evaluation/reporting/ -g '*.py'
```

验证结果 (2026-07-03):

```bash
# 验收通过:
rg "from.*backtesting" analysis_v2/evaluation/statistics/ -g '*.py'          # → 0
rg "from.*backtesting" analysis_v2/evaluation/gates/ -g '*.py'              # → 0
rg "statistics\.(certificate|package|eight_dimensions|evaluate_defense)" .   # → 0
rg "from.*mining" analysis_v2/evaluation/statistics/ -g '*.py'              # → 0
rg "from.*mining" analysis_v2/evaluation/gates/ -g '*.py'                   # → 0

# 已知例外:
gates/oos_gate.py → reporting/oos_certificate  (TYPE_CHECKING, lazy function-level)
statistics/fast_batch_evaluator.py → reporting.unified (lazy function-level)
```

## Python import 验证

```bash
python3 -c "
from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval
from analysis_v2.evaluation.statistics.factor_correlation import compute_factor_correlation
from analysis_v2.evaluation.reporting.certificate import FactorEvaluationCertificate
from analysis_v2.evaluation.reporting.package_protocol import CandidatePackage, CandidatePackageManifest, CertificatePackage, PackageIO
from analysis_v2.evaluation.reporting.oos_certificate import OOSCertificate
from analysis_v2.evaluation.statistics.quality_gate import QualityGate
print('All imports OK')
"
```

## 最终验证结果 (2026-07-03)

```bash
# 旧 statistics.xxx 路径：0 引用 ✅
rg "statistics\.(certificate|package|eight_dimensions|evaluate_defense)" analysis_v2/ -g '*.py'

# mining 模块导入：0 引用 ✅
rg "^from.*mining" analysis_v2/evaluation/ -g '*.py'

# backtesting 导入 statistics/gates：0 引用 ✅
rg "^from.*backtesting" analysis_v2/evaluation/statistics/ -g '*.py'
rg "^from.*backtesting" analysis_v2/evaluation/gates/ -g '*.py'

# Python import 全部 OK ✅
python3 -c "
from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval
from analysis_v2.evaluation.statistics.factor_correlation import compute_factor_correlation
from analysis_v2.evaluation.reporting.certificate import FactorEvaluationCertificate
from analysis_v2.evaluation.reporting.package_protocol import CandidatePackage
from analysis_v2.evaluation.reporting.oos_certificate import OOSCertificate
from analysis_v2.evaluation.statistics.quality_gate import QualityGate
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
print('All imports OK')
"
```
