# 架构依赖问题分析

## 发现: 19 处违反 + 3 个循环依赖模式

---

## 🔴 红级 (必须修)

### 1. `core/cli_utils.py` → `factors/`（L0 导 L1）

```python
# core/cli_utils.py:58,86
from analysis_v2.factors.api.result import FactorResult
# core/cli_utils.py:118
from analysis_v2.factors.api.core import FactorAPI
# core/cli_utils.py:129,201
from analysis_v2.factors import FactorRegistry
```

**问题**：`cli_utils.py` 应只做格式化/渲染，不知晓 `FactorResult/FactorAPI`。这 4 个函数是业务展示逻辑，不应在 `core/`。

**修复**：把这几个函数移到 `cli_commands/_utils.py`，`core/cli_utils.py` 只保留纯展示工具（`_print_table`, `_display_width` 等）。

---

### 2. `factors/defense_panel_base.py` → `evaluation/`（L1 导 L3）

```python
# factors/defense_panel_base.py:42
from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data
```

**问题**：`factors/` 要加载原始数据不应依赖 `evaluation/`。该文件行 39 注释自己也写了 `Future migration: use FactorCache`。

**修复**：把 `load_raw_data()` 搬到 `core/store/` 或 `factor_batch/`。Factor Eval 不应该负责数据加载。

---

### 3. `factors/signal_factors.py` ↔ `signals/signal_factors.py` **循环**

```
factors/signal_factors.py    → from analysis_v2.signals.signal_factors import *
signals/signal_factors.py    → from analysis_v2.factors.base import FactorBase, FactorRegistry
```

**问题**：前者是一个 13 行的向后兼容存根，整个文件只是 re-export（自己注释也写"新代码请从 signals 导入"）。

**修复**：删除 `factors/signal_factors.py`（或改为 deprecation warning），把引用它的 3 处调用改为直接 `from signals.signal_factors`。

---

## 🟠 橙级 (设计异味)

### 4. `evaluation/statistics/` → `evaluation/reporting/`（同级反向依赖）

7 处导入，分散在 `fast_batch_evaluator.py`、`market_assessment/*.py`：

```python
# statistics/fast_batch_evaluator.py:397
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
# statistics/market_assessment/_pipeline.py:63-75 (4处)
from analysis_v2.evaluation.reporting.market_assessment import ...
```

**问题**：`statistics/`（统计计算）不应依赖 `reporting/`（报告展示）。这使 `evaluation/` 内部形成循环。

**根因**：`market_assessment/` 放在 `statistics/` 下但依赖 `reporting/`。`fast_batch_evaluator` 的路由逻辑耦合了报表生成。

**修复建议**：
- 把 `market_assessment/` 整体提到 `evaluation/` 顶层或合入 `reporting/`
- `fast_batch_evaluator._route_candidates()` 的报表逻辑抽出到 `reporting/`

---

### 5. `evaluation/statistics/scoring.py` → `evaluation/cli/config.py`

```python
# statistics/scoring.py:30
from analysis_v2.evaluation.cli.config import ScoringConfig
```

**问题**：`statistics/` 需要阈值配置，但跑到 `cli/` 去取。CLI 配置不应被业务模块导入。

**修复**：`ScoringConfig` 搬到 `evaluation/config.py` 顶层，`cli/config.py` 只是 re-export。

---

### 6. `core/symbols.py` → `data_download/`（L0 内部反向）

```python
# core/symbols.py:363
from analysis_v2.data_download.config import DEFAULT_SYMBOLS
# core/symbols.py:399
from analysis_v2.data_download.downloader import DataDownloader
```

**问题**：`data_download/` 依赖 `core/`，现在 `core/` 又反向依赖 `data_download/`，形成跨包软循环。

**修复**：`DEFAULT_SYMBOLS` 搬到 `core/config.py`（本来就是常量）。`DataDownloader._get_fund_codes()` 逻辑移至 `core/symbols.py` 或通过 `data/` 层获取。

---

## 🟡 黄级 (轻微)

### 7. `indicators/qlib.py` → `core/config.py`

```python
# indicators/qlib.py:39
from analysis_v2.core.config import TEMP_DIR
```

**问题**：`indicators/` 号称零内部依赖纯函数包，却导了 `core.config`。

**修复**：把 `TEMP_DIR` 作为默认参数传入，或直接把值写为 `Path(tempfile.gettempdir())` 做 fallback。

---

## 架构原则检查结果

| 原则 | 结果 | 严重度 |
|------|------|--------|
| L0 不导上层 | ❌ 8 违反（6 来自 cli_utils.py → factors, 2 来自 symbols.py → data_download） | 🔴 |
| L1(indicators) 零内部依赖 | ❌ 1 违反（qlib.py → core.config） | 🟡 |
| L1(factors) 不导 L2+ | ❌ 3 违反（signal_factors → signals, defense_panel_base → evaluation） | 🔴 |
| L2(signals) 不导 L3+ | ✅ 0 违反 | — |
| L2(layer) 单向 | ❌ factors↔signals 循环 | 🔴 |
| evaluation/statistics 不导 reporting | ❌ 7 违反 | 🟠 |
| evaluation/内部不跨级 | ❌ 5 (scoring→cli) | 🟠 |
| 无循环依赖 | ❌ 3 个循环模式 | 🔴 |

---

## 修复优先级

```
P0 (立即)        删除 factors/signal_factors.py + 迁移3处调用
P0 (立即)        core/cli_utils.py → cli_commands/_utils.py
P1 (本周)        defense_panel_base.py 改用 FactorCache 替代 load_raw_data
P1 (本周)        core/symbols.py → data_download 依赖切断
P2 (本月)        evaluation/statistics ↔ reporting 循环解耦
P2 (本月)        ScoringConfig 从 cli/ 移到 evaluation/ 顶层
P3 (随缘)        indicators/qlib.py 删掉 analtsis_v2 导入
```
