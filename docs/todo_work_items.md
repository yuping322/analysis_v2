# 待办工作清单

> 按优先级排，每项说明做什么、怎么做、不做什么。

---

## P0: core/ 领域计算迁出

**现状**：`core/` 混着基础设施和领域计算，比如 `ic_core`（124× 引用）坐在最底层。

**做什么**：把领域计算文件从 `core/` 搬到 `core/domain/` 子目录。

```
core/                     core/
├── config.py             ├── config.py        ← 不动
├── types.py              ├── types.py         ← 不动
├── utils.py              ├── utils.py         ← 不动
├── cache/                ├── cache/
├── ic_core.py       →    ├── domain/
├── transform.py          │   ├── ic_core.py
├── panel.py              │   ├── transform.py
├── symbols.py            │   ├── panel.py
├── metrics.py            │   ├── symbols.py
├── fast_ic.py            │   ├── metrics.py
├── fin_cache.py          │   ├── ...
└── ...                   └── ...
```

**怎么做**：
1. 新建 `core/domain/__init__.py`
2. 搬文件，不改内容
3. `core/__init__.py` 加 `from .domain import *` 保持兼容
4. 不改任何调用方

**不做什么**：不改业务逻辑、不改函数签名、不重构代码。

**工作量**：约 30 分钟（搬文件 + 改 `__init__.py`）

---

## P1: cli_utils.py 移到 cli_commands/

**现状**：`core/cli_utils.py` 反向依赖 `factors`（6 处 import），因为 CLI 渲染工具放在了 core 里。

**做什么**：把 `core/cli_utils.py` 搬到 `cli_commands/_shared.py`。

**怎么做**：
1. 新建 `cli_commands/_shared.py`
2. 把 `core/cli_utils.py` 内容复制过去
3. `core/cli_utils.py` 改为 `from cli_commands._shared import *`（兼容 shim）
4. 改 `core/__init__.py` 去掉 `cli_utils` 的导出

**不做什么**：不改函数逻辑、不改调用方签名。

**工作量**：约 15 分钟

---

## P2: 加一个 Registry 基类

**现状**：12 个注册表，各自实现自己的 `register/get/list`，签名不统一。

**做什么**：在 `core/` 加一个 30 行的 `Registry` 基类。

```python
# core/registry.py
class Registry:
    def __init__(self):
        self._items = {}

    def register(self, name, item):
        self._items[name] = item

    def get(self, name):
        return self._items.get(name)

    def list(self):
        return list(self._items.keys())

    def has(self, name):
        return name in self._items
```

**怎么做**：
1. 新建 `core/registry.py`，写 Registry 基类
2. 选一个注册表做试点（比如 `GateRegistry`），改成继承 `Registry`
3. 其余注册表暂不改，等后续需要时再改

**建议试点**：`evaluation/gates/base.py` 的 `GateRegistry`（最干净，83 行，容易改）

**不做什么**：不改所有注册表、不搞泛型、不搞自动发现、不搞 entry_points。

**工作量**：约 10 分钟（加文件）+ 10 分钟（改试点）

---

## P3: 发现机制硬编码 → __init_subclass__ 自注册

**现状**：
- `signals/__init__.py`：435 行手工 import + __all__
- `evaluation/gates/__init__.py`：12 条 import + 12 条 register
- `factors/__init__.py`：90 条手工 lazy dict

**做什么**：用 `__init_subclass__` 让子类自动注册，删掉手工 import 墙。

**示例（Signals）**：
```python
# signals/base.py
class SignalBase:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        SignalRegistry.register(cls.__name__, cls)
```

**怎么做**（逐个来）：
1. **先改 gates**（最简单，只有 12 个）：
   - `Gate.__init_subclass__` 自动调 `GateRegistry.register`
   - 删 `gates/__init__.py` 的 12 条 import + 12 条 register
2. **再改 signals**（435 行，最大块）：
   - `SignalBase.__init_subclass__` 自动注册
   - 把 `signals/__init__.py` 压缩到 10 行（只保留 `SignalBase` + `SignalRegistry`）
3. **最后改 factors**（90 条 lazy dict，依赖顺序问题）：
   - 确定能否去掉 commercial 和 guosheng 的顺序依赖
   - 如果顺序依赖去不掉，保留 lazy dict 只做增量清理

**不做什么**：不改 factors 的顺序依赖（如果去不掉就先不动）、不搞 entry_points、不搞目录扫描。

**工作量**：
- gates：15 分钟
- signals：30 分钟
- factors：待评估（视顺序依赖复杂度）

---

## P4: evaluation ↔ backtesting 用 Protocol 解耦

**现状**：双向依赖（evaluation → backtesting 8 处，backtesting → evaluation 3 处），靠具体类名硬 import。

**做什么**：定义 Protocol，两端只依赖接口。

```
# 当前
evaluation/evaluator.py → import backtesting.runner.BacktestRunner
backtesting/engine.py   → import evaluation.statistics.quality_gate.QualityGate

# 改为
evaluation/evaluator.py → import BacktestProtocol（定义在 core/types.py 或 evaluation/protocols.py）
backtesting/engine.py   → import QualityGateProtocol（同上）
```

**怎么做**：
1. 在 `evaluation/protocols.py` 定义 `BacktestProtocol`（只包含 evaluation 需要的回测接口）
2. 在 `backtesting/protocols.py` 定义 `QualityGateProtocol`（只包含 backtesting 需要的评估接口）
3. `backtesting/runner.py` 实现 `BacktestProtocol`
4. `evaluation/gates/quality_gate.py` 实现 `QualityGateProtocol`
5. 两端改 import 为 Protocol

**不做什么**：不改函数逻辑、不改业务语义、不合并模块。

**工作量**：约 1-2 小时

---

## 汇总

| 优先级 | 任务 | 工作量 | 难度 | 前置条件 |
|--------|------|--------|------|----------|
| P0 | core/domain 领域计算迁出 | 30 分钟 | 低 | 无 |
| P1 | cli_utils.py 移到 cli_commands/ | 15 分钟 | 低 | 无 |
| P2 | Registry 基类 | 20 分钟 | 低 | 无 |
| P3 | gates 用 __init_subclass__ 自注册 | 15 分钟 | 低 | 无 |
| P3 | signals 用 __init_subclass__ 自注册 | 30 分钟 | 中 | P2 完成 |
| P3 | factors 清理 lazy dict | 待评估 | 中高 | 需确认顺序依赖 |
| P4 | evaluation ↔ backtesting Protocol 解耦 | 1-2 小时 | 中 | 无 |

**建议顺序**：P0 → P1 → P2 → P3(gates) → P3(signals) → P4

**先做 P0（core/domain）**，因为它最便宜、影响最大。做完后 core/ 的基础设施和领域计算就分开了，后续所有改动都更清晰。