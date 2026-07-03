# 插件化改造方案

## 现状

5 种注册模式并存：

| 模式 | 使用方 | 数量 |
|------|--------|------|
| `Registry` 子类（classmethod） | GateRegistry, SignalRegistry | 2 ✅ |
| `__init_subclass__` + 自建 dict | BaseStrategy | 1 |
| 模块级 dict + 装饰器 | mining plugin, expression funcs | 2 |
| ABC 无注册表 | Trigger, RegimeDetector | 2 |
| 无接口（自由函数/独立类） | risk, optimizer, indicator, chart, scoring, CLI | 6 |

---

## 改造原则

1. **已有 Registry 子类的** → 不改
2. **已有 ABC 但无注册表的** → 加 Registry 子类
3. **自由函数的** → 加 Protocol + Registry
4. **模块级 dict 的** → 加装饰器，保持 dict 不动（不迁移到 Registry）
5. **已有独立复杂模式的** → 不改

---

## 逐项方案

### P0（已做完）

| 项目 | 状态 |
|------|------|
| Gate + GateRegistry | ✅ `Registry` 子类 |
| Signal + SignalRegistry | ✅ `Registry` 子类 |

---

### P1 — 5 项

#### 1. Trigger（triggers/）

**现状**：`Trigger(ABC)` in `timing_engine/runner.py:48`，3 个实现，**无注册表**。

**方案**：加 `trigger.py`，新建 `TriggerRegistry(Registry)` + 自动注册。

```
timing_engine/
├── runner.py          # Trigger ABC（保留）
├── trigger.py         ← 新增：TriggerRegistry + register_trigger()
├── triggers/          ← 新增：TimerTrigger / BarTrigger / ReplayTrigger 迁入
```

```python
# timing_engine/trigger.py（~20 行）
from analysis_v2.core.registry import Registry

class TriggerRegistry(Registry):
    _items: ClassVar[dict[str, type[Trigger]]] = {}

    @classmethod
    def register(cls, trigger_cls: type[Trigger]) -> type[Trigger]:
        name = getattr(trigger_cls, "name", None) or trigger_cls.__name__
        cls._items[name] = trigger_cls
        return trigger_cls

register_trigger = TriggerRegistry.register
```

Trigger ABC 加 `__init_subclass__` 自动注册。

**改动文件**：1 新建 + 3 个 trigger 加 name attribute
**典型耗时**：1 人·时

---

#### 2. OptimizerPlugin

**现状**：`backtesting/optimization.py` 中 4 个自由函数，**无接口**。

**方案**：定义 `OptimizerProtocol`（或 ABC）+ 简单注册表。

```python
# backtesting/optimizer_plugin.py（~40 行）
from typing import Protocol, runtime_checkable

@runtime_checkable
class OptimizerProtocol(Protocol):
    def __call__(self, cov: np.ndarray, expected_returns: np.ndarray | None = None,
                 constraints: OptimizationConstraints | None = None) -> OptimizationResult: ...
```

用一个 dict 注册已有的 4 个函数：
- `ledoit_wolf_shrinkage`
- `_solve_with_industry_constraints`
- 等

```python
_OPTIMIZERS: dict[str, OptimizerProtocol] = {}

def register_optimizer(name: str, fn: OptimizerProtocol) -> None: ...
def get_optimizer(name: str) -> OptimizerProtocol: ...
def list_optimizers() -> list[str]: ...
```

**为什么不继承 Registry**：Optimizer 是 `Callable`，不是类。Protocol + dict 更自然。

**改动文件**：1 新建（`optimizer_plugin.py`）+ optimizer 注册
**典型耗时**：0.5 人·时

---

#### 3. RiskPlugin

**现状**：`backtesting/risk_*.py` 中 28 个自由函数，**无接口**。

**方案**：同 Optimizer — 一个 `RiskMetric` Protocol + 简单 dict 注册表。

```python
# backtesting/risk_plugin.py（~40 行）
class RiskMetric(Protocol):
    name: str
    category: str  # "volatility" | "drawdown" | "benchmark" | "decomp" | "position"
    def compute(self, *args, **kwargs) -> Any: ...
```

用函数式接口 + 注册表注册所有 risk 函数。不包装成类。

**改动文件**：1 新建（`risk_plugin.py`）
**典型耗时**：1 人·时

---

#### 4. Strategy（评估：不改）

**现状**：`BaseStrategy(ABC)` + `StrategyRegistry`（实例级，带版本管理）。

**结论**：**不改**。StrategyRegistry 的版本管理逻辑与 Registry 基类差异过大。现有模式已能用。

---

#### 5. ML Component（评估：不改）

**结论**：**不改**。`__new__` 单例 + 实例级方法，与 Registry 基类模式不兼容。

---

#### 6. FactorMiner

**现状**：`GeneticMiner` + `RobustGeneticMiner`（2 个具体类），**无基类**。

**方案**：定义 `FactorMiner(ABC)` + `MinerRegistry(Registry)`。

```python
# mining/base.py（~20 行，新建）
from abc import ABC, abstractmethod
from analysis_v2.core.registry import Registry

class FactorMiner(ABC):
    name: str = ""

    @abstractmethod
    def mine(self, base_factors: list[str], data, **kwargs) -> MiningResult: ...

class MinerRegistry(Registry):
    _items: ClassVar[dict[str, type[FactorMiner]]] = {}
```

`GeneticMiner` 和 `RobustGeneticMiner` 改为继承 `FactorMiner`。

**改动文件**：1 新建（`mining/base.py`）+ 2 个 miner 加继承
**典型耗时**：1 人·时

---

### P2 — 6 项

#### 7. IndicatorPlugin

**现状**：`indicators/` 中 40+ 个纯函数（MA, MACD, RSI, KDJ...），**无接口**。

**方案**：定义 `IndicatorFn` 类型别名 + 注册表。不包装成类，不增加运行时开销。

```python
# indicators/registry.py（~30 行，新建）
from typing import Callable, Protocol

class IndicatorFn(Protocol):
    name: str
    description: str
    def __call__(self, *args, **kwargs) -> pd.Series | pd.DataFrame: ...

_INDICATORS: dict[str, IndicatorFn] = {}

def register_indicator(fn=None, *, name=None, description=""): ...
def get_indicator(name: str) -> IndicatorFn: ...
def list_indicators() -> list[str]: ...
```

对所有 indicator 函数加 `@register_indicator` 装饰器。

**典型耗时**：2 人·时（40 个函数加装饰器）

---

#### 8. 表达式函数

**现状**：`factors/expression/functions.py` 中 `EXPRESSION_FUNCS: dict`（~60 个操作符）。

**方案**：加 `@expression_function` 装饰器，自动注册到 `EXPRESSION_FUNCS`。不迁移到 Registry。

```python
# factors/expression/decorators.py（~15 行，新建）
_EXPRESSION_FUNCS: dict[str, Callable] = {}

def expression_function(name: str, phase: int = 1):
    def deco(fn):
        _EXPRESSION_FUNCS[name] = fn
        _EXPRESSION_FUNCS[name.lower()] = fn  # 别名
        return fn
    return deco
```

逐步替换现有 `EXPRESSION_FUNCS` 和 `PHASE2_FUNCS` 的手动字典更新。

**典型耗时**：1 人·时

---

#### 9. OutputHandler

**现状**：`timing_engine/output.py` 中 `OutputHandler = Callable[[OutputEvent], None]`（3 个 handler）。

**方案**：定义 `OutputHandler(ABC)` + `OutputRegistry(Registry)`。

```python
# timing_engine/output_plugin.py（~20 行，新建）
from abc import ABC

class OutputHandler(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...
    @abstractmethod
    def handle(self, event: OutputEvent) -> None: ...

class OutputRegistry(Registry):
    _items: ClassVar[dict[str, type[OutputHandler]]] = {}
```

保持 `OutputBus` 的 observer 模式不变，加一层注册表供 CLI 发现。

**典型耗时**：0.5 人·时

---

#### 10. CLI 命令（评估：不改）

**现状**：`_LazyDomain` 模式，11 个 domain，每个暴露 `register(subparsers)` 函数。

**结论**：**不改**。`_LazyDomain` 的 lazy 加载 + `register(subparsers)` 是 CLI 框架层约定，与注册表模式目标不同。

---

#### 11. ScoringPlugin

**现状**：`scoring/` 中 4 个独立 scorer（ETF, fund, crowding, portfolio），**无接口**。

**方案**：定义 `Scorer(ABC)` + `ScoringRegistry(Registry)`。

```python
# scoring/base.py（~20 行，新建）
class Scorer(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...
    @abstractmethod
    def score(self, symbol: str, **kwargs) -> ScoringResult: ...

class ScoringRegistry(Registry):
    _items: ClassVar[dict[str, type[Scorer]]] = {}
```

4 个 scorer 改为继承 `Scorer`。

**典型耗时**：1 人·时

---

#### 12. ChartPlugin

**现状**：`visualization/charts/` 中 50+ 个自由函数，**无接口**。

**方案**：最轻量的处理 — 只定义 `ChartFunction` 类型别名 + 注册表。不包装成类。

```python
# visualization/charts/registry.py（~30 行，新建）
class ChartFn(Protocol):
    name: str
    category: str
    def __call__(self, *args, **kwargs) -> Any: ...

_CHARTS: dict[str, ChartFn] = {}
def register_chart(name: str, category: str = "general"): ...
```

对常用图表函数加装饰器。

**典型耗时**：2 人·时（量较大，可分批）

---

### P3 — 2 项

#### 13. Mining Plugin（评估：不改）

**现状**：`mining/plugin.py` 中 `@register_plugin` 装饰器 + `_PLUGINS` dict（27 个 plugin）。已有完整的 `list_plugins` / `get_plugin` / `run_plugin` / `auto_discover` API。

**结论**：**不改**。现有模式已完善。如果后续需要，可考虑将 `_PLUGINS` dict 包装成 `Registry` 子类，但收益不大。

---

#### 14. RegimePlugin

**现状**：`RegimeDetector` + `LimitRegimeDetector`（2 个），**无基类无注册表**。

**方案**：定义 `RegimeDetector(ABC)` + `RegimeRegistry(Registry)`。

```python
# timing_engine/regime_plugin.py（~20 行，新建）
from abc import ABC

class RegimePlugin(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...
    @abstractmethod
    def detect(self, data, **kwargs) -> RegimeResult: ...

class RegimeRegistry(Registry):
    _items: ClassVar[dict[str, type[RegimePlugin]]] = {}
```

**典型耗时**：0.5 人·时

---

## 汇总

| 一路线 | 项目 | 操作 | 文件数 | 预估工时 |
|--------|------|------|--------|----------|
| ✅ 已做完 | Gate, Signal | 继承 Registry | 2 | 0 |
| 🟢 新建 ABC + Registry | Trigger, FactorMiner, OutputHandler, Scorer, RegimePlugin | 新建 base + 注册表，加自动注册 | 5 新建 + 12 改 | ~4h |
| 🔵 Protocol + dict | Optimizer, RiskPlugin, Indicator, Chart, Expression | 新建注册表，加装饰器，不改类结构 | 5 新建 + ~130 个装饰器 | ~5h |
| ⚪ 不改 | Strategy, ML Component, CLI, Mining Plugin | 文档记录 | 0 | 0 |

**总计**：~10 个新建文件，~10 个修改文件，~9 人·时。