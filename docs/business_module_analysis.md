# 业务架构梳理 & 问题分析

> 不改代码，只做分析。按模块定位 + 依赖关系梳理。

---

## 一、模块全景

### 1.1 核心业务链（数据 → 回测）

```
data/  →  indicators/  →  factors/  →  evaluation/  ↔  backtesting/
  │                          │              │
  │                          │              └── signals/（择时信号）
  │                          │
  │                          └── factor_batch/（批量因子流水线）
  │
  └── data_download/（离线下载）
```

各模块定位：

| 模块 | 定位 | 说明 |
|------|------|------|
| `core/` | 框架底座 | 配置、类型、工具、缓存、存储。**混入了领域计算**（ic_core/transform/panel 等） |
| `data/` | 数据获取 | 多数据源适配器 + 自动路由 |
| `data_download/` | 离线下载 | 数据回填、离线缓存 |
| `indicators/` | 技术指标 | 纯函数：MA、MACD、RSI 等，无数据获取 |
| `factors/` | 因子计算 | 20+ 类别 ~90 子模块，因子注册表 |
| `factor_batch/` | 批量因子流水线 | 从原始数据到因子值的流水线 |
| `evaluation/` | 因子评估 | IC/IR/FDR/质量门/OOS 认证 |
| `signals/` | 择时信号 | 金叉死叉/背离/突破等离散信号 |
| `backtesting/` | 回测 + 组合 | 单/多因子回测、风控、归因、组合优化 |

### 1.2 外围/辅助系统

| 模块 | 定位 | 说明 |
|------|------|------|
| `mining/` | 因子挖掘（外围） | GA 自动发现新因子，产出注册到 factors/ |
| `ml/` | ML 因子组合（外围） | 拿到合格的因子，用 LightGBM 组合 |
| `scoring/` | 资产评分（外围） | ETF/基金/组合评分，本质是一种 evaluation |
| `visualization/` | 图表报告（辅助） | 只给 evaluation 和 backtesting 用 |
| `attribution/` | 归因分析（辅助） | 主题验证、判断日志、归因矩阵 |
| `timing_engine/` | 实时择时（辅助） | 实时市场信号执行 |
| `plugins/` | 研究插件（外围） | 16 个实验性研究方向，不参与主线 |
| `integrations/` | 外部桥接（外围） | 聚宽宽途等外部系统适配 |
| `failure_kb/` | 失败知识库（辅助） | 记录已知错误模式 |
| `cli_commands/` | CLI 入口 | 编排所有模块的命令 |

---

## 二、依赖关系

### 核心链依赖（单向，相对干净）

```
core(17) ← data(17+36) ← indicators(1)
                              ↓
                         factors(22+96 + 124 indicators + 24 data)
                              ↓
                    ┌─────────┴─────────┐
                    ▼                   ▼
               evaluation(53+6)    signals(5+19 indicators)
                    │                   │
                    └──────┬────────────┘
                           ▼
                      backtesting(11+2)
                           │
                           ├── visualization(3)  ← 辅助
                           └── timing_engine(6)  ← 辅助
```

### 外围依赖

```
mining  → core(45), factors(13), evaluation(5), data(2)
ml      → core(84), mining(5), evaluation(5), backtesting(5), factors(2), data(1)
scoring → core(3), evaluation(2), indicators(1), factors(1)
```

### 跨层/反向依赖（需关注）

```
core/cli_utils.py   → factors(6)    ← CLI 工具不该知道 factor 细节
core/__init__.py    → data(3)       ← 为了 re-export AbstractDataSource
evaluation          → backtesting(8) ← 评估报告里要跑回测
backtesting         → evaluation(3)  ← 回测要引用评估结果
```

---

## 三、问题分析

### Q1: 没列进来的包是什么定位？

| 包 | 定位 | 建议归类 |
|----|------|----------|
| `attribution/` | 主题验证归因，属于 evaluation 或 backtesting 的输出分析 | 辅助 → evaluation 相关 |
| `plugins/` | 研究插件目录，实验性方向，不参与主线 | 外围 |
| `integrations/` | 外部系统桥接（聚宽等） | 外围 |
| `failure_kb/` | 失败知识库，记录错误 | 辅助 |
| `calibration.py` | 校准模块 | 辅助 → evaluation 相关 |
| `thresholds.py` | 判定阈值配置 | 可归入 core 或 evaluation |

### Q2: mining 算什么？

**mining 定位：因子工厂（外围）**

- GA 挖掘运行 → 产出冠军因子 → 注册到 `FactorRegistry`（`factors/`）
- 它不是主线流程的一部分，是**定期执行的因子生产工具**
- 产出的因子沉淀到 `factors/` 后，被 evaluation 和 backtesting 当普通因子用
- **可以把 mining 看作独立于核心链的外围系统**

```
[mining/]  ← 独立运行
    │
    ▼ 产出冠军因子
[factors/]  ← 注册进去，变成普通因子
    │
    ▼
[evaluation/ → backtesting/]
```

### Q3: visualization 算什么？

**visualization 定位：辅助工具**

- 只被 `evaluation` 和 `backtesting` 引用（共 6 处）
- 不参与业务逻辑，只做图表渲染
- 属于「谁用谁引」的纯工具，不需要放到分层里

### Q4: ml 的地位？

**ml 定位：上层/外围系统**

当前依赖链：
```
ml → core(84), mining(5), evaluation(5), backtesting(5), factors(2), data(1)
```

ml 的工作流程：
1. 从 `factors/` 获取已计算的因子值
2. 从 `evaluation/` 获取因子质量评估结果
3. 用 LightGBM/XGBoost 组合
4. 通过 `backtesting/` 验证组合效果

**ml 和 core 的 84 处依赖**主要是因为 ml 内部大量用了 core 的工具函数。
如果 ml 独立出去，需要确认它自己的工具链是否完整。

```
已评估的合格因子
    │
    ▼
[ml/]  ← LightGBM 组合
    │
    ▼ 组合策略
[backtesting/]  ← 验证
```

### Q5: 简化分层

**建议 3 层 + 外围**

```
┌─────────────────────────────────────────────────────┐
│  框架底座（core/）                                   │
│  配置 · 类型 · 工具 · 缓存 · 存储                     │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│  核心业务链                                          │
│  data/ → indicators/ → factors/ → evaluation/ →     │
│  → signals/ → backtesting/                          │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│  外围系统（独立运行，不参与主线）                       │
│  mining/（因子挖掘 → 产出→ factors/）                 │
│  ml/（ML 组合 → 产出→ backtesting/）                  │
│  scoring/（资产评分）                                  │
│  plugins/（实验研究）                                  │
│  integrations/（外部桥接）                             │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│  辅助工具（谁用谁引）                                  │
│  visualization/  attribution/  timing_engine/        │
│  failure_kb/  cli_commands/                          │
└─────────────────────────────────────────────────────┘
```

### Q6: evaluation ↔ backtesting 的双向依赖，要不要合并？

当前情况：

```
evaluation → backtesting(8)    评估报告要跑回测
backtesting → evaluation(3)    回测要引用评估结果
```

**两种选择**：

**方案 A：不合并，走接口**
- evaluation 依赖 backtesting 是为了跑「快速分层回测」做 OOS 认证
- backtesting 依赖 evaluation 是为了引用质量门、FDR 结果
- 两边定义好接口（Protocol），不用硬 import 具体类，就能解开循环

**方案 B：合并为 `evaluation/`**
- 把 backtesting 的「快速回测」部分挪到 evaluation
- backtesting 只保留完整回测、组合优化、风控等重型功能
- 但改动量大，当前不推荐

**建议**：先不合并，用 Protocol 解耦。当前双向依赖量不大（8+3），先记录即可。

### Q7: scoring 是不是另一种 evaluation？

**是。scoring 是对不同资产类型的 evaluation。**

```
evaluation/   → 因子评估（IC/IR/FDR，判断因子好不好）
scoring/      → 资产评分（ETF/基金/组合，判断资产好不好）
```

共性是「评估打分」，区别是评估对象不同：
- `evaluation/` 评估**因子**（数值型，截面预测力）
- `scoring/` 评估**资产**（ETF/基金，多维度综合评分）

**建议**：业务上可以认为 scoring 是 evaluation 的扩展，但代码上不需要合并，
因为它们的评估对象、方法、输出格式都不一样。

### Q8: 注册表各管各的，最简方案是什么？

**核心问题**：12 个注册表，每个的 `register/get/list` 签名不一样。

**最简方案：统一约定，不做框架**

不改任何现有代码，只约定一个接口模式：

```python
# 每个注册表遵守这个模式即可
class XxxRegistry:
    @classmethod
    def register(cls, name, item): ...
    @classmethod
    def get(cls, name): ...
    @classmethod
    def list(cls): ...
    @classmethod
    def has(cls, name): ...
```

如果要动代码，最小改动是在 `core/` 加一个 `Registry` 基类：

```python
# core/registry.py — 30 行
class Registry:
    """最简单的注册表基类。各模块继承或直接复用。"""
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

各模块的注册表改成：

```python
# 原来
class FactorRegistry:
    __factors = {}
    @classmethod
    def register(cls, name, factor): ...
    @classmethod
    def get(cls, name): ...

# 改为
from analysis_v2.core.registry import Registry

FactorRegistry = Registry()  # 单例，全部复用
```

**不推荐**：自动发现、entry_points、泛型。这些是过度设计。

---

## 四、总结：当前问题优先级

| 优先级 | 问题 | 影响 | 建议动作 |
|--------|------|------|----------|
| P0 | `core/` 混了领域计算 | ic_core 被 124 处引用，但坐在最底层 | 把领域计算迁出 core/ |
| P1 | core/cli_utils.py 反向依赖 factors | 6 处 import，核心层反向依赖上层 | 移到 cli_commands/ |
| P2 | 注册表接口不统一 | 12 个注册表签名不同 | 加一个 30 行的 Registry 基类，统一约定 |
| P3 | 发现机制硬编码 | 4 处手工 import 墙 | 每个模块用 `__init_subclass__` 自注册 |
| P4 | evaluation ↔ backtesting 双向依赖 | 量不大（8+3） | 用 Protocol 解耦，暂不合并 |
| — | mining/ml/scoring 定位 | 清晰，无需改动 | 仅文档记录 |
| — | visualization 是辅助工具 | 清晰，无需改动 | 仅文档记录 |