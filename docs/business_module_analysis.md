# 业务模块现状梳理

> 分析每个模块在业务上做什么，不涉及改造方案。

---

## 一、业务分层

按业务职责分 4 层，注意这和代码目录结构不完全一致：

```
Layer 3  应用层        研究挖掘、ML、评分、可视化、CLI
Layer 2  决策执行层     回测、择时、信号检测、因子评估
Layer 1  计算层        因子计算、技术指标、数据获取
Layer 0  基础层        配置、类型、工具、缓存、存储
```

---

## 二、模块业务地图

### Layer 0 — 基础层

| 模块 | 业务职责 | 核心内容 |
|------|----------|----------|
| `core/` | 框架基础能力 | 配置、类型、工具、异常、日志、并行、缓存、存储 |
| `data/` | 数据获取抽象 | 多数据源适配器 + 自动路由，对外暴露 ~90 个 API 方法 |

### Layer 1 — 计算层

| 模块 | 业务职责 | 核心内容 |
|------|----------|----------|
| `indicators/` | 纯技术指标计算 | MA/MACD/RSI/KDJ/Bollinger 等，纯函数，无数据获取 |
| `factors/` | 因子计算 | 20+ 类别、~90 个子模块，Barra/动量/波动率/财务/情绪等 |
| `factor_batch/` | 批量因子计算引擎 | 流水线式从原始数据→因子值，含 panel 构造和存储 |
| `data_download/` | 离线数据下载 | 从数据源拉取原始数据，存入 Parquet 缓存 |

### Layer 2 — 决策执行层

| 模块 | 业务职责 | 核心内容 |
|------|----------|----------|
| `signals/` | 择时信号检测 | 金叉死叉/背离/突破/RSRS/形态等离散信号 |
| `backtesting/` | 回测 + 组合优化 | 单/多因子回测、walk-forward、归因、风控、优化 |
| `evaluation/` | 因子/策略评估 | IC/IR/FDR/DSR/质量门/OOS 认证 |
| `timing_engine/` | 实时择时引擎 | tick/bar 构建、信号聚合、投票、持仓监控 |

### Layer 3 — 应用层

| 模块 | 业务职责 | 核心内容 |
|------|----------|----------|
| `mining/` | 遗传算法因子挖掘 | GA 自动发现新因子、冠军注册表、walk-forward 评估 |
| `ml/` | ML 因子组合 | LightGBM/XGBoost 训练、平台组件框架 |
| `scoring/` | 资产评分 | ETF/基金/组合/拥挤度评分 |
| `visualization/` | 可视化 | 图表 + 报告生成（Tear Sheet、HTML、Markdown） |
| `cli_commands/` | CLI 入口 | 各业务的 CLI 子命令 |
| `attribution/` | 归因分析 | 主题验证归因矩阵、判断日志 |
| `plugins/` | 研究插件目录 | 16 个研究方向的高级探索插件 |

### 其他

| 模块 | 业务职责 |
|------|----------|
| `integrations/` | 外部系统桥接（聚宽宽途等） |
| `failure_kb/` | 失败知识库，记录已知错误模式 |

---

## 三、core/ 内部现状

`core/` 实际承载了两类不同性质的代码：

### 基础设施（~20 个文件/目录）

```
config.py         配置加载
config_base.py    配置基类
types.py          类型定义、ABC/Protocol 契约
exceptions.py     异常体系
utils.py          通用工具
field_mapping.py  字段名标准化
run_context.py    Run 上下文
clock.py          时间源
lock.py           锁
parallel.py       并行执行
logging_config.py 日志配置
cache/            缓存抽象
store/            存储抽象
schemas/          表 schema 定义
```

### 领域计算逻辑（~17 个文件，混在 core/ 里）

```
ic_core.py         IC 计算核心（被引用 124×）
_ic_kernels.py     IC 加速核
fast_ic.py         快速 IC（9×）
metrics.py         评估指标（10×）
transform.py       信号变换（59×）
panel.py           截面面板组装（32×）
preprocess.py      数据预处理（3×）
symbols.py         股票池/代码工具（19×）
fin_cache.py       财务数据缓存（7×）
fin_normalize.py   财务数据归一化
eval_config.py     评估配置
strategy_config.py 策略配置
theme_config.py    主题配置
compute_tracker.py 计算跟踪
reporting.py       报告工具
factor_correlation.py 因子相关性
features.py        特征工程
```

**问题**：领域计算逻辑坐在最底层，和基础设施混在一起。`core/` 既有 `config.py`（纯基础设施）又有 `ic_core.py`（量化领域数学），业务边界不清晰。

---

## 四、依赖情况

### 正常依赖（上层依赖下层）

```
cli_commands → 所有层（编排层，依赖全部）
mining/ml    → factors, evaluation, backtesting（应用层依赖计算+决策层）
backtesting  → factors, signals, indicators（决策层依赖计算层）
signals      → indicators（信号依赖技术指标）
factors      → data, indicators（因子依赖数据和指标）
data         → core（数据层依赖基础层）
```

### 反向依赖（核心问题）

- `core/cli_utils.py` → `factors`（6 个 import）：基础层反向依赖因子层
- `core/symbols.py` → `data`：基础层反向依赖数据层
- `core/__init__.py` → `data`：基础层 re-export 数据层接口
- `core/theme_config.py` → `data`：基础层反向依赖数据层

### 跨层交叉依赖

- `factors/base.py` → `mining`（因子注册表依赖了挖掘的 plugin 发现机制）
- `factors/` → `signals`（signal_factors 桥接）
- `factor_batch/` → `indicators`（批量计算依赖了技术指标函数）
- `evaluation/` → `backtesting`（评估报告依赖回测引擎）
- `ml/` → `mining`（ML 平台依赖了挖掘的 GA runner）

---

## 五、直观观察

1. **core/ 混了两类东西**：基础设施和领域数学混在一起，中间没有分界线
2. **core/ 有反向依赖**：`cli_utils.py` 引用了 factors，`symbols.py` 引用了 data
3. **注册表实现不统一**：每个能力模块（factors/signals/gates/strategies）都有自己的注册表，接口签名各不相同
4. **发现机制靠硬编码**：`factors/__init__.py` 90 条手工 dict、`signals/__init__.py` 435 行 import、`data/router.py` 9 段 if/elif
5. **打包依赖重**：`lightgbm`/`akshare`/`tushare`/`matplotlib` 等全在硬 dependencies 里，extras 形同虚设

---

## 六、关键文件索引

| 文件 | 行数 | 说明 |
|------|------|------|
| `core/__init__.py` | 176 | core 的 re-export 清单 |
| `core/cli_utils.py` | 245 | 反向依赖 factors 的 6 个 import |
| `core/types.py` | 974 | ABC/Protocol 契约 + 所有 dataclass |
| `factors/__init__.py` | 274 | 90 条手工维护的懒加载 dict |
| `factors/base.py` | 1766 | FactorRegistry + FactorBase + category_data_map |
| `signals/__init__.py` | 435 | 216 行 import + 208 行 __all__ |
| `data/router.py` | 1334 | 9 段 if/elif 的 _init_sources + 硬编码优先级表 |
| `evaluation/gates/__init__.py` | 81 | 12 条显式 import + 12 条显式 register |
| `evaluation/gates/base.py` | 83 | Gate ABC + GateRegistry（最干净的实现之一） |
| `core/schemas/base.py` | 51 | TableRegistry（最简洁的注册表） |
| `ml/platform/registry/__init__.py` | 134 | ComponentRegistry（设计最现代的注册表） |
| `pyproject.toml` | 220+ | 硬 deps 与 extras 重复的打包配置 |