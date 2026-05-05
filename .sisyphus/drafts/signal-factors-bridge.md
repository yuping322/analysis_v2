# Draft: 信号→因子桥接改造分析

## 当前架构分析

### signals/ 模块
- 120个 SignalBase 子类，分布在 25 个文件中
- `detect(symbol, end_date)` → `pd.DataFrame` 含 `{date, type, direction, strength, metadata}`
- 离散事件输出，稀疏

### factors/ 模块
- `FactorBase.compute(symbol, end_date)` → `pd.Series` (日期为索引的时序)
- `compute_batch(symbols, end_date)` → `pd.DataFrame(索引=日期, 列=股票)`
- 通过 `FactorAPI` → `FactorPipeline` → `compute_batch` 统一调用
- 注册: `FactorRegistry.register("name", instance_or_class)`

## 用户原始思路摘要
- 新建 `factors/signal_factors.py`
- `SignalStrengthFactor` 继承 `FactorBase` 
- `compute()` 内调用 `signal.detect()`，把 strength 按 direction 加权平均
- 在模块级别批量注册到 `FactorRegistry`
- 更新 `factors/__init__.py` 导入触发注册

## 需要修正的设计问题

### 问题1: `compute()` 返回值类型
- 用户方案: `weighted.mean()` → scalar (float)
- FactorBase 契约: `compute()` → `pd.Series` (日期索引)
- compute_batch 会把 scalar 包成 `pd.Series(0.5)` → concat 后是单行 DataFrame，与管道不兼容
- **结论**: 改为 `pd.Series` 按日期索引，每天的值是当日信号强度

### 问题2: `factor_type` 不存在
- 用户方案: `factor_type = "signal"`
- FactorBase 有 `category`，没有 `factor_type`
- **结论**: 用 `category = "signal"`

### 问题3: 返回 `None` -> `pd.Series(dtype=float)`
- 用户方案: `return None`
- compute_batch 期望 pd.Series，None 会被包成 `pd.Series(None)` 报错
- **结论**: 空时返回 `pd.Series(dtype=float)`

## 信号→因子的转换策略

核心思路: 把信号的离散事件转成每日的连续值

```
signals.detect() → [{date, direction, strength}]  
                  ↓
按日期聚合: buy=+strength, sell=-strength
                  ↓
SignalStrengthFactor.compute() → pd.Series(date=value)
                  ↓
compute_batch() → DataFrame(日期×股票)  ← 标准因子面板
                  ↓
FactorAPI 直接查、排序、选股
```

## 具体改造清单

### 1. 新建 `factors/signal_factors.py`
- SignalStrengthFactor(FactorBase)
  - __init__(signal_instance, name, polarity, window)
  - compute(): detect → 按方向赋权 → 按日期聚合 → 返回 Series
  - category = "signal"
- 模块级注册: 遍历所有信号类，用默认参数注册为因子

### 2. 修改 `factors/__init__.py`
- 加一行 `from . import signal_factors` 触发注册

### 3. 需要决定的问题
- [ ] 信号检测的 lookback 天数如何确定？（跟随信号自身参数 or 额外参数）
- [ ] 哪些信号类型要注册？（所有120个 or 子集）
- [ ] polarity 默认值如何确定？
