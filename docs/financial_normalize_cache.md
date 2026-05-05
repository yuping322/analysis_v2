# 财务数据标准化缓存方案

## 背景

### 问题描述

计算多个财务因子时，同一张财务报表（如利润表）会被重复读取和标准化多次。例如计算 `AccountReceivableTurnoverFactor`、`AccountsPayableTurnoverDaysFactor`、`GrossIncomeRatioFactor` 时：

```python
# 每个因子独立调用
class AccountReceivableTurnoverFactor:
    def compute(self, symbol, ...):
        income_raw = self.data_source.get_financial(symbol, table="income")  # 读取
        income = _normalize_income(income_raw)  # 标准化
        ...

class AccountsPayableTurnoverDaysFactor:
    def compute(self, symbol, ...):
        income_raw = self.data_source.get_financial(symbol, table="income")  # 再次读取
        income = _normalize_income(income_raw)  # 再次标准化
        ...
```

**同一张利润表被标准化了 3 次，资产负债表被标准化了 2 次。**

### 数据

- `get_financial()` 调用次数：**203 次**
- `_normalize_*()` 调用次数：**121 次**
- 使用标准化的因子占比：约 60%
- 不使用标准化、直接用中文列名的因子占比：约 40%

### 影响范围

- `style_quality.py`：约 100 次 `_normalize_*` 调用
- `financials.py`：约 20 次 `_normalize_*` 调用

---

## 方案设计

### 核心思路

**在 normalize 函数层面加缓存，不修改 FactorBase 保持其轻量。**

```
原始方案对比：

缓存方案A（基类缓存）：
  └── FactorBase._financial_cache - 重，跨因子共享难

缓存方案B（normalize 函数缓存）：
  └── 模块级 LRU + 批量清理 - 轻量，作用域清晰

推荐方案B
```

### 实现设计

#### 1. 新建标准化工具模块

```python
# analysis_v2/factors/normalize.py

from functools import lru_cache
from typing import Literal

_normalize_cache = {}

def clear_cache():
    """批量计算后清理缓存"""
    _normalize_cache.clear()

def _make_cache_key(symbol: str, table: Literal["income", "balance", "cashflow"]) -> str:
    return f"{symbol}:{table}"

def normalize_income(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    """标准化利润表（带缓存）"""
    if df is None or df.empty:
        return pd.DataFrame()

    key = _make_cache_key(symbol, "income")
    if key in _normalize_cache:
        return _normalize_cache[key]

    result = _do_normalize_income(df)
    _normalize_cache[key] = result
    return result

# ... balance, cashflow 类似
```

#### 2. 修改现有 normalize 调用

```python
# 原来
income = _normalize_income(income_raw)

# 改为
income = normalize_income(symbol, income_raw)
```

#### 3. 批量计算入口添加清理

```python
# FactorComputer.compute() 或 FactorRegistry.compute_factors_batch()
# 批量计算开始前清理
_normalize_cache.clear()

for name in factor_names:
    results[name] = FactorRegistry.compute_batch(...)

# 批量计算结束后清理
_normalize_cache.clear()
```

---

## 问题点分析

### 1. 两个模块各有一份 normalize 函数

- `style_quality.py`：`_normalize_income`, `_normalize_balance`, `_normalize_cashflow`
- `financials.py`：`_normalize_income`, `_normalize_balance`, `_normalize_cashflow`

**问题**：两份代码重复，缓存无法跨模块共享。

**解决**：抽取为统一模块 `factors/normalize.py`，两处都从那里导入。

### 2. 缓存 key 设计

```python
# 当前方案
key = f"{symbol}:{table}"

# 问题：不同日期/count 的数据会混淆
# 例如：end_date 不同，返回的数据范围不同
```

**解决**：缓存数据时存储完整的历史数据窗口，因子内部按 end_date/count 截取。缓存 key 只需要区分 symbol + table 即可。

### 3. 缓存清理时机

```python
# 方案A：在 compute_factors_batch 入口清理
FactorRegistry.compute_factors_batch():
    _normalize_cache.clear()
    for name in names:
        results[name] = cls.compute_batch(...)
    _normalize_cache.clear()  # 尾部清理

# 问题：批量计算中途失败可能导致缓存未清理
```

**解决**：使用 try/finally 保证清理

```python
_normalize_cache.clear()
try:
    for name in names:
        results[name] = cls.compute_batch(...)
finally:
    _normalize_cache.clear()
```

### 4. 内存占用

```python
# 无限制缓存的问题
_normalize_cache = {}  # 可能无限增长

# 场景：批量计算 3000 个股票的因子，每个股票 3 张报表
# 缓存条目：3000 * 3 = 9000 条 DataFrame
```

**解决**：使用 `functools.lru_cache` 或手动 LRU 限制大小

```python
from functools import lru_cache

@lru_cache(maxsize=2000)
def normalize_income_cached(symbol, df_id):
    # df_id 可以是数据内容的 hash 或 DataFrame 对象的 id
    ...

# 或者手动实现 LRU
from collections import OrderedDict

class NormalizeCache:
    def __init__(self, maxsize=1000):
        self.cache = OrderedDict()
        self.maxsize = maxsize

    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def set(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.maxsize:
            self.cache.popitem(last=False)

_normalize_cache = NormalizeCache(maxsize=1000)
```

---

## 具体改动清单

### 1. 新建 `analysis_v2/factors/normalize.py`

```python
"""财务报表标准化工具（带缓存）"""

from functools import lru_cache
from collections import OrderedDict
import pandas as pd

class NormalizeCache:
    """LRU 缓存"""
    def __init__(self, maxsize=1000):
        self.cache = OrderedDict()
        self.maxsize = maxsize

    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def set(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            self.cache[key] = value
            if len(self.cache) > self.maxsize:
                self.cache.popitem(last=False)

    def clear(self):
        self.cache.clear()

_normalize_cache = NormalizeCache(maxsize=1000)

INCOME_FIELD_MAP = {...}
BALANCE_FIELD_MAP = {...}
CASHFLOW_FIELD_MAP = {...}

def normalize_income(symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    key = f"{symbol}:income"
    cached = _normalize_cache.get(key)
    if cached is not None:
        return cached
    result = _do_normalize(df, INCOME_FIELD_MAP)
    _normalize_cache.set(key, result)
    return result

# ... normalize_balance, normalize_cashflow 类似

def clear_cache():
    _normalize_cache.clear()
```

### 2. 修改 `style_quality.py`

- 删除本地 `_normalize_*` 函数
- 从 `normalize` 模块导入
- 调用处：`income = _normalize_income(income_raw)` → `income = normalize_income(symbol, income_raw)`

### 3. 修改 `financials.py`

- 删除本地 `_normalize_*` 函数
- 从 `normalize` 模块导入
- 调用处同样修改

### 4. 修改批量计算入口

在 `FactorRegistry.compute_factors_batch()` 或 `FactorComputer.compute()` 中：

```python
from .normalize import clear_cache

def compute_factors_batch(cls, names, symbols, ...):
    clear_cache()
    try:
        results = {}
        for name in names:
            results[name] = cls.compute_batch(name, symbols, ...)
        return results
    finally:
        clear_cache()
```

---

## 兼容性问题

### A 类因子（使用标准化）

```python
# 改前
income = _normalize_income(income_raw)
revenue = income["operating_revenue"]

# 改后
income = normalize_income(symbol, income_raw)
revenue = income["operating_revenue"]
```

**兼容**：字段名不变，逻辑不变。

### B 类因子（不使用标准化）

```python
# 这类因子直接用中文列名
oni = _get_col(income, ["operate_net_income", "经营活动净收益"])
```

**兼容**：B 类因子不走 normalize 逻辑，不受影响。

---

## 测试验证

```python
def test_normalize_cache():
    from analysis_v2.factors.normalize import normalize_income, clear_cache

    clear_cache()

    df = pd.DataFrame({"净利润": [100, 200]})
    result1 = normalize_income("000001.SZ", df)
    result2 = normalize_income("000001.SZ", df)  # 应命中缓存

    assert result1 is result2  # 同一对象

def test_batch_clear():
    from analysis_v2.factors.normalize import normalize_income, clear_cache

    clear_cache()
    df = pd.DataFrame({"净利润": [100]})

    normalize_income("000001.SZ", df)
    assert len(_normalize_cache.cache) == 1

    clear_cache()
    assert len(_normalize_cache.cache) == 0
```

---

## 性能预估

假设：
- 批量计算 100 个因子 × 100 只股票
- 每个因子平均需要 income + balance 两张表
- 缓存命中率 80%（前几个因子预热，后续命中）

```
优化前：
  get_financial: 100 因子 × 100 股票 × 2 表 = 20,000 次
  _normalize_* : 100 因子 × 100 股票 × 2 表 = 20,000 次

优化后：
  get_financial: 3 表 × 100 股票 × 1 次 = 300 次（假设数据源已有批量优化）
  normalize    : 同上 300 次（命中缓存后跳过）
```

实际提升取决于：
1. 数据源的批量获取能力
2. 缓存命中率
3. 标准化操作的计算成本（字段映射本身开销较小）