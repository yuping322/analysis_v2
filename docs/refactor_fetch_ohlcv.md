# 移除 `_fetch_ohlcv` 方法重构方案

## 背景

当前 `FactorBase` 中定义了 `_fetch_ohlcv` 方法，用于：
1. 根据 `kwargs["count"]` 计算实际获取数据量 (`count + warmup` 或 `default_count`)
2. 调用 `data_source.get_stock_daily` 获取数据
3. 返回 `(DataFrame, count)` 元组

调用方再通过 `_trim_result(result, count)` 裁剪到原始请求数量。

这种设计存在以下问题：
- **warmup 逻辑分散**：warmup 在获取时添加，在结果裁剪时移除，分离在不同位置
- **职责不清晰**：数据获取层承担了"策略需要多少预热"的知识
- **维护复杂**：93 处调用点分散在 5 个文件中

## 目标

直接调用 `data_source.get_stock_daily`，让每个因子自行处理所需的数据量，不再使用 warmup + trim 机制。

## 改动方案

### 1. 删除 `FactorBase._fetch_ohlcv` 方法

位置：`analysis_v2/factors/base.py:219-234`

删除整个方法。

### 2. 修改各因子 compute 方法

**当前模式：**
```python
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    df, count = self._fetch_ohlcv(symbol, end_date, kwargs, default_count=300)
    if df.empty:
        return pd.Series(dtype=float)
    # ... 计算逻辑 ...
    return _trim_result(result, count)
```

**目标模式：**
```python
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    count = kwargs.get("count")
    df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count, adjust="qfq")
    if df.empty:
        return pd.Series(dtype=float)
    # ... 计算逻辑 ...
    return result
```

### 3. 改动统计

| 文件 | 调用处数量 |
|------|-----------|
| `factors/technical.py` | ~45 |
| `factors/momentum.py` | ~22 |
| `factors/risk.py` | ~12 |
| `factors/volatility_extended.py` | ~9 |
| `tests/test_factors_base.py` | ~5 |
| **总计** | **~93** |

### 4. 具体改动示例

#### 示例 1: MA5Factor (technical.py:30-41)

**当前代码：**
```python
@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return _trim_result(result, count)
```

**改动后：**
```python
@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return result
```

#### 示例 2: AroonUp25Factor (momentum.py:30-43)

**当前代码：**
```python
@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs, default_count=300)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df['high'].rolling(window=window)
        result = (window - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)) / window * 100
        return _trim_result(result, count)
```

**改动后：**
```python
@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df['high'].rolling(window=window)
        result = (window - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)) / window * 100
        return result
```

### 5. 数据量变化说明

**当前逻辑：**
```
fetch_count = max(count + warmup, default_count) if count else default_count
warmup = 50, default_count = 100
```

**影响：**
- `count=10` → 原来取 60 条，现在取 10 条
- `count=50` → 原来取 100 条，现在取 50 条
- `count=100` → 原来取 150 条，现在取 100 条

**风险评估：**
- 如果指标计算需要历史数据预热（如 `rolling(20)` 需要 20 天），但请求的 `count` 小于窗口大小时，会导致结果前部为 NaN
- 调用方需要确保传入合适的 `count` 值以满足计算需求

### 6. 测试调整

删除 `test_factors_base.py` 中以下测试：
- `test_fetch_ohlcv_warmup_count`
- `test_fetch_ohlcv_default_count`
- `test_fetch_ohlcv_warmup_respects_default`
- `test_fetch_ohlcv_delegates`
- `test_fetch_ohlcv_batch_delegates`

## 实施步骤

1. 删除 `FactorBase._fetch_ohlcv` 方法
2. 修改 `technical.py` (~45 处)
3. 修改 `momentum.py` (~22 处)
4. 修改 `risk.py` (~12 处)
5. 修改 `volatility_extended.py` (~9 处)
6. 更新测试文件
7. 运行测试验证

## 替代方案

如果某些因子确实需要预热数据，可以在因子内部自行处理：

```python
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    count = kwargs.get("count")
    # 自行扩展数据量以满足计算需求
    fetch_count = count + 50 if count else 100
    df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
    # ... 计算逻辑 ...
    return result.tail(count) if count else result
```

但这种方案不作为本次重构的目标，保持数据获取简单直接。
