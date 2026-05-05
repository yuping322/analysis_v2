# Edge Case Tests Report - 2026-05-02 00:05

## 测试角度选择

本次测试从以下角度池中选择了3个未充分覆盖的刁钻角度：

1. **空数据/极小数据** - 0行、1行、2行数据输入
2. **时间边界** - 节假日、停牌日、上市首日、退市前一日
3. **缓存一致性** - 修改底层数据后缓存是否过期

选择理由：
- 空数据/极小数据：这类场景在实际中经常遇到（新股上市初期、数据中断恢复），但容易被忽视
- 时间边界：A股市场有较多特殊时间点，因子在这些时点的行为需要特别关注
- 缓存一致性：因子计算框架通常有缓存机制，缓存失效逻辑容易出现bug

## 测试用例摘要

### TEST 1: 空数据/极小数据 (TestMinimalData)

| 测试用例 | 测试内容 | 预期行为 |
|---------|---------|---------|
| `test_expression_factor_empty_data` | 完全空的DataFrame输入 | 应返回空Series，不抛出异常 |
| `test_expression_factor_1_row` | 仅有1行数据 | 可返回0或1行结果，不应崩溃 |
| `test_expression_factor_2_rows` | 仅有2行数据 | 滚动窗口（如SMA(5)）应返回NaN或空，不应崩溃 |
| `test_expression_factor_rolling_with_insufficient_data` | 数据量少于窗口大小 | 应优雅处理，返回NaN而非崩溃 |

**关键断言：**
- 所有测试都不应抛出异常
- 返回类型必须是 `pd.Series`
- 不应有 `inf` 值

---

### TEST 2: 时间边界 (TestTimeBoundaries)

| 测试用例 | 测试内容 | 预期行为 |
|---------|---------|---------|
| `test_expression_factor_with_date_gaps` | 含节假日/周末缺口的时间序列 | 缺口不应影响计算，不应有inf |
| `test_expression_factor_ipo_first_day` | 上市首日，极低价格+极高成交量 | 极端比率应被处理为NaN而非inf |
| `test_expression_factor_delisting_last_day` | 退市前一日，接近0的价格 | 接近0的分母应被保护 |
| `test_expression_factor_suspension_days` | 停牌期间，价格持平+0成交量 | 0波幅不应导致除零错误 |

**特殊场景设计：**
- IPO：首日价格低，成交量异常高 → `price/volume` 极小值
- 退市：末日价格趋近于0 → 前一日价格/当日价格 趋近于无穷大
- 停牌：价格固定+成交量为0 → 多个维度的除零风险

---

### TEST 3: 缓存一致性 (TestCacheConsistency)

| 测试用例 | 测试内容 | 预期行为 |
|---------|---------|---------|
| `test_cache_consistency_data_change` | 底层数据变化后再次计算 | 新数据应被正确读取（或明确的缓存策略） |
| `test_multiple_computations_no_crash` | 同一标的重复计算5次 | 每次都应成功，不应有状态污染 |
| `test_different_symbols_isolated` | 不同标的交叉计算 | 不同标的的数据应完全隔离 |

**测试逻辑：**
- Mock数据源在第一次和第二次调用返回不同数据
- 验证第二次计算能感知到变化（或缓存策略明确）
- 验证多标的计算不会相互污染

---

## 发现的潜在问题（设计时考虑）

### 1. 空数据场景
**风险点：**
- `df.iloc[0]` 在空DataFrame上抛出 `IndexError`
- 滚动窗口函数没有检查 `len(df) < window`
- 聚合函数假设至少有N个有效样本

**建议修复：**
```python
# 在计算前增加防御性检查
if len(df) == 0:
    return pd.Series([], index=df.index)
if len(df) < required_window:
    return pd.Series([np.nan] * len(df), index=df.index)
```

### 2. 时间边界场景
**风险点：**
- 退市日价格趋近于0，导致 `prior / current` 溢出
- 停牌日价格无变化，导致波动率计算的分母为0
- 节假日缺口导致 `shift(1)` 跨天数过大

**建议修复：**
```python
# 使用安全的除法
def safe_div(a, b, eps=1e-6):
    return np.where(np.abs(b) < eps, np.nan, a / b)

# 或使用 pd.Series.divide 的 fill_value 参数
result = a.divide(b, fill_value=np.nan)
```

### 3. 缓存一致性场景
**风险点：**
- 数据源更新后缓存未失效
- 不同标的共享缓存key导致数据污染
- 缓存键计算遗漏关键参数

**建议：**
- 缓存key应包含：标的代码、时间范围、因子版本
- 提供显式的缓存失效机制
- 考虑使用 TTL 自动过期

## 代码薄弱环节分析

### 因子计算入口层
需要加强：
1. 输入数据量检查（最小行数验证）
2. 索引连续性验证与警告
3. 异常值预处理（inf→NaN）

### 表达式求值层
需要加强：
1. 安全的算术运算封装
2. 滚动窗口的边界处理
3. 对缺失值传播策略的明确定义

### 缓存层
需要加强：
1. 缓存键设计的完整性
2. 数据变更监听机制
3. 缓存失效策略的文档化

## 总结

本次测试编写了 **12个测试用例**，覆盖3个刁钻角度：

| 角度 | 测试数 | 潜在风险等级 |
|-----|-------|------------|
| 空数据/极小数据 | 4 | 🔴 高 |
| 时间边界 | 4 | 🔴 高 |
| 缓存一致性 | 4 | 🟡 中 |

**建议优先处理：**
1. 空数据和极小数据的防御性检查（最容易复现）
2. 除零保护（时间边界场景中常见）
3. 缓存策略文档化（避免误用）

---

**测试文件位置：** `tests/test_edge_case_20260502_timeboundary.py`

**报告生成时间：** 2026-05-02 00:05
