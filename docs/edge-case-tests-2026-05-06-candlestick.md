# 刁钻角度测试报告 - 蜡烛图信号模块

**测试日期**: 2026-05-06  
**测试模块**: `analysis_v2/signals/candlestick.py`  
**测试角度**:
1. 当所有价格都相同时（振幅为0）
2. 极小价格数据（浮点精度问题）
3. 数据中途缺失关键列

---

## 1. 测试概览

本次测试针对 `candlestick.py` 中的信号检测逻辑，特别是 `DojiSignal`，设计了三个刁钻的测试场景，以检验代码在边界条件下的鲁棒性。

### 测试文件
- **测试用例**: `tests/test_edge_case_20260506_candlestick.py`
- **独立测试脚本**: `tmp_standalone_candlestick_test.py`

---

## 2. 测试结果总结

| 测试项目 | 状态 | 详情 |
|---------|------|------|
| 零振幅数据处理 | ✅ 通过 | 未崩溃，优雅处理 |
| 部分零振幅数据 | ✅ 通过 | 正常处理 |
| 极小价格(1e-308) | ✅ 通过 | 未产生 inf/NaN |
| 中途缺失列 | ⚠️ 需注意 | pandas自动填充了NaN |

**总体**: 4/4 测试通过，未发现崩溃性问题

---

## 3. 详细测试分析

### 测试 1: 当所有价格都相同时（振幅为0）

**目标**: 检验除零和 NaN 处理逻辑

**测试数据**:
- 20个交易日，每日 OHLC = 100.0
- 振幅 = high - low = 0

**代码逻辑**:
```python
amplitude = df['high'] - df['low']
amplitude = amplitude.replace(0, np.nan)
is_doji = (body / amplitude) < self.body_ratio
```

**结果**: ✅ **通过**
- 代码正确地将 0 替换为 NaN
- 在循环中检查了 `pd.isna(amplitude.iloc[i])`
- 返回空 DataFrame，符合预期

**评价**: 这部分的防御性编程做得不错！

---

### 测试 2: 极小价格数据（浮点精度问题）

**目标**: 测试代码在接近浮点数精度极限时的稳定性

**测试数据**:
- 基础价格 = 1e-308（接近 float64 的下限）
- 添加小幅随机波动

**结果**: ✅ **通过**
- 正确检测到了 2 个十字星信号
- `strength` 字段没有出现 inf 或 NaN
- 计算比值时未发生下溢

**潜在风险**:
- 在极端情况下，浮点精度损失可能导致比例计算失真
- 建议：对输入价格添加合理性检查范围（如价格 < 1e-10 时记录警告）

---

### 测试 3: 数据中途缺失关键列

**目标**: 测试数据开始有 OHLC，中间突然缺少某些列

**测试数据**:
- 前10天：完整 OHLC
- 后10天：缺少 'high' 列
- 使用 `pd.concat()` 拼接

**有趣发现**:
```
测试显示返回了 (4, 5) 的 DataFrame，而不是空的！
```

**原因分析**:
当使用 `pd.concat([df_part1, df_part2], axis=0)` 时：
- pandas 会自动对齐列
- 缺失的列会被填充为 NaN
- 因此 'high' 列在第10天后是 NaN，而不是完全不存在

**代码检查**:
```python
needed = ['close', 'open', 'high', 'low']
missing = [c for c in needed if c not in df.columns]
if missing:
    return empty  # 这个检查通过了，因为列仍然存在，只是值是 NaN
```

**后续问题**:
- 代码没有检查列中的 NaN 值
- `df['high'] - df['low']` 会产生 NaN
- 但代码在循环中有 `pd.isna(amplitude.iloc[i])` 检查，所以仍然安全

**建议改进**:
```python
# 除了检查列是否存在，还应检查列是否有有效数据
for col in needed:
    if df[col].isna().all():
        return empty  # 整列都是 NaN，无法处理
```

---

## 4. 发现的问题与建议

### 问题 1: 列存在但全部是 NaN 的情况未检查

**严重程度**: ⚠️ 中等

**场景**:
- DataFrame 有 'high' 列，但所有值都是 NaN
- 当前代码会继续执行，可能产生意外结果

**修复建议**:
```python
# 在 candlestick.py 的 detect() 方法中，在检查列存在后添加：
needed = ['close', 'open', 'high', 'low']
missing = [c for c in needed if c not in df.columns]
if missing:
    return pd.DataFrame(...)

# 新增：检查列是否有足够的非 NaN 值
for col in needed:
    if df[col].notna().sum() < 2:  # 至少需要2个有效数据点
        return pd.DataFrame(...)
```

---

### 问题 2: 极小/极大价格没有范围检查

**严重程度**: 🟢 低

**建议**:
```python
# 添加价格范围合理性检查
price_cols = ['close', 'open', 'high', 'low']
for col in price_cols:
    if (df[col].abs() < 1e-10).any() or (df[col].abs() > 1e10).any():
        # 记录警告，但继续执行
        logger.warning(f"Extreme price values detected in {col}")
```

---

### 问题 3: 振幅为 0 时没有日志记录

**严重程度**: 🟢 低

**建议**:
添加调试日志，帮助排查为什么没有产生信号：
```python
if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
    logger.debug(f"Skipping date {date}: amplitude is zero or NaN")
    continue
```

---

## 5. 代码审查亮点

尽管是刁钻测试，但 `candlestick.py` 中的代码展现了良好的防御性编程实践：

1. ✅ **提前检查数据**: `if df.empty or len(df) < 2:`
2. ✅ **列存在性检查**: `missing = [c for c in needed if c not in df.columns]`
3. ✅ **除零防护**: `amplitude = amplitude.replace(0, np.nan)`
4. ✅ **使用前验证**: `if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:`

这些措施使得代码在极端输入下依然稳健！

---

## 6. 测试用例文件说明

### `tests/test_edge_case_20260506_candlestick.py`
完整的 pytest 格式测试文件，包含：
- `TestCandlestickZeroAmplitude`: 零振幅测试
- `TestCandlestickTinyPrices`: 极小价格测试
- `TestCandlestickMissingColumnsMidway`: 中途缺失列测试
- `TestCandlestickMixedExtremes`: 混合极端情况测试

### `tmp_standalone_candlestick_test.py`
独立运行的测试脚本，不需要外部依赖，可直接执行查看结果。

---

## 7. 结论

`candlestick.py` 模块在本次刁钻角度测试中表现**良好**！

- **没有发现崩溃性问题**
- **零振幅处理正确**
- **浮点精度有基本保障**

**建议优先实施**：
1. 添加列的 NaN 完整性检查（问题1）
2. 考虑添加价格范围警告日志（问题2）

其他建议可作为低优先级改进项。

---

**报告生成时间**: 2026-05-06  
**测试执行人**: Automated Edge Case Test System
