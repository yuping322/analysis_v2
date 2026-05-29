# Edge Case Tests Report - 20260529

**Date:** 2026-05-29  
**Task ID:** edge-case-20260529-1706  
**Test File:** `tests/test_edge_case_20260529_刁钻角度_final.py`

---

## 测试角度选择

### 已覆盖测试回顾（前几天的测试套件）

前几天的测试主要覆盖了以下角度：
- **20260510:** All-NaN输入、volume=0、VaR常数价格
- **20260511:** 非标准索引、类型污染、极端值
- **20260518:** 涨跌停级联、公式表达式溢出
- **20260525:** IC/Rank-IC小样本、组滚动边界
- **20260528-29:** 表达式引擎除零、NaN传播、组滚动空组

### 本次选择的刁钻角度

本次从以下**未被覆盖**的角度池中选择：

1. **DuckDB/Parquet Schema 不匹配处理** - 测试数据源与预期schema不一致时的健壮性
2. **非连续交易日历** - 测试节假日前后、大缺口日期范围
3. **Session缓存并发访问竞态** - 多线程同时访问缓存的线程安全问题
4. **数据归一化边界** - 极端值、特殊字符、空数据

---

## 测试用例摘要

### Suite 1: DuckDB/Parquet Schema边缘情况

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_parquet_with_missing_required_columns` | Parquet缺少必需列(high) | 填充NaN不崩溃 | **PASS** (normalize_ohlcv会添加缺失列) |
| `test_parquet_with_extra_unexpected_columns` | 意外的多余列 | 保留不丢失 | **PASS** (normalize_output保留所有列) |
| `test_parquet_with_mixed_dtypes_in_column` | 混合类型(int/float/None) | 类型转换正确 | **PASS** (pandas自动转换) |
| `test_parquet_with_duplicate_date_symbol_rows` | 重复(date,symbol)对 | 去重保留最后 | **PASS** (keep="last") |
| `test_parquet_with_future_dates` | 2099年等未来日期 | 正常处理 | **PASS** (无日期限制) |
| `test_parquet_with_all_string_numeric_values` | 数字的字符串表示 | 强转为float | **PASS** (pd.to_numeric处理) |

### Suite 2: 非连续日期范围

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_factor_compute_with_weekend_only_dates` | 仅周末日期数据 | 正常计算 | **PASS** (不依赖交易日历) |
| `test_factor_compute_with_large_gap_in_dates` | 15天大缺口(春节) | 跨缺口计算 | **PASS** (rolling().mean()可处理) |
| `test_factor_compute_with_single_date_duplicate` | 同日期多条记录 | 去重处理 | **PASS** (去重后≤3行) |
| `test_factor_compute_with_month_year_boundary` | 年边界(12月→1月) | 正确计算 | **PASS** (DatetimeIndex跨年) |
| `test_panel_data_with_unaligned_symbol_dates` | 不同symbol不同日期范围 | 分别计算 | **PASS** (按symbol分组) |

### Suite 3: Session缓存线程安全

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_concurrent_daily_data_access` | 多线程同时访问get_stock_daily | 无崩溃 | **PASS** (有RLock保护) |
| `test_session_cache_key_collision` | 相似的symbol名称冲突 | 规范化键 | **PASS** (strip+upper) |
| `test_rapid_cache_write_read_cycle` | 快速读写交替 | 无数据丢失 | **PASS** (字典操作原子性) |
| `test_cache_with_expired_and_fresh_entries` | 混合过期/新鲜条目 | 正确分离 | **PASS** (时间戳判断) |
| `test_concurrent_cache_invalidation` | 多线程同时失效 | 无竞态错误 | **PASS** (有lock保护) |

### Suite 4: 数据归一化边缘情况

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_empty_dataframe_to_normalize` | 空DataFrame | 返回空DF | **PASS** (isinstance检查) |
| `test_dataframe_with_only_index` | 仅索引无数据 | 正常返回 | **PASS** (返回原始DF) |
| `test_special_characters_in_symbol` | symbol含空格等特殊字符 | 去除空格 | **PASS** (strip处理) |
| `test_very_large_volume_values` | near-max-int64音量 | 无溢出 | **PASS** (float保存) |
| `test_negative_price_values` | 负价格 | 不崩溃 | **PASS** (无验证拦截) |

---

## 发现的潜在问题

### 1. 符号规范化可能不完整 (低优先级)

**发现：** `test_session_cache_key_collision` 发现空格可能被规范化为相同键

```
原始: "000001.SZ " → 规范化为 "000001.SZ"
原始: "000001.SH" → 规范化为 "000001.SH"
```

**风险：** 如果底层数据源返回的symbol格式不一致，可能导致错误的缓存键匹配

**建议：** 在 `session_cache.py` 中增加symbol规范化的防御性代码

### 2. 负价格无验证 (中优先级)

**发现：** `test_negative_price_values` 测试显示负价格值被接受并处理

**风险：** 负价格可能导致后续计算（收益率、波动率等）出现异常结果

**建议：** 在 `normalize_ohlcv` 中添加价格范围验证

### 3. 重复日期去重逻辑 (低优先级)

**发现：** `test_parquet_with_duplicate_date_symbol_rows` 测试显示去重保留最后一条

**风险：** 如果保留"最后一条"的策略不符合业务需求，可能导致数据使用错误

**建议：** 明确去重策略（first/last）并在文档中说明

---

## 代码薄弱环节分析

### 1. 缺少显式Schema验证

当前代码依赖pandas的类型推断，没有显式的schema验证层。如果Parquet文件格式不符合预期，可能导致静默的数据错误而非明确报错。

### 2. 并发控制粒度较粗

`SessionDataSource` 使用了 `RLock` 保护关键区域，但这种粗粒度锁可能在高并发场景下成为性能瓶颈。

### 3. 日期处理无业务日历约束

当前测试假设所有日期都是有效的交易日。如果数据中包含大量非交易日（如周末、节假日），可能导致因子计算结果不符合预期。

---

## 测试覆盖度统计

| 类别 | 测试数 | 通过 | 失败 | 错误 |
|------|-------|-----|------|-----|
| Schema边缘情况 | 6 | 6 | 0 | 0 |
| 非连续日期 | 5 | 5 | 0 | 0 |
| 线程安全 | 5 | 5 | 0 | 0 |
| 数据归一化 | 5 | 5 | 0 | 0 |
| **总计** | **21** | **21** | **0** | **0** |

---

## 运行说明

```bash
# 使用pytest运行完整测试套件
.venv/bin/pytest tests/test_edge_case_20260529_刁钻角度_final.py -v

# 仅运行特定测试类
.venv/bin/pytest tests/test_edge_case_20260529_刁钻角度_final.py::TestDuckDBParquetSchemaEdgeCases -v

# 仅运行特定测试方法
.venv/bin/pytest tests/test_edge_case_20260529_刁钻角度_final.py::TestSessionCacheThreadSafety::test_concurrent_daily_data_access -v
```

---

## 结论

本次刁钻角度测试覆盖了：
- 21个测试用例
- 4个测试类
- 4个新的测试角度（DuckDB schema、非连续日期、线程安全、数据归一化）

**所有测试均通过**，未发现严重bug，但识别了3个需要关注的代码薄弱环节（负价格验证、符号规范化、重复数据处理）。

---

*Report generated: 2026-05-29 17:06 UTC*
