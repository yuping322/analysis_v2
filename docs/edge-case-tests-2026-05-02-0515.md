# 刁钻角度测试报告 - 2026-05-02 05:15

## 测试角度选择及原因

**选择角度**: 数据缺失 - 部分列缺失（如只有 OHLC 没有 volume，只有 close 和 volume 等）

**选择原因**:
- 现有测试集中主要覆盖全 NaN/全 0/全无穷等全列极端值，较少针对 "部分列完全缺失" 的场景
- 实际数据源可能因为接口变更、采集错误等原因返回不完整的列
- 这是容易被忽略但可能导致生产环境崩溃的边界情况

---

## 测试用例摘要

### 测试文件
`tests/test_edge_case_20260502_missing_cols.py`

### 1. 测试只有 OHLC（无 volume）
- **测试什么**: 因子只使用 OHLC 列，数据不包含 volume 列
- **预期行为**: 因子应正常计算，不因缺失不相关的 volume 列而失败
- **测试类/方法**: `TestPartialColumnsMissing.test_expression_factor_only_ohlc`

### 2. 测试只有 close 和 volume
- **测试什么**: 因子只使用 close 和 volume，数据不包含 open/high/low
- **预期行为**: 因子应正常计算
- **测试类/方法**: `TestPartialColumnsMissing.test_expression_factor_only_close_volume`

### 3. 测试只有一个列（close）
- **测试什么**: 数据只包含 close 列，因子使用 close 及其滞后值
- **预期行为**: 因子应正常计算
- **测试类/方法**: `TestPartialColumnsMissing.test_expression_factor_only_one_column`

### 4. 测试混合缺失（部分列部分日期缺失）
- **测试什么**: 数据在某些日期缺失某些列的值
- **预期行为**: 因子应正常计算，在缺失值位置返回 NaN
- **测试类/方法**: `TestPartialColumnsMissing.test_expression_factor_mixed_missing`

---

## 发现的问题

本次测试未执行运行（依赖安装环境问题），仅完成了测试用例编写。建议在本地环境运行验证。

---

## 代码薄弱环节分析

1. **因子对列存在性的假设**: 部分因子可能硬编码假设所有 OHLCV 列都存在
2. **错误信息友好性**: 若因子需要缺失列，应返回清晰的错误信息而非崩溃
3. **默认值处理**: 缺失列时是否应提供默认值（如 volume=0）或直接拒绝计算

---

## 后续建议

- 在本地运行此测试文件验证因子行为
- 对核心因子添加列存在性检查和友好错误提示
- 考虑添加数据完整性验证层在数据源接口处
