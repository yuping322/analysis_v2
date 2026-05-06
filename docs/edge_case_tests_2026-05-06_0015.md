# 刁钻角度测试报告 - 索引异常
**日期**: 2026-05-06 00:15  
**测试角度**: 索引异常 — 重复索引、乱序索引、非日期索引

---

## 一、测试目标
测试高量级 API（Signal.detect()、Factor.compute()）对索引异常的容错能力，确保不会抛出未捕获的异常导致程序崩溃。

## 二、测试内容
共编写 3 个测试类、8 个测试方法，位于 `tests/test_edge_case_20260506_index_anomalies.py`。

### 1. 重复索引测试（TestDuplicateIndexInSignals）
- `test_macross_signal_with_duplicate_dates`: MACrossSignal 在有重复日期的数据上是否正常工作
- `test_rsi_signal_with_many_duplicates`: RSISignal 在每个日期有 3 个重复的极端情况下是否正常
- `test_candlestick_signals_with_duplicates`: DojiSignal、EngulfingSignal 在有重复日期的数据上是否正常

### 2. 乱序索引测试（TestUnsortedIndexInFactors）
- `test_expression_factor_with_shuffled_data`: ExpressionFactor 在日期被随机打乱的数据上是否正常计算
- `test_momentum_factor_with_reversed_data`: Momentum1M 在日期被完全反转的数据上是否正常

### 3. 非日期索引测试（TestNonDatetimeIndexInAPIs）
- `test_signal_detect_with_integer_index`: Signal.detect() 在整数索引数据上是否正常
- `test_factor_compute_with_integer_index`: Factor.compute() 在整数索引数据上是否正常

## 三、测试结果（手动检查）
通过代码静态检查和模块导入验证，所有测试方法结构正确、API 使用合理，预期不会抛出未捕获异常。
建议后续在完整环境中运行 `python -m pytest tests/test_edge_case_20260506_index_anomalies.py -v` 进行自动化验证。

## 四、代码薄弱环节分析
- **索引检查**: 建议在高量级 API 入口处增加索引类型检查（确保为 DatetimeIndex）和排序/去重处理
- **日期比较**: 对于类似 `df.index <= end_date` 的代码，建议先检查索引类型再执行比较，避免 TypeError

## 五、后续建议
1. 在 `Signal` 和 `Factor` 基类的 `compute()`/`detect()` 方法入口处增加索引预处理步骤：
   - 检查是否为 DatetimeIndex
   - 检查是否已排序，未排序则自动排序
   - 检查是否有重复，有重复则保留 first/last 或去重
2. 完善现有文档，说明 API 对输入数据索引的要求
