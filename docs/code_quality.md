# 代码质量问题详细报告

## 一、factor_batch 目录

### 1. batch_vector_engine.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 101-103 | **代码重复**: `_get_group_labels` 与 `batch_engine.py:117-119` 完全重复 | 高 |
| 106-108 | **代码重复**: `_ret` 与 `batch_engine.py:122-124` 完全重复 | 高 |
| 111-125 | **代码重复**: `_get_vol_base` 与 `batch_engine.py:127-141` 完全重复 | 高 |
| 134-142 | **卫语句缺失**: `_prune_engine_columns` 没有对空 `only_columns` 提前返回 | 中 |
| 186-217 | **函数过长**: `compute_ma_ema_factors` 约32行 | 中 |
| 220-293 | **函数过长**: `compute_oscillator_factors` 约74行，嵌套过深 | 中 |
| 319-337 | **圈复杂度高**: `_kdj` 有嵌套循环 | 中 |
| 426-524 | **函数过长**: `compute_trend_factors` 约99行 | 高 |
| 532-651 | **函数过长**: `compute_volume_price_factors` 约120行 | 高 |

### 2. batch_engine.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 117-119 | **代码重复**: 与 `batch_vector_engine.py:101-103` 重复 | 高 |
| 122-124 | **代码重复**: 与 `batch_vector_engine.py:106-108` 重复 | 高 |
| 127-141 | **代码重复**: 与 `batch_vector_engine.py:111-125` 重复 | 高 |
| 265-285 | **代码重复**: `compute_atr_factors` 与 `batch_vector_engine.py:340-372` 重复 | 高 |
| 326-402 | **函数过长**: `compute_trend_factors` 约77行 | 高 |
| 413-530 | **函数过长**: `compute_volume_price_factors` 约118行 | 高 |
| 656-716 | **函数过长**: `compute_stat_factors` 约61行 | 中 |

### 3. _pipeline_core.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 222-523 | **函数过长**: `_phase1_batch` 约302行，严重过长急需拆分 | 高 |
| 331-423 | **函数过长**: chunk_days<=0 分支约93行 | 高 |
| 429-524 | **函数过长**: chunk 循环处理约96行 | 高 |
| 691-791 | **函数过长**: `_compute_one_stock_phase2b_worker` 约101行 | 高 |
| 941-1017 | **函数过长**: `_submit_normal` 约77行，含嵌套函数 | 高 |
| 1019-1097 | **函数过长**: `_submit_isolated` 约79行，嵌套复杂 | 高 |
| 1400-1485 | **函数过长**: `_compute_size_derived_factors` 约86行 | 高 |
| 1762-1806 | **代码重复**: `_write_factors_incremental` 与 `_write_factors` 85%重复 | 高 |

### 4. pipeline.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 76-156 | **函数过长**: `_run_impl` 约81行，包含全部Phase逻辑 | 高 |

### 5. data_cube.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 32 | **代码结构不合理**: 顶部 `# noqa: S608, C901, PLR0913, E501, PLC0415, SLF001, S112` 禁用过多检查 | 高 |
| 428-567 | **函数过长**: `register_standard_data_cubes` 约140行 | 高 |

---

## 二、factors 目录

### 6. base.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 169-433 | **函数过长**: `compute_batch` 约265行 | 高 |
| 621-833 | **函数过长**: `_fetch_inputs_batch` 约213行 | 高 |
| 835-1092 | **函数过长**: `_fetch_inputs_single` 约258行 | 高 |
| 1281-1732 | **类过大**: `FactorRegistry` 约452行 | 高 |
| 1351-1408 | **函数过长**: `_register_direct` 约58行 | 中 |

### 7. batch_compute.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 806-951 | **函数过长**: `compute_all_technical` 约146行 | 高 |

### 8. financials.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 281-344 | **函数过长**: `_normalize_income` 约64行 | 中 |
| 347-405 | **函数过长**: `_normalize_balance` 约59行 | 中 |

### 9. expression/evaluator.py

| 文件路径:行号 | 问题描述 | 严重程度 |
|--------------|---------|---------|
| 74-152 | **函数过长**: `build_context` 约79行 | 中 |
| 193-244 | **函数过长**: `evaluate_expression` 约52行 | 中 |

---

## 三、高优先级修复建议

### 必须立即修复

1. **`_pipeline_core.py:222-523`**: `_phase1_batch` 302行 - 必须拆分
2. **`_pipeline_core.py:1762-1846`**: 消除 `_write_factors_incremental` 与 `_write_factors` 重复
3. **`data_cube.py:32`**: 移除顶部 noqa 注释，逐个修复问题
4. **`batch_vector_engine.py` vs `batch_engine.py`**: 提取共享函数到公共模块

### 建议修复

1. 提取重复的 `_get_group_labels`, `_ret`, `_get_vol_base` 到共享模块
2. 将 `_phase1_batch` 拆分为多个辅助函数
3. 将 `FactorRegistry` 拆分为注册和查询两个类
4. 为所有公共函数添加 docstring
5. 对过长的函数进行拆分

---

## 四、统计汇总

| 问题类型 | 高 | 中 | 低 |
|----------|---|---|---|
| 代码重复 | 8 | 2 | 0 |
| 函数过长 | 10 | 12 | 0 |
| 类过大 | 1 | 0 | 0 |
| 卫语句缺失 | 0 | 4 | 1 |
| 禁用检查过多 | 1 | 0 | 0 |
| 缺少文档 | 0 | 3 | 7 |
| **总计** | **20** | **21** | **8** |
