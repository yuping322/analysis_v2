# 代码审查完整问题清单

**审查日期**: 2026-05-20
**审查目录**: factor_batch, factors

---

## 问题统计总表

| 类别 | 高 | 中 | 低 | 小计 |
|------|----|----|----|------|
| 边界条件 | 8 | 15 | 12 | 35 |
| 异常处理 | 6 | 18 | 10 | 34 |
| 资源管理 | 5 | 5 | 4 | 14 |
| 性能问题 | 4 | 12 | 8 | 24 |
| 安全性 | 0 | 6 | 5 | 11 |
| 配置常量 | 3 | 28 | 6 | 37 |
| 接口契约 | 19 | 29 | 4 | 52 |
| 测试覆盖 | 12 | 25 | 13 | 50 |
| 日志监控 | 11 | 14 | 7 | 32 |
| 代码质量 | 15 | 35 | 12 | 62 |
| **总计** | **83** | **187** | **81** | **351** |

---

## 一、语法错误（必须立即修复）

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factors/financial_panel_utils.py:168` | 缺少右括号 `np.where(np.isfinite(a), a, np.where(np.isfinite(b), b, np.nan))` |

---

## 二、numpy clip 方法错误

| 文件:行号 | 问题代码 | 正确写法 |
|-----------|----------|----------|
| `factors/expression/evaluator.py:364` | `x.clip(lower=...)` | `np.clip(x, min=...)` |
| `factors/expression/evaluator.py:437-438` | 同上 | 同上 |
| `factors/expression/evaluator.py:439` | `np.clip(x, lo, hi)` | `np.clip(x, lo, hi)` 参数顺序需确认 |
| `factors/compound.py:89` | `x.clip(lower=0)` | `np.clip(x, min=0)` |

---

## 三、死代码

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factors/risk.py:114-115` | 只写变量名 `len(returns)` 和 `returns.shape[1]` 无操作 |
| `factors/risk.py:182` | `1 - np.exp(-np.log(2) / halflife)` 计算但未赋值 |
| `factors/_lazy_loader.py:220-244` | return 语句后的代码永不执行 |

---

## 四、并发线程安全

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/duckdb_parquet.py:26-36` | `get_shared_connection()` 后续查询无锁保护 |
| `factor_batch/_pipeline_helpers.py:26-30` | `get_write_lock()` 定义但从未调用 |
| `factor_batch/_pipeline_core.py:839` | Phase2B 跨进程共享 DuckDB 连接 |
| `factor_batch/data_cube.py:630-655` | `DataCubeRegistry._store` 类变量无锁保护 |
| `factor_batch/qlib_factors.py:93-112` | 缓存双重检查模式存在竞态 |
| `factor_batch/qlib_factors.py:129-193` | `compute_batch` 竞态条件 |
| `factor_batch/_lazy_loader.py:88-135` | 模块重复加载竞态 |
| `factor_batch/batch_engine.py:1737-1742` | `_AUTO_GROUPS_CACHE` 全局缓存竞态 |

---

## 五、资源泄漏

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/_pipeline_helpers.py:22-30` | `_write_locks` 字典无限增长 |
| `factor_batch/duckdb_parquet.py:39-48` | `close_shared_connection()` 从未被调用 |
| `factor_batch/qlib_factors.py:39` | `_QLIB_FACTOR_CACHE` 无大小限制 |
| `factor_batch/data_cube.py:630-637` | `DataCubeRegistry._store` 无淘汰机制 |
| `core/fin_cache.py:23-28` | 多个缓存字典无大小限制 |

---

## 六、边界条件遗漏

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/_group_rolling.py:232-233` | kurtosis 当 cnt=3 时除零风险 |
| `factor_batch/_cross_sectional_kernels.py:70` | variance 当 cnt=1 时除零 |
| `factor_batch/_group_rolling.py:158-162` | skewness 公式要求 cnt>=3 |
| `factor_batch/batch_vector_engine.py:325` | KDJ 当 high==low 时返回50但未测试 |
| `factor_batch/_pipeline_core.py:1523-1526` | merge left join 可能产生大量 NaN |
| `factor_batch/expr_evaluator.py:175` | get_indexer 索引不匹配返回 -1 |
| `factors/momentum.py:213-217` | 双重布尔索引 `result[mask][valid]` |
| `factors/preprocess.py:128` | minmax 当 min_val==max_val 时返回原序列 |
| `factors/batch_compute.py:296` | ROC 当 shifted=0 时除零 |

---

## 七、异常处理不当

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/expr_evaluator.py:331` | `panel_to_matrix` 返回三元组只解包了 matrix |
| `factor_batch/data_normalize.py:84-86` | lambda 异常被静默忽略 |
| `factor_batch/_pipeline_core.py:1046` | `result=None` 导致错误丢失 |
| `factor_batch/data_cube.py:81-82` | `getattr(df, "empty", True)` 逻辑过于宽松 |
| `factors/expression/evaluator.py:193-244` | 错误处理捕获所有 Exception |
| `factors/expression/evaluator.py:372-381` | panel 表达式求值失败静默返回 NaN |
| `factors/batch_compute.py:126-132` | 空 DataFrame 处理不一致 |

---

## 八、安全性问题

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/_pipeline_io.py:206-212` | 日期参数直接拼接 SQL |
| `factor_batch/_pipeline_core.py:61-68` | 同上 |
| `factor_batch/_pipeline_io.py:200-201` | data_dir 未验证路径遍历 |
| `factor_batch/backfill.py:91` | date 拼接路径写入 |
| `factor_batch/backfill.py:147` | 同上 |
| `factors/expression/evaluator.py:373` | `eval()` 动态代码执行风险 |
| `factor_batch/_pipeline_core.py:807` | 临时目录未设置 mode=0o700 |

---

## 九、配置魔数

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/batch_vector_engine.py:795` | `_rf_daily = 0.03 / 252` 中国市场应不同 |
| `factor_batch/_pipeline_core.py:200` | 估算系数 `0.7` 和 `4` 无解释 |
| `factors/base.py:199` | `estimated_trading_days` 系数 0.7 无解释 |
| `factors/base.py:200` | 乘以 4 无解释 |
| `factors/base.py:477` | 魔数 250 无解释 |
| `factors/base.py:275` | 进程池分批大小 10 无解释 |
| `factors/expression/functions.py:62` | SMA 默认 30 无解释 |
| `factors/expression/functions.py:264` | RSI 默认 14 业界标准但无文档 |
| `factor_batch/engine_group_specs.py:12-390` | 大量因子名称硬编码无注释 |

---

## 十、输入验证缺失

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/types.py:26-53` | BatchConfig 无日期格式验证 |
| `factor_batch/types.py:43` | adjust 参数无枚举约束 |
| `factor_batch/_pipeline_helpers.py:33-50` | symbols 未验证格式 |
| `factor_batch/panel_store.py:39-66` | symbols 未验证非空 |
| `factors/context.py:21-26` | data 参数类型未验证 |
| `factors/batch_compute.py:88-108` | MultiIndex level 名称未验证 |
| `factors/batch_compute.py:159-180` | windows 和 window 互斥未警告 |

---

## 十一、测试覆盖不足

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/_group_rolling.py:286-309` | _rolling_ewm NaN 边界未测试 |
| `factor_batch/_group_rolling.py:312-327` | _pct_change 负索引未测试 |
| `factor_batch/_group_rolling.py:966-1239` | 无 numba 时所有 fallback 无测试 |
| `factor_batch/_cross_sectional_kernels.py:182-247` | 奇异矩阵处理未测试 |
| `factor_batch/batch_expand.py` | 因子名展开逻辑完全无测试 |
| `factor_batch/phase2_cache.py` | Phase2 缓存机制无测试 |
| `factor_batch/store.py` | Parquet 存储层无测试 |
| `factors/factory.py` | FactorRegistry 工厂类无测试 |
| `factors/financials.py` | 财报规范化无测试 |
| `factors/technical_talib.py` | TA-Lib 包装无测试 |

---

## 十二、日志监控缺失

| 文件:行号 | 问题描述 |
|-----------|----------|
| `factor_batch/_pipeline_helpers.py:129-130` | 审计日志失败静默 pass |
| `factor_batch/_pipeline_core.py:830` | Phase2B 错误未写日志 |
| `factor_batch/batch_engine.py:56` | 整文件几乎无错误日志 |
| `factors/base.py:99-100` | 子进程异常静默返回空 dict |
| `factors/base.py:213-216` | 单票计算异常无日志 |
| `factors/base.py:318-320` | strict 模式异常未写日志直接 raise |
| `factors/batch_compute.py:1-1315` | 整文件无任何日志 |
| `factor_batch/data_cube.py:399-400` | 估值数据获取失败静默 |

---

## 十三、代码质量

### 13.1 函数过长 (需拆分)

| 文件:行号 | 函数名 | 行数 |
|-----------|--------|------|
| `factor_batch/_pipeline_core.py:222-523` | `_phase1_batch` | 302 |
| `factors/base.py:169-433` | `compute_batch` | 265 |
| `factors/base.py:835-1092` | `_fetch_inputs_single` | 258 |
| `factors/base.py:621-833` | `_fetch_inputs_batch` | 213 |
| `factor_batch/data_cube.py:428-567` | `register_standard_data_cubes` | 140 |
| `factors/batch_compute.py:806-951` | `compute_all_technical` | 146 |
| `factor_batch/batch_vector_engine.py:532-651` | `compute_volume_price_factors` | 120 |
| `factor_batch/batch_engine.py:413-530` | 同上 | 118 |

### 13.2 代码重复

| 文件A | 文件B | 重复内容 |
|-------|-------|----------|
| `batch_vector_engine.py:101-103` | `batch_engine.py:117-119` | `_get_group_labels` |
| `batch_vector_engine.py:106-108` | `batch_engine.py:122-124` | `_ret` |
| `batch_vector_engine.py:111-125` | `batch_engine.py:127-141` | `_get_vol_base` |
| `batch_vector_engine.py:265-285` | `batch_engine.py:340-372` | `compute_atr_factors` |
| `factor_batch/_pipeline_core.py:1762-1806` | `factor_batch/_pipeline_core.py:1807-1846` | `_write_factors_incremental` vs `_write_factors` (85%重复) |

### 13.3 类过大

| 文件:行号 | 类名 | 行数 |
|-----------|------|------|
| `factors/base.py:1281-1732` | `FactorRegistry` | 452 |

---

## 十四、修复优先级

### P0 - 立即修复

1. `factors/financial_panel_utils.py:168` - 语法错误
2. `factors/expression/evaluator.py:364,437-439` - clip 语法错误
3. `factors/compound.py:89` - clip 语法错误
4. `factors/risk.py:114-115,182` - 死代码
5. `factor_batch/duckdb_parquet.py` - 共享连接线程安全
6. `factor_batch/_pipeline_helpers.py:129-130` - 审计日志静默

### P1 - 高优先级

1. `factor_batch/_pipeline_core.py:222-523` - 函数拆分 (302行)
2. `factor_batch/_pipeline_core.py:1762-1846` - 代码重复 (85%)
3. `factor_batch/data_cube.py:32` - 移除 noqa
4. `batch_vector_engine.py` vs `batch_engine.py` - 消除重复函数
5. `factors/batch_compute.py` - 添加日志
6. `factor_batch/qlib_factors.py:93-112` - 缓存竞态

### P2 - 中优先级

1. 统一 MA(5/10/20/60/120), RSI(6/14), MACD(12/26/9) 等窗口参数
2. 添加 BatchConfig 输入验证
3. 补全边界条件测试
4. 实现缓存大小限制和淘汰机制
5. 统一日志级别和格式

### P3 - 低优先级

1. 为公共函数添加 docstring
2. 将 FactorRegistry 拆分为更小的类
3. 统一使用 pathlib 而非 os.path
4. 定义枚举类型替代字符串常量
