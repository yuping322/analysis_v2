# Factor Batch & Factors 代码审查报告

**审查日期**: 2026-05-20
**审查目录**:
- `/analysis_v2/factor_batch`
- `/analysis_v2/factors`

---

## 执行摘要

| 类别 | 高严重 | 中严重 | 低严重 | 总计 |
|------|--------|--------|--------|------|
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

## 一、高严重程度问题（需立即修复）

### 1.1 语法错误

| 文件:行号 | 问题 |
|-----------|------|
| `factors/financial_panel_utils.py:168` | 缺少右括号，语法错误 |

### 1.2 numpy 数组 clip 方法错误

| 文件:行号 | 问题 |
|-----------|------|
| `factors/expression/evaluator.py:364` | `x.clip(lower=...)` 应为 `np.clip(x, min=...)` |
| `factors/expression/evaluator.py:437-438` | 同上 |
| `factors/expression/evaluator.py:439` | clip 参数顺序错误 |
| `factors/compound.py:89` | `x.clip(lower=0)` 语法错误 |

### 1.3 死代码

| 文件:行号 | 问题 |
|-----------|------|
| `factors/risk.py:114-115` | 死代码（只写变量名无操作） |
| `factors/risk.py:182` | 表达式结果未赋值 |
| `factors/_lazy_loader.py:220-244` | return 后代码永不执行 |

### 1.4 并发线程安全

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/duckdb_parquet.py:26-36` | DuckDB 共享连接线程不安全 |
| `factor_batch/_pipeline_helpers.py:26-30` | `get_write_lock` 定义但从未使用 |
| `factor_batch/_pipeline_core.py:839` | Phase2B 跨进程共享 DuckDB 连接 |
| `factor_batch/data_cube.py:630-655` | `DataCubeRegistry._store` 无锁保护 |
| `factor_batch/qlib_factors.py:93-112` | 缓存双重检查模式有竞态 |
| `factor_batch/_lazy_loader.py:88-135` | 模块重复加载竞态 |

### 1.5 资源泄漏

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_pipeline_helpers.py:22-30` | `_write_locks` 字典无限增长 |
| `factor_batch/duckdb_parquet.py:39-48` | DuckDB 连接从未关闭 |
| `factor_batch/qlib_factors.py:39` | QLIB因子缓存无限增长 |
| `factor_batch/data_cube.py:630-637` | DataCubeRegistry 缓存无限增长 |

### 1.6 接口契约

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/types.py:26-53` | `BatchConfig` 输入验证缺失 |
| `factor_batch/_pipeline_core.py:1105-1154` | `_merge_results` symbols=None 时 KeyError |
| `factor_batch/_pipeline_core.py:556-571` | `_feed_ohlcv_to_session` 副作用未文档化 |
| `factors/base.py:148-167` | `compute` 抽象方法返回 None 调用方未检查 |
| `factors/base.py:169-433` | `compute_batch` 返回值类型不一致 |

### 1.7 日志监控

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_pipeline_helpers.py:129-130` | 审计日志失败静默pass |
| `factor_batch/_pipeline_core.py:830` | Phase2B错误未写日志 |
| `factor_batch/batch_engine.py:56` | 整文件几乎无错误日志 |
| `factors/base.py:99-100` | 子进程异常静默返回空dict |
| `factors/base.py:213-216` | 单票计算异常无日志 |
| `factors/batch_compute.py:1-1315` | 整文件无任何日志 |

### 1.8 代码质量

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_pipeline_core.py:222-523` | `_phase1_batch` 302行 - 急需拆分 |
| `factor_batch/_pipeline_core.py:1762-1846` | `_write_factors_incremental` 与 `_write_factors` 85%重复 |
| `factor_batch/data_cube.py:32` | 顶部禁用过多 ruff 检查 |
| `factor_batch/batch_vector_engine.py:101-103` | 与 `batch_engine.py:117-119` 完全重复 |

---

## 二、中严重程度问题

### 2.1 边界条件遗漏

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_group_rolling.py:232-233` | kurtosis 除零风险 |
| `factor_batch/_cross_sectional_kernels.py:70` | var 除零检查 cnt<2 |
| `factors/momentum.py:213-217` | 双重布尔索引问题 |
| `factors/preprocess.py:128` | min_val == max_val 时返回原序列 |
| `factors/batch_compute.py:296` | ROC 计算可能除零 |

### 2.2 异常处理不当

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/data_normalize.py:84-86` | 异常被静默忽略 |
| `factor_batch/expr_evaluator.py:331` | 返回值解包错误 |
| `factors/expression/evaluator.py:193-244` | 错误处理过于宽泛 |
| `factors/expression/evaluator.py:372-381` | 异常被静默捕获返回NaN |

### 2.3 配置魔数

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/batch_vector_engine.py:795` | `_rf_daily = 0.03 / 252` 中国市场应不同 |
| `factor_batch/_pipeline_core.py:200` | 估算交易日倍数 `0.7` 和 `4` 无解释 |
| `factors/base.py:199` | `estimated_trading_days` 系数0.7无解释 |
| `factors/base.py:477` | 魔数250无解释 |
| `factors/expression/functions.py:62` | SMA 默认30无解释 |

### 2.4 输入验证缺失

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/types.py:43` | adjust 参数无枚举约束 |
| `factor_batch/_pipeline_core.py:162` | mode=="session" 分支永不执行 |
| `factors/batch_compute.py:88-108` | MultiIndex level名称未验证 |
| `factors/batch_compute.py:159-180` | windows 和 window 参数互斥未警告 |
| `factors/context.py:21-26` | data 参数类型未验证 |

### 2.5 测试覆盖不足

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_group_rolling.py:286-309` | _rolling_ewm NaN边界未测试 |
| `factor_batch/_group_rolling.py:312-327` | _pct_change 负索引未测试 |
| `factor_batch/_cross_sectional_kernels.py:182-247` | 奇异矩阵处理未测试 |
| `factor_batch/batch_expand.py` | 因子名展开逻辑完全无测试 |
| `factor_batch/phase2_cache.py` | Phase2缓存机制无单元测试 |
| `factors/factory.py` | FactorRegistry工厂类无单元测试 |

---

## 三、低严重程度问题

### 3.1 代码重复

| 文件:行号 | 问题 |
|-----------|------|
| `batch_vector_engine.py` vs `batch_engine.py` | `_get_group_labels`, `_ret`, `_get_vol_base` 完全重复 |
| `batch_engine.py:265-285` | `compute_atr_factors` 与 `batch_vector_engine.py:340-372` 高度重复 |
| `batch_vector_engine.py:265-285` | 同上 |

### 3.2 函数过长

| 文件:行号 | 行数 |
|-----------|------|
| `factor_batch/_pipeline_core.py:_phase1_batch` | 302行 |
| `factor_batch/pipeline.py:_run_impl` | 81行 |
| `factors/base.py:compute_batch` | 265行 |
| `factors/base.py:_fetch_inputs_batch` | 213行 |
| `factors/base.py:_fetch_inputs_single` | 258行 |
| `factors/base.py:FactorRegistry` | 452行 |

### 3.3 路径遍历风险

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_pipeline_io.py:200-201` | data_dir 未验证 |
| `factor_batch/backfill.py:91` | date 拼接路径写入 |
| `factor_batch/backfill.py:147` | 同上 |

### 3.4 SQL注入风险

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_pipeline_io.py:206-212` | 日期参数直接拼接SQL |
| `factor_batch/_pipeline_core.py:61-68` | 同上 |

---

## 四、建议修复优先级

### P0 - 立即修复

1. `factors/financial_panel_utils.py:168` - 语法错误
2. `factors/expression/evaluator.py:364,437-439` - clip 语法错误
3. `factors/compound.py:89` - clip 语法错误
4. `factors/risk.py:114-115,182` - 死代码
5. `factor_batch/duckdb_parquet.py` - 共享连接线程安全
6. `factor_batch/_pipeline_helpers.py:129-130` - 审计日志静默

### P1 - 高优先级

1. `factor_batch/_pipeline_core.py:222-523` - 函数拆分
2. `factor_batch/_pipeline_core.py:1762-1846` - 代码重复
3. `factor_batch/data_cube.py:32` - 移除 noqa
4. `factor_batch/batch_vector_engine.py` vs `batch_engine.py` - 消除重复
5. `factors/batch_compute.py` - 添加日志
6. `factor_batch/qlib_factors.py:93-112` - 缓存竞态

### P2 - 中优先级

1. 统一窗口参数常量定义（MA, RSI, MACD等）
2. 添加输入验证（BatchConfig, symbols格式等）
3. 补全测试覆盖（边界条件、异常分支）
4. 实现缓存大小限制和淘汰机制
5. 统一日志级别和格式

---

## 附录：完整问题清单

详见以下分类文档：
- `boundary_issues.md` - 边界条件问题
- `exception_handling.md` - 异常处理问题
- `resource_management.md` - 资源管理问题
- `performance_issues.md` - 性能问题
- `security_issues.md` - 安全问题
- `config_constants.md` - 配置常量问题
- `interface_contracts.md` - 接口契约问题
- `test_coverage.md` - 测试覆盖问题
- `logging_monitoring.md` - 日志监控问题
- `code_quality.md` - 代码质量问题
