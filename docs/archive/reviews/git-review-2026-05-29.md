# Git 提交分析报告 - 2026-05-29

分析时间段：2026-05-26 15:04 ~ 2026-05-28 19:17
分析提交数：10 个
分支：`pre-factor-vectorization` (基于 origin/pre-factor-vectorization)

---

## 汇总统计

| 指标 | 数值 |
|------|------|
| 总提交数 | 10 |
| 总变更行数 | +4,487 / -187 |
| 涉及核心模块 | factors/, factor_batch/, data/, core/store/, evaluation/ |
| 风险分布 | P0: 1, P1: 4, P2: 3, P3: 2 |

---

## 详细分析

### P0 - 严重风险

**commit `7a674c9` (dr) - DuckDB 超时参数调整**
- **变更文件**: `analysis_v2/core/store/duckdb.py`
- **变更**: 将默认查询超时从 120s 增加到 300s
- **风险分析**:
  - 300s 超时可能导致长时间阻塞的查询继续占用资源而非快速失败
  - 与前一个 commit `92e6904d` 一起看，移除了超时后的 `conn.close()` 调用，可能导致连接泄漏
  - **建议**: 超时参数应可配置，默认值不宜过大；超时后应确保连接正确释放

---

### P1 - 高风险

**commit `45de58c9` (er) - 大规模表达式引擎重构**
- **变更文件**: 34 个文件，+1074 / -107 行
- **变更内容**:
  - 新增 `phase2_ops.py` (303行)、`_numba_kernels.py` (40行) 等核心模块
  - `evaluator.py` 新增 101 行，包含 `ts_corr`, `ts_cov`, `ts_skewness` 等新算子
  - `factors/base.py` 重构缓存预检逻辑，使用 SessionDataSource 内部缓存
- **风险分析**:
  - 滚动窗口计算中 `min_periods=1` 可能在数据不足时产生不稳定结果
  - `ts_skewness`/`ts_kurtosis` 使用 `w//2` 作为 min_periods，窗口小于 4 时可能有问题
  - SessionDataSource 内部 `_find_daily_in_cache` 直接访问虽然快，但绕过数据源抽象层
  - **建议**: 对新算子补充边界情况测试

**commit `92e6904d` (eee) - DuckDB 查询执行器重构**
- **变更文件**: `core/store/duckdb.py`, `factor_batch/pipeline.py`, `data/session_cache.py`
- **变更内容**:
  - 引入全局共享的 `_QUERY_EXECUTOR` 避免每次查询创建新线程池
  - 注册 `atexit` 清理函数确保 shutdown 时等待
  - `pipeline.py` 中 `session_ds.clear()` → `session_ds.close()`
- **风险分析**:
  - `atexit` 注册顺序敏感，如果其他模块已在 shutdown 过程中，可能导致 "cannot schedule new futures"
  - 移除超时后的 `conn.close()` 可能导致连接未正确释放
  - `_QUERY_EXECUTOR.shutdown(wait=True)` 在某些场景下可能卡住
  - **建议**: 增加更健壮的清理机制和超时

**commit `51c9ba8` (er) - SessionDataSource 类型检查绕过**
- **变更文件**: `analysis_v2/factors/base.py`
- **变更内容**: 将 `isinstance(ds, SessionDataSource)` 改为字符串检查 `"SessionDataSource" in type(ds).__name__`
- **风险分析**:
  - 字符串匹配不如 `isinstance` 可靠，可能匹配到相似类名
  - 如果子类化 SessionDataSource，字符串检查可能失效
  - **建议**: 恢复使用 `isinstance` 或使用 `hasattr` + 类型检查

**commit `5965ca6` (er) - 因子批量计算管道重构**
- **变更文件**: `factor_batch/pipeline.py`, `factors/base.py`, `factors/barra.py` 等
- **变更内容**: 多处 factor_batch 和 factors 模块的重构
- **风险分析**:
  - 变更涉及因子计算核心逻辑，回归风险较高
  - **建议**: 确保有足够的集成测试覆盖

---

### P2 - 中等风险

**commit `ea3d17e` (e) - 数据加载器与因子基类调整**
- **变更文件**: `factor_batch/_data_loaders.py`, `factors/base.py`
- **风险**: 数据加载器变更可能影响因子计算输入

**commit `f509c01` (e) - 评估模块增强**
- **变更文件**: `evaluation/` 下多个文件
- **新增**: `adversarial.py`, `anti_overfit.py`
- **风险**: 新评估模块尚未经过充分验证

**commit `411e12` (e) - 数据源适配器调整**
- **变更文件**: `data/akshare_adapter.py`, `data/eastmoney_adapter.py`
- **风险**: 外部数据源接口变更可能导致数据获取失败

---

### P3 - 低风险

**commit `5b809e5` (er) - 表达式引擎函数扩展**
- **变更文件**: `evaluator.py`, `functions.py`, `lexer.py`
- **风险**: 新增的表达式函数需要测试覆盖

**commit `8d144b1` (er) - DuckDB 临时文件清理**
- **变更**: 删除 `.tmp/duckdb_temp_storage_*.tmp` 临时文件
- **风险**: 低，纯清理操作

---

## 高风险提交汇总

| 优先级 | 提交 | 主要问题 |
|--------|------|----------|
| P0 | `7a674c9` | DuckDB 300s 超时可能导致资源占用过长 |
| P1 | `45de58c9` | 表达式引擎大规模重构，边界情况未充分测试 |
| P1 | `92e6904d` | atexit/shutdown 可能导致死锁或资源泄漏 |
| P1 | `51c9ba8` | 类型检查从 isinstance 改为字符串匹配，不可靠 |
| P1 | `5965ca6` | 因子计算核心模块重构，回归风险高 |

---

## 建议关注

1. **DuckDB 连接管理**: 建议审查 `92e6904d` 和 `7a674c9` 的组合效果，确保超时和清理机制正常工作
2. **表达式引擎测试**: `45de58c9` 引入了大量新算子，建议补充边界情况测试
3. **类型检查回归**: `51c9ba8` 的字符串匹配可能引入非预期行为，建议恢复 isinstance 检查
4. **SessionDataSource API**: 确保 `close()` 方法在所有数据源实现中存在
