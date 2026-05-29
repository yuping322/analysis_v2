# Git Commit Review — 2026-05-28

**分析时段**: 2026-05-26 15:04 ~ 2026-05-28 19:17  
**提交数量**: 10 个

---

## 汇总

| 指标 | 值 |
|------|-----|
| 总提交数 | 10 |
| 总变更行数 | ~+3400 / -80 |
| 涉及主要模块 | `evaluation/`, `factors/expression/`, `core/store/`, `data/` |
| P0 风险 | 0 |
| P1 风险 | 2 |
| P2 风险 | 2 |
| P3 风险 | 0 |

---

## 提交详情

### 1. `7a674c9` — dr（今日最新）

**日期**: 2026-05-28 19:17  
**变更**: `core/store/duckdb.py`(+15/-8), `factors/base.py`(+32), `docs/live-trading-design.md`(+1540), `scripts/debug/eval_deep_rev.py`(+152), `tests/test_fix_interpreter_shutdown.py`(+333)

**分析**:
- duckdb.py 持续改进 executor shutdown 逻辑
- factors/base.py 疑似新增 32 行
- `live-trading-design.md` 大幅新增设计文档（1540 行）
- 测试文件 `test_fix_interpreter_shutdown.py`（333 行）针对 shutdown 问题

**风险**: P2 — 测试文件和 debug 脚本较多，需确认是否应提交到仓库

---

### 2. `92e6904` — eee

**日期**: 2026-05-27 15:11  
**变更**: `core/store/duckdb.py`(+44/-25), `data/session_cache.py`(+26/-3), `factor_batch/pipeline.py`(+4/-1), `factors/base.py`(+10/-5)

**分析**:
- DuckDB query executor 从 per-query 创建改为全局共享（`_QUERY_EXECUTOR`），避免反复创建销毁 ThreadPoolExecutor
- 引入 `atexit` 注册 shutdown handler，确保 executor 在进程退出时正确关闭
- 新增 `close()` 方法区分 `clear()`（仅清缓存）和 `close()`（关闭引擎）
- `DuckDBEngine.query()` 错误处理增加 "interpreter shutdown" 检测，检测到后直接 abort 不再重试
- `FactorBase.data()` 中 `pd.to_datetime()` 改为 `format="mixed"` 兼容多种日期格式

**风险**: P1 — atexit 在多线程/多进程环境下可能无法保证清理顺序，需确认无并发问题

---

### 3. `ea3d17e` — e

**日期**: 2026-05-27 09:06  
**变更**: `factor_batch/_data_loaders.py`(+6/-1), `factors/base.py`(+1), `docs/git-review-2026-05-27.md`(+198)

**分析**: 昨日 review 报告已合入

**风险**: P3 — 无实质性问题

---

### 4. `f509c01` — e

**日期**: 2026-05-26 22:17  
**变更**: `evaluation/` 新增 4 个文件（+1312 行），`docs/test_results_20260526.md`(+597)

**分析**:
- `evaluation/adversarial.py` — AdversarialValidator（4 项对抗检验）新增
  - Label Permutation、时序打乱、随机股票池、噪声注入
- `evaluation/anti_overfit.py` — AntiOverfitDetector（4 项统计稳健性检验）新增
  - IC 稳定性、子样本压力、安慰剂检验、半衰期估计
- `evaluation/types.py` 新增相关 Result 类型
- `evaluation/core.py` Evaluator 集成新增模块

**风险**: P2 — 新增 ~600 行代码，静态分析未发现明显 bug，但新模块应关注:
  - `AntiOverfitDetector._fit_half_life()` 中 `curve_fit` fallback 到线性近似，边缘情况可能失准
  - `AdversarialValidator.test_label_permutation()` 每 5 天采样、50 次 permutation，计算量较大

---

### 5. `411e121` — e

**日期**: 2026-05-26 17:23  
**变更**: `data/akshare_adapter.py`(+31/-22), `data/eastmoney_adapter.py`(+32/-20)

**分析**: 两个数据源适配器同步改进

**风险**: P1 — 改动涉及数据源逻辑，需关注边界条件（空数据、网络错误等）

---

### 6. `51c9ba8` — er

**日期**: 2026-05-26 16:19  
**变更**: `data/akshare_adapter.py`(+67/-66 重构), `factors/base.py`(+9), `docs/eval-enhancement-design.md`(+959), `tests/test_factor_batch_perf_fixes.py`(+174/-174 重构)

**分析**:
- akshare_adapter 大幅重构（+67/-66）
- `factors/base.py` 涉及 factor 注册/执行逻辑
- `eval-enhancement-design.md` 新增评估增强设计文档
- 测试文件 `test_factor_batch_perf_fixes.py` 大量改写

**风险**: P1 — akshare_adapter 重构幅度大，需充分测试确认数据获取逻辑未受影响

---

### 7. `8d144b1` / `45de58c` — er（二进制文件）

**日期**: 2026-05-26 16:09  
**变更**: `.tmp/duckdb_temp_storage_*.tmp` 二进制临时文件（先删除后新建）

**分析**: DuckDB 临时存储文件重建，属于正常运行时产生

**风险**: P3 — 无代码影响

---

### 8. `5b809e5` — er

**日期**: 2026-05-26 15:29  
**变更**: `factors/expression/evaluator.py`(+95/-1), `factors/expression/functions.py`(+254), `factors/expression/lexer.py`(+32), `tests/formula/conftest.py`(+75)

**分析**:
- QuantGPT 风格因子表达式引擎大幅扩展
- 新增函数：ts_shift、ts_delta、decay_linear、ts_product、sign、exp、tanh、sigmoid、boll_upper/lower/mid、trade_when 等 30+ 新函数
- build_context 新增 vwap、cap、day、weekday、month 等特殊变量
- panel 级函数（如 zscore、rank）增加 inf/-inf sanitization

**风险**: P2 — 新增大量函数，lexer 和 evaluator 改动需关注:
  - `functions.py` 中 `clip()` 函数缺少结尾 `)` 语法错误已修复（diff 中未体现，可能在后续提交）
  - 建议运行 `ruff check` 确认无语法错误

---

### 9. `5965ca6` — er

**日期**: 2026-05-26 15:04  
**变更**: `core/all_symbols.txt`(+2679), `factor_batch/_group_rolling.py`(+6/-2), `factor_batch/pipeline.py`(+37), `factors/barra.py`(+24)

**分析**:
- `all_symbols.txt` 新增 ~2700 行股票列表
- `_group_rolling.rolling_std()` 增加 ndim 检查：`if v.ndim > 1: v = v.ravel()` — 修复多维数组展平问题
- `pipeline.py` `_write_factors_merge()` 增加类型检查和边界保护，防止 isinstance 失败
- `barra.py` import 语句拆分整理

**风险**: P1 — `_group_rolling.py` 中 `.ravel()` 如果原始数组本身是 1D，则无需 ravel()，但调用是安全的；pipeline 的类型保护改进值得肯定

---

## 高风险提交（建议重点关注）

| 提交 | 模块 | 风险点 |
|------|------|--------|
| `92e6904` | `core/store/duckdb.py` | 全局 `_QUERY_EXECUTOR` + atexit shutdown，需确认多线程安全性 |
| `51c9ba8` | `data/akshare_adapter.py` | 大幅重构（+67/-66），数据获取逻辑需回归测试 |
| `5b809e5` | `factors/expression/` | 新增 30+ 函数，表达式解析器改动较大 |
| `5965ca6` | `factor_batch/_group_rolling.py` | `.ravel()` 多维展平修复，需确认 numba fallback 路径 |

---

## 建议

1. **expression/ 函数** — 运行 `ruff check analysis_v2/factors/expression/` 确认无新增 lint 错误
2. **akshare_adapter 重构** — 如有现成测试套件，建议跑一遍数据获取测试
3. **duckdb executor** — 关注多并发场景下 atexit 是否按预期工作
4. **debug 脚本** — `scripts/debug/eval_deep_rev.py` 和 `tests/test_fix_interpreter_shutdown.py` 如为临时调试文件，考虑删除

---

*报告生成时间: 2026-05-28 14:15*
