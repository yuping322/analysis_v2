# Git Commit Review - 2026-05-22

**分析时间段**: 2026-05-18 ~ 2026-05-21
**提交数量**: 10
**分支**: `pre-factor-vectorization` (基于 `main`)

---

## 提交概览

| # | 哈希 | 作者 | 时间 | 摘要 | 风险 |
|---|------|------|------|------|------|
| 1 | `8f496bd` | Agent | 05-21 23:07 | dr (session_cache + factor_batch) | P1 |
| 2 | `689da00` | Agent | 05-21 21:47 | er (DuckDB/数据层大改) | P1 |
| 3 | `622a922` | Agent | 05-21 18:17 | dr (配置/因子/panel context) | P2 |
| 4 | `4151298` | Agent | 05-21 17:32 | dr (panel context 测试) | P2 |
| 5 | `72b16bb` | Agent | 05-21 17:04 | dr (panel context 新增) | P1 |
| 6 | `78be7a3` | Agent | 05-21 16:43 | dr (cross_sectional factor) | P1 |
| 7 | `c848fad` | Agent | 05-21 14:37 | e (cross_sectional + vectorize) | P1 |
| 8 | `b93aee9` | Agent | 05-21 10:41 | refactor: 重构批处理引擎 | P0 |
| 9 | `dfc574d` | Agent | 05-20 22:04 | dr (batch_vector_engine 大改) | P2 |
| 10 | `21c3d45` | Agent | 05-18 10:26 | dr (cli/eval/downloader) | P3 |

---

## 详细分析

### P0 - 严重问题

#### commit `b93aee9` - 重构批处理引擎，移除旧向量引擎和分组构建器

**文件变更**: 95 files, +7709/-4462

**问题**:

1. **大规模删除代码风险**
   - 移除 `batch_vector_engine.py` (1766 行)
   - 移除 `engine_group_specs.py` (528 行)
   - 移除 `group_builder.py` (107 行)
   - 总计删除约 2400 行核心逻辑

2. **新模块稳定性存疑**
   - 新增 `_cross_sectional_kernels.py` (497 行)
   - 新增 `_group_rolling.py` (558 行)
   - 新增 `data_cube.py` (1163 行)
   - 新增 `expr_evaluator.py` (336 行)
   - 这些模块是全新引入，缺少足够测试覆盖

3. **Golden 测试数据新增**
   - `tests/golden/` 目录新增 30+ 个 .npy 文件
   - 需确认这些 golden 数据是否覆盖关键场景

**建议**: 建议在独立分支验证 1-2 周后再合并

---

### P1 - 需要关注

#### commit `8f496bd` - session_cache 修复

**文件变更**: 10 files, +1105/-159

**关键修改**:
```python
# 抢先占位，阻断其他线程进入 DuckDB 查询
if sym_str not in self._daily:
    self._daily[sym_str] = {"qfq": pd.DataFrame()}
```

**潜在问题**:
1. 抢先占位策略在并发场景下可能导致空数据被缓存
2. `lookback_start` 从 18 个月改为 60 个月，内存占用增加
3. `DuckDBEngine` memory_limit 从 1GB 降到 256MB，可能影响性能

**建议**: 检查空 DataFrame 占位是否会导致下游逻辑错误

---

#### commit `689da00` - DuckDB/数据层大改

**文件变更**: 12 files, +2536/-842

**关键修改**:
1. `MAX_DAILY_LOOKBACK` 从 1000 改为 500
2. `fin_lookback` 从 5 年改为 3 年
3. 新增 `_expand_symbols_for_filter()` 方法处理交易代码格式
4. 新增 `_daily_partition_scan_failed` 标志

**潜在风险**:
1. lookback 时间缩短可能影响 Vol250 等长周期因子的准确性
2. symbol 格式扩展逻辑复杂，可能遗漏某些边界情况

---

#### commit `72b16bb` + `4151298` - Panel Context 新增

**文件变更**: 4-5 files, +1190/-256

**关键**: `_panel_context.py` 从 261 行减少到 0，新实现 `analysis_v2/factor_batch/_panel_context.py` 扩展到 353+ 行

**风险**: 重写 panel context 逻辑，可能影响因子计算的上下文管理

---

#### commit `78be7a3` - CrossSectionalFactor

**文件变更**: 14 files, +1605/-862

**关键修改**:
1. 新增 `CrossSectionalFactor` 基类
2. 新增 `factors/cross_sectional.py` (44 行)
3. 新增 `factors/size_derived.py` (127 行)
4. 修改 `factors/base.py` (+227/-行)

**风险**:
1. 新增的截面因子需要全市场截面数据，可能引入 O(N) 内存问题
2. `compute_batch` 方法从 parquet 文件合并数据，大数据集可能 OOM

---

#### commit `c848fad` - 向量化引擎+截面因子

**文件变更**: 8 files, +1443/-261

**关键**:
1. 新增 `_cross_sectional_kernels.py` (490 行)
2. 新增 `_panel_ctx.py` (207 行)
3. 新增 `_vectorize.py` (113 行)
4. 修改 `technical.py` (+312 行)

**风险**: 技术指标批量计算重构，可能影响现有因子逻辑

---

### P2 - 中等风险

#### commit `622a922` - 配置/因子修复

**关键修改**:
1. `config.start_date = resolved_start` 被移除 → config 对象状态不一致
2. `config.symbols[:] = valid` 改为 `config.symbols = list(valid)` → 避免原地修改
3. `_detect_nan_columns` 添加 null_count None 检查

**建议**: 确认 config 对象状态管理是否一致

---

#### commit `dfc574d` - batch_vector_engine 大改

**文件变更**: 18 files, +5588/-1423

这是 refactor 前的大幅修改，引入大量新代码

---

### P3 - 低风险

#### commit `21c3d45` - cli/eval/downloader

**文件变更**: 4 files, +50/-7

风险较低，较小修改

---

## 统计汇总

| 指标 | 数值 |
|------|------|
| 总提交数 | 10 |
| 变更文件数 | 95 (最大提交) |
| 新增行数 | ~20000+ |
| 删除行数 | ~10000+ |
| P0 问题 | 1 |
| P1 问题 | 5 |
| P2 问题 | 2 |
| P3 问题 | 1 |

## 风险分布

```
P0: ██ (10%)
P1: ██████████ (50%)
P2: ████ (20%)
P3: ██ (10%)
None: ██ (10%)
```

---

## 重点关注

1. **commit `b93aee9`** - 2400+ 行删除，核心批处理引擎重构
   - 建议: 独立分支验证两周
   - 关注: 新模块测试覆盖率

2. **DuckDB memory limit 调整** - 从 1GB 降至 256MB
   - 影响: 批量查询可能变慢
   - 建议: 监控实际运行性能

3. **lookback 时间缩短** - 18个月→60个月, 5年→3年
   - 影响: 长周期因子可能数据不足
   - 建议: 验证 Vol250, 52Week 等因子

---

## 建议

1. 近期所有提交集中在 `pre-factor-vectorization` 分支，建议尽快 review 并合并到 `main`
2. 当前提交消息过于简单（"dr", "er", "e"），应使用有意义的描述
3. 大量新增代码，建议补充测试用例
4. 考虑添加 CI 自动化测试，防止 regression

---

*报告生成时间: 2026-05-22 02:00*