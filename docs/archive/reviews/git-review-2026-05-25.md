# Git 提交分析报告 - 2026-05-25

**分析时段**: 2026-05-20 10:45 ~ 16:49  
**提交数量**: 10 个  
**分支**: origin/main  
**分析人**: Agent

---

## 提交概览

| # | Hash | 作者 | 时间 | 消息 |
|---|------|------|------|------|
| 1 | 7c5473c | Agent | 16:49 | dr (QLib 重构: 12k行 monolith 拆分为 qlib/ 包) |
| 2 | d13910d | Agent | 15:51 | dr (batch_engine 扩展, data_cube 新增, 代码质量文档) |
| 3 | e1f2201 | Agent | 15:27 | er (barra.py 重构) |
| 4 | a516e5d | Agent | 15:12 | er (Phase C: 删除 panel.py, 清理废弃因子接口) |
| 5 | bf79a83 | Agent | 14:23 | ee (Phase B: panel.py 新增, 因子接口层) |
| 6 | 464e1b7 | Agent | 13:49 | ee (style_quality.py 精简, financials.py 整理) |
| 7 | e3991be | Agent | 13:06 | rd (删除 financials/style_quality 重复代码) |
| 8 | 4208f642 | Agent | 12:57 | rd (qlib_alpha.py 重构, migrate_qlib_alpha.py 删除) |
| 9 | 7d388be | Agent | 11:53 | rd (_pipeline_core.py 1800行新增, 大量因子文件重构) |
| 10 | aedcf03 | Agent | 10:45 | rd (planner.py 新增, factor_kit 目录重建) |

---

## 变更统计

| 指标 | 数值 |
|------|------|
| 总变更行数 | ~42,000+ 行 |
| 新增文件 | ~50+ |
| 删除文件 | ~60+ |
| 涉及模块 | factor_batch, factors, core, data, tests |

---

## 详细分析

### P0 — 阻塞性问题 (立即修复)

#### 1. `_load_ohlcv_duckdb` SQL 注入风险
**提交**: 7d388be  
**文件**: `analysis_v2/factor_batch/_pipeline_core.py`  
**严重程度**: P0  
**问题**: SQL 查询直接拼接 `start` 和 `end` 参数：
```python
sql = f"""
    SELECT * FROM read_parquet(...)
    WHERE ... date >= '{start}' AND date <= '{end}'
"""
```
`start` 和 `end` 来自外部输入，虽通常为日期格式，但缺乏参数化查询保护。  
**建议**: 使用 DuckDB 参数化查询：`WHERE date >= ? AND date <= ?`，并传递 `(start, end)` 元组。

---

#### 2. `_pipeline_core.py` 超长函数未拆分
**提交**: 7d388be → d13910d (延续)  
**文件**: `analysis_v2/factor_batch/_pipeline_core.py`  
**严重程度**: P0  
**问题**: 
- `_phase1_batch`: 302 行
- `_submit_normal`: 77 行，含嵌套函数
- `_submit_isolated`: 79 行
- `_compute_one_stock_phase2b_worker`: 101 行
- `_compute_size_derived_factors`: 86 行

`docs/code_quality.md` 已识别此问题但未修复。  
**建议**: 拆分函数，提取子函数或辅助模块。

---

#### 3. `batch_vector_engine.py` vs `batch_engine.py` 代码重复
**提交**: d13910d  
**文件**: `batch_vector_engine.py`, `batch_engine.py`  
**严重程度**: P0  
**问题**: 以下函数完全重复：
- `_get_group_labels` (两文件各有一份)
- `_ret` 计算逻辑
- `_get_vol_base`

`docs/code_quality.md` 已记录但未解决。  
**建议**: 提取共享函数到 `factor_batch/_shared.py` 或 `core/utils.py`。

---

### P1 — 高优先级 (尽快修复)

#### 4. `compute_talib_factors` 扩展后错误处理不完整
**提交**: d13910d  
**文件**: `analysis_v2/factor_batch/batch_engine.py`  
**严重程度**: P1  
**问题**: 新增大量 TA-Lib 因子(SMA, EMA, RSI, MACD, STOCH 等)，但部分函数的返回值未检查：
```python
# MACD 返回 3 值，只检查了 dif
if dif is not None:
    a_dif[mask] = dif
    a_dea[mask] = dea  # dea 可能为 None 但未检查
    a_hist[mask] = hist  # hist 可能为 None
```
**建议**: 对所有多输出 TA-Lib 函数统一检查每个返回值。

---

#### 5. `storage.py` `get_stock_minute` 返回值处理
**提交**: d13910d  
**文件**: `analysis_v2/data/storage.py`  
**严重程度**: P1  
**问题**: 第 402 行逻辑冗余：
```python
rows = (result["symbol"] != "").sum() if "symbol" in result.columns else len(result)
return result[:rows] if isinstance(rows, int) and rows > 0 else result
```
`rows` 始终为 `int`，`isinstance` 检查多余。另外 `result[:rows]` 会截断而非过滤空行。  
**建议**: 使用 `result[result["symbol"] != ""]` 过滤空行。

---

#### 6. `build_north_holdings_cube` 逐 symbol 调用
**提交**: d13910d  
**文件**: `analysis_v2/factor_batch/data_cube.py`  
**严重程度**: P1  
**问题**: N 个 symbol 串行调用 `get_north_money_holdings`，无并发：
```python
for sym in symbols:
    df = data_source.get_north_money_holdings(sym, end_date=end_date)  # 同步阻塞
```
对大 universe (3000+ stocks) 会非常慢。  
**建议**: 使用 `ThreadPoolExecutor` 并发获取。

---

#### 7. `data_cube.py` 顶部 `# noqa` 禁用过多
**提交**: d13910d  
**文件**: `analysis_v2/factor_batch/data_cube.py:32`  
**严重程度**: P1  
**问题**: 
```python
SUBKEY_NEWS_DEFAULT = "daily"  # noqa: S608, C901, PLR0913, E501, PLC0415, SLF001, S112
```
禁用了 8 个 pylint/flake8 检查，掩盖潜在问题。  
**建议**: 逐个修复问题后移除 noqa。

---

#### 8. `batch_engine.py` `compute_talib_factors` 中 `min_len` 逻辑不一致
**提交**: d13910d  
**文件**: `analysis_v2/factor_batch/batch_engine.py`  
**严重程度**: P1  
**问题**: `_talib_per_group` 使用 `kwargs.get("min_len")` 动态确定最小长度，但不同 TA-Lib 函数的要求不同：
- SMA 需要 `timeperiod + 1` 个数据点
- MACD 需要 26 + signalperiod 个点
- HT_* Hilbert Transform 可能需要更多

当前实现使用固定 `max(timeperiod + 1, 2)` 可能导致部分输出 NaN。  
**建议**: 为每个函数簇指定正确的 `min_len`。

---

### P2 — 中优先级

#### 9. `base.py` 大函数未拆分
**提交**: 持续  
**文件**: `analysis_v2/factors/base.py`  
**问题**: 
- `compute_batch`: 265 行
- `_fetch_inputs_batch`: 213 行
- `_fetch_inputs_single`: 258 行
- `FactorRegistry`: 452 行

**建议**: 按功能拆分或使用混合类型。

---

#### 10. QLib 拆分后测试覆盖验证
**提交**: 7c5473c  
**文件**: `factors/qlib/`  
**问题**: Alpha101/Alpha191 从单文件拆分为 3 个子模块，需验证：
- 所有因子是否正确导出
- 表达式解析是否兼容
- 性能是否未退化

**建议**: 运行完整因子回测对比验证。

---

### P3 — 低优先级

#### 11. `get_stock_minute` 异常静默处理
**提交**: d13910d  
**文件**: `analysis_v2/data/storage.py`  
**问题**: `except Exception: continue` 吞掉所有异常，返回空 DataFrame。  
**建议**: 至少记录 warning 日志。

---

## 汇总

| 风险等级 | 数量 | 关键问题 |
|---------|------|----------|
| P0 | 3 | SQL 注入、超长函数、代码重复 |
| P1 | 5 | TA-Lib 错误处理、性能问题、异常处理 |
| P2 | 2 | 大函数拆分、测试验证 |
| P3 | 1 | 日志缺失 |

---

## 重点关注

1. **立即修复**: `_load_ohlcv_duckdb` SQL 注入风险 (7c5473c)
2. **尽快修复**: `compute_talib_factors` 多返回值检查 (d13910d)
3. **计划修复**: `_pipeline_core.py` 函数拆分 (d13910d)
4. **验证**: QLib 拆分后因子功能完整性 (7c5473c)

---

*报告生成时间: 2026-05-25 14:xx UTC*
