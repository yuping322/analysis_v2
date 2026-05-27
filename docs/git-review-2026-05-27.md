# Git Commit Review — 2026-05-27

分析时间段: 2026-05-26 10:37 ~ 2026-05-26 22:17
分支: `pre-factor-vectorization` (当前工作分支)
提交数量: 10 个

---

## 提交概览

| # | Hash | Author | 时间 | 变更规模 | 主题 |
|---|------|--------|------|----------|------|
| 1 | f509c01 | Agent | 22:17 | +1312 -2 | 对抗检验模块 (adversarial + anti_overfit) |
| 2 | 411e121 | Agent | 17:23 | +41 -22 | 东财 API 探头多端点 fallback |
| 3 | 51c9ba8 | Agent | 16:19 | +1080 -129 | 表达式引擎扩展 ( QuantGPT 风格函数) + akshare 重构 |
| 4 | 8d144b1 | Agent | 16:09 | 0 行 | DuckDB 临时文件清空 |
| 5 | 45de58c | Agent | 16:09 | +文件 | DuckDB 临时文件创建 + 数据源可用性检查 CLI |
| 6 | 5b809e5 | Agent | 15:29 | +1172 -15 | 表达式引擎函数库扩展 (sign/sigmoid/decay 等) |
| 7 | 5965ca6 | Agent | 15:04 | +大量 | Barra 因子增强 + 批量数值审计 |
| 8 | 680a3d8 | Agent | 13:17 | +1164 -53 | 因子工厂向量化 + momentum 因子批量化 |
| 9 | 918694f | Agent | 10:51 | +1184 -2 | Momentum 因子批量化 (aroon/MASS/CCI) |
| 10 | 3b0ba7f | Agent | 10:37 | +201 -58 | Factor batch pipeline 优化 + 数据加载器 |

---

## 详细分析

### P0 — 严重问题

#### 1. `5b809e5` — 表达式引擎 min_periods 参数截断风险

**文件**: `analysis_v2/factors/expression/evaluator.py`

```python
def _panel_roll_min(w: int) -> int:
    return max(1, w // 2)
```

`w // 2` 对于小窗口（w=1,2）会返回 1，而非 1//2=0。由于 rolling 传入了 `min_periods=_panel_roll_min(w)`，短窗口因子（如 `sma(x, 1)`）实际上会使用 `min_periods=1` 而非预期值。对于单日数据，`min_periods=1` 意味着第一根 K 线就会产出值，可能不符合"至少需要 50% 数据"的设计意图。

**建议**: 对 `w <= 2` 时返回 `w`（而非 `w // 2`），确保窗口验证有效。

---

### P1 — 中等问题

#### 2. `5965ca6` — `min(2, os.cpu_count() or 8)` 逻辑错误

**文件**: `analysis_v2/factors/base.py` 第 1342 行

```python
nw = min(n, 2, os.cpu_count() or 8)
```

`min()` 调用只有 2 个有效参数（2 和 cpu_count），`n` 被忽略了。这会导致无论因子数量多少，最多只用 2 个 worker。

**影响**: 大幅降低多因子并行效率。因子数量从 4 增加到 20 时应该扩展 worker，但被截断为 2。

**建议**: `nw = min(n, max(2, (os.cpu_count() or 8) // 4))`

---

#### 3. `5965ca6` — workers 配置从 `// 2` 改为 `// 4`

**文件**: `analysis_v2/factors/base.py` 第 210 行

```python
# 旧: workers = max(1, min((os.cpu_count() or 8) // 2, 16))
# 新: workers = max(1, (os.cpu_count() or 8) // 4)
```

将并行度从 50% CPU 核数降低到 25%。这可能是保守策略（避免嵌套 ThreadPoolExecutor 竞争），但对于 I/O 密集型因子计算可能过于保守。

**建议**: 确认这是有意为之的设计决策，并补充日志说明原因。

---

#### 4. `680a3d8` — IndicatorFactor._compute_batch_from_panel 中 `max(tp + 1, 2)` 边界

**文件**: `analysis_v2/factors/factory.py` 第 226 行

```python
if len(g_arrs[0]) < max(tp + 1, 2):
    continue
```

`timeperiod` 参数若为 0（如部分无参 talib 函数），则 `max(0+1, 2)=2`，所有数据都满足条件。但若 `tp=1`，则 `max(1+1,2)=2`，仍然可能不够（需要至少 2 个数据点）。

**风险**: 对于短周期因子可能跳过有效数据。

---

#### 5. `3b0ba7f` — Pipeline 超时后 cancel futures 但未等待

**文件**: `analysis_v2/factor_batch/pipeline.py` 第 692 行

```python
for f in list(pending):
    f.cancel()
ex.shutdown(wait=False, cancel_futures=True)
```

超时后立即 cancel 但 `wait=False`，可能导致资源泄漏（未关闭的线程、文件句柄）。

**建议**: 添加 `ex.shutdown(wait=True, cancel_futures=True)` 在 finally 中，确保清理完成。

---

### P2 — 轻微问题

#### 6. `51c9ba8` — 表达式引擎中的 `day_vals = weekday_vals = 0` 默认值问题

**文件**: `analysis_v2/factors/expression/evaluator.py` 第 175-178 行

```python
else:
    day_vals = weekday_vals = 0
    month_vals = 1
```

当 index 不具备 `.day` 属性时，所有股票的 day/weekday 值都设为 0。这会导致 `day()` 和 `weekday()` 函数返回常量而非真实日期，可能引入不易察觉的偏差。

**建议**: 发出警告日志，标记 index 类型异常。

---

#### 7. `411e121` — 东财 API 探头超时设置为 5s

**文件**: `analysis_v2/data/akshare_adapter.py`

```python
timeout=5,  # 从 10s 降为 5s
headers={"User-Agent": "Mozilla/5.0"},
```

东财 API 在高峰期可能响应较慢，5s 超时可能导致误判为不可用。考虑使用指数退避策略而非固定超时。

---

#### 8. `5965ca6` — `check_availability` 路径未验证

**文件**: `analysis_v2/evaluation/data_quality/source_check.py` (新增)

新增数据源可用性检查功能。新文件路径: `evaluation/data_quality/source_check.py`。

**建议**: 检查是否需要在 CI 中添加可用性冒烟测试。

---

### P3 — 信息类

#### 9. `8d144b1` / `45de58c` — DuckDB 临时文件管理

两个提交涉及 `.tmp/duckdb_temp_storage_*.tmp` 文件，这些是 DuckDB 内部缓存文件。8d144b1 清空了这些文件（释放磁盘空间），45de58c 重新创建。这些文件不应提交到 git。

**建议**: 将 `.tmp/` 添加到 `.gitignore`。

---

#### 10. `5b809e5` — 新增 `decay_linear` 函数复杂度

```python
def _decay(x: np.ndarray) -> float:
    n = len(x)
    if n == 0:
        return np.nan
    weights = np.arange(1, n + 1, dtype=float)
    return float(np.dot(x, w) / w.sum())
```

滚动窗口中使用 Python lambda 调用此函数会导致 O(n*m) 复杂度（m=窗口大小），而非 pandas 原生向量化实现。对于大数据集（>5000 行）可能有性能问题。

---

## 汇总统计

| 风险等级 | 数量 | 涉及提交 |
|----------|------|----------|
| P0 | 1 | 5b809e5 |
| P1 | 4 | 5965ca6(x2), 680a3d8, 3b0ba7f |
| P2 | 3 | 51c9ba8, 411e121, 5965ca6 |
| P3 | 2 | 8d144b1, 45de58c, 5b809e5 |

**总变更行数**: ~6100 行（包含测试文件）
**涉及模块**: factors/, factor_batch/, evaluation/, data/, cli_commands/

---

## 建议关注

1. **P0**: 表达式引擎 `min_periods` 逻辑需要验证小窗口行为
2. **P1**: `min(n, 2, os.cpu_count())` 的 bug 会严重影响批因子性能
3. **P2**: DuckDB 临时文件应加入 .gitignore
4. **新增**: adversarial + anti_overfit 评估模块代码量较大（600+ 行），建议补充单元测试

---

*报告生成时间: 2026-05-27 02:00*
