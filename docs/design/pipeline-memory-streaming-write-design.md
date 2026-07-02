# Pipeline 内存优化：sub-batch 流式写盘方案

> 目标：解决 `_phase2_multi_date()` 中 `accumulated` 字典堆积全部 sub-batch panel 导致内存峰值过高的问题
> 关联：`pipeline-perf-optimization-plan.md` Section 3.2（backfill 分批）、Section 9（内存风险）

---

## 1. 问题分析

### 1.1 当前行为

`_phase2_multi_date()` (`pipeline.py:718-792`) 在每个 chunk 内：

```python
accumulated: dict[str, pd.DataFrame] = {}
for sub_start in range(0, len(fg_factors), factor_batch_size):
    res = FactorRegistry.compute_factors_batch(...)   # 计算一批
    accumulated.update(res)                            # 攒进去
    del res; gc.collect()

# ← 全部算完才写盘
if accumulated:
    _write_multi_date_slices(accumulated, ...)
    del accumulated
```

### 1.2 内存峰值估算

| 参数 | 典型值 |
|------|--------|
| fg_factors | ~200 (financial 组) |
| factor_batch_size | 40 |
| sub-batch 数量 | 5 |
| 每个 panel | 19 dates × 5500 symbols × 8 bytes ≈ 0.8 MB |
| 5 批同时驻留 | 200 × 0.8 MB ≈ **160 MB** (纯数值) |
| pandas 开销 (3-5×) | **480-800 MB** |
| 加上 SessionDataSource 缓存 (~2 GB) | 峰值 **2.5-3 GB** |

### 1.3 核心矛盾

| 维度 | 攒齐再写 | 边算边写 |
|------|-----------|----------|
| 内存 | ❌ 全部 panel 驻留 | ✅ 每批用完即释 |
| I/O | ✅ 每个日期文件写 1 次 | ❌ 每个日期文件写 N 次 |
| 数据对齐 | ✅ 所有因子一次性对齐 | ⚠️ 需要 merge |
| 崩溃恢复 | ❌ 半成品丢失 | ✅ 已写数据可保留 |

---

## 2. 直接改法及其问题

最直觉的改动——sub-batch 算完立即写盘：

```python
# 直接改法（有问题）
for sub_start in range(0, len(fg_factors), factor_batch_size):
    res = compute_factors_batch(...)
    # ffill/bfill 处理
    _write_multi_date_slices(res, ...)   # ← 直接写
    del res; gc.collect()
```

这会引入以下 **5 个问题**：

### 问题 2.1：同一日期 parquet 文件被多次 merge 写入

**现象**：200 因子 / 40 每批 = 5 批。每个日期的 `factors_financial.parquet` 被写 5 次。

**每次写入的 `_write_factors_merge` 路径**：

```
1. 读已存在的 parquet (逐渐变大)
2. 检测已有列 vs 新列
3. outer merge on [date, symbol]
4. fillna 合并
5. 写回 parquet
```

| 批次 | 读取列数 | 写入列数 | 文件大小 |
|------|---------|---------|---------|
| 1 | 0 (新文件) | 2 + 40 | ~0.3 MB |
| 2 | 42 | 2 + 40 | ~0.6 MB |
| 3 | 82 | 2 + 40 | ~0.9 MB |
| 4 | 122 | 2 + 40 | ~1.2 MB |
| 5 | 162 | 2 + 40 | ~1.5 MB |

总计：读 + 写 ~4.5 MB × 19 dates = **~85 MB I/O**（原本只需 ~1.5 MB × 19 = ~28 MB）。

**风险等级**：中。I/O 放大约 3×，但 SSD 上绝对时间增加可控（~1-2s）。

### 问题 2.2：跨 sub-batch 的 symbol 对齐不一致

**现象**：`_write_multi_date_slices` 第 892-893 行计算 `common_syms` 时取所有因子的 symbol 并集：

```python
sym_sets = [set(row_data[fn][1]) for fn in needed if fn in row_data]
common_syms = np.array(sorted(set.union(*sym_sets)))
```

- 攒齐再写：200 因子的 symbol 全部对齐，`common_syms` 包含全量 symbol
- 边算边写：sub-batch 1 中的 financial 因子可能覆盖 5200 只股票，sub-batch 2 中的 quality 因子可能只覆盖 5000 只。每次写入的 `common_syms` 不同

**后果**：merge 后部分 symbol 的部分因子列出现 NaN——业务上正确（因子本身就没有该 symbol 的数据），但下游读数据时看到不连续的 NaN 模式，可能与"一次性写入"的输出有微妙差异。

**风险等级**：低。`outer merge + fillna` 逻辑能保证最终结果一致，只是中间状态有 NaN pattern 差异。

### 问题 2.3：`_filter_existing_factors` 误判

**现象**：`_filter_existing_factors` (`pipeline.py:1723`) 通过读取 parquet schema 检查哪些因子已存在：

```python
def _filter_existing_factors(factors, date, fg_name, output_dir):
    existing_cols = set(pq.ParquetFile(file_path).schema.names)
    needed = [f for f in factors if f not in existing_cols]
    return needed
```

sub-batch 1 写入后，`factors_financial.parquet` 包含 40 列。此时：

| 场景 | 行为 | 是否正确 |
|------|------|---------|
| 同一次运行，sub-batch 2 | `_filter_existing_factors` 对 batch 2 的 40 个因子做检查，这 40 个因子名与 batch 1 不重叠 → 全部 needed → 正确写入 | ✅ |
| 增量运行（重跑同一日期） | 40 个因子已存在 → 这些因子跳过不重算 → 正确 | ✅ |
| 崩溃后重跑 | sub-batch 1 的 40 因子已写入，重跑时全量 fg_factors (200) 做检查 → 40 已存在跳过，160 重算 → **正确** | ✅ |

**但存在一个微妙问题**：如果 sub-batch 1 写了 40 列到日期 A，sub-batch 2 还没写就崩溃了。重跑时：

- 日期 A 有 40 列，缺失 160 列
- `_filter_existing_factors` 对全量 200 因子返回 160 个 needed
- 重跑会计算并写入缺失的 160 列 → **最终数据正确**

**结论**：`_filter_existing_factors` 在增量写入场景下天然幂等，不需要修改。

### 问题 2.4：崩溃后产生不完整的半成品数据

**现象**：5 批写入如果在第 3 批后崩溃：

| 状态 | 内容 |
|------|------|
| 日期 A 的 `factors_financial.parquet` | 120 因子列（3 批 × 40），缺失后 80 列 |
| 日期 B | 同上 |

**当前行为（攒齐再写）**：崩溃后所有日期均为 0 列（根本没写），重跑从零开始。

**新行为（边算边写）**：崩溃后部分日期有部分列。重跑时 `_filter_existing_factors` 正确识别并跳过已写列，补全缺失列。

**风险等级**：低。新行为实际上**更佳**——崩溃恢复粒度更细，数据丢失更少。

### 问题 2.5：I/O 写放大

**现象**：parquet 是列存格式，不支持追加列。每次 merge 必须重写整个文件。

每次 `_write_factors_merge` 的 I/O 成本：

```
读现有文件 (O(已有列)) + 构建新 DataFrame + 写整个文件 (O(已有列 + 新列))
```

| 阶段 | 写入次数/日期 | 总写入次数 (19 dates) |
|------|:------------:|:-------------------:|
| 攒齐再写 | 1 | 19 |
| 边算边写 (5 批) | 5 | 95 |

每次写入涉及 `normalize_output`（完整 DataFrame 遍历）+ parquet 序列化。对于 5500 行的宽表：

- 单次写入：~50-100ms
- 5 次写入：~250-500ms / 日期

19 日期额外增加：`(250-500ms × 19) ≈ 5-10s`

**风险等级**：低。额外耗时占比小（整体 2000+s 的流程中）。

---

## 3. 完整解决方案

### 3.1 总体策略：sub-batch 流式写盘 + merge 安全保障

```
原流程:  compute → accumulate → accumulate → ... → write(all)
新流程:  compute → write(batch_1) → free → compute → write(batch_2) → free → ...
```

核心改动点：

| 改动 | 位置 | 说明 |
|------|------|------|
| A. 移除 accumulated，改为逐批写 | `pipeline.py:718-792` | 主循环重构 |
| B. 新增 `_write_sub_batch_slices` | `pipeline.py` 新函数 | 复用 `_write_multi_date_slices` 的日期切片逻辑 |
| C. merge 幂等性保证 | `_write_factors_merge` | 确保多次 merge 结果一致 |
| D. backfill 特殊处理 | `pipeline.py` | backfill 模式仍需全量写 |
| E. 原子性保障 | `_write_factor_result` | 保留 .tmp + os.replace |

### 3.2 改动 A：主循环重构

**目标**：`(pipeline.py:718-792)` — 移除 `accumulated`，每个 sub-batch 算完立即写盘。

```python
def _phase2_multi_date(
    config, fg_factors, fg_name, dates, result, output_dir,
    processed_dates, backfill=False, _result_lock=None,
):
    chunk_size = max(config.chunk_days or 20, 1)
    factor_batch_size = (
        len(fg_factors) if backfill
        else max(config.factor_batch_size or 10, 1)
    )

    ok, fail = 0, 0
    s2_compute = s2_fillna = s2_write = 0.0

    for chunk_idx in range(0, len(dates), chunk_size):
        chunk_dates = dates[chunk_idx : chunk_idx + chunk_size]
        chunk_start, chunk_end = chunk_dates[0], chunk_dates[-1]

        for sub_start in range(0, len(fg_factors), factor_batch_size):
            sub_factors = fg_factors[sub_start : sub_start + factor_batch_size]

            # ── compute ──
            t = time.time()
            if backfill:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors, config.symbols,
                    start_date=None, end_date=chunk_end,
                    factor_workers=config.factor_workers,
                    skip_panel_ctx=config.skip_batch,
                )
            else:
                res = FactorRegistry.compute_factors_batch(
                    sub_factors, config.symbols,
                    start_date=chunk_start, end_date=chunk_end,
                    factor_workers=config.factor_workers,
                    skip_panel_ctx=config.skip_batch,
                )
            s2_compute += time.time() - t

            # ── fillna ──
            for name, panel in res.items():
                if panel is not None and not panel.empty:
                    res[name] = panel.ffill().bfill() if backfill else panel.ffill()

            # ── 立即写盘 ──
            if res:
                t = time.time()
                sub_ok, sub_fail = _write_sub_batch_slices(
                    res, fg_name, chunk_dates, config,
                    result, output_dir, processed_dates,
                )
                s2_write += time.time() - t
                ok += sub_ok
                fail += sub_fail

            del res
            gc.collect()

    # ── 汇总计时 ──
    if _result_lock:
        with _result_lock:
            result.phase_timings["stage2_file_groups/compute"] += s2_compute
            result.phase_timings["stage2_file_groups/fillna"] += s2_fillna
            result.phase_timings["stage2_file_groups/write"] += s2_write

    return ok, fail
```

**关键变化**：
1. 移除 `accumulated` 字典
2. 每个 sub-batch 算完立即调用 `_write_sub_batch_slices`
3. `del res; gc.collect()` 紧跟写入之后

### 3.3 改动 B：新增 `_write_sub_batch_slices`

**设计思路**：与 `_write_multi_date_slices` 共享核心逻辑（日期切片 + 写入），但参数简化（只处理单批因子的结果 dict）。

```python
def _write_sub_batch_slices(
    batch_res: dict[str, pd.DataFrame],
    fg_name: str,
    dates: list[str],
    config: BatchConfig,
    result: BatchResult,
    output_dir: str,
    processed_dates: set[str],
) -> tuple[int, int]:
    """将单个 sub-batch 的因子结果按日期切片写入 parquet。

    与 _write_multi_date_slices 的区别：
    1. 输入是单批因子（而非全量 accumulated）
    2. 每次写入只是增量 merge，不替换已有列
    3. _filter_existing_factors 确保不重复写入同一因子

    幂等性保证：
    - 多次调用对同一日期文件做 merge，结果等价于一次性写入全量因子
    - _filter_existing_filters 跳过已存在列，避免覆盖
    - outer merge + fillna 确保新旧数据正确合并
    """
    ok, fail = 0, 0
    total = len(dates)
    symbol_set = set(config.symbols)
    _log_interval = max(total // 5, 1)

    for i, d in enumerate(dates):
        try:
            row_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            for factor_name, panel in batch_res.items():
                if panel is None or panel.empty:
                    continue
                # ── 日期切片（与 _write_multi_date_slices 相同逻辑） ──
                if isinstance(panel.index, pd.DatetimeIndex):
                    target_dt = pd.to_datetime(d)
                    mask = panel.index.normalize() == target_dt.normalize()
                    row = panel.loc[mask] if mask.any() else panel.iloc[-1:]
                else:
                    idx_str = panel.index.astype(str)
                    if d in idx_str.values:
                        row = panel.loc[idx_str == d]
                    else:
                        row = panel.iloc[-1:]

                vals = row.values.flatten()
                cols = row.columns.values
                valid = np.array([c in symbol_set for c in cols])
                row_data[factor_name] = (vals[valid], cols[valid])

            if not row_data:
                ok += 1
                processed_dates.add(d)
                continue

            # ── 跳过已存在的因子列 ──
            needed = _filter_existing_factors(
                list(row_data.keys()), d, fg_name, output_dir,
            )
            if not needed:
                ok += 1
                processed_dates.add(d)
                continue

            # ── 构建 DataFrame 并写入 ──
            sym_sets = [set(row_data[fn][1]) for fn in needed if fn in row_data]
            common_syms = np.array(
                sorted(set.union(*sym_sets)) if sym_sets else []
            )

            data: dict[str, object] = {"date": d, "symbol": common_syms}
            for fn in needed:
                vals, syms = row_data[fn]
                sym_to_val = dict(zip(syms, vals))
                data[fn] = np.array(
                    [sym_to_val.get(s, np.nan) for s in common_syms]
                )
            df = pd.DataFrame(data)

            _write_factors_merge(df, d, fg_name, result, output_dir)
            ok += 1
            processed_dates.add(d)

        except Exception as e:
            fail += 1
            logger.error("  [%s] write failed for %s: %s", fg_name, d, e)
            result.errors.append(f"[Phase 2] {fg_name} {d}: {e}")
            result.dates_failed += 1

        if (i + 1) % _log_interval == 0 or (i + 1) == total:
            logger.debug(
                "  [%s] write progress: %d/%d dates (ok=%d fail=%d)",
                fg_name, i + 1, total, ok, fail,
            )

    return ok, fail
```

### 3.4 改动 C：merge 幂等性保证

`_write_factors_merge` 当前已具备幂等性，但需要确认两个关键点：

#### 3.4.1 列合并逻辑验证

当前 merge 逻辑 (`pipeline.py:1812-1837`)：

```python
if other_cols:
    existing = pd.read_parquet(file_path)
    write_df = existing.merge(df, on=["date", "symbol"], how="outer",
                              suffixes=("", "_new"))
    for col in new_cols:
        new_col = col + "_new"
        if new_col in write_df.columns:
            write_df[col] = write_df[new_col].fillna(write_df[col])
            write_df = write_df.drop(columns=[new_col])
```

**分析**：

- `how="outer"`：确保新旧 symbol 都保留 → ✅
- `fillna` 策略：新值优先，旧值补充 → ✅（对于同一列，如果新旧都有值，用新值填充）
- 但注意：**如果同一列被写入两次（例如重跑），新值会覆盖旧值**。对于幂等场景这是正确行为。

**需额外确保**：在 sub-batch 流式写盘模式下，**不同 sub-batch 的因子名不会重叠**。由于 `compute_factors_batch` 返回的 dict key 是因子名，而因子名在 file group 内唯一，只要 sub_factors 不重叠，`_filter_existing_factors` 就能正确过滤。

#### 3.4.2 type 稳定性

`_write_factors_merge` 中 merge 后的 `date` 和 `symbol` 列类型可能因 `outer merge` 而改变（例如 NaN 导致 float → object）。需要在 merge 后统一类型：

```python
# 建议在 _write_factors_merge 的 merge 分支中添加
if "date" in write_df.columns:
    write_df["date"] = write_df["date"].astype(str)
if "symbol" in write_df.columns:
    write_df["symbol"] = write_df["symbol"].astype(str)
```

### 3.5 改动 D：backfill 特殊处理

**问题**：backfill 模式下 `factor_batch_size = len(fg_factors)`（全量加载），不存在 sub-batch，不需要流式写盘。

**方案**：保持 backfill 模式不变，仍使用 `accumulated` 全量写：

```python
if backfill:
    # backfill 模式：全量计算后一次性写盘
    # 因为 ffill/bfill 需要跨日期的完整面板
    accumulated = {}
    for sub_start in range(0, len(fg_factors), factor_batch_size):
        res = compute_factors_batch(...)
        for name, panel in res.items():
            if panel is not None and not panel.empty:
                res[name] = panel.ffill().bfill()
        accumulated.update(res)
        del res; gc.collect()
    _write_multi_date_slices(accumulated, ...)
else:
    # 正常模式：流式写盘
    for sub_start in range(0, len(fg_factors), factor_batch_size):
        res = compute_factors_batch(...)
        # ffill per panel
        for name, panel in res.items():
            if panel is not None and not panel.empty:
                res[name] = panel.ffill()
        _write_sub_batch_slices(res, ...)
        del res; gc.collect()
```

**说明**：backfill 需要完整的跨日期面板做 `ffill().bfill()`，不能按 sub-batch 写入后释放。这符合当前 `factor_batch_size = len(fg_factors)` 的设计——backfill 就是全量的。

### 3.6 改动 E：原子性保障

当前 `_write_factor_result` 已使用 `.tmp + os.replace` 保证原子写入。但在流式写盘场景下，同一文件可能被多次调用 `_write_factors_merge`，需要确保：

1. **每次 merge 仍是原子操作**：`.tmp + os.replace` → ✅ 已有
2. **文件锁粒度正确**：`_get_write_lock(file_path)` 是 per-file 的 threading.Lock → ✅ 已有
3. **并发写安全**：同 chunk 内同一 fg_name 是串行的（没有线程安全问题）；跨 fg_name 的快组并发写不同文件 → ✅ 无冲突

**唯一需注意**：快组并发时，不同 fg_name 写入同一个日期目录下的不同文件（`factors_financial.parquet` vs `factors_sentiment.parquet`），文件路径不同 → 不冲突。

---

## 4. 数据正确性验证

### 4.1 等价性证明

**目标**：证明"5 批增量 merge"结果 === "1 次全量 merge"结果。

设 sub-batch 1 的因子集为 F₁，sub-batch 2 为 F₂，...，F₅。F₁ ∪ F₂ ∪ ... ∪ F₅ = F（全量因子集），且 Fᵢ ∩ Fⱼ = ∅。

**全量写入**：

```
factors_financial.parquet = merge(
    base_df,  # 空 or 已有数据
    f₁ + f₂ + ... + f₅,  # 全量因子
    on=[date, symbol], how="outer"
)
```

**增量写入**：

```
step 1: file = merge(base_df, f₁, on=[date, symbol], how="outer")
step 2: file = merge(step1,   f₂, on=[date, symbol], how="outer")
step 3: file = merge(step2,   f₃, on=[date, symbol], how="outer")
...
```

由于：
1. 各 Fᵢ 列名不相交（同一 file group 内因子名唯一）
2. `fillna` 策略：新值优先 → 后写的 sub-batch 值不会被之前的空值覆盖
3. `how="outer"` → 所有 symbol 保留

因此：最终文件包含 F₁ ∪ F₂ ∪ ... ∪ F₅ 的所有列，且每列值等价于全量写入的结果。

**等价条件**：
- 因子名不相交：由 `factor_batch_size` 分批保证 → ✅
- 无跨 sub-batch 的列名冲突：同一 fg_name 内因子注册名唯一 → ✅
- merge 顺序不影响最终结果（因为列不相交）→ ✅

### 4.2 测试方案

| 测试 | 方法 | 验证 |
|------|------|------|
| 数值等价性 | 同一日期分别用"攒齐再写"和"流式写"，对比 parquet 输出 | 全量因子列逐 cell 对比 |
| merge 幂等性 | 对已写入文件重复调用 `_write_factors_merge`（相同因子） | 列值不变 |
| 崩溃恢复 | sub-batch 2 后模拟崩溃（删 lock、重跑） | 重跑后最终文件等价于全量写入 |
| backfill 不受影响 | backfill 模式运行，确认走 `accumulated` 路径 | 输出与改动前一致 |
| 并发安全 | 2 个快组并发运行，验证同一日期目录下不同文件的独立性 | 无文件损坏 |
| symbol 对齐 | 验证增量写入后 `common_syms` 等价于全量写入 | 行数一致 |

```python
# 数值等价性测试骨架
def test_streaming_write_equivalence(tmp_path):
    fg_factors = [...]  # financial 组因子
    config = BatchConfig(symbols=SAMPLE_SYMBOLS, start_date="2025-01-01", end_date="2025-01-19")

    # 方法 A: 传统全量写入
    result_a = _phase2_multi_date(config, fg_factors, "financial", dates, ...)
    df_a = pd.read_parquet(tmp_path / "2025" / "2025-01-10" / "factors_financial.parquet")

    # 方法 B: 流式写入
    result_b = _phase2_multi_date_streaming(config, fg_factors, "financial", dates, ...)
    df_b = pd.read_parquet(tmp_path / "2025" / "2025-01-10" / "factors_financial.parquet")

    # 等价性验证
    pd.testing.assert_frame_equal(
        df_a.sort_values(["date", "symbol"]).reset_index(drop=True),
        df_b.sort_values(["date", "symbol"]).reset_index(drop=True),
    )
```

---

## 5. 性能影响分析

### 5.1 内存收益

| 场景 | 改前峰值 | 改后峰值 | 降幅 |
|------|---------|---------|------|
| financial 组 (200 因子, batch=40) | ~800 MB (pandas) | ~160 MB (1 batch) | **-80%** |
| alpha 组 (443 因子, batch=40) | ~1.8 GB | ~160 MB | **-91%** |
| 全流程峰值 | ~2.5-3 GB (w/ SessionDataSource) | ~1.7-2 GB | **~-30%** |

> 注：SessionDataSource (~2 GB) 常驻内存不受影响。收益主要体现在因子 panel 不再堆积。

### 5.2 I/O 成本变化

| 操作 | 改前 | 改后 | 变化 |
|------|------|------|------|
| parquet 写入次数/日期 | 1 | N (sub-batch 数) | 1→5 |
| 总 I/O 量/日期 | ~1.5 MB | ~4.5 MB (累积 merge) | +3× |
| 19 日期总 I/O | ~28 MB | ~85 MB | +3× |
| 写入时间影响 | ~2-3s | ~7-12s | +5-9s |

**在整体 2000+s 的流程中，额外 5-9s 可忽略。**

### 5.3 优化 I/O 的可选进阶方案

如果未来 I/O 放大成为瓶颈，可采用此进阶方案——**延迟 merge 批次**：

```python
# 可选：每 K 批 merge 一次，平衡内存和 I/O
MERGE_INTERVAL = 2  # 每 2 个 sub-batch 合并一次

batch_buffer = {}
batch_count = 0
for sub_start in range(0, len(fg_factors), factor_batch_size):
    res = compute_factors_batch(...)
    post_process(res)
    batch_buffer.update(res)
    del res; gc.collect()
    batch_count += 1

    if batch_count % MERGE_INTERVAL == 0:
        _write_sub_batch_slices(batch_buffer, ...)
        batch_buffer.clear()

# 写剩余
if batch_buffer:
    _write_sub_batch_slices(batch_buffer, ...)
```

这样将写入次数从 N 降为 ⌈N/K⌉，内存峰值只增加 K 批的量。推荐初始实现直接用 K=1（纯流式），根据实测决定是否需要调优。

---

## 6. 风险评估

| 风险 | 影响 | 概率 | 缓解措施 |
|------|------|------|---------|
| I/O 放大导致 SSD 寿命降低 | 低 | 低 | 现代 SSD TBW 充足（600 TBW），85 MB 增量可忽略 |
| merge 累积浮点误差 | 中 | 极低 | 每次只 merge 新增列，fillna 不引入计算误差 |
| `_filter_existing_factors` 并发竞争 | 中 | 低 | 同一 fg_name 内串行写，不同 fg_name 写不同文件 |
| 崩溃后半成品数据误导下游 | 高 | 低 `_filter_existing_factors` 正确跳过已有列 | 下游读取时需检查列完整性 |
| backfill 路径遗漏 | 高 | 低 | 保留 accumulated 路径，backfill 不走流式 |

### 6.1 半成品数据的完整性标记（可选增强）

如果下游对数据完整性敏感（必须确认某日期的全量因子已写入完毕），可增加**完成标记机制**：

```python
# 写入完成后在日期目录下创建标记文件
marker_path = os.path.join(date_dir, f".{fg_name}_complete")
Path(marker_path).touch()
```

下游读取时：

```python
def is_date_complete(date, fg_name, output_dir):
    marker = os.path.join(output_dir, date[:4], date, f".{fg_name}_complete")
    return os.path.exists(marker)
```

**建议**：初期不引入标记机制，通过 `_filter_existing_factors` 的幂等性保证数据最终一致。如果下游确实需要强一致性保证，再增加标记。

---

## 7. 实施计划

### 7.1 改动范围

| 文件 | 改动 | 行数估算 |
|------|------|---------|
| `pipeline.py` | 新增 `_write_sub_batch_slices`，修改 `_phase2_multi_date` 循环逻辑 | ~80 行 |
| `pipeline.py` | `_write_factors_merge` 增加 merge 后类型加固 | ~5 行 |
| `test_factor_batch.py` | 新增流式写盘等价性测试 | ~50 行 |

### 7.2 实施步骤

```
Step 1: 实现 _write_sub_batch_slices (复用 _write_multi_date_slices 核心逻辑)
  → verify: 单元测试通过

Step 2: 修改 _phase2_multi_date 循环（backfill 走旧路径，正常走流式）
  → verify: 全量运行，对比输出与改前一致

Step 3: _write_factors_merge 增加 merge 后类型加固
  → verify: 类型测试 (date=str, symbol=str, factor=float64)

Step 4: 集成测试
  → verify: 完整 pipeline 运行，内存峰值下降 80%+
  → verify: 崩溃恢复：模拟 mid-batch 崩溃，重跑数据完整

Step 5: 性能基准测试
  → verify: I/O 增量 < 全流程 1%
  → verify: 端到端运行时间无显著退化
```

### 7.3 回退方案

如果流式写盘在生产环境中出现问题（I/O 放大不可接受 / merge 结果不一致），可通过配置回退：

```python
# BatchConfig 新增
streaming_write: bool = True  # False 则回退到 accumulated 全量写

# _phase2_multi_date 中
if config.streaming_write:
    # 流式写盘路径
    for sub_start in range(0, len(fg_factors), factor_batch_size):
        res = compute_factors_batch(...)
        _write_sub_batch_slices(res, ...)
        del res; gc.collect()
else:
    # 传统 accumulated 路径
    accumulated = {}
    for sub_start in range(0, len(fg_factors), factor_batch_size):
        res = compute_factors_batch(...)
        accumulated.update(res)
        del res; gc.collect()
    _write_multi_date_slices(accumulated, ...)
```

---

## 8. 与已有优化方案的关系

| 已有方案 | 关系 |
|----------|------|
| `pipeline-perf-optimization-plan.md` §3.2 backfill 分批 | 本方案将 backfill 分批独立实现，与流式写盘正交 |
| §2.1 `normalize_output` 去冗余 copy | 正交。流式写盘仍会调用 normalize，该优化同样适用 |
| §2.2 `_extract_date_from_panels` concat 替代 merge | 部分重叠。`_write_sub_batch_slices` 的日期切片逻辑与 §2.2 的优化方向一致 |
| §3.1 文件组并发 | **依赖本方案**。流式写盘降低单组峰值 → 并发安全性提高 |
| §9.1 内存风险评估 | 本方案直接解决 §9.1 指出的核心问题 |

**推荐实施顺序**：

```
1. 本方案（流式写盘）→ 降低单组内存峰值 80%
2. §3.2 backfill 分批 → backfill 模式也能受益
3. §3.1 文件组并发 → 前两步完成后内存安全有保障
```

---

## 附录 A：内存占用详细计算

### financial 组 (252 因子)

| 阶段 | 改前 | 改后 |
|------|------|------|
| SessionDataSource | ~2 GB | ~2 GB |
| sub-batch compute (40 因子) | N/A (全量加载) | ~160 MB |
| accumulated (改前) | ~800 MB (200 有效因子 × 4 MB/因子) | 0 (已释放) |
| **峰值** | **~2.8 GB** | **~2.16 GB** |
| **增幅** | — | **-23%** |

> 注：SessionDataSource 占大头，流式写盘主要释放 panel 堆积。

### 如果移除 SessionDataSource 常驻缓存（更长期的优化）

| 阶段 | 改前 | 改后 |
|------|------|------|
| sub-batch compute | ~2 GB (SessionDataSource) + 800 MB (accumulated) | ~2 GB + 160 MB |
| **峰值** | **~2.8 GB** | **~2.16 GB** |
| 若 SessionDataSource 可按需释放 | ~2.8 GB | **~160 MB** |

> 远期优化方向：SessionDataSource 按需加载 + 流式写盘 = 峰值从 2.8 GB 降至 160 MB。

## 附录 B：`_write_multi_date_slices` vs `_write_sub_batch_slices` 对比

| 维度 | `_write_multi_date_slices` | `_write_sub_batch_slices` |
|------|---------------------------|--------------------------|
| 输入 | 全量 accumulated dict | 单批 res dict |
| 每日期写入频率 | 1 次 | N 次 (sub-batch 数) |
| merge 方式 | 新文件全量写入 | 增量 merge (无已有列时直接写) |
| 幂等性 | 不适用（一次写全） | 多次调用结果等价 |
| 调用方 | `_phase2_multi_date` (backfill) | `_phase2_multi_date` (正常模式) |