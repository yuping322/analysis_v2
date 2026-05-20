# 接口契约问题详细报告

## 高严重程度问题 (19项)

### 1. BatchConfig 输入验证缺失

**文件**: `factor_batch/types.py:26-53`

**问题**: `start_date`、`end_date` 仅标注类型为 `str`，无格式验证；`adjust` 参数无枚举约束。

```python
@dataclass
class BatchConfig:
    start_date: str | None = None  # 无格式验证
    end_date: str | None = None    # 无格式验证
    adjust: str = DEFAULT_ADJUST    # 无枚举约束
    mode: str = DEFAULT_MODE        # 无枚举约束
```

---

### 2. _merge_results KeyError 风险

**文件**: `factor_batch/_pipeline_core.py:1105-1154`

**问题**: 当 `frames` 为空时返回仅含 `date`/`symbol` 的 DataFrame，但可能接收到 `symbols=None` 导致 KeyError。

```python
return pd.DataFrame({"date": [date] * len(symbols), "symbol": symbols})
# 如果 symbols=None，len(symbols) 会抛出 TypeError
```

---

### 3. _feed_ohlcv_to_session 副作用未文档化

**文件**: `factor_batch/_pipeline_core.py:556-571`

**问题**: 修改了全局 `SessionDataSource` 缓存状态，但函数签名未注明会产生副作用。

---

### 4. compute 抽象方法返回 None

**文件**: `factors/base.py:148-167`

**问题**: `abstractmethod` 声明返回 `pd.Series | pd.DataFrame`，但子类实现可能返回 `None`，调用方未做防御性检查。

---

### 5. compute_batch 返回值类型不一致

**文件**: `factors/base.py:169-433`

**问题**:
- `is_multi_col` 为 `True` 时返回 DataFrame，否则返回 DataFrame（相同）
- 空结果时返回 `pd.DataFrame()`
- `tolerant` 模式下部分 symbol 计算失败仍返回 DataFrame（带 NaN）

---

### 6. BatchCollector.build 副作用

**文件**: `factor_batch/batch_vector_engine.py:1127-1130`

**问题**: `build()` 方法会调用 `reset_index(drop=True)` 修改数据，调用方可能未预期索引重置。

---

### 7. DataCubeRegistry 并发不安全

**文件**: `factor_batch/data_cube.py:630-655`

**问题**: 无锁的类变量修改，并发调用 `register` + `get` 可能导致竞态条件。

---

### 8. _submit_isolated result 参数问题

**文件**: `factor_batch/_pipeline_core.py:1041-1043`

**问题**: `result=None` 作为参数传递，但内部 `_write_factors(result=None, ...)` 可能导致 result 对象状态不一致。

---

### 9. DataContext 输入验证缺失

**文件**: `factors/context.py:21-26`

**问题**: `data` 参数类型声明为 `dict[str, np.ndarray]`，但实际可能传入其他类型；`group_labels` 未验证是否为 numpy 数组。

---

### 10. _coerce_panel_columns MultiIndex 验证不足

**文件**: `factors/batch_compute.py:88-108`

**问题**: 对 MultiIndex 的检查仅验证了 `index.nlevels >= 2`，未验证 level 名称是否为 `date`/`symbol`。

---

### 11. pipeline._compute_factors None 检查缺失

**文件**: `factors/pipeline.py:159-166`

**问题**: 循环中 `factor.compute_batch()` 可能返回 `None`，但代码未做检查直接放入 results 字典。

---

### 12. evaluate_panel_expression 返回值不一致

**文件**: `factors/expression/evaluator.py:339-381`

**问题**: 失败时返回 `pd.Series(np.nan, index=panel.index)`，成功时返回类型可能是 Series 或 DataFrame（经 `stack()` 转换）。

---

### 13. IndicatorFactor.compute 返回值不一致

**文件**: `factors/factory.py:95-152`

**问题**: 根据 `result` 类型（Series/DataFrame/tuple/dict）返回不同类型，调用方需做类型判断。

---

### 14. run 方法返回值不一致

**文件**: `factors/api/query.py:189-230`

**问题**: 成功时返回 `FactorResult` 对象，但 `pipeline.run()` 可能返回包含 `None` 值的字典。

---

### 15. FactorPipeline.run 副作用

**文件**: `factors/pipeline.py:79-114`

**问题**: 调用 `self._compute_factors` 和 `self._apply_postprocess` 可能修改传入的 `results` 字典，违反纯函数原则。

---

### 16. _process_batch 子进程异常静默

**文件**: `factors/base.py:76-101`

**问题**: 多进程函数未测试数据源为 None 的情况，异常静默返回空dict。

---

### 17. _load_batch_ohlcv_frame 无单元测试

**文件**: `factors/base.py:547-609`

**问题**: 复杂的 DataFrame 重建逻辑无单元测试。

---

### 18. _fetch_inputs_single 函数过长

**文件**: `factors/base.py:835-1092`

**问题**: 约258行，未测试各种数据源组合异常的场景。

---

### 19. ExpressionFactor._compile_expression AST 验证

**文件**: `factors/base.py:1113-1234`

**问题**: 未测试所有被禁用的节点类型。

---

## 中严重程度问题 (29项)

### 输入验证缺失

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/types.py:43` | adjust 参数无枚举约束 |
| `factor_batch/types.py:47` | computation_mode 无枚举约束 |
| `factor_batch/types.py:52` | ohlcv_source 无运行时校验 |
| `factor_batch/_pipeline_helpers.py:33-50` | symbols 仅检查非空，未验证格式 |
| `factor_batch/panel_store.py:39-66` | symbols 未验证是否非空 |
| `factor_batch/panel_store.py:152-155` | date 参数未验证格式 |
| `factors/batch_compute.py:159-180` | windows 和 window 参数互斥未警告 |
| `factors/batch_compute.py:430-446` | short_window 和 long_window 未验证正数 |

### 返回值类型不一致

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/_pipeline_core.py:117-120` | needs_recompute 返回 list 但调用方可能期望 set |
| `factor_batch/_pipeline_helpers.py:198-217` | filter_existing_factors 异常时返回原始输入 |
| `factor_batch/data_cube.py:80-96` | _standardize_daily_frame 多分支返回不同类型 |
| `factors/batch_compute.py:220-249` | compute_macd 空数据时返回的 DataFrame 列不完整 |
| `factors/context.py:58-91` | from_df 空数据时返回包含 NaN 的数组 |

### 副作用未文档化

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/pipeline.py:114-120` | result.dates_renamed 属性未定义 |
| `factor_batch/_pipeline_helpers.py:50` | config.symbols[:] = valid 直接修改输入参数 |
| `factor_batch/batch_engine.py:149-172` | 内部写入 result[col] 无返回值 |
| `factor_batch/batch_engine.py:1188-1208` | 直接修改 collector._data 内部状态 |
| `factors/context.py:37-43` | __getattr__ KeyError 被静默转换为 AttributeError |
| `factors/expression/evaluator.py:74-152` | 向 df.columns 迭代并注入到 context |

### 参数组合未检查

| 文件:行号 | 问题 |
|-----------|------|
| `factor_batch/batch_vector_engine.py:134-142` | only_columns 为空时未提前返回 |
| `factor_batch/_pipeline_core.py:526-556` | _feed_ohlcv_to_session 无效 ds 类型未处理 |
| `factor_batch/_pipeline_core.py:624-663` | _load_ohlcv_panel 空 panel 未提前返回 |
| `factor_batch/pipeline.py:46-57` | run 函数无早期验证 |
| `factors/factory.py:129-136` | target_count 未验证正数 |

---

## 统计汇总

| 问题类型 | 高 | 中 | 低 |
|----------|---|---|---|
| 输入验证缺失 | 6 | 5 | 1 |
| 返回值类型不一致 | 5 | 8 | 1 |
| 副作用未文档化 | 3 | 6 | 1 |
| 参数组合未检查 | 2 | 5 | 1 |
| API 不稳定 | 0 | 3 | 0 |
| 回调约定不明确 | 2 | 1 | 0 |
| 状态机转换错误 | 1 | 1 | 0 |
| **总计** | **19** | **29** | **4** |
