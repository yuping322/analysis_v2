# 财务因子管道修复报告

## 问题诊断

### 根因：`_financial_frame_with_pub` 函数 fall-through bug

在 `analysis_v2/factors/_data_loaders.py` 中，当 `pub_date` 列存在于财务表（financial_income/balance/cashflow）中但**全部为 NaT**时，代码注释说"fall through to report_date path"，但实际执行了 `return out`。

```python
if "pub_date" in df.columns:
    out = df.copy()
    pub = pd.to_datetime(out["pub_date"], errors="coerce")
    if pub.notna().any():
        out["pub_date"] = pub
        return out
    # pub_date all NaT, fall through to report_date path
    return out  # ← BUG! 应该 fall through 而非 return
```

### 影响范围

下游 `_merge_financial_tables` 用 `pd.to_datetime(framed["pub_date"])` 作为 index：
- pub_date 全 NaT → index 全 NaT
- `pd.DataFrame(all_parts).sort_index()` 产生全 NaN DataFrame
- `load_financial_columns` 返回全 NaN 数组

**最终：204/258 财务因子列 100% NaN**

### 上游：`session_cache._batch_load_financial_table` 错误拒绝财务表

`SessionDataSource` 同时有 `flat_file=False` 检查阻止了财务表的批量加载。修复已生效。

## 修复内容

### Fix 1: `session_cache.py` (2 处变化)
- 移除 `flat_file=True` 检查，允许 partition-based 财务表通过
- 当请求的 symbol 不在 `self._symbols` 中时仍然加入加载列表

### Fix 2: `_data_loaders.py` (1 处变化)
- `pub_date` 全 NaT 时不再 `return out`，改用 `df = out.drop(columns=["pub_date"])` 并 fall through 到 `report_date` 路径

## 验证结果

### 底层数据可用性
| 表 | 行数 | 状态 |
|---|---|---|
| financial_income | 322,261 | ✅ |
| financial_balance | 381,167 | ✅ |
| financial_cashflow | 403,714 | ✅ |

### `load_financial_columns` 输出 (6只股票, 2年)
| 指标 | 修复前 | 修复后 |
|---|---|---|
| 返回 keys | 0 | 123 |
| 非空 keys | 0 | 63 |
| `income_operating_revenue` | 0% | 100% |
| `income_net_profit` | 0% | 100% |
| `income_eps` | 0% | 100% |
| `total_assets` | 0% | 50% |
| `total_liabilities` | 0% | 50% |
| `cf_operating_cash_flow` | 0% | 66% |
| `_report_month` | 0% | 100% |

### 现存缓存财务因子
| 文件 | 列数 | 全NaN列 | 状态 |
|---|---|---|---|
| factors_financial.parquet (2026-07-15) | 258 | 204 (79%) | ⚠️ 旧缓存待更新 |
| factors_financial.parquet (2026-06-15) | 258 | 198 (77%) | ⚠️ 旧缓存待更新 |

## 下一步

### P0: 重新计算财务因子
```bash
uv run python -m analysis_v2.factor_batch --categories financial,quality,growth --mode full
```

### P1: 合并 consolidated_v3
```bash
uv run python -m analysis_v2.factor_batch.consolidation.merge
```

### P2: cond_ic 覆盖财务因子
- 重新跑 cond_ic 覆盖 financial/quality/growth 类因子
- 扩展到 290 → 500+ 因子
