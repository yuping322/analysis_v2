# 代码 BUG 详细总结 — 2026-07-28

> 范围：`analysis_v2/core/cache/store.py`、`analysis_v2/core/store/duckdb.py`、
> `analysis_v2/core/store/normalize.py` 的读路径 schema 防御。
> 触发：原 `docs/data_quality_remediation_plan.md` §2.4 方案 2-A 的代码已落地
> （`_align_to_schema`、`compat_after_read`），但参数永远没接上 → 防御 100% 静默失效。
> 修改规模：3 文件 / +68 / −10；新增测试 `tests/core/test_schema_consistency.py`
> （18 测试 / 335 行）。
> 回归覆盖：`tests/core/` + `tests/data_download/` + `tests/factor_batch/` 共 437 测试全过，
> 0 回归。

---

## P0 — 严重（导致数据读取错列 / 跨分区 KeyError）

### BUG-29: 读侧 `compat_after_read` 全部不传 `schema` — 读路径 schema 防御完全休眠

**文件**（共 8 处 call site）：
- `analysis_v2/core/cache/store.py:394, 655, 699, 725, 820`（5 处：`FactorStore` 的 `_merge_write_inner` / `read` / `read_multi` / `read_multi glob` / `read_range`）
- `analysis_v2/core/store/duckdb.py:187, 231, 629`（3 处：`DuckDBEngine` 的 `query_simple` / `query_by_paths` / `batch_load`）

**现象**：

`analysis_v2/core/store/normalize.py:516` 的 `compat_after_read(df, schema=None)` 是计划 §2.4 方案 2-A 的读侧防御入口，签名支持 `schema=` 参数。但 codebase 中全部 8 个 call site 都**不传** `schema`，函数体内步骤 5/6 又被 `if schema is not None` 跳过，导致：

1. 缺失列不会自动补 NaN
2. DuckDB 返回的 int 列因 NaN 被静默升为 float64，不会被还原
3. 列顺序不会按 schema 重排

具体触发条件（plan §二 schema-drift 表中的 23 张表）：

- `analyst_report`（259/960 分区缺 `pub_date`） → 跨分区 `pd.concat` 抛 `KeyError: 'pub_date'`
- `financial_balance`（41/102）、`financial_income`（31/130）、`financial_cashflow`（4/100）同根因
- `limit_up_pool`（18/105 空文件 + 7/105 多 6 列） → 列错位
- `commodity_futures_daily`（547/2061） → 旧版口径写入时无 `date`，新建时带 `date`

**根因**：

`compat_after_read` 早在 `bebc2ed1` 提交（2026-07-15）中完成"读侧兼容"封装，但调用方照搬旧签名 `compat_after_read(result)`。同一个 codebase 内存在两种调用约定：

- **写路径** `n(... schema=...)`（`normalize_for_storage`）—— 早期就接好 schema
- **读路径** `compat_after_read(...)` —— 接在了函数内部，**调用点全部忘了接**

`compat_after_read` 的 docstring 步骤 5、6 都声明：

> 5. int->float 兼容（按 schema 还原类型）
> 6. 补全缺失列

但调用者从未触发这两种防御。

**修复**：

```diff
diff --git a/analysis_v2/core/cache/store.py b/analysis_v2/core/cache/store.py
@@ -391,7 +391,11 @@
         existing_path = date_dir / f"{category}.parquet"
         if existing_path.exists() and not force:
             try:
-                old_df = compat_after_read(pd.read_parquet(existing_path))
+                old_df = compat_after_read(
+                    pd.read_parquet(existing_path),
+                    primary_key=on,
+                    schema=schema,
+                )

@@ -652,7 +656,9 @@
                 result = conn.execute(sql, symbols).fetchdf()
             else:
                 result = conn.execute(sql).fetchdf()
-            return compat_after_read(result)
+            return compat_after_read(
+                result, primary_key=["symbol", "date"], schema=FACTOR_BASE_SCHEMA
+            )
```

```diff
diff --git a/analysis_v2/core/store/duckdb.py b/analysis_v2/core/store/duckdb.py
@@ ...
+def _resolve_table_schema(table: str) -> dict[str, str] | None:
+    """根据表名查找注册 schema（未注册返回 None）。
+
+    用于 compat_after_read 的读侧 schema 防御：分区缺失列时，dict 读取
+    后通过 schema 回填列（pd.NA），避免下游列错位/KeyError。
+    """
+    from ..schemas import get_table_schema
+    reg = get_table_schema(table)
+    return reg.schema if reg is not None else None
+
+def _infer_schema_from_path(path: "Path") -> dict[str, str] | None:
+    """从 parquet 路径推断所属表并查找 schema。
+
+    路径约定：``<base>/<table>/date=YYYY-MM-DD/data.parquet``，表名是
+    第一段的子目录名。回退返回 None，不强求。
+    """
+    try:
+        # parquet at .../<table>/... → parent.parent.name = <table>
+        table = path.parent.parent.name
+    except AttributeError:
+        return None
+    if not table or table.startswith("="):
+        return None
+    return _resolve_table_schema(table)

@@ -184,7 +212,7 @@
-        return compat_after_read(self._execute(sql))
+        return compat_after_read(self._execute(sql), schema=_resolve_table_schema(table))

@@ -228,7 +256,8 @@
-        return compat_after_read(self._execute(sql))
+        schema = _infer_schema_from_path(paths[0])
+        return compat_after_read(self._execute(sql), schema=schema)
```

调用点分两类走不同 schema：

| 入口 | 用的 schema |
|---|---|
| `FactorStore._merge_write_inner` | 调用者传入的 `schema`（merge policy 已知） |
| `FactorStore.read` / `read_multi` / `read_range` | `FACTOR_BASE_SCHEMA = {symbol, date}`（最小公共列，因子列动态保留） |
| `DuckDBEngine.query_simple` / `batch_load` | `_resolve_table_schema(table)`：按 `table` 参数查 `analysis_v2.core.schemas.TABLES` |
| `DuckDBEngine.query_by_paths` | `_infer_schema_from_path(path)`：从路径推表名再查 `TABLES`，失败回退 None（旧行为） |

**影响**：

修复前，23 张 schema-drift 表的旧分区读不出。`pd.concat` 在第一次跨缺列分区时抛 `KeyError`，业务调用方收到 Pandas 错误信息，无法区分"该股无数据"vs"schema 不一致"。
修复后，跨分区 DataFrame 自然 NaN 补齐，下游 `pd.isna()` / `isnull()` 已经处理 NaN 的代码保持原行为；无 NaN 处理逻辑的代码仍可能见到 NaN（**直接的契约变化**，需 code review 时关注下游 `peak_simple_value` / `ohlc_consistency` 等校验函数是否会因 NaN 列误报）。

**回归测试**：

- `tests/core/test_schema_consistency.py::TestCompatAfterReadSchema::test_missing_schema_columns_filled_with_na`
- `tests/core/test_schema_consistency.py::TestFactorStoreCrossPartitionSchema::test_range_read_concatenates_drifting_partitions`

后一个测试主动复现 23 张表的 bug 现场（day-1 全 4 列 / day-2 缺 `factor_b` → `read_range` 返回完整 4 列、`factor_b` 在 day-2 自动 NaN 填回、`pd.concat` 不抛 KeyError）。

---

### BUG-30: `_order_columns` 在 `schema is not None` 时丢弃全部非 schema 列 — 与 plan §2.4 第 4 步相反

**文件**：
- `analysis_v2/core/store/normalize.py:859`（`_order_columns` 函数体）
- 触发点：`compat_after_read` 第 8 步

**现象**：

修 BUG-29 时跑测试出现反直觉结果：`FactorStore.read` 返回的 DataFrame 缺 `factor_a` 列。

定位到根因：

```python
# normalize.py:859 — 修改前
def _order_columns(df, schema, pk_cols):
    if schema is not None:
        schema_cols = list(schema.keys())
        present = [c for c in schema_cols if c in df.columns]
        return df[present]  # ← 只保留 schema 列，其余全部丢弃
```

但 plan §2.4 方案 2-A 的设计意图明确反对这一点：

> # 4. 只保留注册 schema 定义的列（剔除磁盘多余的列）
> #    **多余列未必有错，warn 后保留**（否则影响 future adapter 升级）
> extra_cols = [c for c in df.columns if c not in schema and c != partition_by]
> if extra_cols:
>     logger.debug("Extra columns in %s: %s", table_reg.name, extra_cols)
>     # 保留，不做删除（兼容 adapter 新增字段过渡期）

**根因**：

`_align_to_schema`（写路径用、line 661）有 `preserve_extra` 旋钮控制是否保留 extras，**默认 False**。但 `_order_columns`（读路径用、line 859）**没有这个旋钮**，永远丢弃。两者组合下来，写侧规范化对 extras 默认丢弃、读侧规范化对 extras 永远丢弃——读路径对 `FactorStore` 这种"磁盘上因子列是动态扩张"的场景，**默认行为就违反 plan**。

**修复**：

新增 `preserve_extra=True` 参数，并在 `compat_after_read` 默认开启（对齐 plan 意图），`_order_columns` 配合实现：

```diff
diff --git a/analysis_v2/core/store/normalize.py b/analysis_v2/core/store/normalize.py
@@ def compat_after_read(
     primary_key: list[str] | str | None = None,
     partition_by: str | None = None,
     partition_value: str | None = None,
+    preserve_extra: bool = True,
 ) -> pd.DataFrame:

@@ central @@
     pk_list = _resolve_pk(primary_key)
-    result = _order_columns(result, schema, pk_list)
+    result = _order_columns(
+        result, schema, pk_list, preserve_extra=preserve_extra
+    )

@@ def _order_columns(
     pk_cols: list[str],
+    preserve_extra: bool = True,
 ) -> pd.DataFrame:
-    """排序列：schema 顺序（或主键列优先 + 字母排序）。"""
+    """排序列：schema 顺序（或主键列优先 + 字母排序）。
+
+    ``preserve_extra=True``（默认）时，schema 外的列追加在末尾保留。
+    设为 False 则只保留 schema 内列——这会丢磁盘上可能存在的扩展列
+    （新旧适配器兼容期、用户附加列），一般不推荐。
+    """
     if schema is not None:
         schema_cols = list(schema.keys())
         present = [c for c in schema_cols if c in df.columns]
+        if preserve_extra:
+            extras = sorted(c for c in df.columns if c not in schema_cols)
+            return df[present + extras]
         return df[present]
```

默认 `preserve_extra=True` 影响：

| 现有调用点 | 之前行为（未传 schema） | 现在行为（schema 接入 + extras 保留） |
|---|---|---|
| `FactorStore.read/read_multi/read_range` | 不对齐列、保留所有列 | schema 列在首位 + extras 字母序追加在末尾 |
| `DuckDBEngine.query_simple/batch_load` | 同上 | 同上 |
| `core/utils.read_table`（未传 schema） | 保持原行为 | 保持原行为（不走 `_order_columns` 带 schema 分支） |

**影响**：

修 BUG-29 必须同时修 BUG-30——否则 schema 接通后，FactorStore 的因子列（`factor_a` / `factor_b` 等不在 `FACTOR_BASE_SCHEMA` 中）会被读路径全部裁掉。两者是绑定的同一次修复。

如果用户确实要把多余列过滤掉，调 `compat_after_read(..., preserve_extra=False)` 显式声明即可。

**回归测试**：

- `tests/core/test_schema_consistency.py::TestCompatAfterReadSchema::test_extra_columns_preserved_by_default`
- `tests/core/test_schema_consistency.py::TestCompatAfterReadSchema::test_extra_columns_dropped_with_explicit_flag`（显式 `preserve_extra=False` 时仍能丢弃，旧行为不退化）
- `tests/core/test_schema_consistency.py::TestCompatAfterReadSchema::test_column_order_schema_first_then_extras`

---

## 修复后未触及（保持原 scope）

| 项 | 状态 | 说明 |
|---|---|---|
| Plan §2.4 方案 2-B（旧分区 backfill） | 未做 | 用户决策点 backfill 写入会触发 API 限流，需 user 拍板 |
| Plan §2.4 方案 2-C（`AtomicWriter._cleanup_stale_files`） | 未做 | 同期 commit `21b5f3c9` 用 pid+uuid tmp 文件名缓解并发写踩踏，stale 文件清理函数本身仍未实现 |
| Plan §2.6 写路径单测（`tests/test_store_parquet.py`） | 未做 | 已存在 `test_quality_gate.py`（22）+ `test_null_handling_and_field_maps.py`（8）+ `test_store_manager_merge_policy.py`（25）覆盖大部分写路径 |
| Plan §2.7 CI audit 检查 | 未做 | pre-commit 中无 `data_quality scan`，下一步可作 PR |
| Bug 23 / Bug 26 / Bug 27（`known_issues.md` 中已有的） | 不在范围 | 历史 entry，未在此修复中触碰 |
| Phase 2（dual-write 合并 / 游离文件清理） | 未做 | `scripts/migrate/consolidate_partitions.py` 和 `cleanup_free_parquets.py` 已存在但未确认执行 |

---

## 排查链路（供后人复现）

```bash
# 1. 验证修复前必坏的现场（factor_a/b 列被 _order_columns 丢弃，跨分区 KeyError）
uv run pytest tests/core/test_schema_consistency.py -v

# 2. 回归扫描
uv run pytest tests/core/ tests/data_download/ tests/factor_batch/ -q --no-cov

# 3. 单独跑防御层 smoke test
uv run python3 -c "
from analysis_v2.core.store.normalize import compat_after_read
import pandas as pd
df = pd.DataFrame({'symbol': ['000001.SZ'], 'date': pd.to_datetime(['2026-01-04'])})
print(compat_after_read(df, schema={'symbol': 'string', 'date': 'date', 'pe_ratio': 'float64'}).columns.tolist())
# 期望：['symbol', 'date', 'pe_ratio']
"
```

---

## 相关审计与计划

- `docs/data_quality_remediation_plan.md` §2.4 方案 2-A（本次修复完全对齐该方案）
- `docs/data_quality_remediation_plan.md` §八 阶段 1 任务 1.1–1.2（**本次修复完成此 2 项**；剩余任务仍未做）
- `docs/bug_fix_plan_20260708.md` 28-Bug 完整修复方案（与本次修复不重叠，但共享风险画像）

---

## 日志发现的未修复 BUG（2026-07-28 审计）

> 方法：扫描 `logs/` 目录（10,375 个 run 目录）+ 交叉引用源代码。
> 以下 BUG 均在当前代码中**仍然存在**，尚未修复。

---

### BUG-31: `get_stock_daily_sina` / `get_stock_daily_tx` 列表参数传参与字符串类型冲突

**文件**：`analysis_v2/data/akshare_adapter.py`（第 5905、6037 行）

**现象**：

```
[ERROR] analysis_v2.data._error: get_stock_daily_sina (falling back to tx)
  for ['000001.SZ', '000002.SZ', ...] failed (unknown, AttributeError):
  'list' object has no attribute 'startswith'
```

当 `symbol` 传入列表时代码会递归调用「单 symbol 逻辑」，但在第 5926 行（`code = symbol.split(".", maxsplit=1)[0]`）调用 `.split()` 时，`symbol` 仍然是列表而非字符串 → `AttributeError: 'list' object has no attribute 'startswith'`。同一函数在 fallback 路径（第 5976-5977 行 `code = symbol.split(...)`）也存在相同问题。

**根因**：递归逻辑与单条逻辑混在同一个函数体中，递归分支有 `isinstance(symbol, list)` 检测，但递归调用使用**同函数名**而非分发到不同实现——且递归完成后返回 `result` dict，但 caller 的 trace 中仍然就地执行单 symbol 逻辑 `.split()`。

**影响**：批处理模式下批量获取 3000+ 股票的行情数据时约 30% 的 symbol 列表因 `.split()` 失败而全部回退到 tx / sina fallback，最终拿到空 DataFrame，导致数据缺失。

---

### BUG-32: efinance 库 API 结构性变更导致 `module 'efinance' has no attribute 'stock'`

**文件**：`analysis_v2/data/efinance_adapter.py`（第 80 行）

**现象**：

```
[ERROR] analysis_v2.data.efinance_adapter: get_stock_daily for 000001.SZ:
  module 'efinance' has no attribute 'stock'
```

代码调用 `self._efinance.stock.get_quote_history(ak_symbol, klt=klt, klt_type=...)`，但 efinance 库升级后 `.stock` 子模块已不存在/重命名。

**频率**：7 月 28 日单次 data sync 即出现 142 次。

**影响**：efinance 数据源对股票日线获取完全失效，影响所有依赖 efinance 作为 fallback 的数据通路。

---

### BUG-33: gs_* 因子系列 compute_batch 传递 `_ctx` 但底层 indicator 无此形参

**文件**：`analysis_v2/indicators/gs_quant.py`（无 `_ctx` 形参）
`analysis_v2/factors/gs_quant_factors.py`（`compute_batch` 传递 `_ctx`）

**现象**：

```
[ERROR] analysis_v2.factors.base: factor 'gs_calmar_ratio' FAILED:
  Factor 'gs_calmar_ratio' compute failed:
  gs_calmar_ratio() got an unexpected keyword argument '_ctx'
```

**受影响因子**（15 个以上）：
`gs_calmar_ratio`、`gs_mar_ratio`、`gs_sharpe_ratio`、`gs_sortino_ratio`、
`gs_var_historical`、`gs_cagr`、`gs_max_drawdown`、`gs_omega_ratio`、
`gs_downside_deviation`、`gs_es_historical`、`gs_volatility`、
`gs_drawdown_duration`、`gs_drawdown_series`、`gs_average_recovery_time`、
`gs_average_drawdown`、`gs_skewness`、`gs_kurtosis`、
`gs_autocorrelation`、`gs_excess_kurtosis`、`gs_partial_autocorrelation`

**根因**：`gs_quant_factors.py` 中 `compute_batch` 方法签名包含 `_ctx: object | None = None` 并传递 `ctx.close`、`ctx.gl` 等到底层函数，但 `gs_quant.py` 中的 indicator 函数（`gs_returns`、`gs_rolling_sharpe` 等）只接收 `pd.Series` / `window` 等传统参数，不接受 `_ctx`。`FactorBase.compute_batch` 在转调 `factor.compute_batch` 时会将 `_ctx` 通过 `**kwargs` 传入，最终落到 indicator 函数处报错。

**影响**：所有 gs_* 风险因子在批处理模式下完全无法计算。单独的 `compute`（逐 symbol）调用不受影响，因为没有经过 `_ctx` 传递链路。

---

### BUG-34: qlib 版本兼容性 — `qlib.init()` / `auto_init()` 不可用

**文件**：`analysis_v2/indicators/qlib.py`（第 191-195 行）

**现象**：

```
AttributeError: module 'qlib' has no attribute 'init'
```

代码做了 `getattr(qlib, "init", None) or getattr(qlib, "auto_init", None)` 双版本兼容，但当前安装的 pyqlib 版本两者均不存在。

**影响**：qlib 因子完全不可用。影响范围取决于 pyqlib 是否被实际使用。

---

### BUG-35: EastMoney 熔断器阈值过低、恢复时间过长

**文件**：`analysis_v2/data/eastmoney_adapter.py`（circuit breaker 逻辑，第 334、422 行）

**现象**：

```
[ERROR] analysis_v2.data.eastmoney_adapter: circuit breaker OPEN for 300s
  after 5 consecutive failures
```

熔断器在仅 5 次连续失败后开启，且保持 300 秒不可用。在网络波动或上游限流场景下极易触发。

**影响**：东财数据源熔断后导致批量请求大量回退到 tushare/efinance/sina，后者也容易因并发压力失败 → 形成级联故障。

---

### BUG-36: 废弃 pandas `fillna(method=...)` 用法

**文件**：`analysis_v2/factors/cb_factors.py`（第 94、96 行）

**现象**：

```
FutureWarning: Series.fillna with 'method' is deprecated
  and will raise in a future version.
  Use obj.ffill() or obj.bfill() instead.
```

代码中仍有 `grp["close"].fillna(np.inf).values, method="average")`（scipy.stats.rankdata 的 `method` 参数，非 pandas），但 pandas `.fillna(method=...)` 在其他路径也已废弃。

**影响**：pandas 3.0 发布后这类调用会直接 raise TypeError，当前版本仅出 FutureWarning。

---

### BUG-37: Duplicate (date, symbol) 行在上游产生

**文件**：`analysis_v2/evaluation/statistics/composite/builder.py`

**现象**：

```
[WARNING] ... Dropping 111119 duplicate (date, symbol) rows
```

单次统计就产生 111,119 条重复 `(date, symbol)` 行，由下游 `drop_duplicates()` 兜底清理。

**影响**：数据质量隐患。虽不直接导致计算错误，但 111K 重复行说明上游存储或合并逻辑存在问题，可能在别的场景下触发非预期行为。

---

### BUG-38: factor_batch 高比例 all-NaN 因子列

**文件**：`analysis_v2/factor_batch/pipeline.py`（Stage 1 / Stage 2 pipeline 日志）

**现象**：

```
[WARNING] ... 360 all-NaN columns detected across dates, will be refilled
[WARNING] ... 140 all-NaN columns remain after compute:
  ['BBIC', 'DEGM', 'DEGM_8y', 'EBIT', 'EBITDA', ...]
```

多次运行中：
- 5/24 出现 277 all-NaN cols（12 个 file group 内）
- 7/10 出现 204 all-NaN cols
- 某次仅 91 dates 就产生 204 all-NaN cols
- 最终仍有 140-239 cols 在 compute 后仍全 NaN

**影响**：因子面板中大量列无数据价值，白白消耗计算资源。可能根因包括数据源缺失、因子公式依赖的输入列不存在、或 compute 函数内部吞错了异常并返回 NaN。

---

## 修复优先级建议

| 优先级 | BUG | 修复复杂度 | 建议动作 |
|:---:|---|---|---|
| P0 | BUG-31 (startswith on list) | 低 | 拆分 batch/single 逻辑为两个独立函数，或加 `if isinstance(symbol, list): return result; code = symbol.split(...)` |
| P0 | BUG-32 (efinance stock attr) | 中 | 查阅 efinance 新版 API 文档，替换 `self._efinance.stock.get_quote_history` 为新路径 |
| P0 | BUG-33 (gs_* _ctx) | 低 | `gs_quant.py` indicator 函数加 `_ctx=None` 形参或移除 `_ctx` 透传 |
| P1 | BUG-34 (qlib init) | 低 | 确认当前 pyqlib 版本是否支持 `qlib.init`，不支持则加上版本判断 + 安装指引 |
| P1 | BUG-35 (熔断器阈值) | 低 | 阈值 5→20，超时 300s→60s |
| P2 | BUG-36 (fillna method) | 低 | 替换为 `ffill()`/`bfill()` |
| P2 | BUG-37 (duplicate rows) | 中 | 调查上游 `date×symbol` 重复产生原因 |
| P2 | BUG-38 (all-NaN factors) | 中 | 逐因子排查 NaN 根因，或在 pipeline 中加 NaN 比例告警阈值 |
