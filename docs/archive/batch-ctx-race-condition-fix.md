# 并行文件组 batch_ctx 竞态条件分析与修复

## 现场

优化后 pipeline 7 日 run 技术组耗时 717.7s，原 19 日串行 run 技术组仅 308.5s。
按每日期归一化: 102.5s/d vs 16.2s/d → **6.3x 性能退化**。
文件组阶段的 wall clock 从预期的 ~43% 节省变成了 1.68x 变慢。

## 根因

### 全局变量竞态

`_panel_context.py:875-892`:

```python
_batch_ctx: LazyPanelCtx | None = None        # 模块级全局单例

def set_batch_ctx_builder(builder):
    global _batch_ctx
    _batch_ctx = LazyPanelCtx(builder)

def get_batch_ctx():
    return _batch_ctx

def clear_batch_ctx():
    global _batch_ctx
    _batch_ctx = None
```

### 调用链

```
┌──── Thread A (文件组: technical) ──────────────────────────────────────────┐
│ compute_factors_batch(tech_factors)                                        │
│   → set_batch_ctx_builder(tech_builder)          # 设全局 = tech's LazyCtx │
│   → ThreadPoolExecutor 启动 inner workers                                  │
│     → _comp(name)                                                          │
│       → cls.compute_batch(name, symbols, ...)                              │
│         → factor.compute_batch(symbols, ...)                               │
│           → get_or_create_ctx(_ctx=None, ...)                              │
│             → get_batch_ctx()  # 读全局         ← 可能已被 B 覆盖!          │
│   → finally: clear_batch_ctx()                   # 清空全局 = None          │
└────────────────────────────────────────────────────────────────────────────┘

┌──── Thread B (文件组: sentiment) ─────────────────────────────────────────┐
│ compute_factors_batch(sent_factors)                                       │
│   → set_batch_ctx_builder(sent_builder)         # 设全局 = sent's LazyCtx │
│       ↑↑↑ 若 A 已设，此处覆盖 A 的 ctx                                      │
│   → ThreadPoolExecutor 启动 inner workers                                 │
│     → _comp(name)                                                          │
│       → get_or_create_ctx(_ctx=None, ...)                                  │
│         → get_batch_ctx()  # 读全局          ← 可能是 A's, sent's, 或 None │
│   → finally: clear_batch_ctx()                  # 清空全局 = None           │
│       ↑↑↑ 若 A 尚未结束，A 的剩余因子失去 ctx → 回退到慢速路径              │
└────────────────────────────────────────────────────────────────────────────┘
```

### 两种破坏方式

| 竞态类型 | 后果 |
|---------|------|
| **写入覆盖**: A 设 builder → B 覆盖 builder → A 的因子用 B 的 ctx | A 的 ctx 加载了不需要的 sent 数据（financial/broadcast），计算变慢；或 sent 需要的 broadcast 没有被加载（若 A 在 B 之前首次访问构建 ctx），sent 因子回退 per-symbol |
| **清除丢失**: A 的 `finally` 先于 B 完成 → `clear_batch_ctx()` → B 的剩余因子 `get_batch_ctx()` 返回 `None` → **退化到逐 symbol 慢速 compute** | 性能剧降，每个因子从 ~0.5s 暴增到 ~50s |

### get_or_create_ctx 的回退路径

`_vectorize.py:18-39`:

```python
def get_or_create_ctx(ctx, symbols, end_date, start_date, data_source, ...):
    if ctx is not None:
        return ctx                        # 正常快速路径
    batch_ctx = get_batch_ctx()           # ← 读全局，可能是 None!
    if batch_ctx is not None:
        return batch_ctx                  # 复用全局 ctx
    # 回退: 逐 symbol 加载数据，创建新的 PanelContext
    raw = data_source.get_stock_daily(symbols, ...)  # ← 每因子一次 DuckDB 查询!
    ...
```

当 `_batch_ctx` 被其他线程清空 → 回到逐 symbol 加载 → **515 个 `get_or_create_ctx` 调用点全部退化**。

---

## 修复方案

### 核心思路: 将 `_batch_ctx` 从全局单例改为局部变量 + 显式传递

**修改文件**: `analysis_v2/factors/base.py` (第 1116-1247 行)

**修改前**:
```python
set_batch_ctx_builder(lambda: cls._build_shared_panel_ctx(...))

def _comp(name):
    kwargs_ = dict(kwargs)
    kwargs_["serial"] = serial
    df = cls.compute_batch(name, symbols, ..., **kwargs_)

try:
    ...
    with ThreadPoolExecutor(max_workers=nw) as ex:
        fs = [ex.submit(_comp, name) for name in names]
        ...
finally:
    clear_batch_ctx()
```

**修改后**:
```python
# 构建局部 ctx（不设全局，避免竞态）
from ..factor_batch._panel_context import LazyPanelCtx

_local_batch_ctx: LazyPanelCtx | None = None
if not skip_panel_ctx and _needs_panel_ctx:
    _local_batch_ctx = LazyPanelCtx(
        lambda: cls._build_shared_panel_ctx(
            symbols, start_date, end_date, max_min_history,
            count=kwargs.get("count"),
            include_financial=need_financial,
            include_valuation=need_valuation,
            include_broadcast=need_broadcast,
            include_events=need_events,
            include_industry=need_industry,
            include_analyst=need_analyst,
        )
    )

def _comp(name):
    kwargs_ = dict(kwargs)
    kwargs_["serial"] = serial
    if _local_batch_ctx is not None:
        kwargs_["_ctx"] = _local_batch_ctx  # 显式传递，不依赖全局
    df = cls.compute_batch(name, symbols, ..., **kwargs_)

try:
    ...
finally:
    # 不再需要 clear_batch_ctx()
    _local_batch_ctx = None
```

### 为什么安全

1. **每个 `compute_factors_batch` 调用有自己独立的 `_local_batch_ctx`**: 闭包捕获，不会跨调用共享
2. **`_ctx` 通过 kwargs 显式传递**: `factor.compute_batch(_ctx=lazy_ctx, ...)` → `get_or_create_ctx(_ctx, ...)` 第一行就 `if ctx is not None: return ctx`，不访问全局
3. **inner 线程池 Worker 线程也通过 kwargs 拿到 ctx**: `_comp` 函数被 submit 到线程池，捕获的 `_local_batch_ctx` 通过 kwargs 传递，Worker 线程不需要全局变量
4. **回退兼容**: 没有 `_local_batch_ctx` 时（skip_panel_ctx=True），旧代码路径的 `get_batch_ctx()` 作为 fallback 仍可用

### 副作用

- 不再调用 `set_batch_ctx_builder` 和 `clear_batch_ctx`（但这两个函数的全局变量存在于模块中，向后兼容）
- 如果其他路径仍在直接调用 `get_batch_ctx()`（非因子 compute_batch 路径），那些路径不受影响

### 同时修复 pipeline.py 中的 parallel 问题

`pipeline.py:_write_multi_date_slices` 和 `_write_factors` 中的 `result.rows_written +=` 和 `result.dates_failed +=` 在并行场景下不是原子的。已通过 `_result_lock` 保护了 phase_timings 更新，但还需确认 `rows_written` 也受保护。

---

## 验证步骤

1. 回退到串行文件组，确认 `normalize_output` / `concat merge` / `get_meta` 等优化生效
2. 修复 `compute_factors_batch` 的 ctx 传递
3. 重新启用并行文件组，对比性能
