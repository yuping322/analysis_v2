# 并发模型简化设计
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 消除三层嵌套线程池，统一为 symbol 级单层并发。

---

## 0. 现状审计

### 0.1 当前并发层全景

| 层级 | 位置 | 线程池 | workers 公式 | 说明 |
|------|------|--------|-------------|------|
| L1 日期级 | `pipeline.py:774` `_phase2_isolated` | ThreadPoolExecutor | `config.workers` (default=1) | 仅 isolate 模式，每日期一个 subprocess |
| L2 因子级 | `base.py:1046` `compute_factors_batch` | ThreadPoolExecutor | `min(n, 4, cpu_count())` | n>4 时启用 |
| L3 symbol级 | `base.py:213` `compute_batch` | ThreadPoolExecutor | `max(1, cpu_count()//4)` | serial=False 时启用 |
| 写盘级 | `pipeline.py:842` `_write_multi_date_slices` | ThreadPoolExecutor | `min(config.workers or 4, 8)` | 纯写盘，不在计算路径内 |

### 0.2 正常模式下的实际嵌套路径

`_phase2_multi_date` 是默认路径（`config.isolate=False`），已消除 L1：

```
_phase2_individual    ← 顺序遍历 ~10 个 file groups
  └─ _phase2_multi_date    ← 顺序遍历日期 chunks (100天/chunk)
       └─ compute_factors_batch    ← L2: ThreadPoolExecutor(min(n,4,cpu))
            ├─ n>4:  serial=True → compute_batch 串行 symbol
            └─ n≤4:  serial=False → L3: ThreadPoolExecutor(cpu//4)
```

**关键行为**：`base.py:982` 的 `serial or (n > 4)` 逻辑使常见场景（>4 因子）下 L3 自动关闭，实际上只有一层 L2 并发。但 n≤4 时出现 L2×L3 嵌套。

### 0.3 隔离模式下的嵌套路径

`_phase2_isolated`（`config.isolate=True`）：

```
_phase2_isolated    ← L1: ThreadPoolExecutor(config.workers)  日期级
  └─ subprocess (multiprocessing.Process, spawn)
       └─ compute_factors_batch    ← L2: 因子级
            └─ compute_batch       ← L3: symbol级 (条件性)
```

三层完整嵌套出现。每个 subprocess 是独立进程（内存隔离），线程池嵌套在子进程中。

### 0.4 因子 compute_batch 实现模式统计

共 **421 个因子**，分 4 种模式：

| 模式 | 数量 | 占比 | 文件 | 说明 |
|------|------|------|------|------|
| `base_default` | 378 | 90% | 几乎所有文件 | 走基类 `compute_batch`，`cpu//4` per-symbol ThreadPoolExecutor |
| `panel_ctx` | 22 | 5% | `technical.py` | 共享 PanelContext，纯 numpy 向量化，无需线程 |
| `vectorized` | 15 | 4% | `momentum.py`, `barra.py`, `guosheng.py` 等 | 自定义批量取数+DataFrame 列运算，无需线程 |
| `per_symbol_serial` | 6 | 1% | `financials.py`, `size_derived.py` | 自定义串行循环（ThreadPoolExecutor(1) 或 for-loop） |

**核心发现**：
- panel_ctx + vectorized 因子（37个）**已完全不依赖任何 ThreadPoolExecutor**，性能瓶颈在 numpy 运算
- 378 个 `base_default` 因子（90%）的性能瓶颈在 **per-symbol IO**（每次调 `get_stock_daily(symbol)`）
- 当前 L2 因子级池让多个 `base_default` 因子并行，但因子内部的 symbol 级池在 n>4 时被禁用（L3 关闭）— 等价于单个因子串行处理所有 symbol

### 0.5 问题清单

| # | 问题 | 严重度 |
|---|------|--------|
| 1 | `serial or (n > 4)` 条件逻辑使行为依赖因子数量，不可预测 | 中 |
| 2 | isolate 模式 L1+L2+L3 三层嵌套，`config.workers` default=1 无用 | 低 |
| 3 | `base_default` 因子的 L3 在 n>4 时被关闭，per-symbol IO 变为串行，单因子耗时膨胀 | 高 |
| 4 | L2 因子级并发与 PanelContext 共享数据有一定协同价值，但与 378 个基础因子的 symbol 级需求不匹配 | 中 |
| 5 | `computation_mode`、`stock_workers` 字段在 `BatchConfig` 中定义但 pipeline 不再使用 | 低 |
| 6 | 写盘级 ThreadPoolExecutor (line 842) 与计算路径无关，但混用 `config.workers` 造成语义不清 | 低 |

---

## 1. 目标

```
现状：L1 (日期级, 仅isolate) + L2 (因子级) + L3 (symbol级, 条件性)
目标：单层 — symbol 级并发为唯一并发层，零嵌套
```

| 指标 | 现状 | 目标 |
|------|------|------|
| ThreadPoolExecutor 数量（计算路径） | 3 (L1/L2/L3) | 1 (L3) |
| 嵌套深度（最坏情况） | 3 | 1 |
| `serial` 条件逻辑 | 有 (`n > 4`) | 删除 |
| isolate 模式 | 存在 | 移除或简化为纯计算 no-subprocess |
| `config.workers` 语义 | 混用（isolate 日期并发 + 写盘并发） | 仅控制写盘并发 |
| 因子间并发 | L2 因子级池 | 无（顺序跑，靠 PanelContext 共享数据加速） |

---

## 2. 设计原理

### 2.1 为什么选 symbol 级作为唯一并发层

**panel_ctx + vectorized 因子（37个，占比 9%）不受影响** — 它们本身就是 numpy 向量化操作，不经过 L3 的 per-symbol 循环，顺序跑也很快。

**base_default 因子（378个，占比 90%）的瓶颈在 per-symbol IO** — 每个 `factor.compute(symbol)` 调一次 `get_stock_daily(symbol)`。IO 是天然可并发的（不同 symbol 数据互不依赖），symbol 级 ThreadPoolExecutor 正好覆盖 IO 等待。

**为什么不用 L2 因子级并发**：
- PanelContext 因子不依赖 IO，numpy 计算是 CPU-bound，多因子并行会竞争 CPU 资源
- base_default 因子的 symbol 处理在 L2 并发下变成串行（因为 n>4 时 L3 被关闭），单因子耗时膨胀
- 如果用 L2 × L3 嵌套，线程爆炸 + GIL 竞争 + 超时交互复杂度不可控

**为什么不用 L1 日期级并发**：
- `_phase2_multi_date` 已支持日期区间批量计算（start_date/end_date），不需要逐日期并发
- isolate 模式的 subprocess 开销重（每个日期 fork 一个 Process），且 isolate 的原始动机（内存泄漏隔离）可通过 chunk 后 `del + gc.collect()` 解决

### 2.2 symbol 级并发的单因子耗时估算

当前行为（n > 4，L3 关闭）：
```
单因子 compute_batch(symbols=5000, serial=True)
  → 5000 次 get_stock_daily(sym) 串行
  → 假设每次 0.5ms → 2.5s/因子
  → 378 因子 ÷ L2=4 并发 → 378/4 × 2.5s = 236s ≈ 4 分钟
```

目标行为（L3 开启，L2 移除）：
```
单因子 compute_batch(symbols=5000, serial=False, workers=cpu//2)
  → 5000 次 get_stock_daily(sym)，16 核 → 8 workers
  → 5000/8 × 0.5ms = 0.31s/因子
  → 378 因子 × 0.31s = 117s ≈ 2 分钟
```

**预期因子计算时间缩短约 50%**，因为消除了"因子级并发→限制 symbol 级串行"的矛盾。

### 2.3 总体流水线耗时模型

```
总耗时 ≈ 数据加载(I/O) + Σ(panel_ctx因子) + Σ(vectorized因子) + Σ(base_default因子) + 写盘(I/O)
```

| 阶段 | 因子数 | 单因子耗时 | 总耗时 | 备注 |
|------|--------|-----------|--------|------|
| panel_ctx (technical) | 22 | ~0.1-0.5s | ~11s | PanelContext 共享，顺序 |
| vectorized | 15 | ~0.3-1s | ~8s | 自定义批量 |
| base_default (L3 并发) | 378 | ~0.3s | ~113s | cpu//2 workers |
| 写盘 | — | — | ~30s | 异步 per-date |
| **合计** | **415** | | **~160s** | |

对比当前（L2 并发，L3 关闭）：~236s（计算部分），**预期减少 ~50%**。

---

## 3. 详细改动

### 3.1 `factors/base.py` — compute_factors_batch（L2 移除）

**位置**：`analysis_v2/factors/base.py:1009-1062`

**当前**：
```python
try:
    n = len(names)
    if n <= 4:
        for name in names:
            _comp(name)
    else:
        nw = min(n, 4, os.cpu_count() or 8)
        with ThreadPoolExecutor(max_workers=nw) as ex:
            fs = [ex.submit(_comp, name) for name in names]
            ...
```

**改为**：
```python
# 所有因子顺序计算。PanelContext 在首个因子触发时加载，后续因子复用
# symbol 级并发由因子自己的 compute_batch 内部 ThreadPoolExecutor 处理
for name in names:
    _comp(name)
```

**同步删除**：
- `base.py:982`：删除 `kwargs_["serial"] = serial or (n > 4)`，改为不传 serial（或固定 `serial=False`）
- `base.py:1015-1021`：删除 `FIRST_COMPLETED`, `ThreadPoolExecutor`, `fut_wait` 的局部 import
- `base.py:1023-1062`：删除整个 `else` 分支

### 3.2 `factors/base.py` — compute_batch（L3 保留并优化）

**位置**：`analysis_v2/factors/base.py:198-199`

**当前**：
```python
workers = max(1, (os.cpu_count() or 8) // 4)
```

**改为**：
```python
workers = max(1, min((os.cpu_count() or 8) // 2, 16))
```

> 原来是 `cpu//4`（16 核 → 4 workers），改为 `cpu//2`（16 核 → 8 workers）。
> 上限 16 防止 symbol 数极大时线程数爆炸。整体上因为不再有外层因子级并发，可以更激进。

**不影响**：
- panel_ctx 因子（有 `_ctx` 参数的 compute_batch）不走基类 L3 路径
- vectorized 因子（自定义 compute_batch）不走基类 L3 路径
- per_symbol_serial 因子已固定串行

### 3.3 `factor_batch/pipeline.py` — _phase2_isolated（L1 移除）

**位置**：`analysis_v2/factor_batch/pipeline.py:753-788`

**当前**：
```python
def _phase2_isolated(config, fg_factors, fg_name, dates, result, output_dir, processed_dates):
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=config.workers) as ex:
        futures = {}
        for d in dates:
            future = ex.submit(_run_isolated_process, ...)
            futures[future] = d
        for future in as_completed(futures):
            ...
    return ok, fail
```

**改为**：删除 `_phase2_isolated` 函数，`_phase2_individual` 中不再分支，统一走 `_phase2_multi_date`。

同步删除：
- `pipeline.py:679-750`：`_run_isolated_process` 函数
- `pipeline.py:522-531`：`if config.isolate: ... else: ...` 分支 → 改为直接调 `_phase2_multi_date`

### 3.4 `factor_batch/types.py` — BatchConfig 清理残留字段

**位置**：`analysis_v2/factor_batch/types.py:47-48`

**删除字段**：
```python
computation_mode: str = DEFAULT_COMPUTATION_MODE  # 未使用
stock_workers: int = DEFAULT_STOCK_WORKERS         # 未使用
```

同步清理：
- `factor_batch/config.py:92-93`：删除 `DEFAULT_COMPUTATION_MODE`, `DEFAULT_STOCK_WORKERS`

### 3.5 `factor_batch/pipeline.py` — 写盘级保留不变

`_write_multi_date_slices` 的 `ThreadPoolExecutor(min(config.workers or 4, 8))` (line 842) 保留不动。写盘是纯 IO 操作，且不在计算路径内，无嵌套问题。

`config.workers` 从此仅控制写盘并发度，语义清晰。默认值从 1 改为 4（与写盘公式中 `min(config.workers or 4, 8)` 保持一致）。

### 3.6 `factor_batch/config.py` — 默认值调整

```python
# 改前
DEFAULT_WORKERS = 1

# 改后
DEFAULT_WORKERS = 4
```

---

## 4. 改动汇总表

| 文件 | 改动类型 | 内容 |
|------|----------|------|
| `factors/base.py:1009-1062` | 删除 | L2 因子级 ThreadPoolExecutor 分支 |
| `factors/base.py:982` | 删除 | `serial or (n > 4)` 条件逻辑 |
| `factors/base.py:198-199` | 修改 | L3 workers: `cpu//4` → `cpu//2` (上限 16) |
| `factor_batch/pipeline.py:753-788` | 删除 | `_phase2_isolated` L1 日期级 ThreadPoolExecutor |
| `factor_batch/pipeline.py:679-750` | 删除 | `_run_isolated_process` 函数 |
| `factor_batch/pipeline.py:522-531` | 修改 | isolate 分支 → 统一走 multi_date |
| `factor_batch/types.py:47-48` | 删除 | `computation_mode`, `stock_workers` 字段 |
| `factor_batch/config.py:65` | 修改 | `DEFAULT_WORKERS = 1` → `4` |
| `factor_batch/config.py:92-93` | 删除 | `DEFAULT_COMPUTATION_MODE`, `DEFAULT_STOCK_WORKERS` |

**总改动量**：约 100 行删除，10 行修改。零新增逻辑。

---

## 5. 风险与缓解

| 风险 | 概率 | 缓解 |
|------|------|------|
| 378 个因子顺序跑总时间超预期 | 中 | L3 workers 从 cpu//4 提升到 cpu//2；极端情况可保留 file group 级并发（见 §6） |
| financial 因子 per-symbol 耗时不均 | 低 | 当前 L3 在 n>4 时本就已关闭，等于现状；L3 打开后只会更快 |
| PanelContext 因子（22个）顺序跑性能不够 | 低 | 当前 L2 下也是 22 个因子均分 4 个 worker = 最多 6 批，差异可忽略 |
| 删除 isolate 后内存泄漏无兜底 | 低 | `_phase2_multi_date` 已有 `del res + gc.collect()`，chunk 机制已解耦内存 |

---

## 6. 备选方案：file group 级并发（如需要）

如果 378 个因子顺序跑的总时间仍不满足需求，可在 file group 层加一层 ThreadPoolExecutor（约 10 个 group）：

```
_phase2_individual
  └─ ThreadPoolExecutor(max_workers=min(len(groups), 4))  ← file group 级
       └─ _phase2_multi_date (每个 group 内顺序 chunks + 顺序因子 + L3 symbol 并发)
```

**注意**：file group 级并发会引入新的嵌套风险（file group × symbol = 两层）。但由于：
1. file group 数少（≤ 10），workers 少（≤ 4）
2. PanelContext 是按 `compute_factors_batch` 调用粒度共享的（不同 group 不共享 PanelContext）
3. 不同 file group 写入不同 parquet 文件，无锁竞争

这种嵌套可控。但 **建议先实现单层方案，测量后再决定是否需要 file group 级并发**。

---

## 7. 验证计划

### 7.1 正确性验证

```bash
# 1. 现有测试
pytest tests/ -v -k "factor" --timeout=300

# 2. 单日计算对比（修改前后产物一致）
analysis-v2 factor compute --start 2026-05-20 --end 2026-05-20 --output-dir /tmp/test_concurrency
# 对比输出文件与 master 分支产物
```

### 7.2 性能验证

```bash
# 修改前：记录基线
time analysis-v2 factor compute --start 2026-01-01 --end 2026-05-20

# 修改后：对比耗时
time analysis-v2 factor compute --start 2026-01-01 --end 2026-05-20
```

### 7.3 无嵌套验证

```python
# 在 compute_factors_batch 入口处加断言（仅开发期）：
import threading
assert threading.active_count() < 50, "Too many threads — possible nesting"
```

---

## 8. 后续方向

1. **更多因子接入 PanelContext**：将 378 个 `base_default` 因子逐步迁移到 PanelContext 向量化路径，消除 per-symbol 循环，性能可再提升一个数量级
2. **DataCube 集成**：`factor-vectorize-infra-design.md` 中规划的 DataCube → PanelContext V2 集成完成后，financial/valuation/macro 类因子也可直接向量化
3. **写盘级优化**：写盘级 ThreadPoolExecutor 是独立路径，后续可考虑异步写入（`asyncio`）或批量写入（减少 parquet 文件数）
