# 因子计算内存基线 — 2026-07-04

> **用途**: 测量全市场因子计算的内存峰值基线，供后续优化（P1-P2）对比。
> **方法**: 固定样本 500 只 × 1 年，采集各 Phase `_log_memory` 输出与 `BatchResult.peak_memory_mb`。
> **状态**: 待填充（需要首次基准测量后填入）

## 样本规格

| 参数 | 值 |
|------|-----|
| 股票数量 | 500（从全市场中随机抽样） |
| 时间范围 | 2025-01-01 ~ 2025-12-31（~240 交易日） |
| 回看天数 | 250 |
| Chunk 大小 | 60 天 |
| 并发度 | max_workers=2 |
| 计算组 | technical（约 200 因子） |
| 硬件 | 待记录 |

## 基线测量流程

```bash
# 1. 确保数据已同步
analysis-v2 data sync daily --stocks 500

# 2. 记录基线内存（使用 factor-batch 测试子命令）
analysis-v2 factor-batch --symbols 500 --start 2025-01-01 --end 2025-12-31 \
    --category technical --benchmark

# 3. 结果输出位置
data_cache/temp/audit/memory_baseline/
```

## 基线结果

### 关键指标

| 指标 | 本次值 | 目标值（优化后） | 说明 |
|------|:------:|:----------------:|------|
| `peak_memory_mb` | TBD | 较基线降 40%+ | 进程 RSS 峰值 |
| Phase 1 耗时 (s) | TBD | — | 数据加载阶段 |
| Phase 2 峰值 (MB) | TBD | 较基线降 40%+ | 因子计算阶段（内存压力最大） |
| Phase 3 耗时 (s) | TBD | — | 写入阶段 |
| 总耗时 (s) | TBD | — | |

### Phase 逐阶段日志

```
[Phase1]  load_data       RSS=XXXX MB  peak=XXXX MB
[Phase2]  compute_factors  RSS=XXXX MB  peak=XXXX MB
[Phase3]  normalize_write  RSS=XXXX MB  peak=XXXX MB
[Phase4]  postprocess      RSS=XXXX MB  peak=XXXX MB
```

## SessionDataSource 缓存

| 缓存 | 条目数 | 估算大小 | 释放时机 |
|------|:------:|:--------:|---------|
| `_daily` | ~500×2 adj | ~XXX MB | `release_daily_caches()` in post |
| `_financial` | ~500 | ~XXX MB | 同上 |
| `_valuation` | ~500 | ~XXX MB | 同上 |

## 面板缓存 (PanelContext)

| 缓存 | 容量 | 当前大小 | 说明 |
|------|:----:|:--------:|------|
| `_panel_ctx_cache` | 4 (FIFO) | ~XXX MB | `base.py` 全局缓存，键不含日期（P0-0 已修复?） |
| `PanelContext._cache` | 无界 | ~XXX MB | 派生指标（MA/MACD/RSI 等），`clear_derived()` 可清理 |

## 已知问题跟踪

| 问题 | 影响 | 状态 |
|------|:----:|:----:|
| P0-0: 面板缓存键不含日期（疑似正确性 bug） | 中 | **已修复** (1c5e0f10) |
| P0-1: 内存准入护栏 | 高 | **已实施** (1c5e0f10) |
| P0-2: fast 组并发默认 ≤2 | 中 | **已实施** (1c5e0f10) |
| P0-3: 删 backfill 整组一批特例 | 高 | **已实施** (1c5e0f10) |
| P1-1: 流式写盘 | 高 | **已实施** (1c5e0f10) |
| P1-2: float32 统一 | 高 | **已实施** (1c5e0f10) |
| P1-3: PanelContext `clear_derived()` | 中 | **已实施** (1c5e0f10) |
| P1-4: SessionDataSource 大表化 | 中 | **待实施** |
| P1-5: early cache release | 中 | **已实施** (1c5e0f10) |
| P1-6: public API for cache release | 中 | **已实施** (1c5e0f10) |

## 测量工具

```python
from analysis_v2.factor_batch import pipeline

result = pipeline.run(
    symbols=...,
    start_date="2025-01-01",
    end_date="2025-12-31",
    categories=["technical"],
)
print(f"Peak memory: {result.peak_memory_mb:.0f} MB")
```
