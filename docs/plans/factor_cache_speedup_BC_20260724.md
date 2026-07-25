# FactorCache 加速方案 B+C — talib 类因子慢读盘修复

> **状态**：方案设计完成，待开工
> **起草**：2026-07-24
> **背景**：`scripts/debug/_trend_half_split.py --top-n 919` 跑通宵 10.7h
> （实测 2h 跑完 740/919 ≈ 5s/因子），瓶颈是 `FactorCache.get("talib_*")` 单次 4-42s

## 问题分析

### 现状（2026-07-24 验证）

```
data_cache/factors/2026/
├── 2026-01-05/
│   ├── factors_talib.parquet         (149 cols, 1.0 MB, 5024 rows)
│   ├── factors_raw_daily.parquet     (362 cols, 11 MB)
│   ├── factors_raw.parquet           (110 cols, 2.8 MB)
│   └── ... 共 19 个 file_group
├── 2026-01-06/
│   └── 同上 19 个文件
...
└── 2026-07-21/   共 130 个日期目录
```

**文件分片策略**：每日一目录，每目录 19 个 `factors_*.parquet`（按 file_group 分）。

### talib 类慢的根因

`cache.get("talib_rsi_14")` 实测 4s（OS file cache 热）/ 42s（cold start）：

| 步骤 | cold | hot | 备注 |
|---|---:|---:|---|
| 1. `_scan_date_dirs` 扫 130 个日期目录 | 0.9s | 0.1s | glob 结果可缓存 |
| 2. `_load_date_parquet` × 130 目录 | 22s | 0.5s | 2470 次 `pq.read_schema()` (130 dates × 19 files) |
| 3. 130 次 `pd.read_parquet(columns=["date","symbol","talib_RSI_14"])` | 20s | 3s | 真正 IO 大头，每个 file_group 命中都要读 |
| 4. `pd.concat` + `pivot_table` + 排序 | 1s | 0.4s | pandas 处理 |
| **合计** | **~42s** | **~4s** | |

对比 `dt_strength` 类（在 `factors_defense_event.parquet`）单次 1-2s — file_group 命中后只需 130 个小文件读，但 schema 扫描仍是冗余开销。

### 919 个因子全跑 trend 的耗时

- top-50（含 17 个 talib）：1630s ≈ 32.6s/因子（cold cache）
- top-51~919（剩余 17 个 talib + 859 个非 talib）：5s/因子（hot cache）
- **总耗时实测 2h**（resume 后 1h 跑完 740 个）

## 方案 B — Schema 反向索引（治标，30 min 实施）

### 思路

文件分片不动。在 `FactorCache` 加一个反向索引：

```python
class FactorCache:
    _factor_to_filegroups: dict[str, list[tuple[Path, str]]]
    # "talib_rsi_14" → [(factors_talib.parquet@2026-01-05, "talib_RSI_14"),
    #                    (factors_talib.parquet@2026-01-06, "talib_RSI_14"), ...]
```

启动时（首次 `_load_panels` 触发或显式 `cache.build_reverse_index()`）扫一次全 parquet schema，建索引。后续所有 `cache.get(name)` **跳过 schema 扫描**，直接定位文件。

### 实施

**改动文件**：`analysis_v2/core/factor_cache.py`

1. 加 `_factor_to_filegroups: dict[str, list[tuple[Path, str]]]` 实例属性
2. 加 `_build_reverse_index(start, end)` 方法 — 扫所有 date_dirs，对每个 `factors_*.parquet` 读 schema，建 `factor_name (lower) → [(file_path, original_col_name)]` 映射
3. 改 `_load_date_parquet(d, factors)` — 若 `_factor_to_filegroups` 已建且 factors 提供，**只读命中的文件**，跳过其他 18 个 parquet
4. LRU 缓存 `_factor_to_filegroups` 与 `_scan_cache` 共享生命周期

### 预期收益

| 场景 | cold | hot |
|---|---:|---:|
| 单次 `cache.get("talib_rsi_14")` | 42s → **20s** | 4s → **2s** |
| `get_many(["talib_rsi_14", "talib_rsi_21", ...])` × 10 | ~400s → **30s** | ~40s → **3s** |
| 919 个因子 trend hot cache | ~1h → **30min** | ~5min |

### 风险

- ☆ 低 — 纯加 cache，不动数据
- 反向索引本身用 ~50 MB 内存（919 因子 × 130 dates × 16 bytes/path）
- 索引失效：写入新 factor partition 时需 invalidate（已有 `_scan_cache.clear()` 模式可复用）

## 方案 C — 按因子竖排 Parquet（治本，2-3h 实施）

### 思路

新增一层"按因子竖排"的 cache，与"日分片"并存：

```
data_cache/factors_by_name/
├── 2026/                              # 按年分组（避免 919 个文件平铺）
│   ├── talib_rsi_14.parquet           # 130 dates × 5047 symbols ≈ 5 MB
│   ├── talib_rsi_21.parquet
│   ├── talib_minus_di_14.parquet
│   ├── dt_strength.parquet
│   └── ... 共 919 个文件
└── _index.json                        # 因子清单 + 最后更新日期
```

每个文件是单个因子 **全期面板**（`date × symbol`），列只含单因子值。

### 实施

**改动文件**：

1. `analysis_v2/core/factor_cache.py`：
   - 加 `_load_by_name(name, start, end)` 方法 — 一次 `read_parquet(factors_by_name/2026/{name}.parquet)`，按 date 切片
   - `get()` 优先走 by_name 路径；缺失 fallback 到日分片
2. `analysis_v2/factor_batch/`：在批次写完成后，**额外写一份竖排**到 `factors_by_name/`
3. 一次性迁移脚本 `scripts/migrate/build_factors_by_name.py`：
   - 遍历 `data_cache/factors/2026/<date>/factors_*.parquet`
   - 对每个因子列，pivot 成 date × symbol 面板
   - 写到 `data_cache/factors_by_name/2026/{name}.parquet`
   - 919 因子 × 130 dates 全量约 5 GB（与日分片总大小相当）

### 预期收益

| 场景 | cold | hot |
|---|---:|---:|---|
| 单次 `cache.get("talib_rsi_14")` | 42s → **0.1s** | 4s → **0.05s** |
| `get_many` × 10 | ~400s → **1s** | ~40s → **0.5s** |
| 919 个因子 trend | ~1h → **~1min** | ~5min → **<1min** |

### 风险

- ☆☆ 中 — 需写入路径双写 + 数据迁移
- 双倍存储（日分片 + 因子分片）≈ 5 GB
- 写入路径若忘记双写，新数据需等迁移脚本跑才有竖排 → fallback 机制兜底（仍能从日分片读，只是慢）
- 迁移脚本本身的失败处理：写一半中断要能续跑（按因子粒度写盘，每个 parquet 独立）

## B+C 组合（推荐路径）

| 阶段 | 做 | 收益 | 风险 | 耗时 |
|---|---|---|---|---|
| **B（先）** | `_factor_to_filegroups` reverse index + LRU | talib 4s → 2s | 低 | 30 min |
| **观测** | 看真实 research workflow 是否仍慢 | — | — | — |
| **C（若 B 不够）** | `factors_by_name/` + 双写 + 迁移脚本 | talib 2s → 0.1s | 中 | 2-3h |

## 决策点

- B 解决 schema 扫描冗余（占 cold 50% / hot 30% 时间）
- C 解决"打开 130 个文件"冗余（占 cold 50% / hot 70% 时间）
- 若 research workflow 主要走 hot path（连续多次 `cache.get`），**B 收益已足够**
- 若 cold start 频繁（每次 opencode 重启）或批量研究 919 因子，**B+C 都做**

## 复跑命令

待实施后验证：

```bash
# 实施前 baseline
uv run python3 -c "
import time
from analysis_v2.core import FactorCache
cache = FactorCache()
cache._panels_cache.clear(); cache._scan_cache.clear()
t0 = time.time(); p = cache.get('talib_rsi_14', '2026-01-05', '2026-07-21')
print(f'before: {time.time()-t0:.1f}s')
"

# 实施 B 后
# (同上, 期望 <2s)

# 实施 B+C 后
# (同上, 期望 <0.1s)
```

## 文件位置

- 方案文档：`docs/plans/factor_cache_speedup_BC_20260724.md`（本文件）
- B 实施位：`analysis_v2/core/factor_cache.py` 的 `_load_date_parquet` / `_load_panels`
- C 实施位：`analysis_v2/core/factor_cache.py` 加 `_load_by_name`；`analysis_v2/factor_batch/` 加双写钩；`scripts/migrate/build_factors_by_name.py` 迁移脚本
