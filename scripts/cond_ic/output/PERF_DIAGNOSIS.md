# S1 全库 RobustScore 性能诊断 & 加速方案

> 生成时间：2026-07-25
> 当前状态：robust_score.py 跑全库 1,284 因子，w=20/40/60，step=5，2024-01-01 ~ 2026-07-31（612 交易日）
> 实测进度：402/1284 ≈ 31% 用时 77min，预计总耗时 **6–7 小时**

---

## 一、算力账（单因子）

| 项 | 数值 |
|---|---|
| 滚动窗口数 | w=20→119 + w=40→115 + w=60→111 = **345 个窗口** |
| 每窗口工作 | 窗口内逐日截面 Spearman（w=20→20 次 Spearman，w=60→60 次） |
| 单因子总 Spearman 次数 | 119×20 + 115×40 + 111×60 ≈ **13,800 次 Spearman** |
| 每次 Spearman 内部 | rank 5000+ 股票 + corr → O(n log n) ≈ 5K × log(5K) ≈ 60K ops |
| 单因子理论 ops | 13800 × 60K ≈ **8×10⁸ ops** |

实测中位数 **12s / 因子**，理论 Spearman ~1ms × 13800 次 = 13.8s，**符合理论上限**。
1,284 因子 × 12s 中位数 = **4.3 小时** (中位数预算)
+ 30s+ 慢因子拖尾 → **实际 6–7 小时**

---

## 二、实测耗时分布

```
parsed 292 factor timings
平均 13.6s  中位数 12.0s  p90 20.1s  max 34.2s
```

### 慢因子 Top 10（30+s）

| 因子 | 耗时 | 慢的原因 |
|---|---|---|
| `defense_accrual_proxy` | 34.2s | 多 parquet 分区拼接 + high NaN → mask 重算 |
| `defense_quality_raw` | 33.8s | 同上 |
| `defense_price_stability` | 32.6s | 同上 |
| `corr_c10_vol60` | 31.8s | 双因子 cross-section + 稀疏 |
| `dim_quality` | 31.7s | 多源拼装 |
| `corr_c10_amt20` | 31.6s | 同 corr_c10 系列 |
| `corr_c10_only` | 31.4s | 同上 |
| `defense_profitability` | 29.9s | 多源拼装 |
| `prod_amt_std` | 28.2s | rolling std on amount，行数较大 |
| `prod_close_std` | 28.2s | 同上 |

### 快因子 Top 10（~7s）

| 因子 | 耗时 |
|---|---|
| `circulating_cap` | 7.1s |
| `circulating_market_cap` | 7.2s |
| `pcf_ratio` | 7.4s |
| `acca` | 7.6s |
| `capital_reserve_fund_per_share` | 7.7s |
| `accrual` | 7.9s |
| `grossprofit_assets` | 7.9s |
| `inv_turnover` | 8.0s |

**结论**：valuation 类（直接读 stock_valuation 单分区）≈7s，多源拼装 / prod 系列 / defense 系列 ≥28s。

---

## 三、瓶颈定位（代码层）

### `robust_score.py::_cs_ic`（行 38–46）
```python
def _cs_ic(factor_df, returns_df):
    mask = factor_df.notna() & returns_df.notna()
    n = int(mask.sum())
    if n < 30: return np.nan
    f = factor_df[mask].rank()    # ← 每次重做 mask + rank
    r = returns_df[mask].rank()
    return float(f.corr(r))
```
**问题 1**：`factor_df[mask]` 每次都做布尔切片 alloc（~5000 元素）
**问题 2**：`.rank()` 每截面都做一次（窗口内 w 次）
**问题 3**：pandas `corr` 走 nan-aware 路径，比 numpy 慢

### `rolling_window_ic`（行 63–108）
**问题 4**：在 345 个滚动窗口内**重复**逐日 Spearman — 同一天的 rank 在不同窗口被算多遍
- 第 50 天的 rank 在 w=60 的 11 个重叠窗口里被算了 11 次（step=5）
- 理论上**只需 612 次 rank**（每天一次），现在做了 ~13800 次（>20× 浪费）

### IO 层
**问题 5**：单进程串行；8 核只用了 1 核
**问题 6**：每因子 `cache.get(f, ...)` 单独 IO；同分区的 100+ 因子重复读 parquet

### 顶层循环
**问题 7**：`save_incremental` 每 5 因子一次（写 IO 卡顿），可调大

---

## 四、加速方案

### 方案 A — 向量化 Spearman + 预 rank 整个 panel【核心】

**思路**：把"每天一次 rank" 提到所有循环外，存成 ranked_factor / ranked_returns；后续窗口计算只需均值 + corr，**完全跳过 rank**。

```python
# 改造点：
def precompute_ranked(factor_df, returns_df):
    """对整个 date×symbol panel 一次性 rank（沿 axis=1，每日 rank over symbols）"""
    f_ranked = factor_df.rank(axis=1, method="average")
    r_ranked = returns_df.rank(axis=1, method="average")
    return f_ranked, r_ranked

def fast_ic(ranked_f_row, ranked_r_row):
    """rank 已经预计算，corr 即 IC"""
    valid = ranked_f_row.notna() & ranked_r_row.notna()
    if valid.sum() < 30: return np.nan
    a = ranked_f_row[valid].values
    b = ranked_r_row[valid].values
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a**2).sum() * (b**2).sum()))))
```

**预期提速**：3–5×（rank 只算 612 次，每截面 corr 用纯 numpy）
**改造量**：~50 行（替换 `_cs_ic` + `factor_cum_ic_series` + `rolling_window_ic` 入口处预 rank）

---

### 方案 B — multiprocessing 并行（8 workers）

**思路**：因子间独立，Pool.map over 1284 factors，每 worker 独立 cache.get。

```python
from multiprocessing import Pool
def _worker(fname):
    cache = FactorCache()  # 每 worker 独立实例
    fdf = cache.get(fname, ...)
    # ... 计算 robust_score ...
    return row

with Pool(8) as p:
    rows = p.map(_worker, factors)
```

**预期提速**：~6×（8 核 → 净 ~6× 扣 IO 共享）
**改造量**：~80 行（增加 worker 入口；cache 用 fork 继承或在 worker 内重建）
**风险**：每个 worker 独立 FactorCache，内存峰值 ~8x
**缓解**：分批 chunk 共享 cache，或用 joblib + loky backend

---

### 方案 C — numba JIT 单截面 Spearman

**思路**：把 `_cs_ic` 改成 numba.njit，跳过 pandas alloc。

```python
from numba import njit

@njit(cache=True)
def _spearman_numba(f_arr, r_arr):
    n = f_arr.shape[0]
    # rank + corr loop in pure python (compiled)
    ...
```

**预期提速**：5–10×（numba 对 rank + corr 这种数据量级友好）
**改造量**：~70 行
**风险**：numba 首次编译 5–10s（一次性），且不支持 NaN 直接处理需先 mask

---

### 方案 D — 跳 step（窗口数减半）

**思路**：step=5 → step=10，每窗口样本数从 119→60、115→58、111→56，总窗口数从 345→174。

```python
# 改一行：
ap.add_argument("--step", type=int, default=10)  # 5 → 10
```

**预期提速**：2×（窗口数减半）
**改造量**：1 行
**代价**：拐点检测粒度从 5 日→10 日，对 v3 设计"捕获拐点"目标略有损失
**推荐**：可与方案 A 叠加

---

### 方案 E — 砍一个窗口（仅 w=20, w=60）

**思路**：去掉 w=40 中间窗口（w=20 → 月级；w=60 → 季度级，已经足够 cover）。

```python
ap.add_argument("--windows", default="20,60")  # 20,40,60 → 20,60
```

**预期提速**：~1.5×（窗口从 345 降到 ~230）
**改造量**：1 行
**代价**：缺 w=40 中间尺度，对 2.4y 数据影响有限

---

### 方案 F — 性能预算预估（综合）

| 方案 | 预期耗时（1284 因子） | 改造量 | 风险 |
|---|---|---|---|
| 现状 (w=20,40,60 step=5) | **6–7 h** | — | — |
| 仅 D（step=10） | 3–3.5 h | 1 行 | 拐点粒度减半 |
| 仅 E（w=20,60） | 4–4.7 h | 1 行 | 缺中尺度 |
| 仅 D + E | 2–2.4 h | 2 行 | 缺中尺度 + 拐点粒度减半 |
| 仅 A（向量化预 rank） | 1.5–2 h | 50 行 | 改核心，需 UT |
| 仅 B（multiproc） | 1–1.2 h | 80 行 | 内存 +6x |
| 仅 C（numba） | 0.6–1 h | 70 行 | 缓慢编译 |
| **A + B**（推荐） | **15–25 min** | ~130 行 | 改核心 + 内存 |
| **A + B + D**（更激进） | **8–15 min** | ~131 行 | 同上 + 粒度减半 |
| **A + B + C**（极限） | **3–7 min** | ~200 行 | 全部上述风险 |

---

## 五、推荐方案：A + B

### 理由
- A 改造后单因子 → 单截面 Spearman 用 numpy（10–50 µs），345 窗口 × 40平均截面 = 13.8K 次 × 30 µs ≈ **0.4s/因子**
- B 进一步 8× 并行 → **3 min 总耗时**
- A 单独就够用 (~分钟级)，B 锦上添花；C 改 numba 太重，D/E 损失粒度
- A 是"道路工程"必修，B 一次写好通用模板可复用其他脚本

### 实施计划
1. **写新 `fast_robust_score.py`**（与原 `robust_score.py` 共存，不破坏现功能）—— 30 min
2. 用 `--sample 30` smoke 验证与旧版数值一致 (KL 散度 < 0.01) —— 10 min
3. **杀掉当前 PID 89231**（已跑部分行保留）—— 1 sec
4. 用新版重跑全库 1,284 因子 —— 估 30–60 min（含 B 并行）
5. 对比 `robust_score_v2_full.csv`（旧版部分跑）与 `robust_score_v2_fast.csv` 一致性后合并

### 备选触发条件
- 若一般业务接受中位数预算：方案 D 单独跑（step=10，3 小时）够用
- 若需"今晚出结果"：直接 A + B

---

## 六、不可改的部分

- `FactorCache().list_available` 列 1,284 因子不能缩
- 每因子 cache.get 的 IO 由底层 StoreManager 控制，已在内存中
- `robust_score()` 综合评分函数本身已 O(n_windows)，不是瓶颈

---

## 七、复跑命令

### 当前慢版（已跑 31%）
```bash
uv run python3 scripts/cond_ic/robust_score.py --full \
  --start 2024-01-01 --end 2026-07-31 \
  --windows 20,40,60 --step 5 \
  --out scripts/cond_ic/output/robust_score_v2_full.csv
# 估 6h+
```

### 推荐（A + B 重构后）
```bash
uv run python3 scripts/cond_ic/fast_robust_score.py --full \
  --start 2024-01-01 --end 2026-07-31 \
  --windows 20,40,60 --step 5 \
  --workers 8 \
  --out scripts/cond_ic/output/robust_score_v2_fast.csv
# 估 15–25 min
```

### 现状 smoke 验证
```bash
uv run python3 scripts/cond_ic/robust_score.py --sample 30 \
  --start 2024-01-01 --end 2026-07-31 \
  --windows 20,40,60 --step 5 \
  --out scripts/cond_ic/output/robust_score_smoke_v2.csv
# 估 6–8 min（单进程）
```

---

## 八、当前尚未跑完的进度保留

- `output/robust_score_v2_full.csv`（部分行已写入，断点不连续）
- `output/robust_score_v2_full.log`（已记录 402 因子结果）
- 若杀掉重跑，应先备份：
  ```bash
  cp scripts/cond_ic/output/robust_score_v2_full.csv{,.partial}
  cp scripts/cond_ic/output/robust_score_v2_full.log{,.partial}
  ```

---

## 九、实施结果（2026-07-25 实测闭环）

实际采用了比方案 A+B 更小的改动：**日度 IC 预计算 + 窗口切片聚合**
（`rolling_window_ic_from_series`），~50 行，无 multiprocessing。

| 项 | 预估 | 实测 |
|---|---|---|
| 单因子 Spearman 次数 | 13,800 → 612 | ✅ 一致（22× 减少） |
| 数值正确性 | 方案 A 需 KL<0.01 容差 | **精确恒等**：合成数据 <1e-15；真实数据（price_3m）maxdiff=0.00e+00 |
| 单因子耗时 | — | 7.7s（sync 并发时）~10s；纯计算 ~0.5s，瓶颈退化为 cache.get IO |
| 全库总耗时 | A+B 估 15–25 min | **~3h**（单进程，1069 因子）；慢因 IO 是主因，并行收益仍在 |

### 验证方法（比原方案更严格）

原方案 A 要求 KL 散度容差验证；本改动是数学恒等变换（日度 IC 与窗口无关），
改用**逐字段精确断言**：合成面板（含 NaN、稀疏日）× w∈{20,40,60} × step∈{1,5,7} 全通过。

### 踩坑记录

1. **与 data sync 并发导致 OOM 被 SIGKILL**：首次全库跑到 72/1277 被静默杀掉
   （4 个 `data sync daily --force` 各占 0.8–1.5GB）。教训：重活避开 sync 窗口。
2. **新增 `--resume` 开关**（读已有 CSV 跳过已完成因子），sync 结束后自动续跑成功。
3. **sync 期间数据不可比**：sync 重写 market_data 分区期间，同一因子
   （price_3m）截面密度从 ~5500 跌到 ~20/日，旧 CSV 不能当 ground truth —
   验证必须在数据静止窗口内做，或用合成数据。
4. `list_available` 在 sync 前后返回 1277 → 1223，因子可用性会随数据重写变化。

### 结果产物

- `robust_score_v2_fast.csv`：1069 因子（C 212 / A 105 / D 75 / GRAY 640 / EMPTY 37）
- 规律总结见 `ROBUST_SCORE_S1_FINDINGS.md`（含假满分、同日污染、冗余簇等 7 条规律 + P0 修复清单）
