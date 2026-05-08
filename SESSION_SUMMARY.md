# analysis_v2 并发任务执行总结报告

**日期**: 2026-05-08
**工作目录**: `/Users/fengzhi/Downloads/git2/analysis_v2`
**执行方式**: 多轮并发任务 + 代码修复迭代

---

## 一、任务概览

本次会话共启动 **6轮** 并发任务运行，涉及数据下载、因子计算、因子评估和研究管线等核心模块。在运行过程中发现并修复了多个关键 bug，最终成功完成 `research weekly` 管线全流程。

### 1.1 任务清单

| 批次 | 任务 | 目标 | 状态 |
|------|------|------|------|
| Round 1 | factor_pool | 向量化计算90+因子 | ✅ 成功 |
| Round 1 | research champion-mine | GA遗传算法挖掘因子 | ✅ 成功 |
| Round 1 | research full-run | 完整研究管线 | ❌ OOM |
| Round 1 | backfill_factors | 因子回填(1500股×911天) | ❌ 权限错误 |
| Round 1 | dl_financial_all | 财务数据下载 | ❌ API超时 |
| Round 1 | factor_stability | 多年IC稳定性分析 | ✅ 成功 |
| Round 2 | backfill_factors_v2 | 重试因子回填 | ⚠️ 极慢(63分钟/天) |
| Round 2 | factor_stability_v2 | 稳定性分析重试 | ✅ 成功 |
| Round 2 | dl_financial_all_v2 | 改用baostock主源 | ⚠️ 部分成功 |
| Round 2 | research full-run_v2/v3/v4/v5/v6 | 多次尝试 | ❌ OOM/卡死 |
| Round 3 | dl_financial_hs300 | 沪深300小范围下载 | ❌ OOM |
| Round 4 | research weekly_v5/v6/v7/v8 | weekly管线迭代 | ✅ v8成功 |

---

## 二、关键问题诊断与修复

### 2.1 问题一：OOM - `_load_cached_factors` 加载全部因子文件

**现象**: `research full-run` 和 `research weekly` 反复 OOM，进程被 OS kill。

**根因**: `factor_compute/pool.py` 的 `_load_cached_factors()` 函数使用 `**/factors.parquet` 递归搜索并加载 **全部 700 个** 因子缓存文件（跨所有年份），而不管理由数据范围多小。

**修复** (`pool.py:303-345`):
```python
def _load_cached_factors(cache_dir, c, panels, start_date=None, end_date=None):
    # ... 按日期过滤只加载范围内的因子文件
    if start_date and end_date:
        s_dt = pd.to_datetime(start_date)
        e_dt = pd.to_datetime(end_date)
        filtered_fp = []
        for f in all_fp:
            fdate_str = Path(f).parent.name
            try:
                fdate = pd.to_datetime(fdate_str)
                if s_dt <= fdate <= e_dt:
                    filtered_fp.append(f)
            except Exception:
                filtered_fp.append(f)
        all_fp = filtered_fp
```

**效果**: 从加载 700 个文件 → 仅加载 **26 个** 文件（2026-03-25~2026-04-30 范围），彻底消除 OOM。

---

### 2.2 问题二： parquet 文件名不匹配

**现象**: 多处报错 "No objects to concatenate"，数据加载失败。

**根因**: 代码硬编码查找 `data_0.parquet`，但实际文件名为 `data.parquet`（或 `part_*.parquet` 分片）。

**影响文件**:
- `factor_compute/pool.py` - `load_raw_data()` (stock_daily)
- `evaluation/composite.py` - `load_panels()` (stock_daily + stock_valuation)
- `evaluation/composite.py` - z-score panels 加载 (stock_daily)

**修复模式**:
```python
# 原代码 (查找单一文件名)
f = os.path.join(d, "data_0.parquet")

# 修复后 (支持多种文件名回退)
for fname in ("data_0.parquet", "data.parquet", "part_0000.parquet", ...):
    f = os.path.join(d, fname)
    if os.path.exists(f):
        # 读取数据
        break
```

**同时修复了空数据保护**:
```python
ohlcv = pd.concat(dfs, ignore_index=True) if dfs else None
if ohlcv is None:
    logger.warning("No data available, skipping...")
    return None
```

---

### 2.3 问题三：macOS 多进程死锁

**现象**: `composite.py` 的枚举步骤卡在 "Using 10 worker processes..."，CPU 归零。

**根因**: macOS 上 `ProcessPoolExecutor` 与 Python 3.12 存在兼容性问题，子进程初始化失败（特别是 `eastmoney_adapter.py` 的语法错误导致 import 失败）。

**修复** (`evaluation/composite.py:302-318`):
```python
if sys.platform == 'darwin':
    n_workers = 1
    logger.info(f"Using single-threaded enumeration (macOS)...")
else:
    logger.info(f"Using {n_workers} worker processes...")

if n_workers == 1:
    # 单线程回退
    _init_worker(zscore_panels, weights, returns, ranked_rets)
    for i, t in enumerate(tasks, 1):
        r = _eval_worker(t)
        # ...
else:
    with ProcessPoolExecutor(...) as ex:
        # ...
```

**效果**: 462 个组合枚举在 macOS 上单线程 153 秒完成，避免死锁。

---

### 2.4 问题四：`eastmoney_adapter.py` 语法错误

**现象**: 子进程初始化报错 "expected an indented block after 'if' statement"。

**根因** (`data/eastmoney_adapter.py:428`):
```python
if isinstance(symbol, list):
from concurrent.futures import ThreadPoolExecutor, ...  # 缺少缩进
```

**修复**:
```python
if isinstance(symbol, list):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError, as_completed
```

---

### 2.5 问题五：valuation 数据分片

**现象**: `stock_valuation` 目录下有 `part_*.parquet` 但没有 `data.parquet`。

**根因**: 数据写入使用分片格式，但读取端期望单一文件。

**修复**: 一次性合并所有 2020 个日期的分片文件:
```python
for d in sorted(vdir.iterdir()):
    parts = sorted(d.glob('part_*.parquet'))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates(subset=['symbol'])
    df.to_parquet(d / 'data.parquet', index=False)
```

**耗时**: 30.4 秒合并 2020 个日期。

---

### 2.6 问题六：数据路由配置

**现象**: `dl_financial_all` 反复超时（akshare/eastmoney API 限流）。

**修复** (`data/router.py:196-200`):
```python
"get_financial": {
    "primary": ["baostock"],       # 改为 baostock 主源
    "backup": ["akshare", "eastmoney"],
    "degrade_gracefully": True,
},
```

**效果**: baostock 使用独立服务器，避免 eastmoney API 限流。

---

## 三、成功运行的任务结果

### 3.1 `factor_stability` - 因子稳定性分析 ✅

- **数据范围**: 2023-2025，3年，800只股票，725个交易日
- **候选因子**: 14 核心因子 × 6 种变换 = 84 个候选
- **评估结果**:

| 排名 | 因子 | IC均值 | Roll_ICIR | 胜率 | 结论 |
|------|------|--------|-----------|------|------|
| 🥇 | `abs(cube_of_size)` | **+0.012** | **2.58** | **100%** | 小市值因子极强，无负收益日 |
| 🥈 | `log(market_cap)` | +0.010 | 2.11 | 96.7% | 市值因子稳定 |
| 🥉 | `abs(pb_ratio)` | +0.001 | 0.27 | 73.5% | 低PB有点效 |
| 🔻 | `ps_ratio` | -0.012 | -1.04 | 15.8% | 高PS做空有效 |
| 🔻 | `sqrt(macd_dif)` | -0.008 | -0.79 | 25.5% | MACD负向有效 |

- **Ensemble 组合** (avg_corr=-0.15):
  - ✅ `abs(cube_of_size)` — 小市值
  - ✅ `rank(ps_ratio)` — 低PS
  - 🔻 `sqrt(macd_dif)` — MACD做空

**关键洞察**: 市值因子在A股市场持续有效（IC_IR滚动高达2.58），且三者负相关，组合对冲效果好。

---

### 3.2 `research weekly` - 周度研究管线 ✅

**完整跑通 3 个步骤**（2026-03-25 ~ 2026-04-30，26天）：

#### Step 1: Factor Pool Evaluation
- 1037 个因子面板（79 技术面 + 958 缓存因子）
- 77 个因子通过 `min_dates` 阈值
- IC 评估结果保存至 `evaluation_results/factor_pool_scan/all_factors_ic.csv`

#### Step 2: Composite Research
- 41 个候选因子（|IC_IR| > 0.1）
- 聚类成 8 个簇，每簇选 1 个代表因子
- 枚举 462 种组合（k=2~4，3种加权方案）
- **全部 462 个组合 IC_IR 为正！**

#### Step 3: Report Generation
- 报告保存至 `evaluation_results/factor_pool_scan/weekly/2026-05-08/report.md`

**Top 10 复合因子组合**:

| 排名 | 组合 | k | 方案 | IC均值 | IC_IR | Score |
|------|------|---|------|--------|-------|-------|
| 1 | amount_ratio + vol_ma_5 | 2 | icir | 0.045 | **0.670** | **89.2** |
| 2 | amount_ratio + vol_ma_5 + volatility_10 | 3 | ir | 0.061 | 0.565 | 86.8 |
| 3 | amount_ratio + close_location + vol_ma_5 | 3 | icir | 0.049 | 0.615 | 86.7 |
| 4 | amount_ratio + close_location + ep + vol_ma_5 | 4 | icir | 0.048 | 0.603 | 85.6 |
| 5 | amount_ratio + vol_ma_5 + volatility_10 | 3 | ew | 0.059 | 0.558 | 85.2 |

**核心发现**：
- `amount_ratio`（成交额比率）是最强基础因子
- `vol_ma_5`（5日成交量均线）与 amount_ratio 组合效果最佳
- 量价类因子在短期（26天）窗口内预测能力最强

---

### 3.3 `champion-mine` - GA遗传算法挖掘 ✅

- 种群大小: 200
- 进化代数: 50
- 数据范围: 2025-12-01 ~ 2026-04-30，500只股票
- **发现 5 个 champion 因子**，已注册到 FactorRegistry:

| 名称 | 表达式 | 依赖 |
|------|--------|------|
| champion_gen_1 | `std(talib_EMA_12, 5)` | talib_EMA_12 |
| champion_gen_2 | `(cci_10 + emac_120)` | cci_10, emac_120 |
| champion_gen_3 | `(atr_14 + bias_10)` | atr_14, bias_10 |
| champion_gen_4 | `(cr_20 - vol_10)` | cr_20, vol_10 |
| champion_gen_5 | `ema(roc_60, 5)` | roc_60 |

---

## 四、修改的文件清单

| 文件路径 | 修改行数 | 修改内容 |
|----------|---------|---------|
| `analysis_v2/factor_compute/pool.py` | ~30行 | 日期过滤加载缓存因子、支持多种parquet文件名、空数据保护 |
| `analysis_v2/evaluation/composite.py` | ~50行 | 支持多种parquet文件名、macOS单线程枚举、空数据保护 |
| `analysis_v2/data/router.py` | ~4行 | get_financial主源改为baostock |
| `analysis_v2/data/eastmoney_adapter.py` | ~1行 | 修复第428行缩进语法错误 |

---

## 五、未完成的任务

| 任务 | 状态 | 原因 |
|------|------|------|
| `backfill_factors.py` | ⚠️ 已kill | 单日期处理需63分钟，911天需约24天，速度不可接受 |
| `dl_financial_all.py` | ⚠️ 部分成功 | 下载了部分financial_balance数据后OOM/超时 |
| `research full-run` | ❌ 未完成 | 包含weekly+explore+validate+ensemble+ml+report 6个阶段，本次只验证了weekly |

---

## 六、关键代码修复位置

### 6.1 pool.py - `_load_cached_factors` (第303行)
```python
# 修改前: 加载全部700个文件
all_fp = sorted(glob.glob(str(base / "**/factors.parquet"), recursive=True))

# 修改后: 按日期范围过滤
if start_date and end_date:
    s_dt = pd.to_datetime(start_date)
    e_dt = pd.to_datetime(end_date)
    filtered_fp = [f for f in all_fp 
                   if s_dt <= pd.to_datetime(Path(f).parent.name) <= e_dt]
```

### 6.2 composite.py - 单线程枚举 (第302行)
```python
# 修改前: macOS多进程死锁
with ProcessPoolExecutor(max_workers=10) as ex:
    ...

# 修改后: macOS单线程回退
if sys.platform == 'darwin':
    n_workers = 1
    for t in tasks:
        r = _eval_worker(t)
```

---

## 七、后续建议

1. **backfill_factors 加速**: 当前单日期处理需63分钟，建议优化为批量处理多日期或并行化
2. **dl_financial_all 限流**: baostock虽好但仍有超时，建议增加指数退避重试机制
3. **valuation 数据一致性**: 统一写入格式为 `data.parquet`，避免 `part_*.parquet` 分片
4. **full-run 验证**: 本次只验证了 weekly 步骤，后续可逐步验证 explore/validate/ensemble/ml/report
5. **生产化**: 将日期过滤逻辑推广到所有加载缓存因子的场景，防止OOM

---

## 八、输出文件

```
evaluation_results/
├── factor_pool_scan/
│   ├── all_factors_ic.csv              # 77个因子IC评估结果
│   ├── candidates_icir_0.05.csv        # IC_IR>0.05候选
│   ├── selected_factors.csv            # 8个聚类代表因子
│   └── weekly/
│       └── 2026-05-08/
│           └── report.md               # 周度研究报告
output/
└── ic_analysis/
    ├── ic_stability_full.csv           # 84因子3年稳定性分析
    └── ensemble.json                   # 低相关ensemble组合
```

---

*报告生成时间: 2026-05-08*
