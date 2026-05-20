# Factor Unified Design — 因子计算统一架构设计

> Status: living

## 1. 现状与问题

### 1.1 三种计算路径并存

```
┌──────────────────────────────────────────────────────────────────┐
│                      FactorRegistry                             │
├──────────────────┬───────────────────┬──────────────────────────┤
│  向量化 batch    │  compute_batch    │  单个 compute           │
│  (_BATCH_GROUPS) │  (Factor类方法)    │  (单票单因子)           │
├──────────────────┼───────────────────┼──────────────────────────┤
│  compute_batch_  │  FactorRegistry.  │  factor.compute(        │
│  factors()       │  compute_batch()  │    symbol, end_date)    │
├──────────────────┼───────────────────┼──────────────────────────┤
│  多票 OHLCV      │  symbols list     │  单个 symbol            │
│  DataFrame 输入   │  + end_date       │  + end_date             │
├──────────────────┼───────────────────┼──────────────────────────┤
│  pipeline.py     │  pipeline.py      │  CLI / 交互式调用        │
│  _phase1_batch   │  _phase2_individual│  compute_factor()       │
├──────────────────┼───────────────────┼──────────────────────────┤
│  numba 向量化     │  数据源批量获取    │  逐标获取数据            │
│  避免碎片化       │  ThreadPool       │  无并发                 │
│  内存占用高       │  仍是循环调用      │  简单直接               │
└──────────────────┴───────────────────┴──────────────────────────┘
```

### 1.2 核心问题


| #   | 问题                                        | 详情                                                                                                                    |
| --- | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| 1   | **同一个因子写 2-3 遍**                          | `MA5Factor.compute()` (indicators.ma) + `batch_engine.py` (`_group_rolling.rolling_mean`) + `panel_batch_compute.py` (再写一遍) |
| 2   | **_BATCH_GROUPS 手动维护**                    | `batch_engine.py:1303` 手动列出 16 个 group × 各 ~20 个 factor name，每次加因子要改这个 dict                                           |
| 3   | **部分因子无法向量化**                             | ~866 个因子 (financial/quality/valuation/...) 走 Phase 2 逐日期循环，只有 ~307 个纯 OHLCV 因子走 Phase 1                               |
| 4   | **by_date 模式 IO 浪费**                      | 250 天 × 逐日加载 Day(-250)~Day(t)，相邻日期数据 99% 重叠                                                                           |
| 5   | **内存不可控**                                 | 5 年 × 900 票 × 307 因子 ≈ 3.5GB (Phase 1)，无日期分 chunk                                                                     |
| 6   | **Factor.compute() 与 batch engine 无共享抽象** | 单股模式无法复用 batch engine 的 numba 加速，各自实现                                                                                 |


### 1.3 当前数据流

```
Phase 0: classify_factors()
  ├── batch_factors (BATCH_CATEGORIES ∈ {technical, momentum, volatility, ...})
  │   → Phase 1
  └── file_groups (financial/sentiment/market/alpha)
      → Phase 2

Phase 1: 向量化 batch
  load_ohlcv(all symbols, all dates)         # 1 次 DuckDB: memory:
  compute_batch_factors(daily, requested)     # 16 个 group 函数
  for date in dates: write_slice(date)

Phase 2: 按文件组逐日期并发
  for fg in [financial, sentiment, market, alpha]:
    with ThreadPoolExecutor:
      for date in dates:
        FactorRegistry.compute_factors_batch(fg_factors, symbols, date)
        → 每个 factor.compute_batch(symbols, end_date)

Phase 3-6: raw_ 展开 / 表达式 / 归一化 / 回填
```

### 1.4 现有 `_group_rolling` 真实 API（关键）

文档后续所有设计基于此实际 API，不另起炉灶。

**公开函数签名**（以 `rolling_mean` 为例）:

```python
# _group_rolling.py:444
def rolling_mean(values, group_labels, window, min_periods=1) -> pd.Series:
    """分组滚动均值。
    Args:
        values: pd.Series 或 np.ndarray (会被 _to_float64 转 float64)
        group_labels: 已排序的标签（symbol 名），内部通过 _get_group_ids → _group_ids
                      转为逐行组号 gids: [0,0,0, 1,1, 2,2,2, ...]
        window: 滚动窗口
        min_periods: 最少有效值
    Returns:
        pd.Series (保留 index)
    """
```

**内部 numba 内核**:

```python
# _group_rolling.py:42
@njit(cache=True)
def _rolling_mean(values: np.ndarray, gids: np.ndarray, ng: int, w: int, minp: int) -> np.ndarray:
    """gids = 逐行组号 (0,0,0,1,1,...), ng = 组数, 返回 float64 array"""
```

**关键事实**：

- `group_labels` 是逐行标签（symbol 名字符串），通过 `_get_group_ids()` 转为 `(gids, ng)`
- 单股模式**无需改 API**：传入全部相同的 `group_labels`，`_group_ids` 产出 `gids=[0,0,0,...], ng=1`，numba 内核正确工作
- 返回类型是 `pd.Series`（不是纯 `np.ndarray`）
- 性能痛点：单股调用时 `_get_group_ids` → `pd.factorize` 做了无意义的编码

**改进方向**：在公开 API 层加**单组快速路径**，检测 `group_labels` 全相同 → 跳过 `factorize`，构造 `gids=np.zeros(n)`, `ng=1`。

### 1.5 代码重复统计

```
同一因子 MA5 的三处实现:
  1. factors/technical.py:37
     MA5Factor.compute(symbol, end_date)
     → data_source.get_stock_daily(symbol) → indicators.ma(df['close'], 5)

  2. factor_batch/batch_engine.py
     compute_ma_ema_factors(daily)
     → _group_rolling.rolling_mean(daily['close'], daily['symbol'], 5)
     (group_labels=daily['symbol'] 已排序)

  3. factor_batch/panel_batch_compute.py
     compute_ma(df, periods)
     → 循环调 _group_rolling.rolling_mean(values, df['symbol'], period)

_BATCH_GROUPS 手动维护 (~160 行):
  "ma_ema": (compute_ma_ema_factors, ["ma_5","ma_10","ma_20",
   "ma_60","ma_120","ema_5","ema_10","ema_12",...]),  ← 手写 27 个 name
  "oscillators": (compute_oscillator_factors, ["rsi_6","rsi_14",
   "macd_dif","macd_dea",...]),                       ← 手写 15 个 name
  ... (14 more groups × 各自 factor name 列表)
```

---

## 2. 目标架构

### 2.1 核心原则

1. **因子代码只写一遍**：`evaluate(ctx)` 是唯一实现，框架自动适配单股/批量
2. **声明式注册**：因子声明输入规格 + `params`；**主干实现**用实例方法 `batch_input_map()` 返回与本文示例中 `inputs` **同义的** `dict`；由 `build_batch_groups()` 自动分组（**手写 `_BATCH_GROUPS` 已在主干移除**）
3. **复用现有 `_group_rolling`**：不改内核 API，加单组快速路径；`DataContext` 提供 `group_labels`
4. **数据立方体**：按数据源分层的宽表，每层内部全向量化
5. **内存可控**：float32 + 日期分 chunk + 因子组流式
6. **最终状态**：Phase 1 仅 `build_batch_groups()` + 引擎组 + 少量兜底，不与硬编码 dict 双轨并存

### 2.1.1 主干已落地 vs 仍待收敛的「旧路径」

下列与 §1.1「三种计算路径」相关，便于对照 **还要不要迁**、**迁到哪一层**：

| 层次 | 状态 | 说明 |
|------|------|------|
| `batch_engine.build_batch_groups()` + `compute_batch_factors` | **已单轨** | 无 `_BATCH_GROUPS` 字典；先跑按 `batch_input_map` 分组的 `evaluate`，缺列时再逐因子 `eval_fallback`，再按需调用 `batch_vector_engine.get_engine_batch_groups()` |
| `factor_batch/batch_vector_engine.py` | **向量引擎大函数族** | 与部分 `Factor.evaluate` 语义对齐；CCI 等多窗口已在引擎内实现，**不再** import 面板模块 |
| `factor_batch/panel_batch_compute.py` | **OHLCV 面板批量工具** | DataFrame `[date,symbol,...]` → 多列因子；供 `evaluation/.../commercial_compare`、退化场景测试等；公式与向量引擎对齐后可继续收口 |
| `factors/legacy_factor_delegate.py` | **注册层包装** | 财报回填类 ∪ `valuation` 等仍为 `FactorBase` 的项包装成 `Factor`，`batch_input_map` 为空 → **不参与** Phase 1 向量化 |
| `factors/compute_fallback_factor.py` | **`evaluate` 占位** | 大量财务等因子默认 `evaluate` 全 NaN，Phase 2 / 单票走原 `compute`；迁移方向是补全输入规格 + 真实 `evaluate`（依赖财务立方体成熟） |
| `factors/ohlcv_batch_bridge.py` | **桥接层** | 把 `ENGINE_GROUP_SPECS` 与 `FactorRegistry` 对齐，不是第三套公式 |
| `MacroFactorBase` 等 | **经典路径** | 未继承统一 `Factor` 的仍走手写 `compute`/`compute_batch`，不向量化 Phase 1（除非单独包装） |

### 2.2 目标数据流

```
Phase 0: 数据立方体构建
├── Cube A: OHLCV [date, symbol, open, high, low, close, volume, amount]
│   ~10MB (400天) / ~30MB (1250天)
├── Cube B: Financial (ffilled quarterly→daily)
│   ~216MB (400天) / ~675MB (1250天), float32
├── Cube C: Valuation (ffilled)
│   ~29MB / ~90MB
└── Cube D: Market/Sentiment
    ~43MB / ~135MB

Phase 1: 统一向量化
├── classify_factors() 按 category 分 batch/individual
├── build_batch_groups() 从 Factor.inputs 自动生成 group
├── float32 + 日期 chunk + 流式写盘

Phase 2A: Individual 模式（每日增量，保留当前逻辑）
├── 按文件组逐日期并发
├── FactorRegistry.compute_factors_batch()

Phase 2B: by_stock 模式（大批量回填，新增）
├── 每只 stock 一次加载全时间序列数据
├── 计算后写临时 parquet
└── DuckDB 单次加载内存表 + 一次性按日期写出

Phase 3-6: 不变
```

### 2.3 统一因子声明（迁移后）

```python
# ═══ 迁移前（3 处代码） ═══

# 1. factors/technical.py — FactorBase 子类
@FactorRegistry.register("ma_5", aliases=["MA5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    def compute(self, symbol, end_date=None, **kwargs):
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=...)
        return ma(df["close"], 5)  # indicators.ma

# 2. factor_batch/batch_engine.py — 硬编码注册
_BATCH_GROUPS["ma_ema"] = (
    compute_ma_ema_factors,
    ["ma_5", "ma_10", "ma_20", ...],  # 手写
)

# 3. factor_batch/panel_batch_compute.py — 桥接函数
def compute_ma(df, periods):
    for p in periods:
        result = rolling_mean(df["close"], df["symbol"], p)


# ═══ 迁移后（1 处代码） ═══

@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(Factor):
    """5日移动平均线"""
    name = "ma_5"
    category = "technical"
    params = {"window": 5}
    inputs = {"close": ("ohlcv", "close", "qfq")}
    #         ↑ name     source  field  adjust

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        """唯一实现。ctx 提供 close 数组 + group_labels"""
        return rolling_mean(
            ctx["close"],
            ctx.group_labels,       # 单股: ["000001.sz"]×N; 批量: ["000001.sz"]×M + ["000002.sz"]×K ...
            self.params["window"],
        ).values                    # pd.Series → np.ndarray
```

---

## 3. Phase A: 基础层（复用现有代码，最小改动）

### A1: `_group_rolling` 公开函数加速（单组快速路径）

**文件**: `analysis_v2/factor_batch/_group_rolling.py`
**影响范围**: 公开 API 函数（约 13 个），**不改 numba 内核**

**不改 API 签名**，不改内核。只在公开函数内部加单组快速路径。

**改动模板**（以 `rolling_mean` 为例，每个公开函数同样改动）:

```python
# 改动前 (_group_rolling.py:444)
def rolling_mean(values, group_labels, window, min_periods=1) -> pd.Series:
    v = _to_float64(values)
    g, ng = _get_group_ids(group_labels)
    return pd.Series(
        _rolling_mean(v, g, ng, window, min_periods),
        index=values.index if isinstance(values, pd.Series) else None,
    )

# 改动后
def rolling_mean(values, group_labels, window, min_periods=1) -> pd.Series:
    v = _to_float64(values)
    labels_arr = np.asarray(group_labels)

    # 单组快速路径：省掉 pd.factorize + _group_ids 的开销
    if len(labels_arr) > 0 and np.all(labels_arr == labels_arr[0]):
        gids = np.zeros(len(v), dtype=np.int64)
        ng = 1
    else:
        gids, ng = _get_group_ids(group_labels)

    return pd.Series(
        _rolling_mean(v, gids, ng, window, min_periods),
        index=values.index if isinstance(values, pd.Series) else None,
    )
```

**影响的公开函数清单**（全部同样模式加快速路径）:


| 函数                  | 行号  | 改动                                     |
| ------------------- | --- | -------------------------------------- |
| `rolling_mean`      | 444 | fast path                              |
| `rolling_std`       | 452 | fast path                              |
| `rolling_sum`       | 460 | fast path                              |
| `rolling_var`       | 468 | fast path                              |
| `rolling_skew`      | 476 | fast path                              |
| `rolling_kurt`      | 484 | fast path                              |
| `rolling_min`       | 492 | fast path                              |
| `rolling_max`       | 500 | fast path                              |
| `rolling_ewm`       | 508 | fast path（注意 NaN→pandas fallback 逻辑不变） |
| `pct_change`        | 524 | fast path                              |
| `shift`             | 532 | fast path                              |
| `rolling_rank`      | 540 | fast path                              |
| `rolling_dot`       | 548 | fast path                              |
| `rolling_ewm_alpha` | 715 | fast path（注意 NaN→pandas fallback 逻辑不变） |


**numba 内核完全不改**。`rolling_ewm` / `rolling_ewm_alpha` 已有 `np.isnan` 检测 → pandas fallback，快速路径不影响该逻辑。

**numba 类型安全说明**：快速路径在 **Python 层**做 `np.all(labels_arr == labels_arr[0])` 判断，然后根据结果**分别构造**两个不同参数的 `gids` 来调 numba 内核。numba 内核始终接收 `gids: np.ndarray` (int64, 非 Optional)，不涉及 `Optional` 类型标注。不会触发 numba JIT 类型推断失败。

**Numba cache 风险说明**：`_rolling_ewm_alpha` 等函数标了 `@njit(cache=True)`。加快速路径不改内核函数签名，不会触发 cache 失效。但如果未来需要改内核签名，`cache=True` 可能导致旧缓存与新签名不匹配。缓解：改内核时临时设 `cache=False` 验证通过后恢复。

**验证**:

```python
# tests/test_group_rolling_fastpath.py
def test_fastpath_equals_normal():
    data = pd.Series(np.random.randn(500))
    labels_single = np.full(500, "000001.sz")   # 全相同 → 触发快速路径
    labels_multi = np.array(["000001.sz"] * 250 + ["000002.sz"] * 250)

    r1 = rolling_mean(data, labels_single, 20)
    r2 = rolling_mean(data, labels_multi, 20)

    # 拆开对比单股部分
    np.testing.assert_array_equal(r1.values, r2.values[:250])
```

---

### A2: float32 降精度

**文件**: `analysis_v2/factor_batch/batch_engine.py` — `_BatchCollector`
**文件**: `analysis_v2/factor_batch/pipeline.py` — 写入处

**改动**:

```python
# batch_engine.py: _BatchCollector.__setitem__
def __setitem__(self, key, value):
    if isinstance(value, pd.Series):
        self._data[key] = value.to_numpy(dtype=np.float32, copy=False)
    elif isinstance(value, np.ndarray):
        self._data[key] = value.astype(np.float32, copy=False)
    else:
        self._data[key] = np.asarray(value, dtype=np.float32)

# pipeline.py: normalize_output() 中
for col in factor_cols:
    if df[col].dtype == np.float64:
        df[col] = df[col].astype(np.float32)
```

**影响评估**: 因子值范围通常 [-10, 10]，float32 精度（~7 位有效数字）足够。特殊情况（如 ATR 值较大）可在 `_BatchCollector` 中提供 `precision_override` 选项。验证用 `np.allclose(..., rtol=1e-6, atol=1e-6)`。

**内存节省**: ~50%（所有因子列）。

---

### A3: Phase 1 日期分 chunk

**文件**: `analysis_v2/factor_batch/pipeline.py` — `_phase1_batch`
**文件**: `analysis_v2/factor_batch/config.py` — 新增参数

**改动要点**：

1. 从 `FactorRegistry` 动态推导 `max_window`（扫所有 batch factor 的 `params` 取最大 `window`/`period`），替代硬编码 `lookback * 1.5`
2. 按 `chunk_days` 分批加载+计算+写盘
3. 相邻 chunk 有 warmup 重叠（前一个 chunk 末尾数据作为下一个 chunk 的预热）

```python
# config.py 新增
DEFAULT_CHUNK_DAYS = 100

@dataclass
class BatchConfig:
    ...
    chunk_days: int = DEFAULT_CHUNK_DAYS

# pipeline.py
def _derive_max_window(batch_factors: list[str]) -> int:
    """从因子声明推导最大滚动窗口，用于确定 warmup 宽度"""
    max_w = 0
    for name in batch_factors:
        try:
            f = FactorRegistry.get(name)
        except ValueError:
            continue
        # 从 Factor.params 提取 window/period
        params = getattr(f, 'params', {})
        w = max(
            params.get('window', 0),
            params.get('period', 0),
            params.get('span', 0),
        )
        if w > max_w:
            max_w = w
    return max(max_w, 60)  # floor: 60 天

def _phase1_batch(config, batch_factors, dates, result, data_dir, output_dir, processed_dates):
    max_window = _derive_max_window(batch_factors)
    chunk_size = config.chunk_days
    warmup_trading_days = int(max_window * 2)  # 保守余量（交易日数）

    for chunk_start in range(0, len(dates), chunk_size):
        chunk_dates = dates[chunk_start:chunk_start + chunk_size]

        # 用 dates 数组自身索引回退，避免 timedelta 自然日/交易日换算偏差
        load_start_idx = max(0, chunk_start - warmup_trading_days)
        load_start = dates[load_start_idx]
        load_end = chunk_dates[-1]

        daily = _load_ohlcv(data_dir, config.symbols, load_start, load_end, config.adjust)
        if daily.empty:
            continue
        daily = normalize_ohlcv(daily)

        hfq_daily = pd.DataFrame()
        try:
            raw_hfq = _load_ohlcv(data_dir, config.symbols, load_start, load_end, "hfq")
            if not raw_hfq.empty:
                hfq_daily = normalize_ohlcv(raw_hfq)
        except Exception:
            pass

        batch_df, batch_errors = compute_batch_factors(daily, batch_factors, hfq_daily=hfq_daily)

        batch_df["date_str"] = batch_df["date"].astype(str)
        for date in chunk_dates:
            day_df = batch_df[batch_df["date_str"] == date]
            if day_df.empty:
                continue
            day_df = normalize_output(day_df.drop(columns=["date_str"], errors="ignore"))
            _write_factors_incremental(day_df, date, "factors", config.force, result, output_dir)
            processed_dates.add(date)

        del daily, hfq_daily, batch_df
        gc.collect()
```

**内存收益**: 1250 天 → 100 天 chunk，Phase 1 加载内存从 ~~3.5GB 降到 ~350MB（10x）。注意这仅估算**输入宽表**，加上 `_BatchCollector` 中累积的因子列，实际峰值约 **~~500-700MB**（取决于 chunk 内实际日期数 × factor 列宽）。

---

## 4. Phase B: 统一接口

### B1: `Factor` 基类（避免 `compute` 方法名冲突）

**关键设计**：`FactorBase.compute(symbol, end_date)` 是 `@abstractmethod`（base.py:92），不能改变签名。
新类用 `evaluate(ctx)` 作为子类实现的统一入口，`compute()` / `compute_batch()` 由框架自动生成。

**文件**: `analysis_v2/factors/base.py` — 新增 `Factor(FactorBase)`

```python
class Factor(FactorBase):
    """
    统一因子基类 — 向后兼容 FactorBase。

    子类只需实现 evaluate(ctx)，框架自动处理：
    - compute(symbol, end_date): 单股调用（覆盖 FactorBase 的 abstract）
      → 自动取数 → DataContext(mode='single') → evaluate(ctx) → pd.Series
    - compute_batch(symbols, end_date): 批量调用（覆盖 FactorBase 默认实现）
      → 自动取数 → DataContext(mode='batch') → evaluate(ctx) → pd.DataFrame
    - _BATCH_GROUPS: 从 inputs 声明自动注册
    """

    # === 子类必须声明 ===
    params: dict = {}
    # inputs 格式: {name: (source, field, adjust)}
    #   source ∈ {"ohlcv", "financial", "valuation", "market"}
    #   adjust ∈ {"qfq", "hfq", ""}  ("" 表示不适用)
    inputs: dict[str, tuple[str, str, str]] = {}

    # === 子类必须实现（唯一入口） ===
    @abstractmethod
    def evaluate(self, ctx: DataContext) -> np.ndarray:
        """
        统一因子计算实现。

        Args:
            ctx: DataContext，提供 inputs 声明的各数据列 (np.ndarray)
                 和 group_labels、mode 等上下文

        Returns:
            np.ndarray (float32)，与输入等长
        """
        ...

    # === 框架自动提供 ===

    def compute(self, symbol: str, end_date: str | None = None, **kwargs
                ) -> pd.Series | pd.DataFrame:
        """
        单股调用 — 满足 FactorBase 的 abstract 约束。
        内部：取数 → 构造 ctx → evaluate(ctx) → 包装为 pd.Series
        """
        count = kwargs.pop("count", None)
        fetch_count = max((count or 300) + WARMUP_MARGIN, 250)
        data, data_index = self._fetch_inputs_single(symbol, end_date, fetch_count)
        if data is None:
            return pd.Series(dtype=float)

        grp = np.full(len(data_index), symbol)  # 全相同的 group_labels
        ctx = DataContext(data, group_labels=grp, mode="single")
        result = self.evaluate(ctx)
        series = pd.Series(result, index=data_index, name=self.name)
        return _trim_result(series, count)

    def compute_batch(self, symbols: list[str], end_date: str | None = None,
                      serial: bool = False, use_process: bool = False,
                      **kwargs) -> pd.DataFrame:
        """
        批量调用 — 覆盖 FactorBase 默认的逐 symbol 循环。
        内部：取数（data-source-level batching）→ 构造 ctx → evaluate(ctx) → 组装 DataFrame
        """
        data, indices, symbol_boundaries = self._fetch_inputs_batch(symbols, end_date, **kwargs)
        if data is None:
            return pd.DataFrame()

        # group_labels 由 symbol_boundaries 还原为逐行数组
        group_labels = _build_group_labels(symbols, symbol_boundaries)
        ctx = DataContext(data, group_labels=group_labels, mode="batch")
        result = self.evaluate(ctx)
        return self._assemble_batch_result(result, symbols, indices)

    # === 内部辅助 ===

    def _fetch_inputs_single(self, symbol, end_date, count):
        """根据 inputs 声明取单股数据"""
        data = {}
        data_index = None
        for name, (source, field, adjust) in self.inputs.items():
            if source == "ohlcv":
                adj = adjust if adjust else "qfq"
                df = self.data_source.get_stock_daily(symbol, end_date=end_date,
                                                       count=count, adjust=adj)
                if df.empty:
                    return None, None
                if data_index is None:
                    data_index = df.index
                data[name] = df[field].values.astype(np.float32)
            elif source == "financial":
                df = self.data_source.get_financial(symbol, table="income")
                raise NotImplementedError("Phase C")
            # ...
        return data, data_index

    def _fetch_inputs_batch(self, symbols, end_date, **kwargs):
        """根据 inputs 声明取批量数据（Phase C 实现）"""
        raise NotImplementedError("Phase C — data cube layer")
```

**兼容性保证**：

- `Factor` 继承 `FactorBase`，所有现有 Factor 子类无需改动
- `compute(symbol, end_date)` 签名不变，满足 `FactorBase` 的 `@abstractmethod`
- 不与 `FactorBase.compute()` 冲突：`Factor.compute()` **实现了**抽象方法
- 不想迁移的旧因子继续用 `FactorBase` 不变

`**WARMUP_MARGIN` 常量定义**（复用现有 `core/config.py` 中的值）:

```python
# core/config.py
WARMUP_MARGIN: int = 50  # 额外获取的行数，用于滚动窗口初始化
# 因子取数据时 fetch_count = max(count + WARMUP_MARGIN, 250)
# 保证回退 count 行后仍有足够的预热数据
```

**Cube layer 集成说明**（Phase C 实现）:

`Factor._fetch_inputs_batch()` 当前标记为 `NotImplementedError`。Phase C 中 `data_cube.py` 构建好 financial/valuation 宽表后，该方法改为调用 `DataCubeRegistry` 获取预构建的宽表：

```python
def _fetch_inputs_batch(self, symbols, end_date, **kwargs):
    """Phase C 实现：从 DataCubeRegistry 获取预构建宽表"""
    from ..factor_batch.data_cube import DataCubeRegistry
    for name, (source, field, adjust) in self.inputs.items():
        cube = DataCubeRegistry.get(source, start=kwargs.get("start_date"), end=end_date)
        data[name] = cube[field].values
    ...
```

在此之前（Phase A/B），只有 OHLCV 因子的 `_fetch_inputs_single` 可用。financial/valuation 因子的 `_fetch_inputs_single` 在 Phase C 实现。

### B2: DataContext

**新建文件**: `analysis_v2/factors/context.py`

```python
"""
DataContext — 统一数据上下文

单股模式: group_labels 全相同，_group_rolling 快速路径生效
批量模式: group_labels 包含多种 symbol，_group_rolling 分组处理
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class DataContext:
    """
    因子计算的数据上下文。

    封装：
    - 数据列 (np.ndarray, 按 symbol-date 排序拼接)
    - group_labels (逐行 symbol 名，传给 _group_rolling 公开函数)
    - mode ("single" | "batch")

    single 模式: group_labels 全相同 → _group_rolling 快速路径 (跳过 factorize)
    batch 模式: group_labels 含多 symbol → _group_rolling 标准路径
    """

    def __init__(
        self,
        data: dict[str, np.ndarray],
        group_labels: np.ndarray,
        mode: str = "single",
    ):
        self._data = data
        self.group_labels = group_labels
        self.mode = mode

    @property
    def n_groups(self) -> int:
        """唯一组数（频繁访问的属性）"""
        if self.mode == "single":
            return 1
        return len(np.unique(self.group_labels))

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"DataContext has no field '{name}'")

    def __getitem__(self, name: str) -> np.ndarray:
        return self._data[name]

    def keys(self) -> list[str]:
        return list(self._data.keys())

    @classmethod
    def from_df(cls, df: pd.DataFrame, inputs: dict,
                mode: str = "batch", symbol_col: str = "symbol") -> DataContext:
        """
        从 DataFrame 构造 DataContext。

        Args:
            df: 已按 (symbol, date) 排序的 DataFrame
            inputs: {name: (source, field, adjust)}
            mode: "single" 或 "batch"
            symbol_col: symbol 列名

        容错：缺失的字段用 NaN 数组代替，不抛异常。
        这是必要的——退市股、次新股可能缺少某些财务字段。
        """
        data = {}
        n_rows = len(df)
        for name, (source, field, adjust) in inputs.items():
            if field in df.columns:
                data[name] = df[field].values.astype(np.float32, copy=False)
            else:
                # 字段缺失（退市股/次新股）→ NaN 填充，不中断批量计算
                logger.warning("DataContext.from_df: field '%s' not in columns, filling NaN", field)
                data[name] = np.full(n_rows, np.nan, dtype=np.float32)

        group_labels = df[symbol_col].values if symbol_col in df.columns else np.array([])

        return cls(data=data, group_labels=group_labels, mode=mode)
```

### B3: 自动生成 `_BATCH_GROUPS` — 分组键使用全量 spec + 模块级缓存

**文件**: `analysis_v2/factor_batch/batch_engine.py`

**关键改进**：

1. 分组键从 `frozenset(inputs.keys())` 改为 `**frozenset(inputs 全量 (name, (source, field, adjust)))`**，确保同组因子共享完全相同的输入列和口径
2. 用模块级 `_auto_groups_cache` 缓存结果，避免每次 `compute_batch_factors` 都重新遍历 FactorRegistry 和生成 group 函数对象
3. 闭包正确捕获：`make_group_fn(names, input_dict)` 将 `names` 和 `input_dict` 作为**函数参数**传入（而非闭包引用循环变量），彻底避免延迟绑定

```python
# 模块级缓存
_auto_groups_cache: dict | None = None


def _invalidate_auto_groups_cache():
    """在 FactorRegistry 新增/删除因子后调用，使缓存失效"""
    global _auto_groups_cache
    _auto_groups_cache = None


def build_batch_groups() -> dict[str, tuple[Callable, list[str]]]:
    """从 FactorRegistry 自动构建 _BATCH_GROUPS（带缓存）。"""
    global _auto_groups_cache
    if _auto_groups_cache is not None:
        return _auto_groups_cache

    from ..factors import FactorRegistry
    from ..factors.context import DataContext

    # 按 inputs 全量 spec 分组
    raw_groups: dict[frozenset, list[str]] = {}
    for name in FactorRegistry.list_factors():
        try:
            f = FactorRegistry.get(name)
        except ValueError:
            continue
        if not isinstance(f, Factor) or not f.inputs:
            continue

        # 分组键: {(name, (source, field, adjust)), ...}
        spec = frozenset((k, v) for k, v in f.inputs.items())
        raw_groups.setdefault(spec, []).append(name)

    # 生成 group function
    groups: dict[str, tuple[Callable, list[str]]] = {}
    for spec, factor_names in raw_groups.items():
        inputs_dict = dict(spec)
        field_names = sorted(set(v[1] for v in inputs_dict.values()))
        group_name = f"auto_{'_'.join(field_names[:5])}"

        def make_group_fn(names, input_dict):
            # `names` 和 `input_dict` 是局部变量，拷贝为默认值避免闭包引用
            def group_fn(daily: pd.DataFrame,
                         _names=tuple(names),
                         _input_dict=dict(input_dict)) -> pd.DataFrame:
                collector = _BatchCollector(daily[["date", "symbol"]])
                ctx = DataContext.from_df(
                    daily, _input_dict, mode="batch", symbol_col="symbol"
                )
                for name in _names:
                    try:
                        f = FactorRegistry.get(name)
                    except ValueError:
                        continue
                    collector[name] = f.evaluate(ctx)
                return collector.build()
            return group_fn

        groups[group_name] = (make_group_fn(factor_names, inputs_dict), factor_names)

    _auto_groups_cache = groups
    return groups
```

**缓存失效时机**：`FactorRegistry.register()` 调用时触发 `_invalidate_auto_groups_cache()`。

**闭包安全说明**：`make_group_fn` 返回的 `group_fn` 通过**默认参数拷贝** `_names=tuple(names)`, `_input_dict=dict(input_dict)` 捕获值，避免了 Python 闭包延迟绑定（所有闭包引用最后一个迭代值）的经典陷阱。

### B4: `compute_batch_factors`（主干已实现单轨）

**文件**: `analysis_v2/factor_batch/batch_engine.py`

**当前行为（与下列伪代码一致，非双轨）**：

1. 解析请求名、别名、`ENGINE_GROUP_SPECS` 全集；构建 collector。
2. 遍历 **`build_batch_groups()`**：对每组构造 `DataContext.from_df`，依次 `Factor.evaluate`。
3. **逐因子兜底**：仍有 `Factor` + 非引擎 spec + 有 `batch_input_map` 但未写入 collector 的，再单独 `evaluate`（避免漏列）。
4. 遍历 **`get_engine_batch_groups()`**：只补缺且列在 `ENGINE_GROUP_SPECS` 的产出；内部实现见 `batch_vector_engine`。
5. 按需 **ATR HFQ 回退**、**静态/注册别名** 拷贝。

**后续验收（与 §6.2 矩阵一致）**：

- Phase 1 侧：尽量减少对 `panel_batch_compute.py` 的依赖，使「公式」只留在 `evaluate` 或 `batch_vector_engine` 一处。
- 业务因子侧：财报/宏观等完成立方体 + 真实 `evaluate` 后，可收缩 `ComputeFallbackFactor` / `legacy_factor_delegate` 的职责范围。

---

### B5: 迁移 OHLCV 因子（第一批）

**文件涉及**: `technical.py`, `momentum.py`, `volume.py`, `volatility_extended.py` 等

**迁移模式**：

```python
# 迁移前
@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date,
                                              count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 5)
        return _trim_result(result, count)

# 迁移后 — 改为继承 Factor，只需写 evaluate()
@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(Factor):  # 改为 Factor
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    detail = "...(不变)..."
    params = {"window": 5}
    inputs = {"close": ("ohlcv", "close", "qfq")}

    def evaluate(self, ctx):
        return rolling_mean(ctx["close"], ctx.group_labels, self.params["window"]).values
```

**迁移因子清单**：


| 文件                       | 因子数 | 备注                                            |
| ------------------------ | --- | --------------------------------------------- |
| `technical.py`           | ~60 | MA/EMA/MACD/KDJ/RSI/BOLL/ATR/BIAS/ROC/CCI/... |
| `momentum.py`            | ~27 | momentum/reversal/KAMA/...                    |
| `volume.py`              | ~25 | VOL/VROC/VSTD/DAVOL/turnover/...              |
| `volatility_extended.py` | ~9  | Parkinson/Garman-Klass/...                    |
| `technical_talib.py`     | ~91 | TA-Lib 封装（P1）                                 |
| `candlestick.py`         | ~6  | body_ratio/candle_direction/...               |
| `price_position.py`      | ~6  | percentile/drawdown/...                       |
| `money_flow.py`          | ~6  | CMF/OBV/MFI/VWAP/...                          |
| `return_derived.py`      | ~7  | log_return/price_change/...                   |
| `gs_quant_factors.py`    | ~25 | GS volatility/sharpe/CAGR/...                 |


**注意**：`MA5Factor` 原来的 `compute(symbol, end_date)` 方法**删除**，由其父类 `Factor.compute()` 自动接管（内部调 `evaluate`）。迁移后的 `MA5Factor.compute()` 与迁移前行为**一致**（因子值应通过测试验证）。

---

## 5. Phase C: 扩展向量化 + by_stock 模式

### C1: 数据立方体构建器

**新建文件**: `analysis_v2/factor_batch/data_cube.py`

**ffill 策略（关键）**：财务数据有两个关键日期：


| 日期类型                | 含义           | 回测可用性                |
| ------------------- | ------------ | -------------------- |
| `report_date`（报告期）  | 如 2024-03-31 | 不能用于回测——信息在报告期后才发布   |
| `pub_date`（实际发布日期）  | 如 2024-04-25 | 回测中 pub_date 当天及之后可用 |
| `f_ann_date`（预报公告日） | 部分数据源有此字段    | 公告日可能早于正式发布          |


**本方案使用 `pub_date` 进行 ffill**：因子值在 `pub_date` 当天首次出现，然后 ffill 到下一个 `pub_date`。这是回测中无未来信息泄露的标准做法。

注意：如果数据源缺失 `pub_date`，不能用 `report_date` 代替（会引入 lookahead bias）。此时应标记该字段为不可用。

```python
"""
数据立方体 — 各类数据源加载为 [date, symbol, ...fields] 的宽表

Layer A: OHLCV (已有)
Layer B: Financial (ffilled quarterly → daily, by pub_date)
Layer C: Valuation (ffilled)
Layer D: Market/Sentiment
"""

import duckdb
import numpy as np
import pandas as pd


def build_ohlcv_cube(config, data_dir, adjust="qfq"):
    """Layer A: OHLCV 宽表 — 使用 DuckDB 参数化查询（避免 SQL 注入）"""
    con = duckdb.connect(":memory:")
    try:
        df = con.execute("""
            SELECT date, symbol, open, high, low, close, volume, amount
            FROM read_parquet(?, union_by_name=true, hive_partitioning=true)
            WHERE symbol = ANY(?)
              AND date BETWEEN ? AND ?
            ORDER BY symbol, date
        """, [
            f"{data_dir}/*/data.parquet",
            config.symbols,
            config.start_date,
            config.end_date,
        ]).fetchdf()
        return df
    finally:
        con.close()


def build_financial_cube(config, data_source, fields=None):
    """
    Layer B: Financial 宽表。

    将季报数据按 pub_date ffill 到日频，使用向量化方法。

    字段冲突处理：income/balance/cashflow 三表中如果存在同名字段，
    用前缀区分：income_xxx, bal_xxx, cf_xxx。
    """
    # 1. 批量加载
    raw = data_source.get_financial_batch(config.symbols,
                                           tables=["income", "balance", "cashflow"])
    trading_dates = _get_trading_dates(config.start_date, config.end_date)
    trading_dates_idx = pd.DatetimeIndex(trading_dates)

    all_frames = []
    for symbol in config.symbols:
        sym_data = raw.get(symbol, {})
        if not sym_data:
            continue

        # 合并三表，按 pub_date 索引
        combined = _merge_financial_tables(sym_data, fields)
        if combined is None or combined.empty:
            continue

        # === 向量化 ffill（替代 Python 逐行循环） ===
        # combined 的 index 是 pub_date (DatetimeIndex)
        # 1. reindex 到 trading_dates（pub_date 缺失的日期变 NaN）
        aligned = combined.reindex(trading_dates_idx)
        # 2. ffill（用上一个 pub_date 的值填充到下一个 pub_date 前）
        aligned = aligned.ffill()
        # 3. 恢复为 long format
        aligned["date"] = aligned.index
        aligned["symbol"] = symbol
        all_frames.append(aligned)

    if not all_frames:
        return pd.DataFrame(columns=["date", "symbol"])

    return pd.concat(all_frames, ignore_index=True)


def _merge_financial_tables(sym_data, fields):
    """合并三张财务表为一个 DataFrame[pub_date, fields...]。

    income/balance/cashflow 中若存在同名字段（如 total_assets 可能在 balance 和 cashflow 中
    同时出现），用前缀区分。优先级：balance 的字段保持原名（最常用），income 字段加 income_ 前缀，
    cashflow 字段加 cf_ 前缀。
    """
    PREFIX_MAP = {"income": "income_", "balance": "", "cashflow": "cf_"}
    all_parts = {}
    for table_name, df in sym_data.items():
        if df is None or df.empty or "pub_date" not in df.columns:
            continue
        prefix = PREFIX_MAP.get(table_name, table_name + "_")
        for col in df.columns:
            if col == "pub_date":
                continue
            if fields and col not in fields:
                continue
            key = prefix + col
            all_parts[key] = df.set_index("pub_date")[col]

    if not all_parts:
        return None
    return pd.DataFrame(all_parts).sort_index()

### C2: by_stock 模式（Phase 2B）— 单次 DuckDB 扫描 + 进程池并发

**文件**: `analysis_v2/factor_batch/pipeline.py` — 新增 `_phase2B_by_stock`
**文件**: `analysis_v2/factor_batch/config.py` — 新增 `computation_mode`

**并发策略**：numba `@njit` 默认持有 GIL，`ThreadPoolExecutor` 线程无法真正并行 CPU 计算。
对于 by_stock 模式，每个 stock 的 `evaluate(ctx)` 调用是 CPU 密集型的（numba + numpy），应使用 `ProcessPoolExecutor` 而非 `ThreadPoolExecutor`。注意 numba 的 `@njit(cache=True)` 在子进程中需要重新编译（首次调用）或被 cache 加速（后续调用）。

另外一种方案是为 `@njit` 加 `nogil=True`（需要 numba>=0.57），但这会强制要求所有调用的 numba 函数都标记 `nogil=True`，改造成本大。当前推荐 `ProcessPoolExecutor` 方案。

**DuckDB merge 策略**：不逐日期 COPY。改为**一次性扫描 + GROUP BY date 批量写出**，避免 O(N_dates) 次全表扫描：

```python
@dataclass
class BatchConfig:
    ...
    computation_mode: str = "by_date"   # "by_date" | "by_stock" | "auto"
    # auto: dates > 30 → by_stock, else by_date
    stock_workers: int = 4              # by_stock 模式的进程池大小


def _phase2B_by_stock(config, file_groups, dates, result, output_dir, processed_dates):
    """
    Phase 2B: by_stock 模式。

    流程:
    1. ProcessPool 按 stock 并发计算 → 写临时 parquet (date, symbol, factor1, ...)
    2. DuckDB 一次性加载全部临时文件 → 按 date 分区写最终 parquet
    """
    import duckdb, tempfile, shutil
    from pathlib import Path

    temp_dir = Path(tempfile.mkdtemp(prefix="factor_stock_"))

    all_factors = list(dict.fromkeys(
        f for fg_factors in file_groups.values() for f in fg_factors
    ))

    # Step 1: ProcessPool 并发（numba CPU 密集，绕过 GIL）
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=config.stock_workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {
            ex.submit(_compute_one_stock_subprocess, s, all_factors,
                      dates[0], dates[-1], str(temp_dir)): s
            for s in config.symbols
        }
        for i, f in enumerate(as_completed(futures)):
            sym, ok, err = f.result()
            if not ok:
                result.errors.append(f"[by_stock] {sym}: {err}")
            if (i + 1) % 100 == 0:
                logger.info("Phase 2B: %d/%d stocks done", i + 1, len(config.symbols))

    # Step 2: DuckDB 一次性加载 + 分区写出
    con = duckdb.connect(":memory:")
    try:
        parquet_glob = str(temp_dir / "*.parquet")
        # 一次性加载到内存表
        con.execute("""
            CREATE TABLE all_results AS
            SELECT *, strftime(date, '%Y-%m-%d') AS date_str
            FROM read_parquet(?, union_by_name=true)
        """, [parquet_glob])
        n_rows = con.execute("SELECT COUNT(*) FROM all_results").fetchone()[0]
        logger.info("Phase 2B: loaded %d rows from temp parquets", n_rows)

        # 按文件组 + 日期一次性批量写出（一次 SQL 调度，DuckDB 内部优化）
        for fg_name, fg_factors in file_groups.items():
            cols = ", ".join(fg_factors)
            output_base = Path(output_dir)
            # DuckDB PARTITION_BY 自动按 date_str 分目录
            # 输出格式: {output_base}/{fg_name}/date_str=2025-01-01/...
            # 如果需要精确到 {date}/{fg_name}.parquet，用后续脚本重命名
            con.execute(f"""
                COPY (
                    SELECT symbol, {cols}, date_str
                    FROM all_results
                ) TO '{output_base}/{fg_name}' (
                    FORMAT PARQUET,
                    PARTITION_BY (date_str),
                    OVERWRITE_OR_IGNORE true
                )
            """)
            logger.info("Phase 2B: written %s partitioned by date", fg_name)

        for date in dates:
            processed_dates.add(date)
    finally:
        con.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def _compute_one_stock_subprocess(symbol, factor_names, start_date, end_date, temp_dir):
    """
    子进程中执行单 stock 计算（供 ProcessPool 调用）。

    必须在函数内重新导入模块（spawn 上下文不继承父进程状态）。
    """
    try:
        from ..factors import FactorRegistry
        from ..factors.context import DataContext

        combined, _ = _load_stock_all_data(symbol, start_date, end_date)
        if combined is None or combined.empty:
            return symbol, False, "No data"

        result_cols = {}
        for name in factor_names:
            try:
                f = FactorRegistry.get(name)
            except ValueError:
                continue

            if isinstance(f, Factor) and f.inputs:
                ctx = DataContext.from_df(combined, f.inputs, mode="single")
                result_cols[name] = f.evaluate(ctx)
            else:
                # Legacy: 调用 compute(symbol, end_date)
                try:
                    legacy_series = f.compute(symbol, end_date=end_date)
                    if legacy_series is not None and not legacy_series.empty:
                        mask = (legacy_series.index >= combined["date"].iloc[0]) & \
                               (legacy_series.index <= combined["date"].iloc[-1])
                        aligned = legacy_series[mask]
                        result_cols[name] = aligned.reindex(combined["date"]).values
                    else:
                        result_cols[name] = np.full(len(combined), np.nan, dtype=np.float32)
                except Exception:
                    result_cols[name] = np.full(len(combined), np.nan, dtype=np.float32)

        out = pd.DataFrame({"date": combined["date"], "symbol": symbol, **result_cols})
        out.to_parquet(Path(temp_dir) / f"{symbol}.parquet", index=False)
        return symbol, True, None
    except Exception as e:
        return symbol, False, str(e)

**Legacy 分支修正说明**（Issue 5）:

旧 `compute(symbol, end_date)` 返回以 `end_date` 为截止的时间序列。当 `combined["date"]` 是 [start, end] 区间时：

- **不用 `.reindex(combined["date"])`**：legacy series 的索引可能比 combined 范围更大（因为有 WARMUP），`reindex` 会对超出范围的值填 NaN，对缺失值填 NaN——这会产生双倍 NaN。
- **改用 `.loc[start:end]` 切片**：先按日期范围过滤 legacy series，再 `reindex` 对齐到 combined 的交易日。对 combined 中存在但 legacy series 中缺失的日期保留 NaN，对 legacy 超出范围的部分丢弃。

---

## 6. 迁移计划

### 6.1 分阶段实施

```

Step 1: Phase A (基础层)                               ~3-4 天
├── A1: _group_rolling 单组快速路径 (13个函数)           1 天
├── A2: float32 (2 个文件)                              0.5 天
├── A3: 日期 chunk + 动态 max_window 推导                1 天
└── 测试 + 验证                                        0.5-1.5 天

Step 2: Phase B (统一接口)                              ~~5-7 天
├── B1: Factor 基类 (evaluate 避免方法名冲突)            1 天
├── B2: DataContext                                    0.5 天
├── B3: auto _BATCH_GROUPS (全量 spec + 缓存 + 闭包安全) 1.5 天
├── B4: compute_batch_factors 单轨调度 + 引擎兜底        0.5 天
└── B5: 迁移 OHLCV 因子 (~~60+ 个)                        1.5-3.5 天

Step 3: Phase C (扩展向量化)                            ~~5-8 天
├── C1: data_cube.py (financial + valuation)            2 天
├── C2: by_stock 模式                                   1.5 天
├── C3: 迁移 financial 因子 (~~252 个)                   1.5-4 天
├── C4: 迁移其余因子 + C5: 清理                          1-2 天
└── 回归测试 + 线上灰度                                  1-2 天

```

> 时间估计含编码 + 单元测试，不含线上灰度验证。实际时间取决于待迁移因子复杂度，talib/qlib 类因子可能超过估计。

### 6.2 因子迁移矩阵

| 优先级 | 文件 | 因子数 | 状态 |
|--------|------|--------|------|
| P0 | `technical.py` | ~60 | ✅ `Factor` + `evaluate` |
| P0 | `momentum.py` | ~27 | ✅ `Factor` + `evaluate` |
| P0 | `volume.py` | ~25 | ✅ `Factor` + `evaluate` |
| P0 | `volatility_extended.py` | ~9 | ✅ `Factor` + `evaluate` |
| P1 | `technical_talib.py` | ~91 | ✅ `IndicatorFactor`（`Factor` 子类，`evaluate` 分组套 TA-Lib） |
| P1 | `candlestick.py` | ~6 | ✅ `Factor` + `evaluate`（已去重 `ComputeFallbackFactor.compute`） |
| P1 | `price_position.py` | ~7 | ✅ `Factor` + `evaluate`（含 `max_drawdown_20` 向量化） |
| P1 | `money_flow.py` | ~6 | ✅ `Factor` + `evaluate`（CMF/VWMA/OBV 等分组 rolling） |
| P1 | `return_derived.py` | ~7 | ✅ `Factor` + `evaluate` |
| P1 | `gs_quant_factors.py` | ~25 | ⚠️ `IndicatorFactor`；部分为全样本统计，`evaluate` 按组分片调用，与旧 `compute` 路径需逐因子核对 |
| P2 | `financials.py` | ~122 | ⚠️ 主干：立方体向量族（直通/TTM/多列如 ``EBITFactor``、``net_interest_expense`` 等 ~20 个注册名）已为 `Factor`+`evaluate`；其余仍为 `ComputeFallbackFactor`（`compute`→Phase2 占位） |
| P2 | `style_value.py` | ~11 | ✅ 全部为 `Factor`+`evaluate`（估值/OHLCV `inputs`，见 ``cube_financial_specs.VALUATION_CUBE_FIELDS``） |
| P2 | `style_quality.py` | ~53 | ❌ 同上 |
| P2 | `style_growth.py` | ~6 | ❌ 同上 |
| P2 | `barra.py` | ~15 | ❌ 同上 |
| P2 | `guosheng.py` | ~55 | ❌ 同上 |
| P3 | `sentiment.py` | ~18 | ✅ `Factor` + `_group_rolling` 向量化 `evaluate` |
| P3 | `signal_factors.py` | ~25 | ❌ 多数非统一 `inputs` 路径 |
| P3 | `macro.py` | ~34 | ✅ 广播类 `MacroFactorBase.evaluate`（Layer1/2）；`shibor_beta` 等仍 `ComputeFallbackFactor` |
| P3 | `industry.py` | ~28 | ✅ `Factor` + `evaluate`（行业分类缓存）；单点 `compute`/`compute_batch` 契约保留 |
| P3 | `northbound.py` | ~4 | ❌ 北向立方体/对齐 |
| P3 | `news_factors.py` | ~14 | ❌ 新闻源 |
| P4 | alpha101/191, qlib, ai_gen | ~443 | ❌ 最后批次（表达式/外部库生成） |

> **说明**：主干 Phase1 已单轨 `build_batch_groups()`；上表「✅」表示该文件内**所列注册名**均为 `Factor`（或 `IndicatorFactor`）+ `inputs`/`evaluate` 参与向量化分组。P2 中 `financials.py` 余量仍大量依赖 `ComputeFallbackFactor`；P2–P4 其余文件需数据立方体或独立基类能力，未要求「全文件」一次性迁完。

### 6.3 向后兼容策略

| 维度 | 策略 |
|------|------|
| `FactorBase` 抽象类 | 不变。`Factor` 继承它，不做破坏性改动 |
| `compute(symbol, end_date)` | 老因子保留原实现，新 `Factor` 由框架自动生成 |
| `compute_batch(symbols, end_date)` | 同上。已覆盖的方法继续生效 |
| `FactorRegistry.register` | 装饰器接口不变 |
| `_BATCH_GROUPS` 硬编码 | **主干已移除**；与 `build_batch_groups()` 双轨仅存在于历史方案描述中 |
| `panel_batch_compute.py` | 迁移完成后，若商业对比与测试等调用方已收口到 `evaluate` / `batch_vector_engine`，则可删除 |

---

## 7. 风险评估

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| 单组快速路径浮点结果与分组路径不一致 | 低 | 中 | 测试 `fastpath_equals_normal`；精度用 `np.allclose(rtol=1e-8)` |
| float32 精度损失影响某些因子 | 低 | 低 | 逐因子类型检查；ATR 等大值因子可保留 float64 选项 |
| `_group_rolling` EWM NaN→pandas fallback 在单组路径中行为差异 | 低 | 中 | EWM fast path 保留 NaN 检测 → fallback 逻辑不变 |
| auto groups 按输入列分组后因子计算结果不一致 | 低 | 中 | 交叉验证：auto group 输出 vs 旧 hard-coded group 输出 |
| financial cube 内存过大（675MB） | 中 | 中 | 按需加载字段（非全量）；`chunk_days` 同时作用于 cube |
| by_stock DuckDB 内存表过大（全量临时 parquet 加载） | 中 | 中 | DuckDB 自动 spill-to-disk；必要时按 fg_name 分批加载 |
| Numba `cache=True` 签名变更导致 cache 失效 | 低 | 高 | 不改内核签名；快速路径只改 Python 层 |
| Phase 1 重复计算（eval 分组与引擎组对同一列各算一次） | 低 | 中 | 以 collector 判重 + `ENGINE_GROUP_SPECS` 约束补缺；归因测试覆盖 |

### 7.1 回滚方案

每个 Phase 结束后都有一个可回滚的 checkpoint。回滚策略：

| Phase | 回滚方式 | 数据影响 |
|-------|----------|----------|
| A1 | 删掉快速路径代码，恢复到逻辑等价的 `_get_group_ids` 调用 | 无数据影响 |
| A2 | 恢复 `_BatchCollector` 的 float64 存储 | 已写 parquet 为 float32，需设置 `force=True` 重算 |
| A3 | 设置 `chunk_days=0` 禁用分 chunk，恢复原 `_phase1_batch` | 无数据影响 |
| B1-B2 | 将 `Factor` 类标记为 deprecated，恢复只用 `FactorBase` | 已迁移的因子改回继承 `FactorBase` |
| B3-B4 | 回退到仅引擎组 / 仅 eval 分组（应急调试用） | 无数据影响 |
| C1-C2 | 删除 `data_cube.py` 和 `_phase2B_by_stock` | 已写的 parquet 无变化 |

**回滚触发条件**：任一 Phase 的集成测试失败 2 次以上，或灰度阶段出现生产级数据偏差（>1% 因子值差异）。

### 7.2 灰度发布策略

按因子组逐步灰度，而非全量切流：

```

Gray Phase 0 (Day 0-1): 内部测试
  ├── 用 test_set (10 只代表性股票) 跑完整 pipeline
  ├── 对比新旧输出，确认全部通过
  └── 验收标准: max_diff < 1e-6 for all factors

Gray Phase 1 (Day 2-4): P0 因子组灰度 (technical/momentum/volume)
  ├── 切换 ~121 个因子到新 Factor 基类
  ├── 与旧 pipeline 并行运行，逐日对比输出
  └── 验收标准: 连续 3 天 no diff > 1e-6

Gray Phase 2 (Day 5-7): P1 因子组 (talib/candlestick/price_position/...)
  ├── 切换 ~135 个因子
  ├── 继续并行运行对比
  └── 验收标准: 同上

Gray Phase 3 (Day 8-14): P2 因子组 (financial/quality/guosheng/barra)
  ├── 切换 ~252 个因子到 financial cube 路径
  ├── 关键：验证 ffill 策略正确性（pub_date, 无 lookahead bias）
  └── 验收标准: financial 因子值与旧 pipeline 对比 < 1e-5

Gray Phase 4 (Day 15+): P3/P4 因子组 + 清理
  ├── 切换剩余 ~520 个因子
  ├── 删除旧的 _BATCH_GROUPS 硬编码
  ├── 删除 panel_batch_compute.py (如果已无调用)
  └── 最终验收: 全量回归测试通过 + 1 周生产无差异

```

每个灰度阶段一旦出现问题，立即回滚到上个 checkpoint（见 7.1）。

**数据校验工具**：

```bash
# 灰度期间每日运行对比
analysis-v2 factor-batch compare \
  --old-dir data_cache/factors_v1 \
  --new-dir data_cache/factors \
  --start 2025-01-01 --end 2025-01-07 \
  --threshold 1e-5
```

---

## 8. 测试策略

### 8.1 单元测试（新增）

已落地文件与 `pytest` 用例名见下列注释；财务立方体合并逻辑另见 `tests/test_data_cube.py`。

```python
# tests/test_group_rolling_fastpath.py
- test_fastpath_equals_normal(rolling_mean/std/sum/var/skew/kurt/min/max)
- test_fastpath_equals_normal(rolling_ewm/ewm_alpha, pct_change, shift, rolling_rank, rolling_dot)
- test_fastpath_with_nan_values

# tests/test_data_context.py
- test_from_df_single_mode
- test_from_df_batch_mode
- test_group_labels_single_vs_batch

# tests/test_unified_factor.py
- test_ma5_evaluate_direct
- test_ma5_compute_uses_evaluate
- test_ma5_single_batch_same_last_value

# tests/test_auto_batch_groups.py
- test_groups_by_full_spec              # 不同 adjust 会被分到不同 group
- test_auto_groups_vs_legacy            # 输出一致

# tests/test_data_cube.py
- test_merge_financial_uses_report_date_without_pub_date
- test_merge_financial_prefixes_and_skips_empty
- test_merge_financial_respects_fields_filter
```

### 8.2 集成测试

```python
# tests/test_pipeline_chunk.py
- test_chunk_phase1_aligns_with_full_on_tail_dates  # chunk_days 参数化；对齐尾部交易日

# tests/test_pipeline_by_stock.py
- test_phase2b_worker_writes_ma5_parquet            # spawn 兼容的 worker 冒烟
- test_phase2b_merge_writes_daily_parquet           # ProcessPool 内联替身 + DuckDB 合并写盘
```

> **说明**：`computation_mode=auto` 时，若交易日区间长度 `> 30`，Phase 2 选用 `by_stock`（见 `pipeline._run_impl`）。

### 8.3 回归测试

```bash
# 同一日期范围，新旧 pipeline 输出逐一对比
analysis-v2 factor-batch run --start 2025-01-01 --end 2025-01-31 --symbols test_set
python -c "
import pandas as pd
for d in dates:
    old = pd.read_parquet(f'data_cache/factors_old/{d}/factors.parquet')
    new = pd.read_parquet(f'data_cache/factors/{d}/factors.parquet')
    diff = (old - new).abs().max()
    assert diff < 1e-5, f'{d}: max_diff={diff}'
"
```

---

## 9. 性能预期


| 场景                            | 旧架构         | 新架构                            | 改进因子                  |
| ----------------------------- | ----------- | ------------------------------ | --------------------- |
| 单日全量 (900票, 400天)             | ~5-7 min    | ~4-6 min                       | 持平/略优（float32 + 快速路径） |
| 250 天批量回填                     | ~5-7 h      | ~3-4 h (by_stock)              | ~2x                   |
| 1250 天回填                      | ~25-35 h    | ~8-12 h (by_stock + chunk)     | ~3x                   |
| Phase 1 内存 (400天)             | ~1.2 GB     | ~300 MB (float32)              | 4x                    |
| Phase 1 内存 (1250天, chunk=100) | ~3.5 GB     | ~500-700 MB (含 BatchCollector) | ~5-7x                 |
| 加新 OHLCV 因子代码量                | ~50 行 (3 处) | ~15 行 (1 处)                    | ~3x                   |


> 注：内存估算含输入宽表 + `_BatchCollector` 中间数组，但 `_BatchCollector` 使用 numpy 数组存储（已比 pandas 省 ~40%）。实际峰值需实测。

---

## 10. 文件变更清单


| 文件                                     | 操作     | Phase      | 描述                                                            |
| -------------------------------------- | ------ | ---------- | ------------------------------------------------------------- |
| `factor_batch/_group_rolling.py`       | 修改     | A1         | 公开函数加单组快速路径（不改内核）                                             |
| `factor_batch/batch_engine.py`         | 修改     | A2, B3, B4 | float32 + `build_batch_groups()` + 单轨 `compute_batch_factors`（eval → 兜底 → 引擎组） |
| `factor_batch/pipeline.py`             | 修改     | A3, C2     | 日期 chunk（动态 max_window）+ by_stock 模式                          |
| `factor_batch/config.py`               | 修改     | A3, C2     | `chunk_days` + `computation_mode` 参数                          |
| `factors/base.py`                      | 修改     | B1         | 新增 `Factor(FactorBase)` 类（`evaluate` 入口）                      |
| `factors/context.py`                   | **新建** | B2         | `DataContext` 类                                               |
| `factors/__init__.py`                  | 修改     | B1, B2     | 导出 `Factor`, `DataContext`                                    |
| `factor_batch/data_cube.py`            | **新建** | C1         | 数据立方体构建器                                                      |
| `factors/technical.py`                 | 修改     | B5         | 迁移 ~60 个 Factor 子类                                            |
| `factors/momentum.py`                  | 修改     | B5         | 迁移 ~27 个                                                      |
| `factors/volume.py`                    | 修改     | B5         | 迁移 ~25 个                                                      |
| `factors/volatility_extended.py`       | 修改     | B5         | 迁移 ~9 个                                                       |
| `factors/technical_talib.py`           | 修改     | P1         | 迁移 ~91 个                                                      |
| `factors/candlestick.py`               | 修改     | P1         | 迁移 ~6 个                                                       |
| `factors/price_position.py`            | 修改     | P1         | 迁移 ~6 个                                                       |
| `factors/money_flow.py`                | 修改     | P1         | 迁移 ~6 个                                                       |
| `factors/return_derived.py`            | 修改     | P1         | 迁移 ~7 个                                                       |
| `factors/gs_quant_factors.py`          | 修改     | P1         | 迁移 ~25 个                                                      |
| `factor_batch/panel_batch_compute.py`  | 收口后可删   | C5         | 商业对比等调用方迁移完成后可删                                                       |
| `factors/financials.py`                | 修改     | C3         | 迁移 ~122 个                                                     |
| `factors/style_value.py`               | 修改     | C3         | 迁移 ~12 个                                                      |
| `factors/style_quality.py`             | 修改     | C3         | 迁移 ~53 个                                                      |
| `factors/style_growth.py`              | 修改     | C3         | 迁移 ~6 个                                                       |
| `factors/barra.py`                     | 修改     | C3         | 迁移 ~15 个                                                      |
| `factors/guosheng.py`                  | 修改     | C3         | 迁移 ~55 个                                                      |
| `tests/test_group_rolling_fastpath.py` | **新建** | A1         |                                                               |
| `tests/test_data_context.py`           | **新建** | B2         |                                                               |
| `tests/test_unified_factor.py`         | **新建** | B5         |                                                               |
| `tests/test_auto_batch_groups.py`      | **新建** | B3         |                                                               |
| `tests/test_pipeline_chunk.py`         | **新建** | A3         |                                                               |
| `docs/factor-unified-design.md`        | 已创建    | —          | 本文档                                                           |


---

## 11. 附录: MA5 因子迁移完整对比

```python
# ═══════════════════════════════════════════════════════════════════
# 迁移前: 3 处代码
# ═══════════════════════════════════════════════════════════════════

# ① factors/technical.py
@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date,
                                              count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df["close"], 5)
        return _trim_result(result, count)

# ② factor_batch/batch_engine.py — 硬编码注册
_BATCH_GROUPS["ma_ema"] = (
    compute_ma_ema_factors,
    ["ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
     "ema_5", "ema_10", "ema_12", "ema_20", "ema_26",
     "ema_120", "emac_5", "emac_10", ...],  # 27 个 name 手动列出
)

# ③ factor_batch/batch_engine.py — group 函数
def compute_ma_ema_factors(daily):
    close = daily["close"].values
    sym = daily["symbol"]
    factors = {}
    for w in [5, 10, 20, 60, 120]:
        factors[f"ma_{w}"] = rolling_mean(close, sym, w).values
    # ... ema, emac 同理
    return pd.DataFrame(factors)


# ═══════════════════════════════════════════════════════════════════
# 迁移后: 1 处代码
# ═══════════════════════════════════════════════════════════════════

@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(Factor):                                        # ← Factor
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    detail = "...(不变)..."
    params = {"window": 5}
    inputs = {"close": ("ohlcv", "close", "qfq")}              # ← 声明

    def evaluate(self, ctx):                                     # ← 唯一实现
        return rolling_mean(
            ctx["close"], ctx.group_labels, self.params["window"]
        ).values

# _BATCH_GROUPS 自动生成                                     ← 不再手写
# compute(symbol, end_date) 框架自动提供                       ← 删掉 compute 方法
# compute_batch(symbols, end_date) 框架自动提供                ← 删掉 compute_batch
```

同上方式迁移 MA10、MA20、MA60、MA120、EMA5、EMA10、... 等所有 OHLCV 派生因子。

---

## 12. 数值等价性验证

迁移后因子的 `evaluate(ctx)` 通过 `_group_rolling` (numba 内核) 计算，替代旧 `compute()` 中的 `indicators.*` (pandas rolling)。两者底层实现不同，必须逐因子验证数值一致性。

### 12.1 潜在差异来源


| 来源              | 旧实现 (pandas)                 | 新实现 (numba)             | 差异风险                     |
| --------------- | ---------------------------- | ----------------------- | ------------------------ |
| 滚动算法            | `pd.Series.rolling().mean()` | `_rolling_mean` 逐元素累加   | 浮点累加顺序不同 → `~1e-15` 级    |
| NaN 处理          | pandas 按 `min_periods` 蒙版    | numba 按 `minp` 蒙版       | 一致（已对齐参数）                |
| 分组边界            | `groupby().transform()`      | `gids` 数组逐行检测           | 一致（已对齐 `_get_group_ids`） |
| EWM 含 NaN       | pandas `ewm(ignore_na=True)` | numba 跳过 NaN 保留上一有效值    | 需逐因子验证                   |
| float64→float32 | 无（旧）                         | `_BatchCollector` 自动降精度 | ~1e-7 级，多数因子可忽略          |


### 12.2 验证流程

迁移一个因子后，必须运行以下验证，确认等价性方可提交：

**Step 1 — 单股对比（`compute` 路径）**

```python
# tests/test_factor_migration.py
import pandas as pd
import numpy as np

def verify_factor_equivalence(factor_name, symbols, dates, rtol=1e-5, atol=1e-6):
    """
    对比单个因子的旧 compute() vs 新 evaluate() 结果。

    返回: (passed, max_abs_diff, details)
    """
    from analysis_v2.factors import FactorRegistry

    f = FactorRegistry.get(factor_name)()

    diffs = []
    for sym in symbols[:20]:  # 抽 20 只
        for end_date in dates[-3:]:  # 最近 3 天
            # ① 旧路径：直接调原始 compute
            #    为排除迁移时误删代码风险，用 git stash 临时恢复旧代码运行
            old_result = _compute_legacy(factor_name, sym, end_date)

            # ② 新路径：Factor.evaluate() 通过 Factor.compute() 触发
            new_result = f.compute(sym, end_date=end_date)

            # ③ 对齐日期（新结果的 count 裁剪可能略有差异）
            common_idx = old_result.index.intersection(new_result.index)
            if len(common_idx) == 0:
                continue

            old_vals = old_result[common_idx].values
            new_vals = new_result[common_idx].values

            max_diff = np.nanmax(np.abs(old_vals - new_vals))
            diffs.append((sym, end_date, max_diff))

    max_abs = max(d[2] for d in diffs) if diffs else 0.0
    passed = max_abs < atol  # 绝对差 < 1e-6 判定通过

    return passed, max_abs, diffs
```

**Step 2 — 批量对比（batch 路径）**

```python
def verify_factor_batch_equivalence(factor_names, symbols, end_date, rtol=1e-5):
    """
    对比 batch 路径：旧 _BATCH_GROUPS 分组计算 vs 新 build_batch_groups() 自动分组计算。

    用相同的 input DataFrame 分别跑旧/新 group 函数，逐列 diff。
    """
    from analysis_v2.factor_batch.batch_engine import (
        _BATCH_GROUPS,
        build_batch_groups,
        _BatchCollector,
    )
    from analysis_v2.factor_batch.pipeline import _load_ohlcv, normalize_ohlcv

    daily = _load_ohlcv(DATA_DIR, symbols, end_date, end_date, "qfq")
    daily = normalize_ohlcv(daily)

    # 旧路径
    old_results = {}
    for group_name, (func, available) in _BATCH_GROUPS.items():
        needed = [c for c in available if c in factor_names]
        if not needed:
            continue
        group_df = func(daily)
        for col in needed:
            if col in group_df.columns:
                old_results[col] = group_df[col].values

    # 新路径
    auto_groups = build_batch_groups()
    new_results = {}
    for group_name, (func, available) in auto_groups.items():
        needed = [c for c in available if c in factor_names]
        if not needed:
            continue
        group_df = func(daily)
        for col in needed:
            if col in group_df.columns:
                new_results[col] = group_df[col].values

    # 对比
    diffs = {}
    for name in factor_names:
        if name in old_results and name in new_results:
            diffs[name] = np.nanmax(np.abs(old_results[name] - new_results[name]))

    return diffs
```

**Step 3 — 回归套件（批量迁移后）**

```bash
# 全量对比脚本（灰度期间每日用）
python scripts/verify_migration.py \
  --symbols test_set_100 \
  --dates 2025-01-01 2025-01-02 2025-01-03 \
  --factors ma_5,ma_10,ma_20,rsi_6,rsi_14,macd_dif,kdj_k,atr_14,... \
  --threshold 1e-5 \
  --report output/migration_diff_report.csv
```

### 12.3 分级验收标准


| 因子类型                     | 阈值 (`max_abs_diff`) | 原因                               |
| ------------------------ | ------------------- | -------------------------------- |
| MA/EMA/RSI/MACD/KDJ/BOLL | `< 1e-5`            | 简单累加/除法，pandas vs numba 差异极小     |
| ATR (含 HFQ fallback)     | `< 1e-4`            | True Range 含 max/min 多步运算，累积误差略大 |
| CCI/Skew/Kurt            | `< 5e-4`            | 涉及标准差/高阶矩，累加误差被放大                |
| EWM (含 NaN)              | `< 1e-3`            | numba EWM 对 NaN 的处理与 pandas 略有差异 |
| TRIX/MASS/AROON          | `< 1e-5`            | 组合指标，但底层是简单均值/EWM                |
| TA-Lib                   | `< 1e-5`            | 两个实现底层同源（都用 TA-Lib C 库）          |


**不通过的处理**：

1. `max_abs_diff` 超过阈值 → 排查 `_group_rolling` 内核实现是否与 pandas 语义匹配
2. `max_abs_diff` 可接受但 `mean_abs_diff` 偏高（如 30% 的数据点有 >1e-8 的 diff）→ 检查 NaN 蒙版是否一致
3. float32 降精度导致的 diff > 阈值 → 该因子标记 `precision_keep_float64=True`，_BatchCollector 中保留 float64

### 12.4 自动化验证的 CI 集成（无 `_compute_legacy`）

仓库不再保留迁移前的独立 `compute` 实现，因此 **CI 不依赖** `_compute_legacy` 逐点对齐。当前策略为三层可回归验证：

| 层级 | 内容 | 测试 / 脚本 |
|------|------|-------------|
| L1 | 同 mock 行情下 `compute` vs `compute_batch` 全序列（行业因子为 end_date 标量） | `tests/test_migration_equivalence.py`（冒烟默认；全量 `@pytest.mark.slow`） |
| L2 | `evaluate` vs `compute_batch_factors` 面板列 | `test_l2_evaluate_matches_compute_batch_factors`（抽样） |
| L3 | `evaluate` vs `batch_vector_engine` 引擎组（`ma_ema` / `atr` / `oscillators`） | `tests/test_migration_engine_eval.py`（`@pytest.mark.slow`） |

因子发现与 §12.3 阈值：`analysis_v2/factors/migration_scope.py`（`iter_implemented_factors()`，约 400 个 §6.2 已实现注册名，含 ⚠️ gs_quant / 财务立方体）。

若在本地需要与历史实现逐日 diff，可单独 `git checkout`/打 tag 恢复旧代码；勿将 `_compute_legacy` 写进主干 CI。

### 12.5 本地验证命令

```bash
# PR 冒烟（约 20 因子 × 各 tier 代表）
pytest tests/test_migration_equivalence.py -m "not slow" -v

# 全量 L1（~400 因子，较慢）
pytest tests/test_migration_equivalence.py -m slow -v

# L3 引擎组列对齐
pytest tests/test_migration_engine_eval.py -m slow -v

# CSV 报告：§6.2 已实现因子全集（默认 mock）
uv run python scripts/verify_migration.py \
  --scope implemented \
  --symbols 000001.SZ \
  --dates 2024-03-01 2024-03-15 \
  --report data_cache/tmp/migration_diff_report.csv

# 按数据层过滤
uv run python scripts/verify_migration.py \
  --scope implemented --input-tier ohlcv \
  --symbols 000001.SZ --dates 2024-03-15

# 仍支持手工指定因子列表（--scope default）
uv run python scripts/verify_migration.py \
  --factors ma_5,ma_10,rsi_14,macd_dif,atr_14,cci_20 \
  --report data_cache/tmp/migration_diff_report.csv
```

**独立 track 验收**（长期，不在单次 PR 内全量迁移）：

```bash
uv run python scripts/verify_migration.py --scope implemented --input-tier ohlcv
pytest tests/test_migration_equivalence.py -v
pytest tests/test_migration_track_scaffold.py  # skip 占位，见 §13
```

### 12.6 注意事项

- **迁移前保存旧快照**：迁移开始前 `git tag pre-factor-migration`，方便随时 diff
- **逐因子迁移，逐因子验证**：不要一批 60 个全部改完再验证——改一个，验证一个，提交一个
- **跨实现路径也需验证**：同一个因子通过 `compute()`（单股）和 `compute_batch()`（批量）算出的值也必须一致（这是 `Factor` 基类自动保证的，但仍需测试确认）
- **旧硬编码分组已收敛**：向量化入口已统一走 ``build_batch_groups()``；若再做 auto vs 引擎列级对比可仿照 ``test_ma5_evaluate_matches_ma_ema_engine_group``。
- **float32 降精度的影响**：如果某因子验证不通过但阈值接近（如 max_diff=1.2e-5 vs threshold=1e-5），首先检查是否 float32 导致。可临时用 float64 重跑确认。

---

## 13. 附录：按文件迁移 Checklist

> **快照日期**：2026-05-20（由 `FactorRegistry` + `migration_scope.iter_implemented_factors()` 自动统计，合入前请重跑下方命令刷新。）  
> **统计口径**：`implemented` = 在 `iter_implemented_factors()` 内；`real_evaluate` = 有 `inputs` 且非 `_eval_fallback` / 非 `ComputeFallbackFactor`。  
> **独立 track**：qlib / 日内 / custom / ai_gen **不做**统一 `Factor.evaluate` 迁移（见 §13.6）。  
> **L1 OHLCV 验收（mock）**：`verify_migration --scope implemented --input-tier ohlcv` → **269 pass / 0 fail / 22 skip**（`000001.SZ`，`2024-03-15`，`count=120`）。

### 13.0 图例

| 符号 / 列 | 含义 |
|-----------|------|
| `[x]` / `[ ]` | 文件级任务完成 / 待办 |
| `done` | 该文件（或类目）注册因子已全部进入 `iter_implemented` |
| `partial` | 部分因子已实现 |
| `todo` | 统一迁移 track 下尚无实现因子 |
| `out-of-scope` | 独立实现，不纳入 §6.2 验收 |
| `track=unified` | 目标：真 `inputs` + 向量化 `evaluate` + Phase1 可分组 |
| `track=independent` | 保留自有 `compute` / qlib / 日内管线 |

**刷新统计（维护者本地执行）**：

```bash
uv run python -c "
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.migration_scope import iter_implemented_factors
print('registry', len(FactorRegistry.list_factors()))
print('implemented', len(list(iter_implemented_factors())))
"
```

**快照摘要**：注册 **1179** · 已实现 **398** · 统一迁移待办（不含独立 track）约 **350+** 注册名。  
全 scope L1（mock 单日）：**321 pass / 2 fail / 1 error / 74 skip**（fail 为 valuation 混合口径 `capitalization` / `circulating_cap`，非 OHLCV）。

---

### 13.1 全量一览（CSV）

```csv
file,priority,track,status,total,implemented,pending,eval_fallback,compute_fallback,real_evaluate,notes
technical.py,P0,unified,partial,54,51,3,0,0,51,§6.2；别名 macd/kdj/boll 非 canonical 未进 scope
momentum.py,P0,unified,partial,25,24,1,0,1,24,§6.2；模块内 1×ComputeFallback
volume.py,P0,unified,done,23,23,0,0,0,23,§6.2 已完成
volatility_extended.py,P0,unified,done,9,9,0,0,0,9,§6.2 已完成
factory.py (talib),P1,unified,done,91,91,0,0,0,91,按 category=talib 统计
candlestick.py,P1,unified,done,6,6,0,0,0,6,§6.2 已完成
price_position.py,P1,unified,done,6,6,0,0,0,6,§6.2 已完成
money_flow.py,P1,unified,done,6,6,0,0,0,6,§6.2 已完成
return_derived.py,P1,unified,done,7,7,0,0,0,7,§6.2 已完成
gs_quant (category),P1,unified,partial,25,10,15,0,15,10,10 滚动向量化；15 全样本 ComputeFallback（设计）
volume_extended.py,P1,unified,done,2,2,0,0,0,2,
macro_beta.py,P1,unified,todo,5,0,5,0,0,0,非 Factor 体系
style_value.py,P2,unified,done,11,11,0,0,0,11,§6.2 已完成
financials.py,P2,unified,partial,79,21,58,58,0,21,立方体族 21 + backlog 58×_eval_fallback
style_quality.py,P2,unified,todo,53,0,53,53,0,0,migration_scope 排除
style_growth.py,P2,unified,todo,4,0,4,0,4,0,
barra.py,P2,unified,todo,15,0,15,0,0,15,真 evaluate；migration_scope 排除
guosheng.py,P2,unified,todo,55,0,55,47,0,8,8 真 evaluate + 47×_eval_fallback
commercial/financial_ratios.py,P2,unified,todo,13,0,13,13,0,0,
commercial/financial_ratios_extra.py,P2,unified,partial,15,10,5,4,0,11,
commercial/financial_ratios_3.py,P2,unified,todo,3,0,3,3,0,0,
commercial/missing_factors.py,P2,unified,todo,3,0,3,3,0,0,
commercial/analyst_forecast_factors.py,P2,unified,todo,3,0,3,3,0,0,
commercial/risk_extra.py,P2,unified,todo,3,0,3,3,0,0,含 relative_strength
industry.py (category),P3,unified,done,28,28,0,0,0,28,按 category=industry
sentiment.py,P3,unified,done,14,14,0,0,0,14,§6.2 已完成
macro.py,P3,unified,partial,6,5,1,0,6,0,shibor_beta 等待办
signal_factors.py,P3,unified,todo,25,0,25,0,25,0,
northbound.py,P3,unified,todo,4,0,4,0,4,0,需 Layer D 立方体
news_factors.py,P3,unified,todo,14,0,14,14,0,0,
news_sentiment_factor.py,P3,unified,todo,2,0,2,0,2,0,
risk.py,other,unified,todo,12,0,12,0,0,12,migration_scope 排除
events.py,other,unified,todo,7,0,7,7,0,0,
analyst.py,other,unified,todo,2,0,2,0,2,0,
trend_efficiency.py,other,unified,todo,3,0,3,3,0,0,
alpha101 (category),P4,expression,todo,101,0,101,0,101,0,表达式引擎
alpha191 (category),P4,expression,todo,191,0,191,0,191,0,表达式引擎
qlib_alpha.py,—,independent,out-of-scope,292,0,292,0,292,0,不做统一迁移
qlib_factors.py,—,independent,out-of-scope,94,0,94,0,94,0,不做统一迁移
intraday_*.py (6 files),—,independent,out-of-scope,27,0,27,0,27,0,暂不做日频缓存
custom.py,—,independent,out-of-scope,5,0,5,0,5,0,独立实现
ai_gen_factors.py,—,independent,out-of-scope,28,0,28,0,28,0,独立实现
```

---

### 13.1.1 OHLCV 层 L1 验收（2026-05-20）

```bash
uv run python scripts/verify_migration.py \
  --scope implemented --input-tier ohlcv \
  --symbols 000001.SZ --dates 2024-03-15
# 期望: summary fail=0 error=0（skip≈22 为 mock 无有效点，可接受）
```

**代码修复摘要**（`compute` vs `compute_batch` 对齐）：

- `IndicatorFactor.compute_batch` → 按票 `FactorBase.compute_batch`（与 talib 单票路径一致）
- `VectorBatchBridgedFactor.compute_batch` → 同上（`kdj_*` / `macd_*` 子列）
- `Factor.compute_batch` → 对 `count` 做 `tail` 截断（与单票 `compute` 一致）
- `migration_mocks.batch_series_for_symbol` → 多输出 talib（`dif_000001.SZ`）列名解析
- `TurnoverRatioFactor.compute_batch` → 走自定义 `compute` 批量路径

---

### 13.2 P1 收尾（统一 track）

#### `gs_quant`（10/25 在 `iter_implemented`）

- [x] 滚动类（`gs_volatility` 等 10）`Factor` + `evaluate` + L1 OHLCV 验收通过
- [x] 全样本类（15）`ComputeFallbackFactor` — **不进入** `iter_implemented`（按设计）
- [ ] 全样本类业务核对（可选，非 L1 门禁）

#### `macro_beta.py`（0/5）

- [ ] 评估是否并入 `Factor` 或保持独立 `FactorBase` 模块
- [ ] 若并入：补 `inputs` + `evaluate` 或明确仅 Phase2
- [ ] 纳入或排除 `migration_scope` 并文档化

#### `macro.py`（5/6）

- [x] 广播类 `MacroFactorBase.evaluate`（5）
- [ ] `shibor_beta`：由 `ComputeFallbackFactor` 迁为真 `evaluate` 或登记为永久 Phase2
- [ ] L1 验收

#### 跨文件遗留（P1）

| 因子名 | 所在文件 | 待办 |
|--------|----------|------|
| `relative_strength` | `commercial/risk_extra.py` | [ ] 补 `inputs` 或保留 `legacy_factor_delegate` 并文档化 |
| `factor_momentum` | `custom.py` | [ ] **独立 track**（见 §13.6），不纳入统一迁移 |

---

### 13.3 P2 财务 / 风格（统一 track）

#### `financials.py`（21/79 partial）

- [x] 立方体直通 / TTM 族（`financial_cube_bases`）21 个
- [ ] 其余 **58** 个：`evaluate=_eval_fallback` → 补 `inputs`（`cube_financial_specs.FINANCIAL_FACTOR_CUBE_BACKLOG`）
- [ ] `pub_date` ffill 无未来函数回归（灰度 Phase3）
- [ ] 全部进入 `iter_implemented_factors`
- [ ] `verify_migration.py --input-tier financial`

#### `style_quality.py`（0/53）

- [ ] 从 `migration_scope.EXCLUDED_CATEGORIES` 移除 `style_quality`（若要做 Phase1）
- [ ] **53** 个：已有 `inputs` 但 `_eval_fallback` → 真 `evaluate`（财务立方体列）
- [ ] L1 / 立方体字段对齐

#### `style_growth.py`（0/4）

- [ ] **4** 个 `ComputeFallbackFactor` → `inputs` + 真 `evaluate`
- [ ] 类目 scope 决策 + 验收

#### `barra.py`（0/15，15×真 evaluate）

- [ ] 从 `EXCLUDED_CATEGORIES` 移除 `barra`（或单独 `INCLUDED`）
- [ ] 15 个已实现 `evaluate` → 接入 `iter_implemented` + Phase1 分组冒烟
- [ ] 与旧 `compute_batch` 数值对比

#### `guosheng.py`（0/55）

- [ ] **8** 个真 `evaluate` → 进 `iter_implemented`
- [ ] **47** 个 `_eval_fallback` → 补立方体 / OHLCV `inputs` + 真 `evaluate`
- [ ] scope 决策（当前排除 `guosheng`）

#### `commercial/*.py`

| 文件 | 进度 | 文件级 Checklist |
|------|------|------------------|
| `financial_ratios.py` | 0/13 | [ ] 13×`_eval_fallback` → `inputs` + 真 `evaluate` |
| `financial_ratios_extra.py` | 10/15 | [x] 10 已实现 · [ ] 剩余 5 + 4×`_eval_fallback` 清理 |
| `financial_ratios_3.py` | 0/3 | [ ] 同上 |
| `missing_factors.py` | 0/3 | [ ] 同上 |
| `analyst_forecast_factors.py` | 0/3 | [ ] 同上 |
| `risk_extra.py` | 0/3 | [ ] 同上 · [ ] `relative_strength` |

---

### 13.4 P3 与其它（统一 track）

#### 已完成（文件级）

- [x] `industry.py`（category=industry，28/28）
- [x] `sentiment.py`（14/14）

#### `signal_factors.py`（0/25）

- [ ] **25**×`ComputeFallbackFactor` → 统一 `inputs` 路径或明确永久 Phase2
- [ ] 验收策略（可能仅 Phase2）

#### `northbound.py`（0/4）

- [ ] `data_cube` Layer D（`SUBKEY_SENTIMENT_NORTH`）对齐
- [ ] **4** 个 fallback → 真 `evaluate`

#### `news_factors.py`（0/14）· `news_sentiment_factor.py`（0/2）

- [ ] 新闻源 / 对齐规则文档化
- [ ] **16** 个因子：`inputs` + 真 `evaluate` 或划为独立 track

#### `risk.py`（0/12）· `events.py`（0/7）· `analyst.py`（0/2）· `trend_efficiency.py`（0/3）

- [ ] 是否纳入 `INCLUDED_CATEGORIES` 产品决策
- [ ] 按文件批量替换 `_eval_fallback` / `ComputeFallbackFactor`

#### `alpha101` / `alpha191`（P4，表达式 track，0/292）

- [ ] 表达式引擎与 batch pipeline 契约（非 OHLCV 统一迁移）
- [ ] 不进入 `iter_implemented_factors`（除非单独扩展 scope）

---

### 13.5 P0 已完成与零星 partial（核对用）

| 文件 | 进度 | 文件级 | L1 OHLCV |
|------|------|--------|----------|
| `volume.py` | 23/23 | [x] | [x] |
| `volatility_extended.py` | 9/9 | [x] | [x] |
| `candlestick.py` | 6/6 | [x] | [x] |
| `price_position.py` | 6/6 | [x] | [x] |
| `money_flow.py` | 6/6 | [x] | [x] |
| `return_derived.py` | 7/7 | [x] | [x] |
| `factory.py (talib)` | 91/91 | [x] | [x] |
| `style_value.py` | 11/11 | [x] | [x]（`turnover_ratio` 已对齐） |
| `momentum.py` | 24/25 | [x] 模块内主体 · [ ] 1×`ComputeFallback` | [x] |
| `technical.py` | 51/54 | [x] 主体 · [ ] 别名 `macd`/`kdj`/`boll` | [x] |

---

### 13.6 独立实现（不做统一迁移）

> 产品决策：**不**接入 `build_batch_groups()` / 财务立方体统一 `evaluate`；维持 qlib、日内、custom、ai_gen 自有路径。

#### `qlib_alpha.py` + `qlib_factors.py`（386）

- [x] 保持 `ComputeFallbackFactor` + qlib 自有实现
- [ ] 文档：与 `factor_batch` 流水线边界（Phase2 only / 单独命令）
- [ ] 禁止误加入 `migration_scope.INCLUDED`

#### `intraday_*.py`（27，6 个文件）

- [x] 暂不建设日频因子缓存 / OHLCV 立方体扩展
- [ ] 独立日内管线设计（若需要）单独立项
- [ ] 注册表类目 `intraday` 保持 `EXCLUDED`

#### `custom.py`（5）

- [x] 独立实现（含 `factor_momentum`）
- [ ] 与统一因子注册隔离说明

#### `ai_gen_factors.py`（28）

- [x] 独立实现 / 生成链路
- [ ] 挖掘产物回写规范（champion / expression 另表）

---

### 13.7 横切任务（所有 unified 文件完成后勾选）

- [x] OHLCV 层 L1：`verify_migration --input-tier ohlcv` **0 fail**（2026-05-20）
- [ ] `panel_batch_compute.py` 调用方收口（`commercial_compare` 等）→ 可删
- [ ] `legacy_factor_delegate` 范围收缩至明确清单
- [ ] `ComputeFallbackFactor` 仅保留 qlib / 日内 / 永久 Phase2 清单
- [ ] CLI：`analysis-v2 factor-batch compare`（§7.2 灰度）
- [ ] Gray Phase 0–4 执行记录
- [ ] `git tag pre-factor-migration`（若尚未打）

---

### 13.8 单文件任务模板（复制到 PR 描述）

```markdown
### 迁移：<文件名>

- [ ] 补全 `inputs`（列名对齐 `data_cube._merge_financial_tables`）
- [ ] `evaluate` 真向量化（移除 `_eval_fallback`）
- [ ] `migration_scope` 纳入 `iter_implemented_factors`
- [ ] `pytest tests/test_migration_equivalence.py -k <因子名> -v`
- [ ] `uv run python scripts/verify_migration.py --factors <列表> --report ...`
```

