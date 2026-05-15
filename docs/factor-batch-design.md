# factor_batch — 因子离线批量计算

## 1. 目标

从行情数据到因子值的一份可维护实现。解决现有 `factor_compute/` 的三个核心问题：

| 问题 | 现状 | 目标 |
|------|------|------|
| `_compute_batch_factors` 三份拷贝 | `computer.py`, `backfill.py`, `commercial_compare.py` 各实现一遍 | 唯一实现 |
| `compute→store` 流水线四份拷贝 | `runner.py`, `backfill.py(x2)`, `recompute.py` | 一个 `run()` |
| CLI 18 个子命令 | 运行/回填/补算各一套命令 | 一个 `run` 入口 |

## 2. 包结构

```
analysis_v2/factor_batch/
├── __init__.py          # 公开: run(), BatchConfig, BatchResult
├── types.py             # BatchConfig, BatchResult, FactorGroup (数据类)
├── config.py            # 默认值、因子分类映射、因子组注册表
├── data_normalize.py    # 输入数据归一化 (列名/单位/symbol/日期去重)
├── batch_engine.py      # 向量化因子的唯一实现 (分 group 函数)
├── pipeline.py          # run() 主流水线 (~250行)
└── cli.py               # CLI 适配器 (~30行)
```

**不包含**（留在旧代码 / 其他包）：
- 因子评估 / IC 分析 → `evaluation/`
- 商业数据对比 → `evaluation/`
- 因子审计 → `factor_compute/audit.py`

**包含在 CLI 层**（`cli.py`）：
- 进程隔离模式 (`--isolate`)
- 后台模式 (`--background`)

## 3. 架构

### 3.1 二路径模型 + 6 文件组

因子天然属于两条计算路径，基于所需数据源分类。进程启动时通过 `FactorRegistry.get(f).category` 分类一次（共 33 个 category，~1173 个因子）。

```
因子 ~1173 (33 category)
    │
    ├── 路径 A: 向量化 (纯 OHLCV 派生) → 1 个文件
    │   technical(102) volume(25) momentum(27) volatility(9) return_derived(7)
    │   talib(91) candlestick(6) price_position(6) trend_efficiency(3)
    │   money_flow(6) gs_quant(25)
    │   → ~307 个因子
    │   → 一次加载 OHLCV，Numba group-rolling 一次过
    │   → 输出: factors.parquet
    │
    └── 路径 B: 逐因子 (需外部数据) → 5 个文件
        ├── financial (225): financial(111) quality(53) growth(6) guosheng(55)
        ├── valuation (55):  valuation(12) industry(28) barra(15)
        ├── sentiment (68):  sentiment(18) northbound(4) news(14) events(7) signal(25)
        ├── alpha (443):     qlib(94) alpha101(101) alpha191(191) ai_gen(28)
        │                    champion(10) expression(15) custom(4)
        └── macro (48):      macro(34) risk_factors(14)
        → 按文件组 × 逐日期并发计算
        → SessionDataSource 预加载一次

    + raw_ 数据展开 (从数据源拉维度列: valuation/daily/industry/...)
    + 表达式因子 (从已有因子值计算新因子)

    → 每日期目录下 6~7 个 parquet 文件
```

### 3.2 调用层级

```
CLI (factor-batch run)
  │
  ▼
pipeline.run(BatchConfig)
  │
  ├─ Phase 0: 初始化 & 数据归一化
  │    ├─ data_normalize.normalize_ohlcv()
  │    ├─ config.classify_factors()        # 一次性分类
  │    └─ config.resolve_trading_dates()   # DuckDB 查交易日
  │
  ├─ Phase 1: 路径 A — 向量化因子
  │    ├─ load_ohlcv(symbols, start, end)  # 1次IO
  │    └─ batch_engine.compute_batch_factors(daily, requested)
  │         ├─ compute_ma_ema_factors()
  │         ├─ compute_oscillator_factors()   # RSI/MACD/KDJ/Boll
  │         ├─ compute_volume_price_factors() # VOL/VROC/VSTD/VEMA/...
  │         ├─ compute_trend_factors()        # BIAS/ROC/Momentum/CCI
  │         ├─ compute_stat_factors()         # sharpe/skew/kurt
  │         ├─ compute_talib_factors()        # TA-Lib 等效
  │         └─ ...  (共 ~15 个 group 函数)
  │
  ├─ Phase 2: 路径 B — 按类别逐因子
  │    ├─ SessionDataSource.preload(symbols, end_date)
  │    └─ for category in categories_B:
  │         for date in dates:
  │           FactorRegistry.compute_factors_batch(cat_factors, symbols, date)
  │           → merge_and_write(date, result, category=cat_name)
  │
  ├─ Phase 3: raw_ 数据展开 + 表达式因子
  │    ├─ raw_formatter.format_raw_data(date, symbols)
  │    └─ expr_engine.evaluate_expressions(factor_df, expressions)
  │
  └─ Phase 4: 最终合并 & 归一化
       ├─ 按 FACTOR_CATEGORY_FILE_MAP 分流写入
       ├─ 列排序: [date, symbol] + factor_cols(sorted)
       ├─ 类型归一: date=str, symbol=str, factor=float64
       └─ 全空列过滤
```

## 4. 核心接口

```python
@dataclass
class BatchConfig:
    # ── 必需 ──
    symbols:     list[str]                   # 股票池
    start_date:  str                         # "2024-01-01"
    end_date:    str                         # "2024-12-31" (相同=单日)

    # ── 可选 ──
    factors:      list[str] | None = None    # None = 全量因子
    categories:   list[str] | None = None    # 按 category 过滤
    data_dir:     str | None = None          # OHLCV 目录, 默认 CACHE_DIR/market_data
    output_dir:   str | None = None          # 因子输出目录, 默认 FACTOR_CACHE_DIR
    adjust:       str = "qfq"                # 复权类型
    lookback_days: int = 365                 # 回溯天数
    workers:      int = 1                    # 路径 B 并发度 (ThreadPool)
    force:        bool = False               # 覆盖已有
    postprocess:  dict | None = None         # {"winsorize":True, "neutralize":True, ...}
    retries:      int = 0                    # 每日期失败重试


@dataclass
class BatchResult:
    status:              str    # "ok" | "partial" | "error"
    dates_total:         int
    dates_processed:     int
    dates_skipped:       int    # 已有完整数据
    dates_failed:        int
    factors_total:       int
    factors_batch:       int    # 路径 A
    factors_individual:  int    # 路径 B
    factors_raw:         int    # raw_ 展开列数
    factors_expr:        int    # 表达式因子数
    rows_written:        int
    peak_memory_mb:      float
    elapsed_seconds:     float
    errors:              list[str]

    # 按阶段耗时
    phase_timings: dict[str, float]  # {"load": 32.1, "batch": 180.5, "individual": 420.3, ...}

    # 按类别明细 (路径 B)
    category_results: list[dict]  # [{category: "fundamental", dates: 250, ok: 248, fail: 2}, ...]


def run(config: BatchConfig) -> BatchResult:
    """统一入口。自动识别单日 / 批量模式。"""
```

## 5. batch_engine.py — 按因子组分块

核心思路：不再是一个 800 行的函数，按因子族拆分为独立的 group 函数。每个 group 函数签名统一：

```python
from typing import Callable

FactorGroupFn = Callable[[pd.DataFrame], pd.DataFrame]
# 输入: daily[date, symbol, OHLCV...]
# 输出: 该 group 产生的因子列 (不加 date/symbol)


_BATCH_GROUPS: dict[str, tuple[FactorGroupFn, list[str]]] = {
    "ma_ema":          (compute_ma_ema_factors,        ["ma_5","ma_10",...]),   # ~20
    "oscillators":     (compute_oscillator_factors,    ["rsi_6","macd_dif",...]), # ~15
    "atr":             (compute_atr_factors,           ["atr_14","ATR14_raw",...]), # ~6
    "bollinger":       (compute_bollinger_factors,     ["boll_up","boll_width"]), # ~6
    "trend":           (compute_trend_factors,         ["bias_5","roc_6","momentum_10",...]), # ~25
    "vol_price":       (compute_volume_price_factors,  ["vol_5","VROC6","VSTD10",...]), # ~40
    "ar_br_psy_vr":    (compute_arb_psy_vr_factors,    ["ar","br","psy","vr",...]), # ~10
    "wvad_vdiff_cr":   (compute_wvad_vdiff_cr_factors, ["wvad","VDIFF","CR20",...]), # ~15
    "tri x mass":      (compute_trix_mass_factors,     ["trix_5","mass",...]),   # ~7
    "statistics":      (compute_stat_factors,          ["sharpe_ratio_20","skewness_20",...]), # ~12
    "candlestick":     (compute_candlestick_factors,   ["body_ratio","upper_shadow_ratio",...]), # ~6
    "price_position":  (compute_price_position_factors,["percentile_20","max_drawdown_20",...]), # ~8
    "money_flow":      (compute_money_flow_factors,    ["cmf_20","force_index","vwap",...]), # ~8
    "aroon_rsrs":      (compute_aroon_rsrs_factors,    ["aroon_up_25","zscore",...]), # ~5
    "talib":           (compute_talib_factors,         ["talib_SMA_5","talib_RSI_14",...]), # ~80
    "gs_quant":        (compute_gs_quant_factors,      ["gs_volatility","gs_cagr",...]), # ~10
}


def compute_batch_factors(
    daily: pd.DataFrame,
    requested: Iterable[str],
) -> pd.DataFrame:
    """唯一向量化因子入口。

    根据 requested 自动选择需要执行的 group 函数。
    用 _BatchCollector 延迟 concat 避免 pandas 碎片化。
    """
    collector = _BatchCollector(daily[["date", "symbol"]])

    for group_name, (func, available) in _BATCH_GROUPS.items():
        needed = [c for c in available if c in requested]
        if not needed:
            continue
        group_result = func(daily)  # 返回该组所有因子列
        for col in needed:
            if col in group_result.columns:
                collector[col] = group_result[col]

    # 别名映射
    _apply_alias_map(collector, requested)

    return collector.build()
```

### 每个 group 函数的内部实现方式

根据因子复杂度选择不同调用路径：

| Group | 实现方式 | ~行数 |
|--------|----------|-------|
| ma_ema | `_group_rolling.rolling_mean/ewm` | 30 |
| oscillators | `factors/batch_compute.compute_rsi/macd/kdj` | 50 |
| atr | `batch_compute.compute_atr` + HFQ fallback | 70 |
| bollinger | `batch_compute.compute_boll` | 15 |
| trend | `batch_compute.compute_bias/roc/cci/momentum` | 60 |
| vol_price | `_group_rolling.*` 内联 (大量 rolling 运算) | 120 |
| ar_br_psy_vr | `_group_rolling.*` + `groupby.apply` | 50 |
| wvad_vdiff_cr | `_group_rolling.*` + `groupby.apply` | 80 |
| trix_mass | `_group_rolling.rolling_ewm/mean/sum` | 40 |
| statistics | `_group_rolling.rolling_skew/kurt/var/std` | 50 |
| candlestick | `batch_compute.compute_candlestick` | 15 |
| price_position | `batch_compute.compute_percentile/distance_*` | 30 |
| money_flow | `batch_compute.compute_cmf/force_index/vwap` | 25 |
| aroon_rsrs | `batch_compute.compute_aroon/beta/zscore` | 25 |
| talib | 单次 `groupby` + TA-Lib 批量调用 | 130 |
| gs_quant | `_group_rolling.*` 内联 | 30 |

**好处**：加新因子 = 加新 group 函数 + 注册列名到 `_BATCH_GROUPS`，不动已有逻辑。

## 6. 数据归一化 (`data_normalize.py`)

### 6.1 输入归一化 (加载 OHLCV 后)

```python
def normalize_ohlcv(daily: pd.DataFrame, volume_scale: float = 100) -> pd.DataFrame:
    """强制归一化输入数据：

    1. 列名统一:
       vol → volume  (backfill.py:96-107)
       缺失列补 NaN   (computer.py:1062)

    2. 单位统一:
       volume 手 → 股 (* VOLUME_SCALE_FACTOR)  (computer.py:1068)

    3. symbol 格式统一:
       normalize_symbol().lower()  (backfill.py:84)

    4. adjust 值统一:
       小写 + ""/"none" → "qfq"  (backfill.py:68-71)

    5. 去重:
       drop_duplicates(subset=[symbol, date, adjust])  (computer.py:1033)

    6. 排序:
       sort_values(["symbol", "date"])

    7. turnover_rate 链:
       turnover_rate > turnover*100 > volume/outstanding_share*100 > volume
       (computer.py:1321; backfill.py:122)
    """

def resolve_trading_dates(data_dir: str, start: str, end: str) -> list[str]:
    """DuckDB 查实际交易日 (recompute.py:307)"""
```

### 6.2 输出归一化 (写入 parquet 前)

```python
def normalize_output(df: pd.DataFrame) -> pd.DataFrame:
    """统一写入格式:

    1. 列顺序: [date, symbol] + sorted(factor_cols)
    2. dtype 强制:
       date → str (YYYY-MM-DD)
       symbol → str (小写)
       factor → float64

    3. 去重列: df.loc[:, ~df.columns.duplicated(keep="last")]

    4. 全空列过滤: 删除 all-NaN 列 (computer.py:950)

    5. 按 FACTOR_CATEGORY_FILE_MAP 分文件
       (runner.py:392-416)
    """
```

## 7. 路径 B 按 file group 分批

不是按原始 category 写文件，而是通过一个映射表将 33 个 category 合并为 5 个文件组。

### 7.1 分类来源

`FactorRegistry` 中每个因子通过 `FactorBase.category` 属性标记类别（自由字符串，无枚举）。运行时 `FactorRegistry.list_categories()` 收集全部唯一值，当前共 33 个：

```
alpha191(191)  alpha101(101)  qlib(94)        talib(91)
technical(102) financial(111)  quality(53)     guosheng(55)
macro(34)      ai_gen(28)      industry(28)    intraday(27)
momentum(27)   volume(25)      gs_quant(25)    signal(25)
sentiment(18)  barra(15)       expression(15)  news(14)
risk_factors(14)  valuation(12)  champion(10)  volatility(9)
events(7)      return_derived(7)  candlestick(6)  growth(6)
money_flow(6)  price_position(6)  custom(4)    northbound(4)
trend_efficiency(3)
```

### 7.2 category → file group 映射

```python
# config.py
# 路径 A 的 category 不在此表——走硬编码 (技术/量价类排他性判断)
# 路径 B 的 category 按数据源依赖合并为 5 个文件组

CATEGORY_TO_FILE_GROUP: dict[str, str] = {
    # ── financial_statement: 需 get_financial() / get_finance_indicators() ──
    "financial":    "financial",
    "quality":      "financial",
    "growth":       "financial",
    "guosheng":     "financial",

    # ── valuation: 需 get_valuation() / get_stock_industry() ──
    "valuation":    "valuation",
    "industry":     "valuation",
    "barra":        "valuation",

    # ── sentiment: 需 get_north_money_holdings / news / events / money_flow ──
    "sentiment":    "sentiment",
    "northbound":   "sentiment",
    "news":         "sentiment",
    "events":       "sentiment",
    "signal":       "sentiment",

    # ── alpha: qlib 体系 + AI 生成 + 冠军因子 ──
    "qlib":         "alpha",
    "alpha101":     "alpha",
    "alpha191":     "alpha",
    "ai_gen":       "alpha",
    "champion":     "alpha",
    "expression":   "alpha",
    "custom":       "alpha",

    # ── macro: 宏观 + 风险 ──
    "macro":        "macro",
    "risk_factors": "macro",
}
# "intraday" — 默认排除 (exclude_categories)
```


### 7.3 运行时分类

```python
from analysis_v2.factors import FactorRegistry

BATCH_CATEGORIES = {"technical", "volume", "momentum", "volatility",
                    "return_derived", "talib", "candlestick",
                    "price_position", "trend_efficiency", "money_flow",
                    "gs_quant"}


def classify_factors(factor_names: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """一次分类，复用全程。

    Returns:
        batch_factors: 路径 A 因子列表
        file_groups: 路径 B {file_group: [factor_names]}
    """
    batch: list[str] = []
    groups: dict[str, list[str]] = {}

    for name in factor_names:
        try:
            f = FactorRegistry.get(name)
        except ValueError:
            continue
        cat = f.category
        if not cat:
            continue

        if cat in BATCH_CATEGORIES:
            batch.append(name)
        else:
            fg = CATEGORY_TO_FILE_GROUP.get(cat, "other")
            groups.setdefault(fg, []).append(name)

    return batch, groups
```


### 7.4 pipeline 执行

```python
# Phase 2: for each file group, compute all dates
batch_factors, file_groups = classify_factors(individual_names)

for fg_name, fg_factors in file_groups.items():
    for date in dates:
        result = FactorRegistry.compute_factors_batch(fg_factors, symbols, date)
        merged = _merge_results(result, date, symbols)
        store.merge_and_write(date, merged, category=fg_name)
```


### 7.5 输出文件结构（每日期目录）

```
data_cache/factors/2025/2025-05-15/
    factors.parquet              # 路径 A (~307) + raw_ + expr
    factors_financial.parquet    # financial + quality + growth + guosheng (~225)
    factors_valuation.parquet    # valuation + industry + barra (~55)
    factors_sentiment.parquet    # sentiment + northbound + news + events + signal (~68)
    factors_alpha.parquet        # qlib + alpha101/191 + ai_gen + champion + expr (~443)
    factors_macro.parquet        # macro + risk_factors (~48)
    factors_other.parquet        # 兜底: 未映射的 category
```


### 7.6 扩展性

加一个新 category 只需在一处改代码：

```python
# 新类别 "dividend" → 属于 financial 文件组
CATEGORY_TO_FILE_GROUP["dividend"] = "financial"
```

不写死因子名，不修改 pipeline 逻辑。

## 8. 全部优化继承清单

从现有 `factor_compute/` 提取，全部在新包中复用。

### 8.1 性能关键 (Tier 1)

| # | 来源 | 优化 | 作用 |
|---|------|------|------|
| 1 | `computer.py:548` | `_BatchCollector` 延迟 concat | 避免 pandas 碎片化; 所有列赋值收集到 dict 后一次性 `pd.concat` |
| 2 | `_group_rolling.py:28` | Numba `@njit(cache=True)` + pandas fallback | 首次编译后秒级启动; 无 numba 时退化到 groupby+transform |
| 3 | `_group_rolling.py:508` | EWM NaN fallback | Numba EWM 遇到 NaN 自动切 pandas |
| 4 | `computer.py:2088` | TA-Lib 单次 groupby 批量 | 一次 groupby 算全部 talib 因子，消除逐因子 dispatch |
| 5 | `computer.py:1007` | Dict/DataFrame 双形态处理 | `ds.get_stock_daily()` 返回 dict 或 DataFrame 都能正确处理 |
| 6 | `computer.py:1068` | Volume 缩放因子 | volume × 100 统一股 vs 手 |
| 7 | `computer.py:2225` | 表达式因子 on batch | 表达式因子直接在 batch 结果 df 上求值，免取数 |
| 8 | `computer.py:1831` | 别名统一映射 | `_ALIAS_MAP` + `FactorRegistry.get_aliases()` 自动生成商业列名 |

### 8.2 正确性关键 (Tier 1)

| # | 来源 | 优化 | 作用 |
|---|------|------|------|
| 9 | `computer.py:36` | `_BATCH_COMPUTABLE_FACTORS` allow-list | O(1) 判断因子走哪条路径; 防止 NaN 覆盖有效缓存数据 |
| 10 | `computer.py:1226` | ATR HFQ 回退 | 商业数据用 hfq 算 ATR; qfq 回退自动填充 |
| 11 | `computer.py:657` | 交易日校验 + 退避 | 非交易日自动退到前一交易日 |
| 12 | `computer.py:684` | symbol 校验 | 检查股票在 market_data 缓存中是否存在 |
| 13 | `computer.py:2314` | Size 衍生因子正交化 | `cube_of_size` / `non_linear_size` 需要截面 OLS 正交化 |
| 14 | `computer.py:2022` | `_merge_results` 多/单列检测 | 兼容 FactorRegistry 不同输出格式 |
| 15 | `backfill.py:68` | adjust 列标准化 | 小写 + ""/"none"→qfq |

### 8.3 数据完整性 (Tier 1)

| # | 来源 | 优化 | 作用 |
|---|------|------|------|
| 16 | `computer.py:950` | 全空列过滤 | 写 parquet 前删掉 all-NaN 垃圾列 |
| 17 | `computer.py:1033` | 日线去重 | `drop_duplicates(subset=[symbol,date,adjust])` |
| 18 | `backfill.py:96` | `vol`→`volume` 列名统一 | 兼容历史数据格式 |
| 19 | `backfill.py:84` | symbol 标准化 | `normalize_symbol().lower()` |
| 20 | `backfill.py:73` | 循环内 symbol 预过滤 | 加载 parquet segment 时提前过滤，减少内存 |
| 21 | `backfill.py:592` | 列别名检测 + 智能合并 | 大小写/分隔符变体自动识别为同一列 |
| 22 | `recompute.py:56` | Parquet stats NaN 检测 | 零读取检测 all-NaN 列 |
| 23 | `recompute.py:100` | 损坏 parquet 处理 | 读 schema 失败时自动 rename 为 `.corrupted.*` |

### 8.4 健壮性 (Tier 2)

| # | 来源 | 优化 | 作用 |
|---|------|------|------|
| 24 | `computer.py:795` | 重试 + `gc.collect()` | 内存不足时回收重试 |
| 25 | `backfill.py:572` | 文件锁机制 | 防并发写冲突; 300s 过期自动释放 |
| 26 | `backfill.py:676` | 空因子文件预创建 | 先建 date+symbol 壳，后续 merge 填充 |
| 27 | `runner.py:349` | SessionDataSource 预加载 | 包裹 `base_ds` 在 `try/finally` 中，确保恢复 |
| 28 | `runner.py:66` | DuckDB 数据存在检查 | 快速判断日期是否有行情数据 |
| 29 | `runner.py:120` | 子进程隔离模式 | 防跨日期内存泄漏 |
| 30 | `computer.py:651` | QLib 延迟加载 | 只在需要 individual 路径时才 import |
| 31 | `backfill.py:58` | 损坏 parquet 跳过 | 逐个文件 try/except，记录计数 |
| 32 | `computer.py:2005` | 缺失因子 NaN fill | 请求了但未算出的因子填 NaN |
| 33 | `computer.py:1989` | 过期数据检测 | `groupby.tail(1)` 后检测 fallback 到更早日期的 symbol |

### 8.5 评估类 (Tier 3，可选)

| # | 来源 | 优化 | 作用 |
|---|------|------|------|
| 34 | `pool.py:330` | 向量化 rank-IC 评估 | 宽格式一次算 IC mean/std/IR/pos_ratio |
| 35 | `pool.py:356` | Q1→Q5 分组收益 | 量化因子多头/空头收益差异 |
| 36 | `recompute.py:206` | 结构化进度日志 | `[done/total] date STATUS | detail | rate/min ETA` |

## 9. 性能估算

假设条件：900 只股票，400 天回溯窗口。

### 9.1 场景 2: 每天全量 (单个日期)

| 阶段 | 操作 | 耗时 | 备注 |
|------|------|------|------|
| Phase 0 | 初始化 + 归一化 + 因子分类 | 2-5s | DuckDB 查交易日 + 一次 FactorRegistry.get() 全量 |
| Phase 1 | 加载 OHLCV | 30-60s | StorageDataSource 读 Parquet |
| Phase 1 | 向量化因子计算 (~307 factors) | 120-180s | 16 个 group 函数, Numba 加速 |
| Phase 1 | 单日切片 + 写入 | 5-10s | merge_and_write → factors.parquet |
| Phase 2 | SessionDataSource 预加载 | 30-60s | 加载财务/估值/行业数据 |
| Phase 2 | financial file group (225) | 120-180s | 最慢的文件组 |
| Phase 2 | alpha file group (443) | 90-150s | 因子多但多为轻量计算 |
| Phase 2 | sentiment file group (68) | 30-60s | |
| Phase 2 | valuation file group (55) | 20-40s | |
| Phase 2 | macro file group (48) | 15-30s | |
| Phase 2 | 逐文件组写入 | 10-20s | 5 个文件组各一个 parquet |
| Phase 3 | raw_ 展开 | 20-30s | 逐 stock 查数据源 |
| Phase 3 | 表达式因子 | 2-5s | 在已有 df 上求值 |
| Phase 4 | 最终归一化 + 写 | 5s | 列排序 / dtype 强制 |
| **合计** | | **~5-11 min** | 全量因子 |

按文件组内并发 (workers=4) 后：Phase 2 从 4-8min 降到 1.5-3min。总耗时 **~5-7 min**。

### 9.2 场景 1: 大批量回算 (250 个交易日)

| 阶段 | 操作 | 耗时 | 备注 |
|------|------|------|------|
| Phase 0 | 初始化 + 归一化 + 因子分类 | 5-10s | 一次分类全量 |
| Phase 1 | 加载 OHLCV | 60-90s | **仅 1 次** (vs 现状 250 次) |
| Phase 1 | 向量化因子计算 (~307 factors) | 120-180s | 和单日相同! 一次算全部日期 |
| Phase 1 | 逐日切片 + 写入 | 250×3s = 750s | ~12 min |
| Phase 2 | SessionDataSource 预加载 | 60s | 加载最后日期的截面数据 |
| Phase 2 | financial file group | 250×90s = 6.3h | 最重 |
| Phase 2 | alpha file group | 250×45s = 3.1h | |
| Phase 2 | sentiment file group | 250×25s = 1.7h | |
| Phase 2 | valuation file group | 250×15s = 1.0h | |
| Phase 2 | macro file group | 250×10s = 0.7h | |
| Phase 3 | raw_ 展开 | 250×25s = 1.7h | |
| Phase 3 | 表达式因子 | 250×3s = 12min | |
| Phase 4 | 最终归一化 | 250×2s = 8min | |
| **合计 (单线程)** | | **~16-20 小时** | |

**优化后 (workers=4, 文件组内并发)**：

| 策略 | 效果 |
|------|------|
| Phase 2 文件组间顺序, 组内并发 (ThreadPool=4) | financial: 6.3h→1.6h; alpha: 3.1h→0.8h; sentiment: 1.7h→0.4h |
| Phase 2 总耗时 (并发后) | ~3-4 小时 |
| **优化后合计** | **~5-7 小时** |

### 9.3 对比现状

| 指标 | 现状 (factor_compute) | 新方案 (factor_batch) |
|------|----------------------|----------------------|
| 单日全量 | ~8-15 min | ~5-7 min |
| 250 天大批量 | ~20-30 hours (重复 IO) | ~5-7 hours |
| OHLCV IO 次数 | 250 次 | **1 次** |
| 因子分类判断 | 每天重复 1000+ 次 `FactorRegistry.get()` | **仅 1 次** |
| batch 实现副本 | 3 处 | **1 处** |
| 流水线副本 | 4 处 | **1 处** |

## 10. 错误处理 & 韧性

### 10.1 分层错误处理

```
Level 1 — 数据文件损坏:
  跳过损坏 parquet, 记录计数, 继续处理其他文件 (backfill.py:58)

Level 2 — 单个因子计算失败:
  记录 {factor: error_msg}, 继续下一个因子 (computer.py:839)

Level 3 — 单个日期计算失败:
  记录 date → errors[], 继续下一个日期
  支持 retries=N 重试 + gc.collect() (computer.py:795)

Level 4 — 单个类别计算失败:
  记录 category → errors[], 继续下一个类别
  不影响其他类别的 parquet 文件

Level 5 — 致命错误:
  数据目录不存在 / 数据源不可用 → 立即终止, 返回 BatchResult(status="error")
```

### 10.2 断点续算

- 非 force 模式：先检查已有 parquet 列，只算缺失的部分
- 按 category 分文件：一个类别重新跑不影响已完成的类别
- 每个日期写入后锁释放 → 进程被杀后可重跑

## 11. 内存管理

| 阶段 | 峰值内存 | 说明 |
|------|----------|------|
| Phase 1 load | ~1.8 GB | 900×400 天 × ~15 OHLCV 列 |
| Phase 1 compute | ~3 GB | _BatchCollector 累积因子列 |
| Phase 1 write | ~1.5 GB | 逐日切片后释放 |
| Phase 2 preload | ~2 GB | SessionDataSource 缓存 |
| Phase 2 compute | ~2.5 GB | 逐因子结果 |
| Phase 3 raw | ~1.5 GB | 每 stock 查数据源 |

缓解措施：
- 每个 phase 之间 `gc.collect()`
- Path A 逐日切片写入后及时释放
- Path B 按 category 分批，避免所有因子同时展开
- `_BatchCollector` 使用 numpy array (比 pandas Series 省内存)

## 12. 与现有 factor_compute 的关系

| | factor_compute (旧) | factor_batch (新) |
|---|---|---|
| 职责 | 计算+回填+审计+对比+评估+池 | 仅计算+存储 |
| 入口 | 18 个子命令 | 1 个 `run` |
| batch 实现 | 3 处拷贝 | 1 处 (`batch_engine.py`, 16 group 函数) |
| 流水线 | 4 处拷贝 | 1 处 (`pipeline.py`) |
| 文件分组 | 1 个 parquet (除 qlib/macro 单独) | 6~7 个 parquet (按数据源分) |
| 因子分类 | 每天重复 1000+ 次 FactorRegistry.get() | 进程启动时 1 次 |
| 进程隔离 | 混在 runner.py | CLI 层 `--isolate` 标志 |
| 状态 | 保持不变 | 新包, 逐步接入 |

迁移策略：旧代码不动。当新包稳定后，`factor compute run/recompute/backfill` 等可改接入 `run()`。

## 13. 实现计划

| 步骤 | 内容 | 文件 | 可验证 |
|------|------|------|--------|
| 1 | 数据类 | `types.py` | import 无报错 |
| 2 | 因子分类 + group 注册 | `config.py` | classify_factors() 返回正确分拆 |
| 3 | 输入归一化 | `data_normalize.py` | 喂脏数据验证列名/单位/symbol 归一 |
| 4 | batch group 函数 (分批) | `batch_engine.py` | 每个 group 与 `computer.py` 同日期 diff 对比 |
| 5 | 主流水线 | `pipeline.py` | 单日跑一次, 对比 parquet 输出 |
| 6 | 公开 API | `__init__.py` | `from analysis_v2.factor_batch import run` |
| 7 | CLI 适配器 | `cli.py` | `analysis-v2 factor-batch run --help` |
| 8 | 大批量回算验证 | 集成测试 | 跑一周数据, 对比旧 pipeline 结果 |
