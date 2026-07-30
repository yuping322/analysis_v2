# 个股画像系统 — 设计文档

> 2026-07-30. 解决"这只股票是什么类型的"这一核心问题。
> 将分散在 `defense_event.py` / `defense_sentiment.py` / `stock_cluster.py` /
> `theme_config.py` / `factors/risk.py` / `FactorCache` 的个股级数据
> 整合为一个统一查询系统。

---

## 1. 目标

回答"这只股票是什么类型的"。四大特征层：

```
Layer 0 — 静态标签                Layer 1 — 因子风格（KMeans 原型）
┌──────────────────────┐          ┌──────────────────────────┐
│ 板块: 主板/创业板/科创板 │          │ 大盘价值 / 高成长          │
│ 市值带: 大盘/中盘/小盘  │          │ 小市值 / 高盈利           │
│ 行业: SW L1/L2       │          │ 低估值 / 高杠杆           │
│ 上市年限              │          │ 高动量 / 高波动            │
│ ST 状态              │          │ (from stock_cluster.py)   │
│ 是否两融标的           │          │ + Barra 因子暴露           │
└──────────────────────┘          └──────────────────────────┘

Layer 2 — 行为模式（核心新增）       Layer 3 — 主题归属（已有）
┌──────────────────────┐          ┌──────────────────────────┐
│ 事件驱动型: 涨停频次/连板天数 │          │ theme_config.py           │
│ 庄股型: 龙虎榜/大宗交易频次  │          │ concept_loader.py         │
│ 趋势型: 连涨连跌模式        │          │ Symbol → [概念, 题材列表]   │
│ 高波动型: 波动率/量异常频率  │          │                          │
│ 僵尸型: 低成交/无事件       │          │                          │
│ (每个维度打分 0-100)       │          │                          │
└──────────────────────┘          └──────────────────────────┘
```

### 关键原则

- **零核心修改**：不修改 `analysis_v2/` 任何文件，不注册新 CLI 命令
- **最大复用**：优先调用 `FactorCache` / `api.do()` / `fetch_event()` 读取已有数据
- **事件数据走 `fetch_event()`**：不直接 `pd.read_parquet` 遍历分区
- **输出走 Temp 目录**：写入 `data_cache/temp/stock_profile/`，不走稳定数据层
- **CLI = 仅脚本入口**：通过 `uv run python3 scripts/stock_profile/run.py` 调用，不注册到 `analysis-v2`

---

## 2. 复用策略（比新建更重要）

> 能不写代码就不写，能用现成命令就用现成命令。

### 2.1 已有设施的调用方式

| 数据需求 | 调用方式（代码内） | 原因 |
|----------|------------------|------|
| 全市场涨停列表 | `fetch_event("limit_up_pool", date=ds)` | 不走 CLI，直接 import |
| 龙虎榜 | `fetch_event("dragon_tiger", date=ds)` | 同上 |
| 大宗交易 | `fetch_event("block_trade", date=ds)` | 同上 |
| 因子列表 | `FactorCache().list_available(start, end)` | 代码内查，不跑 CLI 子进程 |
| 因子聚类产物 | `pd.read_json("data_cache/temp/evaluation/stock_clusters/clusters_summary_*.json")` | 只读已有离线产物 |
| 行业/市值/ST | `FactorCache.load_meta_panel(table, start, end)` | 统一入口 |

### 2.2 Python API（优先于直接 import 下层模块）

| 数据需求 | API | 位置 |
|----------|-----|------|
| 行情面板 | `FactorCache.load_market_panel(start, end)` | `core/factor_cache.py` |
| 因子值 | `cache.get(factor_name, start, end)` | 同上 |
| Meta 面板 | `cache.load_meta_panel(table, start, end)` | 同上 |
| 事件数据 | `fetch_event(table, date=...)` | `data/event_live.py` |
| 主题查询 | `ThemeRegistry().get_themes_for_symbol(s)` | `core/theme_config.py` |
| 概念查询 | `load_concept_board_mapping()` | `data/concept_loader.py` |
| 已有因子暴露 | `api.do("quick_eval", factors=[...])` | `api/__init__.py` |

### 2.3 直接复用的现有因子

Layer 2 的计算不需要从零实现——已有因子可以直接取值：

| Layer 2 指标 | 已有因子/数据 | 实现方式 |
|-------------|------------|---------|
| limit_up_freq | `limit_up_flag` (FactorRegistry 已注册) | `cache.get("limit_up_flag")` 取 250d 求 mean |
| limit_down_freq | `limit_down_flag` | 同上 |
| max_consecutive_limit_up | `limit_up_streak` | 现有 `defense_sentiment.py` streak 逻辑 |
| dt_appearances | `dt_appearances` (FactorRegistry 已注册) | `cache.get("dt_appearances")` |
| block_trade_count | `block_count` | 同上 |
| vol_abnormality_freq | `defense_vol_abnormality` | 取 z-score > 3 的频率 |
| volatility | `volatility_60` 或 OHLCV 面板算 | OHLCV 已有 |
| turnover | `FactorCache.load_market_panel()` 的 volume 列 | 已有 |

---

## 3. 数据模型

```python
@dataclass
class StockProfile:
    symbol: str

    # ── Layer 0: 静态标签 ──
    board: str                      # 主板 / 创业板 / 科创板
    market_cap_band: str            # 大盘(>500亿) / 中盘(100-500亿) / 小盘(<100亿)
    industry_l1: str                # 申万 L1
    industry_l2: str                # 申万 L2
    listing_years: float            # 上市年限
    is_st: bool                     # 当前是否 ST
    is_marginable: bool             # 是否两融标的

    # ── Layer 1: 因子风格 ──
    cluster_archetype: str          # KMeans 聚类的命名标签（大盘价值/高成长/小市值...）
    factor_exposures: dict[str, float]  # {beta: 1.2, momentum: 0.8, volatility: 1.5, ...}

    # ── Layer 2: 行为模式（核心） ──
    # 事件驱动维度
    event_driven_score: float       # 0-100 综合事件驱动倾向
    limit_up_freq_1y: float         # 近 1 年涨停天数占比
    limit_down_freq_1y: float       # 近 1 年跌停天数占比
    max_consecutive_limit_up: int   # 近 1 年最大连板天数
    max_consecutive_limit_down: int # 近 1 年最大连跌天数
    dt_appearances_1y: int          # 近 1 年龙虎榜出现次数
    dt_net_amount_1y: float         # 近 1 年龙虎榜净额总和
    block_trade_count_1y: int       # 近 1 年大宗交易笔数
    block_premium_avg_1y: float     # 近 1 年平均溢价率（负值=折价）

    # 趋势性维度
    up_streak_freq_1y: float        # 连涨 3d+ 的频率
    down_streak_freq_1y: float      # 连跌 3d+ 的频率

    # 波动性维度
    vol_abnormality_freq_1y: float  # 量异常（MAD z-score > 3）天数占比
    volatility_rank_pct: float      # 波动率在全市场的排名百分位 [0,1]，值大 = 波动高
    turnover_rank_pct: float        # 换手率排名百分位

    # 综合标签
    behavioral_type: str            # 主类型：event_driven / trend / high_vol / fund_manipulated / zombie
    behavioral_subtype: str         # 副类型，如 "event_driven>trend"

    # ── Layer 3: 主题归属（来自已有系统） ──
    theme_count: int                # 所属主题数量
    top_themes: list[str]           # 前 3 主题名
    concept_count: int              # 所属概念数量
    top_concepts: list[str]         # 前 3 概念名
```

---

## 4. 行为分类规则（Layer 2 核心）

### 4.1 原始指标 → 分位归一化

每个指标先做横截面分位 [0,1]（全市场可比），再做阈值判定：

| 原始指标 | 分位对象 | 窗口 |
|----------|---------|------|
| limit_up_freq | 全市场所有股票 | 250 交易日 |
| limit_down_freq | 同上 | 同上 |
| dt_appearances | 同上 | 同上 |
| block_trade_count | 同上 | 同上 |
| up_streak_freq | 同上 | 同上 |
| vol_abnormality_freq | 同上 | 同上 |
| volatility (std of daily ret) | 同上 | 同上 |
| avg_turnover | 同上 | 同上 |

### 4.2 维度打分

| 行为类型 | 指标组合 | 判定规则 |
|----------|---------|---------|
| **event_driven** | limit_up_freq > 75% 分位 且 dt_appearances > 50% 分位 | AND 条件 |
| | 或 max_consecutive_limit_up >= 4 | OR 条件 |
| **fund_manipulated** | block_trade_count > 80% 分位 且 dt_appearances > 60% 分位 | AND 条件 |
| | 且 vol_abnormality > 60% 分位（量异常配合） | AND 条件 |
| **trend** | up_streak_freq > 70% 分位 且 volatility < 60% 分位 | AND 条件（趋势跟踪特征） |
| | 且 limit_up_freq < 60% 分位（非涨停推动） | AND 条件 |
| **high_vol** | volatility_rank > 80% 分位 或 vol_abnormality > 80% 分位 | OR 条件 |
| | 且不属于 event_driven（互斥） | AND 条件 |
| **zombie** | turnover < 20% 分位 且 limit_up_freq < 30% 分位 | AND 条件 |
| | 且 dt_appearances < 30% 分位 且 block_trade_count < 30% 分位 | AND 条件 |

### 4.3 主/副类型推理

优先级（高 → 低）：

```
event_driven > fund_manipulated > high_vol > trend > zombie
```

每只股票只能有一个主类型。如果同时满足高优先级条件，低优先级退化到副类型：

```
示例:
   "事件驱动 > 趋势"    = 涨停后持续上涨
   "高波动 > 庄股"      = 量异常 + 大宗交易活跃
   "僵尸型"            = 什么都不沾边
```

### 4.4 综合事件驱动打分

`event_driven_score`（0-100）用于连续度量，不只用分类标签：

```
score = w1 × limit_up_freq_pctrank × 100
      + w2 × min(dt_appearances_1y / 20, 1.0) × 100
      + w3 × min(block_trade_count_1y / 30, 1.0) × 100
      + w4 × min(max_consecutive_limit_up / 7, 1.0) × 100

默认权重: w1=0.35, w2=0.30, w3=0.15, w4=0.20
```

---

## 5. 文件结构（scripts/ 内）

```
scripts/stock_profile/
├── __init__.py                # 模块导出（定义 StockProfile dataclass）
├── __main__.py                # python3 -m scripts.stock_profile
├── layer0_static.py           # Layer 0: FactorCache + api.do() 读已有数据
├── layer2_behavior.py         # Layer 2: collect_behavior_metrics(symbols) 核心
├── layer3_theme.py            # Layer 3: 委托 ThemeRegistry / concept_loader
├── composite.py               # 主/副类型推理 + event_driven_score
├── executor.py                # build_profile(symbols) → DataFrame
├── query.py                   # query 函数: by_symbol / by_type / sort_by_score
├── cache.py                   # parquet 读写 (data_cache/temp/stock_profile/)
├── config.py                  # 分位阈值、打分权重等可调参数
└── run.py                     # CLI 入口（argparse）
```

> 注意：Layer 1（KMeans 聚类标签）在 MVP 阶段跳过——现成的 `analysis-v2 factor cluster` 输出在 `data_cache/temp/evaluation/stock_clusters/` 中，可以直接读其产物，不需另外实现。

### 5.1 模块依赖

```
                    run.py (CLI)
                       |
                   executor.py
                  /     |      \
                 /      |       \
   layer0_static   layer2_behavior   layer3_theme
        |                |               |
   FactorCache     fetch_event()    ThemeRegistry
   load_meta_panel cache.get()      concept_loader
                   defense_* 因子
                       |
                  composite.py
                       |
                  cache.py (写入)
                       |
        data_cache/temp/stock_profile/
```

### 5.2 不引入的核心模块

以下代码全部在 `analysis_v2/` 中已有，脚本只调用不修改：

| 功能 | 现有位置 | 调用方式 |
|------|---------|---------|
| 事件数据拉取 | `data/event_live.py` | `from analysis_v2.data.event_live import fetch` |
| 因子值读取 | `core/factor_cache.py` | `FactorCache().get("limit_up_flag")` |
| 行情面板 | `core/factor_cache.py` | `FactorCache().load_market_panel(start, end)` |
| 主题系统 | `core/theme_config.py` | `ThemeRegistry().get_themes_for_symbol(s)` |
| 概念数据 | `data/concept_loader.py` | `load_concept_board_mapping()` 后查 reverse |
| 行业/板块 | `FactorCache.load_meta_panel("industry")` | 同 Layer 0 |
| KMeans 产物 | `stock_cluster.py` 的输出 | 读 `clusters_summary_*.json` |

---

## 6. 数据流

```
事件表 (按需实时拉)          因子缓存 (Parquet)           Meta 表 (Parquet)
    │                            │                           │
    fetch_event()         FactorCache.get()          FactorCache.load_meta_panel()
    │                            │                           │
    ▼                            ▼                           ▼
 ┌──────────────────────────────────────────────────────────────┐
 │                    executor.py                                │
 │                                                              │
 │  Layer 0:   industry_l1 ← load_meta_panel("industry")       │
 │             board      ← from symbol code (300/688/000...)   │
 │             is_st      ← load_meta_panel("st_history")      │
 │             market_cap ← load_meta_panel("stock_valuation") │
 │                                                              │
 │  Layer 2:   limit_up_freq       ← cache.get("limit_up_flag") │
 │             dt_appearances      ← cache.get("dt_appearances") │
 │             block_trade_count   ← cache.get("block_count")   │
 │             vol_abnormality     ← cache.get("defense_vol_abnormality") │
 │             volatility/turnover ← load_market_panel()        │
 │                                                              │
 │  Layer 3:   themes  ← ThemeRegistry                          │
 │             concepts ← load_concept_board_mapping()          │
 │                                                              │
 │  ─→ composite.py: 分位归一化 → 行为分类 → 评分                │
 └──────────────────────────────────────────────────────────────┘
                              │
                              ▼
              data_cache/temp/stock_profile/
              ├── profile_latest.parquet     # 全量快照
              ├── profile_{date}.parquet      # 日版
              └── query_cache/               # 按类型索引
```

---

## 7. 存储

### 7.1 路径

```
data_cache/temp/stock_profile/
├── latest.parquet                  # 最新全量快照（扁平表，~5000 行 × ~30 列）
├── 2026-07-30.parquet              # 历史版本
├── by_type/                        # 按行为类型分组的反向索引
│   ├── event_driven.parquet        # 列: [symbol, event_driven_score, ...]
│   ├── zombie.parquet
│   └── ...
└── run_meta.json                   # 上次更新的元数据
```

### 7.2 不走稳定数据层的理由

| 选项 | 问题 |
|------|------|
| `data_cache/market_data/meta/stock_profile/date=...` | 需改 `schemas/meta.py` + `CacheTable` 注册 + data sync 流程 |
| `data_cache/factors/` | 这是因子面板路径，不适合存 meta 快照 |
| **`data_cache/temp/stock_profile/`** | **Temp 目录，随意写，不碰核心代码** |

MVP 先用 temp 目录，跑稳后如确有需要再迁移到稳定数据层。

---

## 8. 脚本入口

**不注册 `analysis-v2` 子命令**。统一通过 `uv run python3 scripts/stock_profile/run.py` 调用：

```bash
# 查询单只股票（read-only，不写缓存）
uv run python3 scripts/stock_profile/run.py --symbol 000001.SZ
uv run python3 scripts/stock_profile/run.py --symbol 000001.SZ --json

# 批量查询
uv run python3 scripts/stock_profile/run.py \
    --symbol 000001.SZ,000002.SZ,600519.SH

# 按类型筛选（查已有缓存）
uv run python3 scripts/stock_profile/run.py --by-type event_driven
uv run python3 scripts/stock_profile/run.py --by-type zombie --limit 20

# 按事件驱动分数排序
uv run python3 scripts/stock_profile/run.py \
    --sort-by event_driven_score --desc --limit 30

# 更新缓存（增量，只拉最新数据）
uv run python3 scripts/stock_profile/run.py --update

# 更新缓存（全量重算）
uv run python3 scripts/stock_profile/run.py --update --full
```

### 输出格式

```
$ uv run python3 scripts/stock_profile/run.py --symbol 000001.SZ
┌─────────────────────┬────────────────────────────────┐
│ Layer 0             │ 主板 | 大盘 | 银行 | 上市 18.3年 │
│ Layer 1             │ (skip in MVP)                  │
│ Layer 2             │ 僵尸型(score=8/100)             │
│                     │ 涨停 0.2% | 无龙虎榜 | 换手率Q1  │
│ Layer 3             │ 3 主题 | 5 概念                  │
│ Behavioral Type     │ zombie                          │
└─────────────────────┴────────────────────────────────┘
```

```
$ uv run python3 scripts/stock_profile/run.py --by-type event_driven --limit 5 --json
[
  {"symbol": "002xxx.SZ", "event_driven_score": 87, "limit_up_freq_1y": 0.12, "max_consecutive_limit_up": 7, "behavioral_type": "event_driven", ...},
  ...
]
```

---

## 9. Python API（给其他脚本/agent 用）

```python
from scripts.stock_profile.executor import build_profile
from scripts.stock_profile.query import query_by_symbol, query_by_type

# 单只（read-only，有缓存则查缓存，无缓存则算）
p = query_by_symbol("000001.SZ", date="2026-07-30")
# → dict (25+ keys)

# 批量
df = query_by_symbol(["000001.SZ", "000002.SZ"])
# → DataFrame

# 按类型筛选
symbols = query_by_type("event_driven", limit=30, sort_by="event_driven_score")
# → list[str]

# 直接算（不读缓存）
df = build_profile(symbols=["000001.SZ", "000002.SZ"], start="2025-07-30", end="2026-07-30")
# → DataFrame
```

---

## 10. 已有设施复用清单

| Layer 2 指标 | 已有因子名 | FactorCache.get() | 方式 |
|-------------|-----------|-------------------|------|
| limit_up_freq | `limit_up_flag` | `cache.get("limit_up_flag")` → 逐日 0/1 → rolling(250).mean() | ✅ |
| limit_down_freq | `limit_down_flag` | 同上 | ✅ |
| max_consecutive_limit_up | — | 从 `limit_up_flag` 序列自己算 streak max | ⚠️ 现有 streak 因子按时间窗口聚合，需重算 max |
| dt_appearances | `dt_appearances` | `cache.get("dt_appearances")` → sum(250d) | ✅ |
| dt_net_amount | `dt_net_amount` | `cache.get("dt_net_amount")` → sum(250d) | ✅ |
| block_trade_count | `block_count` | `cache.get("block_count")` → sum(250d) | ✅ |
| block_premium_avg | `block_premium_rate` | `cache.get("block_premium_rate")` → mean(250d) | ✅ |
| up_streak_freq | `defense_up_streak_3` | `cache.get("defense_up_streak_3")` → 非 NaN 比例 | ✅ |
| down_streak_freq | `defense_down_streak_3` | 同上 | ✅ |
| vol_abnormality_freq | `defense_vol_abnormality` | `cache.get("defense_vol_abnormality")` → abs(z) > 3 占比 | ✅ |
| volatility | `volatility_60` 等 | `cache.get("volatility_60")` 或 OHLCV 面板算 | ✅ |
| turnover | — | `load_market_panel()["volume"] / free_shares` | ⚠️ 需市值配合 |

总计：**12 个 Layer 2 指标中，10 个已有现成因子**可直接读缓存。只有 max_consecutive 和 turnover 需要简单计算。

---

## 11. 实现步骤

### P0: 环境确认（~15 min）

```bash
# 确认已有因子可读
uv run python3 -c "
from analysis_v2.core.factor_cache import FactorCache
c = FactorCache()
for f in ['limit_up_flag','dt_appearances','block_count','defense_vol_abnormality','defense_up_streak_3']:
    df = c.get(f, '2025-07-01', '2026-07-30')
    print(f'{f}: {df.shape}')
"
```

### P1: schema + query + cache（~150 行）

| 文件 | 内容 |
|------|------|
| `scripts/stock_profile/__init__.py` | `StockProfile` dataclass, 字段默认值 |
| `scripts/stock_profile/cache.py` | `save_profiles(df)`, `load_latest()`, `load_by_date(d)` |
| `scripts/stock_profile/query.py` | `query_by_symbol(s)`, `query_by_type(t)`, `query_top(k)` |

### P2: Layer 2 行为指标（~400 行，核心）

| 文件 | 内容 |
|------|------|
| `scripts/stock_profile/layer2_behavior.py` | `collect_behavior_metrics(symbols)` 复用 `FactorCache.get()` 读 10+ 现成因子 |
| `scripts/stock_profile/composite.py` | `classify_behavior(row)` → type/subtype/score |

### P3: Layer 0 + Layer 3（~200 行）

| 文件 | 内容 |
|------|------|
| `scripts/stock_profile/layer0_static.py` | 行业/板块/市值/ST/两融 |
| `scripts/stock_profile/layer3_theme.py` | 主题 + 概念查询 |

### P4: executor + CLI（~200 行）

| 文件 | 内容 |
|------|------|
| `scripts/stock_profile/executor.py` | `build_profile(symbols)` 全部层编排 |
| `scripts/stock_profile/run.py` | argparse CLI + 格式化输出 |

### P5: 验证（~0.5d）

```
# 全市场扫描耗时
uv run python3 scripts/stock_profile/run.py --update --full

# 按类型分布检查
uv run python3 scripts/stock_profile/run.py --by-type event_driven
# → event_driven 数量合理？(预期 5-10%)

# 单只股票详情核对
uv run python3 scripts/stock_profile/run.py --symbol 600519.SH
# → 茅台应该是僵尸型或低波动？核对
```

---

## 12. 验收标准

| # | 条件 | 验证方式 |
|---|------|---------|
| 1 | 不修改 `analysis_v2/` 任何文件，不注册新 CLI | `git status` 无 `analysis_v2/` 变更 |
| 2 | 通过 FactorCache 读因子，不走 `pd.read_parquet` | 检查代码无 `pd.read_parquet("data_cache/...)` |
| 3 | 事件数据走 `fetch_event()` | 检查代码 import 路径 |
| 4 | 全市场快照 < 5 min | `--update --full` 计时 |
| 5 | 单只查询 < 2s（有缓存） | `--symbol 000001.SZ` 计时 |
| 6 | 输出目录在 `data_cache/temp/` | 检查产物路径 |
| 7 | 5 种行为类型分类有可解释性 | 抽查典型股票（茅台=僵尸, 打板股=事件驱动） |
