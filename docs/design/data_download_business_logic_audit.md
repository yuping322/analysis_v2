# data_download 业务越界分析 — 通俗解读版

> 日期: 2026-07-29 | 状态: 审计 v1（未实施）
> 视角: 通俗叙事，对应正式版 `docs/design/data_download_business_logic_audit.md`

---

## 一句话

`data_download/` 的真实身份是 **"下载 + 派生指标合成 + 一致预期快照 + 估值口径决策 + 涨跌停自算 + 写入网关 + schema 巡检"** 七件事的混合体。其中 1、6 是合规的，2-5、7 是强行掺进来的业务。

---

## 一件本分 + 一件越界 = 就应该只有一件

设 news `data_download/` 的原则职责只有 4 件事：

```
取数 → normalize → 写盘 → 调度
```

**边界判据**：凡是在数据落盘前/后对字段做衍生计算、对缺失值做补全、对实体语义做判定的，都属于业务逻辑。

---

## 七件事通俗解读

### 1️⃣ 下载（纯调度执行）✅

> **类比**：你去快递站取包裹，分批取，签收完堆到固定格子。

**它在做什么**：从 akshare / tushare / baostock 把原始数据拉回来，往 `data_cache/market_data/...` 的 parquet 里塞。`fetcher.py` 里 `_fetch_stock_daily` / `_fetch_fund_nav` 这种，就是 `拉 → normalize → upsert` 三步一气呵成。**这是 data_download 真正该干的。**

---

### 2️⃣ 派生指标合成 ⛔ 越界

> **类比**：你跑快递站，本来该只负责签收包裹，结果签收完你顺手还让人把鸡解开剁成鸡腿、鸡胸、鸡翅，再分装。

`compute_derived_columns.py`（283 行）干的就是这种事：

```
原始数据已经在盘里：
  stock_valuation 表里有 pe_ratio、market_cap
  daily_basic 里有 ps_ttm、pcf_ttm
  financial_cashflow 里有 operating_cf
  meta/dividend 里有 cash_dividend

下载完之后，它用 DuckDB 跑一段 200 行 SQL，合成了：
  peg_ratio = pe_ratio / abs(净利润同比增速)        ← 用 LAG(4) 算同比
  pcf_ratio = market_cap / 4季度经营现金流之和       ← TTM 滚动求和
  dv_ratio  = 过去365天每股派息 ÷ 市值 × 100%       ← Bug 23 自算股息率
  ps_ratio  = 优先 tushare，缺了用 daily_basic 补
  turnover_ratio = 优先 tushare，缺了用 daily_basic 补
```

**为什么这是业务不是下载**：这些字段 **不是原始数据**，是用某套公式从多张表拼出来的衍生指标。公式一旦换了（比如 PE 从 rolling 改成 fixed 4 季），就得回来改这段 SQL。一个下载层不应该懂"净利润同比怎么算"。

---

### 3️⃣ 一致预期快照 ⛔ 越界

> **类比**：你取快递，本来该原样签收就行，结果你顺手还得问问快递员"你最喜欢哪个客户"，把他说的那位的包裹单独拎出来贴个标签才上架。

`consensus_snapshot.py`（147 行）干的就是这种事：

```python
forecast = ds.get_analyst_forecast(sym)        # 拉到分析师预测（可能含 2024/2025/2026 三年）
forecast = sort_values("year", ascending=False)
row = forecast.iloc[0]                         # ← 只取最新年份！这就是"快照口径"
record = {symbol, year, eps_mean, eps_min, eps_max, num_analysts, date}
```

**为什么越界**："取最新年份作为一致预期"是 **业务口径**。万一策略层想看 "eps_mean 的 1 年平滑" 或 "选取离报告日最近的年份"，这个 downloader 就得改。下载层不该自作主张做选择，只该忠实记录"今天，某只股票的所有分析师预测全量原始数据"。

---

### 4️⃣ 估值口径决策 ⛔ 越界

> **类比**：快递站不只签收快递，还顺手重新给每包糖分了个等级（看颜色、咬一口尝尝甜度）、然后给每箱糖贴上"一级 / 二级 / 三级"的标签。

`compute_index_valuation.py`（395 行）的 `compute_aggregation` 函数干这个：

```python
# 给某指数算每日 PE：对成分股每只股票的 PE，做市值加权调和平均，还要先 P1~P99 缩尾
pos = pos[(pos[pe_col] >= lo) & (pos[pe_col] <= hi)]   # 抛掉头尾 1% 极值
pe = w_sum / (w / pos[pe_col]).sum()                    # 加权调和平均
pb = w_sum / (w / day_val[pb_col]).sum()                # 同样的方法算 PB
dividend_yield = NaN                                    # 占位（直接拉不到）

# 同一只指数，先用 tushare 拉直接估值，再用成分股聚合，最后 pd.concat 合并
combined = pd.concat([tushare_df, aggregated_df])
```

更糟的是 `validate()` 还会拿计算结果 **对比 AKShare 的 PE/PB**，算 MAE / MAPE 看"算得对不对"。

**为什么越界**：这是一整套 **指数估值方法论**：
- 用 tushare 还是聚合？→ **决策一**
- 加权方式：总市值 vs 流通市值？→ **决策二**（`w_col = "market_cap" if ... else "circulating_market_cap"`）
- 调和平均还是算术平均？缩尾 P1/P99 还是 P5/P95？→ **决策三、四**
- 哪些指数必须直连 tushare、哪些走聚合？→ **决策五**（`TUSHARE_INDICES` 7 个硬编码）

这五条决策全是研究侧的事。下载层只是把所有原料搬到盘里就行，不该背这套口径决策的锅。

---

### 5️⃣ 涨跌停自算 ⛔ 越界（最隐蔽的一种）

> **类比**：你本来只是签收快递的，有段时间某个上游供货商断货了，你就自己开了个工厂开始生产这个小零件，短线停供时自己拿顶上。结果这家工厂就这么长在了快递站里。

`fetcher.py:1437-1858` 是这个剧本：

```python
@register_handler("limit_data")
def _fetch_limit_data(self, ctx):
    raw = self._ds.get_limit_list(...)           # 先调 API 拉涨跌停
    if raw and not raw.empty:
        ...                                       # 拉到就用
    n = self._compute_limit_data_single(date_str) # 拉不到就自算！
    return n
```

`_compute_limit_data_single`（1534-1618）自算逻辑：
1. 读当天 `stock_daily`
2. 用预编码的涨跌停规则：`_limit_ratio(.BJ 30% / 300/301 20% / 688/689 20% / 其他 10%)`
3. 判 ST：`_is_st(symbol)`（查停牌股票列表）
4. `high_limit = pre_close × (1 + ratio)`，`low_limit = pre_close × (1 - ratio)`
5. `close >= high - 0.005` → 涨停，反之跌停
6. 拼成 limit_data 行写入

**为什么越界**：这是整套 **涨跌停判定算法** —— A 股交易制度知识 + ST 状态 + 价格触达判定 + 0.005 容差阈值。本质是个 "信号检测"（`signals/limit_detection/`）。它跟"下载"的唯一关系就是 "它的 fallback 用 stock_daily"。这种 "因为碰巧能算出来所以包进了下载" 的逻辑，会让下载层越堆越大。

---

### 6️⃣ 写入网关 ✅ 合规但承重

> **类比**：快递站设了一个唯一签收窗口，所有快递必须从这进。这没问题。问题是这个窗口的办事员还要兼任"快递员培训员、包裹追踪员、纠纷处理员"。

`data_writer.py:44-147` 的 `write_aligned`：**这是写入网关本身，合规**。它接收 DataFrame → normalize_for_storage → 按分区 upsert 到 parquet，保证 all writes go through one door。

但同一个文件里还塞了 4 个 schema 维护函数：

| 函数 | 业务 |
|---|---|
| `detect_schema_drift` | 扫分区检测 date 列类型漂移 |
| `fix_partition_schema` | 读 + normalize + 重写单分区 |
| `fix_all_schema_drift` | 批量重写漂移分区 |
| `repair_partition_date_types` | 修复 date 类型 |

这 4 个函数是 **数据库/存储引擎维护工具**，不是"写入口"职责。跟写入网关混在一起就会有两个问题：
- "我要做 schema 维护"时，有人跑 `data_writer` 找，看到一堆写入逻辑不知道还能不能用
- "我要统一写入"时，有人看到 `data_writer` 里一堆巡检函数不敢动

---

### 7️⃣ Schema 巡检 ⛔ 越界（跟着 6 一起混进来的）

> **类比**：窗口办事员每天上下班前要"自己挨个货架摸一遍看有没有过期商品、有没有摆错地方"。

`data_writer.py:231-448` 的 4 个函数都是这个性质。这本该是 **存储引擎自带的巡检脚本**（`scripts/store/maintenance.py` 或 `core/store/migrations/`），按需手动触发，不该跟"我要写入这个 DataFrame"放在同一个模块里。

---

## 三铁律：哪些必须搬？

| 级别 | 越界项 | 理由 |
|---|---|---|
| ⛔ 必须搬 | 2. 派生指标合成 | 产出是"衍生数据"。下载层只该产出"原始数据"。 |
| ⛔ 必须搬 | 5. 涨跌停自算 | 它是信号检测算法，不是下载。fallback 关系保留，算的逻辑外移。 |
| ⛔ 必须搬 | 4. 估值口径决策（算法部分） | 调和平均 + 缩尾 + 指数直连 vs 聚合，全是研究侧方法论。 |
| ⛔ 必须搬 | 3. 一致预期快照（取最新年口径） | "取最新年份"是业务策略，不该由下载层决定。 |
| ⛔ 必须搬 | 7. Schema 巡检 | 存储运维脚本，日常不需要跑，不该跟写入网关同居。 |
| 🔄 必须改 | 6. 写入网关（拆分 schema 巡检函数） | 保留 `write_aligned`/`write_batch`，把 4 个巡检函数迁出。 |
| 🔄 必须改 | daily post-hook | 从硬编码 `if plan == "daily": compute_xxx()` 改成 hook 注册。 |

---

## 搬家方案：每个越界逻辑该去哪？

### 搬家总图

```
data_download/  ← 搬完后只留下载+调度
├── __init__.py
├── downloader.py     ← 删掉 post-hook 硬编码
├── fetcher.py        ← 删掉 _compute_limit_* + _limit_ratio*
├── plans.py
├── cli.py
├── config.py         ← 删掉 INDEX_VALUATION_CODES（搬去 factors/）
├── normalizers.py    ← 删掉 stock_count / TOTAL 默认 / 上限=下限
└── data_writer.py    ← 只留 write_aligned / write_batch

──────────────────────────────────────

core/store/maintenance/           ← 6/7 搬到这里
├── __init__.py
├── schema_drift.py               ← detect/fix schema drift 4 个函数
└── migrations.py

──────────────────────────────────────

factors/derived/                  ← 2 搬到这里
├── __init__.py                   ← factor 注册项
├── peg_ratio.py
├── pcf_ratio.py
├── ps_ratio_supply.py
├── turnover_supply.py
└── dv_ratio_self.py              ← Bug 23 自算

factors/index_valuation/          ← 4 的算法部分搬到这里
├── __init__.py
├── aggregator.py                 ← compute_aggregation
├── config.py                     ← INDEX_VALUATION_CODES
└── tushare_direct.py             ← fetch_tushare_valuation

──────────────────────────────────────

evaluation/index_valuation_check.py  ← 4 的 validate 搬到这里

──────────────────────────────────────

signals/limit_detection/          ← 5 搬到这里
├── __init__.py
├── rules.py                      ← _limit_ratio, _limit_ratio_with_st
├── prev_close.py                 ← _prev_close_map
├── detector.py                   ← _compute_limit_data_single
└── catalog/
    ├── limit_data.py
    ├── limit_up_pool.py
    └── limit_down_pool.py

──────────────────────────────────────

data/adapter/consensus_snapshot.py  ← 3 搬到这里
    （adapter 层直接返回规整后记录，
      或把"取最新年份"逻辑挪回 adapter 内）
```

### 链路改造前后对比

**现在（混合）：**
```
CLI: analysis-v2 data sync daily
  → downloader.download("daily")
    → fetcher 一堆 handler 拉数 + 自算 limit_data/limit_up_pool
    → if plan == "daily":
        compute_index_valuation()   ← 业务硬编码进调度
        compute_derived_columns()  ← 业务硬编码进调度
    → data_writer.write_aligned → normalize → 落盘
```

**改造后（分层清晰）：**
```
CLI: analysis-v2 data sync daily
  → downloader.download("daily")
    → fetcher.<handler>() 拉数（拉不到就返回 0，不自算）
    → adapter.normalize 对齐字段 + 类型（不填业务默认值）
    → data_writer.write_aligned 落盘
    → plans.post_hooks.fire("daily")   ← 调度只触发，不懂业务
        hook1: factors.derived.compute_after_sync
        hook2: factors.index_valuation.compute
        hook3: signals.limit_detection.backfill   ← 拉不到时算
```

---

## 影响面排查

| 关联点 | 影响 | 处理方式 |
|---|---|---|
| `compute_derived_columns` 是 `downloader.py` 每次 daily 同步后自动跑的 | 搬走后必须改用 hook 注册 | 在 `plans.py` 加 `POSTHOOKS` 字典 |
| `fetcher._compute_limit_*` 是 API 失败时的 fallback | fetcher 不再"拉不到就自算" | **方案 B**：保留 fallback 关系，但只调用 `signals.limit_detection.compute(date)`，算法彻底外移 |
| `compute_index_valuation` 被 `cli.py` 直接 import | 搬走后 CLI 仍能 import，改路径即可 | 从 `data_download.compute_index_valuation` 改成 `factors.index_valuation` |
| `INDEX_VALUATION_CODES` 在 `config.py` | 跟着 `compute_index_valuation` 一起搬家 | 搬去 `factors/index_valuation/config.py` |
| `data_writer` 的 schema 巡检函数被 `analysis-v2 data fix` 调用 | API 路径改一下 | `from analysis_v2.data_download.data_writer import fix_all_schema_drift` → `from analysis_v2.core.store.maintenance import fix_all_schema_drift` |
| `normalizers.py` 里的 stock_count / TOTAL / 上限=下限 | 搬到显式 `field_default_overrides` | 定义 `OVERRIDE_DEFAULTS = {table: {col: default_value}}`，normalizers 只做执行 |

---

## 收益

- **`data_download/` 减重 ~1500-2000 行**，职责单一：下载 → normalize → 写盘
- 改公式（PEG 算法、缩尾分位）不用动下载层
- 新增因子（PS、PCF 之外）直接在 `factors/derived/` 加文件，不用扩大 SQL
- schema 检查可以手动 / 定时跑，不混入每次写入路径
- 测试边界清晰（下载只测"拉到→落盘"，派生只测"原料→产物"）

---

## 结语

`data_download/` 现在长成了 **"快递站 + 自家工厂 + 快照站 + 质检员 + 包装箱分等员"** 的混合体。

它应该只保留快递站职能：

| 该搬走的 | 怎么放 |
|---|---|
| 搬工厂 | `compute_derived_columns.py` / `compute_index_valuation.py` / `_compute_limit_*` |
| 搬快照站 | `consensus_snapshot.py`（取最新年的口径挪走） |
| 搬质检员 | `data_writer` 的 4 个 schema 巡检函数 → `core/store/maintenance/` |
| 改调度 | post-hook 从硬编码改成 hook 注册 |
| 剥业务 | `normalizers.py` 里的 stock_count / TOTAL 默认 / 上限=下限复制 → 显式 `field_default_overrides` |

搬完以后，`data_download/` 真正只回答三件事：**"从哪拉？拉什么？写到哪？"** —— 其余一切留给上层。

---

## 参考

- 正式版审计：`docs/design/data_download_business_logic_audit.md`
- 架构分层规范：`AGENTS.md` §架构 Layer 0..3 单向依赖
- 数据存储规范：`AGENTS.md` §数据存储规范
