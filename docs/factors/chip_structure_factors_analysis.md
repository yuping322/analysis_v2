# 筹码结构因子 — 系统现状与数据来源分析

> 沉淀日期：2026-07-21
> 范围：用户提出的 8 个"筹码结构因子"在 `analysis_v2` 系统中的实现现状与数据来源
> 结论：**8 个里 1 个由现有 `chip_prp` 等价覆盖（仅符号方向相反），其余 7 个完全没有实现**。

---

## 1. 用户列出的 8 个因子

| # | 因子名 | 经济含义 | 算法要点 |
|---|---|---|---|
| 1 | 筹码龄短期占比 | 筹码结构 | 1–10 日形成的筹码占总流通筹码的比例 |
| 2 | 筹码龄长期占比 | 筹码结构 | 101 日以上留存的筹码占总流通筹码的比例 |
| 3 | 筹码价格集中度 | 筹码结构 | 筹码分布的熵值；熵越低筹码越集中 |
| 4 | 盈利筹码压力 | 筹码结构 | 浮盈筹码占比 × 平均浮盈幅度；止盈抛压代理 |
| 5 | 套牢筹码压力 | 筹码结构 | 浮亏筹码占比 × 平均浮亏幅度；解套抛压代理 |
| 6 | 机构筹码集中度 | 筹码结构 | 基于大单资金流推算的机构筹码在不同价位的集中度（赫芬达尔指数） |
| 7 | 散户筹码集中度 | 筹码结构 | 基于小单资金流推算的散户筹码在不同价位的集中度 |
| 8 | 筹码获利中位数 | 筹码结构 | 筹码分布中 50% 分位价格相对当前股价的偏离 |

---

## 2. 系统现状盘点

### 2.1 已注册的筹码类因子

跑 `analysis-v2 factor list` 看到 `chip` category 下共 8 个因子，**全部由 `analysis_v2/factors/chip_distribution.py` 一个文件定义**：

```
chip_asr           活跃筹码比 — ±10%价格区间内筹码占比      (ASR)
chip_cyqk_c        获利比例 — 当前价格以下筹码占比          (CYQK_C)
chip_ckdw          成本重心 — (P50-P_min)/(P_max-P_min)    (CKDW)
chip_prp           价格相对位置 — close/P50 - 1            (PRP)
chip_cost_depth    VWAP成本深度（VWAP在20日区间位置）
chip_vwap_gap_20d  VWAP偏离20日（负向，偏离越大=超买）
chip_vwap_gap_60d  VWAP偏离60日（负向，偏离越大=超买）
chip_turnover_z    换手率Z分数（20日滚动标准化）
```

### 2.2 核心算法概览（`chip_distribution.py:_compute_chip_panel`）

```
DEFAULT_WINDOW = 80         # 80 日滚动窗口
DEFAULT_STEP   = 0.01      # 价格步长
DEFAULT_A      = 1.0       # 衰减系数（与换手率乘积作为当日衰减强度）
ASR_LOWER/UPPER = 0.9/1.1  # ASR 的 ±10% 区间
CKDW_WINSOR_SCALE = 3      # CKDW 用 3σ 缩尾
```

算法主干：

1. 每日把当天的成交量按三角分布映射到价格区间 `[low, high]` 上（三角峰值在 `close`）。
2. 按 `decay = turnover × a` 做 EWMA 式累加，得 N 日累计价格 PDF（变量 `cumpdf`）。
3. 从累计 PDF 提取：
   - `asr` = 价格 `±10%` 区间内筹码占比
   - `cyqk_c` = 当前价以下筹码占比（即获利比例）
   - `p50` = 价格分布的 50% 分位（即筹码成本中位数）
   - `p_max / p_min` = 3σ 缩尾后的高/低价位
4. 因子：
   - `ckdw = (p50 - p_min) / (p_max - p_min)`
   - `prp = close / p50 - 1`

### 2.3 用户 8 因子 vs 系统 8 因子的对照

| # | 用户因子 | 系统是否实现 | 最接近的现有实现 / 备注 |
|---|---|---|---|
| 1 | 筹码龄短期占比（1–10 日新筹码占比） | **❌ 无** | 现有算法是 80 日 EWMA 式累加，没有按"形成时长"分桶的逻辑 |
| 2 | 筹码龄长期占比（101 日以上留存占比） | **❌ 无** | 同上，没有按 age bucket 切片求和 |
| 3 | 筹码价格集中度（熵值） | **❌ 无** | `chip_ckdw` 用 (P50−Pmin)/(Pmax−Pmin) 刻画集中度，**不是熵** |
| 4 | 盈利筹码压力（浮盈占比 × 浮盈幅度） | **❌ 无** | `chip_cyqk_c` 仅算浮盈"占比"，不乘"幅度" |
| 5 | 套牢筹码压力（浮亏占比 × 浮亏幅度） | **❌ 无** | 系统未实现"幅度加权的压力"代理 |
| 6 | 机构筹码集中度（大单资金流 → 赫芬达尔） | **❌ 无** | 完全无；需按大单资金流在不同价位上构建 PDF 再算 HHI |
| 7 | 散户筹码集中度（小单资金流 → 赫芬达尔） | **❌ 无** | 同 6，但用小单 |
| 8 | 筹码获利中位数（P50 相对当前的偏离） | **✅ 等价覆盖** | `chip_prp = close/P50 − 1`（`chip_distribution.py:198, 309`）。即 P50 相对 close 的偏离，方向取负即完全等价 |

**统计**：

- 完全等价：1 个（#8，由 `chip_prp` 覆盖，方向需取负）
- 完全缺失：7 个（#1–#7）

---

## 3. 数据来源分析

### 3.1 因子 1–5、8 所需数据（与 `chip_distribution.py:209` 的 required 列一致）

```python
required = ["close", "high", "low", "volume", "turnover_rate"]
```

| 系统字段 | akshare 表 / 字段 | tushare 表 / 字段 | 是否已采集到本地 |
|---|---|---|---|
| `close` / `high` / `low` | `stock_zh_a_hist`：`收盘` / `最高` / `最低` | `daily.close / high / low` | ✅ `data_cache/market_data/daily/stock_daily/` |
| `volume` | `stock_zh_a_hist.成交量` | `daily.vol` | ✅ 同上 |
| `turnover_rate` | `stock_zh_a_hist.换手率` | `daily_basic.turnover_rate` | ✅ 已合并到 `stock_daily` |
| `vwap`（`chip_cost_depth / chip_vwap_gap_*` 用） | 由 `amount / volume` 反算 | `daily.amount / daily.vol` | ✅ adapter 字段回填 |

参考：

- 现有芯片因子加载逻辑：`analysis_v2/factors/chip_distribution.py:202-216`（`_load_ohlcv_turnover` 函数调 `data_source.get_stock_daily(symbol, adjust="qfq")`）
- 全部因素据可走 `FactorCache.load_market_panel(start, end)` 拉到面板（`analysis_v2/core/factor_cache.py`）

### 3.2 因子 6–7（机构 / 散户筹码集中度）所需数据

需要按"大单 / 小单资金流"分别构建价格 PDF，再算赫芬达尔指数。系统已具备数据接口：

| 字段 | akshare（`stock_individual_fund_flow`） | tushare（`moneyflow`） | 是否已采集 |
|---|---|---|---|
| 大单买入额 / 卖出额（双向） | ❌ akshare 只有净额：`大单净流入-净额` | ✅ `buy_lg_amount` / `sell_lg_amount` | ⚠️ 接口可调，但未每日同步到本地分区 |
| 小单买入额 / 卖出额（双向） | ❌ akshare 只有净额：`小单净流入-净额` | ✅ `buy_sm_amount` / `sell_sm_amount` | ⚠️ 同上 |
| 超大单（更纯机构代理） | `超大单净流入-净额`（净额） | ✅ `buy_elg_amount` / `sell_elg_amount` | ⚠️ 同上 |

#### 关键观察

- **akshare** 的 `stock_individual_fund_flow` 表**只给净额**，无买卖原始额。
- **tushare** 的 `moneyflow` 表给 `buy_lg_amount / sell_lg_amount / buy_sm_amount / sell_sm_amount / buy_elg_amount / sell_elg_amount` 等**双向原始金额**。
- 计算"机构筹码在不同价位的集中度（赫芬达尔）"，**用 tushare `moneyflow` 更合适**：可用买入额把大单分配到当日价格 PDF 的"买入侧"，再用卖出额从累计 PDF 中扣减，得到机构筹码的净累积价格分布。
- 字段映射文档：`analysis_v2/data/tushare-field-mapping.md:172`（`pro.moneyflow()` 个股资金流向），`analysis_v2/data/akshare-field-mapping.md:312`（`ak.stock_individual_fund_flow()` 个股资金流）。

#### 系统当前接口状态

- 已暴露 `AutoDataSource.get_money_flow(symbol, start_date, end_date)`：
  - 注册：`analysis_v2/data/__init__.py:260`
  - 路由：`analysis_v2/data/router.py:244` → `["eastmoney", "tushare"]`（按优先级回退）
  - 抽象：`analysis_v2/data/abstract_data_source.py:485` / `:1809`
  - akshare 实现：`analysis_v2/data/akshare_adapter.py:1852`（直接调 `ak.stock_individual_fund_flow`，做列名标准化）
  - tushare 实现：`analysis_v2/data/tushare_adapter.py:871`（调 `self._pro.moneyflow`）
- **未每日同步到本地**：`moneyflow` / `stock_individual_fund_flow` 不在 `data_download/plans.py` 的 DAILY_PLAN 中，只能按需实时拉。
- 建因子时建议：
  - **脚本内**直接 `source.get_money_flow(symbol, start, end)` 拉取，回填到内存
  - **或**通过 `analysis_v2/api.py:fetch_event()` / `do("fetch_event", table="money_flow", ...)` 路径
  - **或**新增 `data sync plan` 把 `moneyflow` 加到 BULK_PLAN，做每日落盘

---

## 4. 实现缺口

### 4.1 算法层面的缺口

现有 `_compute_chip_panel()` 走"全成交量三角分布 + 换手率 EWMA 衰减累加"路线，**未提供以下两个能力**：

1. **按"形成时长"分桶累加**（用户因子 1、2 需要）
   - 现状：80 日窗口中所有日期都被同一个 `decay = turnover × a` 衰减累加到一个 `cumpdf` 上
   - 缺口：需要额外维护"1–10 日累计 PDF"和"101 日以上累计 PDF"，分别除以"总累计 PDF"得到占比
   - 大致工作量：维护 N 个不同 horizon 的 cumpdf 数组，按 horizon 切片求和

2. **按资金来源分层建 PDF**（用户因子 6、7 需要）
   - 现状：只用 `volume`（成交量）三角分布到价格上，不区分买卖方
   - 缺口：需要"大单买入额"在不同价位上分配（买方主动价通常用当日 high/close 区间）；"大单卖出额"从累计 PDF 中扣减；再做 HHI = Σ(p_i × p_i)
   - 大致工作量：把 `_compute_chip_panel` 改造成可接 `large_buy / large_sell / small_buy / small_sell / volume` 多通道输入

### 4.2 入口层面的缺口

- 现有 `_ChipFactorBase`（`chip_distribution.py:219`）只接 `data_source.get_stock_daily()`，**不接 `get_money_flow`**
- 8 个现有因子的 `category` 全部是 `"chip"`，但**没有 `chip_age_short / chip_age_long / chip_entropy / chip_profit_pressure / chip_loss_pressure / chip_inst_hhi / chip_retail_hhi`** 这 7 个新名

---

## 5. 落地路线建议（不实施，仅给方案）

### 路线 A：最小改动，新增独立因子文件

新建 `analysis_v2/factors/chip_structure.py`，定义 7 个新因子类，复用 `_compute_chip_panel` 的三角 PDF 与 EWMA 衰减逻辑，但：

- 因子 1、2（筹码龄）：在累计 PDF 上额外维护 horizon 标签
- 因子 3（熵）：从累计 PDF 算 `−Σ p_i log p_i`
- 因子 4、5（盈利/套牢压力）：在累计 PDF 上分段乘 `(close − cost)/close` 得到压力积分
- 因子 6、7（机构/散户 HHI）：在 `_ChipFactorBase` 上扩展 `get_money_flow` 调用，做大/小单独立 PDF 累加 + HHI

在 `analysis_v2/factors/__init__.py` 第 178 行 `"chip": ".chip_distribution"` 旁加 `from . import chip_structure`。

### 路线 B：扩展现有 `chip_distribution.py`

把 `_compute_chip_panel` 签名扩展为接 `large_buy / large_sell / small_buy / small_sell / volume / turnover` 多通道，让原 4 因子和新增 7 因子共享一份基础设施。优点：避免代码重复；缺点：现有 4 因子的回归测试需要重跑。

### 数据准备（无论 A/B 都需要）

- **因子 1–5、8**：现有 `data_cache/market_data/daily/stock_daily/` 已就绪，无需额外同步。
- **因子 6–7**：需要把 `moneyflow`（tushare）或 `stock_individual_fund_flow`（akshare）落地到本地：
  - 推荐用 `data sync bulk` 加 stage，按 `date=YYYYMMDD/data.parquet` 分区
  - 或建因子时按需实时拉（缓存到 `data_cache/temp/fund_flow/<symbol>/`）

---

## 6. 一句话总结

> 用户的 8 个筹码结构因子，系统中 **1 个**（#8 筹码获利中位数）由现有 `chip_prp = close/P50 − 1` 等价覆盖（仅符号方向相反），**其余 7 个未实现**。数据上：因子 1–5、8 完全可用现有 `stock_daily`（akshare `stock_zh_a_hist` / tushare `daily + daily_basic`）算出；因子 6–7 需要资金流向明细（akshare `stock_individual_fund_flow` / tushare `moneyflow`，含 `大/小/超大单` 净额或买卖额），系统现已暴露 `AutoDataSource.get_money_flow()` 接口但未每日同步到本地，建因子时需按需拉取。

---

## 附录 A：相关代码位置索引

| 关注点 | 位置 |
|---|---|
| 筹码因子唯一实现文件 | `analysis_v2/factors/chip_distribution.py` |
| 算法核心函数 | `chip_distribution.py:143` `_compute_chip_panel` |
| 三角 PDF 构造 | `chip_distribution.py:53-71` `_triang_pdf` |
| EWMA 衰减累加 | `chip_distribution.py:92-104` `_calc_cumpdf` |
| 获利比例 | `chip_distribution.py:107-115` `_winner_ratio` |
| 50% 分位价 | `chip_distribution.py:118-128` `_cost_quantile` |
| 数据加载 | `chip_distribution.py:202-216` `_load_ohlcv_turnover` |
| 因子基类 | `chip_distribution.py:219-285` `_ChipFactorBase` |
| 4 个核心因子注册 | `chip_distribution.py:288-313` |
| VWAP / cost_depth 因子 | `chip_distribution.py:363-454` |
| Factors 入口注册 chip 模块 | `analysis_v2/factors/__init__.py:177-178` |
| 资金流向数据接口路由 | `analysis_v2/data/router.py:244` |
| 资金流向抽象声明 | `analysis_v2/data/abstract_data_source.py:485, 1809` |
| akshare 实现 | `analysis_v2/data/akshare_adapter.py:1852-1889` |
| tushare 实现 | `analysis_v2/data/tushare_adapter.py:863-945` |
| 字段映射文档（akshare / tushare） | `analysis_v2/data/{akshare,tushare}-field-mapping.md` |
