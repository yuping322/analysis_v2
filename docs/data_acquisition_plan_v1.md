# 数据获取方案 v1

> 生成日期: 2026-06-30
> 目标: 为「四类因子」系统（Defense / Alpha / Theme / SMB）补齐数据，并明确后续因子开发的依赖
> 数据源: Tushare（专业版/Pro）+ AKShare（开源，覆盖Tushare缺口）+ 已有本地缓存
> 工作目录: `/Users/fengzhi/Downloads/git2/analysis_v2`

---

## 0. 现状摘要（已调研）

### 0.1 缓存覆盖（截至 2026-06-30）

| 类别 | 状态 | 关键表 |
|------|------|--------|
| **行情核心** | ✅ 已覆盖 | `stock_daily` 5191d / `stock_valuation` 2056d / `index_daily` 2033d / `industry_daily` 1534d |
| **资金流** | ✅ 已覆盖 | `money_flow` 149d / `north_money` 2690d / `north_holdings` 2024d / `margin_trading` 242d |
| **主题事件** | ⚠️ 部分 | `dragon_tiger` 886d / `block_trade` 809d / `limit_data` 746d |
| **涨跌停池** | ⚠️ 稀疏 | `limit_up_pool` 85d（~1只/日）/ `limit_down_pool` 95d / `limit_stats` 64d |
| **宏观** | ✅ 已覆盖 | `macro_indicator` 8106d / `cpi/ppi/pmi` 220d / `shibor_rate` 2301d |
| **分红事件** | ✅ **藏着的宝** | `meta/dividend` 3609d (1991-2026-06-08) |
| **分红滚动TTM** | ❌ 缺失 | `stock_valuation.dv_ttm` 仅 34d (2026-05-11~06-26) |
| **财务三表** | ❌ **关键缺口** | `finance_indicators` / `fina_indicator` / `income_detailed` / `balance_detailed` / `cashflow_detailed` 全部 MISSING |
| **分析师/研报** | ❌ **关键缺口** | `analyst_forecast` / `analyst_report` MISSING |
| **新闻舆情** | ❌ **关键缺口** | `stock_news` / `news_flash` / `insider_trade` MISSING |
| **概念/成分** | ❌ **关键缺口** | `index_components` / `concept_list` / `concept_member` MISSING |

### 0.2 关键发现

1. **dv_ttm 只有 34 天**，是 `add_dividend_factors` IC 评估只有 17-19d 的根因。**修复路径**：用 `meta/dividend`（3609d 完整事件流）重建滚动 TTM，绕过 `stock_valuation.dv_ttm`。
2. **财务三表全部缺失**，意味着 Quality 因子（profitability / ROAEBITTTM / ACCA / quality_DSRI/GMI/SGAI）当前只能基于估值表，无法真实评估。
3. **概念/成分股缺失**，意味着 `sent_composite` / 题材板块联动 / 行业动量轮动（FF3-style residual industry）无法实现。
4. **涨跌停池 85d × ~1只/日** —— 这是上游接口的固有稀疏性（一个股票多个连续板只算一次进池），不是缓存缺失。

---

## 1. 数据源能力矩阵（Tushare vs AKShare）

| 表 | Tushare | AKShare | 优先级 | 备注 |
|----|---------|---------|--------|------|
| `stock_daily` | ✅ `pro.daily` | ✅ `stock_zh_a_hist` | 已用 | AKShare 兜底 |
| `stock_valuation` | ✅ `pro.daily_basic` | ✅ `stock_zh_a_spot` | 已用 | dv_ttm 仅 Tushare 有 |
| `index_daily` | ✅ `pro.index_daily` | ✅ `stock_zh_index_daily` | 已用 | |
| `industry_daily` | ✅ `pro.index_daily` (sw_l1/l2/l3) | ✅ `stock_board_industry_index_em` | 已用 | |
| `dividend` (event) | ✅ `pro.dividend` | ✅ `stock_history_dividend_detail` | **P0** | 两条互为补充 |
| `finance_indicators` | ✅ `pro.fina_indicator` | ✅ `stock_financial_analysis_indicator_em` | **P0** | AK 一次给 5+ 年 |
| `fina_indicator` | ✅ `pro.fina_indicator_vip` (含ROIC) | ❌ | **P1** | Tushare 专享 |
| `income_detailed` | ✅ `pro.income` (vip) | ✅ `stock_financial_report_sina` | **P1** | AK 字段少 |
| `balance_detailed` | ✅ `pro.balancesheet` | ✅ `stock_balance_sheet_by_report_em` | **P1** | |
| `cashflow_detailed` | ✅ `pro.cashflow` | ✅ `stock_cash_flow_sheet_by_report_em` | **P1** | |
| `analyst_forecast` | ✅ `pro.report_rc` | ⚠️ 部分 (`stock_research_report_em`) | **P1** | Tushare 数据更规整 |
| `analyst_report` | ✅ `pro.analyst_detail` | ✅ `stock_research_report_em` | **P1** | |
| `dragon_tiger` | ✅ `pro.top_list` + `top_inst` | ✅ `stock_lhb_detail_em` | 已用 | |
| `block_trade` | ✅ `pro.block_trade` | ✅ `stock_zt_pool_em` 系列 | 已用 | |
| `limit_up_pool` | ✅ `pro.limit_list_d` (sparse) | ✅ `stock_zt_pool_em` (密集) | **P0 改源** | **改用AK**：逐日拉涨停池，包含连板信息 |
| `limit_down_pool` | ✅ `pro.limit_list_d` | ✅ `stock_zt_pool_dtgc_em` | **P0 改源** | 同上 |
| `concept_list` | ✅ `pro.concept` | ✅ `stock_board_concept_name_em` | **P0** | AK 字段更完整 |
| `concept_member` | ✅ `pro.concept_detail` | ✅ `stock_board_concept_cons_em` | **P0** | |
| `index_components` | ✅ `pro.index_member` | ✅ `stock_zh_index_spot_em` 系列 | **P0** | |
| `stock_news` | ✅ `pro.news` | ✅ `stock_news_em` | **P2** | |
| `news_flash` | ✅ `pro.anns` (重要公告) | ✅ `stock_announcement_em` | **P2** | |
| `insider_trade` | ✅ `pro.stk_holdertrade` | ⚠️ 不全 | **P2** | Tushare 专享 |
| `north_money` | ✅ `pro.moneyflow_hsgt` | ✅ `stock_hsgt_individual_em` | 已用 | |
| `macro_indicator` | ✅ `pro.cn_gdp/cpi/...` | ✅ `macro_china_*` 系列 | 已用 | AK 备用 |

**P0** = 阻塞因子评估的核心缺口  
**P1** = 提升 Quality/Value 维度质量的关键  
**P2** = 信息流因子扩展（情感/公告/研报）

---

## 2. 增量补齐计划

### Phase 1：四类因子的核心数据缺口（1-2 周）

**目标**：让 `defense_alpha_theme.py` 的 170 个因子有真实可信的样本量

#### Task 1.1：分红滚动 TTM 重建（2 天）

**问题**：`stock_valuation.dv_ttm` 仅 34d，所有 `dividend_*` 因子 IC 评估只能跑 17-19d

**方案**：
- 不依赖 `dv_ttm` 字段，从 `meta/dividend/ex_date=*/data.parquet` 重建
- 按 symbol 聚合 3609 个事件日，按日 forward-fill 生成 1991-2026-06-08 的逐股 cash_dividend 流
- 计算 TTM = sum(cash_div over last 252 trading days) / close

**代码位置**：`analysis_v2/factors/portfolio_dividend.py` 已有部分逻辑，需新增
- `build_dividend_ttm_panel(start, end) -> pd.DataFrame[date × symbol]`
- 输出到 `data_cache/factors/dividend_ttm_panel.parquet`

**验证**：4 只样本股 vs `stock_valuation.dv_ttm` 在 2026-06-08 上误差 < 5%

#### Task 1.2：涨跌停池切换至 AKShare 源（1 天）

**问题**：Tushare `limit_list_d` 在 A 股每个交易日只返回约 1 只股票（稀疏），导致 `limit_up_*` 因子 rank 退化

**方案**：
- 修改 `analysis_v2/data_download/fetcher.py` 中 `_fetch_limit_data_single`
- 增加 `_fetch_limit_up_pool_from_ak(date)` 调用 `ak.stock_zt_pool_em(date)`
- 每日期望 ≥ 20 只涨停股
- 与 tushare source 共存，按优先级 AKShare > Tushare 覆盖

**代码改动**：`fetcher.py:1176-1218` 的 `_fetch_limit_data_single` 重构

**验证**：2026-06-09 涨停股数应 ≥ 20 只（用东方财富/同花顺交叉对账）

#### Task 1.3：概念/成分股全量拉取（2 天）

**问题**：缺失 `concept_list` / `concept_member` / `index_components` 阻塞题材维度

**方案**：
- 新增 `DataFetcher._fetch_concept()` 走 AKShare `stock_board_concept_name_em` + `stock_board_concept_cons_em`
- 新增 `_fetch_index_components()` 走 Tushare `index_member_all`
- 触发 `analysis_v2 data sync daily` 增量更新

**代码改动**：新增 fetcher handler（参考已有的 `_fetch_block_deal_summary`）

**验证**：2026-06-26 概念数 ≥ 200 个，成分股覆盖 A 股 ≥ 90%

#### Task 1.4：财务三表 + 财务指标批量回填（3 天）

**问题**：`finance_indicators` / `income_detailed` / `balance_detailed` / `cashflow_detailed` 全部 MISSING

**方案**：
- 调用 `analysis_v2 data sync bulk` 增量拉取（已配置但未触发）
- 失败时回退 AKShare (`stock_financial_report_sina` / `*_by_report_em` 系列)
- 重点字段：
  - `finance_indicators`: roe, roa, gross_margin, net_margin, eps, bps, ocfps
  - `income_detailed`: revenue, op_profit, np, sell_exp, admin_exp, rd_exp
  - `balance_detailed`: total_asset, total_liab, equity, inventory, ar, goodwill
  - `cashflow_detailed`: ocf, capex, fcf, div_paid

**预估**：5000 只 × 20 季度 ≈ 10 万行/表 × 4 表 = 40 万行，AKShare 一次请求限频

**代码改动**：检查 `data_download/plans.py:BULK_PLAN` Stage 1 是否实际触发（已配置）

**验证**：`fast_ic_eval` 重跑后 `defense_profitability` / `defense_accrual_proxy` 的 n_dates 应 ≥ 80（季度数据按 240d rolling）

### Phase 2：信息流因子扩展（2-3 周）

#### Task 2.1：分析师一致预期（3 天）
- 拉取 `analyst_forecast` + `analyst_report`
- 重建 60d 一致预期 EPS、净利同比、ROE 预测
- 因子：`analyst_eps_revision_60d`、`analyst_consensus_change`

#### Task 2.2：机构调研（2 天）
- 拉取 `institutional_research` 已有 schema 但未拉数据
- 因子：`inst_research_count_20d`、`inst_research_intensity`

#### Task 2.3：股东户数变动（2 天）
- 拉取 `shareholder` (Tushare 季度) 已有 schema 但 cache 空
- 因子：`shareholder_count_change_qoq`、`top10_holding_change`

#### Task 2.4：内部人交易（3 天）
- 拉取 `insider_trade` (Tushare `stk_holdertrade`)
- 因子：`insider_net_buy_60d`、`insider_buy_intensity`

### Phase 3：行业动量/概念轮动（2 周）

#### Task 3.1：行业轮动因子（5 天）
- 已实现 `add_sector_rotation_factors` (`evaluate_defense_alpha_theme.py:805`)
- 数据基础：`industry_daily` 已覆盖
- 待开发：行业相对强度、行业 RPS、申万一级行业月度轮动

#### Task 3.2：概念板块联动（5 天）
- 待 Task 1.3 完成概念数据后
- 因子：`concept_strength_5d`、`concept_consecutive_limit`、`concept_member_relative_strength`

---

## 3. 立即可执行的修复（今天）

不依赖新增数据，纯代码改动：

### Fix 3.1：分红因子改用事件流
- 文件：`analysis_v2/evaluation/evaluate_defense_alpha_theme.py`
- 函数：`add_dividend_factors` (line 327)
- 改动：替换 `dv_ttm` 输入为 `build_dividend_ttm_panel()` 输出
- 预期：`dividend_*` 因子 n_dates 从 17-19 提升到 ≥ 150

### Fix 3.2：涨跌停池数据源切换
- 文件：`analysis_v2/data_download/fetcher.py`
- 函数：`_fetch_limit_data_single` (line 1176)
- 改动：增加 AKShare `stock_zt_pool_em` 作为主源

### Fix 3.3：触发现有 bulk 下载
- 命令：`uv run analysis-v2 data sync bulk`
- 效果：拉取财务三表 + 股东结构 + 财务指标

---

## 4. 优先级排序

```
P0 (本周) ─── 阻塞因子评估 ──────────────
  1. Fix 3.1 分红事件流重建           [2d]  ★ 直接提升 5 个 dividend_* 因子
  2. Fix 3.2 涨跌停池切源             [1d]  ★ 解开 limit_up_* 稀疏
  3. Task 1.3 概念/成分股全量         [2d]  ★ 解锁 Theme 维度
  4. Fix 3.3 触发 bulk 下载           [3d]  ★ 解锁 Quality 维度的真实数据

P1 (下周) ─── 提升维度质量 ──────────────
  5. Task 2.1 分析师预期              [3d]
  6. Task 2.3 股东户数                [2d]
  7. Task 2.2 机构调研                [2d]
  8. Task 3.1 行业轮动因子            [5d]

P2 (月内) ─── 信息流扩展 ──────────────
  9. Task 2.4 内部人交易             [3d]
  10. Task 1.1 涨跌停池/题材板块联动  [5d]
  11. Task 3.2 概念板块联动           [5d]
```

---

## 5. 验收标准

每完成一个 Task，需满足：

1. **数据完整性**：目标表 n_dates 与日历天数一致（误差 < 5%）
2. **字段覆盖**：核心字段 (dv_ttm, roe, roa, ...) 缺失率 < 10%
3. **因子 n_dates 提升**：
   - `dividend_*` 因子: 17-19d → ≥ 150d
   - `limit_up_*` 因子: NaN → ≥ 60d
   - `defense_quality_*` 因子: 当前 161d → ≥ 80d (注：季度滚动窗口限频)
4. **新增因子 IC 评估**：每个新因子 IC 可计算 (n_dates ≥ 30)

---

## 6. 代码组织

新增/修改文件：

```
analysis_v2/
├── data_download/
│   └── fetcher.py              # [修改] _fetch_limit_data_single 切换源
├── factors/
│   └── portfolio_dividend.py   # [修改] 新增 build_dividend_ttm_panel
├── evaluation/
│   └── evaluate_defense_alpha_theme.py  # [修改] add_dividend_factors 用事件流
└── data/
    └── concept_loader.py       # [新增] 概念/成分股加载器
```

---

## 7. 风险与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| Tushare Pro 限频 | 财务三表 5000 只 × 20 季拉取慢 | 启用 AKShare 兜底；按 symbol 分批 |
| AKShare 接口变更 | 涨跌停池接口失效 | 双源（Tushare + AKShare）冗余 |
| 概念成员频繁变动 | snapshot vs 当期不一致 | 拉取 `concept_member` 时按报告日存档 |
| 内部人交易数据量大 | 存储膨胀 | 仅保留近 5 年，按 symbol hash 分片 |

---

## 8. 后续：因子开发路线图

数据补齐完成后，因子开发优先级：

### 8.1 立即可加（数据已具备）
- 行业动量轮动：基于 `industry_daily` 已有的 `add_sector_rotation_factors`
- 信息离散度（PIN/VPIN）：基于 `money_flow` 已有，加 `vpin_*` 12 个因子已存在但需提高数据长度
- 题材连板强度：基于切换源后的 `limit_up_pool`，新增 `consecutive_limit_count`

### 8.2 数据补齐后可加
- 分析师预期因子群（Phase 2 完成）
- 股东户数因子群（Phase 2 完成）
- 内部人交易因子群（Phase 2 完成）

### 8.3 数据成熟后可加
- 行业 RPS（相对强弱）
- 概念板块联动
- Baker-Wurgler 综合情绪指数（已实现 `sent_composite` 但需扩 IPO 数量、封闭基金折价等子项）
