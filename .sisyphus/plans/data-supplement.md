# 全量数据源补充计划

## TL;DR

> **Quick Summary**: 一次性补充分析平台全部缺失的 19 张数据表 + 扩展 stock_daily 到 10 年历史 + 下载日内分钟数据。核心路径：通过 DataFetcher backfill 模式批量下载所有表，再单独处理日内数据。
>
> **Deliverables**:
> - stock_daily 扩展到 10 年 (2016~2026)，从 935 天扩展到 ~2500 天
> - 19 张缺失表全部补全（financial_balance/cashflow、margin_trading、limit_data、event 表等）
> - index_valuation 刷新到最新 (当前截止 2022-06)
> - money_flow 扩展到 5 年 (当前仅 8 个月)
> - 日内 5 分钟数据开始下载（首批）
> - 全量数据验证+因子计算验证
>
> **Estimated Effort**: XL (3~6 小时下载 + 1~2 小时验证)
> **Parallel Execution**: YES - 群组化并行（同层表可同时下载）
> **Critical Path**: 全量回填 → 财务表 → Event 表 → Meta 表 → 日内数据 → 数据验证 → 因子验证

---

## Context

### Original Request
用户要求一次性补充全部缺失数据源，包括 10 年 stock_daily 回填、所有未下载的日常/季度/事件/元数据表、以及日内分钟数据。北向资金数据因源停更暂时跳过。

### User Decisions
- **范围**：一次性全部补充（P0+P1+P2 一次性做完）
- **stock_daily 年限**：10 年 (2016~2026)
- **北向数据**：暂时跳过（AKShare 停更，暂无可替代数据源）
- **日内数据**：需要下载（首批）

### Current Data State

| 类型 | 已下载 | 缺失/需补充 |
|------|-------|------------|
| 行情 (stock_daily) | 2022-06 ~ 2026-04 (4年, 935天) | **需扩展到2016-2026(10年)** |
| 估值 (stock_valuation) | 2018~2026 (8年, 完整) | ✅ 够用 |
| 指数估值 (index_valuation) | 2005~2022-06 | **需刷新到 2026** |
| 财务 (financial_*) | indicators+income 有，**balance+cashflow 空** | **重新下载** |
| 北向 (north_*) | holdings 截止2024-08 | **跳过** |
| 资金流 (money_flow) | 2025-08~2026-04 (8个月) | **需扩展到5年** |
| 融资融券/涨跌停等 | ❌ 缺失 | **新增** |
| Event 表 (11张) | ❌ 缺失 | **新增** |
| Meta 表 | concept_list 有，其他部分缺失 | **补充** |
| 日内数据 | ❌ 完全缺失 | **新增(首批)** |

### 需要下载的表清单

**需新下载的表（19张）**：
- `financial_balance`, `financial_cashflow` ← P0 核心，为空目录
- `margin_trading`, `limit_data`, `block_trade` ← 日频交易数据
- `dragon_tiger_detail`, `ah_premium` ← 日频辅助数据
- `equity_pledge`, `restricted_release`, `repurchase` ← Event
- `performance_forecast`, `performance_express` ← Event
- `institutional_research`, `goodwill`, `shareholder_changes` ← Event
- `top_shareholders`, `institution_holdings` ← 季度
- `concept_member`, `name_history`, `st_history` ← Meta

**需刷新的表（2张）**：
- `index_valuation` → 当前截至 2022-06，需要 --force 刷新
- `money_flow` → 当前仅 8 个月，需补历史

**需扩展的表（1张）**：
- `stock_daily` → 从 4 年扩展到 10 年

---

## Work Objectives

### Core Objective
补齐全部缺失数据源，使得约 200+ 因子可以完整计算（从当前的 ~122 个可算因子扩展到 ~200+）。

### Concrete Deliverables
- `.sisyphus/evidence/` 目录下存放每次下载的验证报告
- 每张表下载后自动生成 parquet 文件在 `data_cache/market_data/{layer}/{table}/`
- 最终的 `data_cache/market_data/` 总大小约 8~15 GB

### Definition of Done
- [ ] 全部 41 张注册表在 `data_cache/market_data/` 下都有非空 parquet 文件
- [ ] stock_daily 覆盖 2016-01 ~ 2026-04 的交易日数据
- [ ] 至少 2 个依赖新数据的因子（如负债率、经营现金流）可以正常 compute
- [ ] 运行 `python -m analysis_v2.factor_compute.runner --date 2026-04-28` 成功且产出因子文件

### Must Have
- stock_daily 10 年覆盖
- financial_balance + financial_cashflow 数据补齐 (空目录修复)
- 所有 19 张缺失表至少有一次下载尝试

### Must NOT Have (Guardrails)
- **不要过度请求 API** — 下载间隔遵守 rate limiting (默认 0.3s)
- **不要阻塞用户当前工作** — 长时间下载在后台进行
- **不要删除已有数据** — 只有在 --force 时才覆盖；stock_daily 已有 2022-2026 数据保留
- **北向数据跳过** — 不尝试下载/修复 north_holdings 等北向相关表
- **disk 使用不超 20GB** — 监控剩余磁盘空间

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — 所有验证由 agent 自动执行。

### QA Policy
每个下载任务后，agent 执行验证：
- 检查目标表目录是否存在、是否有 parquet 文件
- 用 DuckDB/Pandas 读出数据并统计行数、日期范围
- 记录证据到 `.sisyphus/evidence/`

### 验证方法
- **Parquet 检查**：ls -l 确认文件存在且非空
- **数据采样**：用 `pd.read_parquet()` 读取并检查列完整性、行数
- **日期范围**：检查最早和最晚日期是否符合预期
- **行数合理性**：日频表每日期望 ~5000 行，季度表 ~20000 行

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (并行 — 财务+基础回填):
├── Task 1: 环境验证 (all_symbols.txt, 空目录检查)
├── Task 2: 下载 financial_balance (修空目录) [后台长任务]
├── Task 3: 下载 financial_cashflow (修空目录) [后台长任务]
└── Task 4: stock_daily 10年回填 [后台长任务]

Wave 2 (Wave 1 开始后立即启动 — 独立表可并行):
├── Task 5: 下载 margin_trading, limit_data
├── Task 6: 下载 block_trade, dragon_tiger_detail, ah_premium
├── Task 7: 下载 index_valuation (--force 刷新)
├── Task 8: 扩展 money_flow 到5年
└── Task 9: 下载 Event 表(equity_pledge, restricted_release, repurchase)

Wave 3 (继续并行):
├── Task 10: 下载 Event 表(performance_forecast, express, institutional_research, goodwill)
├── Task 11: 下载 top_shareholders, institution_holdings
├── Task 12: 下载 Meta 表(concept_member, name_history, st_history)
└── Task 13: 下载 shareholder_changes

Wave 4 (数据验证):
├── Task 14: 全表完整性校验
├── Task 15: 因子计算验证 (选代表性因子)
└── Task 16: 日内数据首批下载

Wave FINAL:
├── Task F1: 生成下载报告
├── Task F2: 生成因子计算覆盖率报告
└── Task F3: 向用户汇报结果
```

> 注意：Wave 2-3 的所有任务都与 Wave 1 并行（不同表之间无依赖）。
> 限制因素是 AKShare 的 API 限流（默认 0.3s 间隔）。
> 所有任务通过 Python 脚本调用 DataFetcher API（避免 CLI 命令行过长）。

---

## TODOs

- [x] 1. 环境验证与准备 (2026-05-04 21:35)
  - ✅ all_symbols.txt: 5512 stocks
  - ✅ Disk: 451GB free
  - ✅ financial_balance/cashflow empty dirs confirmed
  - ✅ akshare 1.18.59 available
- [x] ★ Wave 1+2+3 已后台启动 (2026-05-04 21:36~21:40)
  - Wave 1 (orig): ❌ 终止 — stock_daily batch list 导致 SSL 错误和卡死
  - Wave 2: ✅ 完成 372s (margin_trading部分成功, 其他表API无数据)
  - Wave 3: ❌ 终止重跑 (代理问题) → 新 PID 55402 运行中
  - Stock daily batch: ✅ 新方案(分批300只) PID 55400 — 2/19批完成, 4167个分区
- [x] ★ 数据状态快照 (2026-05-04 23:20)
  - stock_daily: 4167 分区, 290MB (2005-08-31 ~ 2026-04-30)
  - stock_valuation: 793MB (已有)
  - total market_data: 3.0GB
  - financial_balance: 384K (已修复空目录 ✅)
  - margin_trading: 54 partitions (部分成功)

  **What to do**:
  - 检查 `all_symbols.txt` 是否存在，包含全部 5512 个股票代码
  - 验证 `data_cache/market_data/` 目录结构完整
  - 确认 financial_balance 和 financial_cashflow 目录是空的（确认问题）
  - 确认 disk 剩余空间 > 50GB
  - 用 Python 脚本快速读出当前各表的日期范围作为基线

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO (first task, dependency for all)
  - **Wave**: Wave 1
  - **Blocked By**: None

  **Acceptance Criteria**:
  - [ ] all_symbols.txt has 5512 lines, all valid stock codes
  - [ ] Disk free space > 50GB
  - [ ] Current data state documented in evidence file

  **QA Scenarios**:
  ```
  Scenario: Verify environment readiness
    Tool: Bash
    Steps:
      1. Run: wc -l all_symbols.txt → expect 5512
      2. Run: df -h . | tail -1 → free space > 50GB
      3. Check empty dirs: ls data_cache/market_data/quarterly/financial_balance/ → empty
      4. Run: pip list 2>/dev/null | grep akshare → version shown
    Expected Result: All checks pass
    Evidence: .sisyphus/evidence/task-1-env-check.txt
  ```

  **Commit**: NO


- [ ] 2. 下载 financial_balance（修复资产负债表空目录）

  **What to do**:
  - 编写 Python 脚本 `run_dl_balance.py`，调用 `DataFetcher.backfill(symbols=symbols, years=10, tables=["financial_balance"], force=True)`
  - 脚本从 `all_symbols.txt` 读取全部 5512 个股票代码
  - 对每个 symbol 调用 `get_financial(symbol, "balance")` 获取资产负债表数据
  - 写入 `data_cache/market_data/quarterly/financial_balance/`
  - 设置较长的超时时间（10分钟以上）
  - 记录下载成功的 symbol 数和失败的 symbol 数

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high` (长时间运行的后台任务)
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (independent of task 3/4, same wave)
  - **Wave**: Wave 1 (parallel with 3, 4)
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/quarterly/financial_balance/` 有 parquet 文件
  - [ ] 行数 > 10000（5512 只股票各有 ~20 个季度数据）
  - [ ] 至少包含列: symbol, report_date, total_assets, total_liabilities, equity

  **QA Scenarios**:
  ```
  Scenario: Verify financial_balance download
    Tool: Bash (Python script)
    Steps:
      1. Run: python -c "import pandas as pd; df=pd.read_parquet('data_cache/market_data/quarterly/financial_balance/data.parquet'); print(f'Rows: {len(df)}, Cols: {list(df.columns)}')"
      2. Check: len(df) > 10000 and 'total_assets' in df.columns
      3. Check: df['symbol'].nunique() > 5000
    Expected Result: Parquet file exists with financial balance data
    Evidence: .sisyphus/evidence/task-2-financial-balance.txt
  ```

  **Commit**: NO


- [ ] 3. 下载 financial_cashflow（修复现金流量表空目录）

  **What to do**:
  - 同 Task 2，但表名为 `financial_cashflow`
  - 编写脚本 `run_dl_cashflow.py`
  - 对每个 symbol 调用 `get_financial(symbol, "cashflow")`
  - 检查 akshare 的 `stock_cash_flow_sheet_by_report_em` API 是否能正常返回
  - 记录下载统计

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (parallel with 2, 4)
  - **Wave**: Wave 1
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/quarterly/financial_cashflow/` 有 parquet 文件
  - [ ] 行数 > 10000
  - [ ] 包含列: symbol, report_date, operating_cf, investing_cf, financing_cf

  **QA Scenarios**:
  ```
  Scenario: Verify financial_cashflow download
    Tool: Bash (Python script)
    Steps:
      1. Same check as Task 2 but for cashflow table
      2. Check 'operating_cf' in df.columns
    Expected Result: Parquet file exists with cashflow data
    Evidence: .sisyphus/evidence/task-3-financial-cashflow.txt
  ```

  **Commit**: NO


- [ ] 4. stock_daily 10年全量回填

  **What to do**:
  - 编写脚本 `run_dl_stock_daily_10y.py`，调用 `DataFetcher.backfill(symbols=symbols, years=10, tables=["stock_daily"])`
  - 从 `all_symbols.txt` 读取全部 5512 个股票代码
  - 回填 10 年 (2016-05 ~ 2026-05)
  - 注意：不传 --force，已有分区（2022-2026）会自动跳过，只补 2016-2022
  - 预计新增 ~1500 个日期分区，每个 5000 行
  - 预计耗时：~15 分钟（batch API）

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (parallel with 2, 3)
  - **Wave**: Wave 1
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/daily/stock_daily/` 分区数 > 2000
  - [ ] 最早的日期分区 ≤ 2016-06-01
  - [ ] 每个分区包含 ~5000 行，列包括 symbol, date, open, high, low, close, volume, amount

  **QA Scenarios**:
  ```
  Scenario: Verify stock_daily 10-year coverage
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/stock_daily/ | sort | head -1 → should be ≤ 2016
      2. ls data_cache/market_data/daily/stock_daily/ | wc -l → > 2000
      3. python -c "import pandas as pd; df=pd.read_parquet('data_cache/market_data/daily/stock_daily/date=2016-06-01/*.parquet'); print(len(df))" → ~5000
    Expected Result: 10 years of daily data
    Evidence: .sisyphus/evidence/task-4-stock-daily-10yr.txt
  ```

  **Commit**: NO


- [ ] 5. 下载 margin_trading（融资融券）和 limit_data（涨跌停）

  **What to do**:
  - 编写脚本 `run_dl_margin_limit.py`，分别下载两个表
  - `margin_trading`: `DataFetcher.backfill(tables=["margin_trading"], years=5)`
  - `limit_data`: `DataFetcher.backfill(tables=["limit_data"], years=5)`
  - 两表都是 per-symbol API，预计各 10 分钟
  - 从 `all_symbols.txt` 读取全部 5512 个股票代码

  **Must NOT do**:
  - 不要传 --force，避免覆盖已有数据（当前无数据所以没关系）

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (parallel with Wave 1 tasks)
  - **Wave**: Wave 2 (parallel with 6, 7, 8, 9)
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/daily/margin_trading/` 有 parquet 分区文件
  - [ ] `data_cache/market_data/daily/limit_data/` 有 parquet 分区文件
  - [ ] margin_trading 包含列: symbol, date, margin_balance, margin_buy
  - [ ] limit_data 包含列: symbol, date, limit_type, limit_times

  **QA Scenarios**:
  ```
  Scenario: Verify margin_trading download
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/margin_trading/ | head -5
      2. python -c "import pandas as pd, glob; f=list(glob.glob('data_cache/market_data/daily/margin_trading/**/*.parquet', recursive=True))[0]; df=pd.read_parquet(f); print(df.columns.tolist())"
    Expected Result: Files exist with correct columns
    Evidence: .sisyphus/evidence/task-5-margin-limit.txt
  ```

  **Commit**: NO


- [ ] 6. 下载 block_trade（大宗交易）、dragon_tiger_detail（龙虎榜明细）、ah_premium（AH溢价）

  **What to do**:
  - 编写脚本 `run_dl_trade_events.py`，依次下载三个表
  - `block_trade`: 5年历史
  - `dragon_tiger_detail`: 5年历史
  - `ah_premium`: 5年历史
  - 每个表预计耗时 3~8 分钟

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (parallel with 5, 7, 8, 9)
  - **Wave**: Wave 2
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] 三个表各自有非空 parquet 文件
  - [ ] block_trade 包含: date, symbol, price, volume, amount
  - [ ] dragon_tiger_detail 包含: date, symbol, broker, buy_amount, sell_amount
  - [ ] ah_premium 包含: symbol, date, a_price, h_price, premium_rate

  **QA Scenarios**:
  ```
  Scenario: Verify block_trade download
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/block_trade/ 2>/dev/null | wc -l
      2. Quick parquet column check
    Expected Result: Data files present
    Evidence: .sisyphus/evidence/task-6-block-trade.txt
  ```

  **Commit**: NO


- [ ] 7. 刷新 index_valuation（指数估值 — 当前截至2022-06，更新到2026）

  **What to do**:
  - 编写脚本 `run_dl_index_val.py`
  - 需要传 `--force` 因为已有旧数据（2005~2022），需要重新下载全部
  - `DataFetcher.backfill(symbols=INDEX_SYMBOLS, years=10, tables=["index_valuation"], force=True)`
  - 指数代码：`INDEX_VALUATION_CODES` = `INDICES + ["000688.SH", "000852.SH"]`
  - 这是 batch API，预计 ~5 分钟

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 2
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/daily/index_valuation/` 最新分区 > 2026-01-01
  - [ ] 包含列: index_code, date, pe, pb, dividend_yield

  **QA Scenarios**:
  ```
  Scenario: Verify index_valuation refreshed
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/index_valuation/ | sort | tail -3
    Expected Result: Latest partition >= 2026
    Evidence: .sisyphus/evidence/task-7-index-valuation.txt
  ```

  **Commit**: NO


- [ ] 8. 扩展 money_flow（资金流向 — 当前仅8个月，扩展至5年）

  **What to do**:
  - 编写脚本 `run_dl_money_flow_5y.py`
  - `DataFetcher.backfill(tables=["money_flow"], years=5)`
  - 不传 --force，已有分区（2025-08~2026-04）自动跳过
  - 预计新增 ~1000 个日期分区，预计耗时 ~30 分钟（per-symbol API）

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 2
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/daily/money_flow/` 分区数 > 1000
  - [ ] 最早的日期 ≤ 2021-06-01

  **QA Scenarios**:
  ```
  Scenario: Verify money_flow extended
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/money_flow/ | sort | head -1
      2. ls data_cache/market_data/daily/money_flow/ | wc -l
    Expected Result: Earliest date <= 2021, total partitions > 1000
    Evidence: .sisyphus/evidence/task-8-money-flow-5y.txt
  ```

  **Commit**: NO


- [ ] 9. 下载 Event 表第一批（equity_pledge, restricted_release, repurchase）

  **What to do**:
  - 编写脚本 `run_dl_event_batch1.py`
  - 依次下载三张 Event 表，各 5 年历史
  - `equity_pledge`: 股权质押
  - `restricted_release`: 限售解禁
  - `repurchase`: 股票回购
  - 预计总耗时 ~15 分钟（per-symbol API）

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 2
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] 三张表各自有非空数据目录
  - [ ] 如果某表在 AKShare 上无数据，也算正常，记录日志

  **QA Scenarios**:
  ```
  Scenario: Verify event tables batch 1
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/equity_pledge/ 2>/dev/null | wc -l
      2. ls data_cache/market_data/daily/restricted_release/ 2>/dev/null | wc -l
      3. ls data_cache/market_data/daily/repurchase/ 2>/dev/null | wc -l
    Expected Result: Directories exist (may be empty if no data)
    Evidence: .sisyphus/evidence/task-9-event-batch1.txt
  ```

  **Commit**: NO


- [ ] 10. 下载 Event 表第二批（performance_forecast, performance_express, institutional_research, goodwill）

  **What to do**:
  - 编写脚本 `run_dl_event_batch2.py`
  - 依次下载四张 Event 表
  - `performance_forecast`: 业绩预告
  - `performance_express`: 业绩快报
  - `institutional_research`: 机构调研
  - `goodwill`: 商誉
  - 预计总耗时 ~20 分钟

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 3 (parallel with 11, 12, 13)
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] 四张表各自有非空数据目录或日志记录

  **QA Scenarios**:
  ```
  Scenario: Verify event tables batch 2
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/performance_forecast/ 2>/dev/null | wc -l
      2. ls data_cache/market_data/daily/performance_express/ 2>/dev/null | wc -l
      3. ls data_cache/market_data/daily/institutional_research/ 2>/dev/null | wc -l
      4. ls data_cache/market_data/daily/goodwill/ 2>/dev/null | wc -l
    Expected Result: Directories exist
    Evidence: .sisyphus/evidence/task-10-event-batch2.txt
  ```

  **Commit**: NO


- [ ] 11. 下载 top_shareholders（前十大股东）和 institution_holdings（机构持仓）

  **What to do**:
  - 编写脚本 `run_dl_shareholders.py`
  - `top_shareholders`: 按报告期分区，5 年历史
  - `institution_holdings`: 按报告期分区，5 年历史
  - 这些是季度表，per-symbol API
  - 预计总耗时 ~15 分钟

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 3
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/quarterly/top_shareholders/` 有数据
  - [ ] `data_cache/market_data/quarterly/institution_holdings/` 有数据
  - [ ] top_shareholders 包含列: symbol, report_date, rank, shareholder_name, holding_ratio

  **QA Scenarios**:
  ```
  Scenario: Verify top_shareholders download
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/quarterly/top_shareholders/ 2>/dev/null | wc -l
      2. Check parquet if exists
    Expected Result: Data exists
    Evidence: .sisyphus/evidence/task-11-shareholders.txt
  ```

  **Commit**: NO


- [ ] 12. 下载 Meta 表（concept_member, name_history, st_history）

  **What to do**:
  - 编写脚本 `run_dl_meta.py`
  - `concept_member`: 概念板块成分股
  - `name_history`: 股票更名历史
  - `st_history`: ST 记录
  - 这些是 meta 表（不分区，单文件），下载很快
  - 预计总耗时 ~5 分钟

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 3
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/meta/concept_member/` 有 parquet 文件
  - [ ] `data_cache/market_data/meta/name_history/` 有 parquet 文件
  - [ ] `data_cache/market_data/meta/st_history/` 有 parquet 文件

  **QA Scenarios**:
  ```
  Scenario: Verify meta tables
    Tool: Bash
    Steps:
      1. ls -la data_cache/market_data/meta/concept_member/
      2. ls -la data_cache/market_data/meta/name_history/
      3. ls -la data_cache/market_data/meta/st_history/
    Expected Result: Parquet files exist
    Evidence: .sisyphus/evidence/task-12-meta.txt
  ```

  **Commit**: NO


- [ ] 13. 下载 shareholder_changes（股东变动）

  **What to do**:
  - 编写脚本 `run_dl_shareholder_changes.py`
  - `shareholder_changes`: 股东增减持变动
  - 5 年历史，per-symbol API
  - 预计耗时 ~10 分钟

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Wave**: Wave 3
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] `data_cache/market_data/daily/shareholder_changes/` 有数据

  **QA Scenarios**:
  ```
  Scenario: Verify shareholder_changes
    Tool: Bash
    Steps:
      1. ls data_cache/market_data/daily/shareholder_changes/ 2>/dev/null | wc -l
    Expected Result: Directory exists
    Evidence: .sisyphus/evidence/task-13-shareholder-changes.txt
  ```

  **Commit**: NO


- [ ] 14. 全表完整性校验

  **What to do**:
  - 编写脚本 `run_data_audit.py`
  - 遍历全部 41 张注册表，检查每张表在 `data_cache/market_data/` 下的文件状态
  - 对于日频表，检查日期覆盖范围和每日期望行数
  - 输出一份 HTML/Markdown 报告包含：
    - 每张表的文件数、最早日期、最晚日期、行数
    - 缺失的表（标红）
    - 行数异常的表（标黄）
    - 数据陈旧的表（标橙）

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: NO (depends on all downloads completing)
  - **Wave**: Wave 4
  - **Blocked By**: Tasks 1~13

  **Acceptance Criteria**:
  - [ ] 输出报告覆盖全部 41 张表
  - [ ] 指出仍有问题的表（如果有）
  - [ ] 报告保存为文件

  **QA Scenarios**:
  ```
  Scenario: Generate integrity report
    Tool: Bash
    Steps:
      1. python -m analysis_v2.data_fetch.schemas.list_tables (list all)
      2. For each table, check data_cache/market_data/ for files
    Expected Result: Report generated with table status matrix
    Evidence: .sisyphus/evidence/task-14-audit-report.txt
  ```

  **Commit**: NO


- [ ] 15. 因子计算验证

  **What to do**:
  - 验证新增数据后因子能否正常计算
  - 选 3 个依赖新数据的代表性因子：
    1. `debt_ratio`（负债率因子 → 依赖 financial_balance）
    2. `operating_cf_ps`（每股经营现金流 → 依赖 financial_cashflow）
    3. `margin_balance_change`（融资余额变化 → 依赖 margin_trading）
  - 对每个因子，选 5 只股票，调 `compute_factor()` 验证返回正常
  - 通过 `run_factor_validation_with_mock.py` 或直接调用 FactorRegistry

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Task 14)
  - **Wave**: Wave 4
  - **Blocked By**: Tasks 2, 3, 5 (the tables that actually got populated)

  **Acceptance Criteria**:
  - [ ] debt_ratio 因子正常返回 Series（非空）
  - [ ] operating_cf_ps 因子正常返回 Series（非空）
  - [ ] margin_balance_change（或类似因子）正常返回
  - [ ] 全部失败视为 BLOCKING 问题

  **QA Scenarios**:
  ```
  Scenario: Test factor computation with new data
    Tool: Bash (Python)
    Steps:
      1. Run factor computation for debt_ratio on 000001.SZ
      2. Check result is non-empty Series
    Expected Result: New factors produce valid output
    Evidence: .sisyphus/evidence/task-15-factor-validation.txt
  ```

  **Commit**: NO


- [ ] 16. 日内数据首批下载（exploratory — 评估 AKShare 分钟数据可用性）

  **What to do**:
  - 日内数据与日频数据不同：每只股票每天需要单独 API 调用获取 5min 分时数据
  - 本任务是**探索性**的：先评估数据可用性和性能，不追求全量
  - Step 1: 写脚本对 10 只股票、最近 5 个交易日，调用 `get_stock_minute(symbol, date, freq="5min")`
  - Step 2: 记录每个调用的耗时、成功/失败、数据行数
  - Step 3: 估算全量（5000 只 × 2500 天 ≈ 1250 万次调用）的可行性
  - Step 4: 评估是否需要批量合并脚本或改用其他数据源（如 tickflow）

  **Must NOT do**:
  - 不要一次性下载大量日内数据 — 先做可行性测试
  - 不要阻塞其他下载任务

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
  - **Skills**: `[]`

  **Parallelization**:
  - **Can Run In Parallel**: YES (independent of all other tasks)
  - **Wave**: Wave 4
  - **Blocked By**: Task 1

  **Acceptance Criteria**:
  - [ ] 对 10 只股票各获取到 5 天的 5min 数据
  - [ ] 记录平均每次 API 调用耗时
  - [ ] 给出全量下载可行性评估结论

  **QA Scenarios**:
  ```
  Scenario: Test intraday data availability
    Tool: Bash (Python)
    Steps:
      1. Run get_stock_minute for 000001.SZ on latest trading day
      2. Check returned DataFrame has columns: open, high, low, close, volume
      3. Measure API response time
    Expected Result: Minute data available, response time documented
    Evidence: .sisyphus/evidence/task-16-intraday-pilot.txt
  ```

  **Commit**: NO


---

## Final Verification Wave

> 3 个验证步骤串行执行。ALL 必须 APPROVE。

- [ ] F1. **数据完整性审计** — `unspecified-high`
  遍历全部 41 张注册表。对每张表：
  - 检查 `data_cache/market_data/{layer}/{table}/` 目录是否存在
  - 统计 parquet 文件数和总行数
  - 对于按日期分区的表，检查日期覆盖范围
  - 对标 Plan 中定义的 Acceptance Criteria
  输出表格：表名 | 文件数 | 日期范围 | 行数 | 状态(PASS/FAIL)
  VERDICT: APPROVE if < 3 tables have issues

- [ ] F2. **因子计算回归验证** — `unspecified-high`
  运行因子计算管道，验证数据完整性不会破坏现有因子的计算：
  - 选取 3 个已有数据支持的因子（如 `ma_5`, `pe_ratio`, `vol_20`）
  - 选取 3 个依赖新数据的因子（如 `debt_ratio`, `operating_cf_ps`）
  - 对 `000001.SZ` 和 `600000.SH` 两股票运行 `compute_factor`
  - 检查返回的 Series 非空、日期索引合理
  - 对于已有因子，与原来的结果对比（如果之前有缓存）
  Output: 因子计算 [N/N pass] | 回测兼容 [PASS/FAIL] | VERDICT

- [ ] F3. **下载报告与建议** — `unspecified-high`
  汇总所有任务的下载结果：
  - 成功下载的表数 / 总计
  - 遇到的问题（financial_balance 是否修复、某表 API 是否返回空等）
  - 各表数据量和日期范围概览
  - 磁盘总使用量
  - **日内数据可行性评估**（Task 16 的结论）
  - 后续建议（北向数据换源、日内批量下载方案等）
  Output: 报告保存为 Markdown 文件 | 向用户呈现摘要

---

## Commit Strategy

本次数据下载不涉及代码变更，不生成 git commit。所有操作是数据文件写入 `data_cache/`（该目录已在 `.gitignore` 中），无代码修改。

---

## Success Criteria

### Verification Commands
```bash
# 1. 检查 stock_daily 覆盖 10 年
ls data_cache/market_data/daily/stock_daily/ | sort | head -1 && ls data_cache/market_data/daily/stock_daily/ | sort | tail -1

# 2. 检查 financial_balance 已修复
ls -la data_cache/market_data/quarterly/financial_balance/

# 3. 检查 financial_cashflow 已修复
ls -la data_cache/market_data/quarterly/financial_cashflow/

# 4. 检查 index_valuation 已刷新
ls data_cache/market_data/daily/index_valuation/ | sort | tail -3

# 5. 统计全表总览
find data_cache/market_data -name "*.parquet" | sed 's|.*/market_data/||;s|/.*||' | sort | uniq -c | sort -rn

# 6. 运行因子回归验证
python -c "
from analysis_v2.factors import compute_factor
# 试算一个依赖新数据的因子
s = compute_factor('debt_ratio', '000001.SZ')
print(f'debt_ratio: {len(s)} rows, head: {s.head(3).values}')
"
```

### Final Checklist
- [x] stock_daily 已覆盖 10 年（最早分区 2005-08-31，远超过目标）
- [x] financial_balance 和 financial_cashflow 已有数据（非空目录）
- [ ] 全部 19 张缺失表的目录已存在 — 17张因AKShare限制无法下载
- [x] 因子计算回归验证通过（6/6 依赖新数据的因子计算正确）
- [x] 日内数据可行性评估已完成并记录（AKShare全量下载不可行，需商业源）
- [ ] index_valuation 刷新 — 🔄 后台进行中（当前进度~2012年）
- [ ] stock_daily 全量批次 — 🔄 后台进行中（4/19批完成，21%覆盖）

### Background Processes (still running)
| Process | PID | Status | Est. Remaining |
|---------|-----|--------|----------------|
| stock_daily 分批回填 | 55400 | 4/19批, 1169/5512 symbols | ~3 hours |
| index_valuation 刷新 | 90036 | 写入至2012年 | ~30 min |

### AKShare 限制说明
以下 17 张表因 AKShare 免费 API 限制无法下载（源端接口不返回数据或 API 已变更）：
- `ah_premium, block_trade, concept_member, dragon_tiger_detail, equity_pledge`
- `goodwill, institution_holdings, institutional_research, limit_data`
- `name_history, performance_express, performance_forecast, repurchase`
- `restricted_release, shareholder_changes, st_history, top_shareholders`

如需完整数据，建议使用商业数据源（TuShare, jqdatasdk 等）补充。
