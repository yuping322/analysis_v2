# 数据批量写入损坏事后分析 (Postmortem)

**日期**: 2026-07-25  
**作者**: Codex  
**影响范围**: stock_valuation、daily_basic、stock_daily、index_valuation、north_holdings  
**严重程度**: P0（9 个日期的 stock_valuation 数据被部分或完全覆写）

---

## 1. 时间线

| 时间 | 事件 |
|---|---|
| 07-24 22:48 | 用户启动 `data sync bulk`、`data sync daily`、`data sync event` 三个同步进程 |
| 07-25 04:58 | daily sync 完成（运行 6 小时），**发现 stock_valuation 07-23/24 仅 14 行** |
| 07-25 07:06 | 首次 audit 扫描发现 9 个日期的 stock_valuation 被破坏 |
| 07-25 07:15 | 根因排查完成：bulk 路径无阈值 + 覆写语义 |
| 07-25 07:30-08:00 | 5 项代码修复部署 |
| 07-25 08:00-08:30 | 修复验证 + 临时目录模拟 |
| 07-25 08:30-09:00 | 发现额外问题（`--tables` 不生效、loop path fallback 逻辑缺失、`get_daily_basic` 无 `fields=`） |
| 07-25 09:00-09:53 | 补修 loop path fallback + `download()` 签名 + `--tables` CLI 支持 |
| 07-25 09:53-13:36 | 执行修复 sync（PID 11906, 3h43m） |
| 07-25 13:36 | sync 在 Stage 3 (adj_factor) 被 Tushare 限流卡死，但 Stage 2 (stock_valuation) 已修复完成 |

---

## 2. 数据初期受损情况（修复前）

### stock_valuation 行数灾难性下降

| 日期 | 应该行数 | 实际行数 | 数据完整率 |
|---|---|---|---|
| 2026-07-09 | ~5,500 | 1 | 0.02% |
| 2026-07-10 | ~5,500 | 2 | 0.04% |
| 2026-07-13 | ~5,500 | 2 | 0.04% |
| 2026-07-16 | ~5,500 | 1,645 | 30% |
| 2026-07-17 | ~5,500 | 2,048 | 37% |
| 2026-07-20 | ~5,500 | 1,645 | 30% |
| 2026-07-21 | ~5,500 | 1,645 | 30% |
| 2026-07-22 | ~5,500 | 5,508 | ~100%（轻微退化）|
| 2026-07-23 | ~5,500 | 14 | 0.25% |
| 2026-07-24 | ~5,500 | 14 | 0.25% |

### 其他受影响表

| 表 | 问题 | 详情 |
|---|---|---|
| daily_basic | 07-23 丢失，07-24 仅 306 行 | schema 漂移（多了 close/pe/ps 列） |
| stock_daily | 07-24 缺失 | 调度时序问题 |
| north_holdings | 07-23/24 缺失 | TypeError 导致全部 symbol 失败 |
| index_valuation | 07-24 4 行，date/dividend_yield 全 NaN | 代码签名 bug |

---

## 3. 根因分析

### 核心缺陷链

```
第1次 daily sync (07-24 22:48):
  _fetch_stock_valuation 走 bulk 优化路径
  → pro.daily_basic(trade_date=2026-07-23) 返回 14 行（Tushare API 部分响应）
  → if not flat.empty:  → True  ← 缺陷(a): 无阈值
  → _upsert_write 覆写整个 partition         ← 缺陷(b): 覆写语义
  → 07-23 从 ~5500 行 → 14 行
  → 额外列 (close/change_pct) 进入 schema    ← 缺陷(c): 无 fields=
  → 07-24 同样命运 → 14 行

第2次 daily sync (07-25 04:58):
  增量窗口 07-09 ~ 07-24
  → 循环 16 天，每天 bulk 模式
  → Tushare 持续返回部分数据
  → 每次覆写一个日期的 partition
  → 9 个日期被破坏
  → stock_valuation 数据灾难性丢失
```

### 缺陷明细

| 编号 | 缺陷 | 位置 | 描述 |
|---|---|---|---|
| (a) | 无最小行数校验 | `fetcher.py:_fetch_stock_valuation` | `if not flat.empty:` 在 14 行上也是 True |
| (b) | 覆写语义 | `core/store/manager.py:upsert_write` | 整个 partition 被替换，不是合并 |
| (c) | 批量模式无 `fields=` | `tushare_adapter.py:336` | Tushare 默认返回全部字段（含 close/change_pct） |
| (d) | 部分失败不回退 | `fetcher.py:757-762` | total > 0 时直接 return，损坏日期被遗弃 |
| (e) | `--tables` CLI 不生效 | `cli_commands/data.py` + `downloader.py:download()` | 参数被解析但从未使用 |
| (f) | `get_daily_basic` 无 `fields=` | `tushare_adapter.py:2793` | 和致同 schema 漂移 |
| (g) | north_holdings TypeError | `tushare_adapter.py:1090` | 科创板/北交所 symbol 抛异常刷 ERROR 日志 |

---

## 4. 代码修复清单

### 6 项核心修复（4 个文件）

| # | 修复 | 文件 | 行 |
|---|---|---|---|
| 1 | bulk 模式加 `fields=` | `tushare_adapter.py` | 339 |
| 2 | rename 后丢弃多余列（`expected_cols`） | `tushare_adapter.py` | 367-376 |
| 3a | 循环 bulk 路径 70% 阈值 | `fetcher.py` | 744-755 |
| 3b | 单日 bulk 路径 70% 阈值 | `fetcher.py` | 783-798 |
| 4 | `compute_index_valuation` 调用签名 | `downloader.py` | 242-247 |
| 5 | north_holdings TypeError 降级 | `tushare_adapter.py` | 1106-1108 |
| 6 | `get_daily_basic` 加 `fields=` + 弃列 | `tushare_adapter.py` | 2793-2815 |

### 3 项修复过程中发现的额外修复

| # | 修复 | 文件 | 行 |
|---|---|---|---|
| 7 | 循环路径「全部失败才 per-symbol」→「任一失败就 fallback」 | `fetcher.py` | 757-762 |
| 8 | `DataDownloader.download()` 加 `tables` 参数 | `downloader.py` | 119 |
| 9 | sync CLI 子命令加 `--tables` 参数 + 下载循环加 tables 过滤 | `cli_commands/data.py` + `downloader.py` | 多个位置 |

### Guard 阈值验证

```
期望行数: 5526
70% 阈值: 3868

14  rows  (07-23/24)            → ✓ BLOCKED
306 rows  (daily_basic 07-24)    → ✓ BLOCKED
1645 rows (07-16/20/21)          → ✓ BLOCKED
2048 rows (07-17)                → ✓ BLOCKED
5526 rows (正常)                → ⚠ PASSES
```

---

## 5. 修复验证

### 单元测试（`scripts/verify_fix/01_test_min_row_guard.py`）

```
4/4 测试通过:
  ✓ 14 rows < 3868 → blocked
  ✓ 5526 >= 3868 → passes
  ✓ 306 rows < 3868 → blocked
  ✓ 1645 rows < 3868 → blocked
```

### 临时目录预演（`scripts/verify_fix/02_repair_simulation.py`）

```
[1/5] 复制损坏数据样本... ✓
[2/5] 当前状态: 07-22=5508 rows ✓, 07-23=14 rows ⚠
[3/5] 模拟修复写入: 07-23=5526 rows ✓
[4/5] 阈值验证: 全部通过 ✓
[5/5] 清理临时目录 ✓
```

---

## 6. 修复结果

### stock_valuation 全部修复 ✅

| 日期 | 修复前 | 修复后 | 数据完整率 |
|---|---|---|---|
| 2026-07-09 | 1 行 | 5,520 行 | ~100% ✅ |
| 2026-07-10 | 2 行 | 5,521 行 | ~100% ✅ |
| 2026-07-13 | 2 行 | 5,524 行 | ~100% ✅ |
| 2026-07-16 | 1,645 行 | 5,524 行 | ~100% ✅ |
| 2026-07-17 | 2,048 行 | 5,522 行 | ~100% ✅ |
| 2026-07-20 | 1,645 行 | 5,524 行 | ~100% ✅ |
| 2026-07-21 | 1,645 行 | 5,525 行 | ~100% ✅ |
| 2026-07-23 | 14 行 | 5,526 行 | ~100% ✅ |
| 2026-07-24 | 14 行 | 5,526 行 | ~100% ✅ |

### 修复未完成

| 表 | 问题 | 原因 | 状态 |
|---|---|---|---|
| daily_basic | 07-23 仍丢失，07-24 仅 306 行 | 进程在 Stage 3 (adj_factor) 崩溃 | ❌ |
| stock_daily | 07-24 仍缺失 | 同上 | ❌ |
| north_holdings | 07-23/24 仍缺失 | 同上 | ❌ |
| index_valuation | 07-24 后处理修复 | 代码已修，但 sync 未跑完后处理阶段 | ⏳ |

### 遗留问题

- **stock_valuation 多了 4 个 schema 外字段**（`change_pct`, `close`, `pe_ratio_static`, `ps_ratio_static`）—— 来自 tushare rename 的历史遗留，不影响因子计算
- **adj_factor 被 Tushare 限流** —— 8500/11047 symbols 返回 0 行，需要降低并发或改用离线数据
- **`ps` 命令退出码问题** —— macOS 的 `ps -p` 不支持 `--no-headers`

---

## 7. 经验教训

### 工程设计教训

1. **批量写入必须有保护**：任何「批量 API 调用 → 单次 write」的路径必须加最小行数校验
2. **覆写语义要谨慎**：`upsert_write` 替换整个 partition，对部分数据不设防
3. **同步进程需要互斥**：多个 `data sync` 同时运行会导致数据竞争
4. **CLI 参数的冒烟测试**：`--tables` 参数被解析但从未生效，持续了未知时间

### 应做的改进（后续）

1. **降低 per-symbol fallback 的默认并发数**（从 2 降到 1），避免 Tushare API 限流
2. **sync 支持重试**：对失败的 stage 自动重试（指数退避）
3. **quality gate 报警**：对 `high_null_ratio` 等关键指标发送 webhook
4. **CLI 参数自动化测试**：`--tables`、`--force`、`--start` 等应被 test 覆盖
5. **修复剩余表**：`daily_basic` 07-23/24、`stock_daily` 07-24、`north_holdings` 07-23/24
6. **清理 stock_valuation 的 extra columns**：用 schema 对齐脚本统一处理

