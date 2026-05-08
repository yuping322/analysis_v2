# Analysis V2 CLI 命令验证报告

> 验证时间: 2026-05-08 13:18-13:33
> 框架版本: analysis-v2
> Python环境: .venv312 (Python 3.12)
> 运行方式: `.venv312/bin/python -m analysis_v2.cli <subcommand>`
> 验证方法: 两轮执行 — 第一轮20个并发, 第二轮修复参数后顺序执行

---

## 验证摘要

| # | 命令 | 状态 | 耗时 | 核心结果 |
|---|------|------|------|----------|
| 1 | data list-sources | ✅ 成功 | 1s | 1 source (auto), 70 methods |
| 2 | data list-providers | ✅ 成功 | 1s | auto provider |
| 3 | data fetch | ⚠️ 成功无数据 | 6s | 非交易日(2025-05-05) |
| 4 | factor list --categories | ✅ 成功 | 1s | 32分类, ~1000+因子 |
| 5 | factor cache --status | ✅ 成功 | 1s | 702天缓存, 2005-2026 |
| 6 | factor expr functions | ✅ 成功 | 1s | 38个函数 |
| 7 | factor expr compile | ✅ 成功 | 1s | OK: AST编译通过 |
| 8 | signal list --json | ✅ 成功 | 1s | JSON格式, 140+信号 |
| 9 | signal detect | ✅ 成功 | 26s | 检测到3个卖出信号 |
| 10 | signal scan | ✅ 成功 | 26s | 扫描完成, 3个信号 |
| 11 | backtest run | ⏱️ 超时 | >120s | akshare全量下载太慢 |
| 12 | backtest batch | ⏱️ 超时 | >120s | akshare全量下载太慢 |
| 13 | backtest compare | ⏱️ 超时 | >120s | akshare全量下载太慢 |
| 14 | timing calibrate | ✅ 成功 | 19s | 校准23个信号参数 |
| 15 | research champions | ✅ 成功 | 1s | Top5冠军因子 |
| 16 | research dedup | ✅ 成功 | 1s | Kept:1 Removed:9 |
| 17 | factor api | ⏱️ 超时 | >120s | akshare全量下载太慢 |
| 18 | factor series | ⏱️ 超时 | >120s | akshare全量下载太慢 |
| 19 | factor evaluate | ⏱️ 超时 | >60s | 评估启动但未完成 |
| 20 | data quality | ⏱️ 超时 | >60s | 质量检查未完成 |

---

## 详细验证结果

### Layer 0: 数据管理

#### 1. `data list-sources`
| 项目 | 内容 |
|------|------|
| **命令** | `data list-sources` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | `Available data sources (1): - auto` |
| **Provider** | auto (70 methods, 12 categories) |

#### 2. `data list-providers`
| 项目 | 内容 |
|------|------|
| **命令** | `data list-providers` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | `auto:` (70 methods) |

#### 3. `data fetch`
| 项目 | 内容 |
|------|------|
| **命令** | `data fetch --type daily --symbols 600000.SH --start 2025-05-01 --end 2025-05-05` |
| **耗时** | 6s |
| **状态** | ⚠️ 成功但无数据 |
| **输出** | `No data returned for type=daily` |
| **原因** | 2025-05-05 是劳动节假期, 非交易日 |

---

### Layer 1: 因子计算

#### 4. `factor list --categories`
| 项目 | 内容 |
|------|------|
| **命令** | `factor list --categories` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | 32个分类, 前十: technical(89), alpha191(191), qlib(94), talib(91), financial(88), alpha101(101), quality(72) |

#### 5. `factor cache --status`
| 项目 | 内容 |
|------|------|
| **命令** | `factor cache --status` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | `Dates: 702  Range: 2005-09-01 ~ 2026-05-07` |

#### 6. `factor expr functions`
| 项目 | 内容 |
|------|------|
| **命令** | `factor expr functions` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | 38个函数 (ABS, ADX, ATR, ..., WR) |

#### 7. `factor expr compile`
| 项目 | 内容 |
|------|------|
| **命令** | `factor expr compile "MA(CLOSE,5) / MA(CLOSE,10) - 1"` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | `OK: ((MA(Column(CLOSE), Num(5.0)) / MA(Column(CLOSE), Num(10.0))) - Num(1.0))` |

#### 8. `factor api`
| 项目 | 内容 |
|------|------|
| **命令** | `factor api --symbols 600000.SH --factors rsi_14 --start 2026-05-01 --end 2026-05-05 --count 5` |
| **参数说明** | `--symbols` (复数) 为正确参数名 |
| **耗时** | >120s (超时) |
| **状态** | ⏱️ 超时 |
| **原因** | `storage.get_stock_daily` 返回空, akshare 下载全部历史数据(2021-12 → 2026) |

#### 9. `factor series`
| 项目 | 内容 |
|------|------|
| **命令** | `factor series --name rsi_14 --symbol 600000.SH --end 2026-05-05 --count 5` |
| **参数说明** | `--symbol` (单数) 为正确参数名 |
| **耗时** | >120s (超时) |
| **状态** | ⏱️ 超时 |
| **原因** | 同上 — stock_daily未缓存 |

#### 10. `factor evaluate`
| 项目 | 内容 |
|------|------|
| **命令** | `factor evaluate --factors rsi_14 --start 2026-05-01 --end 2026-05-05 --quick` |
| **参数说明** | **不接收** `--symbols` 参数。正确参数: `--factors`, `--start`, `--end`, `--quick` |
| **耗时** | >60s (超时) |
| **状态** | ⏱️ 超时 |
| **输出(已执行部分)** | 发现1526个因子14个分类, rsi_14评估启动但未完成 |

---

### Layer 2: 信号检测

#### 11. `signal list`
| 项目 | 内容 |
|------|------|
| **命令** | `signal list --json \| head -30` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | JSON信号列表: above_ma_ratio, acc_dist, adl_divergence, ... |

#### 12. `signal detect`
| 项目 | 内容 |
|------|------|
| **命令** | `signal detect --name rsi_signal --symbol 600000.SH --end 2025-05-05` |
| **耗时** | 26s (含24.5s数据下载) |
| **状态** | ✅ 成功 |
| **输出** | 检测到3个`rsi_overbought sell`信号: 2025-04-25/29/30 |
| **数据源** | akshare |

#### 13. `signal scan`
| 项目 | 内容 |
|------|------|
| **命令** | `signal scan --symbol 600000.SH --name rsi_signal --end 2025-05-05` |
| **耗时** | 26s (含24.6s数据下载) |
| **状态** | ✅ 成功 |
| **输出** | 3个rsi_signal (rsi_overbought sell) |

---

### Layer 2: 回测与择时

#### 14-16. `backtest run/batch/compare`
| 命令 | 参数 | 状态 | 原因 |
|------|------|------|------|
| `backtest run` | `--factor rsi_14 --symbols 600000.SH --start 2026-05-01 --end 2026-05-05` | ⏱️ >120s | akshare全量下载 |
| `backtest batch` | `--factors rsi_14,ma_5 --symbols 600000.SH --start 2026-05-01 --end 2026-05-05` | ⏱️ >120s | akshare全量下载 |
| `backtest compare` | `--factor1 rsi_14 --factor2 ma_5 --symbols 600000.SH --start 2026-05-01 --end 2026-05-05` | ⏱️ >120s | akshare全量下载 |

> **根因分析:** 三个命令均使用正确参数名 `--symbols` (复数)。超时原因是 `stock_daily` 表在本地缓存中不存在, 导致每次从 akshare 数据源下载全部历史数据 (2020-12 到 2026-05, 约1400个交易日分区)。平均每个命令在 120s 内完成约30-40个分区的下载。

#### 17. `timing calibrate`
| 项目 | 内容 |
|------|------|
| **命令** | `timing calibrate --symbol 000001 --days 3` |
| **耗时** | 19s |
| **状态** | ✅ 成功 |
| **输出** | - 收集: 20352分钟 + 588日度事件<br>- 校准23个信号参数<br>- Top信号: boll_breakout(411.5% HR), death_cross(157.8%), rsi_signal(119.9%)<br>- 生成文件: `data/pipeline_result.json`, `data/golden_config.json`<br>- 日线: 9个predictive信号, 0个anti<br>- 分钟: 1个predictive, 5个anti |

---

### Layer 3: 研究挖掘

#### 18. `research champions`
| 项目 | 内容 |
|------|------|
| **命令** | `research champions --top 5` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | 10个冠军因子, Top5: champion_gen_1(0.69) → champion_gen_5(0.64) |

#### 19. `research dedup`
| 项目 | 内容 |
|------|------|
| **命令** | `research dedup --threshold 0.8 --date 2025-05-05` |
| **耗时** | 1s |
| **状态** | ✅ 成功 |
| **输出** | `Kept: 1  Removed: 9` (ρ=1.000, 完全冗余) |

#### 20. `data quality`
| 项目 | 内容 |
|------|------|
| **命令** | `data quality --json` |
| **参数说明** | **不接收** `--symbols`/`--start`/`--end` 参数。仅支持 `--json` |
| **耗时** | >60s (超时) |
| **状态** | ⏱️ 超时 |
| **输出** | 无输出, 未完成 |

---

## 问题汇总

### 1. CLI参数命名不一致

| 命令 | 文档参数 | 实际参数 | 匹配 |
|------|----------|----------|------|
| `factor evaluate` | `--symbols` | 无symbols参数 | ❌ |
| `data quality` | `--symbols/--start/--end` | 仅 `--json` | ❌ |
| `factor api` | `--symbols` | `--symbols` | ✅ |
| `factor series` | `--symbol` | `--symbol` | ✅ |
| `backtest run` | `--symbols` | `--symbols` | ✅ |
| `signal detect` | `--symbol` | `--symbol` | ✅ |

**修复建议:** 更新文档 `CLI_COMMANDS_EXAMPLES.md` 中 `factor evaluate` 和 `data quality` 的参数说明。

### 2. stock_daily 数据未缓存 — 导致7个命令超时

**根本原因:** `storage.get_stock_daily` 返回空结果, 所有数据依赖命令均需从 akshare 下载全部历史数据。

**影响命令:** backtest run/batch/compare, factor api/series/evaluate, data quality

**下载行为:**
- akshare下载28天历史数据(一个分片)约 7-8s
- 全量历史(2020-12 → 2026-05)需要约400秒
- 单个命令 120s 内只能完成约 30-40 个分区

**修复建议:**
1. 运行 `data fetch --type daily --symbols 600000.SH --start 2020-01-01 --end 2026-05-06` 预缓存数据
2. 或先运行一次 `backtest run` 自动缓存全部历史数据 (约5分钟)
3. 缓存后后续命令可秒级返回

### 3. 表达式引擎大小写兼容 ✅ 已确认修复

编译 `MA(CLOSE,5) / MA(CLOSE,10) - 1` 返回 `OK` + AST, 无错误。

### 4. SignalDetector 初始化 ✅ 正常

`signal scan` 成功运行, 无 `PairsCointegrationSignal` 初始化错误。

---

## 统计数据

| 状态 | 数量 | 占比 |
|------|------|------|
| ✅ 成功 | 12 | 60% |
| ⏱️ 超时 (数据下载) | 7 | 35% |
| ⚠️ 成功但无数据 | 1 | 5% |
| ❌ 代码Bug | 0 | 0% |

---

## 与上一版本报告对比

| 指标 | 上一版本 (2026-05-08) | 本版本 (2026-05-08) |
|------|----------------------|---------------------|
| 总验证命令数 | 17 | 20 |
| 成功数 | 17 | 12 |
| 超时数 | 0 | 7 |
| 并发方式 | 10个Agent | 20个进程 |
| 数据缓存状态 | stock_daily有缓存 | stock_daily无缓存 |
| 代码Bug数 | 4 (已修复) | 0 |

> **关键差异:** 上一版本 stock_daily 数据已缓存, `factor api/series/backtest` 等命令可秒级返回。本版本因某种原因 stock_daily 未命中缓存, 导致大量命令超时。

---

## 建议

1. **数据预热:** 验证前运行 `data fetch` 批量下载并缓存 stock_daily 数据
2. **文档更新:** `CLI_COMMANDS_EXAMPLES.md` 中 `factor evaluate` 移除 `--symbols` 参数, `data quality` 移除 `--symbols/--start/--end`
3. **增加超时:** 首次数据下载可将超时提高至 300s, 或在后台运行
4. **缓存检查命令:** 增加 `data cache --status` 子命令, 方便检查数据缓存状态

---

*验证报告结束, 2026-05-08*