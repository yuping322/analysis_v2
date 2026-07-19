# CLI Examples Demo

> `analysis-v2` CLI 命令使用示例与实测结果。运行于 2026-07-03。
>
> 两种运行方式：
> - `uv run --no-sync analysis-v2 <cmd>` — 快速启动（推荐），跳过项目构建
> - `uv run analysis-v2 <cmd>` — 完整模式，含依赖检查

## 命令状态总览

| 状态 | 耗时 | 命令 |
|------|------|------|
| ✅ 快速 | ~3s | `--help`, `data meta`, `data qa availability`, `signal list`, `research champions`, `market --presets`, `data fetch --list-tables`, `data sync --dry-run` |
| ✅ 中速 | ~15s | `news concept-heat` |
| ✅ 慢速 | ~25s | `data qa inventory` (全表扫描) |
| ❌ 挂起/崩溃 | 30s+ | `pool`, `market --preset`, `backtest run`, `signal detect/scan`, `data qa quality/spot-check`, `news sector-rank` |

### 为什么有的命令会挂起/崩溃？

**根因：DuckDB 加载混合时间戳精度 parquet 文件时 SIGSEGV（crash）。** `stock_daily` 分区文件中 2013–2019 使用 `timestamp[us]`, 2020–2026 使用 `timestamp[ns]`，DuckDB 的 `read_parquet(…, union_by_name=True)` 合并时类型冲突。

- ✅ **不需要 DuckDB 批读取的命令**：正常运行（`data meta`, `signal list`, `research champions` 等）
- ✅ **使用 pandas 逐个读取 parquet 的命令**：正常运行（`data qa inventory` ~25s）
- ❌ **使用 DuckDB 批量读取的命令**：SIGSEGV（`pool`, `backtest run`, `market --preset` 等）

---

## 1. 数据层 (data)

### 1.1 命令总览

```bash
$ uv run --no-sync analysis-v2 data --help
```

| 子命令 | 说明 | 实测 |
|--------|------|------|
| `meta` | 数据适配器与方法列表 | ✅ ~3.2s |
| `fetch` | 拉取数据（auto / 手动 / --list-tables） | ✅ ~2.8s (--help) |
| `sync` | 同步数据（daily/bulk/all/--dry-run） | ✅ ~3.1s (--dry-run) |
| `qa` | 五维数据质量 | 部分可用 |
| └─ `availability` | 数据源连通性检查 | ✅ ~3.3s |
| └─ `quality` | 质量评分卡 | ❌ 需要 DuckDB |
| └─ `spot-check` | 随机抽查 | ❌ 需要 DuckDB |
| └─ `inventory` | 缓存清单与健康检查 | ✅ ~25s |
| `backfill` | 回填因子 parquet 缺失列 | ✅ ~2.9s (--help) |

### 1.2 数据源元信息

```bash
$ uv run --no-sync analysis-v2 data meta
# ~3.2s, exit 0
```

**13 个数据适配器**：

| 适配器 | 方法数 |
|--------|--------|
| AKShareDataSource | 119 |
| TushareDataSource | 124 |
| EastMoneyDataSource | 243 |
| BaoStockDataSource | 118 |
| THSQuantDataSource | 127 |
| TickFlowDataSource | 118 |
| MootdxDataSource | 120 |
| RiceQuantDataSource | 118 |
| BigQuantDataSource | 118 |
| EFinanceDataSource | — |
| JoinQuantDataSource | — |
| LixingerDataSource | — |
| MockDataSource | — |

### 1.3 数据源连通性

```bash
$ uv run --no-sync analysis-v2 data qa availability
# ~3.3s, exit 1 (exit=1 due to ✗ sources, data still usable)
```

| 源 | 可用 | 耗时 |
|----|------|------|
| akshare | OK | 0.5s |
| eastmoney | OK | 0.5s |
| lixinger | OK | 0.0s |
| newsnow | OK | 0.5s |
| tushare | OK | 0.2s |
| baostock/bigquant/efinance/joinquant/mootdx/tickflow | ✗ | — |

**5/11 数据源可用**，覆盖 A 股全量行情、财务、基金、宏观数据。

### 1.4 可用数据表

```bash
$ uv run --no-sync analysis-v2 data fetch --list-tables
# ~3.2s, exit 0
```

101+ 张表，按领域分类：

**行情**: stock_daily, index_daily, index_spot, index_valuation, index_components, index_weight, etf_hist, commodity_futures_daily, stock_minute, stk_limit_price…
**财务**: financial_income, financial_balance, financial_cashflow, dividend, stock_valuation, fina_indicator, finance_indicators, revenue_composition…
**宏观**: gdp_data, cpi_data, ppi_data, pmi_index, m2_supply, shibor_rate, crude_oil, bond_yield, foreign_trade, social_financing, currency_exchange_rate…
**资金**: money_flow, north_money, margin_trading, dragon_tiger, block_deal_summary, block_trade…
**新闻**: news_flash, stock_news, news_sentiment_daily, policy_news, industry_news_sentiment…
**概念**: concept_list, concept_member, concept_sentiment…
**基金/ETF**: fund_list, fund_nav, fund_portfolio, etf_list, lof_list, convert_bond_hist…
**治理**: shareholder_holding, shareholder_pledge, executive_change, forecast_adjust, top10_float_shareholders, share_structure…

### 1.5 数据同步计划

```bash
$ uv run --no-sync analysis-v2 data sync --dry-run
# ~3.1s, exit 0
```

14 阶段、53 张表，覆盖 2018–2026：

| 阶段 | 表 | 范围 |
|------|----|------|
| 1 | stock_daily | 全量, 2020–2026 |
| 2 | index_daily/spot/valuation/components/weight | 指数, 2020–2026 |
| 3-4 | fund_list/etf_list/fund_nav/etf_hist | 基金, 近期 |
| 5-7 | block_trade/limit_up/call_auction | 异动, 2026 |
| 8 | industry/concept sentiment | 情感, 2026 |
| 9 | financial_income/balance/cashflow | 财务, 2018–2026 |
| 10 | macro series (gdp/cpi/ppi/pmi/m2/shibor) | 宏观, 2018–2026 |
| 11 | commodity_futures_daily | 期货, 2018–2026 |
| 12-14 | shareholder/pledge/forecast | 持有/治理, 2024–2026 |

### 1.6 数据缓存全貌

```bash
$ uv run --no-sync analysis-v2 data qa inventory
# ~25.1s, exit 0
```

这是唯一个能正常运行的慢速 CLI 命令（使用 pandas 逐个读 parquet，规避了 DuckDB 的 timestamp 类型冲突）。

| 类别 | 表数 | 文件数 | 大小 |
|------|------|--------|------|
| Market Data Daily | 53 表 | ~66,836+ 文件 | ~3,084 MB |
| Market Data Event | 16 表 | ~14,825+ 文件 | ~116 MB |
| Market Data Quarterly | 10 表 | ~3,915+ 文件 | ~145 MB |
| Factors | 18 年 | ~24,792+ 文件 | ~4,148 MB |
| Repurchase | 4 类 | ~700+ 文件 | ~8 MB |
| AI Gen | 50 目录 | ~300 文件 | — |
| Other | 26 目录 | — | ~24,015 MB |
| **缓存总量** | | | **~31,516 MB (~30.8 GB)** |

**异常清单**（低严重度）：

| 表 | 层 | 问题 |
|----|-----|------|
| _locks | daily | 空目录 (0 天) |
| ah_premium | daily | 稀疏 (1 天) |
| block_deal_summary | daily | 稀疏 (1 天) |
| concept_sentiment | daily | 稀疏 (1 天) |
| industry / limit_list / premium | daily | 稀疏 (1 天) |
| share_structure / stock_announcement | event | 稀疏 (1 天) |
| top10_float_shareholders | quarterly | 稀疏 (1 天) |
| factors/2006-2008 | factors | 缺少年份 |

---

## 2. 股票池 (pool)

```bash
$ uv run --no-sync analysis-v2 pool --help
# ~2.7s
```

**已知池**: HS300, ZZ500, ZZ800, SZ50, ZZ1000, KC50, CYBZ, CYBZ_ALL, ZXBZ, A, AA, SMALL, GZ2000

⚠ 实际运行 `pool <池名>` 需要 DuckDB 读取成分股数据，因 parquet timestamp 冲突而 SIGSEGV。**临时方案**：使用 Python API 访问：

```python
from analysis_v2.core.symbols import get_known_pools, get_stock_pool
print(get_known_pools())
# 需要 DuckDB fix 后可用
```

---

## 3. 信号层 (signal)

### 3.1 命令总览

```bash
$ uv run --no-sync analysis-v2 signal --help
```

| 子命令 | 说明 | 实测 |
|--------|------|------|
| `list` | 列出所有信号 | ✅ ~2.8s |
| `detect` | 检测单个信号 | ❌ 需要 DuckDB |
| `scan` | 扫描标的上的所有信号 | ❌ 需要 DuckDB |

### 3.2 信号列表

```bash
$ uv run --no-sync analysis-v2 signal list --json
# ~2.9s, exit 0
```

**176 个注册信号**，26 种类型：

market_breadth, volume_flow, trend, momentum, volatility, pattern, breakthrough, cross, divergence, extreme, fundamental, calendar, intraday, news, event, sentiment, regime, sr, smart_money, hedging, candlestick, multi_tf, timing, synergy, composite, cross_sectional, sentiment_cycle

按类别示例：

| 类型 | 示例信号 | 时间频率 |
|------|----------|----------|
| trend | adx_trend, aroon_signal, ma_cross, macd_cross, super_trend | daily |
| volume_flow | acc_dist, volume_climax, volume_ratio, vpt_signal | daily |
| momentum | rsi_signal, wr_signal, breakout, momentum_break | daily |
| pattern | w_pattern, double_bottom, head_shoulders, shooting_star | daily |
| volatility | vol_breakout, vol_regime, vol_term, atr_channel | daily |
| intraday | vwap, volume_profile, order_flow_imbalance, tick_imbalance | intraday |
| news | analyst_cover_init, announcement_burst, concept_detect | daily |
| calendar | weekday_effect, month_end_effect, seasonality | daily |

### 3.3 信号检测

```bash
$ uv run --no-sync analysis-v2 signal detect --help
# ~2.7s
```

```bash
# 检测某只股票的 macd_cross 信号（需要 DuckDB 修复）
$ uv run --no-sync analysis-v2 signal detect --name macd_cross --symbol 000001.SZ
```

---

## 4. 研究层 (research)

### 4.1 命令总览

```bash
$ uv run --no-sync analysis-v2 research --help
```

| 子命令 | 说明 | 实测 |
|--------|------|------|
| `champions` | 列出冠军因子/回测 | ✅ ~2.8s |
| `dedup` | 因子去重 (IC 相关性) | ✅ ~2.8s |
| `champion-mine` | GA 挖掘→去重→注册 | ❌ 需要数据 |
| `ga-explore` | GA 网格搜索 | ❌ 需要数据 |
| `mine-eval` | 评估因子表达式 | ❌ 需要数据 |
| `ensemble` | 低相关因子组合 | ❌ 需要数据 |
| `ml` | ML 因子训练 (LightGBM) | ❌ 需要数据 |
| `full-run` | 完整研究管道 | ❌ 需要数据 |
| `validate` | Walk-forward 验证 | ❌ 需要数据 |
| `tear-sheet` | 因子 Tear Sheet | — 未测试 |
| `report` | 回测报告 | — 未测试 |
| `weekly` | 周度因子研究管道 | ❌ 需要数据 |

### 4.2 冠军因子列表

```bash
$ uv run --no-sync analysis-v2 research champions
# ~2.8s, exit 0
```

**20 个冠军因子**，由 GA 挖掘产生，按 Score 排序：

```
Rank  Name             Score   Expression
1     champion_gen_1   0.6923  (market_cap / amount_ma_5)
2     champion_gen_2   0.6741  (log(bias_10) / amount_ma_5)
3     champion_gen_3   0.6706  (kdj_k - bias_10)
4     champion_gen_4   0.6542  (kdj_k - bias_5)
5     champion_gen_5   0.6367  (ma_10 / bias_20)
6     champion_gen_6   0.6327  (roc_12 + ma_10)
7     champion_gen_7   0.6158  (circulating_market_cap / amount_ma_10)
8     champion_gen_8   0.6139  (market_cap / amount_ma_10)
9     champion_gen_9   0.6133  (circulating_market_cap / bias_10)
10    champion_gen_10  0.6088  (circulating_market_cap / amount_ma_20)
```

Score 区间 **0.69–0.50**，以市值/成交量类因子为主（market_cap、amount_ma、bias 组合），整体有效但同质性较高。

### 4.3 因子去重

```bash
$ uv run --no-sync analysis-v2 research dedup
# ~2.8s, exit 0
```

默认 threshold=0.7：

```
Kept: 3  |  Removed: 7  |  Total: 10

Kept: champion_gen_1, champion_gen_4, champion_gen_7

Removed (redundant):
  champion_gen_2   champion_gen_1   0.782
  champion_gen_3   champion_gen_1   0.740
  champion_gen_5   champion_gen_4   0.790
  champion_gen_6   champion_gen_4   0.743
  champion_gen_8   champion_gen_7   0.977
  champion_gen_9   champion_gen_7   0.970
  champion_gen_10  champion_gen_7   0.916
```

**结论**：10 个冠军因子中仅 3 个有足够正交性，其余 7 个高度相关（r > 0.7）。`--full` 模式使用 IC 去重（较慢）。

### 4.4 因子注册列表

```python
from analysis_v2.factors import FactorRegistry
registry = FactorRegistry()
factors = registry.list_factors()
print(f'Registered factors: {len(factors)}')
```

**1,218 个注册因子**，按类别分布：

| 类别 | 数量 |
|------|------|
| alpha191 | 191 |
| alpha101 | 101 |
| qlib | 94 |
| defense | 36 |
| ai | 28 |
| gs | 28 |
| signal | 25 |
| net | 23 |
| yoy | 18 |
| liquidity | 17 |
| operating | 16 |
| total / dividend / sector / ind | ~10 各 |
| momentum / volume / trend / volatility / value | 各 3-8 |
| 其余（quality, growth, size, sentiment, risk...） | 1-5 各 |

---

## 5. 回测层 (backtest)

### 5.1 命令总览

```bash
$ uv run --no-sync analysis-v2 backtest --help
# ~5.9s
```

| 子命令 | 说明 | 实测 |
|--------|------|------|
| `run` | 回测运行 (6 种模式) | ❌ 需要 DuckDB |
| `optimize` | 组合优化 (3 种方法) | — 未测试 |
| `analyze` | 组合分析 | — 未测试 |
| `risk` | 风控分析（凯利公式） | — 未测试 |

### 5.2 回测模式

```bash
$ uv run --no-sync analysis-v2 backtest run --help
```

6 种回测模式 `--mode`：

| 模式 | 用途 | 示例参数 |
|------|------|----------|
| `single` | 单因子分档回测 | `--factor momentum --pool ZZ800 --n-quantiles 5 --direction long` |
| `batch` | 批量因子对比 | `--factors momentum,reversal,volume` |
| `compare` | 两因子对比 | `--factor1 momentum --factor2 reversal` |
| `walkforward` | 滚动验证 | `--train 2023-2024 --test 2025-2026` |
| `strategy` | 多因子策略 | `--strategy-name strategy_a` |
| `regime-timing` | 择时轮动 | `--cache-path <regime_parquet>` |

**完整参数**：`--symbols`, `--pool`, `--start`, `--end`, `--commission`(0.0003), `--capital`, `--direction {long,short,both}`

### 5.3 后台任务

所有命令支持 `--background` 参数提交为后台任务（返回 `task_id`），可设置 `--timeout`。

---

## 6. 择时层 (timing)

| 子命令 | 说明 | 实测 |
|--------|------|------|
| `scan` | 单次扫描（日频/分钟/集合竞价/交叉共振） | ❌ 需要数据 |
| `live` | 持续扫描（实盘） | — |
| `calibrate` | 信号校准流水线 | — |
| `golden` | 从校准结果生成黄金配置 | — |
| `replay` | 回放验证 | — |

```bash
$ uv run --no-sync analysis-v2 timing scan --help
```

支持的 scan 类型：pre_market, minute, daily, cross（交叉共振）

---

## 7. 市场评估 (market)

### 7.1 预设维度

```bash
$ uv run --no-sync analysis-v2 market --presets
# ~2.8s, exit 0
```

| 预设 | 维度数 | 说明 |
|------|--------|------|
| 4d | 4 | 核心四维（好公司+便宜+稳定+分红→防御, 趋势+信息→进攻, 小盘, 短线题材） |
| 8d | 8 | 精简八维 (4D + CashFlow, Leverage, Efficiency, Liquidity) |
| 15d | 15 | 全量（全部有实际因子的维度） |
| 18d | 18 | 全部注册维度（含空因子维度） |
| active | auto | 自动检测可用维度 |
| all | 18 | 同 18d |

### 7.2 运行评估

⚠ 所有 `market --preset` 命令需要 DuckDB 读取数据，目前挂起。

```bash
# 4 维核心评估（需要 DuckDB 修复）
$ uv run --no-sync analysis-v2 market --preset 4d
```

### 7.3 其他市场命令

```bash
$ uv run --no-sync analysis-v2 market-state --help
$ uv run --no-sync analysis-v2 market-assessment --help
$ uv run --no-sync analysis-v2 market --help       # 标准化市场评估的别名
```

---

## 8. 新闻分析 (news)

### 8.1 命令总览

```bash
$ uv run --no-sync analysis-v2 news --help
```

| 子命令 | 说明 | 实测 |
|--------|------|------|
| `discover-concepts` | LLM 从新闻发现热点概念 | — 未测试 |
| `sector-rank` | 板块新闻排名 | ❌ 需要数据 (SIGSEGV) |
| `concept-heat` | 概念热度排名 | ✅ ~15s (返回"No data for None") |

```bash
# 概念热度排名
$ uv run --no-sync analysis-v2 news concept-heat
# ~15.7s, exit 0 – 返回"No data for None"（暂无热点数据）
```

---

## 9. 可视化 (viz)

```bash
$ uv run --no-sync analysis-v2 viz chart --help
```

7 种图表类型：

| 类型 | 用途 |
|------|------|
| equity-curve | 权益曲线 |
| ic | IC 时序 |
| ic-distribution | IC 分布直方图 |
| radar | 因子雷达图 |
| correlation | 相关性热力图 |
| group-returns | 分组收益 |
| rolling | 滚动指标 |

---

## 10. 成败归因 (attribution)

```bash
$ uv run --no-sync analysis-v2 attribution --help
```

| 子命令 | 说明 |
|--------|------|
| `record` | 从 JSON 文件批量导入判断 |
| `verify` | 计算事后验证结果 |
| `report` | 生成归因 Markdown 报告 |

---

## 11. 环境信息

### 11.1 项目版本

```bash
$ uv run --no-sync python3 -c "
from analysis_v2 import __version__
print(f'analysis-v2: {__version__}')
# v2.0.0+
"
```

### 11.2 因子注册表 (FactorRegistry)

```python
from analysis_v2.factors import FactorRegistry
registry = FactorRegistry()
factors = registry.list_factors()
print(f'Registered factors: {len(factors)}')
# → 1,218 个因子
# 类别分布: alpha191(191), alpha101(101), qlib(94), defense(36), ai(28)...
```

### 11.3 数据缓存统计

| 指标 | 值 |
|------|-----|
| Symbols | 5,527 |
| 缓存总量 | ~30.8 GB |
| Daily 表 | 53 分区 |
| Event 表 | 16 分区 |
| Quarterly 表 | 10 分区 |
| Factor 年数 | 18 年 |
| stock_daily parquet | 3,249 日期分区, ~723 MB |

---

## 12. 已知问题与根源

| # | 问题 | 根源 | 影响 |
|---|------|------|------|
| 1 | `pool`, `backtest run`, `market --preset` 等挂起/crash | DuckDB `read_parquet(union_by_name=True)` 在 mixed timestamp 精度上 SIGSEGV | 所有需批量读取分时数据的命令 |
| 2 | `signal detect/scan`, `data qa quality/spot-check` 挂起 | SessionDataSource 初始化→DuckDB 加载崩溃 | 信号检测与数据质量评分 |
| 3 | `news sector-rank` SIGSEGV | 同类 DuckDB 问题 | 板块排名 |
| 4 | 数据同步未实际测试 | 网络 I/O 且会修改 `data_cache/` | `data sync daily/bulk/all` 需单独测试 |

**推荐的快速入门命令**：

```bash
# 检查环境连通性（3s）
uv run --no-sync analysis-v2 data qa availability

# 查看 176 个可用信号（3s）
uv run --no-sync analysis-v2 signal list

# 查看 20 个冠军因子（3s）
uv run --no-sync analysis-v2 research champions

# 因子去重（3s）
uv run --no-sync analysis-v2 research dedup

# 数据同步计划预览（3s）
uv run --no-sync analysis-v2 data sync --dry-run

# 全缓存健康检查（25s）
uv run --no-sync analysis-v2 data qa inventory

# 1,218 个注册因子列表
uv run --no-sync python3 -c "
from analysis_v2.factors import FactorRegistry
r = FactorRegistry()
print(f'{len(r.list_factors())} factors registered')
"
```
