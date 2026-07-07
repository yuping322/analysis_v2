# scripts/ — 项目辅助脚本集

> 仓库根目录的 `scripts/` 是长期维护脚本集中地，
> **新写脚本前请先查 `analysis_v2/cli_commands/` 有无现成命令**。

## 子目录约定

| 目录 | 用途 |
|------|------|
| `data/` | 数据处理脚本 |
| `debug/` | 临时调试（用完应删，不提交） |
| `migrate/` | 数据迁移 |
| `research/` | 研究性脚本（探索/验证，复用程度高，仍保留） |
| `strategy/`, `strategies/`, `strategy_a/`, `strategy_b/` | 策略实现/对比脚本 |
| `archive/`, `output/`, `validation/`, `verify/`, `training/` | 归档/输出/验证/训练 |
| `factors_custom/`, `factor_verification/`, `composite_strategy/` | 因子自定义/验证/复合策略 |

## 写新脚本的规范

### 必读（按优先级）

1. **AGENTS.md** 「Scripts 现状分析」「Agent Reuse Guidelines」章节
2. **AGENTS.md** 「统一 API 层 (analysis_v2.api)」章节

### 必查命令

```bash
analysis-v2 --help                 # 13 个 domain 的 CLI 子命令
analysis-v2 factor list --json     # 1378 个预计算因子
analysis-v2 eval --help
ls data_cache/factors/             # 已缓存因子
```

### 必用设施

| 你想做 | 用什么 | 别做什么 |
|--------|--------|----------|
| 加载行情 | `FactorCache.load_market_panel()` | `pd.read_parquet()` 遍历 |
| 加载因子 | `FactorCache.get()` / `get_many()` | 自己 rolling/MA/MACD |
| IC 评估 | `FactorEval.ic()` / `ic_summary()` | `scipy.stats.spearmanr` |
| 分组收益 | `FactorEval.group_returns()` | 自己 `quantile` |
| Long-Short | `FactorEval.long_short()` | 自己算 top-bottom |
| 显著性 | `FactorEval.significance()` | 自己写 ttest/FDR |
| 全评估报告 | `analysis-v2 eval run` / `do("eval_ic", ...)` | 写 v1~v7 系列 |
| IC 衰减 | `do("eval_ic_decay", ...)` 或 `FactorEval.ic_decay()` | 自己 `for lag in range(...)` |

### 禁止事项

- ❌ `import akshare/tushare/baostock`（用 `AutoDataSource`）
- ❌ `pd.read_parquet()` 直接遍历 `data_cache/`
- ❌ 自己实现 IC / spearmanr / pearsonr
- ❌ 自己实现 group_returns / quantile / top-bottom
- ❌ `pct_change/shift/diff` 算 returns（用 `FactorCache.with_returns()`）
- ❌ 把日志写到项目根目录（用 `logs/`）

### 模板

参见 `scripts/_reference_script_eval.py`。

## 治理状态（2026-07-07）

- 86 个脚本位于 `scripts/research/`，多为研究性脚本，**重复实现 IC / 分组收益**：
  `agent9_cycle_eval`, `beta_alpha_multifactor_v2`, `backtest_sentiment_*`,
  `dedup_strategy_comparison`, `factor_synthesis_*` 等。
- 后续迁移计划：评估复用度，将高频复用脚本合入 `analysis_v2/cli_commands/`。

## 命名规范

| 类型 | 前缀/后缀 | 例 |
|------|-----------|-----|
| 数据补全 | `backfill_*.py` | `backfill_missing_columns.py` |
| 评估 | `eval_*.py` | `eval_active_funds_v4.py` |
| 数据修复 | `fix_*.py` | `fix_schema_mismatches.py` |
| 计算 | `compute_*.py` | `compute_top5_composite.py` |
| 临时测试 | `test_*.py` | `test_individual.py` |
| 调试（应删） | `scripts/debug/` | — |
