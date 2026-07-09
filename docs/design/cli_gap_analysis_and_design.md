# CLI 缺口分析与功能设计

> 基于 10 个子 agent 对 scripts/ 目录的全量扫描（569 个脚本，~195,000 行）

## 1. 总览

| 维度 | 数值 |
|------|------|
| 扫描脚本数 | 569 |
| 其中零基础设施使用 | 357（63%） |
| 直读 Parquet 绕过 FactorCache | 281（49%） |
| 手动 rolling 因子计算 | 201（35%） |
| 手动 IC（spearmanr） | 85（15%） |
| 手动显著性检验 | 65（11%） |
| 直连 akshare/tushare | 29（5%） |
| 复制粘贴浪费（22 个家族） | ~49,000 行 |
| 脚本只有 CLI 可替换 | ~36,300 行（74%） |

---

## 2. 缺口清单（P1 - 必须填补）

### 2.1 `score fund` — 基金评分（当前为空壳）

**现状**：

- `cli_commands/score.py` 注册了 `market score fund` 子命令
- 当前 CLI 指向 `analysis_v2.scoring.fund_scorer`（遗留扁平模块，371 行）
- 新模块 `analysis_v2/scoring/fund/scorer.py`（483 行，有分类/维度拆分）已存在但**未接 CLI**，且 `__init__.py` 为空
- `etf/__init__.py` 导出了错误的 `FundScorer`（实际上是 `ETFEvaluator`）

**脚本参考**：

- `scripts/fund_evaluator_v5.py`（479 行）—— 6 维度评分（收益/排名稳定性/Calmar/回撤控制/周期存活/排名强度）
- `scripts/daily_fund_scorer.py`（381 行）—— 每日基金评分

**设计目标**：

```
analysis-v2 market score fund --category 成长型 --top 20
analysis-v2 market score fund --all --json
```

**需要**：

1. 修复 `scoring/fund/__init__.py` 导出 `FundScorer`
2. 修复 CLI 导入路径 `scoring.fund_scorer` → `scoring.fund.scorer`
3. 桥接两版 `run_all()` 返回格式不兼容问题（新版返回 `Dict[str, List[Dict]]`，CLI 期望 `List[Dict]`）
4. 移除 `fund_evaluator_v5.py` 中的 akshare 直连，改用 `AutoDataSource`
5. 添加 `--category` 过滤、`--top N`、`--json` 输出

---

### 2.2 `score etf` — ETF 评分（当前为空壳）

**现状**：

- `market score etf` 已注册，调用 `ETFEvaluator` 但只做了基础 `load_all_etfs()`
- 真实逻辑在 `scripts/etf_evaluator_v3.py`（1,055 行）：24 分类、6 维度评分、跨类别归一化、债券深度分析

**脚本参考**：

- `scripts/etf_evaluator_v3.py`（1,055 行）—— 6 维度 + 数据质量维度 + 7 个已知 bug 修复
- `scripts/etf_momentum_rotation_backtest.py`（645 行）—— 斜率动量 + 市场宽度/RSRS 时机过滤

**设计目标**：

```
analysis-v2 market score etf --category 债券 --top 10
analysis-v2 market score etf --all --bond-deep-dive
analysis-v2 market score etf --diagnose  # 检查已知 issue
```

**需要**：

1. 将 `ETFEvaluatorV3` 从 `scripts/` 迁移到 `analysis_v2/scoring/etf/`（改名 `ETFEvaluator`）
2. 替换 akshare 直连为 `AutoDataSource`（ETF 类型可能需要新增 adapter）
3. 添加 `--bond-deep-dive`、`--diagnose`、`--cross-category-normalize` 参数
4. 修复 `etf/scorer.py` 中误导性的 `FundScorer` 导出

---

### 2.3 `sentiment-*` — 情绪周期 CLI（parser 冲突 + 7 个分散子命令）

**现状**：

- 7 个分散的 CLI 文件：`sentiment_cycle_cli.py`、`sentiment_cycle_real_cli.py`、`sentiment_cycle_s1_cli.py`、`sentiment_cycle_s2_cli.py`、`sentiment_cycle_tushare_cli.py`、`sentiment_cycle_verify_cli.py`、`sentiment_collect_cli.py`
- `market.py` 试图全部注册，但 CLI 因 `__init__.py` 中 typo（`factor_cmds` 不存在）被提前杀死
- 子命令名不统一：`sentiment`、`sentiment-real`、`sentiment-s1`、`sentiment-s2`、`sentiment-tushare`、`sentiment-verify`、`sentiment-collect`
- 核心逻辑委托到 `scripts/sentiment/` 下的独立脚本

**脚本参考**：

- `scripts/sentiment_cycle_complete_v2.py`（957 行）—— S4+S5+S6 信号 + 回测
- `scripts/sentiment_cycle_experiment_v2.py`（1,189 行）—— 初始实验
- `scripts/sentiment_cycle_deep_validation.py`（768 行）—— 深度验证
- API 使用的涨停板数据无 `AutoDataSource` 对应方法

**设计目标**：

```
analysis-v2 market sentiment                # 综合信号（S1~S6）
analysis-v2 market sentiment collect        # 涨停池采集
analysis-v2 market sentiment verify          # 验证链条
analysis-v2 market sentiment s1             # S1 单独
analysis-v2 market sentiment s2             # S2 单独
```

**需要**：

1. 修复 `__init__.py:43` 中 `factor_cmds` → `factor`（一行修复，当前所有 `market` 子命令因此不可用）
2. 合并 7 个分散文件为 `cli_commands/market/sentiment/` 子包
3. 统一子命令为 `market sentiment {collect,verify,s1,s2,complete}`
4. 将涨停板数据源接入 `AutoDataSource`
5. 移除 S4（龙虎榜）对 `scripts/sentiment_debug/` 的不必要依赖

---

### 2.4 `fusion` — 多因子融合系统（完全缺失）

**现状**：

- `analysis_v2/ml/platform/components/fusion/` 下有 8 个生产级组件（ICWeightedCombiner、RiskParityCombiner、LedoitWolfMinVarianceOptimizer 等）—— **0 个 CLI 入口**
- `mine ensemble` 存在但硬编码 4 个因子、无参数可配
- `backtesting/factor_timing.py` 有 `combine_with_timing()`（滚动 IC 权重 + 动量感知 + 换手率罚分）—— 无 CLI 入口
- 分散在 `scripts/research/fusion/`、`scripts/research/fusion_agents/`、`scripts/research/strategy_fusion/` 的 ~40 个独立脚本

**脚本参考**：

- `scripts/research/fusion/fusion_01_ic_weighted.py`~`fusion_10_summary_report.py`
- `scripts/research/fusion_agents/agent01_str_multiperiod.py`~`agent10_summary.py`
- `scripts/research/strategy_fusion/fuse_01_p1_single_alpha.py`~`fuse_10_max_sharpe_ensemble.py`
- `scripts/strategy_fusion_v3.py`（537 行）—— 策略级融合

**设计目标**：

```
analysis-v2 fusion combine --factors factorA,factorB --method ic_weighted
analysis-v2 fusion combine --factors factorA,factorB --method risk_parity --window 60
analysis-v2 fusion compare --p1 "method=ic_weighted" --p2 "method=risk_parity"
analysis-v2 fusion optimize --factors A,B,C,D --methods ic_weighted,risk_parity
```

**需要**：

1. 新建 `cli_commands/fusion.py`，注册 `analysis-v2 fusion` 顶级命令
2. 暴露 5 种方法：`ic_weighted`、`ir_weighted`、`risk_parity`、`inverse_vol`、`min_variance`
3. 暴露 `combine_with_timing()` 为 `fusion combine --timing-aware`
4. 支持 `--factors` 指定因子列表、`--window` 滚动窗口、`--topk` 选股
5. 集成 `mine ensemble` 已有逻辑

---

### 2.5 `signal entry-overlay` — TA 入场覆盖（完全缺失）

**现状**：

- `signal.py` 只有 `list`、`detect`、`scan` 三个子命令
- `scripts/entry_overlay_ta.py`（572 行）是独立子系统：15 个 TA 因子评分引擎、3 个预置画像（general/trend/reversal）、网格搜索优化

**设计目标**：

```
analysis-v2 signal entry-overlay --symbol 000300.SH --profile trend
analysis-v2 signal entry-overlay --symbol 000300.SH --grid-search
analysis-v2 signal entry-overlay --symbols top50 --profile reversal
```

**需要**：

1. `signal.py` 新增 `entry-overlay` 子命令
2. 将 `EntryOverlayEngine` 从 `scripts/` 迁移到 `analysis_v2/signals/entry_overlay.py`
3. 替换直读 stock_daily parquet 为 `FactorCache.load_market_panel()`
4. 支持 `--profile {general,trend,reversal}`、`--grid-search`、`--symbols` 列表

---

### 2.6 DT（龙虎榜）分析预测（完全缺失）

**现状**：

- `scripts/dt_event_prediction.py`（490 行）—— XGBoost 预测 T+1 上榜
- `scripts/e6_dt_backtest.py`—— DT 回测
- `scripts/p0_dt_open_close.py`—— DT 开盘收盘可行性
- `scripts/dt_regime_alpha_experiment.py`—— 状态条件 DT alpha
- `schema_cmds.py` 已注册 `dragon_tiger` 和 `dragon_tiger_detail` 表

**设计目标**：

```
analysis-v2 signal dt predict --date 2026-07-09 --topk 30
analysis-v2 signal dt backtest --start 2025-01-01 --strategies {long_only,regime_conditional}
analysis-v2 signal dt alpha --regime-aware
```

**需要**：

1. `signal.py` 新增 `dt` 子命令组（`predict`、`backtest`、`alpha`）
2. 将 DT 数据加载统一为 `FactorCache.load_meta_panel("dragon_tiger")` 或 `AutoDataSource`
3. 合并 4 个 DT 脚本
4. 暴露 XGBoost 参数（`--max-depth`、`--n-estimators`、`--topk`）

---

### 2.7 `market index-analysis` — 指数投资全景分析（缺失）

**现状**：

- `scripts/analyze_index_invest.py`（1,197 行）—— 多指数收益/风险/估值/资金流/行业分析
- 无任何 CLI 对应

**设计目标**：

```
analysis-v2 market index-analysis --indices CSI300,CSI500,CSI1000
analysis-v2 market index-analysis --all --json
```

**需要**：

1. `market.py` 新增 `index-analysis` 子命令
2. 将分析逻辑重写为 `FactorCache.load_market_panel()` + `FactorEval` 组合
3. 支持 `--indices` 列表、`--periods {5d,21d,63d,126d,252d}`

---

### 2.8 `eval weekly` — 因子周报深度分析（缺失）

**现状**：

- `scripts/analyze_factor_weekly.py`（1,197 行）—— 多日期分布、跨天稳定性、异常检测、稀疏性、因子间相关性
- `eval_cmds.py` 无 `weekly` 子命令

**设计目标**：

```
analysis-v2 eval weekly --dates 2026-07-01,2026-07-02,2026-07-03
analysis-v2 eval weekly --latest 5  # 最近 5 个交易日
```

**需要**：

1. `eval_cmds.py` 新增 `weekly` 子命令
2. 使用 `FactorCache` 加载面板，避免直接 parquet 扫描
3. 输出结构化的 distribution/correlation/anomaly 报告

---

### 2.9 `mine discover-groups` — 因子组归纳发现（缺失）

**现状**：

- `scripts/group_discovery_v2.py`（512 行）—— 6 阶段管道：类别发现→组内去重→组内合成→跨类去重→IC 评估→回测
- `scripts/explore_factor_groups.py`（561 行）—— 基于文件结构的因子组发现 + 4 策略对比
- `mine.py` 无对应子命令

**设计目标**：

```
analysis-v2 mine discover-groups --intra-threshold 0.7 --cross-thresholds 0.65,0.7,0.75
analysis-v2 mine discover-groups --categories momentum,volatility --run-all
```

**需要**：

1. `mine.py` 新增 `discover-groups` 子命令
2. 将 `FactorDiscovery`（在 `_eval_cmds.py` 中已存在）升级为完整 6 阶段管道
3. 替换 `spearmanr` 为 `FactorEval.ic()`

---

## 3. 缺口清单（P2 - 重要但可推迟）

### 3.1 `factor pool --categories macro` — 宏观因子计算

- `scripts/compute_macro_factors.py`（250 行）—— 34 个宏观因子，已用 `FactorRegistry` API
- **需要**：`factor/__init__.py` 中 `pool` 子命令增加 `--categories macro`

### 3.2 `mine ml-daily` — 每日 ML walkforward

- `scripts/ml_factor_daily.py`（400+ 行）—— 日常频率 LightGBM walkforward
- **需要**：`mine ml` 增加 `--daily` 模式，或将脚本逻辑并入 `ml` 管道

### 3.3 `market stock-profile` — 概念股画像

- `scripts/stock_profiling.py`（300+ 行）—— 股票在 30 个概念指数上的收益相关性画像
- **需要**：`market.py` 新增 `stock-profile` 子命令

### 3.4 `futures alpha` — 商品期货 alpha

- `scripts/commodity_futures_alpha.py`（344 行）—— 60+ 商品期货因子，已用 `AutoDataSource`
- **需要**：新建 `futures` CLI domain（非 A 股资产类别的全新 domain）

---

## 4. 复制粘贴家族处理方案

| 家族 | 文件数 | 总行数 | 处理方式 |
|------|-------|--------|---------|
| `comprehensive_factor_eval_v1~v7` | 7 | 5,015 | 已归档，删除（已有 `eval comprehensive`） |
| `framework_evaluate_v2~v6` | 6 | 5,206 | 已归档，删除（已有 `eval comprehensive`） |
| `best_strategy_*` | 7 | 5,856 | 保留最新版，其余归档或删除 |
| `sentiment_cycle_*` | 5 | 4,470 | 合并到 `market sentiment` CLI |
| `walkforward_validate_v3~v6` | 4 | 3,438 | 合并为参数化版本 |
| `optimize_all_v1~v4` | 4 | 1,587 | 保留最新版 |
| `backtest_sentiment_cycle_v2~v4` | 4 | 1,947 | 合并到 `market sentiment backtest` |
| `R1_reversal_*` | 3 | 1,392 | 保留最新版 |
| `R10_final_*` | 3 | 2,059 | 保留最新版 |
| `dim13_*` | 3 | 1,210 | 保留最新版 |

**总计清理**：~36,300 行可直接删除或替换

---

## 5. 实施优先级

| 优先级 | 项目 | 预计工作量 | 风险 |
|--------|------|-----------|------|
| P0 | 修复 `__init__.py` typo（`factor_cmds` → `factor`） | 1 行 | 无 |
| P1 | `score fund` 补全 | 2 天 | 低——代码已存在，仅需接线 |
| P1 | `score etf` 迁移+补全 | 2 天 | 低——代码已存在，需清理 akshare |
| P1 | `fusion` 新 CLI | 3 天 | 中——需在 8 个组件上统一接口 |
| P1 | `signal entry-overlay` | 2 天 | 低——独立引擎，迁移即可 |
| P1 | `market sentiment` 统一 | 2 天 | 中——7 个文件合并 + akshare 替换 |
| P2 | `signal dt` DT 分析 | 2 天 | 中——4 个脚本合并 |
| P2 | `mine discover-groups` | 3 天 | 中——需升级现有 `FactorDiscovery` |
| P2 | `eval weekly` | 2 天 | 低——重写为 FactorCache 版本 |
| P2 | `market index-analysis` | 1 天 | 低——重写为 API 调用 |
| P3 | `factor pool --categories macro` | 0.5 天 | 低——`compute_macro_factors.py` 已用 FactorRegistry |
| P3 | `mine ml-daily` | 2 天 | 低——`mine ml` 扩展 |
| P3 | `market stock-profile` | 1 天 | 低——独立功能，无依赖 |
| P3 | `futures alpha` | 3 天 | 高——全新 domain，新数据源 |

---

## 6. 各缺口详细规格

### 6.1 `score fund` 接口设计

```python
# cli_commands/score.py
def _cmd_score_fund(args):
    """评分 active fund（主动型基金）"""
    from analysis_v2.scoring.fund import FundScorer

    scorer = FundScorer()
    if args.all:
        results = scorer.batch_evaluate(scorer.list_funds())
    elif args.category:
        funds = scorer.list_funds(category=args.category)
        results = scorer.batch_evaluate(funds)
    else:
        # 默认：top 20
        results = scorer.batch_evaluate(scorer.list_funds()[:20])

    if args.json:
        ... # JSON 输出
    else:
        print(FundScorer.format_report(results))
```

**参数**：

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--category` | str | None | 过滤类别（成长型/价值型/平衡型） |
| `--top` | int | 20 | 只显示前 N 名 |
| `--all` | flag | False | 评分全部基金 |
| `--json` | flag | False | JSON 输出 |
| `--output` | str | None | 输出文件路径（Markdown 或 JSON） |

### 6.2 `fusion` 接口设计

```python
# cli_commands/fusion.py
def _cmd_fusion_combine(args):
    from analysis_v2.ml.platform.components.fusion import (
        ICWeightedCombiner, IRWeightedCombiner,
        RiskParityCombiner, InverseVolCombiner,
        LedoitWolfMinVarianceOptimizer,
    )

    combiners = {
        "ic_weighted": ICWeightedCombiner,
        "ir_weighted": IRWeightedCombiner,
        "risk_parity": RiskParityCombiner,
        "inverse_vol": InverseVolCombiner,
        "min_variance": LedoitWolfMinVarianceOptimizer,
    }

    method = combiners[args.method]
    combiner = method(window=args.window)
    result = combiner.combine(factors=args.factors)
    ...
```

**参数**：

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--factors` | str | 必填 | 逗号分隔因子名 |
| `--method` | str | `ic_weighted` | 融合方法（`ic_weighted`/`ir_weighted`/`risk_parity`/`inverse_vol`/`min_variance`） |
| `--window` | int | 60 | 滚动窗口（交易日） |
| `--topk` | int | None | 选股数（None=全仓） |
| `--timing-aware` | flag | False | 是否叠加时机信号 |
| `--start` | str | 自动 | 起始日期 |
| `--end` | str | 自动 | 结束日期 |
| `--json` | flag | False | JSON 输出 |

### 6.3 `signal entry-overlay` 接口设计

```python
# cli_commands/signal.py
def _cmd_signal_entry_overlay(args):
    from analysis_v2.signals.entry_overlay import EntryOverlayEngine

    engine = EntryOverlayEngine(profile=args.profile)
    symbols = resolve_symbols(args.symbols)

    if args.grid_search:
        results = engine.grid_search(symbols[0])
    else:
        results = engine.analyze(symbols)

    ...
```

**参数**：

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--symbol` | str | 必填 | 股票代码 |
| `--symbols` | str | None | 逗号分隔股票列表或预设（`top50`/`all`） |
| `--start` | str | 60 天前 | 起始日期 |
| `--end` | str | 今天 | 结束日期 |
| `--profile` | str | `general` | 画像类型（`general`/`trend`/`reversal`） |
| `--grid-search` | flag | False | 网格搜索参数优化 |

---

## 7. 反模式拦截规则（配合 CI）

实施以下 lint/CI 规则，防止新脚本继续违反：

| 规则 | 拦截目标 | 实现方式 |
|------|---------|---------|
| R1 | `import tushare` / `import akshare` / `import baostock` | 已存在 `check_forbidden_imports.py` |
| R2 | `pd.read_parquet("data_cache/...")` | grep pattern + 提示改用 `FactorCache` |
| R3 | `scipy.stats.spearmanr` | 提示改用 `FactorEval.ic()` |
| R4 | `scipy.stats.ttest_*` | 提示改用 `FactorEval.significance()` |
| R5 | `pd.qcut(factor, 5)` 分组公式 | 提示改用 `FactorEval.group_returns()` |
| R6 | `close.pct_change()` 手动算收益 | 提示改用 `FactorCache.with_returns()` |

---

## 8. 长期策略

1. **3 个月内**：完成 P1 全部缺口填补（预计 2-3 周开发）
2. **3-6 个月**：完成 P2 缺口，合并/归档 22 个复制粘贴家族
3. **6-12 个月**：完成 P3 缺口，CI 规则常态化，零新脚本违反
4. **清理指标**：
   - 脚本总数从 569 → <300
   - 基础实施使用率从 28% → >70%
   - 覆盖率指标：`pd.read_parquet` 直读 <10%、`spearmanr` 手动 IC <5%

---

## 9. 附录：CLI 修复优先级（即插即用）

当前 CLI 因 `__init__.py:43` 的 typo 完全不可用，**修复优先于一切**：

```diff
# analysis_v2/cli_commands/__init__.py:43
("factor",   f"{_PACKAGE}.factor_cmds"),
+("factor",   f"{_PACKAGE}.factor"),
```

这一行修复后，当前所有 `market sentiment-*`、`market score *`、`eval *` 子命令**立即可用**（虽然在功能和代码质量上仍待改进）。
