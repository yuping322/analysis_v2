# 包分类与主路径收敛分析

> 状态：待评审 | 类别：设计文档 | 创建：2026-08-07
> 目标：后续重构代码时，按“功能组件 or 主路径”二分法收敛所有包。

## 1. 判定标准

1. 功能组件包：像 `factors`、`data` 一样，是一族可插拔实现，自身不构成主路径。
2. 主路径包：负责某个阶段的完整执行，必须有一个核心函数概括全包功能，其他逻辑都是它的参数。
3. 一个包如果找不到“一个核心函数”，说明它还没有收口。

## 2. 全包“一个核心函数”清单

| 包 | 类型 | 一个核心函数 |
|---|---|---|
| `schemas` | 组件 | `TableRegistry.get(table)`，表契约 |
| `core` | 组件 | `FactorCache` 读路径 + 基础工具 |
| `data` | 组件 | `FactorCache.load_market_panel(...)` / `get_many(...)` |
| `data_download` | 主路径：取数 | `sync(plan=...)` |
| `data_quality` | 主路径：体检闸门 | `run_validation(...)` |
| `indicators` | 组件 | 一族纯指标函数 |
| `factors` | 组件 | `FactorAPI().factor(name, ...)` / `FactorRegistry.get(name)` |
| `factor_batch` | 主路径：算因子 | `run(config)` |
| `evaluation` | 主路径：评估 | `UnifiedEvaluator().evaluate(spec)` |
| `signals` | 组件 | `SignalDetector.detect(...)` |
| `timing_engine` | 主路径：实时计算 | `TimingEngine().scan(...)`，`EngineRunner` 是执行壳 |
| `strategies` | 组件/参数库 | `ALL_STRATEGIES.get(name)` → `Strategy.generate()` |
| `backtesting` | 主路径：回测 | `execute_weights(weights, returns, costs)` |
| `scoring` | 主路径：打分 | 应有 `score(asset_type=..., ...)`；现状是 4 个平行入口 |
| `ml` | 主路径：ML | `train_and_score(...)`，`build_weights` 是它的参数动作 |
| `attribution` | 主路径：归因 | `ledger-backfill → verify → report`，核心是 `generate_attribution_report(...)` |
| `visualization` | 组件 | `render(data, format=...)` |
| `notify` | 组件 | `Router.send(...)` |
| `domain` | 组件 | `create_strategy(...)` |
| `integrations` | 组件 | 空壳，无核心函数 |
| `api` | 主路径入口 | `do(what, **kwargs)` |
| `cli_commands` | 主路径入口 | 应退化为 `api.do` 的薄壳，现在是 31 个域 |

## 3. 主路径

主路径是一条**可裁剪的链**：不是每次都要跑完所有阶段。阶段可以单独执行，也可以显式跳过；跳过条件由参数表达，而不是新增入口。

```text
data_download.sync?           # 可选：数据已新鲜时可跳过
→ data_quality.validate?      # 可选但建议：正式写入前的闸门
→ factor_batch.run?           # 可选：因子已缓存时可跳过
→ evaluation.evaluate?        # 可选：只回测已有策略时可跳过
→ scoring.score?              # 可选：本次不需要产品打分时跳过
→ timing_engine.scan?         # 可选：非实时/非盘中任务可跳过
→ strategies.generate         # 可选：直接提供权重矩阵时跳过
→ backtesting.execute_weights # 目标阶段之一：需要回测时执行
→ attribution.report?         # 可选：不需要归因时跳过
→ visualization.render?       # 可选：只要 result.json 时跳过
→ notify.send?                # 可选：不需要告警时跳过
```

各阶段的典型跳过条件：

| 阶段 | 核心函数 | 可选 | 典型跳过条件 |
|---|---|---|---|
| `data_download` | `sync(plan=...)` | 可选 | 数据已新鲜，无新数据可拉 |
| `data_quality` | `run_validation(...)` | 可选（建议） | 只做探索性研究，不写正式数据 |
| `factor_batch` | `run(config)` | 可选 | 所需因子已在缓存中 |
| `evaluation` | `UnifiedEvaluator().evaluate(spec)` | 可选 | 只回测已注册策略，不评估新因子 |
| `scoring` | `score(asset_type=...)` | 可选 | 本次不需要 ETF/基金/组合/拥挤度打分 |
| `timing_engine` | `TimingEngine().scan(...)` | 可选 | 非实时、非盘中任务 |
| `strategies` | `ALL_STRATEGIES.get(name)` → `generate()` | 可选 | 直接传入权重矩阵 |
| `backtesting` | `execute_weights(...)` | 目标阶段 | 只做因子评估时也跳过 |
| `attribution` | `generate_attribution_report(...)` | 可选 | 不需要归因 |
| `visualization` | `render(data, format=...)` | 可选 | 只需要结构化结果 |
| `notify` | `Router.send(...)` | 可选 | 不需要告警 |

每个阶段的变化都是参数，而不是新入口：

```text
sync(plan="daily" | "bulk" | "news")
run(categories=[...], dates=[...])
evaluate(gates=[ic, oos, fdr], mode="quick" | "certify")
score(asset_type="etf" | "fund" | "portfolio" | "crowding", ...)
scan(mode="live" | "replay" | "once", signals=[...])
execute_weights(strategy=..., mode="single" | "multi")
render(format="md" | "html" | "json")
```

“跳过”也是参数，推荐两种表达方式：

```text
run(stages=["factor", "eval", "backtest"], ...)   # 只跑需要的阶段
run(skip=["data", "quality", "score", "timing"], ...)  # 显式跳过可选阶段
```

规则：跳过的阶段不能静默补跑，也不能在缺上游产物时假装成功；上游产物不存在时执行器应明确报错。

## 4. 当前差距

### 4.1 `scoring` 没有核心函数

现状是 4 个平行入口：

- `ETFEvaluator.evaluate_all(...)`
- `FundScorer.run_all(...)`
- `evaluate_portfolio(...)`
- `compute_crowding_score(...)`

重构目标：收敛为 `score(asset_type=..., ...)`，ETF / 基金 / 组合 / 拥挤度都是 `asset_type` 参数。

### 4.2 `timing_engine` 核心被淹没

`TimingEngine.scan()` 已经是核心函数，符合主路径要求，但公共导出包含大量执行类与输出类，核心不明显。

重构目标：公开面只保留 `TimingEngine.scan(...)`，`EngineRunner`、Trigger、OutputBus 等作为实现细节或显式参数。

### 4.3 入口层未收口

- `api.do()` 有 34 个 task。
- CLI 有 31 个域、约 167 个叶子命令。
- 每个主路径包还各自暴露 facade。

重构目标：最上层只有一个主路径入口，例如 `api.do("run", stage=..., action=..., **params)`；CLI 退化为该入口的薄壳。

### 4.4 同一阶段仍有平行实现

- 评估：`quick_eval` / `evaluate_factors` / `UnifiedEvaluator` / `screen_factors`。
- 回测：`run_strategy_backtest` / `unified_bt` / `single_factor_backtest`。
- ML：新 mainline 与旧 `ml/platform`。

重构目标：每个阶段只保留一个执行器，其余变体通过参数表达。

## 5. 相关现状

- 依赖分层与违规：`tach.toml`、`docs/design/core_pipeline_convergence_plan_20260728.md`
- CLI 审计：`docs/design/cli_audit_20260731.md`
- 重复逻辑：`docs/duplicated_logic_audit_20260716.md`
- 直读 parquet：`docs/design/data_read_write_convergence_plan_20260730.md`
- 统一 API 契约：`docs/adr/0006-api-facade-qsearch-boundary.md`
- 回测执行核收敛：`docs/adr/0005-backtest-execution-core-consolidation.md`
- ML 旁挂契约：`docs/adr/0009-ml-score-factory.md`

## 6. 后续重构顺序建议

1. 给 `scoring` 建立唯一核心函数 `score(asset_type=..., ...)`。
2. 收敛 `evaluation` / `backtesting` 的平行入口，保留唯一执行器。
3. 建立 `api.do("run", stage=..., action=..., **params)` 主路径入口。
4. 将 `cli_commands` 31 个域收敛为对主路径入口的薄壳。
5. 用 `tach` 与 `tests/test_architecture.py` 固化“组件不 import 执行器、执行器只被主入口调用”。
