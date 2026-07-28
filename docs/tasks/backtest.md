# Task: 回测 (Backtest)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

## 触发条件

用户用 Claude Code 说以下任何一种：
- "回测 <因子名> 在 <股票池/指数> 上 <起始> 到 <结束>"
- "跑一下 <因子> 的分档回测"
- "对比 <因子1> 和 <因子2>"
- "用 walkforward 验证 <因子>"
- "回测策略 <strategy-name>"

## 前置检查

在跑命令前确认：

- [ ] 因子已在缓存：`analysis-v2 factor list --cache`（未算走 [`factor_eval.md`](factor_eval.md) 场景 F）
- [ ] OHLCV 同步到结束日期：`analysis-v2 data freshness`
- [ ] 股票池已知：命名池 `HS300/ZZ500/ZZ800/CYBZ/ZXBZ/A/AA/small/small_25`、
      指数代码（`000300.SH` 自动取成分）、或文件路径（一行一个代码）
- [ ] **没有因子计算或 sync 在跑**（见 `_common.md` §一）

## 主流程（按用户场景分支）

### 场景 A：单因子分档回测（最常见）

```bash
analysis-v2 backtest run \
    --mode single \
    --factor <因子名> \
    --pool <HS300|000300.SH|all> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --benchmark 000300.SH \
    --n-quantiles 5 \
    --direction long \
    --commission 0.0003 \
    --capital 1000000
```

### 场景 B：批量回测多因子

```bash
analysis-v2 backtest run \
    --mode batch \
    --factors <因子1>,<因子2>,<因子3> \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD>
```

### 场景 C：两个因子对比

```bash
analysis-v2 backtest run \
    --mode compare \
    --factor1 <因子A> \
    --factor2 <因子B> \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD>
```

### 场景 D：Walkforward 验证（防过拟合）

```bash
analysis-v2 backtest run \
    --mode walkforward \
    --factor <因子名> \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --train 24 \
    --test 6
```

### 场景 E：策略回测（preset 策略）

```bash
# 先看有哪些策略
analysis-v2 backtest run --mode strategy --list

# 跑某个
analysis-v2 backtest run \
    --mode strategy \
    --strategy-name <strategy-name> \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD>
```

### 场景 F：regime-timing 模式

```bash
analysis-v2 backtest run --mode regime-timing --help
```

`--mode` 全部可选值：`single` `batch` `compare` `walkforward` `strategy` `regime-timing`。

### 后台长任务（>30 分钟）

加 `--background --timeout <秒>`，返回 `task_id`。
**目前没有查询 task_id 的 CLI**——看日志与产物目录，见 `_common.md` §三。

## 预期输出

### stdout
- 表格：分档收益、夏普、最大回撤、IC、换手
- 命令行进度条（跑批时）

### 输出文件
写到 `data_cache/temp/backtest/<run_id>/`：
- `result.json` — 结构化结果（暂未实现，见 v2 计划步骤 2）
- `report.md` — Markdown 报告（含关键指标 + 图表链接）
- `equity_curve.png` — 净值曲线
- `trades.csv` — 交易明细（如有）

`<run_id>` 格式：`backtest_<因子名>_<时间戳>_<6字符随机>`

### 退出码
- 0 = 成功
- 1 = 失败（参数错 / 数据缺）
- 2 = 部分失败（如某些因子失败，但其他成功）

## 失败处理（按错误类型）

通用错误走 [`error_recovery.md`](error_recovery.md)。以下是回测特有的：

### 数据缺失
- **因子不存在**：`analysis-v2 factor list --cache` 查真名；未算则跑
  `analysis-v2 factor factor-batch --start-date <起> --end-date <止> --pool <池>`
  （**没有** `factor compute pool --name` 这个命令）
- **行情缺失**：`analysis-v2 data sync daily --start <起> --end <止>`
  （是 `--start`/`--end`，**不是** `--start-date`/`--end-date`）
- **股票池为空**：检查 `--pool` 拼写；命名池见前置检查

### 配置错误
- **"InvalidDateRangeError"**：起始 > 结束 → 提示用户检查日期
- **"UnknownFactorError"**：因子名拼错 → 跑 `analysis-v2 factor list` 看可用因子

### 运行时错误
- **OOM（内存爆）**：缩小股票池或缩短日期范围
- **超时**：加 `--background`，改用后台模式
- **回测引擎 traceback**：复制粘贴给用户，标记为"需人工介入"，不重试超过 2 次

### 网络/API 错误（如有数据源在线拉取）
- 数据源暂时不可用 → 走 fallback（`AutoDataSource` 已处理）
- 全部失败 → 跑 `analysis-v2 data meta` 看数据源状态

## 下一步建议

1. **生成 Markdown 报告**：`analysis-v2 backtest report --input <结果路径> --all`
   （**不是** `research report --run-id`，那个命令不存在——见 [`report.md`](report.md)）
2. **Tear Sheet**：`analysis-v2 eval tear-sheet --help`
3. **若显著**（|IC| > 0.03 且 IR > 0.5）：走 walkforward（场景 D）→ `analysis-v2 factor ingest` 回流冠军
4. **若不显著**：先分流是数据问题还是因子弱，见 [`factor_eval.md`](factor_eval.md) §评估不显著。
   **不要**靠反复换 `--n-quantiles` 挤显著性

## 参考

- 主命令：`analysis_v2/cli_commands/backtest.py`
- **唯一执行核心**：`analysis_v2/backtesting/strategy_runner.py::run_strategy_backtest`
  （接收 weights 矩阵，算收益/成本/指标；`execute_weights` 是其原语）
- 单因子建仓层：`analysis_v2/backtesting/factor_strategy.py::run_factor_strategy_backtest`
  （内部委托给执行核心，**不是**第二条执行路径）
- 统一成本假设：`analysis_v2/backtesting/cost_model.py::DEFAULT_COSTS`
- 绩效公式：`analysis_v2/core/metrics.py`（禁止手写 `np.sqrt(252)` 另一套）
- 架构决策：`docs/adr/0005-backtest-execution-core-consolidation.md`
