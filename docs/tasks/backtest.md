# Task: 回测 (Backtest)

## 触发条件

用户用 Claude Code 说以下任何一种：
- "回测 <因子名> 在 <股票池/指数> 上 <起始> 到 <结束>"
- "跑一下 <因子> 的分档回测"
- "对比 <因子1> 和 <因子2>"
- "用 walkforward 验证 <因子>"
- "回测策略 <strategy-name>"

## 前置检查

在跑命令前确认：

- [ ] 因子已计算并存到 `data_cache/factors/factors.parquet`（如未算，跳到 factor 计算或提示用户）
- [ ] OHLCV 行情数据同步到结束日期（看 `data_cache/market_data/`）
- [ ] 股票池已知（HS300 / 000300.SH / 文件路径 / all_symbols.txt）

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

### 后台长任务（>30 分钟）

加 `--background` 参数，命令会立即返回 `task_id`，可用 `analysis-v2 task status <task_id>` 查询进度。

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

### 数据缺失
- **"FactorNotFoundError"**：因子不在 `data_cache/factors/` → 提示用户跑 `analysis-v2 factor compute <因子>`
- **"NoDataError"**：行情未同步 → 跑 `analysis-v2 data sync daily --date <end_date>`
- **"PoolEmptyError"**：股票池为空 → 检查 `--pool` 参数或 `data_cache/market_data/`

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

回测成功后，Claude Code 应主动建议：

1. **生成 Markdown 报告**：`analysis-v2 research report --run-id <run_id>`
2. **Tear Sheet**：`analysis-v2 research tear-sheet --factor <因子>`
3. **若 IC 显著**（|IC| > 0.03 且 IR > 0.5）：建议进入 walkforward 验证 → 注册到 champion
4. **若不显著**：建议尝试不同 n_quantiles 或不同因子变换

## 权限要求

需要在 `.claude/settings.local.json` 已有：
- `Bash(analysis-v2 backtest *)`（v2 计划步骤 4 会加）
- 读取 `data_cache/**` 和 `output/**`

## 参考

- 主命令文件：`analysis_v2/cli_commands/backtest.py:1451`
- 回测引擎：`analysis_v2/backtesting/runner.py`
- v2 计划：`docs/task_automation_plan_20260701.md`
