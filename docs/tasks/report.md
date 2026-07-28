# Task: 报告生成 (Report Generation)
> **状态**: 不再维护 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> **⚠️ 功能已移除**
>
> 以下 `analysis-v2 research report` 和 `analysis-v2 research weekly` 命令已被 CLI 重构移除，当前不存在。
> 用户说“生成周报”或“跑一下日报”时，应告知此功能已不可用。
> 替代方案：回测报告可用 `analysis-v2 backtest report`，因子报告可用 `analysis-v2 research html-report`。

## 触发条件

用户用 Claude Code 说以下任何一种：
- "生成周报"
- "跑一下日报"
- "输出月报"
- "生成某个 run 的 Markdown 报告"
- "回测后给我一份报告"

## 前置检查

- [ ] 至少 1 个 run 已有结果（`data_cache/temp/<domain>/<run_id>/result.json`）
- [ ] 若生成整体周报：当天数据已同步（`analysis-v2 data meta`）
- [ ] 若生成回测报告：对应回测已完成

## 主流程（按用户场景分支）

### 场景 A：单个 run 的 Markdown 报告

```bash
analysis-v2 research report \
    --run-id <run_id> \
    --domain <backtest|eval|mining|ml>
```

### 场景 B：因子 Tear Sheet

```bash
analysis-v2 research tear-sheet \
    --factor <因子名> \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD>
```

### 场景 C：周度研究管道（数据 + 评估 + 报告一条龙）

```bash
analysis-v2 research weekly \
    --pool <HS300> \
    --end <YYYY-MM-DD>
```

### 场景 D：日报（数据健康 + 关键指标）

```bash
# 1. 数据健康检查

# 2. 因子最新 IC
analysis-v2 factor eval --horizon 5 --top-k 10

# 3. 输出 Markdown 报告（汇总上述）
analysis-v2 research report --type daily
```

### 场景 E：月报 / 季报

```bash
analysis-v2 research report --type monthly --end <YYYY-MM-DD>
analysis-v2 research report --type quarterly --end <YYYY-MM-DD>
```

## 预期输出

### stdout
- 报告生成进度
- 关键指标摘要（表格）

### 输出文件
写到 `data_cache/temp/reports/<run_id>/`：
- `report.md` — 完整 Markdown 报告（含结论、表格、图表链接）
- `summary.json` — 关键指标（机器读）
- `manifest.json` — run 元数据
- `chart_*.png` — 图表（净值曲线、IC 时序等）

`<run_id>` 格式：`report_<type>_<时间戳>`

### 退出码
- 0 = 成功
- 1 = 输入 run_id 不存在 / 数据缺
- 2 = 部分图表生成失败（仍输出文字报告）

## 失败处理（按错误类型）

### run_id 不存在

```bash
# 查最近 runs
ls -lt data_cache/temp/backtest/ | head -5
ls -lt data_cache/temp/factor/ | head -5
ls -lt data_cache/temp/mining/ | head -5
ls -lt data_cache/temp/ml/ | head -5
```

### 数据未同步到结束日
- 跑 `analysis-v2 data sync daily --end-date <end_date>`
- 详见 `docs/tasks/data_sync.md`

### 图表生成失败（matplotlib 字体 / 后端）
- 检查 `MPLBACKEND` 环境变量
- 报告**仍会输出**，只是没有图
- 中文字体：`analysis-v2 viz chart` 支持中文显示

### 中文乱码
- 项目已有字体配置（`analysis_v2/viz/font_config.py`）
- 若仍乱码：检查系统字体安装，viz chart 内置中文支持

## 下一步建议

报告生成成功后：

1. **分享给用户**：`cat data_cache/temp/reports/<run_id>/report.md`
2. **关键结论摘要**：Claude Code 应主动用 3-5 句话概括要点（不要直接复制整个报告）
3. **若发现异常**：跑 `docs/tasks/error_recovery.md` 排查
4. **归档**：把 `report.md` 移到 `docs/reports/<date>/`（用户授权后）

## 权限要求

- `Bash(analysis-v2 research *)`（v2 broad 已含）
- `Bash(analysis-v2 data *)`
- `Bash(analysis-v2 factor eval *)`
- `Bash(analysis-v2 viz *)`
- 读 `data_cache/temp/**/result.json`
- 写 `docs/reports/`（需要用户授权）

## 参考

- 主命令：`analysis_v2/cli_commands/report_commands.py` (report)
- Tear Sheet：`analysis_v2/cli_commands/research_cmds.py`
- 周管道：`analysis_v2/cli_commands/report_commands.py`
- 报告样式：`analysis_v2/reporting/templates/`
- v2 计划：`docs/plans/task_automation_plan_20260701.md`
