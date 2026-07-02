# Task: 因子评估 (Factor Evaluation)

## 触发条件

用户用 Claude Code 说以下任何一种：
- "评估 <因子名> 的 IC/IR"
- "<因子名> 的预测能力怎么样"
- "看 <因子名> 的分档收益"
- "对 <因子A> 和 <因子B> 做去重"
- "生成 <因子名> 的 tear sheet"
- "批量评估这些候选因子：<名字列表>"

## 前置检查

- [ ] 因子已在 `data_cache/factors/factors.parquet`（`analysis-v2 factor list` 可查）
- [ ] 行情数据同步到结束日期
- [ ] 收益率数据可用（回看期 N 由 `--horizon` 控制）

## 主流程（按用户场景分支）

### 场景 A：单因子 IC/IR 评估（最常见）

```bash
analysis-v2 factor eval \
    --factor <因子名> \
    --horizon 1 \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --pool <HS300|all> \
    --json
```

输出 JSON 字段：
- `ic_mean`, `ic_std`, `ic_ir`, `ic_pos_ratio`
- `rank_ic_mean`, `rank_ic_ir`
- `quantile_returns[5]` — 5 档收益
- `long_short_return` — 多空对冲收益
- `turnover`, `coverage`

### 场景 B：批量评估候选因子（生成证书）

```bash
analysis-v2 evaluation evaluate-batch \
    --factors <因子1>,<因子2>,<因子3> \
    --horizon 1 \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --quality-gate-min-ic 0.02 \
    --quality-gate-min-ir 0.3 \
    --json
```

每个候选因子生成独立证书（JSON），存在 `data_cache/evaluation/batches/<batch_id>/`。
通过 quality gate 的会被标记为可注册到 FactorRegistry。

### 场景 C：因子去重（IC 相关性）

```bash
analysis-v2 research dedup \
    --factors <因子列表> \
    --method ic-corr \
    --threshold 0.7 \
    --json
```

保留每簇 IC 最高的因子，其余标为冗余。

### 场景 D：Tear Sheet 详细报告

```bash
analysis-v2 research tear-sheet \
    --factor <因子名> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --horizon 1 \
    --json
```

生成包含：
- IC 时序 + 滚动 IR
- 分档收益 + 累计净值
- 因子暴露分布
- 换手率分析
- 行业中性化前后对比

### 场景 E：ML 评估（LightGBM 模型）

```bash
analysis-v2 research ml \
    --factors <因子列表> \
    --horizon 5 \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --train-window 24 \
    --json
```

输出：
- 模型 IC、IR
- 因子重要性排名
- 训练/验证/测试 三段 IC 对比（防过拟合）

### 后台长任务

加 `--background` 参数，命令立即返回 `task_id`，用 `analysis-v2 task status <task_id>` 查询进度。

## 预期输出

### stdout（带 --json）
结构化 JSON，包含：
```json
{
  "status": "success",
  "command": "analysis-v2 factor eval ...",
  "run_id": "factor-eval_xxx_20260701_143022",
  "result": {
    "factor": "<因子名>",
    "horizon": 1,
    "ic_mean": 0.045,
    "ic_std": 0.12,
    "ic_ir": 0.375,
    ...
  }
}
```

### 输出文件
写到 `data_cache/temp/evaluation/<run_id>/`：
- `result.json` — 结构化结果
- `tear_sheet.md` — Tear Sheet 报告
- `ic_timeseries.csv` — IC 时序数据（如适用）
- `quantile_returns.csv` — 分档收益（如适用）

## 失败处理

### 数据缺失
- **"FactorNotFoundError"**：因子名拼错或没算 → 跑 `analysis-v2 factor list` 看可用，跑 `analysis-v2 factor compute <名>` 算
- **"NoReturnsError"**：收益率数据缺失 → 跑 `analysis-v2 data sync daily --table stock_daily`
- **"InsufficientDataError"**：数据长度不够评估（<60 期）→ 缩短 `--horizon` 或延长日期范围

### 配置错误
- **"InvalidFactorName"**：含非法字符 → 检查 `analysis-v2 factor list --json | jq '.[] | .name'`
- **"InvalidHorizon"**：horizon < 1 → 改用 1+

### 运行时错误
- **数值溢出**：检查因子值分布（`analysis-v2 factor info <名>`）
- **OOM**：缩小股票池或缩短时间窗口

### 评估不显著（结果不通过 quality gate）
**不是错误**，是常见结果。Claude Code 应：
- 不报错，输出"通过/不通过"判断
- 若 IC < 0.02 → 建议尝试不同 horizon 或加中性化
- 若 IR < 0.3 → 建议换股票池或延长评估期

## 下一步建议

根据评估结果：

| 结果 | 建议下一步 |
|---|---|
| IC > 0.03 且 IR > 0.5（显著） | 跑 walkforward 验证 → `analysis-v2 backtest run --mode walkforward` |
| IC > 0.02 且 IR > 0.3（可用） | 注册到 FactorRegistry → `analysis-v2 research champions-sync` |
| 多因子都显著 | 跑 `research ensemble` 做组合 |
| IC 不显著 | 检查因子逻辑 / 换数据源 / 延长评估期 |

## 权限要求

- `Bash(analysis-v2 factor *)` ✅ 已有
- `Bash(analysis-v2 research *)` — v2 计划步骤 4 会加
- `Bash(analysis-v2 evaluation *)` — v2 计划步骤 4 会加
- 读取 `data_cache/factors/**` 和 `data_cache/market_data/**`

## 参考

- 主命令文件：`analysis_v2/cli_commands/factor/_eval_cmds.py:761/893`
- 批量评估：`analysis_v2/cli_commands/evaluation.py:186`
- 评估实现：`analysis_v2/evaluation/`
- v2 计划：`docs/task_automation_plan_20260701.md`
