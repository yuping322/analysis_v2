# Task: ML 因子训练 (ML Factor Training)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-02

## 触发条件

用户用 Claude Code 说以下任何一种：
- "训练 ML 因子组合"
- "跑一下 ML 训练"
- "用 LightGBM 训练 <标签>"
- "ML 训练 <horizon> 日持仓"
- "训练 <label> 因子"

## 前置检查

- [ ] 已有 ≥10 个基础因子（`data_cache/factors/factors.parquet`）
- [ ] 标签列已定义（默认 `ret_5` / `ret_10` / `ret_20`，可用 `factor list --labels` 看）
- [ ] 训练样本足够（≥3 年日频；少于 2 年会欠拟合）
- [ ] 已有 champion 因子（可选，作为输入特征）

## 主流程（按用户场景分支）

### 场景 A：默认 ML 训练（最常见）

```bash
analysis-v2 research ml \
    --pool <HS300|all> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --horizon 5 \
    --label ret_5 \
    --n-factors 16
```

### 场景 B：自定义特征集

```bash
analysis-v2 research ml \
    --factors <factor1>,<factor2>,... \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD>
```

### 场景 C：先评估组合再训练（ensemble → ml）

```bash
# 先评估组合
analysis-v2 research ensemble \
    --factors <因子列表> \
    --pool <股票池>

# 再训练
analysis-v2 research ml --factors <胜出组合>
```

### 场景 D：ML 模型校准 / 漂移检测

```bash
# 校准
analysis-v2 research ml --calibrate \
    --run-id <ml_run_id>

# 漂移检测（已有模型时）
analysis-v2 research ml --drift-check
```

### 后台长任务（训练 >30 分钟）

加 `--background` 后台运行（`task` 域不存在，查看日志输出）。

## 预期输出

### stdout
- 特征重要性排序（LightGBM gain / split）
- 训练集 / 验证集 IC、IR
- OOS 测试集表现

### 输出文件
写到 `data_cache/temp/ml/<run_id>/`：
- `result.json` — 模型指标 + 特征重要性
- `model.pkl` — 训练好的模型（**勿提交到 git**）
- `report.md` — 训练报告（含 OOS 表现）
- `manifest.json` — run 元数据
- `importance.csv` — 特征重要性表

`<run_id>` 格式：`ml_<label>_<horizon>_<时间戳>_<6字符>`

### 退出码
- 0 = 成功
- 1 = 训练失败（数据缺 / 特征空）
- 2 = 漂移警告（仍可继续）

## 失败处理（按错误类型）

### 特征不足 / 全 NaN
- 检查 `data_cache/factors/factors.parquet`
- 跑 `analysis-v2 factor list --json` 看可用因子
- 跑 `analysis-v2 data backfill` 回填缺失列

### 训练 OOM
- 缩小 `--n-factors`（默认 16 → 8）
- 缩小股票池（HS300 比 all 少 ~80%）
- 缩短日期范围

### OOS 表现差（IC < 0.02）
- **这是事实，不算错**。诚实告知
- 建议：换特征、加正则化（`--l1 --l2`）、检查标签
- 详见 `docs/tasks/error_recovery.md` §四

### 模型漂移警告
- 跑 `analysis-v2 research ml --calibrate --run-id <run_id>` 重校
- 若严重：考虑重新训练或换标签

## 下一步建议

训练成功后：

1. **预测信号**：`analysis-v2 signal scan --model <run_id>`
2. **回测**：走 `docs/tasks/backtest.md` 场景 A（用 ML 因子作输入）
3. **校准**：`analysis-v2 research ml --calibrate --run-id <run_id>`
4. **归档**：模型默认存 `data_cache/ml_models/`（稳定数据层）

## 权限要求

- `Bash(analysis-v2 research *)`（v2 broad 已含）
- `# 查看 ML 训练输出: ls -lt data_cache/temp/ml/v3/`
- 写 `data_cache/ml_models/`（稳定数据层）
- 写 `data_cache/temp/ml/`（临时层）
- 读 `data_cache/factors/`

## 参考

- 主命令：`analysis_v2/cli_commands/research.py:3439` (ml)
- ML 框架：`analysis_v2/ml/`
- 标签定义：`analysis_v2/ml/label.py`
- 校准与漂移：`docs/QuantGPT_v2_ML方案总结.md`
- v2 计划：`docs/task_automation_plan_20260701.md`
