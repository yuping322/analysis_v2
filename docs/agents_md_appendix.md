# AGENTS.md 待追加章节（待评审，未合入）

> 用途：这是 **draft**，不是直接修改 `AGENTS.md` / `CLAUDE.md`。
> 评审通过后由人手（或你自己）把以下 3 章节追加到 `AGENTS.md` 末尾。
> 详细计划见 `docs/task_automation_plan_20260701.md` §3.2。

---

## 任务模式（用户问 X 时跑 Y）

> 收到用户自然语言请求时，**先在本节查匹配**，再决定读哪个 `docs/tasks/<name>.md`。

| 用户说（典型说法） | 任务模板 |
|---|---|
| "回测 <因子> 在 <池> 上 <起> 到 <止>" | `docs/tasks/backtest.md` |
| "跑一下 <因子> 的分档回测" | `docs/tasks/backtest.md` 场景 A |
| "对比 <A> 和 <B>" | `docs/tasks/backtest.md` 场景 C |
| "用 walkforward 验证 <因子>" | `docs/tasks/backtest.md` 场景 D |
| "评估 <因子> 的 IC/IR" | `docs/tasks/factor_eval.md` 场景 A |
| "<因子> 的预测能力怎么样" | `docs/tasks/factor_eval.md` 场景 A |
| "批量评估这些因子：<列表>" | `docs/tasks/factor_eval.md` 场景 B |
| "对 <A> 和 <B> 做去重" | `docs/tasks/factor_eval.md` 场景 C |
| "生成 <因子> 的 tear sheet" | `docs/tasks/factor_eval.md` 场景 D |
| "挖掘新因子" / "GA 跑一下" | `docs/tasks/factor_mining.md`（待写） |
| "训练 ML 因子组合" | `docs/tasks/ml_train.md`（待写） |
| "生成周报" / "跑一下日报" | `docs/tasks/report.md`（待写） |
| "更新数据" / "同步数据" | `docs/tasks/data_sync.md`（待写） |
| 任何命令报错 | `docs/tasks/error_recovery.md` |

**模糊请求的处理**：
- 用户只说"做个分析"但没说哪个因子 / 哪个时间 → 先问 1 个最关键的问题（其他用合理默认）
- 用户给了多个因子但只说"分析" → 默认按 IC 评估（场景 A），跑完再问要不要走批量

---

## 输出约定（强制）

> Claude Code 跑 `analysis-v2` 命令时，**所有结果统一写到下面位置**。

### 路径约定

```
data_cache/temp/<domain>/<run_id>/
```

- `<domain>` ∈ `{data, factor, signal, backtest, timing, research, viz, news, ...}`
- `<run_id>` 由 `RunContext` 自动生成，格式：`<domain>_<cmd>_<时间戳>_<6字符>`
- 例：`data_cache/temp/backtest/backtest_run_ma5-ma20_20260701_143022_a3f2e1/`

### 每个 run 必含 3 个文件

| 文件 | 内容 | 谁读 |
|---|---|---|
| `result.json` | 结构化指标（机器读） | Claude Code 下一步决策 |
| `report.md` | Markdown 报告（人读） | 用户 |
| `manifest.json` | run 元数据（命令、参数、退出码、时间、git SHA） | 审计/复现 |

### stdout 行为

- 主输出走 `report.md` 内容（人类可读）
- 加 `--json` flag 后输出 JSON 到 stdout（Claude Code 优先用这个）
- 进度信息走 stderr（不污染 stdout）

### 退出码

- `0` = 成功
- `1` = 失败（参数错 / 数据缺 / 异常）
- `2` = 部分失败（多任务中部分成功）

---

## 错误处理（强制）

> **先读 `docs/tasks/error_recovery.md`**，不要凭直觉重试。

### 黄金规则

1. **不盲目重试**：同错误最多 2 次，第 3 次必须停下
2. **不要自己改配置**：`.env` / `core/config.py` / `data_cache/` 都不能自动改
3. **不要删数据**：`data_cache/` 是事实来源，只追加不删除
4. **失败必须上报**：完整复制 stderr 给用户

### 何时停下 + 问用户（红线）

- 涉及 `data_cache/market_data/` 修改/删除
- 涉及 `git push --force` / `git reset --hard` / `rm -rf`
- 涉及 `.env` 或密钥
- 涉及修改 `core/config.py` 路径常量
- 第三方库 traceback（vectorbt / numpy / pandas / duckdb）
- API 配额信号

### 重试规则（按错误类型）

| 错误 | 最多重试 | 策略 |
|---|---|---|
| 网络超时 | 3 | 指数退避 5s→15s→45s |
| 数据源 fallback | 2 | 切下一优先级源（`AutoDataSource` 已自动） |
| 参数错 | 0 | 直接报错 |
| OOM | 1 | 缩小 50%（股票池或日期范围） |
| traceback 第三方 | 0 | 报错，上报 |

### 健康检查（任务跑前可跑）

```bash
analysis-v2 data meta               # 数据源健康
analysis-v2 factor list --json | jq 'length'  # 因子数量
ls -lt data_cache/temp/backtest/ | head -5    # 最近 run 健康度
```
