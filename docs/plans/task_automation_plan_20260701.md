# 任务自动化方案：基于 Claude Code / Codex
> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-02

> 日期：2026-07-01
> 状态：v2（修订后）
> 范围：让 Claude Code / Codex 能**全自动**完成量化研究任务
> 替代版本：v1 自建 AI Agent 框架（已废，见 `agent_layer_plan_20260701_v1_superseded.md`）

## 0. 重新定位（为什么改方向）

**v1（废）**：在 `analysis_v2/` 内自建 Layer 4 — agent loop + skills registry + MCP server + permission gate + JSONL audit。
**问题**：和用户已经在用的 Claude Code 完全重叠，100% 重复造轮子。

**v2（当前）**：把 Claude Code / Codex 当作**不可改的执行体**，项目侧只提供**它能舒服使用的接口**。核心指标：**1 次用户输入 → 0 次中途询问 → 拿到结构化结果**。

## 1. 现状盘点

### 1.1 已有 Claude Code / agent 基础设施（不要重做）

| 资产 | 位置 | 现状 |
|---|---|---|
| Claude Code 权限配置 | `.claude/settings.local.json` | 已有 50+ bash 授权模式（`Bash(analysis-v2 factor *)`, `Bash(uv run *)`, `Bash(ruff check *)` 等） |
| 行为准则 | `AGENTS.md` / `CLAUDE.md` | 239 行，已规定 coding 标准、命名、测试、目录规范 |
| 另一 agent runtime | `.kilo/` | Kilo Code agent 配置痕迹（不动） |
| 规划 workspace | `.sisyphus/` | 已有 boulder/plans/drafts 结构（不动） |
| CLI 主入口 | `analysis_v2/cli.py` | 14 域统一 `register(sub)` |

### 1.2 项目工具完备（量化侧无需改造）

- 20+ 数据源 + `AutoDataSource` 多源回退 + Circuit Breaker
- `BacktestRunner`（vectorbt，三路径）+ 30+ 信号 + 完整风控归因
- ML v2/v3/v4 + 16 族插件 + 校准漂移检测 + Failure KB
- 测试 150 个文件，含 api_contract 验证

### 1.3 真正缺的（agent 友好基础设施）

| 缺口 | 表现 | 影响 |
|---|---|---|
| **CLI 缺少 `--json` 输出** | 所有结果都是人类可读的表格/文本 | Claude Code 难以解析、回填到后续步骤 |
| **任务模板缺失** | 没有 `docs/tasks/backtest.md` 之类的"配方" | 每次 Claude Code 都得自己琢磨步骤 |
| **AGENTS.md 缺具体任务模式** | 现有 239 行讲的是 coding 规范，不是"用户问 X 时跑 Y" | Claude Code 接到模糊需求要猜 |
| **权限模式粒度过细** | 当前 `.claude/settings.local.json` 多是精确命令 | 新任务首次跑要每次询问 |
| **输出约定不统一** | 有些命令写 `output/` 有些写 `data_cache/temp/<run_id>/` | Claude Code 找不到结果 |
| **错误处理非结构化** | traceback 直接打印到 stderr | Claude Code 难以解析失败原因 |

## 2. 方案：5 件事 + 落地步骤

### 2.1 任务模板（`docs/tasks/`，最高 ROI）

每个模板一个文件，Claude Code 接到对应任务时按模板执行。

```
docs/tasks/
├── backtest.md          # 回测任务：单因子/多因子/事件驱动
├── factor_eval.md       # 因子评估：IC / IR / 分层回测
├── factor_mining.md     # 因子挖掘：GA + 评估 + 注册
├── ml_train.md          # ML 训练：v2/v3/v4 LightGBM
├── report.md            # 报告生成：日报/周报/月报
├── data_sync.md         # 数据同步：日常/批量
└── error_recovery.md    # 失败排查：常见错误 + 修复方法
```

每个模板结构：
```markdown
# <任务名>

## 触发条件
用户说 "<典型说法>" 时

## 前置检查
- [ ] 数据已同步到 <时间点>
- [ ] 因子已计算完成
- ...

## CLI 命令
\`\`\`bash
analysis-v2 <domain> <subcommand> [args]
\`\`\`

## 预期输出
- stdout: <概要>
- 文件: data_cache/temp/<domain>/<run_id>/<files>
- 退出码: 0=成功 / 1=失败 / 2=部分失败

## 失败处理
- <错误1>: <修复方法>
- <错误2>: <修复方法>

## 下一步建议
- <成功后该做什么>
```

### 2.2 AGENTS.md 增强（追加章节，不重写现有 239 行）

追加 3 个章节：

```markdown
## 任务模式（用户问 X 时跑 Y）

| 用户说 | Claude Code 应执行 |
|---|---|
| "回测 <策略> 在 <指数> 上 <时间>" | 读 `docs/tasks/backtest.md` |
| "评估 <因子名> 的 IC/IR" | 读 `docs/tasks/factor_eval.md` |
| "挖掘新因子" / "GA 跑一下" | 读 `docs/tasks/factor_mining.md` |
| "更新数据" | 读 `docs/tasks/data_sync.md` |
| ... |

## 输出约定（强制）

所有 CLI 输出必须写到 `data_cache/temp/<domain>/<run_id>/`，
同时输出：
- `result.json` — 机器可读（结构化指标）
- `report.md` — 人类可读（含结论、图表链接）
- `manifest.json` — run 元数据（命令、参数、退出码、时间）

## 错误处理（强制）

遇到错误时：
1. 先读 `docs/tasks/error_recovery.md` 看是否有匹配的修复方法
2. 如果是数据问题，看 `data_cache/` 是否同步
3. 如果是配置问题，看 `.env` 和 `core/config.py`
4. 不要自己猜配置 — 查文档
5. 不要重试超过 2 次（避免浪费 API 配额）
```

### 2.3 CLI `--json` 输出（核心改造点）

**优先级 P0**（最常用，最值得）：
- `analysis-v2 backtest run`
- `analysis-v2 factor eval ic`
- `analysis-v2 mining run`
- `analysis-v2 viz report`

**P1**：
- `analysis-v2 data sync`
- `analysis-v2 signal detect`
- `analysis-v2 timing run`

**实现方式**：
```python
# analysis_v2/cli_commands/_shared.py 新增
def add_json_flag(parser):
    parser.add_argument("--json", action="store_true",
                        help="Output structured JSON to stdout")

def emit_json(payload: dict, exit_code: int = 0):
    """统一 JSON 输出 + 退出码"""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.exit(exit_code)
```

JSON schema 约定（**所有** CLI 统一）：
```json
{
  "status": "success" | "failure" | "partial",
  "command": "analysis-v2 backtest run ...",
  "run_id": "backtest_ma5-ma20_20260701_143022_a3f2e1",
  "started_at": "2026-07-01T14:30:22",
  "finished_at": "2026-07-01T14:32:18",
  "duration_seconds": 116,
  "result": { ... 命令特定字段 ... },
  "artifacts": [
    "data_cache/temp/backtest/<run_id>/result.json",
    "data_cache/temp/backtest/<run_id>/report.md"
  ],
  "errors": []
}
```

### 2.4 权限策略扩展（`.claude/settings.local.json`）

在现有 allow 列表**前面**追加 broad 模式（覆盖完整任务）：

```jsonc
{
  "permissions": {
    "allow": [
      // === 高频 broad 模式（先批） ===
      "Bash(analysis-v2 backtest *)",
      "Bash(analysis-v2 factor *)",
      "Bash(analysis-v2 factor-batch *)",
      "Bash(analysis-v2 mining *)",
      "Bash(analysis-v2 ml *)",
      "Bash(analysis-v2 signal *)",
      "Bash(analysis-v2 timing *)",
      "Bash(analysis-v2 viz *)",
      "Bash(analysis-v2 research *)",
      "Bash(analysis-v2 data *)",
      "Bash(analysis-v2 evaluation *)",
      "Bash(analysis-v2 external *)",
      "Bash(analysis-v2 pool *)",
      "Bash(analysis-v2 news *)",
      "Bash(uv run analysis-v2 *)",
      "Bash(uv run python -m analysis_v2.cli *)",
      "Bash(cat data_cache/temp/**)",
      "Bash(ls data_cache/**)",
      // ... 现有精确模式保持不变 ...

      // === 新增 deny 规则（危险命令） ===
    ],
    "deny": [
      "Bash(rm -rf /)",
      "Bash(rm -rf ~)",
      "Bash(rm -rf data_cache/)",
      "Bash(git reset --hard *)",
      "Bash(git push --force origin main)",
      "Bash(git push --force origin master)",
      "Bash(DROP DATABASE *)",
      "Bash(curl * | sh)",
      "Bash(curl * | bash)",
      "Bash(wget * | sh)"
    ]
  }
}
```

**好处**：任务模板里写的命令首次跑就过，不弹权限询问。

### 2.5 输出约定

**统一写入**：`data_cache/temp/<domain>/<run_id>/`

**每个 run 必含**：
- `result.json` — 结构化结果（机器读）
- `report.md` — 人类读（Claude Code 给用户看的版本）
- `manifest.json` — run 元数据
- 可选：`chart.png`, `trades.csv`, `positions.parquet` 等命令特定产物

**`manifest.json` schema**：
```json
{
  "run_id": "...",
  "command": "analysis-v2 backtest run ...",
  "args": {...},
  "exit_code": 0,
  "started_at": "...",
  "finished_at": "...",
  "git_sha": "...",
  "python_version": "...",
  "data_snapshot": "..."
}
```

## 3. 落地步骤（5 步，全是文档 / CLI 增强）

### 步骤 1：任务模板（3-5 天）

写 `docs/tasks/` 下 5-7 个模板文件。Claude Code 接到任务时按模板跑。

### 步骤 2：CLI `--json` 输出（P0 命令，1 周）

给 4 个 P0 命令加 `--json` flag + 统一 schema。**注意**：是给现有 CLI 加 flag，不重写。

### 步骤 3：AGENTS.md 增强（1-2 天）

追加"任务模式"、"输出约定"、"错误处理"3 个章节。**不删现有 239 行**。

### 步骤 4：权限策略扩展（半天）

在 `.claude/settings.local.json` 顶部加 broad allow + 危险 deny 规则。

### 步骤 5：端到端验证（1 天）

用 Claude Code 实际跑 5 个核心任务，确认：
- 1 次输入（用户用自然语言描述）
- 0 次询问（权限预设）
- 结构化输出（result.json + report.md）

## 4. 验证标准

- [ ] 用户用 Claude Code 说"回测 MA5/MA20 在 000300 上 2020-2024" → 一次跑完，输出报告
- [ ] 用户说"评估 alpha_xxx 的 IC/IR" → 一次跑完
- [ ] 用户说"挖掘新因子（GA 跑一下）" → 一次跑完
- [ ] 用户说"生成周报" → 一次跑完
- [ ] 所有结果在 `data_cache/temp/<domain>/<run_id>/`
- [ ] 每个结果有 `result.json` + `report.md` + `manifest.json`
- [ ] 5 个核心任务首次跑都不弹权限询问

## 5. 风险

| ID | 风险 | 缓解 |
|---|---|---|
| R1 | API 成本（每次 Claude Code 会话都要钱） | 任务模板精准、错误一次就退出、避免反复试错 |
| R2 | 延迟（每任务 30s-2min） | CLI 输出 `result.json` 后立即可用，避免不必要的人读环节 |
| R3 | CLI `--json` 改完破坏现有调用方 | 新 flag 默认 False，老调用不变；测试覆盖 |
| R4 | 权限 broad 模式误批危险命令 | deny 列表强制；deny 优先级高于 allow |
| R5 | Claude Code 误解任务 | 任务模板要明确触发条件、前置检查、命令字面量 |
| R6 | `data_cache/temp/` 磁盘增长 | 已存在的目录，定期清理；不在本次范围 |

## 6. 不再做的事（v1 → v2 砍掉）

| v1 方案 | v2 决策 | 理由 |
|---|---|---|
| 自建 agent loop (`core/agent_loop.py`) | ❌ 砍 | Claude Code 已有 |
| Skills registry (`skills/`) | ❌ 砍 | Claude Code SKILL.md 已支持 |
| MCP server (`mcp/`) | ❌ 砍 | Claude Code 原生支持 |
| Permission Gate (`permissions/`) | 🟡 简化为 `.claude/settings.local.json` 扩展 | Claude Code 原生 |
| JSONL Audit (`audit/`) | 🟡 简化为 `manifest.json` + Claude Code 自带审计 | Claude Code 自带 |
| LiteLLM 集成 | ❌ 砍 | Claude Code 已是多模型 |
| SessionContext | ❌ 砍 | Claude Code 已有会话 |
| Layer 4 架构图（mermaid） | ❌ 不需要 | 不再有"内部 agent 层"概念 |

## 7. 与 v1 的对比（一句话）

**v1**：自己造一个 Claude Code 替代品。**v2**：用现成的 Claude Code，把项目侧的工具调到它能舒服用。

## 8. 变更历史

- 2026-07-01 v2（当前）：基于已有 Claude Code 集成，重定位到"项目侧适配 agent"
- 2026-07-01 v1（废弃）：自建 AI Agent Layer 框架方案 — 见 `agent_layer_plan_20260701_v1_superseded.md`

## 9. 真实验证记录（2026-07-01 跑一次后发现的硬缺口）

### 9.1 验证：`analysis-v2 backtest run` 单因子回测

**输入**：`analysis-v2 backtest run --mode single --factor qlib_alpha158_MA5 --pool 000300.SH --start 2020-01-01 --end 2020-01-10`

**结果**：
- ✅ CLI 命令通过，无权限弹询问（settings 82 allow 生效）
- ✅ 输出到 `data_cache/temp/backtest/backtest_run_20260701_223602_60b665/`
- ✅ 自动生成 `result.json`（46 键）、`summary.json`（18 键）、`report.md`
- ❌ `shape=(0, 0)` — 因子值为空，所有指标 0.00%
- ❌ pyqlib 未安装 → qlib 因子 on-demand 计算失败 → fallback 到空数据

**根因图**：
```
用户说"回测 MA5"
  → AGENTS.md 映射 → docs/tasks/backtest.md
  → analysis-v2 backtest run --factor qlib_alpha158_MA5
  → CLI 无权限阻塞 ✅
  → 因子不在预计算好的 parquet 中
  → on-demand 计算触发 → pyqlib import 失败 ❌
  → shape=(0, 0) → 指标全 0 → 输出"成功"但无意义
```

### 9.2 真实缺口清单（按可绕过性排序）

| # | 缺口 | 类型 | 是否可在"不开发"下绕过 | 能否在文档侧处理 |
|---|---|---|---|---|
| 1 | pyqlib 未安装，qlib 因子 on-demand 计算失败 | 环境依赖 | ❌ 不能绕过 | ✅ 加到前置检查 + error_recovery，但用户必须先装 |
| 2 | 预计算因子 parquet 为空（1642 列 x 0 行） | 计算流水线 | ❌ 不能绕过 | ✅ 加到 data_sync 模板的"因子计算"步骤 |
| 3 | 没有 `--json` flag（backtest 域） | CLI 输出 | ❌ 不能绕过 | ✅ 等"可以开发" |
| 4 | 没有 `manifest.json` | 输出约定 | ❌ 不能绕过 | ✅ 等"可以开发" |
| 5 | `--dry-run` 不存在 → agent 无法预览就执行 | 用户信任 | 🟡 可先试再报告 | ✅ 文档注掉 |
| 6 | settings 合入后首次跑通（无弹询问 ✅ ） | 权限 | ✅ 已验证 | — |

### 9.3 对文档的修正

1. **`error_recovery.md` 新增**：pyqlib 未安装 & 因子值为空 的诊断/修复
2. **`data_sync.md` 新增**：因子计算步骤（回测前必须先跑 `analysis-v2 factor-batch compute`）
3. **`backtest.md` 新增**：前置检查增加"因子 parquet 非空"这一步
4. **AGENTS.md 已修正**：因子名映射注释添加
5. **`task_automation_plan.md` 已验证标准**：从"假设"改为"已实测 1/5 条"

### 9.4 变更历史

- 2026-07-01 追加 §9 真实验证记录。基于 `analysis-v2 backtest run` 真实执行结果。
