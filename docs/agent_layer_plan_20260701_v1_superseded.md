# AI Agent Layer 落地计划

> 日期：2026-07-01
> 状态：架构调研 (v1)
> 范围：在 `analysis_v2` 现有 4 层架构之上叠加 Layer 4 (AI 编排)
> 输入设计：`/Users/fengzhi/Downloads/report (2).md` (Claude Science 风格量化 AI 工作台)

## 0. 背景

原设计文档描述了一个面向科研的"AI 工作台"理想形态（5 模块：Agent Loop / Skills / MCP / Permission / Audit）。本项目的真实情况是：

- 已有 30.8 万行量化代码 + 7+ CLI 域 + 20+ 数据源 + 完整回测/因子/ML/挖掘流水线
- LLM 仅在 `data/news/` 下使用 2 处（`llm_client.py` + `concept_extractor.py`），无任何 Agent 模式
- 整个 `analysis_v2/` 包**零 `async def`**——同步阻塞模型
- 没有 Skills / MCP / Permission / JSONL audit 任何基础设施

**本文不是把原设计 1:1 实现**，而是基于现有项目做"裁剪 + 适配 + 渐进叠加"。详见 §3。

## 1. 现状盘点（可复用资产）

### 1.1 量化底层（✅ 全部可复用）

| 维度 | 现状 | 入口文件 |
|---|---|---|
| 数据源路由 | 20+ 适配器 + 优先级 + Circuit Breaker + 缓存 | `analysis_v2/data/router.py`, `data/abstract_data_source.py` |
| 回测引擎 | `BacktestRunner` 三路径 + vectorbt + 风控/归因 | `analysis_v2/backtesting/runner.py`, `backtesting/engine.py` |
| 信号 | 30+ 模块（cross/divergence/RSRS/regime/news…） | `analysis_v2/signals/` |
| 因子 | 表达式引擎 + `FactorRegistry` + AI-Gen 28 桥接 | `analysis_v2/factors/`, `plugins/08_llm_bridge/` |
| ML | v2/v3/v4 LightGBM、alpha_lab、bridge_backtest | `analysis_v2/ml/` |
| 挖掘 | GA + orchestrator + walk_forward + ensemble | `analysis_v2/mining/` |
| 插件 | 16 族（时间序列/NLP/GNN/RL/SSL/因果/LLM/…） | `analysis_v2/plugins/` |
| 校准 | `calibration.py` + `calibration_drift.py` + Failure KB | `analysis_v2/calibration*.py`, `failure_kb/` |
| CLI | 14 域，统一 `register(sub)` 接口 | `analysis_v2/cli_commands/__init__.py:15-90` |
| 测试 | 150 文件，含 api_contract / numerical_stability | `tests/` |

### 1.2 基础设施（🟡 部分可复用）

| 模块 | 现状 | 复用方式 |
|---|---|---|
| `RunContext` | 进程级 run_id + 输出目录 + 日志分流 | 升级为 `SessionContext`（多轮） |
| `ComputeTracker` | JSONL 指标写入 | 抽 `AuditEntry` + JSONL writer |
| `logging_config.py` | per-run 文件日志 | 共存，audit 是独立 JSONL |
| `AGENTS.md` / `CLAUDE.md` | 8KB 行为准则（已是事实上的 Skill） | 直接照搬 SKILL.md 写法 |
| `_audit_stubs/`, `_audit_workspace/` | 根目录早期 stub | 不复用，从零做 |

### 1.3 LLM 调用（🟡 仅 1 处可升级）

- `analysis_v2/data/news/llm_client.py:21-86` — DeepSeek OpenAI 兼容 wrapper，**无 function-call / stream / tool schema 能力**
- 用法：`news/concept_extractor.py`（LLM 单次抽取 → JSON → 下游读）

## 2. Layer 4 架构（叠加在现有 4 层之上）

```mermaid
flowchart TB
    subgraph L4["Layer 4 · AI 编排层（新增）"]
        direction TB
        AgentLoop["AgentLoop\n(ReAct 同步循环)"]
        SkillsReg["SkillsRegistry\n(SKILL.md + frontmatter)"]
        PermGate["PermissionGate\n(Allow/Deny/Ask + HITL)"]
        SessCtx["SessionContext\n(扩 RunContext)"]
        MCPSrv["MCPServer\n(stdio + JSON-RPC)"]
        LLMRouter["LLMRouter\n(LiteLLM 抽象)"]
        AuditLog["AuditLog\n(JSONL + manifest)"]
        Reviewer["ReviewerAgent\n(失败清单,非事实核查)"]

        AgentLoop --> SessCtx
        AgentLoop --> SkillsReg
        AgentLoop --> PermGate
        AgentLoop --> MCPSrv
        AgentLoop --> LLMRouter
        AgentLoop --> AuditLog
        Reviewer -.->|post-session| AuditLog
    end

    subgraph L3["Layer 3 · 应用层（现有）"]
        CLI["cli_commands"]
        ML["ml"]
        Mining["mining"]
        Viz["visualization"]
    end

    subgraph L2["Layer 2 · 执行层（现有）"]
        BT["backtesting"]
        TE["timing_engine"]
        Sig["signals"]
        FB["factor_batch"]
    end

    subgraph L1["Layer 1 · 计算层（现有）"]
        F["factors"]
        Ev["evaluation"]
        Ind["indicators"]
    end

    subgraph L0["Layer 0 · 基础层（现有）"]
        Core["core"]
        Data["data"]
        DD["data_download"]
    end

    L4 --> L3
    L3 --> L2
    L2 --> L1
    L1 --> L0
```

**Layer 4 内部模块依赖**（也是单向）：

```
AgentLoop
 ├→ SessionContext (singleton, 跨 turn 保持)
 ├→ SkillsRegistry (注入 system prompt)
 ├→ PermissionGate (gate 每次 tool call)
 ├→ MCPServer (执行 tool)
 ├→ LLMRouter (调 LLM)
 └→ AuditLog (记录每一步)
ReviewerAgent → AuditLog (会话后批处理)
```

## 3. 裁剪后的设计范围（明确砍掉什么）

原设计文档（`report (2).md`）面向**通用科研 AI**，对本项目过度。以下是逐项裁剪决策：

| 设计模块 | 建议 | 理由 |
|---|---|---|
| Skills 系统（SKILL.md + 渐进式披露） | ✅ **保留** | 直接复用 AGENTS.md 风格；5-10 个 skill 够用 |
| MCP server（stdio + JSON-RPC） | ✅ **保留** | 把现有 CLI 命令变成 MCP tool，可给 Cursor/Claude Desktop 用 |
| Permission Gate | ✅ **保留** | **安全关键**——AI 误调 `data delete` 会炸数据 |
| JSONL Audit | ✅ **保留** | 复现 + 事故溯源必备 |
| ReAct Agent Loop | ✅ **保留** | 核心 |
| LiteLLM 多模型路由 | 🟡 **简化**：先 1 provider + 抽象接口 | 当前只用 DeepSeek，引入 100 模型是过度设计 |
| 60+ Skills 库 | 🟡 **简化**：先 5 个（data-access / factor-analysis / backtest-protocol / risk-management / report-generation） | YAGNI |
| Reviewer Agent（事实核查） | 🟡 **简化**：只做"工具调用失败清单" | 幻觉风险有限，复杂 fact-check 价值低 |
| 实盘交易拦截 `Trade(live*)` | 🟡 **替换**：拦截危险 CLI 子命令（`data delete`、`rm -rf`、`git reset --hard`） | 本项目根本没有 live trade 能力 |
| ACP（Agent Client Protocol） | ❌ **砍掉** | 本项目不是 Jupyter 工作流，无需求 |
| MCP Hub 多服务器 | ❌ **砍掉** | 单 server 完全够用 |
| HPC/SLURM 集成 | ❌ **砍掉** | 本项目单机运行 |
| `export_reproducible_package` | 🟡 **P3** | 暂不重要 |
| Swarm 多 Agent | ❌ **砍掉** | 现阶段过度 |

## 4. 五大模块设计要点

### 4.1 Agent Loop

**关键决策**：**同步**实现，不引入 asyncio。

- `agent_loop.py::run(user_input, session)` 是同步 `def`
- LLM 调用是 IO 密集（1-30s），用 `ThreadPoolExecutor` 包装
- MCP server 内部是异步的（`mcp.server.stdio.stdio_server`），但外层 CLI 入口同步
- 状态机：`IDLE → RUNNING → WAITING_APPROVAL → RUNNING → COMPLETED/ERROR/MAX_STEPS_REACHED`
- `max_steps=30` 防失控

**不重写**现有 30 万行代码——Layer 4 反向依赖 Layer 3 即可。

### 4.2 Skills 系统

```
~/.quant-workbench/skills/<name>/SKILL.md
```

格式（照搬 AGENTS.md 风格）：
```yaml
---
name: backtest-protocol
description: "Execute quantitative backtests following strict protocols"
allowed-tools: [DataQuery, BacktestRun, Read]
model: deepseek-chat   # 可选，覆盖默认
context: fork           # 可选，子 Agent 模式
disable-model-invocation: false
user-invocable: true
---

# Backtest Execution Protocol

When running backtests, enforce:
1. Verify train/val/test periods do NOT overlap
2. Commission 0.0015, slippage 0.001
3. Benchmark: 000300.SH for A-shares
...
```

**渐进式披露**：
- system prompt 只注入 `<available_skills>` 列表（name + description，预算 15000 字符）
- LLM 决定调用某 skill 时，再注入完整 body 到消息历史

### 4.3 MCP Protocol

- 传输：stdio（先），HTTP/SSE 后续
- 三原语映射：
  - **Tools** ← 现有 14 个 CLI 域 × ~50 子命令（用 `argparse_to_json_schema` 自动转换）
  - **Resources** ← 数据路由（`AutoDataSource`） + 因子缓存 + 日志
  - **Prompts** ← slash 命令（`/backtest`, `/factor-eval`, `/report`）
- 单 server 起步，**先不做** MCP Hub

**关键复用**：CLI 的 `register(sub)` 模式已经统一，写一个反射器即可。

### 4.4 Permission Gate

```yaml
# config/permissions.yaml
rules:
  - tool: "Bash"
    pattern: "rm -rf *"
    decision: DENY
    reason: "防止数据删除"

  - tool: "Bash"
    pattern: "sudo *"
    decision: DENY

  - tool: "Bash"
    pattern: "git reset --hard*"
    decision: DENY

  - tool: "DataQuery"
    decision: ALLOW
    reason: "数据查询无副作用"

  - tool: "BacktestRun"
    decision: ALLOW
    reason: "模拟交易无副作用"

  - tool: "Write"
    pattern: "data_cache/**"
    decision: ASK

  - tool: "Write"
    pattern: "output/**"
    decision: ASK

  - tool: "Trade.live"
    decision: DENY
    reason: "研究环境禁用实盘"
```

优先级：deny > allow > 默认 ask。HITL 用 CLI `y/N` 交互（无需 Web UI）。

### 4.5 JSONL Audit

**会话文件结构**：
```
data_cache/temp/audit/<session_id>/
  ├── audit.jsonl           # 事件流
  ├── manifest.json         # 会话摘要
  └── tool_io/<call_id>.json  # 工具调用输入输出（大对象）
```

`AuditEntry` 字段：`timestamp`, `event_type`, `session_id`, `data`。
`event_type ∈ {session_start, user_input, llm_decision, tool_call, tool_result, approval_request, approval_response, llm_text, session_end, error}`。

## 5. 4 个待决决策（开 P0 前必须拍板）

| # | 决策 | 推荐方案 | 替代方案 |
|---|---|---|---|
| D1 | Agent 同步 vs 异步？ | **同步**（ThreadPoolExecutor） | 全异步重写（成本高，破坏现有 30 万行） |
| D2 | LLM 客户端合并？ | **新建 `analysis_v2/llm/`**，迁移 `data/news/llm_client.py`，加 tool/stream 支持 | 维持现状，新写一份（双客户端难维护） |
| D3 | 权限边界？ | **默认 ASK 写 `output/`/`logs/`**，**自动 ALLOW 读 `data_cache/`** | 全 ASK（用户体验差）/ 全 ALLOW（不安全） |
| D4 | MCP 传输？ | **stdio** 先上 | SSE/HTTP（需部署 server） |

## 6. 分阶段路线图

### P0：跑通骨架（2-3 周）

**目标**：用户问 → Agent 调 CLI → JSONL 留痕，端到端跑通

任务：
1. `pyproject.toml` 加 `[agent]` extras：`mcp>=1.0`, `litellm>=1.0`
2. 新建 `analysis_v2/llm/__init__.py` + `client.py`：从 `data/news/llm_client.py` 迁移并升级
3. 新建 `analysis_v2/audit/__init__.py` + `jsonl_writer.py`：抽自 `compute_tracker.py`
4. 新建 `analysis_v2/mcp/__init__.py` + `server.py`：stdio JSON-RPC + `tools/list`/`tools/call`
5. 新建 `analysis_v2/cli_commands/argparse_schema.py`：argparse → JSON Schema 反射器
6. 新建 `analysis_v2/cli_commands/agent.py`：注册 `agent run "..."`
7. 端到端 demo：`analysis-v2 agent run "回测 MA5/MA20 在 000300 上 2020-2024"`
8. `tests/test_mcp_server.py`（mock LLM，验证 schema + JSONL）
9. 文档：本文件

**验收**：
- `analysis-v2 agent run "..."` 单轮成功
- `data_cache/temp/audit/<sid>/audit.jsonl` 含完整事件流
- `pytest -v tests/test_mcp_server.py` 全绿
- ruff + mypy strict 通过

### P1：Skills + Permission + SessionContext（4-6 周）

任务：
1. `analysis_v2/skills/`：`parser.py`, `registry.py`, `executor.py`
2. `<available_skills>` 渐进式披露 + 激活时注入 body
3. `analysis_v2/permissions/`：`rule.py`, `gate.py`, `policy.yaml`
4. 预置 5 个量化 skill
5. HITL CLI 审批（`y/N`）
6. `SessionContext` 扩展 `RunContext`（多轮 + 工具上下文）
7. `tests/test_skills.py`, `tests/test_permissions.py`

**验收**：
- `analysis-v2 agent run "..."` 多轮能保持状态
- 写 `output/` 触发 ASK → 用户批准 → 继续
- 调 `data delete` 自动 DENY 并记 audit

### P2：Agent Loop 完善 + LiteLLM + Reviewer（4-6 周）

任务：
1. `analysis_v2/agent/loop.py` 完整状态机
2. `analysis_v2/llm/router.py` LiteLLM 包装（先 1 provider）
3. Skills `model` frontmatter override
4. `context: fork` 子 Agent
5. `analysis_v2/agent/reviewer.py`：工具失败清单 + 警告

**验收**：
- 状态机 6 个状态可观察（日志 + manifest）
- `model: gpt-4o` frontmatter 真的换模型
- Reviewer 输出 `checks[]` 含失败工具清单

### P3：增强（按需）

- MCP Hub（真有第二个 server 时）
- HTTP/SSE 传输
- `export_reproducible_package()`
- Prompts（slash 命令）

## 7. 风险登记表

| ID | 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|---|
| R1 | 同步 Agent 多轮延迟高 | 高 | 中 | `max_steps=30` + 工具结果缓存（复用 `core/cache`） |
| R2 | LLM 幻觉调错工具 | 高 | 高 | PermissionGate 默认 ASK 写操作 + JSONL 留痕 |
| R3 | 引入 `mcp` / `litellm` 破坏现有依赖 | 中 | 中 | 放 `[project.optional-dependencies] agent`，不强制安装 |
| R4 | 现有 30 万行被新代码反向污染 | 低 | 高 | 严格单向依赖 + `agent` 不进 Layer 0-3 |
| R5 | 与 `AGENTS.md` 风格冲突 | 中 | 低 | Skills 加载时拼成 system prompt（与 AGENTS.md 一致） |
| R6 | `_audit_stubs` / `_audit_workspace` 历史 stub 干扰 | 低 | 低 | 不复用，从零做 |
| R7 | LLM 成本失控 | 中 | 中 | `max_steps=30` + 单轮 token 上限 + 月度 cap |

## 8. 验收标准（按阶段）

### P0 验证

- [ ] `analysis-v2 agent run "回测 MA5/MA20 在 000300 上 2020-2024"` 单轮跑通
- [ ] 输出符合 `BacktestResult` schema
- [ ] `data_cache/temp/audit/<sid>/audit.jsonl` 包含 `session_start → user_input → llm_decision → tool_call → tool_result → session_end`
- [ ] `tests/test_mcp_server.py` 全绿
- [ ] ruff + mypy strict 通过
- [ ] 文档（本文件）已更新

### P1 验证

- [ ] Skills 目录扫描 + frontmatter 解析通过
- [ ] `<available_skills>` 出现在 system prompt
- [ ] 激活 skill 后完整 body 注入消息历史
- [ ] `policy.yaml` 规则覆盖 7 类操作
- [ ] HITL `y/N` 交互工作
- [ ] SessionContext 跨 turn 保持 messages + approved

### P2 验证

- [ ] 状态机 6 状态可观察
- [ ] `model: <other>` frontmatter 真的换 provider
- [ ] Reviewer 输出包含工具失败清单
- [ ] 子 Agent `context: fork` 工作

## 9. 与现有规范的对齐

按 `AGENTS.md` 要求：

- ✅ 用 `core/config.py` 的路径常量（`TEMP_AUDIT_DIR`, `TEMP_AGENT_DIR` 待新增）
- ✅ 复用 4 层架构——Layer 4 → Layer 3 → Layer 2 → ...
- ✅ ruff（line-length 88）+ mypy strict
- ✅ 长期代码进 `analysis_v2/`，一次性脚本进 `scripts/debug/`（用完即删）
- ✅ 长期 CLI 考虑合入 `cli_commands/agent.py`

## 10. 附录：核心复用点（文件:行号）

| # | 操作 | 现有位置 | 新位置 |
|---|---|---|---|
| 1 | 扩展 RunContext → SessionContext | `analysis_v2/core/run_context.py:32-83` | 同目录新增 `session_context.py` |
| 2 | JSONL 写入（已有） | `analysis_v2/core/compute_tracker.py:23-60` | 抽 `audit/jsonl_writer.py` 复用 |
| 3 | CLI → MCP tool 转换 | `analysis_v2/cli_commands/__init__.py:15-90` | `cli_commands/argparse_schema.py` |
| 4 | LLM 客户端升级 | `analysis_v2/data/news/llm_client.py:21-86` | 迁至 `analysis_v2/llm/client.py` |
| 5 | 数据路由 → MCP resources | `analysis_v2/data/router.py:66-89` | `mcp/resources.py` 包装 |
| 6 | AGENTS.md 风格 → SKILL.md | `AGENTS.md:1-100` | 用户 `~/.quant-workbench/skills/*/SKILL.md` |
| 7 | 路径常量 | `analysis_v2/core/config.py:62-82` | 新增 `TEMP_AGENT_DIR` |

## 11. 变更历史

- 2026-07-01 v1: 初稿，基于设计文档 `report (2).md` 调研输出
