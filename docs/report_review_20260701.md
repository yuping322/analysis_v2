# 报告评审记录：`report (2).md`

> 日期：2026-07-01
> 评审对象：`/Users/fengzhi/Downloads/report (2).md`（"构建 Claude Science 风格的量化投研 AI 工作台：架构设计与实现"）
> 评审结论：**不采纳**。理由：与 v2 计划方向冲突，v2 已明确砍掉自建 agent。
> 关联文档：
> - `docs/task_automation_plan_20260701.md`（v2 主计划）
> - `docs/agent_layer_plan_20260701_v1_superseded.md`（v1 历史保留）

## 1. 报告定位

报告描述了一个**自建的 Claude Science 风格 5 模块 AI 工作台**：

1. Agent 循环（Perceive-Decide-Act-Observe / ReAct）
2. Skills 系统（SKILL.md + frontmatter + 渐进式披露）
3. MCP 协议层（Tools / Resources / Prompts + Hub）
4. 权限审批（Allow/Deny/Ask + HITL PermissionGate）
5. JSONL 审计 + Reviewer Agent

附加：LiteLLM 多模型路由（§8）、多源数据接入（§7）、部署与扩展（§10-12）。

**报告整体 ≈ v1（已废）方案的扩展版本**。v2 计划 §6 的"v1 → v2 砍掉"表已明确否决所有这些组件。

## 2. 逐模块评审

| 报告模块 | v2 决策 | 替代方案 |
|---|---|---|
| Agent 循环（ReAct / Perceive-Decide-Act-Observe） | ❌ 不做 | Claude Code / Codex 已是 |
| Skills 系统（SKILL.md + frontmatter） | ❌ 不做 | Claude Code 原生支持 SKILL.md |
| MCP 协议层（Tools / Resources / Prompts + Hub） | ❌ 不做 | Claude Code 原生支持 MCP |
| 权限审批（PermissionGate + HITL） | 🟡 简化 | 用 `.claude/settings.local.json` 扩展（draft：`docs/claude_settings_patch.md`） |
| JSONL 审计 + Reviewer Agent | 🟡 简化 | 用 `manifest.json`（每个 run）+ Claude Code 自带审计 |
| LiteLLM 多模型路由 | ❌ 不做 | Claude Code 已是多模型 |
| 多源数据接入（akshare/yfinance/tushare 自动回退） | ✅ 已有 | 项目 `AutoDataSource` + Circuit Breaker 已实现 |
| 事件驱动回测引擎 | ✅ 已有 | 项目 `BacktestRunner`（vectorbt 三路径）已实现 |

## 3. 不采纳的扩展方向（红线条目）

报告 §10-12 提到的所有扩展方向**全部不采纳**，与 v2 "不再自建 agent" 的红线冲突：

- ❌ Swarm 多 Agent 协作（参考 Vibe-Trading 29 个预设团队）
- ❌ 自主研究循环（Agent 夜间迭代假设）
- ❌ HPC 集成（SSH/SLURM 大规模回测）
- ❌ Jupyter AI v3 / ACP 集成
- ❌ Notebook 原生集成
- ❌ 数据源扩展（akshare/yfinance/tushare 之外的更多源）—— 暂不在 v2 范围

## 4. 报告中可借鉴的部分（非架构）

报告对 Claude Science 闭源产品的拆解可作为**背景阅读**，但有少量术语值得在 v2 文档沿用：

- "声明式权限规则" 命名 → 已在 v2 settings patch 沿用
- "JSONL 审计" vs "manifest.json" 概念区分 → v2 已选更轻量的 `manifest.json`
- "Skills 渐进式披露" → Claude Code SKILL.md 已是，仅作概念参考

仅术语层面参考，**不引入任何架构组件**。

## 5. 与 v2 计划的差距

把报告映射到 v2 计划的"还差什么"清单：

| v2 待做 | 报告对此的影响 |
|---|---|
| 4 个任务模板缺失（mining / ml_train / report / data_sync） | 无直接帮助，需按 v2 风格独立写 |
| `agents_md_appendix.md` 合入 AGENTS.md | 无直接帮助，等用户授权 |
| `claude_settings_patch.md` 合入 settings.local.json | 无直接帮助，等用户授权 |
| CLI `--json` flag 扩展到 12 域 | 无直接帮助，被 "先不要开发" 约束阻塞 |

报告对上述 v2 待办**没有任何推进作用**。

## 6. 结论

- 报告作为"自建 AI agent 框架"的方案，与 v2 方向**根本冲突**，已被明确否决
- 报告对 Claude Science 闭源产品的拆解可作为背景阅读，但**不是 v2 的实现指南**
- v2 的核心目标：**1 次用户输入 → 0 次中途询问 → 结构化结果**
- v2 的实现路径：用现成 Claude Code / Codex，把项目侧的工具调到它能舒服用

## 7. 变更历史

- 2026-07-01 创建本评审记录。来源：用户 `/goal` 与本次差距分析调研。
