# docs/tasks — Agent 任务手册

> **状态**: 活跃 | **类别**: 索引 | **更新**: 2026-07-28

本目录只放**任务手册（playbook）**：用户说一句自然语言，agent 照着跑命令。
其他东西（迁移计划、一次性审查报告、设计草案）不属于这里，见 §目录规约。

---

## 分诊表：用户说 X → 读哪本

手册按**三种用法**分三本主手册，其余是它们的详细分册：

| 用法 | 主手册 | 我在干什么 |
|---|---|---|
| 看状态 | [`state_check.md`](state_check.md) | 只读，回答"现在什么情况"，不产生新数据 |
| 例行 | [`daily_routine.md`](daily_routine.md) | 按日/周/月推进数据与产出，有闸门、可续跑 |
| 研究与生成 | [`research_loop.md`](research_loop.md) | 造因子/造策略/取新数据，筛选→定证→回流→上线 |

全量 167 条 CLI 命令与这三本的对账见
[`docs/reference/cli_command_map.md`](../reference/cli_command_map.md)——
每条命令都有归属，没有孤儿命令，由 `tests/test_cli_command_coverage.py` 看守。

| 用户说 | 读 |
|---|---|
| "现在什么情况" / "看下状态" / "数据到哪天了" / "有哪些因子" | [`state_check.md`](state_check.md) |
| "跑今天的例行" / "走一遍完整流程" / "daily" | [`daily_routine.md`](daily_routine.md) |
| "找个新因子" / "试试这个表达式" / "做个新策略" | [`research_loop.md`](research_loop.md) |
| "更新数据" / "同步数据" / "补一下财务" | [`data_sync.md`](data_sync.md) |
| "评估 <因子> 的 IC/IR" / "批量评估" / "去重" / "tear sheet" | [`factor_eval.md`](factor_eval.md) |
| "回测 <因子>" / "对比 A 和 B" / "walkforward" | [`backtest.md`](backtest.md) |
| "训练 ML 因子组合" / "跑 LightGBM" | [`ml_train.md`](ml_train.md) |
| "生成周报 / 日报 / 报告" | [`report.md`](report.md) |
| "新增策略" / "注册策略" | [`add_strategy.md`](add_strategy.md) |
| "审查数据层有没有 bug" | [`data_pipeline_audit.md`](data_pipeline_audit.md) |
| **任何命令报错** | [`error_recovery.md`](error_recovery.md) ← **先读这本** |
| "挖掘新因子" / "跑 GA" | **已退役**，见 §已退役的任务（近似能力：`research_loop.md` G2） |
| "事件挖掘" / "规则引擎" | **未实现**，见 `docs/design/event_mining_plan.md` |

跑任何手册前，先读 [`_common.md`](_common.md)（输出约定、后台任务、并发红线、退出码）——
各手册不再重复这些内容。

---

## 目录规约

| 放什么 | 判据 |
|---|---|
| ✅ 任务手册 | 有「触发条件 → 命令 → 预期输出 → 失败处理 → 下一步」五段结构，可重复执行 |
| ❌ 迁移/清理计划 | 一次性，做完就过期 → `docs/plans/` |
| ❌ 审查报告 | 某次审查的结论快照 → `docs/design/` 或 `docs/archive/` |
| ❌ 设计草案 | 描述尚未实现的东西 → `docs/design/` |

**新增手册必须**：
1. 走 `_common.md` 的公共约定，不要复制粘贴
2. 命令能通过 `tests/test_docs_task_commands.py` 校验（见下）
3. 在本表登记 + 在 `AGENTS.md` §任务模式 登记

### 编排属于这里，不属于代码

多个块串起来的流程（"同步→体检→算因子→评估→报告"）**写成手册，不写成命令**。
块与块之间是判断（体检没过还要不要往下算？），固化成代码等于每次判断变化都要改代码。

代码里只放"业务上本来就是一步"的块——中间状态对外不可见、必须原子成功或整体回退。
判据见 `docs/research/code_config_doc_boundary_20260728.md` §3.4。

> 反例：`cli_commands/pipeline_cli.py` 是个通用工作流引擎，写了 202 行、
> 从未接线、无人使用。在有 LLM 的前提下，LLM 就是那个引擎。

---

## 防腐烂：机械看守

手册腐烂的根因是**没有测试盯着**——CLI 改了名、命令退役了，文档不会自己报错。
`tests/test_docs_task_commands.py` 提取本目录所有 ` ```bash ` 块里的 `analysis-v2 ...`
命令，对照真实 argparse 命令树断言子命令存在。

```bash
uv run pytest tests/test_docs_task_commands.py -q
```

改 CLI 命令名 = 同一个提交里改手册，否则测试红灯。

> 历史教训：2026-07-28 做过一次 docs/tasks 清理，只修了文档**路径**引用，
> 没验证**命令是否存在**，于是 `research ga-explore`（GA 已退役）、
> `research ml`（已搬到 `mine ml`）、`research report`（域未注册）等
> 全部带着"活跃"状态活到了下一次审查。

---

## 已退役的任务

| 任务 | 退役时间 | 去向 |
|---|---|---|
| **因子挖掘（GA）** `factor_mining.md` | 2026-07-17 | GA 挖掘/alpha-lab 管道整体退役（ADR-0006）。因子发现现在是独立 **qsearch** 项目的职责，两者只通过 `analysis_v2/api/` 门面 + 因子文件契约通信。`analysis_v2/mining/` 模块已删除，`tests/test_architecture.py::test_no_mining_module` 禁止重建。历史代码见 git tag `pre-mining-retirement`。手册已归档到 `docs/archive/task-factor_mining-retired.md` |

用户问"挖掘新因子"时，agent 应回答：GA 挖掘已退役，走 qsearch；
仓库内可用的近似能力是 `analysis-v2 eval discover-groups`（因子组发现管道）。
