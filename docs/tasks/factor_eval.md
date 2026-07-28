# Task: 因子评估 (Factor Evaluation)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

## 触发条件

- "评估 <因子名> 的 IC/IR" / "<因子名> 的预测能力怎么样"
- "看 <因子名> 的分档收益"
- "对 <因子A> 和 <因子B> 做去重"
- "生成 <因子名> 的 tear sheet"
- "批量评估这些候选因子：<名字列表>"

## 前置检查

- [ ] 因子在缓存里：`analysis-v2 factor list --cache`
- [ ] 行情同步到评估结束日：`analysis-v2 data freshness`
- [ ] 评估期 ≥60 个交易日

## 主流程

### 场景 A：单/多因子评估（最常见）

```bash
analysis-v2 eval run --factor <因子名> --start <YYYY-MM-DD> --end <YYYY-MM-DD>
```

多因子逗号分隔；`--periods` 控制远期收益周期；`--quick` 只跑 IC + 分组收益。

```bash
analysis-v2 eval run --factor <f1>,<f2>,<f3> --start <起> --end <止> --periods 1,5,10
analysis-v2 eval run --factor <因子名> --start <起> --end <止> --full
```

`--full` = 含稳定性 + 商业对比 + 相关性。

> **参数口径**（旧版手册这里全是错的）：
> - 是 `--factor` / `--factors`（互为别名）
> - 是 `--periods`，**没有** `--horizon`
> - `eval run` **没有** `--pool` 参数；按池评估用 `eval eval-by-index`
> - `--json` 在**域级**：`analysis-v2 eval --json run ...`

按指数分组评估：

```bash
analysis-v2 eval eval-by-index --help
```

### 场景 B：批量评估候选因子（出证书 / 进账本）

```bash
analysis-v2 eval evaluation evaluate-batch --help
analysis-v2 eval evaluation list
analysis-v2 eval evaluation ledger
analysis-v2 eval evaluation submit --help
```

> 注意是 **`analysis-v2 eval evaluation ...`** 三段式。
> 没有顶层 `analysis-v2 evaluation` 域——`evaluation` 是 `eval` 下的子命令组。

`eval evaluation scan` 是快速粗筛，**不写账本、结果不具证据效力**，
不要拿它的结果当结论。

### 场景 C：因子去重（IC 相关性）

```bash
analysis-v2 eval dedup --help
```

> `dedup` / `tear-sheet` / `html-report` 在 `eval` 和 `research` 两个域下**重复注册**，
> 两条路径都能跑。优先用 `eval`（评估域是它们的正家）。

### 场景 D：Tear Sheet / HTML 报告

```bash
analysis-v2 eval tear-sheet --help
analysis-v2 eval html-report --help
analysis-v2 eval full-report --help
```

### 场景 E：周度管道 / 因子组发现

```bash
analysis-v2 eval weekly --help
analysis-v2 eval discover-groups --help
analysis-v2 eval conditional-ic --help
analysis-v2 eval comprehensive --help
```

### 场景 F：因子还没算

评估前因子必须已在缓存里。计算入口是 **`factor factor-batch`**：

```bash
analysis-v2 factor factor-batch --start-date <起> --end-date <止> --pool HS300
analysis-v2 factor factor-batch --start-date <起> --end-date <止> --categories momentum volatility
```

> **注意日期参数不一致**：`factor factor-batch` 用 `--start-date` / `--end-date`，
> 而 `data sync` 和 `eval run` 用 `--start` / `--end`。这是 CLI 既有的不一致，照抄即可。
>
> 旧版手册写的 `analysis-v2 factor compute pool --name <因子>` **完全不存在**：
> 没有 `factor compute` 子命令；`factor pool` 也不接受 `--name` / `--pool`
> （它是全池扫描，只有 `--start/--end/--min-dates/--min-stocks`）。

> ⏳ **临时纪律** — 失效条件：L3 范围锁落地后删除本条（见 `_common.md` §一）。

**跑 `factor-batch` 前务必确认没有别的因子计算在跑**——见 `_common.md` §一。

现状：因子写入已有跨进程文件锁（同一个因子组文件不会被并发写坏），
但**没有范围级互斥**——两个进程跑重叠日期区间仍会互相等锁、拖慢，
且共享 API 配额。所以仍建议串行。

## 预期输出

`data_cache/temp/evaluation/<run_id>/`，含 `result.json` / 报告 / IC 时序等。
指标：`ic_mean` `ic_ir`（mean/std 真 IR）`rank_ic_*`、分档收益、`coverage`、`turnover`。

> 历史坑：`ic_ir` 曾在部分产物里被写成 t-stat（见 AGENTS.md 2026-07-25 变更历史）。
> 看到 IR 大得离谱先确认口径是 `mean/std` 还是 `t = ir × √n`。

## 失败处理

通用错误走 [`error_recovery.md`](error_recovery.md)。评估特有的：

| 现象 | 处理 |
|---|---|
| 因子不存在 | `analysis-v2 factor list --cache` 查真名；没算就走场景 F |
| 收益率缺失 | `analysis-v2 data sync daily --tables stock_daily` |
| 数据不足（<60 期） | 延长日期范围或缩短 `--periods` |
| 覆盖率 < 80% | **先怀疑数据不是因子**：`analysis-v2 factor diagnose <名>` 看 NaN 率与依赖链 |

### 评估不显著 —— 这不是错误

IC < 0.02 或 IR < 0.3 是**事实不是故障**。诚实告知用户，然后：

1. 先用 `analysis-v2 factor diagnose <名>` 排除数据/计算问题
   （NaN 率高、常数列、克隆日 → 是**计算**问题，该重算）
2. 数据和面板都健康、纯粹 IC 低 → 是**因子本身弱**，
   **不要**反复换池 / 换 periods 硬挤显著性

> 这两类的自动分流（`DATA_GAP` / `COMPUTE_BAD` / `FACTOR_WEAK`）是
> `docs/plans/data_factor_lifecycle_plan_20260728.md` §3.7 的规划项，尚未实现。

## 下一步建议

| 结果 | 下一步 |
|---|---|
| IC > 0.03 且 IR > 0.5 | walkforward 验证 → [`backtest.md`](backtest.md) 场景 D |
| IC > 0.02 且 IR > 0.3 | 进账本 `analysis-v2 eval evaluation submit`；冠军回流 `analysis-v2 factor ingest` |
| 多因子都显著 | `analysis-v2 fusion --help` 做多因子融合 |
| 不显著 | 见上，先分流再决定要不要重算 |

## 参考

- 评估域 CLI：`analysis_v2/cli_commands/eval_cmds.py`
- 认证/账本：`analysis_v2/cli_commands/evaluation.py`
- 评估实现：`analysis_v2/evaluation/`
- 评估 gate：`analysis_v2/evaluation/gates/`，默认启用 6 个（`evaluation/pipeline/config.py`）
- 因子诊断：`analysis_v2/cli_commands/factor/_diagnose_cmds.py`
