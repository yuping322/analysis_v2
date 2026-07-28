# 任务手册公共约定

> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 所有 `docs/tasks/*.md` 共享本文件。各手册**只写自己特有的部分**，
> 不要复制这里的内容——复制就会不同步。

---

## 一、并发红线（先看这条）

> ⏳ **临时纪律** — 失效条件：`core/lifecycle/locks.py` 的 L1 资源锁 + L3 范围锁落地后，
> **本节整节删除**（锁会自己拒绝重叠任务，不再需要人守纪律）。
> 见 `docs/plans/data_factor_lifecycle_plan_20260728.md` §3.9、
> `docs/research/code_config_doc_boundary_20260728.md` §4。

**当前代码在并发下会静默写坏数据**，落地前只能靠纪律：

| 禁止 | 原因 |
|---|---|
| 同时跑两个 `analysis-v2 factor compute` / `factor pool` / `factor factor-batch` | 因子写入只有进程内 `threading.Lock`（`factor_batch/_pipeline_helpers.py:27`），跨进程是 read-modify-write，**后写的会抹掉先写的因子列** |
| 因子计算与 `data sync` 同时跑 | 读路径无隔离，因子会读到"前半段旧值、后半段新值"的撕裂面板。不报错、不 NaN、审计查不出来 |
| 任何两个进程写同一个 parquet 目标 | `write_atomic_parquet` 的临时文件名是固定的 `<target>.tmp`（`core/store/parquet.py:59`），两进程写同一个 `.tmp` 会互相踩踏 |

`data sync` 之间**已有**单例锁保护（`core/sync_lock.py`），会自动拒绝第二个实例——
这是唯一被保护的场景。

**跑长任务前先确认没有别的在跑**：

```bash
ps aux | grep -E "analysis-v2 (factor|data|eval)" | grep -v grep
```

有别的在跑 → 等它结束，不要并行。

> 治理方案见 `docs/plans/data_factor_lifecycle_plan_20260728.md`（§2.4-2.9 缺陷、§3.9 并发模型）。
> 方案落地后这一节会被 `analysis-v2 run` 的锁机制取代。

---

## 二、输出约定

### 路径

所有 run 产物落 `data_cache/temp/<category>/<run_id>/`：

| 任务 | category |
|---|---|
| 回测 | `backtest/` |
| 评估 | `evaluation/` |
| 报告 | `reports/` |
| ML 实验 | `ml/v2/` `ml/v3/` |
| 因子组发现 | `mining/` |
| 审计日志 | `audit/` |

稳定数据（`market_data/` `factors/` `ml_data/` `ml_models/` `calibration/`）
**不是 run 产物**，不要往里写临时结果。路径一律用 `core/config.py` 的常量，禁止硬编码。

`<run_id>` 格式：`<domain>-<command>_<YYYYMMDD>_<HHMMSS>_<6字符>`

### 每个 run 应含

| 文件 | 内容 |
|---|---|
| `result.json` | 结构化指标（机器读） |
| `report.md` | 人读报告 |
| `manifest.json` | run 元数据（参数、耗时、退出码） |

> 注意：不是所有命令都已接入 `RunContext`（`core/run_context.py`），
> 部分命令只写其中一两个文件。找不到 `result.json` 时先 `ls` 目录，不要当成失败。

### stdout

- 带 `--json` 的命令输出结构化 JSON，**优先用它**而不是解析人读表格
- 不带 `--json` 输出人读表格 + 进度

### 退出码

| 码 | 含义 |
|---|---|
| 0 | 全部成功 |
| 1 | 失败（参数错 / 数据缺 / 全部源不可用） |
| 2 | 部分失败（成功的部分已写盘） |

---

## 三、后台长任务

多数长命令支持 `--background --timeout <秒>`，提交后返回 `task_id`：

```bash
analysis-v2 data sync all --background --timeout 7200
analysis-v2 backtest run --mode batch ... --background
```

**查询用 `pipeline` 域**（2026-07-28 接线，见
`docs/research/code_config_doc_boundary_20260728.md` §6）：

```bash
analysis-v2 pipeline status --run-id <task_id>
analysis-v2 pipeline logs   --run-id <task_id>
analysis-v2 pipeline list                      # 列出所有历史任务
analysis-v2 pipeline cancel --run-id <task_id>
analysis-v2 pipeline wait   --run-id <task_id> --timeout <秒>
```

`pipeline` 域**只提供查询**，没有 `pipeline run --steps ...` 这种"一键跑多阶段"
的编排命令——那种编排已被明确砍掉（判据见
`docs/research/code_config_doc_boundary_20260728.md` §3.4）：多步骤之间需要
判断，写死成代码等于把判断固化。要串联多个块，走
[`daily_routine.md`](daily_routine.md)。

查不到时仍可以看文件兜底：

```bash
ls -lt logs/                              # per-run 日志目录
ls -lt data_cache/temp/<category>/        # run 产物
tail -f logs/<run_id>/*.log
```

> `analysis-v2 task` 域是**脚本模板生成器**（`task create` / `task list`），
> 与后台任务查询无关，不要混淆。

---

## 四、错误处理

**遇到任何错误先读 [`error_recovery.md`](error_recovery.md)**，不要凭直觉重试。

四条铁律：

1. **同一错误不超过 2 次重试**，超过就停下上报
2. **不改配置**：不动 `.env`、不动 `core/config.py`
3. **不删数据**：`data_cache/market_data/` 与 `factors/` 重建成本极高
4. **结果不显著 ≠ 错误**：IC 低、IR 低、gate 不通过，都是**事实不是故障**。
   诚实告知用户，**不要**反复换股票池 / 换 horizon 硬挤显著性

必须停下并上报（不自愈）的红线：删改 `market_data/`、改 `.env` 或密钥、
改 `core/config.py` 路径常量、`git push --force` / `git reset --hard`、API 配额耗尽、
traceback 含 `PermissionError` / `OSError` / `DiskError`。

---

## 五、跑任务前的健康检查

```bash
analysis-v2 data meta list-sources     # 数据源可用性
analysis-v2 data freshness             # 各表新鲜度
analysis-v2 factor list --json | jq 'length'
df -h data_cache/                      # 预留 ≥5GB
ps aux | grep analysis-v2 | grep -v grep   # 并发检查（见 §一）
```

---

## 六、写脚本前先查现成设施

```bash
analysis-v2 cheatsheet          # agent 快速参考：现成设施查询
analysis-v2 api                 # 统一 API 层函数清单
analysis-v2 doctor <path>       # 扫描脚本里的反模式并给替代方案
```

顺序：**现成 CLI → 统一 API（`analysis_v2.api`）→ 才考虑写脚本**。
详见 `AGENTS.md` §Agent Reuse Guidelines。
