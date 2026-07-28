# Task: 错误排查 (Error Recovery)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28

> 跨任务急救手册。Claude Code 跑任何 analysis-v2 命令遇到错误时**先读这个文件**。
> 公共约定见 [`_common.md`](_common.md)——尤其 §一并发红线，
> **"结果莫名其妙"的第一嫌疑是并发**，不是代码 bug。

## 触发条件

跑任何 `analysis-v2` 命令后：
- 退出码 ≠ 0
- 抛出未捕获异常
- 30 秒内无输出（疑似卡死）
- 输出含 `Error` / `Failed` / `Exception` / `Traceback`

## 总原则

1. **不盲目重试**：超过 2 次同错误立刻停下来
2. **优先看本文件**：常见错误都列了
3. **不修改配置**：不要自己改 `.env` / `core/config.py`
4. **不删数据**：`data_cache/` 不删；日志只追加
5. **失败上报**：粘贴完整 stderr 给用户，标记"需人工介入"

## 一、数据缺失类

### 因子不存在（`FactorError` / 因子未计算）

**诊断**：
```bash
analysis-v2 factor list --cache
analysis-v2 factor list --json | jq '.[] | select(.name | contains("xxx"))'
analysis-v2 factor diagnose <name>      # NaN 率 / 值分布 / 依赖链 / schema 位置
```

**修复**：
- 拼写错：纠正名字
- 因子没算：
  ```bash
  analysis-v2 factor factor-batch --start-date <起> --end-date <止> --pool <池>
  ```
  ⚠️ **没有** `factor compute pool --name` 这个命令（旧版手册的错）。
  `factor pool` 是全池扫描，不接受 `--name`/`--pool`。
- 因子在外部源：`analysis-v2 factor external --help`

### 行情数据缺失（`DataSourceError` / 行情未同步）

**修复**：
```bash
analysis-v2 data sync daily --start <date> --end <date>
```

⚠️ 是 `--start` / `--end`，**不是** `--start-date` / `--end-date`（旧版手册的错）。
补单张表加 `--tables <表名>`（复数）。

若是节假日数据缺失（正常），跳过该日期。

### 股票池为空（`CacheError` / 池中无股票）

**诊断**：
```bash
analysis-v2 data pool <池名>       # 位置参数，列出成分股代码
```

**修复**：
- 命名池拼错：`HS300` `ZZ500` `ZZ800` `CYBZ` `ZXBZ` `A` `AA` `small` `small_25`
- 指数代码错：用 `000300.SH` / `000905.SH` 等
- 文件路径错：检查文件存在且格式对（一行一个代码）

### 数据不足（`CacheError` / 缺少足够历史期数）

**修复**：
- 延长日期范围（最少 60 个交易日）
- 或缩短 `--horizon`（如 5 → 1）
- 或换股票池（个股池数据少，HS300 数据多）

## 二、配置类

### `ConfigError: ANALYSIS_XXX not set`

**诊断**：
```bash
grep -E "^ANALYSIS_" .env | head -20
```

**修复**：提示用户检查 `.env` 文件，**不要自己改**。

### `PermissionError: cannot write to data_cache/...`

**诊断**：
```bash
ls -la data_cache/temp/backtest/ | head -5
df -h data_cache/
```

**修复**：
- 权限问题：`chmod -R u+w data_cache/`（Claude Code 不要自动跑，先问用户）
- 磁盘满：清理 `data_cache/temp/` 旧 run

### `InvalidArgument: --xxx <value>`

**修复**：
- 跑 `analysis-v2 <domain> <sub> --help` 看正确参数
- 检查参数名拼写（最常见的错误）

## 三、运行时类

### OOM (MemoryError / killed)

**修复**（按优先级）：
1. 缩小股票池：`--pool HS300` 而非 `all`
2. 缩短日期范围
3. 减小 `--top-k`（评估时）
4. 改用 `--background` 跑（系统会调大内存）
5. **不要**减小 `--workers`（默认已是最优）

### TimeoutError (>7200s)

**修复**：
- 加 `--background --timeout <秒>`，但**没有查询 task_id 的 CLI**（见 `_common.md` §三），
  只能看 `logs/<run_id>/` 与产物目录
- 长任务本来就应该用后台模式

### 数据源 API 错误（`AKShareError` / `TushareError`）

**自动处理**：`AutoDataSource` 已实现多源回退 + Circuit Breaker。
**仍失败**：
```bash
analysis-v2 data meta list-sources
```
若全部不可用：暂停任务，提示用户检查网络 / API key。

⚠️ 熔断器状态是**进程内**的，多进程各熔各的——又一条不要并发跑的理由。

### 结果诡异但不报错（数值突变 / 前后不一致 / 因子列凭空消失）

**第一嫌疑是并发**，不是代码 bug。检查：

```bash
ps aux | grep -E "analysis-v2 (factor|data|eval)" | grep -v grep
ls -lt data_cache/factors/<年>/<日期>/          # 有 _partial_* 文件说明写入被护栏拦过
ls -lt data_cache/temp/audit/                   # 看最近的 sync manifest / pipeline 审计
```

已知的并发损坏形态见 `_common.md` §一 与
`docs/plans/data_factor_lifecycle_plan_20260728.md` §2.4-2.9。
**确认有并发 → 串行重跑一遍，不要在损坏结果上继续分析。**

### traceback 是 vectorbt / numpy / pandas 内部

**修复**：
1. 复制完整 traceback 给用户
2. 看 traceback 最后一行是否提到具体数据/参数
3. **不要**尝试自己 fix 第三方库问题
4. 标记为"需人工介入"

## 四、结果不显著类（不是错误！）

### IC 接近 0 / IR < 0.3

**这不报错**。Claude Code 应：
1. 诚实告知用户"该因子当前评估不显著"
2. 提供诊断建议（见下方）
3. **不要**反复重试或换股票池硬挤出显著性

> ⏳ **部分临时** — 失效条件：`analysis-v2 factor triage` 落地后，
> 下面的**手工判定步骤**改为"跑 triage，按 verdict 处理"；
> 但三种 verdict 的**解释**（尤其"FACTOR_WEAK 为什么不该重跑"）永久保留。

**先分流，再决定要不要重跑**（三选一，不要跳过这一步）：

```bash
analysis-v2 factor diagnose <因子名>      # NaN 率 / 值分布 / 依赖链 / schema 位置
analysis-v2 data freshness                # 上游表是否缺日期
```

| 判定 | 证据 | 该做什么 |
|---|---|---|
| **DATA_GAP** | 上游表分区缺失 / 行数异常 | 补数据：`analysis-v2 data sync daily --start <起> --end <止> --tables <表>` |
| **COMPUTE_BAD** | NaN 率高 / 常数列 / 覆盖率 < 80% | 重算因子：`analysis-v2 factor factor-batch --start-date <起> --end-date <止> --force` |
| **FACTOR_WEAK** | 数据健康、面板健康，纯粹 IC 低 | **不要重跑**。诚实告知"因子本身弱"，这是结论不是故障 |

**可以试的（有限度）**：换 `--periods`（1/5/10）看不同预测期、换评估区间。
**不要做的**：反复换股票池直到出显著性——那是在挖 p-hacking 的坑。

> 注：`--horizon` / `--neutralize` / `--direction` 这些参数**在评估命令上不存在**
> （旧版手册的错），真实参数见 [`factor_eval.md`](factor_eval.md) 场景 A。

### Walkforward 各段 IC 不一致（不平稳）

**修复**：
- 缩短样本期，看哪一段开始衰减
- 检查是否因子有 regime 依赖：`analysis-v2 eval run --factor <名> --full`（含稳定性分析）

## 五、Claude Code 应当上报给用户的信号

下列情况**必须**停下 + 上报 + 等用户决定，不要再试：

- 涉及删除/修改 `data_cache/market_data/` 的操作（不可重建的成本）
- 涉及 `git push --force`、`git reset --hard` 等危险 git 操作
- 涉及修改 `.env` 或密钥
- 涉及修改 `core/config.py` 路径常量
- API 配额耗尽信号
- 任何 traceback 含 `PermissionError` / `OSError` / `DiskError`

## 六、健康检查（任务跑前可跑）

```bash
analysis-v2 data meta list-sources         # 数据源可用性
analysis-v2 data freshness                 # 各表新鲜度
analysis-v2 data qa inventory              # 缓存清单与健康检查
analysis-v2 factor list --json | jq 'length'
df -h data_cache/
ps aux | grep analysis-v2 | grep -v grep   # 并发检查（见 _common.md §一）
```

## 七、故障排查流程图

```
跑命令出错
  ├─ 退出码 = 0 ？ → 不算错，可能是 warning
  ├─ 有别的 analysis-v2 进程在跑？ → 先怀疑并发（_common.md §一），串行重跑
  ├─ stderr 含 "Error:" → 搜本文件关键字
  ├─ 没匹配 → 跑 `analysis-v2 <domain> <sub> --help` 核对参数
  │            （手册里的参数名不一定对，--help 是唯一真相源）
  ├─ 仍不明 → 看 `logs/<run_id>/` 与 `data_cache/temp/<category>/<run_id>/` 最后 50 行
  ├─ 仍不明 → 看 git log 最近 5 条（是不是改坏了）
  └─ 仍不明 → 完整复制给用户，标记"需人工介入"，不要自动重试
```

## 八、重试规则

> ⏳ **临时纪律** — 失效条件：`core/lifecycle/recovery.py` 落地后，
> **下面这张表移入配置**（`config/policy.yaml::recovery`），本节只保留
> "什么时候必须停手问人"的判断说明。见
> `docs/research/code_config_doc_boundary_20260728.md` §4。

| 错误类型 | 最多重试次数 | 重试策略 |
|---|---|---|
| 网络超时 | 3 | 指数退避 5s → 15s → 45s |
| 数据源 fallback | 2 | 切下一优先级源 |
| 参数错 | 0 | 直接报错 |
| OOM | 1 | 缩小 50% 重试 |
| traceback 第三方 | 0 | 报错，上报 |
| API 配额 | 0 | 报错，等用户 |

> 重试上限之外还有一条**终止条件**：同一个失败单元连续 3 次仍失败 →
> 标记"需人工介入"并停止，不要继续烧配额。

## 参考

- 主 CLI 入口：`analysis_v2/cli.py`；域注册表 `analysis_v2/cli_commands/__init__.py`
- 错误处理基类：`analysis_v2/core/exceptions.py`
- 错误处理设计：`docs/adr/0008-error-handling-rationale.md`
- 路径常量：`analysis_v2/core/config.py`
- 并发/生命周期治理方案：`docs/plans/data_factor_lifecycle_plan_20260728.md`
