# Task: 因子挖掘 (Factor Mining)
> **状态**: ⛔ 已退役（2026-07-17 GA 挖掘退役，2026-07-28 归档） | **类别**: 历史存档
> **不要照着跑**——所有命令均已不存在，说明见文末。

## 触发条件

用户用 Claude Code 说以下任何一种：
- "挖掘新因子" / "跑一下 GA"
- "找新因子" / "用 GA 跑一批"
- "在 <股票池> 上挖掘因子"
- "看 GA 跑出什么结果"

## 前置检查

- [ ] OHLCV 数据已同步（`data_cache/market_data/` 最新日期 ≥ 目标结束日）
- [ ] 至少 1 个对照因子已计算（用于 GA 适配度评估参考；可选）
- [ ] 股票池确定（HS300 / ZZ500 / 行业 / 自定义）
- [ ] GA 配置：种群大小、迭代数、表达式长度（默认即可）

## 主流程（按用户场景分支）

### 场景 A：GA 单次探索（最常见）

```bash
# 启动 GA 探索（建议后台跑，看 task_id）
analysis-v2 research ga-explore run \
    --pool <HS300|ZZ500|all> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD> \
    --n-pop 100 \
    --n-gen 30 \
    --max-depth 5 \
    --background
```

### 场景 B：查询 GA 进度

```bash
# 查后台任务
# 注意: task 域不存在，矿挖进度查看 data_cache/temp/mining/

# 列已有探索结果
analysis-v2 research ga-explore list
```

### 场景 C：对 GA 胜出因子做 IC + Spread 评估

```bash
analysis-v2 research ga-explore backtest \
    --run-id <ga_run_id> \
    --top-k 20
```

### 场景 D：用 vectorbt 做全量回测

```bash
analysis-v2 research ga-explore vectorbt \
    --run-id <ga_run_id> \
    --top-k 10
```

### 场景 E：从零跑一次完整挖掘（旧版入口，仍可用）

```bash
analysis-v2 research mine \
    --pool <股票池> \
    --start <YYYY-MM-DD> \
    --end <YYYY-MM-DD>
```

### 场景 F：周度管道（GA + 评估 + 注册一条龙）

```bash
analysis-v2 research weekly \
    --pool <股票池> \
    --end <YYYY-MM-DD>
```

### 清理（一般用户不需要）

```bash
# 列出所有 GA 结果
analysis-v2 research ga-explore list

# 清空指定 run 的结果（**危险**，需用户确认）
analysis-v2 research ga-explore clear --run-id <ga_run_id>
```

## 预期输出

### stdout
- GA 进度条（种群适应度、世代数）
- 胜出因子列表（带 IC / Spread 分数）
- 与对照因子的相关性矩阵

### 输出文件
写到 `data_cache/temp/mining/<run_id>/`：
- `result.json` — 胜出因子 + 评估指标
- `report.md` — 挖掘报告
- `manifest.json` — run 元数据
- `champions.jsonl` — 候选 champion 因子流

`<run_id>` 格式：`ga_<时间戳>_<6字符>`

### 退出码
- 0 = 成功
- 1 = 参数错 / 数据缺
- 2 = 部分失败（如某些因子 OOM）

## 失败处理（按错误类型）

### 数据未同步
- 跑 `analysis-v2 data sync daily --end-date <end_date>`
- 或 `analysis-v2 data meta list-sources` 看哪些源可用

### GA 表达式评估 OOM
- 缩小种群：`--n-pop 50`（默认 100）
- 缩短日期范围
- 缩小 `--max-depth`（默认 5）

### 胜出因子 IC 不显著
- **不显著本身不是错误**。诚实告知用户
- 检查：股票池是否合理、horizon 是否合适
- 建议：换股票池或加 walkforward 验证

### Vectorbt 回测失败
- 看 `data_cache/temp/mining/<run_id>/logs/`
- 通常是数据列不齐，跑 `analysis-v2 data backfill`

## 下一步建议

挖掘成功后，Claude Code 应主动建议：

1. **看胜出因子**：跑 `analysis-v2 research ga-explore list`
2. **Tear Sheet**：`analysis-v2 research tear-sheet --factor <胜出因子>`
3. **去重**：`analysis-v2 research dedup --factors <候选列表>`
4. **同步到 champion**：`analysis-v2 research champions-sync --run-id <run_id>`
5. **若 IC 显著**：建议走 `docs/tasks/factor_eval.md` 完整评估 → walkforward

## 权限要求

- `Bash(analysis-v2 research *)`（v2 settings patch 已加 broad）
- `# 查看矿挖最新日志: ls -lt data_cache/temp/mining/`
- 读取 `data_cache/temp/mining/`

## 参考

- 主命令：`analysis_v2/cli_commands/mine.py` (ga-explore)
- 旧版挖掘：`analysis_v2/cli_commands/mine.py` (mine)
- GA 引擎：`analysis_v2/mining/`
- Champion 注册：`analysis_v2/cli_commands/mine.py` (champion-mine)
- v2 计划：`docs/plans/task_automation_plan_20260701.md`

---

## ⚠️ 本手册已退役（2026-07-28 归档）

GA 因子挖掘 / alpha-lab 管道已于 **2026-07-17 整体退役**（见 ADR-0006）。
本文档中的**每一条命令都不存在**：

- `analysis-v2 research ga-explore run/list/backtest/vectorbt/clear` — `research` 域下
  只有 `html-report` / `tear-sheet` / `dedup` / `pipeline`
- `analysis-v2 research mine` — 不存在
- `analysis-v2 research weekly` — 已搬到 `analysis-v2 eval weekly`
- `analysis-v2 research dedup` — 存在（也可用 `eval dedup`）
- `analysis-v2 research champions-sync` — 已搬到 `analysis-v2 mine sync`
- `analysis_v2/mining/` 模块 — 已删除，`tests/test_architecture.py::test_no_mining_module` 禁止重建

**现在因子发现在哪**：独立的 **qsearch** 项目。`analysis_v2/` 与 qsearch 之间
禁止 Python 级耦合，只通过 `analysis_v2/api/`（门面）+ 因子文件契约
（`docs/reference/factor_file_contract.md`）通信。

**仓库内仍可用的近似能力**：

```bash
analysis-v2 eval discover-groups --help   # 因子组发现 6 阶段管道
analysis-v2 factor composite --help       # 因子组合：聚类去重 + 枚举寻优
analysis-v2 research pipeline --help      # IC初筛→逐年稳定→WFO→回测→冗余度→组合对比
```

历史代码见 git tag `pre-mining-retirement`。保留本文件仅作历史参考，**不要照着跑**。
