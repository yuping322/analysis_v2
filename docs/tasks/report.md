# Task: 报告生成 (Report Generation)
> **状态**: 活跃（**部分能力缺失，见下**） | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

## ⚠️ 先读：通用报告域不可用

`analysis_v2/cli_commands/report_commands.py` 实现了 `report market` / `report weekly` /
`report compare`，但**该模块从未注册进 CLI**（不在 `cli_commands/__init__.py::_DOMAIN_SPECS`），
所以这些命令**跑不了**。

旧版手册里的这些命令**全部不存在**，不要再用：

| 旧版写的 | 真实情况 |
|---|---|
| `analysis-v2 research report --run-id <id>` | ✗ `research` 域下只有 `html-report` / `tear-sheet` / `dedup` / `pipeline` |
| `analysis-v2 research report --type daily/monthly/quarterly` | ✗ 不存在 |
| `analysis-v2 research weekly` | ✗ 已搬到 `analysis-v2 eval weekly` |
| `analysis-v2 research tear-sheet` | ✓ 存在（`eval tear-sheet` 也可以） |

**没有统一的"日报/月报/季报"入口。** 需要综合报告时，按下面的场景组合现有命令。

## 触发条件

- "生成周报" / "跑一下日报" / "输出月报"
- "生成某个 run 的报告" / "回测后给我一份报告"

## 主流程（按报告类型分支）

### 场景 A：回测报告

```bash
analysis-v2 backtest report --input <回测结果路径> --all
```

分章节：`--overview` `--benchmark` `--period` `--risk`（不加 `--all` 时任选其一）。
`--output` 指定输出路径。

### 场景 B：因子报告

```bash
analysis-v2 eval tear-sheet --help        # Tear Sheet
analysis-v2 eval html-report --help       # Plotly 交互式 HTML
analysis-v2 eval full-report --help       # 评估 + 回测 + 仪表盘（最全）
```

### 场景 C：周度因子研究管道

```bash
analysis-v2 eval weekly --help
```

（这是旧版 `research weekly` 的真实去向。）

### 场景 D：市场报告

```bash
analysis-v2 market state --help       # 市场状态报告
analysis-v2 market assess --help      # 维度显著性 + 框架验证 + 因子审计
analysis-v2 market dims --help        # 多预设维度收益 + 显著性检验
analysis-v2 assess-run --help         # 4d/8d/15d 预设评估
```

### 场景 E：归因报告

```bash
analysis-v2 attribution report --help          # 归因 Markdown 报告
analysis-v2 attribution ledger-report --help   # 信号账本归因周报
```

两者都优先读缓存，`--refresh` 强制重算。

### 场景 F：数据健康报告

```bash
analysis-v2 data freshness
analysis-v2 data qa inventory
analysis-v2 data qa quality --help    # 五维数据质量评分卡
```

### 场景 G：拼一份"日报"

没有现成命令，按顺序跑并汇总：

```bash
analysis-v2 data freshness                  # 1. 数据新鲜度
analysis-v2 data qa inventory               # 2. 存储健康
analysis-v2 market state                    # 3. 市场状态
analysis-v2 eval run --factor <关注的因子> --start <起> --end <止> --quick   # 4. 因子近况
```

agent 自己把四段输出汇成 Markdown。**不要**假装有 `report --type daily`。

## 预期输出

各命令输出位置不同：回测报告跟 `--output`；因子报告落
`data_cache/temp/evaluation/<run_id>/`；综合报告若手工汇总，写
`data_cache/temp/reports/<run_id>/`。路径常量见 `core/config.py`。

## 失败处理

通用错误走 [`error_recovery.md`](error_recovery.md)。报告特有的：

| 现象 | 处理 |
|---|---|
| 找不到 run 产物 | `ls -lt data_cache/temp/{backtest,evaluation,ml,reports}/ \| head` |
| 图表生成失败（matplotlib 后端） | 检查 `MPLBACKEND`；**文字报告仍会输出**，只是没图 |
| 中文乱码 | 项目已有字体配置（`analysis_v2/viz/`）；仍乱码时检查系统字体 |

## 下一步建议

1. **摘要优先**：把报告的 3-5 句结论讲给用户，**不要**整段复制报告全文
2. 发现异常 → [`error_recovery.md`](error_recovery.md)
3. 归档到 `docs/reports/<date>/` 需**用户授权**（写仓库目录）

## 参考

- 回测报告：`analysis_v2/cli_commands/backtest.py`（`report` 子命令）
- 因子报告：`analysis_v2/cli_commands/eval_cmds.py`
- 市场报告：`analysis_v2/cli_commands/market/`、`market_report.py`
- 归因：`analysis_v2/cli_commands/attribution.py`
- **未注册的通用报告域**：`analysis_v2/cli_commands/report_commands.py`
  （要启用需加进 `cli_commands/__init__.py::_DOMAIN_SPECS`）
