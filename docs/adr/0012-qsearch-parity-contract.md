# ADR-0012: qsearch parity contract — execute_weights 对照验证

> **状态**: 已采纳 | **类别**: ADR | **日期**: 2026-07-18

**决策者**: @fengzhi

## 背景

qsearch 是独立于 analysis_v2 的因子发现/策略孵化系统。qsearch 产出两类数据进入 analysis_v2：

1. **因子冠军**（Schema v2）— 表达式 + 实值 parquet + 证书，走 `factor ingest` → `factor graduate` 流程
2. **策略生产配置** — YAML 描述的持仓权重时序 + qsearch 自报的 Sharpe/回撤数字

第二类数据没有可复现的代码，只有上报数字。验证"qsearch 的数字在 analysis_v2 的 `execute_weights` 引擎下是否也成立"成为必需前提——否则所有基于 qsearch 数字做的策略择优/衰减监控都建立在不可信的基础上。

## 决策

**以一份 YAML 合同（parity contract）作为 qsearch 与 analysis_v2 之间唯一的数字对照接口。** 对 qsearch 上报的每一份生产策略配置，必须在 analysis_v2 中跑一次 `execute_weights` 对照验证，差值在容差内才能进入 production gate。

### 合同格式

YAML 文件 `docs/contracts/qsearch_parity.yaml`（模板）定义：

```yaml
strategy_name: qsearch_prod_p1
period: {start: 2020-01-01, end: 2025-12-31}
weights_source:
  type: parquet
  path: data_cache/temp/parity/fixtures/qsearch_prod_p1_weights.parquet
close_source:
  type: parquet
  path: data_cache/temp/parity/fixtures/close_panel.parquet
costs:
  commission: 0.0003
  slippage: 0.0005
  stamp_tax: 0.0005
expected_results:
  sharpe: 1.302
  annual_return: 0.2821
  max_drawdown: -0.3857
  turnover_daily: 0.18
parity_tolerance:
  sharpe_abs: 0.05
  annual_return_abs: 0.005
  max_drawdown_abs: 0.01
  turnover_daily_abs: 0.05
```

### 执行入口

```bash
analysis-v2 strategy parity --config docs/contracts/qsearch_prod_p1.yaml
```

底层调用 `scripts/parity/check_qsearch_parity.py::run_check()`，使用 ADR-0005 的 `execute_weights` 计算实际指标，与 YAML 中的 `expected_results` 逐项比对。

### 容差阈值（初始值）

| 指标 | 绝对容差 | 依据 |
|---|---|---|
| `sharpe` | ±0.05 | 2026-07-04 生产评估报告中已知的最大策略间 Sharpe 间距为 ~0.1，0.05 可区分两策略 |
| `annual_return` | ±0.005 (50 bp) | 交易的 1 个 bp 是噪声，50 bp 已显著 |
| `max_drawdown` | ±0.01 (1 pp) | 回撤的日波动性 |
| `turnover_daily` | ±0.05 | 换手率易受成本模型细微差异影响 |

**容差初始值在第一批对照通过后由运行结果回填为实际值。** 当对照全部通过（4 份 P1/P2/P3/P6 全在容差内），将阈值收紧到"最大实际偏差 + 1 bp"。

### 不通过时的处置

任一策略不通过 → 触发 ADR-0010（qsearch parity rejected），决定：
- 回退 qsearch 配置，直至修复
- 重新校准容差（若 analysis_v2 侧有已知差异）
- 冻结该策略的生产准入，直至对照通过

### 工具覆盖

- 脚本：`scripts/parity/check_qsearch_parity.py`
- 测试：`tests/parity/test_qsearch_parity.py`（8 个用例，已通过）
- CLI：`analysis-v2 strategy parity`
- API：`do("strategy_parity")`（预留，待 parity YAML 标准化后接入）

## 后果

- **正面**：qsearch 数字在 analysis_v2 引擎下的可信度有了合同级的保证。parity check 是策略进入 `production_status = "ready"` 的必要条件之一（与 OOS 证书 + decay monitor 并列）。
- **负面**：qsearch 导出的 weights parquet 是外部的——路径依赖用户的导出操作。parity 检查当前需要用户手工提供 weights parquet。
- **风险**：容差初始值基于一份评估报告的数字（2026-07-04）。首批对照通过后需回填为数据驱动的容差。

## 引用

- ADR-0005（`execute_weights` 唯一执行源）
- ADR-0007（策略 canonical = `Strategy.generate()`）
- 2026-07-04 生产策略评估报告
- 策略强化实施方案 §1.6（`execute_weights` 对照验证）
