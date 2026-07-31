# 开发缺口清单 — 按"赚钱"价值链反推

> 维护人: 量化研究框架维护者
> 创建: 2026-07-30（接续 dev_roadmap.md 的"按模块列任务"思路，因用户原话"思路不对"而重写）
> 状态: 与 dev_roadmap.md 互补 —— 本文件专门回答"现在还**要写哪些代码**才赚钱"，roadmap.md 留给"全图 + 历史状态"

## 0. 终极目标与价值链

**用稳定盈利的量化策略在实盘持续赚取 alpha (PnL > 0 持续 12+ 月)**。

因果链（任一断链则赚钱中断）：

```
赚钱 (实盘 PnL > 0)
  ↑ 需要：策略上线 / 下单 / 风控 / 归因
策略 (多策略组合 + 资金分配 + 部署门)
  ↑ 需要：策略库 (registry 已有 50+) + 风险接线 + regime 切换
因子组合 (fusion / dynamic weight / 拥挤度)
  ↑ 需要：好因子库 + fusion 引擎 + 正交化
好因子 (IC/IR/FDR 评估认证)
  ↑ 需要：因子库 + 因子评估 + 去重 + 正交化
好数据 (全/准/稳/新鲜)
  ↑ 需要：数据源 + 表 + 字段 + 下载 + 检查
+----------------------------------------------------+
| 横切：评测 (data + factor + strategy 三层都评)    |
| 辅助：报告 / 可视化 / 监控 / 告警 / 归因 / CLI    |
+----------------------------------------------------+
```

## 1. 缺口总表（只列需要写代码的，已有设施折叠到状态栏）

> 阅读约定: 🔴 = 真缺口必须写代码 · 🟡 = 部分在但需接线 / 补全 · ✅ = 已就绪

### 1.1 策略层（距赚钱最近、阻塞最强）

| 缺口 | 优先级 | 真因 | 现状 | 要写什么 / 写多少 |
|---|---|---|---|---|
| 🔴 **L1 券商 API client** | P0-1 | 没它 paper 不能落地为 PnL | `live_trading/` 整目录不存在 | `live_trading/broker/<broker>_client.py` (~300 行/家) + `__init__.py` 注册 — 需要用户先选定 1 家券商 (华泰/中泰/QMT/PTrade) |
| 🔴 **L2 下单/撤单/查询** | P0-1 | 同上 | 同上 | `live_trading/orders.py` (~400 行) + adapter 抽象 |
| 🔴 **L3 仓位同步 (模拟→真实)** | P0-2 | 仓位漂移是亏钱最大单一原因 | 同上 | `live_trading/position_sync.py` (~300 行) |
| 🔴 **L4 实时风控告警** | P0-2 | 没告警=亏到爆仓才发现 | 同上 | `live_trading/risk_alert.py` (~250 行) + 复用 notify/ 通道 |
| 🟡 **S2 风险接入 compiler.py** | P1 | 现金分配/衰减监控/OOS 部署门/最小持仓 4 件已存在, 只差最后一行接入 | `strategies/risk/wiring.py` (239 行) 已就绪 + `compiler._apply_risk_wrappers` 只 wrap min_holdings | 改 `compiler.py` 加 ~5 行: `if has_risk_config(meta): strategy = RiskAwareStrategy(strategy, build_risk_pipeline(meta), meta)` + 1 个端到端冒烟测试 (~80 行) |
| 🟡 **S5 OOS 部署门接通策略** | P1 | 没部署门, 策略回撤全靠肉眼 | `oos_deploy_gate.py` + `strategy_certificate.py` 已存在, 没接到各策略上线流程 | 把 OOSGate 当成策略编译后期 hook (~30 行, 在 compiler.py 同处) |
| 🟡 **C5 regime→fusion 动态权重** | P2 | regime 切换权重现在只跑得到 s2 策略内部 | `strategies/regime/s2_dynamic_weights.py` 已存在 | 接到 fusion CLI (`cli_commands/fusion.py`) 的 combine 流程 (~50 行) |

### 1.2 因子组合层（赚钱效率放大器）

| 缺口 | 优先级 | 真因 | 现状 | 要写什么 / 写多少 |
|---|---|---|---|---|
| ✅ fusion IC/IR/风险平价 | — | 已有 CLI | `cli_commands/fusion.py` (241 行) | — |
| 🟡 **fusion 模块化** | P2 | 现在 fusion 是 CLI 里硬编码, 没法被策略 import 调用 | `analysis_v2/fusion/` 目录不存在 | 新建 `fusion/` 把现有 CLI 实现下沉为模块: `combiner.py` + `registry.py` + `__init__.py` (~300 行) |
| ✅ ML 组合 (LightGBM/XGBoost) | — | 已就绪 | `ml/build_weights.py` + `ml/factor_combo.py` | — |
| 🟡 **C6 拥挤度接入组合权重** | P2 | 拥挤度指标已算, 没参与权重 | `scoring/crowding/` (7 文件, 完整) | `crowding/metrics.py` 已有 `compute_correlation_inflation`, 接进 fusion 权重调整 (~100 行) |
| ✅ 正交化 | — | 已就绪 | `factors/orthogonalize.py` (上一轮完成) | — |
| ✅ 去重 | — | 已就绪 | `evaluation/dedup` | — |

### 1.3 因子层

| 缺口 | 优先级 | 真因 | 现状 | 要写什么 / 写多少 |
|---|---|---|---|---|
| ✅ 因子库 | — | 100+ 个因子已注册 | `factors/` (130+ 文件) | — |
| ✅ IC/IR/FDR | — | 已就绪 | `evaluation/` + `FactorEval` | — |
| ✅ 正交化 | — | 已就绪 | `factors/orthogonalize.py` | — |
| 🟡 **F4 因子 regime 自动 tag** | P2 | 牛/熊/震荡下哪些因子该用, 现在靠人脑 | `dim/` 13 维 Alpha 已有, 没自动 tag | 新建 `factors/regime_tag.py` + 接到 factor manifest 输出 (~200 行) |
| 🟡 **F2 因子去重 CI 门禁** | P2 | 加新因子可能和老的重, 现在靠 review | `evaluation/dedup` 现成 | 写 `.github/workflows/dedup.yml` (~40 行) 即可 |

### 1.4 数据层（赚钱链路最底座, 但现状最完整）

| 缺口 | 优先级 | 真因 | 现状 | 要写什么 / 写多少 |
|---|---|---|---|---|
| ✅ 15 个数据源 (akshare/tushare/baostock/...) | — | 已就绪 | `data/` (40+ 文件) | — |
| ✅ 109 张表 / 466 字段 | — | 已就绪 | `data/_registry.py` | — |
| ✅ 下载 (sync daily/bulk/event/...) | — | 已就绪 | `cli_commands/data.py::sync` | — |
| ✅ 检查 (doctor/audit/qa/fix/freshness) | — | 已就绪 | 同上 | — |
| 🟡 **D3 新增字段 plan→apply 闭环** | P2 | `data field plan` 只 dry-run, 没有真正写盘的 CLI | `cli_commands/field_cmds.py::plan` | 加 `data field apply` (~150 行) + 写路径单测 |
| 🟡 **D4/D5 schema/字段契约 CI 化** | P3 | 漂移和死别名现在靠手工跑 | `data audit` + `data field audit` 现成 | 写 GitHub Actions 跑 `audit --fix` + `field audit` (~30 行 yaml) |

### 1.5 横切：评测层

| 缺口 | 优先级 | 真因 | 现状 | 要写什么 / 写多少 |
|---|---|---|---|---|
| ✅ 因子 IC/IR/FDR | — | 已就绪 | `evaluation/` | — |
| ✅ 数据多源交叉验证 | — | 已就绪 | `data qa validate/compare` | — |
| ✅ 因子清单 + PIT 抽样 | — | 已就绪 | `data manifest --pit-sample` | — |
| ✅ 因子去重 | — | 已就绪 | `evaluation/dedup` | — |
| ✅ 策略 walk-forward | — | 已就绪 | `backtesting/walk_forward*.py` | — |
| ✅ 策略 OOS 认证 | — | 已就绪 | `strategies/risk/strategy_certificate.py` | — |
| ✅ 三层链路健康度定位 | — | 已就绪 | `evaluation/link_health.py` (363 行) — **roadmap.md 误标为"不存在"** | — |
| 🟡 **E7 Regime 适应性统一评估** | P2 | 现在 regime 内部分开跑, 没有"同一因子在牛/熊/震荡下统一打分" | `strategies/regime/single_factor_scan.py` 有部分能力 | 加 `evaluation/regime_fitness.py` 输出 per-regime IC table (~200 行) |
| 🟡 **E8 真实 vs 简化回测差距** | P2 | 简化回测 overfit 风险无法量化 | `backtesting/` 有简化与真实执行 | 加 `evaluation/sim_real_gap.py` (~150 行) |

### 1.6 辅助层（赚钱的最后一道闭环）

| 缺口 | 优先级 | 真因 | 现状 | 要写什么 / 写多少 |
|---|---|---|---|---|
| ✅ 报告 CLI | — | 已就绪 | `cli_commands/report_commands.py` (上一轮接入) | — |
| ✅ 告警通道 (log/webhook/slack/feishu/dingtalk) | — | 已就绪 | `notify/` (5 文件) + `cli_commands/notify.py` (上一轮完成) | — |
| ✅ 可视化 (matplotlib/plotly) | — | 已就绪 | `visualization/` | — |
| ✅ Markdown/HTML 报告 | — | 已就绪 | `visualization/markdown_report` + `html_report` | — |
| ✅ 归因框架 | — | 已就绪 | `attribution/` (6 文件) | — |
| 🟡 **A5 后台任务监控落地** | P2 | `pipeline_cli.py` 写得完整但没注册到 `_DOMAIN_SPECS` | `cli_commands/pipeline_cli.py` 5 个子命令齐全 | 在 `__init__.py` 末尾加 `("pipeline", f"{_PACKAGE}.pipeline_cli")` 1 行 + 6 个测试锁住 |
| 🟡 **L5 PnL 自动归因 cron** | P1 | 亏钱后不知道亏在哪 | `attribution/reporting.py` 现成 | 写 `scripts/cron/pnl_attribution.py` (~80 行) |

## 2. 按"距赚钱距离"重排的 P0/P1 punch list

> 数字 = 估算代码行数（含测试）。P0 = 没有它就不会有 PnL，P1 = 没有它 PnL 不可信 / 不可持续。

### P0 — 必须立即动手（按依赖顺序）

1. **券商接入** (1000 行) — **阻塞前提**，需用户选 broker
   - 1.1 `live_trading/broker/<broker>_client.py` (~300)
   - 1.2 `live_trading/orders.py` (~400)
   - 1.3 `live_trading/position_sync.py` (~300)
   - 1.4 `live_trading/risk_alert.py` (~250) — 复用 notify/

2. **风险接入 compiler.py** (90 行) — 让现有 4 件风险组件真正生效
   - 2.1 `compiler.py` 改 5 行 (~5)
   - 2.2 端到端冒烟测试 (~80)
   - 2.3 把 OOS 部署门也接进来 (~5)

### P1 — 季度内必须完成

3. **PnL 自动归因 cron** (~80)
4. **Fusion 模块化** (~300) — 让 fusion 能被策略 import
5. **F4 因子 regime 自动 tag** (~200)
6. **Regime 适应性统一评估** (~200)
7. **真实 vs 简化回测差距分析** (~150)
8. **拥挤度接入组合权重** (~100)
9. **Regime→fusion 动态权重** (~50)

### P2 — 中期（半年）

10. **D3 字段 plan→apply 闭环** (~150)
11. **A5 后台任务监控落地** (~10 + 测试 100)
12. **F2 因子去重 CI 门禁** (~40 yaml)
13. **D4/D5 schema/字段 CI 化** (~30 yaml)

## 3. 立刻能动手的（不等用户决策）

以下都是 🟡 接线型工作，不需要外部依赖，可今天开干：

| 序 | 任务 | 行数 | 阻塞 |
|---|---|---|---|
| 1 | `strategies/compiler.py` 接入 RiskAwareStrategy + OOS 部署门 | ~15 | 无 |
| 2 | `evaluation/regime_fitness.py` 新建 | ~200 | 无 |
| 3 | `evaluation/sim_real_gap.py` 新建 | ~150 | 无 |
| 4 | `fusion/` 模块下沉 (拆 `cli_commands/fusion.py`) | ~300 | 无 |
| 5 | `factors/regime_tag.py` 新建 | ~200 | 无 |
| 6 | `crowding/metrics.py` 接入 fusion 权重 | ~100 | 无 |
| 7 | `cli_commands/pipeline_cli.py` 注册到 `_DOMAIN_SPECS` + 锁住测试 | ~110 | 无 |

合计: ~1075 行新/改代码 + 适量测试，**不依赖任何外部决策**，本周可完成。

## 4. 真正需要用户决策的（BLOCKED）

| 序 | 决策点 | 备选 |
|---|---|---|
| 1 | 选哪家券商 | 华泰 / 中泰 / QMT / PTrade / 其他 — 不同 API 不同量级工作 |
| 2 | 实盘资金量级 (决定滑点模型要不要做) | < 100w / 100w-1000w / > 1000w |
| 3 | 是不是要做多账户 | 单账户起步 vs 一上来就 multi-account |
| 4 | 仓位同步容差 (实测容忍 vs 严格对齐) | 实测容忍 (滑点) / 严格 (会触发无效调仓) |

## 5. 写代码 vs 不写代码 — 终极区分

读完本文件你应该能回答：

| 问题 | 答 |
|---|---|
| 现在还**要不要写新代码**赚钱？ | 要 — 主要是 L1-L4 (券商接入 ~1000 行) + 7 个接线/新模块 (~1075 行) |
| 最大阻塞是什么？ | 券商接入 — 没用户决策开不了工 |
| 今天能动手的不依赖任何决策的活？ | §3 列了 7 项，~1075 行 |
| "需要开发代码"清单完成度？ | 评测/辅助/数据/因子组合各层已就绪 60-80%；策略+实盘是真正的空白带 |

## 6. 维护约定

- 本文件**只列缺口**和**P0/P1 punch list**，已完成项归档到 `dev_roadmap.md` 的对应章节
- 每周更新 §1 状态栏
- §2 punch list 每完成一项划掉一项
- §3 "立刻能动手的" 工作优先级最高 — 不依赖任何决策
