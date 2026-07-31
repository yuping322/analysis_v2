# 开发路线图 — 以"策略赚钱"为终极目标反推

> 维护人: 量化研究框架维护者
> 最近更新: 2026-07-30
> 状态: 长期看板，每完成一项就更新本文件状态

## 0. 终极目标

**用稳定盈利的量化策略在实盘持续赚取 alpha**。

要做到这件事，每一层都不能掉链子:

```
                  赚钱 (ultimate goal: live PnL > 0, 持续 12+ 个月)
                    ^
        策略上线 -- 真实交易 -- 风控告警 -- 归因复盘            (实盘层)
                    ^
        多策略组合 -- 资金分配 -- 上线/下线决策                  (策略层)
                    ^
        因子组合 (fusion) -- 动态权重 -- 拥挤度感知             (组合层)
                    ^
        好因子 (alpha 库 / 清洗 / 表达引擎)                     (因子层)
                    ^
        好数据 (全 / 准 / 稳 / 新鲜)                            (数据层)
                    ^
        +----------------------------------------+
        | 横切: 评测 (data / factor / strategy)  |
        +----------------------------------------+
                    ^
        辅助: 报告 / 可视化 / 监控 / PnL 归因 / 告警通道
```

任何不能直接提升某一层可信度的代码都不该写。

## 1. 数据层 (data/)

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| D1 | 新增数据源 adapter | P2 | data/<name>_adapter.py + data/__init__.py::_init_and_register | 持续 |
| D2 | 新增表到已有 adapter | P2 | adapter 内 TABLES[<table>] + data fetch --type 试通 | 持续 |
| D3 | 新增字段到已有表 | P2 | TABLES[<table>].schema + data/field_aliases.py + data field plan | 持续 |
| D4 | schema 漂移修复 CI 化 | P3 | 现成 data audit --fix，挂 CI | TODO |
| D5 | 字段契约体检 CI 化 | P3 | 现成 data field audit，挂 CI | TODO |
| D6 | 事件表持续扩展（现 12 张） | P2 | data/event_live.py::supported_tables | 持续 |

## 2. 因子层 (factors/)

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| F1 | 新增 alpha 因子 | P1 | factors/<name>.py + factors/__init__.py 注册 + factor eval | 持续 |
| F2 | 因子去重 CI 门禁 | P2 | 现成 evaluation/dedup，挂 pre-merge | TODO |
| F3 | 因子正交化工具（组合前必跑） | P2 | 新建 factors/orthogonalize.py | TODO |
| (F3 已完成: factors/orthogonalize.py + CLI analysis-v2 factor orthogonalize + 13 个单测通过，2026-07-30) |
| F4 | 因子 regime 标签 | P2 | dim/ 13 维 Alpha 已有，需自动 tag | TODO |
| F5 | 因子表达引擎新算子 | P3 | factors/expression/operators.py 扩展 | 持续 |

## 3. 策略层 (strategies/)

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| S1 | 新增策略 | P1 | strategies/<name>.py + strategies/registry.py::register() 1 行 | 持续 |
| S2 | 现金分配器按策略接入 | P1 | 现成 strategies/risk/cash_allocator.py，需接入各策略 | TODO |
| S3 | 最小持仓数约束 | P2 | 现成 strategies/risk/min_holdings.py，需接入 | TODO |
| S4 | 真实环境适配（涨跌停 / 停牌 / 滑点） | P2 | backtesting/execution.py 部分，需全面回归 | TODO |
| S5 | 策略上线/下线决策（OOS 部署门） | P2 | 现成 strategies/risk/oos_deploy_gate.py + strategy_certificate.py | TODO |

## 4. 因子组合层 (fusion/)

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| C1 | IC 加权 | P1 | fusion/ | DONE |
| C2 | IR 加权 | P1 | fusion/ | DONE |
| C3 | 风险平价 | P2 | fusion/ | DONE |
| C4 | ML 组合（LightGBM / XGBoost） | P1 | mine/ + ml/ | DONE |
| C5 | 动态权重按 regime 切换 | P2 | strategies/regime/ 有框架，需接到 fusion | TODO |
| C6 | 拥挤度感知权重 | P2 | scoring/crowding/ 有，需接入组合 | TODO |

## 5. 横切 — 评测层

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| E1 | 因子 IC / IR / FDR | P0 | evaluation/ | DONE |
| E2 | 数据多源交叉验证 | P0 | data qa validate / compare | DONE |
| E3 | 因子清单 + PIT 抽样 | P1 | data manifest --pit-sample N | DONE |
| E4 | 因子去重 / 相关性 | P1 | evaluation/dedup | DONE |
| E5 | 策略 walk-forward | P1 | backtesting/walk_forward*.py | DONE |
| E6 | 策略 OOS 认证 | P1 | strategies/risk/strategy_certificate.py | DONE |
| E7 | Regime 适应性统一评估（牛/熊/震荡） | P2 | 不存在，需新建 | TODO |
| E8 | 真实 vs 简化回测差距分析 | P2 | 不存在，需新建 | TODO |
| E9 | 三层链路健康度定位 | P2 | 不存在，需新建 | TODO |

## 6. 实盘层 (live_trading/) — 最缺

整个目录不存在，从 0 到能下单。

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| L1 | 券商 API client（华泰 / 中泰 / QMT / PTrade） | P0 | 新建 live_trading/broker/<broker>_client.py | TODO |
| L2 | 下单 / 撤单 / 持仓查询 | P0 | 新建 live_trading/orders.py | TODO |
| L3 | 仓位同步（模拟 -> 真实） | P0 | 新建 live_trading/position_sync.py | TODO |
| L4 | 实时风控告警 | P0 | 新建 live_trading/risk_alert.py | TODO |
| L5 | 每日 PnL 自动归因 | P1 | attribution/reporting.py 有，需挂 cron | TODO |
| L6 | 多账户管理 | P3 | 新建 live_trading/multi_account.py | TODO |

## 7. 辅助层 (reports / viz / monitoring / alerts)

| # | 任务 | 优先级 | 代码位置 | 状态 |
|---|---|---|---|---|
| A1 | 报告域接通 CLI | P1 | cli_commands/report_commands.py 未注册到 _DOMAIN_SPECS | TODO |
| (A1 已完成: 1 行 _DOMAIN_SPECS 接线 + 9 个单测锁住，2026-07-30) |
| A2 | 告警通道（微信 / 钉钉 / 邮件 / webhook） | P1 | 新建 notify/ | DONE 2026-07-30 |
| (A2 完成明细: notify/ 5 module 已存在 + 新增 cli_commands/notify.py (send / test 子命令) + _DOMAIN_SPECS 注册 + tests/notify/test_notify.py 17 测试 + ruff 干净 + CLI `analysis-v2 notify --help` 验证通过) |
| A3 | 可视化图表 | P2 | visualization/charts + plotly_charts.py | DONE |
| A4 | Markdown / HTML 报告 | P2 | visualization/markdown_report + html_report | DONE |
| A5 | 后台任务监控 | P2 | pipeline status/logs/list/cancel/wait | DONE |
| A6 | 归因框架 | P2 | attribution/ | DONE |

## 8. P0 — 立即该写代码的（按依赖顺序）

| 序 | 任务 | 代码位置 | 为什么 P0 |
|---|---|---|---|
| 1 | 券商 client + 下单 | 新建 live_trading/broker/ + orders.py | 没它所有 paper 都不兑现 |
| 2 | 仓位同步 + 风控告警 | 新建 live_trading/position_sync + risk_alert.py | 没它风险不可控 |
| 3 | 报告域接通 CLI | 修 cli_commands/report_commands.py 注册 | 现有 report 域不可达 |
| 3a | 报告域接通 CLI | 修 cli_commands/report_commands.py 注册 | 现有 report 域不可达 | DONE 2026-07-30 |
| 4 | 因子正交化工具 | 新建 factors/orthogonalize.py | 组合前必跑 |
| 4a | 因子正交化工具 | 新建 factors/orthogonalize.py | 组合前必跑 | DONE 2026-07-30 |
| 5 | 三层链路健康度定位 | 新建 evaluation/link_health.py | 出问题不知道在哪层 |

## 9. 使用约定

- 每周更新状态列 (TODO -> IN_PROGRESS -> DONE / BLOCKED)
- 每个新 dev task 加一行，不删历史
- P0 任务必须有独立 issue 跟进
- 完成任务后: ruff check . + mypy analysis_v2/ 全过才算 DONE

## 附录 A — 已退役 / 不可达（避免踩坑）

- ❌ research ga-explore*（GA 挖掘已退役，ADR-0006）
- ❌ analysis-v2 research report（域未注册）
- ❌ pipeline_cli.py 的 run/status/logs/list/cancel/wait（未注册）
