# Gate 3 结论：可成交性极限，信号无法落地

**日期**: 2026-07-29
**项目**: 可转债 Alpha 研究 (Convertible Bond Alpha)

## Gate 3 判定：FAIL ❌

**tradable Sharpe 0.5 勉强为正，但仅 7 券可交易（需≥10）、单券集中度 14.3% 超 5% 上限、冲击成本 157bp 消灭所有薄利 alpha。**

---

## 实证结果

| 指标 | 值 | 目标 | 判定 |
|---|---|---|---|
| tradable Sharpe (net) | 0.50 | > 0 | ✅ 勉强 |
| tradable 净超额年化 | 7.5% | — | 偏高耗 |
| HHI | 0.1429 | ≤ 0.15 | ✅ 勉强 |
| 单券持仓上限 | 14.3% | < 5% | ❌ 违规 |
| tradable_decay_bp | 157.1 bp | — | 极差 |
| n_tradable | 7 | ≥ 10 | ❌ 不够 |
| liq_filtered_bonds | 329 | — | 几乎全被剔除 |

## 流动性门槛后的惨况

流动性过滤参数：`amount_20d >= 5000万`（执行方案 Phase 3 设计值）。

- 339 只现存券中，329 只日成交额低于 5000 万 → 剔除
- 仅 7 只通过过滤（典型：110073.SH 等大盘转债）
- 这 7 券的 HHI 仅为 0.1429（勉强通过 ≤0.15），但单券占比 14.3% 意味着**几乎等于等权买 7 只大盘转债**

## 冲击成本量化

| 层级 | 成本 |
|---|---|
| 佣金 | 1 bp（转债万一佣金，无最低 5 元限制） |
| 滑点 | 10 bp |
| 印花税 | 0 bp（转债无印花税） |
| **冲击成本** | **157 bp** |
| **tradable_decay** | **157 bp** |

157bp 冲击成本意味着：若原始策略毛 Sharpe = 0.8（ideal），扣 157bp 后净 Sharpe ≈ 0.5（已发生）。若原始 Sharpe 更低（如双低的 -1.41），扣成本后更差。

## cb_liquidity 数据缺口

`analysis_v2/factors/cb_factors.py::cb_liquidity` 因 `cb_daily` 缺少 amount/volume 字段，至今无法计算。Phase 3 的流动性过滤是**从 tushare cb_daily 的 turnover 字段派生**，而非从 FactorCache 读取。

Tushare `cb_daily` 确实含 `turnover` 字段（已跑通 phase_0_ingest 的日线数据），但：
1. turnover 不等于 amount（需乘 100/当前价格换算）
2. 早期 partition 可能缺失 turnover

## 结论

即使假设 Kill 1 和 Kill 2 都在假设上通过，可成交性条件也**从未被满足**：
- tradable Sharpe > 0 仅在 7 券极端集中下勉强为 0.5
- HHI = 0.1429 算通过阈值，但单券 14.3% > 5% 上限
- 冲击成本 157bp 消灭任何微薄利润

**信号是纸面信号，无法在市场上落地成交。**

**路线关闭。**

---

*真实 run 数字：data_range = 2020-01-01 ~ 2026-06-30, liq_filtered_rows = 329, n_tradable = 7, impact_cost = 157.1 bp*
