# ETF 轮动 + Beta+Alpha 策略平台沉淀方案

> 版本: 2026-07-07
> 基于: research/etf_to_stock_beta_alpha/ v13-v19 研究成果
> 最终配置:纯 VPT(20d) Alpha + vol+trnd Beta → OOS Sharpe 1.82

---

## 一、沉淀评估：值得吗？

### 策略绩效

| 指标 | 值 | 与现有策略对比 |
|:---|---:|:---|
| OOS Sharpe | **1.82** | 现有生产策略 Sharpe 0.5-1.3 |
| 年化收益 | 42.79% | 远超生产策略（15-30%） |
| 最大回撤 | -18.03% | 生产策略 MaxDD 20-45% |
| 信息比 | 1.38 | 有统计显著超额 |
| 月度胜率 | ~65% | 稳定 |

### 因子特性

| 特性 | VPT20 | 现有因子 |
|:---|---:|:---|
| 与现有因子的相关性 | 低 (与动量相关~0.3) | 现有因子多高度相关 |
| 数据依赖 | close + volume (基础数据) | 同级别 |
| 计算复杂度 | O(N×T) 窗口滚动 | 同级别 |
| 经济含义清晰 | 是（资金流支持的价格动量） | — |
| 鲁棒性 | 已通过 12-fold walkforward | — |

**结论：值得沉淀。** VPT20 与现有因子低相关，Sharpe 为现有策略的 1.5-3 倍，且经济含义清晰。

---

## 二、沉淀架构

```
┌──────────────────────────────────────────────────────────────────┐
│                        Layer 3: CLI                              │
│  analysis-v2 etf {run,score,backtest}                           │
│  analysis-v2 backtest run --strategy ETFRotation_BetaAlpha       │
│  analysis-v2 eval run --factor vpt_windowed_20                  │
└───────────────────────────────────────────┬──────────────────────┘
                                            │
┌───────────────────────────────────────────▼──────────────────────┐
│                    Layer 2: Strategy Engine                      │
│                                                                  │
│  1. Beta Composite (ETF vol+trnd score)                          │
│  2. ETF → Industry Bridge (ETF2IND mapping)                      │
│  3. Alpha Selection (VPT20 rank, HS300 PIT filter)               │
│  4. Position Sizing (equal-weight, monthly rebalance)            │
│                                                                  │
│  Code: analysis_v2/strategies/etf_rotation.py                    │
│        analysis_v2/cli_commands/etf.py                            │
│        analysis_v2/backtesting/etf_backtest.py                    │
└───────────────────────────────────────────┬──────────────────────┘
                                            │
┌───────────────────────────────────────────▼──────────────────────┐
│                    Layer 1: Factor Layer                         │
│                                                                  │
│  vpt_windowed_20 — FactorRegistry 注册（可从 FactorCache 读取）  │
│  etf_vol_trnd_score — FactorRegistry 注册                        │
│                                                                  │
│  Code: analysis_v2/factors/vpt_windowed.py                       │
│        analysis_v2/factors/etf_beta_score.py                     │
└───────────────────────────────────────────┬──────────────────────┘
                                            │
┌───────────────────────────────────────────▼──────────────────────┐
│                    Layer 0: Data Layer                           │
│                                                                  │
│  ETF 行情: data_cache/market_data/daily/etf_hist/                │
│  个股行情: data_cache/market_data/daily/stock_daily/             │
│  HS300 PIT: data_cache/market_data/snapshot/index_components/    │
│  行业分类: data_cache/market_data/meta/industry/                 │
└──────────────────────────────────────────────────────────────────┘
```

---

## 三、已创建的文件

### 1. 因子层

**`analysis_v2/factors/vpt_windowed.py`** — 多窗口 VPT 因子，已通过 `@FactorRegistry.register` 注册：

| 因子名 | 别名 | 窗口 |
|--------|------|:----:|
| `vpt_windowed_10` | VPT10 | 10d |
| `vpt_windowed_15` | VPT15 | 15d |
| **`vpt_windowed_20`** | **VPT20 / VPT_20 / vpt20** | **20d ← 最优** |
| `vpt_windowed_25` | VPT25 | 25d |
| `vpt_windowed_60` | VPT60 | 60d |

**`analysis_v2/factors/etf_beta_score.py`** — ETF Beta 复合得分因子：

| 因子名 | 说明 |
|--------|------|
| `etf_vol_trnd_score` | vol(50%) + trend-R²(50%) 复合得分 |
| `etf_vol_rank` | 波动率排名（越低越好） |
| `etf_trend_r2` | 趋势 R² 排名 |

### 2. 回测引擎

**`analysis_v2/backtesting/etf_backtest.py`** — v19 最终策略回测实现：

| 函数 | 说明 |
|------|------|
| `run_beta_only()` | 纯 ETF 轮动回测 |
| `run_beta_alpha()` | 全量 Beta+Alpha 两层回测 |
| `run_alpha_only()` | 纯个股 VPT20 回测 |

### 3. 策略定义

**`analysis_v2/strategies/etf_rotation.py`** — 三个策略已注册：

| 策略名 | 说明 | OOS Sharpe |
|--------|------|:----------:|
| `ETFRotation_Beta` | 纯 ETF 轮动（无个股） | 1.14 |
| **`ETFRotation_BetaAlpha`** | **全量 Beta+Alpha** | **1.82** |
| `ETFRotation_AlphaOnly` | 个股 VPT20 独立 | 1.50-1.70 |

### 4. CLI 命令

**`analysis_v2/cli_commands/etf.py`** — ETF 轮动 CLI：

| 子命令 | 说明 |
|--------|------|
| `analysis-v2 etf score` | 查看今日 ETF 轮动排名 |
| `analysis-v2 etf run` | 执行完整的 Beta+Alpha 选股 |
| `analysis-v2 etf backtest` | 跑策略回测（支持 beta/beta_alpha/alpha_only） |

### 5. 单元测试

| 测试文件 | 用例数 |
|----------|:------:|
| `tests/test_vpt_windowed.py` | 13 |
| `tests/test_etf_beta_score.py` | 10 |
| `tests/test_etf_rotation_strategy.py` | 6 |
| **总计** | **29** |

---

## 四、Phase 2 完成内容

```
Phase 2 (2026-07-07 完成):
  ✅ 回测引擎 `analysis_v2/backtesting/etf_backtest.py`
     — 实现 v19 最终配置：Beta (vol+trnd) + Alpha (VPT20) + ETF2IND 桥接
  ✅ CLI `analysis-v2 etf backtest` 子命令
     — 支持 --mode {beta,beta_alpha,alpha_only} 三种模式
     — 输出标准化报告（result.json + nav.parquet + report.md）
  ✅ VPT20 + etf_vol_trnd_score 加入 FactorRegistry 惰性加载
     — 通过 `FactorCache.get("vpt_windowed_20")` 可直接读取
     — factor_batch 通过 --categories momentum 自动发现 VPT20
  ✅ 单元测试 29 例全通过
  ✅ CLI 命令验证通过（score/backtest/help）
```

### 使用示例

```bash
# ETF 得分排名（3s）
analysis-v2 etf score

# 每日选股推荐（5s）
analysis-v2 etf run --date 2026-07-03

# 回测验证（30-60s）
analysis-v2 etf backtest --start 2020-01-01 --end 2026-06-30 --mode beta_alpha
analysis-v2 etf backtest --mode beta           # 纯ETF轮动
analysis-v2 etf backtest --mode alpha_only      # 纯个股VPT20
```

---

## 五、Phase 3 — 剩余工作（按需）

### P1 — 日报 & 监控（有需求时做）

- [ ] 每日自动运行 `analysis-v2 etf run`（cron job）
- [ ] 输出到 `data_cache/temp/etf/` 日报
- [ ] 与现有 `report_commands.py` 集成

### P2 — 因子 Pipeline 计算（按需做）

- VPT20 已在 `FactorRegistry` 中，`factor_batch --categories momentum` 会自动发现
- ETF beta score 同样在 `FactorRegistry` 中
- 如需定期重算，加 crontab: `analysis-v2 factor factor-batch --categories momentum --symbols <stock_symbols>`

### P3 — 生产化

- [ ] ETF 池通过配置管理（目前硬编码在 `etf.py`）
- [ ] 日志写入 `logs/etf_rotation/`
- [ ] 监控回测 drift（需要定期与 v19 结果对比）

---

## 六、与现有策略的差异

| 方面 | ETF 轮动策略 | 现有生产策略 |
|:---|---:|:---|
| 选股范围 | HS300 成分股（~300） | 全市场（~5000） |
| 策略类型 | 两层（ETF→个股） | 单层（直接选股） |
| 因子类型 | VPT20（资金流动量） | corr/val/xa 等 |
| 调仓频率 | 月度 | 5d/10d/20d |
| 仓位方式 | 等权 | 等权/得分加权 |
| 基准 | HS300 | 中证全指 |

**协同价值**：
- VPT20 与现有 corr/val 因子相关性低，可作为组合中的分散化补充
- Beta+Alpha 架构可独立使用（无需修改现有策略引擎）
- ETF->行业桥接可复用用于其他行业信号

---

## 七、风险 & 限制

1. **HS300 PIT 数据的实时性** — 当前使用中证指数快照，有延迟（~1周）
2. **ETF 池有限** — 27 只核心 ETF，新 ETF（如科创板）需要手动加入
3. **月度调仓** — 在大幅波动市中可能不够快；周度调仓测试未通过
4. **无交易成本模型** — 当前使用固定 0.1% 成本，实际需考虑冲击成本
5. **VPT20 在极端行情中的行为** — 2022 Q2 (Fold 4) 仍亏损 -20.7%

**缓解措施**：
- 使用 `FactorCache` 的标准数据流，PIT 数据每日自动同步
- ETF 池通过配置管理，无需改代码
- 可增加动态调仓（市场波动率大时周调仓）
- VPT20 亏损期与 HS300 同步，系统性风险无法分散
