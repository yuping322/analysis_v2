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
└───────────────────────────────────────────┬──────────────────────┘
                                            │
┌───────────────────────────────────────────▼──────────────────────┐
│                    Layer 1: Factor Layer                         │
│                                                                  │
│  vpt_windowed_20 — FactorRegistry 注册的横截面因子               │
│  etf_vol_trnd_score — ETF 轮动用得分数（前计算或实时）           │
│                                                                  │
│  Code: analysis_v2/factors/vpt_windowed.py                       │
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

### 1. 因子层: `analysis_v2/factors/vpt_windowed.py`

多窗口 VPT 因子，已通过 `@FactorRegistry.register` 注册：

| 因子名 | 别名 | 窗口 |
|--------|------|:----:|
| `vpt_windowed_10` | VPT10 | 10d |
| `vpt_windowed_15` | VPT15 | 15d |
| **`vpt_windowed_20`** | **VPT20** | **20d ← 最优** |
| `vpt_windowed_25` | VPT25 | 25d |
| `vpt_windowed_60` | VPT60 | 60d |

使用方式：
```python
from analysis_v2.core import FactorCache
cache = FactorCache()
vpt20 = cache.get("vpt_windowed_20", "2026-01-01", "2026-07-01")
```

### 2. 策略定义: `analysis_v2/strategies/etf_rotation.py`

三个策略已注册：

| 策略名 | 说明 | OOS Sharpe |
|--------|------|:----------:|
| `ETFRotation_Beta` | 纯 ETF 轮动（无个股） | 1.14 |
| **`ETFRotation_BetaAlpha`** | **全量 Beta+Alpha** | **1.82** |
| `ETFRotation_AlphaOnly` | 个股 VPT20 独立 | 1.50-1.70 |

### 3. CLI 命令: `analysis_v2/cli_commands/etf.py`

```
analysis-v2 etf score    — 查看今日 ETF 轮动排名（Top-3 推荐）
analysis-v2 etf run      — 执行完整的 Beta+Alpha 选股（待完善）
analysis-v2 etf backtest — 快速回测（委托给 backtest run）
```

---

## 四、还需做的工作

### P0 — 策略执行引擎（关键路径）

当前的 `etf run` 是桩函数。需要将 v13 的 `run_beta_alpha()` 逻辑迁移到平台：
- **VPT20 因子计算** → 已注册，`FactorCache.get("vpt_windowed_20")`
- **ETF vol+trnd 得分** → 需注册为因子 `etf_vol_trnd_score`
- **ETF2IND 映射表** → 需存入平台配置
- **HS300 PIT 过滤** → 已有 `hs300_by_date` 数据
- **回测引擎** → `analysis-v2 backtest run --strategy ETFRotation_BetaAlpha` 需支持 ETF 特殊逻辑

**迁移方案**：

```
Step 1: 注册 etf_vol_trnd_score 因子到 FactorRegistry
        → 使用 FactorCache 的常规因子计算 pipeline

Step 2: 在 backtest.py 中实现 ETFRotation_BetaAlpha 的回测逻辑
        → 需要支持两层策略（ETF 层选 etf_vol_trnd_score，个股层选 vpt_windowed_20）

Step 3: 验证回测结果与 v19 研究脚本一致
        → 使用 v19 的 result_wstamp.json 作为基准

Step 4: 完善 analysis-v2 etf run
        → 每日信号输出（ETF 排名 + 个股推荐）
```

### P1 — 因子 Pipeline 计算

- 将 `vpt_windowed_20` 加入 `factor_batch` 的默认计算列表
- 配置缓存策略（VPT20 不需要每日重算，每周刷新即可）
- 注册 `etf_vol_trnd_score` 因子（当前 CLI score 子命令中硬编码）

### P1 — 生产环境准备

- `.env` 配置：ETF 池选择（核心 27 只 vs 扩展池）
- 日志：写入 `logs/etf_rotation/` 目录
- 输出：按 `output/etf_rotation/` 格式输出每日选股推荐

### P2 — 单元测试

- `test_vpt_windowed.py`: VPT20 计算正确性
- `test_etf_rotation_strategy.py`: ETF2IND 映射、PIT 过滤
- `test_etf_cli.py`: CLI 命令可用性

### P3 — 监控 & 报告

- 每日自动运行 `analysis-v2 etf run`（cron job）
- 生成日报（ETF 轮动排名 + 个股推荐）
- 与现有 `report_commands.py` 集成

---

## 五、与现有策略的差异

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

---

## 六、回测引擎集成路线图

```
Phase 1 (1-2天): 
  ✅ 注册 VPT20 因子 → 已完成
  ✅ 注册 ETF 策略 → 已完成
  ✅ CLI 骨架 → 已完成
  ☐ 注册 etf_vol_trnd_score 因子
  ☐ backtest.py 支持两层策略
  
Phase 2 (2-3天):
  ☐ factor_batch 加入 VPT20
  ☐ 验证回测结果与 v19 一致
  ☐ 完善 etf run 输出

Phase 3 (按需):
  ☐ 单元测试
  ☐ 日报集成
  ☐ 监控
```

---

## 七、风险 & 限制

1. **HS300 PIT 数据的实时性** — 当前使用中证指数快照，有延迟（~1周）
2. **ETF 池有限** — 27 只核心 ETF，新 ETF（如科创板）需要手动加入
3. **月度调仓** — 在大幅波动市中可能不够快；周度调仓测试未通过 v5
4. **无交易成本模型** — 当前使用固定 0.1% 成本，实际需考虑冲击成本
5. **VPT20 在极端行情中的行为** — 2022 Q2 (Fold 4) 仍亏损 -20.7%

**缓解措施**：
- 使用 `FactorCache` 的标准数据流，PIT 数据每日自动同步
- ETF 池通过配置管理，无需改代码
- 可增加动态调仓（市场波动率大时周调仓）
- 使用 `analysis-v2 backtest run` 时启用成本模型
- VPT20 亏损期与 HS300 同步，系统性风险无法分散
