# 4 维度因子评估 v3 总结

> 生成: 2026-07-01
> 输入: `output/temp/evaluation/four_dimensions/comprehensive_eval_v3.csv`
> 评估: **279 因子 × 4 维度 × 707–5512 股票 × 64–191 个交易日**
> 评估窗口: 2025-09-01 → 2026-06-30 (196 个交易日)

---

## 一、整体结果

| 维度 | 因子数 | 有 IC5d | 覆盖 | Top 因子 | Top IC5d | Top IR5d |
|------|------:|------:|-----:|----------|----------:|----------:|
| 1_防御底仓 | 54 | 51 | 94% | kurtosis_120 | -0.0631 | -0.32 |
| 2_进攻Alpha | 112 | 103 | 92% | roc_10 | -0.0650 | -0.34 |
| 3_小盘暴露 | 16 | 15 | 94% | mcap | +0.0121 | +0.14 |
| 4_短线题材 | 97 | 96 | 99% | net_flow_10d | -0.0548 | -0.43 |
| **合计** | **279** | **265** | **95%** | — | — | — |

### Regime 说明

窗口处于 2026-04-01 起的"科技牛 + 小票普跌"regime。IC 方向**大面积反向**：

| 维度 | 正 IC | 负 IC |
|------|------:|------:|
| 1_防御底仓 | 12 | 39 |
| 2_进攻Alpha | 21 | 82 |
| 3_小盘暴露 | 6 | 9 |
| 4_短线题材 | 22 | 74 |

这意味着：① 反向 IC 在该 regime 下仍能产生 alpha，② v3 没有 IC 反转的判定逻辑，需要结合 score 综合排序。

---

## 二、Top 因子（按 |IR5d| 排序）

### 1. 防御底仓

| 因子 | IC5d | IR5d | 含义 |
|------|-----:|-----:|------|
| **volatility_10_inv** | +0.062 | **+0.32** | 低波（10d 反向）|
| volatility_10 | -0.062 | -0.32 | 10d 波动率 |
| kurtosis_60 | -0.045 | -0.30 | 60d 收益峰度 |
| kurtosis_120 | -0.063 | -0.30 | 120d 收益峰度 |
| volatility_20_inv | +0.058 | +0.29 | 低波 20d |

**结论**：低波动 / 低偏度 / 负峰度有 alpha，与"小票下跌→大盘低波股跑赢"一致。

### 2. 进攻 Alpha

| 因子 | IC5d | IR5d | 含义 |
|------|-----:|-----:|------|
| **vpt** | -0.064 | **-0.53** | 量价趋势 (OBV × 收益) |
| large_trade_flow | -0.037 | -0.52 | 大单资金流 |
| resid_mom_10d | -0.055 | -0.35 | 去行业/规模残差动量 |
| cum_ret_10d | -0.060 | -0.34 | 10d 累计收益 |
| roc_10 | -0.065 | -0.34 | ROC 10d |
| mom_rank_10d | -0.055 | -0.35 | 10d 动量排名 |
| price_10d | -0.055 | -0.35 | 10d 动量 |
| ema_5_20_ratio | -0.059 | -0.32 | EMA5/EMA20 |
| trix_5 | -0.059 | -0.33 | 三重 EMA |
| macd | -0.053 | -0.32 | MACD |

**结论**：10d 动量 + 量价趋势最稳定。roc_10 IC5d 绝对值最大（-0.065），vpt IR5d 最强（-0.53）。

### 3. 小盘暴露

| 因子 | IC5d | IR5d | 含义 |
|------|-----:|-----:|------|
| **mcap / mcap_rank** | +0.012 | **+0.14** | 规模（正向=大盘跑赢）|
| inv_mcap | -0.012 | -0.14 | 1/规模 |
| circ_mcap | +0.011 | +0.14 | 流通市值 |
| size | +0.012 | +0.14 | ln 市值 |
| small_lowvol | -0.024 | -0.11 | 小盘低波 |

**结论**：大盘跑赢小盘，IC 弱（+0.012）但稳定 IR=0.14。SMB 维度本身就该是低 alpha 暴露。

### 4. 短线题材

| 因子 | IC5d | IR5d | 含义 |
|------|-----:|-----:|------|
| **tvstd_12** | -0.048 | **-0.79** ★ | 12d 成交额波动 |
| turnover_vol | -0.043 | -0.67 | 换手 × 成交额 |
| tvstd_20 | -0.043 | -0.67 | 20d 成交额波动 |
| limit_up_5d_streak | -0.045 | -0.48 | 5d 连板计数 |
| volume_pressure | -0.055 | -0.43 | 量压 |
| net_flow_10d | -0.055 | -0.43 | 10d 主力净流 |

**结论**：tvstd_12 是 v3 中 **IR5d 最强因子（-0.79）**——低成交额波动的股票有正 alpha，与"小票被抛弃 → 量能稳的大票跑赢"一致。

---

## 三、数据缺失（NaN IC5d = 14 个）

| 维度 | NaN 因子 | 原因 |
|------|----------|------|
| 1_防御底仓 | max_dd_120, cvar_95_20, guotiao_qual_val | 回撤/条件 VaR 实现报错，guotiao 合成分子为空 |
| 2_进攻Alpha | north_hold_change, north_momentum_5d, north_price_confirm | north_holdings 仅有 3 个日期（2026-03-31 之前）|
| 2_进攻Alpha | industry_mom_20d/60d, industry_mom_accel_20d/60d | industry_daily 滞后 50d |
| 2_进攻Alpha | pct_52w_high, pct_52w_low | 滚动 252d 窗口不足 |
| 3_小盘暴露 | guotiao_small_value | 合成分子缺失 |
| 4_短线题材 | concept_heat | concept_daily 缺失 |

**关键阻塞**：
- north_holdings（数据源 Tushare）: 需补 2025-12-01 → 2026-06-30 的 7 个季报快照
- industry_daily（数据源 AKShare）: 需补 2026-05-08 → 2026-06-26 的行业行情
- concept_daily（数据源 AKShare）: 需补完整板块日线

---

## 四、4 维框架未覆盖的因子（v3 缺口）

| 维度 | 缺失因子 | 优先级 | 原因 |
|------|----------|:------:|------|
| 1_防御底仓 | `defense_composite_score` | **P0** | 4 维合成，组合构建所需 |
| 1_防御底仓 | quality_* 28 因子 (DSRI/GMI/SGAI/ACCA) | **P0** | fina_indicator 缺失 |
| 1_防御底仓 | dividend_stability_3y, dividend_growth_3y | P1 | dv_ttm 一致性 / 增长率 |
| 2_进攻Alpha | `industry_l1_mom_20d/60d`（L1 31 个）| **P0** | dtype 不匹配导致 v5 构建失败 |
| 2_进攻Alpha | sector_vol_20 | P1 | 行业波动率 |
| 2_进攻Alpha | institutional_holding_chg | P1 | 机构持仓变化 |
| 2_进攻Alpha | insider_trade_signal | P1 | 内部人交易 |
| 2_进攻Alpha | PIN / VPIN 跨日 | P2 | vpt 已近似替代 |
| 4_短线题材 | `limit_consecutive_persistence` | **P0** | 连板持续性（v5 实现有 bug）|
| 4_短线题材 | `concept_mom_20d` | **P0** | 题材板块动量（缺 concept_daily）|
| 4_短线题材 | `baker_wurgler_index` 综合情绪 | P1 | v4 已实现但 v3 缺 |
| 4_短线题材 | limit_seal_ratio | P1 | 涨停封单率 |

---

## 五、v3 → v4/v5 演进

| 版本 | 因子数 | 主要改进 |
|------|------:|----------|
| v3 | 279 | 4 维基础评估 |
| v4 | 120 | 精简 + 加 baker_wurgler_index、industry_mom 等 |
| v5 | 124 | 修复 dtype、补 defense_composite_score、concept_mom、limit_consecutive_persistence |

v3 的 **tvstd_12（IR=-0.79）** 和 **vpt（IR=-0.53）** 是当前数据集中最稳定的两个 alpha 因子，应优先进入下一轮回测验证。
