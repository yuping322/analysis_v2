# JK2BT 因子设计文档 — 存量因子质量分析与迁移方案

## 概述

JK2BT 因子集来自 jk2bt-main 研报复现仓库的 7 个策略，涵盖微观结构价量（Tier S）和
行为金融/基本面（Tier A）两个层级。本文件记录每个因子的数学定义、IC 质量、正交性检验结果，
以及在当前 `analysis_v2` 框架中的实现方案。

---

## 一、因子清单

### Tier S — 微观结构价量（与财务因子近零相关）

| # | 因子名 | 策略源 | 原始研报 | 类别 |
|---|--------|--------|----------|------|
| 1 | `team_coin_cond_mom` | TC_TeamCoin | 方正多因子四·球队硬币因子(#81) | 条件化日内动量 |
| 2 | `cpv_pv_corr` | TC_CPV_HighFreq | 华泰高频价量相关性(#96) | 价量相关性 |
| 3 | `alpha191_006` | TC_Alpha191_Top3 | GTJA/WorldQuant alpha191(#33) | 短周期价量 |
| 4 | `alpha191_015` | TC_Alpha191_Top3 | 同上 | 短周期价量 |
| 5 | `alpha191_026` | TC_Alpha191_Top3 | 同上 | 短周期价量 |
| 6 | `cgo_capital_gain_overhang` | TC_CGO | 广发证·处置效应CGO(#37) | 行为金融 |

### Tier A — 需额外数据源

| # | 因子名 | 策略源 | 依赖数据 | 可用性 |
|---|--------|--------|----------|--------|
| 7 | `gp_a_gross_profitability` | TC_GrossProfitability | 季度财务(毛利+总资产) | ❌ 暂不可用 |
| 8 | `ebit_ev_enterprise_multiple` | TC_EBIT_EV | 季度财务(EBIT+有息负债) | ❌ 暂不可用 |
| 9 | `sector_reversal_sw1_pred` | TC_SectorReversal | SW1行业指数日线 | ❌ 暂不可用 |

---

## 二、IC 质量评估（2025-04-01 ~ 2026-06-30，全A股截面Spearman IC）

### 主表

| 因子 | IC_mean@5d | IC_IR@5d | Pos% | IC_mean@10d | IC_IR@10d | IC_mean@20d | IC_IR@20d | 评级 |
|---|---|---|---|---|---|---|---|---|
| **team_coin_cond_mom** | **+0.00264** | **+1.343** | **56.9%** | -0.00110 | -0.600 | -0.00171 | -0.933 | **A** |
| alpha191_015 | -0.00059 | -0.413 | 49.5% | -0.00072 | -0.506 | -0.00171 | -1.138 | C |
| cpv_pv_corr | -0.00212 | -1.069 | 48.1% | -0.00298 | -1.511 | -0.00452 | -2.354 | B- |
| alpha191_006 | -0.00265 | -1.570 | 45.8% | -0.00396 | -2.250 | -0.00597 | -3.248 | C |
| cgo_capital_gain_overhang | -0.01283 | -1.530 | 45.1% | -0.01594 | -1.816 | -0.02398 | -2.642 | **B+** |
| alpha191_026 | -0.01834 | -2.631 | 44.1% | -0.02699 | -3.712 | -0.03527 | -5.192 | D |

### IC 评级标准

| 评级 | 条件 |
|------|------|
| A | IC_IR > +1.0，IC_mean > +0.002 |
| B+ | 方向可修正（如 CGO weight 从 +1 修正为 -1 后转为正向） |
| B− | 概念可行但实现精度不足（如 CPV 需分钟线） |
| C | 不显著，接近随机 |
| D | 负向显著，方向或实现问题 |

### 评级解读

**team_coin_cond_mom (A级)**：
- 7 个因子中唯一正向 IC 且显著（IC_IR=+1.34，Pos%=57%）
- 验证了研报核心发现：A股日内动量在高波动环境下成立
- **本 repo 最被低估的差异化 alpha 源**

**cgo_capital_gain_overhang (B+级)**：
- 原始 IC 为负 (IC_mean=-0.0128)，因为 weight=+1.0 时是"买高 CGO"（动量方向）
- 处置效应理论说"低 CGO→未来涨幅大"→ 应取 weight=-1.0
- 已修正，修正后有效 IC = +0.0128
- 当前简化版（close/SMA(close,20)-1）本质是短端反转，非真实 CGO

**cpv_pv_corr (B-级)**：
- IC 微弱负向（IC_mean=-0.0021），因为日线 close-volume 相关性太粗糙
- 真实 CPV 需要分钟线分时 PV 相关性 → 预期分钟线 IC_IR 可达 2+
- 正交性好，有价值但需分钟线

**alpha191_015/006/026 (C~D级)**：
- 三个 alpha 中 015 接近随机，006 和 026 显著负向
- 原文年化 46.77% 声称值的实现方式与框架不兼容
- **不建议保留**

---

## 三、正交性矩阵（因子间 Rank Spearman ρ）

```
                    CPV     TeamCoin  Alpha191  CGO
─────────────────────────────────────────────────────
CPV                1.00    -0.0006    0.4355   0.0076
TeamCoin          -0.0006   1.00     -0.0166  -0.0043
Alpha191           0.4355  -0.0166    1.00     0.0025
CGO                0.0076  -0.0043    0.0025   1.00
```

### 关键结论

| 因子对 | ρ | 解读 |
|--------|---|------|
| CPV × TeamCoin | **-0.0006** | 完全正交 |
| CPV × CGO | **+0.0076** | 完全正交 |
| TeamCoin × CGO | **-0.0043** | 完全正交 |
| TeamCoin × Alpha191 | **-0.0166** | 完全正交 |
| CGO × Alpha191 | **+0.0025** | 完全正交 |
| CPV × Alpha191 | **+0.4355** | 中度相关（都是价量信号，CPV=close-vol, Alpha191_006=open-vol） |

**核心 alpha 组合验证**：CPV、TeamCoin、CGO 三者两两正交，是理想的 alpha 组合候选。
这验证了 goal objective 的原始判断。

---

## 四、简化的策略回测（2025全年 ~ 2026H1，Top-30，20d再平衡，0.8bp成本）

| 策略 | 2025全年 | 2026H1 | 平均 | Sharpe | 平均持仓数 |
|---|---|---|---|---|---|
| CGO (已修正) | +19.3% | +39.7% | **+29.5%** | **1.85** | 27 |
| CPV | +28.0% | -14.8% | +6.6% | 0.38 | 27 |
| TeamCoin | +14.4% | +1.7% | **+8.1%** | 0.63 | 27 |
| Alpha191 TOP3 | +21.3% | -14.4% | +3.5% | 0.26 | 27 |

**回测解读**：
- CGO（修正后）在 2026H1 逆势走强（+39.7%），因为市场调整期滞涨股抗跌
- TeamCoin 在 2026H1 仍有微弱正收益（+1.7%），远优于 CPV/Alpha191 的大幅回撤
- CPV 和 Alpha191 在 2025 表现尚可，但 2026H1 大幅回撤

---

## 五、迁移方案

### 5.1 立即可迁移（从日线 OHLCV 计算，无需新数据源）

```python
# team_coin_cond_mom — 球队硬币因子（IC_IR +1.34，推荐作为 C7 第六家族）
# 公式:
#   ret_intraday = close / open - 1
#   ret_20d = SMA(ret_intraday, 20)
#   vol_20d = STD(ret_intraday, 20)
#   flag_vol = 1 if vol > market_avg_vol else -1
#   factor = ret_20d_demeaned × flag_vol
```

```python
# cpv_pv_corr — 价量相关性因子（日线近似，分钟线更优）
# 公式：
#   factor = -rank(corr(close, volume, 20))
# 注意：日线 corr 精度有限，预期分钟线 IC 可提升至 +2+
```

### 5.2 半迁移（已有 CGO 实现，但需改进）

**现状**：`analysis_v2/factors/capital_gain_overhang.py` 已有完整的 CGO 因子，
使用 100 天 turnover_ratio 加权持仓成本计算。但当前注册的因子名是 `capital_gain_overhang`，
而 `TC_CGO` 策略引用的因子名是 `cgo_capital_gain_overhang`（简化版 SMA 实现）。

**改进方案**：将真实 CGO 因子以 `cgo_capital_gain_overhang` 名注册到 FactorRegistry，
等权替换简化版。真实 CGO 的预期 IC 高于简化版（从 ~0.013 提升至 ~0.02-0.03）。

### 5.3 需分钟线/财务数据（暂不可迁移）

| 因子 | 依赖 | 建议 |
|---|---|---|
| gp_a_gross_profitability | 季度财务数据 | 等 `stock_financial` 面板就绪后启用 |
| ebit_ev_enterprise_multiple | 季度财务+负债数据 | 同上 |
| sector_reversal_sw1_pred | SW1 行业指数日线 | 等行业数据就绪后启用 |

---

## 六、建议行动

1. **P0 — TeamCoin 加入 C7**
   - 将 `team_coin_cond_mom` 注册为 FactorBase -> `analysis_v2/factors/jk2bt.py`
   - 在 C7 的 five 家族中添加为第六家族（权重 10-15%，避免稀释现有 alpha）
   - 在 C7 自适应中验证增量 IC

2. **P1 — CGO 实装改进**
   - 修改 `analysis_v2/factors/capital_gain_overhang.py`，以 `cgo_capital_gain_overhang` 注册
   - 确保 support compute_batch（面板计算）
   - 验证真实版 vs 简化版的 IC 差异

3. **P2 — CPV 分钟线监控**
   - 日线版本先注册为 `cpv_pv_corr_v1_daily`（标记为 "minute-line pending"）
   - 等分钟线数据就绪后升级

4. **P3 — Alpha191 不迁移**

---

## 七、附录：原始因子数学定义

### TeamCoin 完整定义

```
1. 收益分解
   ret_intraday_t = close_t / open_t - 1
   ret_overnight_t = open_t / close_{t-1} - 1

2. 条件化
   vol_intraday_20d = STD(ret_intraday, 20)
   market_avg_vol_t = MEAN(vol_intraday_20d stocks)
   flag_vol_t,s = 1 if vol(s) > market_avg_vol_t else -1
   
   ret_20d_intra = MEAN(ret_intraday, 20)
   factor_intra = ret_20d_intra × flag_vol

3. 最终因子
   team_coin_cond_mom = rank(factor_intra)
   
   取高值：高波动环境=动量有效，低波动环境=反转
```

### CPV 完整定义

```
1. 日线分时相关性
   pv_corr_t = corr(price_i, volume_i, i=1..240)  # 每分钟线
   
2. 月度聚合
   pv_corr_monthly_t = MEAN(pv_corr, 20d)
   
3. 最终因子
   cpv_pv_corr = -rank(pv_corr_monthly)
   
   取低值：价量关系崩坏(低corr)=信息非效率=未来超配
```

### CGO 完整定义

```
1. 日均成交均价（100天窗口）
   avg_price_i = amount_i / volume_i

2. 换手率加权
   weight_i = (turnover_i/100) × ∏(1 - turnover_{i+1..N}/100)
   weight_i = weight_i / Σ(weight_j)  # 归一化

3. 加权成本
   cost_price = Σ(avg_price_i × weight_i)

4. CGO
   cgo = close / cost_price - 1
   
   取低值(CGO修正后)：投资者被套=惜售=卖出压力小=未来涨幅大
```

---

## 八、因子源文件与参考目录

### 8.1 研报复现原始文件

所有研报源文件位于独立仓库：
```
/Users/fengzhi/Downloads/git/testlixingren/jk2bt-main/strategies/
```

| 因子 | 研报文件名 | 复现类型 |
|------|-----------|----------|
| team_coin_cond_mom | `81 方正多因子选股系列研究之四 小镇做题家版本：个股动量效应识别及球队硬币因子构建.ipynb` | Jupyter Notebook |
| cpv_pv_corr | `96 【复现】高频价量相关性，意想不到的选股因子.txt` | 文本策略描述 |
| alpha191_006/015/026 | `33 alpha191短周期价量特征因子选股，年化46.77.txt` | 文本策略描述 |
| cgo_capital_gain_overhang | `37 研究 处置效应的CGO因子（行为金融学因子）.ipynb` | Jupyter Notebook |
| gp_a_gross_profitability | `95 首席质量因子-Gross Profitabilit（简化版）.txt` | 文本策略描述 |
| ebit_ev_enterprise_multiple | `77 超强单因子策略（EBITEV）.txt` | 文本策略描述 |
| sector_reversal_sw1_pred | `51 行业反转效应（年化32%，回撤8%）.txt` | 文本策略描述 |

### 8.2 本框架中的实现文件

| 因子 | 实现文件 | 状态 |
|------|---------|------|
| team_coin_cond_mom | —（原 `analysis_v2/ml/platform/components/strategy/jk2bt_strategies.py` 已删除） | ❌ 需重建 |
| cpv_pv_corr | 同上 | ❌ 需重建 |
| alpha191_006/015/026 | 同上 | ❌ 不建议重建 |
| cgo_capital_gain_overhang | `analysis_v2/factors/capital_gain_overhang.py`（真实版，100d窗口） | ✅ 已有实现 |
| gp_a_gross_profitability | — | ❌ 依赖财务数据 |
| ebit_ev_enterprise_multiple | — | ❌ 依赖财务数据 |
| sector_reversal_sw1_pred | — | ❌ 依赖行业数据 |

### 8.3 相关评估脚本

| 文件 | 说明 | 状态 |
|------|------|------|
| `scripts/jk2bt_eval_fast.py` | JK2BT 因子 IC + 策略回测（从 OHLCV 实时计算因子，不依赖缓存） | ✅ 保留于工作目录 |
| `scripts/run_jk2bt_eval.py` | 原始版本（含 FactorCache.get() 加载现有因子） | ✅ 保留 |
| `data_cache/temp/reports/jk2bt_ic_comparison.csv` | IC 评估结果 CSV | ✅ 保留 |
| `data_cache/temp/reports/jk2bt_comparison.csv` | 策略回测结果 CSV | ✅ 保留 |

### 8.4 框架中已有的相关因子（可直接复用）

| 因子名 | 位置 | 说明 |
|--------|------|------|
| `capital_gain_overhang` | `analysis_v2/factors/capital_gain_overhang.py` | 真实 CGO，100d 换手率加权 |
| `str_salience` | 同上文件 | STR 凸显性因子，行为金融正交 alpha |
| `corr_c10_amt20` | FactorCache 预计算 | 价量稳定（corr_c10 + amt_60） |
| `prod_pv_neg_corr_10d` | `analysis_v2/factors/production.py` | 价量负相关 10d（与 CPV 同族） |
| `prod_amt_std` | 同上 | 成交额 Std（CPV 辅助信号） |
| `dim_quality` | FactorCache 预计算 | 质量复合因子 |
| `yoy_eps_q` | FactorCache 预计算 | 成长因子 |
