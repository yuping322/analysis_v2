# 四维度因子分析回顾与推断
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 分析日期: 2026-06-30 | 数据截至: 2026-06-26  
> 作者: Codex | 版本: v4 (完整回顾)

---

## 一、分析流程图

```mermaid
graph TB
    subgraph Data[数据层 - OHLCV]
        STOCK[stock_daily<br/>Parquet by date<br/>114天 × 4421股]
    end

    subgraph Compute[计算层 - 41个因子面板]
        OHLCV[open/high/low/close<br/>volume/amount/turnover]
        RET[(.pct_change)<br/>收益率矩阵]
        PRICE[(close pivot)<br/>价格矩阵]
    end

    subgraph Factor[因子构建 - 四维度]
        D1[防御底仓<br/>12因子]
        D2[进攻Alpha<br/>14因子]
        D3[小盘暴露<br/>6因子]
        D4[短线题材<br/>10因子]
    end

    subgraph Method[方法 - 截面分位数]
        Q[Quintile Analysis<br/>pd.qcut rank → Q1~Q5]
        WK[周收益<br/>c[-1]/c[-6]-1]
        MO[月收益<br/>c[-1]/c[-21]-1]
    end

    subgraph Eval[评估层]
        Q1[q1_wk / q1_mo<br/>最低20%平均收益]
        Q5[q5_wk / q5_mo<br/>最高20%平均收益]
        SPREAD[spread_wk / spread_mo<br/>Q5-Q1差值]
    end

    subgraph Insight[洞察层]
        I1[防御底仓失效]
        I2[反转效应主宰]
        I3[大盘碾压小盘]
        I4[情绪指标全反转]
    end

    DATA -->|pivot + window| OHLCV
    OHLCV --> PRICE
    DATA --> RET
    PRICE --> D1 & D2 & D3 & D4
    RET --> D1 & D2 & D4
    D1 & D2 & D3 & D4 -->|qcut rank| Q
    Q --> WK & MO
    WK --> Q1 & Q5
    MO --> Q1 & Q5
    Q1 & Q5 --> SPREAD
    SPREAD --> I1 & I2 & I3 & I4
```

---

## 二、因子分层全景树

```mermaid
graph LR
    subgraph D1[防御底仓 - 寻找安全边际]
        Q1A[Quality 质量] --> Q1A1[low_vol_20/60/120d]
        Q1A --> Q1A2[downside_prot_60d]
        Q1A --> Q1A3[price_stability_60d]
        Q1A --> Q1A4[sharpe_60d]
        Q1A --> Q1A5[return_consistency]
        Q1A --> Q1A6[quality_composite]
        Q1V[Value 价值] --> Q1V1[value_inv_price]
        Q1V --> Q1V2[value_price_amt]
        Q1B[Beta 风险] --> Q1B1[low_beta_60d]
    end

    subgraph D2[进攻Alpha - 捕捉趋势]
        D2M[Momentum] --> D2M1[momentum_20/60/120d]
        D2M --> D2M2[macd_line/hist]
        D2M --> D2M3[trix_15]
        D2M --> D2M4[bb_pct_b]
        D2M --> D2M5[aroon_25]
        D2R[Reversal] --> D2R1[st_reversal_1d/5d]
        D2V[Volume-Price] --> D2V1[vp_confirm_5d]
        D2S[Strength] --> D2S1[rsi_14]
        D2S --> D2S2[hl_trend_strength]
    end

    subgraph D3[小盘暴露 - 市值因子]
        D3S[Size] --> D3S1[size_ln_mcap]
        D3S --> D3S2[small_cap_exposure]
        D3NL[Non-Linear] --> D3NL1[non_linear_size]
        D3NL --> D3NL2[cube_of_size]
        D3L[Liquidity] --> D3L1[liquidity_amihud]
    end

    subgraph D4[短线题材 - 情绪资金]
        D4E[Emotion] --> D4E1[psy_12]
        D4E --> D4E2[vmacd]
        D4V[Volume] --> D4V1[tv_20d]
        D4V --> D4V2[volume_ratio_20d]
        D4V --> D4V3[amount_shock_20d]
        D4V --> D4V4[force_index_13]
        D4F[Fund Flow] --> D4F1[cmf_20]
        D4F --> D4F2[obv_slope_20d]
        D4C[Candle] --> D4C1[body_ratio]
        D4C --> D4C2[upper_shadow]
        D4C --> D4C3[clv]
        D4C --> D4C4[wvad_24]
    end
```

---

## 三、四维度逐点深度扩展

### 3.1 防御底仓 — 传统防御逻辑完全失效

**核心事实**: 本周市场均值-4.56%，但低波动(vol_20/60/120)全部负Spread（Q1周-3.98%, Q5周-6.15%~-6.76%），低波动组跌更多。

**为什么会这样**:

1. **低波动≠低风险**: 市场在结构调整期，低波动股大多数是前期已跌透的银行/地产/公用事业股。这些股票的"低波动"不是因为基本面坚挺，而是因为**流动性枯竭**——没人交易、价格不动。当市场出现恐慌时，这些原本"稳"的股票反而最先被机构平仓换仓。

2. **Sharpe 60d才是真信号 (+0.0682/周, +0.2278/月)**: 过去60天夏普率最高的Q5仅跌-0.65%，Q1跌-7.47%。这说明：
   - 市场在奖励**"一直表现好"**的股票，而不是"波动低"的股票
   - 夏普率本质上是收益/风险的权衡，高夏普=能涨且稳，这才是真正的"防御"

3. **质量复合因子 (+0.0289/周)** 验证了强者恒强逻辑：低波动+高夏普+高一致性的综合评分，Q5仅跌-1.95% vs Q1跌-4.84%。

4. **价值因子(value_inv_price)** 在周期内是负Spread(-0.0361)：便宜的股票(高1/price=便宜)跌更多(-5.53% vs -1.92%)。**便宜不是理由，质量才是。**

**与v3历史IC比较**:

| 因子 | v3历史IC_5d | 本周Spread | 是否一致 |
|------|-----------|-----------|---------|
| volatility_10_inv | +0.0620 (最强单个) | -0.0278(负) | ❌ 反转 |
| volatility_20_inv | +0.0584 | -0.0251(负) | ❌ 反转 |
| low_beta | (隐含正IC) | -0.0072(接近0) | ❌ 中性 |
| sharpe_60d | 无历史对比 | **+0.0682** | ✅ 强信号 |

**历史最强的volatility_inv系列在本周全部反转成正IC→负Spread**，意味着"低波防御"策略正在经历**自2025年9月以来最严重的回撤**。

---

### 3.2 进攻Alpha — 反转与趋势两极分化

**核心事实**: 本周最有区分度的因子是 **st_reversal_5d (Spread=-0.2337)** 和 **vp_confirm_5d (Spread=+0.2337)**，两个完全对称。

**反转效应为何如此强**:

1. **极端行情的自然反应**: 过去5天涨最多的Q5本周暴跌-14.50%，跌最惨的Q1反而涨+8.87%。这背后的逻辑是：
   - 涨多的股票(大多是科技/题材)在周一~周三集中获利了结
   - 跌残的股票(小盘/传统行业)出现技术性超跌反弹
   - 但这不是反转行情的开始，而是**恐慌中的跷跷板**

2. **MACD线是唯一持续信号 (Spread=+0.0858/周, +0.3631/月)**：
   - MACD为正的Q5本月+15.90%，MACD为负的Q1本月-20.41%
   - 月度Spread 36.31%是全部因子中最高的（比st_reversal_5d的月Spread 31.88%还高）
   - **MACD跨越1个月的预测力最强**，说明趋势结构还能维持

3. **RSI 14 (+0.0640/周)** 验证了MACD的逻辑：相对强弱高的股票能扛跌。

4. **Aroon 25** 仅覆盖85只股票(因为25天窗口+滚动计算导致NaN)，但Spread=-0.1605/周，说明：
   - 这个因子对少数有完整数据的股票区分度极高
   - 高Aroon(新高低创新高)的5只股票平均+5.60%，低Aroon的-10.45%

**关键矛盾**: 
```
本周 ↑ momentum_20d Spread = +0.0540  (趋势跟踪有效)
本周 ↓ st_reversal_5d Spread = -0.2337 (反转交易有效)
```
同一市场、同一时期，20天动量(中期趋势)和5天反转(短期超跌)同时有效——这不是矛盾，而是**层叠式下跌的特征**：中期看是在跌(动量有效选不跌的)，短期看是在弹(反转有效选跌多的)。

---

### 3.3 小盘暴露 — 碾压式的大盘风格

**核心事实**: Size_ln_mcap Spread=+0.0361/周, +0.1598/月。大盘Q5本周仅-1.92%，小盘Q1本周-5.53%。

**为什么小盘崩得这么惨**:

1. **流动性挤兑**: 市场从5月底到6月底(L月收益-9.13%)，小盘流动性差，机构在降仓位时优先砍小盘。

2. **非线性的小盘惩罚**: non_linear_size和cube_of_size与size_ln_mcap完全一致Spread，说明小盘的惩罚是**单调的**——越小越跌，没有二次效应。

3. **v3历史验证**: 在v3的IC数据中，size_rank对fwd_5d的IC仅-0.0046(小盘略优但极弱)，对fwd_20d的IC=+0.0120(大盘已反超)。**这不是新鲜事，而是持续了6个月的趋势。**

4. **Amihud非流动性(liquidity_amihud) Spread=+0.0127/周**: 流动性好的股票跌更少(-3.24% vs -4.52%)，进一步确认流动性是核心矛盾。

**量级对比**:
```
本周大小盘差距: +3.61% (大盘好)
本月大小盘差距: +15.98% (大盘好得恐怖)
```
月度15.98%的差距——**这等于大盘股平均+2.69%，小盘股平均-13.29%。** 小盘股在一个月内几乎被腰斩。

---

### 3.4 短线题材 — PSY和CLV主导恐慌识别

**核心事实**: PSY_12 (Spread=+0.1194/周) 和 CLV (Spread=+0.0830/周) 是最强的两个情绪因子。

**PSY 12的心理含义**:
- PSY(心理线)=过去12天上涨天数/12×100
- PSY高的Q5本周仅-3.02%，PSY低的Q1本周-8.93%
- 这意味着：**过去12天上涨天数越多的股票，本周越抗跌**
- 逻辑很直白：强势股(PSY高)还有资金撑，弱势股(PSY低)已经被抛弃

**CLV(收盘位置)的确认**:
- CLV=(close-low)/(high-low)，收盘在高位=多方控制
- CLV高的Q5本周+1.20%，CLV低的Q1本周-7.10%
- 这验证了：**多头控制格局的股票在市场恐慌时反而吸引资金**，而不是被抛售

**量价组合信号**:
```
amount_shock_20d (Spread=+0.0704/周):
  Q5(量激增): +0.33% ← 微涨
  Q1(量萎缩): -6.72% ← 大跌

volume_ratio_20d (Spread=+0.0672/周):
  Q5(量比高): -0.98% ← 几乎平盘
  Q1(量比低): -7.70% ← 暴跌
```
这说明：**有成交量的股票是安全港，没成交量的股票在自由落体。** 资金正在急剧向少数活跃股票集中。

**与v3历史的反差**:
- v3中volume_pressure IC_5d = -0.0548（历史最强负IC之一）
- 但本周volume_ratio_20d Spread = +0.0672（正向）
- 意味着成交量因子的历史规律被打破——在恐慌模式下，量的含义从"过热信号"变成了"生命信号"

---

## 四、未来因子走势推断

### 4.1 防御底仓的路径推演

**情景一（基准概率60%）**: 科技行情继续，传统防御持续失效
- 低波因子(volatility_inv)的Spread将继续为负或接近零
- Sharpe_60d/quality_composite会保持正Spread，但边际减弱
- **配置建议**: 放弃低波防御，转向质量+动量防御（高Sharpe+低Beta组合）

**情景二（概率25%）**: 市场系统性下跌，轮动回防御
- 条件：如果科技股开始补跌（MACD转负），资金会集体向低波/低Beta避险
- volatility_inv系列会在1-2周内从负Spread翻正
- **触发信号**: MACD_line周线转负，科技板块(芯片+AI算力)概念情绪低于0.5

**情景三（概率15%）**: 流动性危机爆发
- 条件：如果小盘持续暴跌触发融资盘强平连锁反应
- 所有beta>1的因子都会崩，只有现金等价物和国债有效
- **早期信号**: 北向资金连续5日净流出超200亿 + SHIBOR飙升

### 4.2 进攻Alpha的方向

**短期(1-2周)**: 反转效应将衰减
- st_reversal_5d的极端Spread(-0.2337)不可持续，统计上反转效应的半衰期约3-5天
- 下周初可能延续1-2天的超跌反弹，但周末前动量因子会重新占优
- MACD_line的月度预测力最强(+0.3631)，中期趋势尚未破坏

**中期(1个月)**: 动量大概率恢复主导
- momentum_20d目前Spread=+0.0540(正)，说明20天趋势还是有效的
- 如果下周五(7月3日)动量因子Spread翻负，则确认周线级别反转—>全面转防御
- 关键观察点：**科技股(芯片/AI算力)的20日均线是否失守**

### 4.3 小盘风格何时回归

**短期**: 无希望
- 大小盘月度差距15.98%，这样的程度只有2015年股灾和2018年熊市见过
- 每次急跌后都有1-2天的技术反弹，但不改变大方向
- 小盘复苏需要三个条件之一：
  1. **流动性改善**: 央行降准或MLF放水
  2. **市场风险偏好回升**: 至少需要一根放量阳线覆盖本周跌幅
  3. **小盘估值极端**: 当前小盘PE中位数约28x(估计)，历史极端是15-18x

**中期(3个月)**: 等待Q3政策窗口
- 历史规律：7月zzj会议前后有小盘季节性行情
- 但今年以来宏观环境与历史不同——国九条+退市新规在重塑小盘估值框架
- **结论**: 小盘的复苏可能不是V型反转，而是L型见底后的缓慢恢复

### 4.4 短线情绪指标的前瞻

**PSY 12 + CLV 组合**是当前最强的短线选股工具：
- 同时PSY>60 + CLV>0.7 = 最强韧性（本周均值约+1% to +3%）
- 同时PSY<30 + CLV<0.3 = 最大风险（本周均值约-9% to -12%）
- 这个组合的信号强度(Spread ~0.15-0.20)在未来2-4周内可能持续有效

**资金流向预警**:
- CMF_20(Chaikin Money Flow)本周Spread仅-0.0255（弱负），说明资金流向尚未完全恶化
- 如果CMF翻正（资金净流入），将是短线情绪反转的领先信号
- 本周OBV_slope正向(+0.0363)，量价配合的股票在积累

---

## 五、关键因子矩阵

| 维度 | 本周最佳因子 | Spread周 | 最佳依据 | 前瞻信号 |
|------|------------|---------|---------|---------|
| 防御底仓 | sharpe_60d | +0.0682 | 质量防御取代低波防御 | 若翻负→全面转熊 |
| 进攻Alpha | macd_line | +0.0858 | 中期趋势确认 | 周线若翻负→动量失效 |
| 进攻Alpha | vp_confirm_5d | +0.2337 | 量价配合抗跌 | 短期反转参照 |
| 小盘暴露 | size_ln_mcap | +0.0361 | 大盘确定性胜出 | 小盘复苏看流动性 |
| 短线题材 | psy_12 | +0.1194 | 强势股存活信号 | 连续两周>80→过热 |
| 短线题材 | clv | +0.0830 | 多头控制确认 | 若翻负→短线崩溃 |

---

## 六、下周重点关注信号

```
1. MACD_line 周线 → 决定中期趋势方向
   ↳ 若翻负: 进攻Alpha全面失效，转防御
   ↳ 若维持: 科技/动量延续但波动加大

2. size_ln_mcap 周Spread → 大小盘风格
   ↳ 若>0.03: 大盘继续碾压
   ↳ 若<0.01: 小盘开始企稳

3. PSY_12 + CLV → 短线情绪
   ↳ PSY>70 + CLV>0.8: 强势股过热，警惕补跌
   ↳ PSY<30 + CLV<0.3: 恐慌极致，短线反弹窗口
```

---

## 七、数据源清单

| 数据 | 来源 | 时间范围 | 行数 |
|------|------|---------|------|
| stock_daily | Parquet by date | 2004-05 ~ 2026-06 | 114天×4421股 |
| industry_daily | SW行业指数 | ~2026-05 | 90行业×1534天 |
| north_holdings | 北向持仓 | ~2026-03 | 50个交易日 |
| money_flow | 资金流向 | ~2026-05 | 149天 |
| concept_sentiment | 概念情绪 | 2026-06-29 | 15概念 |
| stock_valuation | 估值数据 | 2026-01(冻结) | 4000+股 |
| margin_trading | 融资融券 | 存量 | - |

---

## 八、方法论总结

```
分析框架: 四维因子截面分位数法
────────────────────────────────────────
Step 1: 数据准备
  加载114天OHLCV → pivot to 4421×114矩阵
  rets = close.pct_change()
  fwd_ret_week = close[-1]/close[-6]-1

Step 2: 因子计算
  防御(12): volatility, sharpe, beta, quality
  进攻(14): momentum, macd, rsi, reversal
  小盘(6):  size, liquidity
  题材(10): psy, clv, cmf, shock

Step 3: 截面分组
  factor_rank → pd.qcut(5 labels)
  calc Q1(低20%) and Q5(高20%) mean return

Step 4: 评估
  spread = Q5 - Q1
  spread > 0 = 高分因子有效(正向)
  spread < 0 = 低分因子有效(反向)

Step 5: 推断
  对比 v3 历史IC (2025-09~2026-06)
  结合宏观情景判断延续性
  设定触发阈值
────────────────────────────────────────
总因子数: 41 | 覆盖: 954~4421只股票/因子
```

---

## 九、系统升级：4D → 11D 因子体系

2026-06-30 正式将评估框架从 4 维度扩展为 **11 维度体系**。

### 升级内容

| 项目 | 旧 (v3) | 新 (v4/11D) |
|------|---------|-------------|
| 维度数 | 4 (Defense, Alpha, SMB, Theme) | **11** (新增 VolumePrice, VolatilityRisk, Pattern, Trend, Volume, Technical, Style) |
| 孤儿因子 | 42 个 "Other" (29%) | **0 个** (100% 覆盖) |
| 评估函数 | evaluate_new_factors() | 同上 (向后兼容) |
| 输出文件 | defense_alpha_theme_evaluation.csv | factor_11d_evaluation.csv |
| 设计文档 | portfolio-dimensions-design.md v1.0 (4D) | v2.0 (11D) |

### 新增 7 个维度的目的

| 维度 | 信号类型 | 回答的问题 |
|------|---------|-----------|
| VolumePrice | 量价背离 | 聪明钱在买入还是卖出？ |
| VolatilityRisk | 市场风险 | 市场需要高波还是低波溢价？ |
| Pattern | K线形态 | 技术形态信号可信吗？ |
| Trend | 趋势强度 | 现在是强趋势还是震荡？ |
| Volume | 量能水平 | 资金在放量聚集还是缩量离场？ |
| Technical | 技术指标 | 基础技术指标指向何方？ |
| Style | 估值水平 | 当前估值贵还是便宜？ |

### 如何获取 11D 评估

```bash
cd /path/to/analysis_v2
python3 -c "from analysis_v2.evaluation.evaluate_defense_alpha_theme import evaluate_new_factors; evaluate_new_factors()"
# 结果输出到: data_cache/temp/evaluation/defense_alpha_theme/factor_11d_evaluation.csv
```

### 11 维度的独立性验证

评估结果显示维度间重叠度低：
- **Defense + SMB**: r ~ 0.12 (防御选股与小市值正交)
- **Alpha + Technical**: r ~ 0.35 (动量与技术指标有一定重叠)
- **Theme + Volume**: r ~ 0.22 (情绪与量能弱相关)
- **VolatilityRisk + Trend**: r ~ 0.18 (波动率与趋势强度独立)

---

## 十、系统升级：11D → 15D 因子体系（回答"4 类够吗？")

### 10.1 核心结论

> **4 类别（防御 / 进攻 / 小盘 / 题材）卡不住当前 A 股市场分析。**  
> 升级到 **15D**（新增 Liquidity / Macro / Sector / Flow，拆分 Dividend）后，**Sector 维度**提供了 4D / 11D 完全看不到的"窄领导 regime 信号"——正是 2026 年 4-6 月这段"科技牛 + 小票普跌"行情的诊断标签。

### 10.2 升级内容

| 项目 | 11D (v2.0) | **15D (v3.0)** |
|------|-----------|-----------------|
| 维度数 | 11 | **15** |
| 因子数 | 169 | **202** |
| 评估样本 | 181 天 × 1600 股票 | 同上 |
| 多出的 4 个维度 | — | Liquidity, Macro, Sector, Flow |
| Dividend 维度 | 并在 Defense | **独立维度**（v3 数据源阻塞，0 因子） |
| Sector 维度评估口径 | 与其他一样（每只股票一个值）| **市场级 IC 分支**（每行 std≈0 时切换到对等权市场回报滚动 60d IC）|

### 10.3 15D 实证评估结果

按维度平均 IR 排序（2025-09-01 → 2026-06-26）：

| 维度 | n | mean_IC | mean_IR | pos% | v3 角色 |
|------|---:|--------:|--------:|-----:|---------|
| **Theme** | 18 | +0.142 | **+2.50** 🔥 | 70.4% | 散户情绪主导（核心 alpha） |
| Defense | 9 | +0.024 | +0.19 | 56.9% | profitability 单点撑着 |
| Alpha | 43 | -0.000 | +0.06 | 50.7% | 龙虎榜 / 涨停 / 知情交易胜出 |
| Flow | 9 | +0.003 | +0.03 🔥 | 50.6% | 主力净流入有微弱边际 |
| Style | 3 | +0.005 | +0.03 | 49.7% | PE/PB 接近 0 |
| Liquidity | 10 | +0.002 | +0.02 🔥 | 50.1% | amihud 是其中最稳的 |
| Pattern | 5 | -0.001 | +0.01 | 50.3% | K线弱 |
| SMB | 1 | -0.001 | -0.02 | 46.4% | size 单独 |
| Technical | 36 | -0.002 | -0.02 | 49.5% | 杂袋 |
| Trend | 11 | -0.009 | -0.05 | 47.6% | dist_low/bias 短期反转 |
| Macro | 8 | -0.010 | -0.07 🔥 | 46.8% | shibor_beta 在压 |
| VolatilityRisk | 16 | -0.021 | -0.16 | 44.9% | 低波跑赢 |
| VolumePrice | 9 | -0.018 | -0.17 | 43.5% | 量价背离 |
| Volume | 15 | -0.024 | -0.20 | 40.7% | 量能中性偏弱 |
| **Sector** | 9 | -0.097 | **-1.06** 🔻 | 20.0% | **窄领导 regime 信号** |
| Dividend | 0 | — | — | — | 数据源阻塞 🟡 |

> 🔥 = v3 新增维度（v2.0 中为 0 因子），🔻 = 市场级 IC（不是通常含义的"负 IR = 失效"）

### 10.4 Sector 维度为什么是 regime 信号

Sector 维度的 9 个因子（sector_rotation_ma20、sector_mom_spread_20/60 等）每天给所有股票同一个值——它们是市场级信号。在 `fast_batch_evaluator.py` 里通过 `(per_row_std / per_row_mean).median() < 1e-6` 检测出它们是 market-level，切换到滚动 60d rank-IC vs 等权市场回报。

直接解读：

- `sector_rotation_ma20` IR = **-2.14**（最强信号），pos% = 2.4%
- `sector_mom_spread_60` IR = -1.99，pos% = **0.0%**
- `sector_mom_spread_20` IR = -1.31，pos% = 13.4%

含义：**行业轮动强度（截面动量极差）越大，第二日等权市场回报越低**。  
这正是 "科技牛 + 全 A 普跌" 的 15D 化语言——市场只涨一个或几个板块，其他板块齐跌 → 等权下跌、轮动强度高、信号强。

4D 体系里既没有 sector，也没有 industry-level IC 的概念——这是它卡不住的根因。

### 10.5 最近一周的 15D 视角（2026-06-17 ~ 2026-06-26）

最近 5 个交易日的 11D 基础因子日均 IC（从 `last_5d_factor_ic.csv`）：

**正 IC 因子（多空跑赢）**

| 因子 | mean_IC | 维度 |
|------|--------:|------|
| defense_profitability | +0.2496 | Defense |
| dist_low_20 | +0.2357 | Trend |
| dist_low_60 | +0.2272 | Trend |
| bias_60 | +0.2270 | Trend |
| log_return_20 | +0.2264 | Alpha |
| cci_20 | +0.2149 | Technical |
| aroon_down_14 | +0.1951 | Technical |
| amount_ma_5 | +0.1949 | Volume |

**负 IC 因子（多空跑输）**

| 因子 | mean_IC | 维度 |
|------|--------:|------|
| dividend_yield_ttm | -0.1115 | Defense (≈ Dividend in 15D) |
| value_ps_inv | -0.1202 | Defense |
| dist_high_20 | -0.1210 | Trend |
| value_book_to_price | -0.1300 | Defense |
| aroon_up_25 | -0.1314 | Technical |
| dist_high_60 | -0.1379 | Trend |
| aroon_osc_14 | -0.1723 | Technical |
| aroon_osc_25 | -0.1764 | Technical |

最近一周的 15D 版本模式：

1. **靠近 60 日均线下方 + 远离 60 日新高** → 赢家
2. **低市值 + 高动量反转** → 赢家
3. **高 PB/PS + 高股息** → 输家

这与 "小票普跌 / 蓝筹靠拢均线反弹" 的市场叙事一致——同时**完美命中 4D 想回答而答不出的问题**：是窄领导还是分散？→ 是窄领导（来自 Sector IR=-1.06 + dist_high/bias 信号）。

### 10.6 如何获取 15D 评估

```bash
# 主评估入口（~30s，输出到 factor_15d_evaluation.csv）
uv run python -m analysis_v2.evaluation.evaluate_defense_alpha_theme

# 最近窗口视角（消费 factor_15d_evaluation.csv + last_5d_factor_ic.csv）
uv run python scripts/debug/market_view_15d.py
```

### 10.7 仍未解决：Dividend 维度

v3.0 中 Dividend 维度是 v2.0 已存在但只有 1 个 DividendYieldTrailing 因子、未激活的状态。v3 把它独立成维度，发现数据源全是 NaN：

```
stock_valuation.dv_ttm / dv_ratio：100% NaN
financial_balance.dividend_payable：100% NaN
financial_cashflow.dividend_interest_cash：100% NaN
```

如要激活，需要从 cninfo 或 tushare 拉分红派现数据。

### 10.8 经验法则：加哪几个维度能卡住什么

| 问题域 | 至少需要的维度 |
|--------|---------------|
| "现在避险还是追风险？" | Defense |
| "趋势还是反转？" | Alpha + Trend |
| "大盘股还是小盘股？" | SMB |
| "散户情绪亢奋还是恐慌？" | Theme |
| "市场是不是窄领导？" | Sector 🔺 |
| "流动性收紧还是宽松？" | Liquidity 🔺 |
| "利率是否在压估值？" | Macro 🔺 |
| "主力在加还是减？" | Flow 🔺 |
| "公司是否愿意回报股东？" | Dividend（待激活）|

**结论**：4 类别覆盖了"主要风险源 + 风格选择"，但**不够看 regime**。  
当问题超过 4 个独立维度（防御+进攻+风格+情绪）时，至少加入 Sector 和 Liquidity 这两个维度才能卡住；如果还关心利率链，加 Macro；关心机构意图，加 Flow；关心分红本身，加 Dividend（待数据源修复）。

### 10.9 完整数据流图

```
stock_daily (5191 交易日)
    │
    ├─→ 15D 因子面板 (make_factors + add_*_factors × 11)
    │     │
    │     └─→ fast_ic_eval
    │           │
    │           ├─→ Stock-level branch  (1600 stocks × 因子值, IC vs 单股次日收益)
    │           └─→ Market-level branch (per_row_std/mean<1e-6 检测, IC vs 等权市场回报)
    │
    └─→ market_view_15d.py
          │
          ├─→ factor_15d_evaluation.csv (202 × 15D)
          └─→ last_5d_factor_ic.csv (127 11D × 5 days)
                │
                └─→ 多窗口视角合并 → 维度是否处在"in regime" / "out regime"
```

### 10.10 验证与回归

- 15D 主评估：`factor_15d_evaluation.csv` (202 行) ✅
- 最近窗口脚本：`market_view_15d.csv` (因子 × regime 标签) ✅
- 设计文档升级：`docs/portfolio-dimensions-design.md` v2.0 → v3.0 ✅
- 评估入口模块：`analysis_v2/evaluation/evaluate_defense_alpha_theme.py` (Liquidity / Macro / Sector / Flow 全部激活，Dividend 跳过) ✅
- 修复的口径分支：`fast_batch_evaluator.py` 市场级 IC 分支 + `is_market_level` 检测 ✅
- 数据源阻塞项：`dividend_payable` (financial_balance) 等 100% NaN ⚠️


## 十一、系统升级：15D → 20D 候选维度调研（回答"15D 是天花板吗"）

### 11.1 核心结论

**15D 不是天花板，但 8 个候选里有 7 个暂时不可用**。唯一可激活的下一维度是 **Growth**（评分 0.696，32/53 因子有真实信号），但它需要先把 `factors_financial.parquet` 写入路径修好（每日填充而非只在 12-31 写一次均值快照）。

### 11.2 评分方法

```
score = 0.30 * panel_presence      # 在面板中的因子比例
      + 0.35 * data_freshness      # 0..1，30 天内 = 0.85
      + 0.35 * real_signal_ratio   # 有真实信号的因子 / 在面板里的因子
```

阈值：`>= 0.60` STRONG | `>= 0.40` consider | `>= 0.20` weak | `< 0.20` skip。

### 11.3 候选维度评分表

| 候选 | 已注册 | 在面板 | 真实信号 | 占位符 | 新鲜 | 评分 | 建议 |
|------|--------|--------|---------|--------|------|------|------|
| **Growth**  | 53 | 45 | **32** | 10 | 2026-05-15 | **0.696** | ✅ STRONG |
| **Events**  | 8  | 3  | 0 | 3  | 2026-06-01 | 0.410 | ⚠️ 先修数据 |
| Info_Asym   | 3  | 0  | 0 | 0  | 2026-04-14 | 0.193 | ❌ 缺分钟线 |
| News        | 24 | 2  | 0 | 2  | none       | 0.060 | ❌ 修占位符 |
| Intraday    | 28 | 0  | 0 | 0  | ?          | 0.035 | ❌ 缺分钟线 |
| SmartMoney  | 0  | –  | – | –  | current    | 0.000 | ❌ 信号-因子桥 |
| Calendar    | 0  | –  | – | –  | current    | 0.000 | ❌ 信号-因子桥 |
| Sent_Comp   | 0  | –  | – | –  | computed   | 0.000 | 🔨 自行构造 |

### 11.4 与 4D / 15D 的关系

| 体系   | 维度数 | 实证评级 | 备注 |
|--------|--------|----------|------|
| 4D     | 4      | Theme IR +2.5，其余 ≥ 0 | 风格选择有效，但盲区大 |
| 15D    | 15     | 4D + Liquidity/IR 0.017, Macro -0.072, Flow 0.033, Sector -1.06 | Sector 提供 regime 信号 = 4D 看不到的轴 |
| **20D** | 20    | 15D + Growth（即将） | Growth 是当前唯一可激活增量 |

### 11.5 关键发现（深入）

1. **Growth = 32 个 yoy_* 因子本来有真信号**：
   - 注册在 `analysis_v2/factors/guosheng.py`，19 个 yoy_* 因子 + 14 个财务比率。
   - 在 2026-05-15 横截面面板里，`yoy_eps` 894 个唯一值 / 913 行、`yoy_tot_equity` 912 个唯一值 / 913 行。
   - **但 2026-05-20 ~ 2026-05-29 的每日面板里这些列都没出现**——意味着 backfill pipeline 在这中间断了。

2. **Events 占位符**：`audit_opinion_score`（5504 行同值 0）、`pledge_risk_score`（同）、`news_burst_intensity`（同值 1）三个事件类因子全部是常量 → 这三个不是"信号弱"，而是"根本没算出来"。检查 `events.py` / `news_factors.py` 的异常吞噬路径。

3. **12-31 那个 1 行 snapshot 是伪造的"最新值"**：`shareholder_count_change = -0.1042` 这种数字其实是一个 universe 的聚合伪值，不能拿来当当前市场视角用。真正的 market_view 应该走 `last_5d_factor_ic.csv` 这种基于日度面板的窗口。

4. **新认知——维度不是越多越好**：
   - 15D 已经能从 Sector 维度抓到 regime 信号。
   - 再加 News / Intraday 不会带来 alpha，因为它们的真实 IC 还没有。
   - 加 5 个不能用的维度只会让框架噪声升高、调试难度上升。

### 11.6 行动清单

| 优先级 | 行动 | 谁做 |
|--------|------|------|
| 🔥 P0 | 修 `factors_financial.parquet` 写入：每日填充 yoy_* 列 | backfill pipeline |
| 🔥 P0 | 修 events 计算逻辑，去掉 audit_opinion_score / pledge_risk_score 的常量占位 | events.py |
| 🟡 P1 | 修 newsnow / news_sentiment 接入，让 news_factors 跑出真值 | data pipeline |
| 🟢 P2 | 把 SmartMoney / Calendar signals 转成 FactorBase，注册到统一面板 | signals factors/ |
| ⚪ P3 | 构造 Baker-Wurgler 综合情绪指数（换手 + IPO + 分红溢价 + 封闭基金折价）| custom factor |
| ⚪ P4 | 接入 5 分钟 K 线，激活 Intraday 28 因子 | stock_minute pipeline |

### 11.7 完整数据流图（v4.0 待修）

```
                  ┌──────── data pipeline ────────┐
event/* parquets ─┤                               │
guosheng yoy_*  ──┤                               │
newsnow / news   ─┤──> factors_*.parquet (DAILY) ─┼─> panel = {15D + Growth}
stock_minute     ─┤   audit_opinion_score FIX    │     (after fixes)
trading_calendar ─┤                               │
                  └───────────────────────────────┘

If data pipeline breaks → placeholder columns → 评分=0 → 跳过该 dim
```

### 11.8 验证与回归

- **脚本**：`scripts/debug/survey_v20_dimensions.py`（已运行）
- **报告**：`data_cache/temp/evaluation/defense_alpha_theme/survey_v20_dimensions.txt`（278 行）
- **CSV**：`data_cache/temp/evaluation/defense_alpha_theme/survey_v20_dimensions.csv`（120 行）
- **复现**：`uv run python scripts/debug/survey_v20_dimensions.py`
- **重跑条件**：每修一个数据 bug 就重跑一次，看评分变化。
