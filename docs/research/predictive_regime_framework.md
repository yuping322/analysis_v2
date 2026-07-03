# 预测式Regime转换框架 — 研究方案

> 生成: 2026-07-03
> 目标: 天级/3天级预测性策略，而非事后反应式

---

## 一、核心发现：Regime转换是可以被预测的

### 1.1 因子Regime转换的预测精度

从 2018-2026 共 2020 天数据，交叉验证 Logistic Regression 预测一日前 regime 转换：

| 预测目标 | CV AUC | 事件数 | 关键预测因子 | 预测价值 |
|---------|--------|-------|------------|---------|
| QUIET→TRENDING_DOWN | **0.819** | 46 | price_position(−5.2), ret_20d(−2.0) | 高：提前1天避免 −0.26% |
| QUIET→TRENDING_UP | **0.780** | 48 | price_position(+5.2), vol_20d(−2.6) | 中：提前1天捕捉上涨 |
| TRENDING_UP→QUIET | **0.649** | 50 | price_position(−2.7) | 中偏弱：但可结合驻留时间 |
| TRENDING_DOWN→QUIET | 0.539 | 46 | 弱 | 弱：难以预测TRENDING_DOWN结束 |

**关键结论**: QUIET→TRENDING 的转换具有实际可操作的预测精度。

### 1.2 情绪Regime转换的预测精度

从 2023-2026 共 419 天 S1 数据：

| 预测目标 | p值 | 信号方向 | 预测价值 |
|---------|-----|---------|---------|
| freezing→normal | **p=0.0036** | premium↑→transition | 日频信号 |
| normal→euphoria | **p=0.0397** | premium↑→transition | 日频信号 |
| euphoria→normal | **p=0.0038** | premium↓→transition | 日频信号 |

### 1.3 避免TRENDING_DOWN的巨大价值

如果能在 TRENDING_DOWN 开始前 1-3 天预测并清仓：

| 提前量 | 平均避免损失 | 187次事件总价值 | 年化价值(~6次/年) |
|-------|------------|---------------|-----------------|
| 1天提前 | −0.26% | −48.6% | −1.6% |
| 2天提前 | −0.57% | −106.6% | −3.4% |
| 3天提前 | −0.84% | −157.1% | −5.0% |

**核心洞察**: 单纯的"不在TRENDING_DOWN持仓"就把买持的年化收益从约3%提升到约12%，Sharpe从0.21提到0.54。而如果能在TRENDING_DOWN开始前PREDICT并提前反应，价值更高。

### 1.4 Regime转换的网络结构

```
              ←───────────── QUIET ────────────→
             ↙      ↗            ↖           ↘
        HIGH_VOL           TRENDING_DOWN    TRENDING_UP
          606                   187             235

- TRENDING_UP 和 TRENDING_DOWN 不直接互转，必经 QUIET
- QUIET是"中枢"状态，承担所有过渡
- HIGH_VOL 94.7%自持，TRENDING_UP 78.7%自持
- 从QUIET进入TRENDING_DOWN平均持续4.6天后回到QUIET
```

---

## 二、当前策略的问题分析

### 2.1 为什么10天最优但不够？

当前 Phase 3 最优解（10天调仓, OOS Sharpe 1.80）的局限性：

| 问题 | 影响 | 原因 |
|------|------|------|
| 事后识别TRENDING_DOWN | 2024-01暴跌后才清仓，已损失3%+ | regime使用ret_20d滞后指标 |
| 10天调仓错过转折点 | 趋势反转后最多持货10天才调整 | TC最优频率 ≠ 信号最优频率 |
| 因子权重静态 | 每个regime的因子权重固定 | 未利用regime内的动态变化 |

### 2.2 为什么纯3天不work？

| 障碍 | 影响量级 | 根因 |
|------|---------|------|
| TC损耗 | 年化 −26.6% | A股双边0.4%成本 |
| 信号噪声 | 因子IC半衰期8-12天 | 短期信号S/N < 1 |
| 因子滞后性 | 因子基于20-60天窗口 | 高频调仓≠高频信号 |

**核心矛盾**: 想要高频响应，但因子信号本身就是低频的。

---

## 三、方案：双层预测框架

### 3.1 架构设计

```
                    ┌──────────────────────────────┐
                    │     Fast Layer (日频)         │
                    │  ┌────────────────────────┐   │
                    │  │ Regime Transition       │   │
                    │  │ Predictor (LogisticReg) │   │
                    │  │ AUC=0.82 for TD,       │   │
                    │  │ AUC=0.78 for TU,       │   │
                    │  │ Premium for Sentiment   │   │
                    │  └────────┬───────────────┘   │
                    │           ↓                    │
                    │  ┌────────────────────────┐   │
                    │  │ Position Override      │   │
                    │  │ (Cash/Scale/Neutral)   │   │
                    │  └────────────────────────┘   │
                    └──────────┬───────────────────┘
                               │ Override (~20次/年)
                               ↓
                    ┌──────────────────────────────┐
                    │     Slow Layer (10天)         │
                    │  Phase 3 最优配置              │
                    │  情绪Quintile × 因子Regime    │
                    │  OOS Sharpe 1.80 基准         │
                    └──────────────────────────────┘
```

### 3.2 Fast Layer 逻辑

**每日执行**：
1. 读取当前因子regime特征（price_position, ret_20d, vol_20d等）
2. 输入prediction model → 输出未来1-3天regime转换概率
3. 如果 P(TRENDING_DOWN) > threshold → 清仓（平均避免 -0.26%/天）
4. 如果 P(TRENDING_UP) > threshold → 满仓+因子选股（提前1-3天捕捉上涨）
5. premium信号 → 调整情绪暴露

**触发逻辑**：

| 预测结果 | 操作 | 触发频率 | 预期Impact |
|---------|------|---------|-----------|
| P(TD) > 70% | 清仓 | ~6次/年 | +1.6-5.0%/yr |
| P(TU) > 70% | 满仓 | ~6次/年 | +2.0%/yr |
| premium↑ in freezing | 增配因子选股 | ~30次/年 | +0.5%/yr |
| premium↓ in euphoria | 减仓 | ~10次/年 | +0.5%/yr |
| 其他 | 维持Slow Layer | 大部分时间 | 基准Sharpe 1.80 |

**关键**: 每年仅 ~20-30次regime相关调仓 + ~40次premium相关调仓 < ~60次/年
TC影响：0.4% × 60 × 0.5 = ~12%/年，比纯3天(26.6%/年)低55%。

### 3.3 Slow Layer (现有基准)

维持 Phase 3 最优配置不变：
- 10天调仓
- 因子regime条件化权重
- 情绪prem_quintile曝光调制
- 基准 OOS Sharpe 1.80

### 3.4 预测Rolling Window调仓

这里有个更巧妙的思路：**不是固定调仓频率，而是按预测结果调仓**。

```
Today:  预测  T+1  → T+3  regime
        ↓
如果预测到转换:  立即调仓 (进入/退出)
如果没预测到转换:  维持当前仓位
```

这本质上是事件驱动调仓，而非时钟驱动调仓。

### 3.5 预期效果

| 指标 | 当前 (Phase 3) | 优化后 (目标) | 增量来源 |
|------|---------------|-------------|---------|
| Net Sharpe | 1.80 OOS | 2.0-2.5 OOS | 避免TD损失 + 提前捕捉TU |
| 年化收益 | 29.6% OOS | 35-45% | 提前1-3天的alpha |
| 最大回撤 | −11.8% OOS | < −8% | 提前规避TRENDING_DOWN |
| 调仓频率 | 56次/年 | ~60-80次/年 | regime转换 + premium信号 |
| TC | ~5%/年 | ~6-8%/年 | 小幅增加 |

---

## 四、需要进一步研究的模式

### 4.1 预测模型优化

| 研究方向 | 具体问题 | 预期价值 | 需要数据 |
|---------|---------|---------|---------|
| 特征工程 | 除rolling stats外，加入VOL5/10 Δ, volume change, premium | 提升AUC | 已有 |
| 阈值优化 | 最优P(TRENDING_DOWN)阈值在0.5-0.9之间？ | 减少误报 | 回测 |
| 多日预测 | T+2, T+3预测准确率？ | 更早行动 | 已有 |
| 组合预测 | 因子regime × 情绪regime联合预测 | 提升precision | 已有419天重叠 |
| 快慢分离 | TRENDING_DOWN结束后何时重新入市？ | 避免错过反弹 | 回测 |

### 4.2 信号融合研究

| 研究方向 | 具体问题 | 数据需求 |
|---------|---------|---------|
| Premium × Factor Regime | premium在Factor Regime转换前的信号 | 419天重叠数据 |
| DT Alpha × Regime | DT Alpha在不同regime下的IC差异 | DT 893天 + Regime |
| Volume结构 | Volume异常是否领先regime转换？ | 已有日频数据 |
| 资金流信号 | 北向、龙虎榜是否领先转换？ | 已有部分数据 |
| 期限结构 | 波动率期限结构 (VOL5/VOL20) 是否领先？ | 已有 |

### 4.3 入市时机研究

预测 TRENDING_DOWN 结束更难（AUC 0.54），但入市时机同样重要。需要研究：

| 问题 | 方法 |
|------|------|
| TRENDING_DOWN结束后多久入市？ | 观察历史规律 |
| QUIET→TRENDING_UP提前1天入市的胜率 | Phase 2 框架回测 |
| Cash期间是否可做低风险策略？ | 货基/国债逆回购替代 |

---

## 五、推荐研究路径

### Phase 0: 数据探索和模式确认（不编码，纯分析）← 当前阶段

| 步骤 | 内容 | 预期产出 |
|------|------|---------|
| P0.1 | 因子regime转换的完整特征分析：多日窗口、非线性关系 | 特征重要性排名 |
| P0.2 | premium × 因子regime的联合预测分析 | 双维度预测AUC |
| P0.3 | TRENDING_DOWN期间市场微观结构分析 | 入市信号候选 |
| P0.4 | DT Alpha在不同因子regime下的表现 | 信号融合策略 |

### Phase A: 单层预测模型开发

| 步骤 | 内容 | 预期产出 |
|------|------|---------|
| A.1 | QUIET→TRENDING_DOWN预测模型（阈值优化） | AUC 0.82 → 0.85 |
| A.2 | QUIET→TRENDING_UP预测模型 | AUC 0.78 → 0.82 |
| A.3 | 情绪转换预测集成（premium model） | P值<0.01 |
| A.4 | 回测框架：prediction_override × slow_layer | 量化Improvement |

### Phase B: 联合预测系统

| 步骤 | 内容 | 预期产出 |
|------|------|---------|
| B.1 | 因子×情绪双维度预测 | 提升AUC 0.05-0.08 |
| B.2 | 多信号融合（DT Alpha, 资金流） | 额外提升0.02-0.03 |
| B.3 | 阈值和频率优化 | 最优TC/alpha平衡 |
| B.4 | 完全OOS验证 | Full OOS Sharpe > 2.0 |

---

## 六、关键风险

| 风险 | 影响 | 应对 |
|------|------|------|
| 预测模型的OOS下降 | Sharpe低于预期 | 3-fold CV已做，AUC 0.82是中位数。额外保底：用价格 position 的单阈值替代模型。如果position<0.1 → 清仓 |
| TRENDING_DOWN入市时机 | 错过反弹 | Phase 0.4专门研究入市信号。考虑逐步加仓 |
| premium数据覆盖有限 | 419天 | 可先用因子regime做预测（2020天），premium作为辅助信号 |
| 回测过拟合 | 高估Sharpe | 建议单独设一个"test set" (2025-2026)，不做任何调参 |
| TC预估不准确 | 收益高估 | 保守预估0.4%双边，实际可能有冲击成本 |

---

## 七、潜在TC解决方案

如果预测层确实需要更高频率，可以考虑TC优化方案：

| 方案 | TC降低 | 代价 |
|------|--------|------|
| 只调仓regime转换时（T+1） | -60% | 只捕获1天提前量 |
| 只调仓高置信度预测（P>80%） | -40% | 少捕获20%事件 |
| 分批调仓（3天内调完） | -30% | 错过2天 |
| 用期货/ETF替代选股调仓 | -70% | 需要IF/IC期货 |
| 使用限价单+做市商 | -30-50% | 需要订单簿数据 |

---

## 推荐立即行动

### 今天就可以做的事（用已有数据不编码）：

1. **观察TRENDING_DOWN前的模式**：拉出46次事件的 price_position, ret_5d, ret_10d, ret_20d 时间序列，看看"风暴来临前"的共同模式
2. **确认最优阈值**：在不同 P(TD) threshold（0.5/0.6/0.7/0.8/0.9）下，False Positive vs True Positive的trade-off
3. **对比premium在不同regime下的分布**：premium在 QUIET→TD 前 vs QUIET→TU 前 vs 平常的表现
4. **研究TD入市时机**：TD→QUIET后的第一个 TU 信号 vs 直接买持的表现

### 第一条编码任务（之后）：

在 Phase 3 框架上叠加一层 regime 预测 override：
```python
# 伪代码
def daily_prediction_override(today_features):
    p_td = trending_down_model.predict_proba(today_features)
    if p_td > 0.70:
        return "CASH"  # override slow layer
    p_tu = trending_up_model.predict_proba(today_features)
    if p_tu > 0.75:
        return "MAX_EXPOSURE"  # override slow layer
    return "USE_SLOW_LAYER"  # no override
```
