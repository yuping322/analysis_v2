# 04_reinforcement — 强化学习因子

**大白话**：给每只股票配一个"小学生"，让他不断试错——涨了买入、跌了卖出，看怎么玩赚得最多。时间长了他就知道每只股票在什么情况下该买、该卖、该空仓。
- rl_q_weight_momentum：这个"小学生"玩到最后给出的分数，分高的股票就是他最看好的

## `rl_q_weight_momentum` — Q-Learning 动量因子

**计算因子**：基于 Q-Learning 的最优动作价值（max Q-value），经截面排序后作为选股因子。高 Q 值 = 模型认为该股票当前状态下最优动作的预期回报最高。

**核心算法**：标准 Q-Learning（Watkins 1989），ε-greedy 探索：

```
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') − Q(s,a)]
```

- **状态**：`(mom_sign, vol_bin, regime)` → 8 个离散状态
- **动作**：`{多, 平, 空}` → 3 个动作
- **奖励**：实际 1 日向前收益 × 动作方向
- 每只股票独立维护一张 Q 表，滑动窗口训练多个 episode

**为什么表达式引擎做不到**：Q-Learning 是时序差分学习（Temporal-Difference Learning），本质上是过程性的——
需要状态离散化、ε-greedy 探索、TD 更新循环、多 episode 训练。表达式引擎无状态、无循环、无法维护 Q 表。
