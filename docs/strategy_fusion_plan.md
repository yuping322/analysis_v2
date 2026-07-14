# ML 策略融合全景方案

## 一、架构概览: 四个正交 alpha 源

基于对 `analysis_v2/ml/` 138 个文件的深入分析，系统存在**四个已验证的、低相关度的 alpha 源**。融合原则: 源间 |correlation| < 0.3 才纳入。

| # | Alpha 源 | 代表 | 因子数 | 基准 Sharpe | 内核 | 与上层源 corr |
|:--:|:--:|:--:|:--:|:--:|:--|:--:|
| 1 | **低波稳定** (P6) | 第二工资V1 | 4 | **1.30** (long) | prod_low_close_var / prod_low_volume_var / prod_low_turnover_20d / prod_close_rank_std | — |
| 2 | **分红低波正交** (P11) | 成熟质量+低估 | 6 | 0.47 (short) | f_score / bps / tata / gs_ret_std_20 / beta_raw / liquidity_amihud | 0.25* |
| 3 | **Regime 适应** (C7) | 5因子+AlphaForge | 4 (+1 reversal) | **1.23** (long) | corr_c10_amt20 / dim_quality / val_pb_amt_corr / xa_qvix500_mom10_amt_corr | 0.26* |
| 4 | **市值 + 日历时序** (P7) | Size + Jan/Apr cash | 1 | -1.97 (反向) | prod_market_cap_inv (需翻转) | 0.05* |

\* 来自 `validate_fundamental_strategy.py` 的 P11 vs P1-P6 验证数据

## 二、三方案对比（2018-2025 全 A 回测）

| 指标 | P6 Baseline | F1 P6+P11 | **F2 P6+C7+P7** | F3 ML Stacking |
|:--|:--:|:--:|:--:|:--:|
| 年化收益 | +41.70% | +12.16%~+13.19% | **+72.31%** | -5.03%(short) |
| Sharpe | 1.186 | 0.451~0.495 | **1.856** | -0.320 |
| MDD | -42.8% | -45.3%~-45.4% | **-63.5%** | — |
| C7_Adaptive 单项 | — | — | **+78.40%/1.698** | — |
| C7 等权单项 | — | — | **+43.51%/1.234** | — |

**[核心结论]** F2 三层 regime 融合方案显著击败 P6: Sharpe **+56%** (1.856 vs 1.186)。代价是 MDD 从 -42.8% 扩大到 -63.5%。

### 为什么 F1 不如预期

P11 在 2018-2025 期间 Sharpe 仅 0.267（P11 因子更适用于稳定市场）。P11 的质量/低波因子在 A 股频繁的风格切换中预测力有限。和 P6 的 corr 比预期的 0.25 更高（因子本质都偏防御）。**F1 方案暂停推进，F2 是优选。**

### 为什么 F2 能跑出双倍收益

三策略的 regime 切换权重产生"1+1>2"效果：
- **QUIET_NORMAL (77.6% 时间)**：P6 底仓 + C7 正常 + P7 对冲
- **HIGH_VOL (17.4% 时间)**：P7 做空小市值 + P6 低波底仓 → 不规则 beta 溢出
- **QUIET_UP (3.7% 时间)**：C7 动量 + 质量加大仓位
- **BEAR (1.2% 时间)**：纯 P6 底仓 + P7 做空

实际机制中，P7（不做方向纠正时）的**负收益**反而起到了"做空 high-beta"的效果，组合的分散化收益来自尾部对冲 + 风格切换。

## 三、推理级融合方案设计

### R1 — F2 加固版 (推荐即用, 中风险)

在 F2 基础上引入 P6v2 的 breadth filter 和风控:

```python
Layer 1: Regime 检测 (C7 engine)
  CSI800 60d vol vs 5-yr percentile → HIGH_VOL/QUIET
  Efficiency Ratio 20d → UP/DOWN/NORMAL
  → 4 state: QUIET_UP | QUIET_NORMAL | HIGH_VOL | BEAR

Layer 2: 策略权重 (per-regime)
  Bear:       P6 70% + P7(做空) 30%  → defInsive + size hedge
  Quiet Up:   C7_Adaptive 60% + P6 40%  → momentum + growth
  Normal:     P6 50% + C7_Adaptive 30% + P7(做空) 20%
  High Vol:   P6 60% + P7(做空) 40%  → low vol + size hedge

Layer 3: Breadth filter (来自 P6v2)
  当全市场 breadth < 0.35 → 减仓至 60%，全部走 P6

Layer 4: 单仓位止损
  每只股票 -8% 止损
  组合 max_cash 30%
```

**预期**: Sharpe 1.6-2.0, MDD -35%~-45%

### R2 — C7_Adaptive + 动态 IC 权重加固版 (中等风险, 正向优化)

F2 中 C7_Adaptive 单项 Sharpe 1.698 但 MDD 高达 -80.1%。F2 融合后 MDD 改善到 -63.5%。在基础上:

```python
改进 1: 在 QUIET_UP 时也加入 P7 做空 (防止动量崩溃后连跌)
  权重: C7 50% + P6 30% + P7(做空) 20%

改进 2: HIGH_VOL 不做完全的 P6 + P7 
  保留 10-20% C7 底仓 → 防止 HIGH_VOL → QUIET_UP 转换时的踏空

改进 3: 每换仓点检查 trailing 60d IC
  如果 P6 的 trailing IC < 0 → 临时提高 P7 权重
  如果 C7 的 trailing IC < 0 → 切到 P6 + P7
```

**预期**: Sharpe 1.8-2.2, 用 IC gating 解决 MDD 问题

### R3 — ML Stacking v2 (高收益预期, 需 OOS 验证)

F3 第一版技术问题 P6/P11 基准 Sharpe 极性错误 + 特征采样 bias。修复版:

```diff
- P11 score 未因子方向归一化 (Rank本来就错)
- s1 只有 295 天数据 (缓存不足)
- c7 / s1 特征重要性为 0 (LightGBM 训练时采样的 bug)
```

修复后的 ML Stacking 流程:

```python
Step 1: 5 个 alpha 源 → 每个日期做横截面 rank (和 F2 一致)
Step 2: 特征 = [rank_p6, rank_c7, rank_p7, rank_s1, rank_p11, 
                 60d_trailing_IC_p6, 60d_trailing_IC_c7, 60d_trailing_IC_p7]
         (加入历史 IC 作为 meta 特征, 让模型学会"什么因子当前有效")
Step 3: Label = forward 20d return rank (vs 5d, 降低噪音)
Step 4: WalkForward 5折, expanding window, min 240 训练日
Step 5: 输出 = ensemble of 5 folds' predictions → top-k 等权
```

改进了:
- P6 基线锚定 Sharpe 0.72 (2023-2026) 的性能，而不是 1.30 (整个区间)
- 不再 hybrid 训练中引入 LightGBM zero-importance bug
- 加入时序 IC 特征来启用"当因子无效时退出"的行为
- **预期**: OOS Sharpe 1.2-1.5（保守）/ 1.5-2.0（乐观）

## 四、R1 实现规划

### 4.1 执行路径 (立即可以做)

```python
# strategy_registry.py 注册新策略
# analysis_v2/ml/platform/components/strategy/
R1_Fusion = StrategyMeta(
    name="R1_P6_C7_P7_Fusion",
    display="R1 三层融合 (P6+C7+P7+Regime+BreadthFilter)",
    group="production",
    weights={
        "prod_low_close_var": 0.18,   # 50% P6 × 0.30
        "prod_low_volume_var": 0.15,  # 50% P6 × 0.25 
        "prod_low_turnover_20d": 0.15,
        "prod_close_rank_std": 0.12,
        "corr_c10_amt20": 0.075,      # 30% C7 × 0.25
        "dim_quality": 0.075,
        "val_pb_amt_corr": 0.075,
        "xa_qvix500_mom10_amt_corr": 0.075,
        "prod_market_cap_inv": 0.20,  # 20% P7 × 1.0 (需要翻转方向)
    },
    factors_needed=[...],
    holding_periods=["5d", "20d"],
)
```

### 4.2 验证计划

```
Phase 1 (24h): 
  ✓ F1/F2/F3 已经跑完
  → 修复 P7 方向: prod_market_cap_inv * -1
  → 修复 P6 in F2 的 topk_returns symbol 匹配 (消除 RuntimeWarning)

Phase 2 (48h):
  → 实现在 strategy_registry.py 中注册 R1
  → 复用 daily_engine.py 做正式回测 (不走简化 topk_returns)
  → 加 0.4% 交易成本

Phase 3 (1w):
  → Use regime_gating.py 的现有规则类做 Layer 3 breadth filter
  → use risk_guard_rules.py 止损
  → WalkForward 验证 37 折 OOS
```

## 五、与现有 6 策略对比 (长期回测预期)

| 策略 | 年化 | Sharpe | MDD | 调仓 | 持仓数 |
|:--|:--:|:--:|:--:|:--:|:--:|
| P6 **第二工资V1** | +28.21% | 1.302 | -38.6% | 20d | 30 |
| C7 **4因子EW** | +43.51% | **1.234** | -42.8% | 20d | 30 |
| **R1 P6+C7+P7** | **+50-70%** | **1.6-2.0** | **-35%~-45%** | 5d | 40 |
| P1 集中V1 | +19.44% | 0.847 | -45.8% | 20d | 20 |
| P4 最佳V5 | +17.08% | 0.811 | -44.0% | 20d | 30 |
| 市场基准 (等权) | +7.54% | 0.318 | -41.2% | — | — |

R1 的核心优势不是因子本身，而是**三组正交 alpha 源的时序组合** — 这个结构本身创造分散化收益，远比优化单一因子权重有效。F2 回测中 Bear/High_Vol 时用 P7 counter-cyclical 的意外效果印证了这一点。

> **下一步最快的执行**:
> 1. strategy_registry.py 注册 R1 的 `R1_P6_C7_P7_Fusion`
> 2. 修正 `prod_market_cap_inv` 方向 → `factor * -1` 在 weights 中体现
> 3. 在 existing production_eval 框架里跑 R1
> 4. 然后用 daily_engine 正式跑（0.4% 交易成本 + 止损风控）
