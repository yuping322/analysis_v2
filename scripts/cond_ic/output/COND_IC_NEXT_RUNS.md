# 后续运行建议：发现更多规律

> **注意（2026-07-26）—— 本文基于 v1（108 因子 × 8 维度 = 6696 条），与 v2（87 因子 × 4 维 = 1696 条）口径不一致**
>
> "108 因子" 已缩减为 87（21 个因子因覆盖不足被过滤）；"8 切片维度" 已缩减为 4
> （industry_l1 / listing_age / price_band / cap_q4 / _GLOBAL_ 已被 v2 移除）。
> 建议优先级和估算因子量均需按 87 因子重新计算。
>
> v2 结果见 `COND_IC_V2_4DIM_FINDINGS.md` + `cond_ic_v2_4dim.csv`。方法论建议（P1 新切片 / P2 多持有期 / P3 因子交互）本身仍有效。

当前 v1 full run 覆盖：108 因子 × 8 切片维度 = 6696 条。
可用但没有测试的因子：**1475 个**。

---

## 优先级 P0：全量因子扩展（建议先跑）

### P0a: prod_ 系列（18 个已有因子）

与已跑 prod_ 系列同类机制，可直接复用 cond_ic 流程：

```bash
# 已有：prod_vwap_deviation_decay, prod_ret_vol_combo, prod_rel_volume_momentum
# 未跑：prod_amp_vol_std, prod_amt_std, prod_close_std, prod_fund_flow_corr,
#       prod_indneut_price_momentum, prod_net_exposure, prod_pos_mean, prod_return_vol, ...
```

**预期价值**：高。prod_ 系列在已跑因子中是最强的量价 alpha 来源，未跑版本可能覆盖更多量价结构。

### P0b: 财务基本面因子（~190 个）

现有框架完全没有覆盖财务因子。新增因子族：

| 子类 | 示例 | 经济机制 |
|------|------|---------|
| 盈利能力 | roa, roe, gross_margin, net_profit_margin | 质量因子 |
| 成长性 | yoy_eps, yoy_np, yoy_revenue, asset_growth | 成长因子 |
| 估值 | pe_ttm, pb_ratio, ps_ratio, pcf_ratio | 价值因子 |
| 偿债 | current_ratio, quick_ratio, debt_to_asset | 安全因子 |
| 现金流 | cash_flow_to_price, fcf, operating_cf | 现金流质量 |
| 营运 | turnover_ratio, receivable_days, inventory_days | 效率因子 |

**预期价值**：极高。基本面因子与量价因子相关性低，发现"独立 alpha"的概率最大。

### P0c: raw_ 系列滞后版（~300 个）

已跑的 raw_ 都是 lag0（即期值）。lag1-lag30 版本完全未测：

```bash
# 已跑：raw_daily_amount_lag0, raw_daily_volume_lag0
# 未跑：raw_daily_amount_lag1 ~ lag19, raw_daily_volume_lag1 ~ lag19
#        raw_valuation_pe_ratio_lag1 ~ lag29（共 30 个滞后版本）
#        raw_valuation_pb_ratio_lag1 ~ lag29
#        raw_money_flow_large_net_inflow_lag1 ~ lag19
#        raw_money_flow_super_large_net_inflow_lag1 ~ lag19
```

**预期价值**：中高。滞后因子的衰减结构本身就有经济学含义——看某个信号几天后还有预测力。

### P0d: 资金流扩展（~60 个）

DT 系列是已跑最强的条件信号。还有一个完整的资金流因子族未测：

```bash
# 大单/超大单资金流
raw_money_flow_large_net_inflow_lag0 ~ lag19        # 大单净流入
raw_money_flow_super_large_net_inflow_lag0 ~ lag19  # 超大单净流入
raw_money_flow_net_inflow_lag0 ~ lag18               # 总净流入滞后版本
```

**预期价值**：高。DT 系列显示资金流是最强的条件信号，更多资金流因子会丰富这个维度的分析。

### P0e: talib 技术指标扩展（170 个）

已跑 talib_ 因子的全量扩展：

```bash
# 已跑：rsi_6/14/21, willr_14, mom_10, cci_20, minus_di_14, plus_di_14,
#       ad, mfi_14, linearreg_slope_14, aroonosc_14
# 未跑：trix, bb, adxr, ht, stoch, stochf, stochrsi, ultosc,
#       macd, macdext, macdfix, apo, ppo, rocp, rocr, ...
```

**预期价值**：中。已跑 talib 表现参差不齐，扩展后可能发现个别强信号。

### P0f: A 股特有指标（大量）

| 前缀 | 数量 | 解释 |
|------|------|------|
| a_arbr | 1 | AR/BR 情绪指标 |
| a_ema_* | 6 | A 股指数 EMA |
| a_vstd_* | 多个 | A 股波动率标准化 |
| bias_* | 7 | 乖离率 |
| boll_* | 7 | 布林带替代版本 |
| kama_* | 多个 | Kaufman 自适应均线 |
| keltner_* | 多个 | 肯特纳通道 |
| vmac_* | 多个 | 量能移动平均 |
| wr_* | 多个 | Williams %R |

**预期价值**：中低。大部分与已有技术指标重叠。

---

## 优先级 P1：新切片维度

当前 8 个切片器是第一批。README 说设计 51 个维度。以下是高优新增切片器：

### P1a: 估值桶（PE 分位）

与 PB 互补。PB 对成长/价值有区分，PE 对盈利周期更敏感。

### P1b: 指数归属

HS300 / ZZ500 / ZZ1000 / CSI2000 / 其他。这是 A 股最常用的投资分类之一。

### P1c: 交叉切片（2D 条件）

当前都是 1D 条件。2D 交叉可能发现更精细的状态依赖：

```
小盘 × 高波动     → 目前最强的条件组合之一
低换手 × 老股     → 信息效率最低的环境
高PB × 低波动     → 成长+确定性的组合
```

实现方式：在 slicers.py 中添加 CrossSlicer，取两个 slicer 的 mask 做交集。

### P1d: 市场状态切片

```
连涨/连跌 N 日   → 趋势/反转的环境
突破/回调状态    → 动量状态
大盘/小盘风格    → 风格轮动
```

实现方式：基于历史收益率的标准市场状态分类。

### P1e: 日历效应

```
月初/月末        → 窗口粉饰
季末             → 基金调仓
节前/节后        → 节日效应
财报季/非财报季  → 信息确定性
```

**预期价值**：高。日历效应是经济学中久经验证的现象，若因子在日历状态上有条件性，有直接交易含义。

### P1f: 宏观经济状态

```
PMI > 50 / < 50    → 扩张/收缩
利率上行/下行      → 货币周期
波动率指数高/低    → 风险偏好
北上资金净流入/出  → 外资情绪
```

**预期价值**：高。基于宏观状态的因子条件性是机构常用框架。

---

## 优先级 P2：时间维度扩展

### P2a: 多持有期

当前全是 T+1 收益率。增加 T+5, T+10, T+20 会显示因子衰减结构：

```bash
# 在 explorer.py 中新增 holding_period 参数
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all --holding 5  # 5日
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all --holding 20 # 1月
```

**预期价值**：高。因子衰减曲线是组合构建的核心参数。

### P2b: 分年滚动

当前用 2024-01~2026-07 全量。分年跑能看到条件效应是否随时间收敛：

```
IS: 2024-01 ~ 2024-12  (A 股震荡市)
IS: 2025-01 ~ 2025-12  (A 股结构性行情)
OOS: 2026-01 ~ 2026-07 (验证期)
```

### P2c: 更早的历史回测

扩展到 2020-2023 年可以验证条件效应的长期稳定性。

---

## 优先级 P3：因子 × 因子交互

当前条件变量都是"外生"状态变量（市值、行业、换手率等）上。
"内生"条件——条件于另一个因子的极值——未覆盖。

示例：
```python
# RSI 因子在价格动量因子（roc_6）的极值上效果不同
condition: roc_6 in Q1/Q5
target: talib_rsi_6
# 预期：大幅上涨后的超卖信号更强（趋势中的反转）
```

---

## 优先级 P4：方法论升级

### P4a: 连续条件建模

当前用 5 分位离散化，样本内/外边界敏感性未知。GAM 或核回归替代：

```python
# 方案：用 spline 建模 conditional IC(s) = f(s)
# 输出：连续 IC 函数 + 置信带
# 优势：不需要选择分位数，捕捉非线性
```

### P4b: 交易成本层

条件信号的实操性——小市值切片换手率高，成本大。加成本后 IC 可能显著下降。

### P4c: Bootstrap 校准

当前用 FDR 控制多重比较。Bootstrap 可以在小样本切片上给出更可靠的置信区间。

---

## 执行优先级总结

| 优先级 | 项目 | 预计因子量 | 预计行数 | 预计耗时 | 新增规律 |
|--------|------|-----------|---------|---------|---------|
| **P0a** | prod_ 系列 | 18 | 1,116 | 5 min | 更多量价 alpha |
| **P0b** | 财务基本面 | 190 | 11,780 | 30 min | 全新因子族，最大增量 |
| **P0c** | raw_ 滞后 | 300 | 18,600 | 45 min | 因子衰减结构 |
| **P0d** | 资金流扩展 | 60 | 3,720 | 10 min | 资金流条件效应 |
| **P0e** | talib 扩展 | 170 | 10,540 | 25 min | 技术指标覆盖 |
| **P1a** | PE 分位切片 | — | *2 | 5 min | 估值条件 |
| **P1b** | 指数归属切片 | — | *4 | 5 min | 指数分类条件 |
| **P1c** | 交叉切片(2D) | — | *大量 | 30 min | 多维度交互 |
| **P1d** | 市场状态切片 | — | *3-5 | 10 min | 宏观状态依赖 |
| **P2a** | 多持有期 | — | *3 | 20 min | 因子衰减 |
| **P2b** | 分年滚动 | — | *3 | 20 min | 时间稳定性 |

> \* 表示以现有 108 因子为基数，不新增因子。

**我的推荐**：先跑 P0a（prod_）和 P0b（财务因子），这两个的边际信息最大。然后 P1a-P1b（PE + 指数归属切片），这两个实现成本很小。之后再根据结果决定是否跑 P2 的时间维度。

```bash
# 建议执行顺序
# Phase 1: 新增因子
uv run python3 scripts/cond_ic/explorer.py --factors prod --dims all       # P0a
uv run python3 scripts/cond_ic/explorer.py --factors financial --dims all  # P0b

# Phase 2: 新增切片（修改 slicers.py 后）
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all       # 含新切片

# Phase 3: 多持有期（修改 explorer.py 后）
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all --holding 5
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all --holding 20
```
