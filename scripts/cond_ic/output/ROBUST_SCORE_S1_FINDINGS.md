# S1 RobustScore 全库结果规律（1069 因子）

> 生成时间：2026-07-25
> 数据：`robust_score_v2_fast.csv`（2024-01-01 ~ 2026-07-31，612 交易日，w=20/40/60，step=5）
> 代码：`robust_score.py`（向量化重构版，数值与旧版恒等已验证）

## 分类总览

| 类别 | 数量 | 占比 | 含义 |
|---|---|---|---|
| C | 212 | 19.8% | 抗周期（signal_frac≥0.7, sign≥0.85, \|IC\|≥0.02） |
| A | 105 | 9.8% | 全局弱信号 |
| D | 75 | 7.0% | 周期失效（偶发大 IC，无稳定性） |
| GRAY | 640 | 59.9% | 灰区 |
| EMPTY | 37 | 3.5% | 无数据 |

## 规律 1：因子家族决定命运

| 家族 | n | C 类率 | 中位 IC | 结论 |
|---|---|---|---|---|
| talib_* | 174 | **49%** | +0.020 | 技术因子是 C 类主力 |
| prod_* | 28 | 39% | -0.013 | 生产因子近半为负 IC（反转类） |
| raw_daily_*_lagN | 360 | **1%** | -0.003 | 滞后量价几乎全废，建议整族降权 |
| raw_money_flow_* | 60 | **0%** | -0.011 | 全部 GRAY/D，与 raw_financial 合计占 D 类 71% |
| raw_financial_* | 46 | **0%** | +0.005 | 财报原值稀疏，偶发大 IC 无稳定性 |

## 规律 2：D 类 = 稀疏事件型数据

D 类 top 全部是 `raw_money_flow_net_inflow_lag0`（max|IC|=0.47）、
`raw_financial_*`（max|IC| 0.14~0.25）、`market_cap` / `pb_ratio` / `ps_ratio`。
共同特征：报告期/事件驱动，大部分日期无截面区分度，少数日期 IC 爆发。
**用法**：不适合连续持仓信号，只适合事件触发或作为状态过滤。

## 规律 3：假满分污染 C 类榜首（需在代码中修复）

8 个因子 `std_ic ≈ 0`，其中 3 个以 robust_score=1.0 居 C 类榜首：
`cash_flow_to_price_ratio`、`pbratio`（均仅 6 个窗口）、`talib_TRIX_60`（仅 3 窗口）。
窗口数太少 → std→0 → 公式 `1/(1+cv)` 自动满分。
**全库 100 个因子 n_windows<30，其中 62 个被判为 C 类，分类不可信。**

→ 修复建议：`robust_score()` 加 `n_windows < 30 → class="LOW_N"` 守卫，
或 sign_consistency 按 n_windows 做贝叶斯收缩。

## 规律 4：|IC|>0.3 的因子疑似同日污染（lookahead）

23 个因子 |mean_ic|>0.3，头部全部是当日量价构造：
`close_open_ratio`(0.86)、`force_index`(0.87)、`close_location_value`(0.63)、
`body_ratio`(0.49)、`price_change_1`/`log_return_1`(0.74，因子本身就是当日收益)。
用当日 OHLC 预测当日 log return → 同日 IC，不是 T+1 预测力。
**验证方法**：把 returns 改成 `shift(-1)`（明日收益）重算，IC 应大幅衰减；
不衰减的才是真信号。

## 规律 5：冗余因子簇（去重前别数 C 类个数）

- `talib_ROCR100_5` ≡ `talib_ROCR_5` ≡ `talib_ROCP_5`（IC 完全相同到 6 位小数）
- `bias_5/6/10/12`（IC 0.35~0.57，高度同源）、`talib_CMO_5/10`、`talib_STOCH*`
- `gold_*`/`fx_*`/`shibor_*` 宏观序列：截面广播 → IC 为常数，std=0，无截面意义

## 规律 6：可信 C 类名单（n_windows≥100, |IC|≥0.03, 62 个）

| 因子 | R | mean_IC | 方向 |
|---|---|---|---|
| prod_ret_vol_combo | 0.951 | **-0.889** | 强反转 |
| prod_reversal_5d | 0.937 | -0.365 | 反转 |
| prod_vwap_deviation_decay | 0.909 | -0.286 | 反转 |
| prod_rel_volume_momentum | 0.817 | -0.210 | 反转 |
| prod_indneut_price_momentum | 0.822 | -0.131 | 反转（行业中性） |
| dt_strength / dt_net_amount | 0.92/0.91 | +0.28/+0.24 | 正向 |
| boll_pct_b | 0.904 | +0.333 | 正向 |
| defense_profitability | 0.875 | +0.149 | 正向 |
| dim_quality | 0.831 | +0.108 | 正向 |
| price_1m | 0.862 | +0.275 | 正向 |

结构特征：**prod 系几乎全是负 IC（A 股短期反转主导），
防御/质量系（defense/dim）为正 IC**。两类可构对冲组合。

## 规律 7：无 w20/w60 符号翻转

两侧窗口数 ≥10 且 |IC|>0.02 的因子中，**0 个**出现短窗/长窗方向翻转。
2024~2026 区间因子方向稳定，没有发生 regime 级反转；
周期性问题表现为**强度衰减**（D 类），而不是方向翻转。

## 对 robust_score.py 的修复清单（按优先级）

1. **P0**：`n_windows < 30` 守卫 → `class="LOW_N"`（修掉 62 个假 C）
2. **P0**：同日污染名单或 T+1 returns 重算开关（修掉 23 个假高 IC）
3. **P1**：冗余簇去重（相关 >0.99 合并）后再统计 C 类占比
4. **P1**：宏观/单标的因子（截面常数）直接判 `N/A`，不进排名
5. **P2**：sign_consistency 按 n_windows 收缩（小样本向 0.5 拉）
