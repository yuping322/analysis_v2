# 新闻情绪因子 Kill-Gate 评估报告

- **Run ID**: news_sentiment_kill_gate_20260729_015848
- **评估窗口**: 2026-05-01 → 2026-07-28
- **Horizons**: 5,10
- **新闻因子数**: 6
- **参考因子数**: 5
- **结论**: PASS (继续 W2/W3 验证)

## 1. 配置

依据 `docs/research/news_sentiment_alpha_design_20260727.md` §4.2。
评估在样本不足 30-60 天的情况下做 kill-gate 快检：
- IC 序列统计仅作参考（设计文档 §4.2 Kill A 明确说明）。
- **截面 rank correlation 不需时序深度**，是更可靠判据。

## 2. IC 评估结果

| Factor | Horizon | mean_IC | IR | t_stat | p_value | n_dates | valid_dates |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw_sentiment_mean | 5 | nan | nan | nan | nan | 1 | 4 |
| raw_news_volume | 5 | nan | nan | nan | nan | 1 | 4 |
| raw_positive_ratio | 5 | nan | nan | nan | nan | 1 | 4 |
| raw_source_count | 5 | nan | nan | nan | nan | 1 | 2 |
| raw_sentiment_std | 5 | nan | nan | nan | nan | 1 | 4 |
| raw_sentiment_mean_5d | 5 | nan | nan | nan | nan | 2 | 5 |
| raw_sentiment_mean | 10 | nan | nan | nan | nan | 1 | 4 |
| raw_news_volume | 10 | nan | nan | nan | nan | 1 | 4 |
| raw_positive_ratio | 10 | nan | nan | nan | nan | 1 | 4 |
| raw_source_count | 10 | nan | nan | nan | nan | 1 | 2 |
| raw_sentiment_std | 10 | nan | nan | nan | nan | 1 | 4 |
| raw_sentiment_mean_5d | 10 | nan | nan | nan | nan | 2 | 5 |

IC 通过条件（|IR| > 0.5 且 p < 0.05）的因子:
- (无)

## 3. 截面秩相关 (news × reference)

| News Factor | Reference Factor | n_dates | mean_ρ | std_ρ | max_|ρ| |
|---|---|---:|---:|---:|---:|
| raw_sentiment_mean_5d | pv_vol20_proxy | 1 | -0.325 | nan | 0.325 |
| raw_news_volume | limit_up_20d_count | 1 | -0.290 | nan | 0.290 |
| raw_source_count | limit_up_20d_count | 1 | -0.290 | nan | 0.290 |
| raw_sentiment_mean_5d | limit_up_20d_count | 2 | -0.234 | 0.062 | 0.277 |
| raw_sentiment_std | limit_up_20d_count | 1 | -0.237 | nan | 0.237 |
| raw_sentiment_std | pv_short_cycle_proxy_ret5d | 1 | 0.206 | nan | 0.206 |
| raw_sentiment_mean_5d | pv_short_cycle_proxy_ret5d | 2 | -0.166 | 0.050 | 0.201 |
| raw_sentiment_mean | limit_up_20d_count | 1 | -0.201 | nan | 0.201 |
| raw_sentiment_mean | pv_short_cycle_proxy_ret5d | 1 | -0.193 | nan | 0.193 |
| raw_positive_ratio | limit_up_20d_count | 1 | -0.172 | nan | 0.172 |
| raw_sentiment_mean_5d | pv_volume_chg5d_proxy | 2 | 0.089 | 0.112 | 0.168 |
| raw_news_volume | pv_short_cycle_proxy_ret5d | 1 | 0.134 | nan | 0.134 |
| raw_source_count | pv_short_cycle_proxy_ret5d | 1 | 0.134 | nan | 0.134 |
| raw_positive_ratio | pv_short_cycle_proxy_ret5d | 1 | -0.132 | nan | 0.132 |
| raw_news_volume | pv_volume_chg5d_proxy | 1 | 0.127 | nan | 0.127 |
| raw_source_count | pv_volume_chg5d_proxy | 1 | 0.127 | nan | 0.127 |
| raw_positive_ratio | pv_volume_chg5d_proxy | 1 | 0.055 | nan | 0.055 |
| raw_sentiment_mean | pv_volume_chg5d_proxy | 1 | -0.013 | nan | 0.013 |
| raw_sentiment_std | pv_volume_chg5d_proxy | 1 | 0.001 | nan | 0.001 |
| raw_sentiment_mean | cgo | 0 | nan | nan | nan |
| raw_sentiment_mean | pv_vol20_proxy | 0 | nan | nan | nan |
| raw_news_volume | cgo | 0 | nan | nan | nan |
| raw_news_volume | pv_vol20_proxy | 0 | nan | nan | nan |
| raw_positive_ratio | cgo | 0 | nan | nan | nan |
| raw_positive_ratio | pv_vol20_proxy | 0 | nan | nan | nan |
| raw_source_count | cgo | 0 | nan | nan | nan |
| raw_source_count | pv_vol20_proxy | 0 | nan | nan | nan |
| raw_sentiment_std | cgo | 0 | nan | nan | nan |
| raw_sentiment_std | pv_vol20_proxy | 0 | nan | nan | nan |
| raw_sentiment_mean_5d | cgo | 0 | nan | nan | nan |

增量信息通过条件（与所有参考因子 max |ρ| < 0.6）的因子:
- ✅ raw_sentiment_mean
- ✅ raw_news_volume
- ✅ raw_positive_ratio
- ✅ raw_source_count
- ✅ raw_sentiment_std
- ✅ raw_sentiment_mean_5d

## 4. 参考因子说明

| 参考因子 | 来源 | 对应 short-alpha 因子 |
|---|---|---|
| cgo | 本仓 capital_gain_overhang 现场计算 | cgo |
| pv_short_cycle_proxy_ret5d | close.pct_change(5) | pv_short_cycle (代理) |
| pv_vol20_proxy | daily_ret.rolling(20).std | pv_short_cycle (波动率代理) |
| pv_volume_chg5d_proxy | volume.pct_change(5) | pv_short_cycle (量能代理) |
| dt_inst_net / dt_retail_net 等 | 本仓 dragon_tiger.py 注册 | lhb |
| limit_up_20d_count | 本仓 defense_event.py 注册 | (pead 代理) |

**注**：本仓未直接实现 `pv_short_cycle` 和 `pead` 因子，已用最贴近的代理 (5d 价格动量、20d 波动率、5d 量能变化、limit_up 频次)
作为短线量价代理；如需更严谨的对比需要 short_alpha_admission 仓的原实现。

## 5. 最终决策

**结论：PASS** (继续 W2/W3 验证)

依据 §4.2 双判据：
- IC 通过因子数: 0
- 增量信息通过因子数: 6

判据使用规则：
- 任一因子通过 IC 通过条件 → 不杀
- 任一因子通过增量信息通过条件（与所有参考因子 max|ρ| < 0.6）→ 不杀
- 全部不满足才杀

本次按"增量信息"通过 → PASS，但**保留观察前提**：
1. 仅 6 个轻量因子的截面 rank correlation 通过；其余 50+ 因子未跑（cache 缺）
2. IC 评估 0/6 因子通过 (n_dates 仅 1-2 太少)；IC 判据要等更长样本

**下一步动作**:
1. **补全 factor_batch 计算**：把 50+ 未缓存的 news 因子用 `analysis-v2 factor pool` 算一遍
   再跑第二批 kill-gate，覆盖完整因子集
2. **继续每日 rule 调度**：launchd `com.example.analysis_v2.news-sentiment-collect` 每工作日 16:30 触发
3. 累积到 60+ 天后再跑 conditional-IC：`analysis-v2 eval conditional-ic --start --end`
4. 不上 LLM 重打分；rule 模式继续累积 raw 数据，成本零
5. **决策保留**：若第二批 kill-gate 仍 PASS → 进入 W2 / W3 评估流程

## 6. 复跑命令

```bash
uv run python scripts/news_sentiment/kill_gate_eval.py \
  --start 2026-05-01 --end 2026-07-28 \
  --horizons 5,10
```
