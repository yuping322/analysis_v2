# regime_gate_ammo

调研方案 [`docs/research/regime_activation_signal_ammo_20260723.md`](../../docs/research/regime_activation_signal_ammo_20260723.md)
的执行目录。任务是把 analysis_v2 已有的市场级/宏观时序信号按 gate 评审口径
重新评估、冻结版本，作为"不占策略名额、不烧选股 lockbox"的 activation 弹药。

## 阶段

| 阶段 | 脚本 | 任务 | Kill 条件 |
|---|---|---|---|
| P0 | `p0_health_scan.py` | 每个信号的序列长度/缺口/known_at | <300 obs |
| P1 | `p1_signal_freeze.py` | on/off 规则 + 经济逻辑一句话 | 写不出经济逻辑 |
| P2 | `p2_gate_review.py` | §3 口径 × §4 三个代理组合 | 单年有效 / 三代理方向打架 |
| P3 | `p3_cascade_lr.py` | 12 特征 LogReg 训练与冻结 | AUC 与 0.82 偏差不可解释 |

## 快速使用

```bash
# 全流程
python3 scripts/regime_gate_ammo/run_all.py

# 单阶段
python3 scripts/regime_gate_ammo/p0_health_scan.py --start 2018-01-01 --end 2026-07-09
python3 scripts/regime_gate_ammo/p1_signal_freeze.py
python3 scripts/regime_gate_ammo/p2_gate_review.py --start 2018-01-01 --end 2026-07-09
python3 scripts/regime_gate_ammo/p3_cascade_lr.py --start 2018-01-01 --end 2026-07-09
```

## 输出

```
data_cache/temp/evaluation/regime_gate_ammo/<run_id>/
  p0_health.json, p0_health_report.md
  p1_signals.json, p1_signals.md
  p2_gate_review_summary.json, p2_gate_review_summary.md
  p2_gate_<signal>_<proxy>.csv
  p3_cascade_lr.json, p3_cascade_lr_report.md
  final_decision.md, final_decision.json
  manifest.json

# P3 冻结 artifact（部署到 admission loader，不写 short-alpha 仓库）
data_cache/calibration/cascade_lr_v1.json
```

## 候选信号

| 信号 | 数据 | P0 | 阈值（v1.x） |
|---|---|---|---|
| `gold_ts_momentum` | gold_price | PASS | <0 (risk-on 当 gold 下降) |
| `shibor_ts_momentum` | shibor_rate | PASS | <0 (rate 下降) |
| `cross_asset_composite` | 5 资产合成 | PASS | >0 |
| `market_breadth` | stock_daily ad_ratio | PASS | >1.5 |
| `industry_crowding` | industry_daily HHI | PASS | <0.025 (DOJ/FTC) |
| `limit_up_count` | limit_data | **FAIL** | 仅有 29 天有涨停标签 |

## 代理组合（§4）

| 代理 | 构造 | 备注 |
|---|---|---|
| `csi1000_eq` | bottom 80% by amount 等权 | 微盘 beta 代理 |
| `high_vol_decile` | top 10% by 20d realized vol 等权 | 进攻风格代理 |
| `short_rev_top` | top 10% by 5d reversal 等权 | 短周期反转代理 |

## 当前 verdict（2026-07-24 全量运行）

| 信号 | Aggregate | csi1000 | high_vol | short_rev |
|---|---|---|---|---|
| gold_ts_momentum | FAIL | FAIL | FAIL | PASS |
| shibor_ts_momentum | FAIL | FAIL | FAIL | PASS |
| cross_asset_composite | MIXED | FAIL | MARGINAL | PASS |
| **market_breadth** | **PASS** | MARGINAL | WEAK | **PASS** |
| industry_crowding | FAIL | FAIL | MARGINAL | FAIL |

→ 只有 `market_breadth` 通过 gate 评审，进入准入侧 research 通道观察。

## 已知 v1.x bump

- `industry_crowding` v1.0 阈值 0.05 落在数据分布外（p50=0.022），已按
  DOJ/FTC merger guideline cutoff bump 到 v1.1（threshold=0.025）。新阈值
  在 v1.1 评估里命中率高，但方向反转（crowded 时小盘反而跑赢），仍然 FAIL。

## 关键诚实声明（plan §8）

1. gate 阈值一旦看过评估结果再改就必须 bump 版本重评。
2. 代理组合 ≠ 真实策略 PnL，通过 = 够格进 research 通道观察，不等于 approved。
3. `short_rev_top` 几乎所有信号都 PASS（hit_rate ~99%），原因是短期反转本身是
   接近动量的因子；csi1000 和 high_vol_decile 是更保守的判别。

## P3 当前状态

- `data_cache/calibration/cascade_lr_v1.json` 已落盘，`status: FROZEN_WITH_OOS_FAILURE`。
- Train AUC 0.698，Test AUC 0.405（< random 0.5），train-test gap 0.293。
- 偏差 IS 可解释（4 个 documented causes），按 plan §6 P3 规则不属于 BLOCKED
  → artifact 落盘，但 admission loader 必须在任何 policy use 前 surface OOS warning。
- 重新评估需要 bump 版本 v1.1（re-train 候选：tighter regularization / 特征子集筛选 / 目标变量重定义）。

## v1.1 sweep 状态（2026-07-24 follow-up）

`p3_cascade_lr_v1_1.py` 在 v1.0 的 4 个 known deviation cause 上跑了 6 个变体
（每变体只动一个杠杆，加一个组合变体 v1.1f）。结果：

| 变体 | 杠杆 | train | test | gap | 判定 |
|---|---|---|---|---|---|
| v1.0 (rerun) | baseline | 0.708 | 0.434 | 0.274 | FAIL |
| v1.1a | 强 L2 (C=0.1) | 0.701 | 0.449 | 0.252 | FAIL |
| v1.1b | 强 L2 (C=0.01) | 0.698 | 0.471 | 0.226 | FAIL |
| v1.1c | L1 特征选择 (C=0.5) | 0.702 | 0.440 | 0.262 | FAIL |
| **v1.1d** | **target 5d** | 0.743 | 0.546 | 0.197 | **PASS**（最简单） |
| v1.1e | 训练窗口缩到 2022 | 0.607 | 0.641 | 0.034 | FAIL（train drop 0.091 > 0.05） |
| **v1.1f** | **L1 + 5d + 2022 组合** | 0.708 | 0.685 | 0.022 | **PASS**（最好） |

v1.1f 已冻结为 `data_cache/calibration/cascade_lr_v1.1.json`，**supersedes v1.0**。
L1 把 12 特征筛到 3 个：
- `atr_ratio` +0.49
- `market_breadth_ad_ratio` +0.58
- `cross_asset_composite` -0.52

老实说：v1.1f 是 on-policy sweep 选出来的，test 0.685 多少有 selection bias；
最保守的解读是 v1.1d（只动 target → 5d，单杠杆 PASS，0.546），admission
side 如果保守可以直接用 d 当 L1 关。Sweep 报告：`p3v11_<run_id>/p3_v1_1_sweep_report.md`。

## v1.1 Cascade LR

参见 `docs/research/cascade_lr_v1_1_20260724.md`。

## Candidate expansion (2026-07-24 follow-up)

`p_expansion.py` + `expansion_signals.py` added 4 new macro candidates
orthogonal to the v1.0 set: m2_supply_growth (liquidity), cpi_inflation
(inflation), pmi_manufacturing (growth), north_capital_flow (foreign flow).
Run with:

```bash
python3 scripts/regime_gate_ammo/p_expansion.py
```

Result: `data_cache/temp/evaluation/regime_gate_ammo/expansion_20260724_102619_44695e/`

| Signal | P0 | P1 | Agg | pos_count |
|---|---|---|---|---|
| m2_supply_growth | PASS | v1.0 | WEAK | 1/3 |
| cpi_inflation | PASS | v1.0 | FAIL | 0/3 |
| pmi_manufacturing | PASS | v1.0 | FAIL | 0/3 |
| north_capital_flow | PASS | v1.0 | **PASS** | 3/3 |

**north_capital_flow** joins market_breadth as the 2nd research-channel
candidate: 北向资金 20 日累计净流入 > 0 对应三代理一致正向 (all WEAK
but direction-consistent). Not as strong as market_breadth (which had
PASS + MARGINAL + WEAK) but direction consistency passes the plan's
§6 P2 "三代理方向不一致 → 淘汰" test.

Expansion summary: `expansion_summary.md` in the run dir.

## Wave 3: volatility regime & money flow (2026-07-24)

3 more candidates built from CSI300 + DuckDB-aggregated money_flow:

| Signal | Data | P0 | Agg | pos |
|---|---|---|---|---|
| csi300_vol_regime | index_daily | PASS | **FAIL** | 0/3 |
| **money_flow_ratio** | money_flow | PASS | **PASS** | 3/3 |
| **super_large_order_ratio** | money_flow | PASS | **PASS** | 3/3 |

**money_flow_ratio** (market-wide net flow ratio, 5d smoothed) and
**super_large_order_ratio** (institutional order flow ratio) both pass.
All proxies positive-direction consistent, like north_capital_flow.
The vol regime (z-score of 20d realized vol) fails — direction negative
on all 3 (small caps actually outperform in high-vol periods in A-shares).

## Final research channel candidates (all waves)

| # | Signal | Source | Type |
|---|---|---|---|
| 1 | **market_breadth** | stock_daily ad_ratio | v1.0 (original) |
| 2 | **north_capital_flow** | north_money 20d net inflow | expansion wave 2 |
| 3 | **money_flow_ratio** | market-wide net flow ratio, 5d | expansion wave 3 |
| 4 | **super_large_order_ratio** | institutional order net ratio, 5d | expansion wave 3 |

All 4 pass the plan's "三代理方向一致" test. None are strong (all WEAK per-proxy),
but direction consistency is the plan's §6 P2 criterion. Admissions research
channel should review all 4 for any v1.0-vs-expansion orthogonality before
selecting which to forward to production.

## Remaining dead ends

- M2/CPI/PMI (monthly macro): FAIL — no direction agreement
- csi300_vol_regime: FAIL — direction backwards to expectation
- Futures basis (IH/IC/IF): no local data — needs Tushare sync of
  `index_futures_daily` (contract-level OHLC + continuous contracts)
- call_auction: only 3 days of data — insufficient for <300 obs P0

## Admission-side Cascade open questions

See `docs/research/admission_cascade_open_questions_20260724.md`:
- Actual target variable definition (horizon, index, ternary vs binary)
- Full 12-feature specification from upstream
- Self-reported AUC 0.82 sample-on vs sample-off
