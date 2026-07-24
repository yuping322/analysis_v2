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
