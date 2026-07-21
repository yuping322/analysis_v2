# QuantGPT ↔ analysis_v2 调研全貌 & 待发布因子 & 未调研方向

> 生成时间: 2026-07-19
> 范围: QuantGPT 全部调研线条 + analysis_v2 已注册因子 + 本轮新跑 IC 报告

---

## 0. 一页结论 (TL;DR)

### 本轮新跑了什么

对 **10 个因子/因子族** 跑完了 walk-forward IC 评估（含 IS/OOS），产出 6 份 IC 报告 + 3 份 analysis_v2 侧报告：

| 因子族 | IC 报告位置 | OOS 结果 | 结论 |
|---|---:|---:|---|
| **CPV 高频价量** | `docs/research/cpv_ic_report.md` | IC=-0.058, IR=-0.54 | STRONG |
| **筹码分布** (ASR/CYQK_C/CKDW/PRP) | `docs/research/chip_distribution_ic_report.md` | PRP OOS IC=+0.031 通过; 其余 3 个 FAIL | PRP 可加入 CLEAN_V1 |
| **行业反转** (5d/20d/60d) | `docs/research/industry_reversal_ic.md` | csi1000 20d OOS IC=+0.055, 60d OOS IC=+0.132 | 强信号 |
| **聪明钱** (smart_money_20d) | `docs/research/smart_money_ic.md` | hs300 5d/20d OOS OK; csi1000 60d OK | 部分池可用 |
| **Salience STR + CGO** | `docs/research/behavioral_factors_ic_report.md` | salience OOS IC=+0.035; CGO OOS IC=+0.003 | salience 可发布 |
| **新闻情绪 LLM** | `docs/research/news_sentiment_ic_report.md` | daily_sentiment 5d IC=+0.052 | 仅 42 天数据 |
| **ETF Beta 两层** | `docs/research/etf_beta_ic.md` | mock 数据 | 需真实数据重跑 |
| **分析师修订** | `docs/research/consensus_revision_ic.md` | mock 数据 | 需真实数据重跑 |

### 未调研的高潜力方向：12 条

**A 级（2 条）**：可转债 Alpha、CTA 跨资产期现基差 — 需新建 universe / 数据白名单，门槛 60-90 天。
**B+ 级（4 条）**：筹码分布增强、CPV 分钟级管线、Salience STR 跨池、行业反转生产化 — module 已 register，只差 walk-forward，1-2 周可见结果。
**B 级（6 条）**：CGO 处置效应增强、龙虎榜席位 smart money、新闻情绪 LLM 管线、ETF Beta 真实数据、分析师修订真实数据、Factor Momentum 治理层。

### QuantGPT → analysis_v2 可直接迁移

**P0**：`atr_6_inv`（S 级）、`pb_pure`（A+ 级） — 2 天可完成。
**P1**：`money_flow_20`（S 级）— 需接入真实 money flow 数据源，5-10 天。
**P2**：MCTS Top3、`davol_10/20` 等 A 级因子。

---

## 1. analysis_v2 现有因子全景

### 1.1 已注册且有 IC 评估 ✅

| 因子 | 注册名 | IS IC | OOS IC | 判定 |
|---|:---:|---:|---:|---|
| CPV | `cpv_*` (5 个) | — | -0.058 (daily proxy) | STRONG |
| 筹码 PRP | `chip_prp` | -0.079 | +0.031 (20d) | PASS |
| 行业反转 20d | `industry_reversal_20d` | +0.038 | +0.055 (csi1000) | PASS |
| 行业反转 60d | `industry_reversal_60d` | +0.035 | +0.132 (csi1000) | PASS |
| 聪明钱 | `smart_money_20d_*` | -0.027 | -0.039 (hs300 5d) | OK (hs300) |
| Salience STR | `salience_*` | +0.069 | +0.035 | PASS |

### 1.2 已注册但 IC 为 mock / 数据不足 ⏳

| 因子 | 注册名 | 状态 | 待办 |
|---|:---:|---|---|
| ETF Beta Score | `etf_beta_score` | mock IC=+0.018 | 真实数据重跑 |
| ETF Alpha Layer | `etf_alpha_layer` | mock IC=+0.019 | 真实数据重跑 |
| 分析师修订 | `analyst_rev_*` / `consensus_*` | mock IC=+0.016~+0.036 | 真实数据重跑 |
| 新闻情绪 | `daily_sentiment` 等 | 仅 42 天 | 积累数据后重评 |

### 1.3 已注册但完全无 IC 评估 ❌

| 模块 | 因子数(估) | 备注 |
|---|---|---|
| `defense_value` | ~8 | 估值因子 |
| `defense_dividend` | ~6 | 分红因子 |
| `defense_event` | ~12 | 事件因子(信号口径) |
| `momentum_decomposition` | ~4 | 动量分解 |
| `jk2bt` | ~8 | JK2BT 研报复现 |
| `stock_network_centrality` | ~3 | 网络中心度 |
| `migrated_jq` | ~5 | JQ 策略迁移 |
| `vpt_windowed` | ~2 | VPT 窗口化 |

---

## 2. QuantGPT → analysis_v2：可迁移但尚未迁移的因子

### 2.1 S 级：`money_flow_20`

| 维度 | 值 |
|---|---|
| OOS SR | **+2.23** (三年 walk-forward, 零衰减) |
| 2026 H1 SR | +1.48 |
| 逻辑 | JQ `get_money_flow` 真实主力净流入, 20 日窗口 |
| analysis_v2 现状 | `money_flow.py` 只有 amount × close 的 proxy 版本 |
| 迁移难度 | **中** — 需接入真实 money flow API |
| 收益估计 | 单因子多头年化 25-35% |

### 2.2 S 级：`atr_6_inv`

| 维度 | 值 |
|---|---|
| OOS SR | **+1.41** (三年, 衰减 2%) |
| 逻辑 | ATR(6) 倒数 — 做多低波 |
| analysis_v2 现状 | `technical_talib.py` ATRFactor 已有 |
| 迁移难度 | **低** — 注册别名 + 方向翻转, 2 天 |
| 收益估计 | 多头年化 15-22%, 极低换手 |

### 2.3 A+ 级：`pb_pure`

| 维度 | 值 |
|---|---|
| 真实 IC | **+0.0405** (705 stocks × 1546 dates) |
| 逻辑 | `rank(negate(zscore(pb)))` — 纯 PB 截面 |
| analysis_v2 现状 | `defense_value.BPFactor` 已有 |
| 迁移难度 | **极低** — 直接复用 BPFactor, 0.5 天 |
| 收益估计 | 多头年化 4-6%, 与量价因子 r<0.3 |

### 2.4 B 级：MCTS Top5 量价交互反向

| 维度 | 值 |
|---|---|
| Top1 IS SR | **1.97**: `negate(ts_corr(close, vol, 20) * ts_std(close, 10))` |
| 阻塞 | csi500 池只匹配 5 只股票 |
| 迁移难度 | **中** — 表达式引擎支持, 先修池 → OOS → 注册 |

---

## 3. 未调研的高潜力方向（12 条，含详细提示词）

### A 级（2 条）：高门槛，6-12 周

#### A1. 可转债 Alpha

*为什么没调研*：需新建 universe（可转债 ~400 只）和独立数据管线（转股价、条款）。
*为什么高潜*：可转债含权债券存在天然定价套利（转股/纯债溢价率），2023-2026 市场扩容至 $700B+。文献：低转股溢价率转债月均超额 +0.8-1.2%。
*核心因子*：double_low（低价格+低溢价率）、cb_premium_reversal、cb_implied_vol_smile、cb_underlying_momentum。

**提示词**：
```
在 analysis_v2 中建立可转债因子研究管线：
1. 下载全市场可转债日频行情（akshare bond_cb_jk），至少 2 年历史。
   字段包括：转债价格、转股价值、转股溢价率、纯债价值、纯债溢价率、
   正股价格、余额、强赎触发价、回售触发价。
2. 实现以下可转债截面因子（注册为 FactorRegistry, family="convertible_bond"）：
   a. cb_double_low: rank(-close) + rank(-conversion_premium) (等权或 6:4)
   b. cb_premium_reversal: rank(-ts_delta(conversion_premium, 20))
   c. cb_implied_vol_skew: 平价转债 IV / (价内 IV + 价外 IV) / 2 - 1
   d. cb_underlying_momentum: rank(ts_delta(underlying_close, 60))
   e. cb_size_anomaly: rank(-cb_balance) (小盘转债超额的截面效应)
3. 跑 IS(2024)/OOS(2025-2026) IC 评估，20d 窗口。
4. 评估可转债因子与现有 stock 生产因子的截面相关性（因为是不同资产，
   预期相关性 < 0.1 = 真正的分散化 alpha 源）。
5. 产出评估报告。
```

#### A2. CTA 跨资产期现基差

*为什么没调研*：需新建期货 universe（股指+商品 ~60 品种）和独立结构（主力合约切换、升贴水）。
*为什么高潜*：股指期货贴水年化 5-12%，商品期货截面动量 Sharpe 0.8-1.2（Huatai 研报），与权益相关性 < 0.1。
*核心因子*：futures_basis、futures_carry、futures_term_structure、futures_open_interest_momentum、futures_cross_sectional_momentum。

**提示词**：
```
在 analysis_v2 中建立 CTA 跨资产因子研究管线：
1. 确定 universe：股指期货(IF/IC/IM/IH) + 商品期货(黑色/有色/能化/农产品 ~40 品种)。
2. 下载日频数据(akshare futures_main_sina)，至少 3 年历史。
   字段：OHLCV + 持仓量(open_interest) + 结算价(settle)。
3. 处理主力合约换月：用持仓量最大合约，换月前 3 天展期。
4. 实现以下因子（注册为 FactorRegistry, family="cta_futures"）：
   a. futures_basis: (futures_close / underlying_index_close - 1)，截面标准化
   b. futures_carry: (far_month_close / near_month_close - 1)，年化
   c. futures_ts_momentum: ts_delta(close, 60) / ts_std(close, 60)
   d. futures_xs_momentum: 横截面排名 ts_delta(close, 60)，多前 20% 空后 20%
   e. futures_oi_momentum: ts_delta(open_interest, 20) / ts_mean(open_interest, 60)
5. 跑 IS(2022-2024)/OOS(2025-2026) IC 评估。
6. 产出评估报告，重点是 CTA 因子与股票因子的截面相关性（预期 < 0.1）。
```

---

### B+ 级（4 条）：module 已注册，只差 walk-forward / 生产化

#### B+1. 筹码分布 — PRP 已通过，3 因子待增强

**提示词**：
```
在 analysis_v2 中对筹码分布因子做以下工作：
1. PRP 加入 CLEAN_V1（权重 10%，其他因子降至 9%）。
   因 sign flip（IS -0.079→OOS +0.031），加 2 个月 OOS IC 监控，
   方向再次翻转则自动降权至 0。
2. CYQK_C：与 IndNeut收益波动 截面相关 0.678。正交化
   (CYQK_C 对 IndNeut收益波动 回归取残差)，重评 OOS IC。
3. CKDW：与生产因子最低重叠(max |r|=0.350)，但 OOS IC=-0.022 是负的。
   flip sign 后重评。
4. ASR：与 相对成交额动量 |r|=0.825，建议排除或替换。
```

#### B+2. CPV 高频价量 — IC=-0.058 STRONG，需分钟级数据

**提示词**：
```
在 analysis_v2 中完成 CPV 分钟级管线：
1. 下载 CSI500 全部成分股的 5 分钟 OHLCV(baostock)，
   存为 data_cache/min/，注册 CacheTable。
2. 实现 intraday CPV：1 分钟滚动 corr(return, volume_change)，
   W=20，取日均，替换日频 proxy。
3. 跑 intraday CPV 的 IS/OOS IC(CSI500, 2024-01~2026-06)。
4. 若 |IC| > 0.03，注册 best variant 并注册 CacheTable。
5. 写日频 proxy vs 分钟级真 CPV 对比报告。
```

#### B+3. Salience STR — OOS IC=+0.035 ✓

**提示词**：
```
在 analysis_v2 中完成 Salience STR 生产注册：
1. 确认表达式在 expression 引擎可计算。
2. 跑 hs300/csi500 IS/OOS IC(当前仅 csi1000)。
3. 跨池 IC 稳定(|IC|>0.02 方向一致)则注册为 production。
4. 与现有生产因子做截面相关分析(|r|<0.5)。
5. OOS IC 从 IS 0.069→0.035(-49%)，设 2 个月 IC 监测(IC<0.015 自动降权)。
```

#### B+4. 行业反转 — csi1000 60d OOS IC=+0.132

**提示词**：
```
在 analysis_v2 中完成行业反转因子生产注册：
1. 升级为申万行业指数日频数据(从 data/industry/ 已有 parquet)。
2. 确定最佳参数：窗口=60d, 池=csi1000(OOS IC=+0.132, IR=+1.05)。
3. 跑 csi500 60d 确认(OOS IC=+0.073)。
4. hs300 上 IC 太弱，设置池限制：仅 csi1000/csi500 启用。
5. OOS IC 增大(0.035→0.132)是反向 overfitting 信号，需 2026 H2 持续监控。
```

---

### B 级（6 条）：低门槛，2-4 周

#### B1. CGO 处置效应增强

**提示词**：
```
在 analysis_v2 中重评 CGO：
1. 当前表达式窗口太短(60d)。实现 turnover-weighted reference price：
   a. cgo_refprice_120: close / ts_mean(volume_weighted_close, 120)
   b. cgo_refprice_250: close / ts_mean(volume_weighted_close, 250)
   c. cgo_refprice_twap: close / twap(250)
2. 分别跑 csi1000/csi500 IS/OOS IC(20d/60d)。
3. 跑 univariate 分组回测(top vs bottom quintile)。
4. 最佳变体注册为生产候选。
```

#### B2. 龙虎榜席位截面因子

**提示词**：
```
在 analysis_v2 中新建龙虎榜席位截面因子：
1. 数据：data_cache 已有 dt_order/ 日频(席位名、买卖金额、净买)。
2. 实现因子：
   a. dt_inst_net: (机构买入 - 机构卖出) / 总成交额
   b. dt_retail_net: 同上反向
   c. dt_follow_inst: dt_inst_net 的 5d/10d 滚动和
   d. dt_inst_concentration: Top3 机构买入 / 总机构买入
3. 注册 FactorRegistry, family="dragon_tiger"。
4. 跑 csi1000/csi500 IS/OOS IC(20d)，标注覆盖率。
```

#### B3. 新闻情绪 LLM 持续积累管线

**提示词**：
```
在 analysis_v2 中建立新闻情绪持续积累管线：
1. 写 daily cron 脚本 scripts/cron/news_sentiment_daily.py:
   - 每天 18:00 拉取 akshare 东方财富社区情绪数据
   - 存 data_cache/news_sentiment/{date}.parquet
2. 修改 compute_batch 读合并 parquet 而非实时 API。
3. 积累 180 天后再跑 IS/OOS IC。
4. 尝试：不同 MA 窗口(5d/10d/20d)、level vs change、按市值分组 IC。
```

#### B4. ETF Beta 两层 — mock → 真实重跑

**提示词**：
```
在 analysis_v2 中用真实数据重跑 ETF Beta IC：
1. 修复 etf_beta/eval_etf_beta_ic.py 的 data loader 对接 data_cache。
2. 跑 hs300 + csi500 IS(2023-2025)/OOS(2026)。
3. 比较 E1_baseline/etf_beta_score/etf_alpha_layer/etf_composite 四个变体。
4. 若 etf_composite OOS 方向一致，替换 E1_baseline。
```

#### B5. 分析师修订 — mock → 真实重跑

**提示词**：
```
在 analysis_v2 中用真实数据重跑分析师修订 IC：
1. 加载 analyst forecast 数据(EPS 预测、评级调整)，若 data_cache 无则用
   akshare stock_analyst_detail 下载。
2. 跑 csi800 IS(2023-2025)/OOS(2026)，20d 窗口。
3. 7 因子中挑出 OOS |IC|>0.02 方向一致的。
4. 注意数据更新频率（月/季度），与回测调仓频率解耦。
```

#### B6. Factor Momentum 治理层

**提示词**：
```
在 analysis_v2 中实现 Factor Momentum 监控层：
1. 对 production 组合中每个因子，每日计算：
   a. rolling_20d_IC
   b. rolling_60d_IC
   c. IC_decay_signal = 20d_IC / 60d_IC - 1
2. 在 weights.py 增加 factor_momentum_adjust:
   - 近 20d IC 转负 → 权重 × 0.5
   - 近 60d IC 也转负 → 权重 = 0(暂停)
3. 产出 factor momentum dashboard(HTML 报告，每日更新)。
4. 此机制直接解决 QuantGPT A 级 8/10 因子 2026 H1 集体走弱问题。
```

---

## 4. 发布清单：QuantGPT → analysis_v2 迁移优先级

| 优先级 | 因子 | QG 状态 | AV2 现状 | 迁移动作 | 工时 |
|:---:|---|---|---|---|:---:|
| **P0** | `atr_6_inv` | S 级 OOS SR 1.41 | ATRFactor 已有 | 注册别名 + 方向翻转 + IC | 2d |
| **P0** | `pb_pure` | A+ 级 IC=+0.042 | BPFactor 已有 | 复用 BPFactor | 0.5d |
| **P1** | `money_flow_20` | S 级 OOS SR 2.23 | proxy 版本 | 接入真实 money flow | 5-10d |
| **P2** | MCTS Top3 | B 级 IS SR 1.86-1.97 | 无注册 | 表达式注册 + 池修复 | 5d |
| **P2** | `davol_10/20` | A 级 OOS SR 0.92-1.10 | volume_extended | 注册 DAVOL 别名 | 1d |

---

## 5. 完整对比总表

| # | 线条 | 进展 | 核心产出 | 信任级 | 可投产 |
|--:|---|---|---|:-:|:---:|
| 1 | 因子簇分析(2135→10) | OOS 三年 | money_flow_20 SR 2.23, atr_6_inv SR 1.41 | S | 是 |
| 2 | Alt pb_pure | 真实 IC +0.042 | 705 stocks × 1546 dates | A+ | 是(稀释) |
| 3 | MCTS 量价 Top16 | 池 n=5 待修 | IS SR 1.86-1.97 | B | 修后 |
| 4 | 北向 proxy | 短窗 23d | 78 条, 10 prod | C | 否 |
| 5 | 可微搜索 PoC | IS only | 1 条 IC=+0.082 | D | 否 |
| 6 | GA 反向 | 宽覆盖负 IC | 7 条 IC=-0.07~-0.05 | C | 否 |
| 7 | 学术因子 | 18/43 通过 | Sharpe 0.19-0.76 | D | 否 |
| 8 | Smart Pipeline | 主线 85 条 | P0-P6 三路 run | — | 持续 |
| 9 | **CPV** | IC=-0.058 STRONG | 5 注册, 日均 proxy | B+ | 是 |
| 10 | **筹码分布** | PRP 通过 | 1/4 PASS, OOS IC +0.031 | B+ | PRP 可 |
| 11 | **行业反转** | csi1000 60d IC 0.132 | 极强信号 | B+ | 是 |
| 12 | **Salience STR** | OOS IC +0.035 | 行为金融 | B+ | 是 |
| 13 | **聪明钱** | hs300 OK | 部分池可用 | B | hs300 可 |
| 14 | **CGO 处置效应** | OOS IC 弱 | 需增强 | B | 否 |
| 15 | **新闻情绪 LLM** | 42 天不足 | IC=+0.052 | B | 积累中 |
| 16 | **ETF Beta** | mock | 待真实重跑 | B | 待重跑 |
| 17 | **分析师修订** | mock | 待真实重跑 | B | 待重跑 |
| 18 | **可转债 Alpha** | 未动 | 需建 universe | — | A 未动 |
| 19 | **CTA 期现基差** | 未动 | 需建 universe | — | A 未动 |
| 20 | Factor Momentum 治理 | 设计稿 | 自动降权 | — | B 未动 |
| 21 | Production 部署 | 4 P0 待修 | OOS FAIL/RC 算错 | — | 否 |
| 22 | WQ 跨池 | v3 52% | A 级 24/46 通过 | — | 必经 |

---

## 6. 推荐执行顺序

**本周 (P0)**：atr_6_inv + pb_pure 迁移 + 行业反转/salience STR 生产化。
**两周内 (P1)**：money_flow_20 数据源 + CPV 分钟级 + CGO 增强。
**一个月内 (P2)**：龙虎榜截面因子 + Factor Momentum 监控 + 新闻情绪管线 + ETF Beta/分析师真实重跑。
**季度 (A 级)**：可转债 Alpha + CTA 期现基差 — 这两条需要单独立项。

---

## 7. 文件索引

| 主题 | 文件 |
|---|---|
| 本表 | [RESEARCH_FULL_COMPARISON_V2.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_FULL_COMPARISON_V2.md) |
| QG 22 线详表 | [RESEARCH_LINES_COMPARISON.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/RESEARCH_LINES_COMPARISON.md) |
| QG 因子盘点 | [FACTOR_OVERVIEW.md](/Users/fengzhi/Downloads/git2/QuantGPT/FACTOR_OVERVIEW.md) |
| CPV IC | [cpv_ic_report.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/research/cpv_ic_report.md) |
| 筹码分布 IC | [chip_distribution_ic_report.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/research/chip_distribution_ic_report.md) |
| 行业反转 IC | [industry_reversal_ic.md](/Users/fengzhi/Downloads/git2/analysis_v2/docs/research/industry_reversal_ic.md) |
| 聪明钱 IC | [smart_money_ic.md](/Users/fengzhi/Downloads/git2/analysis_v2/docs/research/smart_money_ic.md) |
| 行为金融 IC | [behavioral_factors_ic_report.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/research/behavioral_factors_ic_report.md) |
| 新闻情绪 IC | [news_sentiment_ic_report.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/research/news_sentiment_ic_report.md) |
| ETF Beta IC | [etf_beta_ic.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/research/etf_beta_ic.md) |
| 分析师修订 IC | [consensus_revision_ic.md](/Users/fengzhi/Downloads/git2/QuantGPT/docs/research/consensus_revision_ic.md) |
| AV2 因子模块 | [__init__.py](/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/__init__.py) |
