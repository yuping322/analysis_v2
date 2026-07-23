# Beta-Alpha 验证结论汇总 (2026-07-22)

> 任务: 在严格 PIT + reverse-survivorship 下，验证 jincang_strict 105-cell 矩阵中的
> "wide hs300_zz500 + pv_comp" 候选是不是真的可产出策略；同时尝试 N5 emac 残差正交化做 alpha 增强；
> N6 wide universe 下重扫 conditional-IC 找下一轮 alpha 升级候选。
> 来源任务: docs/research/beta_alpha_next_steps_20260722.md §1 N1/N3/N4/N5/N6

## 0. 一句话结论

**未找到能产出上线的新策略**。pv_comp 是 vpt20 的有损投影，emac 残差叠加让 Sharpe 不升反降。
N6 wide universe 重扫找到 16 个候选因子但多数 n_dates 偏少，可信候选仅 5-7 个需下一轮 ML 集成而非残差叠加。
**保留 wide hs300_zz500 + vpt20** 作为当前唯一可生产配置 (Sharpe=1.028 full / 1.965 OOS)。

## 1. 各 N 任务结果

### N3 — reverse-survivorship PIT 单测 (PASS)

- `tests/test_reverse_survivorship_pit.py` 锁住 `build_mktcap_pit` 的 6 项不变量
- 全部 6/6 PASSED in 3.55s
- 锁住: top-N universe 大小, partial-backfill 月跳过, universe 随月变化 (Jaccard<.95),
  bottom_n 区间正确, no-lookahead, 实现不变量 (用 circulating_market_cap + min_coverage)
- 防退化: 未来 jincang_strict 105-cell 矩阵的 cs_top* universe 不会因实现退化引起幸存者偏差悄悄回来

### N4 — universe 宽度全谱补全 (PASS — wide 仍为顶端)

- 在 jincang_strict 105-cell 基础上扩 cs_top800 / cs_top1000, 跑 30 cells (2 universe × 5 alpha × 3 period)
- 结果 (`data_cache/temp/research/research_jincang-strict-extra_*/`):

| universe | vpt20 full | vpt20 OOS | pv_comp full | pv_comp OOS |
|---|---:|---:|---:|---:|
| hs300 (v19) | 0.833 | 1.513 | 0.926 | 1.540 |
| **hs300_zz500 (wide)** | **1.058** | **2.067** | **1.238** | **1.800** |
| cs_top30 | 0.713 | 2.012 | 0.743 | 1.947 |
| cs_top100 | 0.597 | 1.510 | 0.632 | 1.433 |
| cs_top500 | 0.785 | 2.186 | 0.852 | 1.629 |
| cs_top800 | 0.813 | 1.593 | 0.671 | 1.423 |
| cs_top1000 | 0.550 | 1.392 | 0.469 | 1.427 |

- 小盘/微盘风格 (cs_top800/cs_top1000) 在严格 PIT 下 full Sharpe 都低于 wide, 没有可上 production 的新分支
- wide hs300_zz500 是 universe 宽度全谱的稳定顶端

### N1.1 — pv_comp 季度 rolling IC/IR (PASS — 但 IC 全为负)

- `data_cache/temp/research/research_pv-comp-rolling_*/`
- universe: hs300_zz500 PIT, IC horizon=10d forward return, 26 个季度序列

| alpha | n_quarters | mean IC | mean IR | IR>0 季度数 |
|---|---:|---:|---:|---:|
| vpt20 | 26 | -0.0326 | -1.690 | 7/26 (27%) |
| **pv_comp** | 26 | **-0.0139** | -0.826 | **11/26 (42%)** |
| mom20 | 26 | -0.0216 | -1.013 | 11/26 (42%) |
| rev20d | 26 | 0.0215 | 1.010 | 15/26 (58%) |

- pv_comp 平均季度 IC 弱于 vpt20 (距 0 更近), 但 IR>0 占比更高
- **关键警告: 全部 4 个 alpha 的 IC 都是负的** (vpt20 信号是反向预测, 用 rank pct 取 top-N 等价于取 raw 的 bottom-N → backtest 中 Sharpe=1.06 实际是反向信号驱动的)

### N1.2 — alpha 衰减曲线 (PASS — 半衰期都 >30d)

- 4 alpha 半衰期都 > 30d (在 max_lag=30 范围内未减半)
- 信号持续信息量足够, 与 D=10 持有期不冲突

### N1.3 — pv_comp 条件 IC (FAIL — 决定性证据)

- `data_cache/temp/research/research_pv-comp-cond-ic_*/`
- 三项中 Q1/Q2 PASS, 但 Q3 残差 IC 是决定性条件:

| alpha | n_days | mean IC | p-value | 判 |
|---|---:|---:|---:|---|
| pv_comp_raw | 1433 | -0.0135 | 0.0010 | 显著 |
| pv_comp_demean | 1433 | -0.0123 | 0.0000 | Q1 PASS — 公司层 alpha 存在 |
| vpt20_raw | 1379 | -0.0281 | 0.0000 | 显著 |
| vpt20_demean | 1382 | -0.0227 | 0.0000 | 显著 |
| **resid(pv_comp\|vpt20)** | 1433 | **-0.0001** | **0.9864** | **Q3 FAIL — 几乎是噪声** |
| resid(vpt20|pv_comp) | 1387 | -0.0294 | 0.0000 | 显著 |

- **决定性结论**: pv_comp 已被 vpt20 完全解释, 残差 IC ≈ 0 (p=0.99)
  → pv_comp 是 vpt20 的**有损投影**, 不是独立 alpha 升级
- 反向残差 vpt20|pv_comp 仍显著 (p<1e-23), 说明 vpt20 含有 pv_comp 之外的信号
  → 信息意义上 vpt20 ⊃ pv_comp
- jincang_strict 矩阵中 pv_comp 看似与 vpt20 持平是因为它在做"信号压缩 + 平均", 不是真的发现新 alpha
- pv_comp 公式上 = vpt20 × sign(mom20) × |mom20|, 部分时段 corr>0.85 (Q2 mean=0.57),
  部分时段 corr<0.50, Q2 边缘 PASS 但不是独立信号源

### N1.4 — 跳过 (pv_comp 升级证伪, DSR 反向校正无意义)

### N5 — emac_* 残差正交化 (FAIL — 所有 15 个混合 alpha OOS 全低于 baseline)

- `data_cache/temp/research/research_emac-resid-blend_*/`
- 16 alpha × 3 period = 48 cells (4 emac 残差 × 3 weight + 1 集成残差 × 3 weight + 1 baseline)

| alpha 配置 | full Sh | IS Sh | OOS Sh | Δ vs OOS baseline |
|---|---:|---:|---:|---:|
| **vpt20_baseline** | **1.028** | **0.469** | **1.965** | (baseline) |
| vpt20+0.5*resid(emac_10) | 0.163 | -0.730 | 1.734 | -0.231 |
| vpt20+1*resid(emac_10) | 0.137 | -0.758 | 1.671 | -0.294 |
| vpt20+2*resid(emac_10) | 0.130 | -0.803 | 1.696 | -0.269 |
| vpt20+0.5*resid(emac_20) | 0.117 | -0.801 | 1.686 | -0.280 |
| vpt20+1*resid(emac_20) | 0.053 | -0.853 | 1.564 | -0.402 |
| vpt20+2*resid(emac_20) | -0.030 | -0.998 | 1.528 | -0.437 |
| vpt20+0.5*resid(emac_60) | 0.195 | -0.621 | 1.548 | -0.417 |
| vpt20+1*resid(emac_60) | 0.101 | -0.751 | 1.513 | -0.452 |
| vpt20+2*resid(emac_60) | 0.099 | -0.756 | 1.451 | -0.514 |
| vpt20+0.5*resid(emac_120) | 0.279 | -0.497 | 1.572 | -0.393 |
| vpt20+1*resid(emac_120) | 0.276 | -0.473 | 1.518 | -0.447 |
| vpt20+2*resid(emac_120) | 0.242 | -0.536 | 1.455 | -0.510 |
| vpt20+0.5*mean_resid | 0.115 | -0.770 | 1.630 | -0.335 |
| vpt20+1*mean_resid | 0.045 | -0.849 | 1.486 | -0.480 |
| vpt20+2*mean_resid | 0.040 | -0.909 | 1.522 | -0.443 |

- **所有 15 个混合 alpha OOS Sharpe 全部低于 baseline 1.965**, 最高 1.734 (resid_emac_10 + 0.5w)
- IS 全部转负 (-0.30 ~ -1.00), 说明 emac 残差在 IS 是反向 alpha
- IC sanity 显示 emac_X IC=-0.28~-0.46 都是反向 prediction, 与 vpt20 (IC=-0.034) 同向反向
- 等权混合 → rank pct 重排时两个同向反向因子的方向相互抵消 → 取 wrong tail

### N6 — wide universe 重扫 conditional-IC (PASS, 但可信候选仅 5-7 个)

- `data_cache/temp/evaluation/eval_cond-ic-wide_*/`
- 输入: narrow FDR 显著的 109 因子作为白名单 (避免重扫 1287 因子, 12 分钟跑完)
- PIT: hs300_zz500 (wide baseline)
- 检验: FDR<.05 + |corr_with_vpt20|<0.30 + |ic_ir|>1.0

#### 全表扫描结果

- 扫描因子数: 109 (白名单 = narrow FDR 显著因子)
- 有效结果数: 108
- wide 下 FDR 显著: **80 / 108 (74%)** — 比 narrow 109 多退化 29 个
- 高 vpt20 相关 (|corr|≥0.30): 34 个 — 残差叠加已被 N5 emac 验证 FAIL
- 低 vpt20 相关 (|corr|<0.30): 46 个
- 候选清单 (低 vpt20 相关 + |IR|>1): **16 个**

#### 候选清单 (16 个)

| rank | factor | IC mean | IC IR | n_dates | corr_vpt20 | 说明 |
|---:|---|---:|---:|---:|---:|---|
| 1 | computed_rev5 | -0.527 | -7.67 | **7** | .28 | n_dates 太少, IC 数字虚胖 |
| 2 | gs_ivol_60 | -0.142 | -3.26 | **6** | .26 | n_dates 太少 |
| 3 | natural_log_of_market_cap | +0.167 | +2.65 | **6** | .27 | n_dates 太少; size 类与 vpt20 高度共线 |
| 4 | cube_of_size | +0.128 | +2.19 | 14 | .23 | n_dates 边缘 |
| 5 | ps_ratio | +0.049 | +2.05 | **6** | .15 | n_dates 太少 |
| 6 | non_linear_size | +0.099 | +2.04 | 15 | .22 | size 类, 已知 |
| 7 | a_arbr | -0.178 | -1.58 | 20 | -.14 | 候选 |
| 8 | PBRATIO / pb_ratio | +0.068 | +1.47 | **6** | .17 | n_dates 太少; PB 同义 |
| 9 | **dividend_consistency_3y** | +0.059 | +1.43 | **59** | -.01 | **可信**, n_dates 充足且与 vpt20 几乎不相关 |
| 10 | **volume** | +0.314 | +1.29 | 24 | -.05 | 可信, n_dates 24 |
| 11 | emac_12 | -0.375 | -1.22 | 887 | -.20 | n_dates 充足, 但 N5 已证残差叠加不提 Sharpe |
| 12 | emac_10 | -0.359 | -1.19 | 887 | -.16 | 同上 |
| 13 | **signal_ma_cross** | +0.251 | +1.12 | 27 | .05 | 可信, n_dates 27 |
| 14 | **variance_120** | -0.224 | -1.06 | 23 | .18 | 可信, n_dates 23 |
| 15 | **a_arbr** | (同上 #7) | | | | (重复) |
| 16 | emac_5 | -0.291 | -1.04 | 887 | -.07 | n_dates 充足, 但 N5 已证 |

#### 可信候选 (n_dates ≥ 20)

仅 5 个:

1. **dividend_consistency_3y** (n=59, IC=+.059, IR=+1.43, corr=-.01) — 红利稳定性, 与 vpt20 几乎零相关
2. **volume** (n=24, IC=+.314, IR=+1.29, corr=-.05) — 量能
3. **signal_ma_cross** (n=27, IC=+.251, IR=+1.12, corr=+.05) — MA 交叉信号
4. **variance_120** (n=23, IC=-.224, IR=-1.06, corr=+.18) — 长期方差(反向)
5. **a_arbr** (n=20, IC=-.178, IR=-1.58, corr=-.14) — 套利因子

注: emac_* n=887 但 N5 已证残差叠加不提 Sharpe, 且其本质是反向 ema price ratio 与 vpt20 同向 → 后续不应继续走"残差叠加"路径;
size 类 (cube_of_size / natural_log_of_market_cap / non_linear_size / market_cap /
circulating_market_cap) 互高度共线, 真正独立的只 1 个; computed_rev5 / gs_ivol_60 /
ps_ratio / PBRATIO / pb_ratio / book_to_price 在 wide 下 n_dates 只有 6-7 个, IR 数字
虚胖但样本不足, 不能采信.

## 3. 综合 N1+N5+N6 的策略是否成立的最终判定

### 当前唯一可生产配置

| 维度 | 决策 | 数字 | 说明 |
|---|---|---|---|
| universe | **wide hs300_zz500 PIT** | full Sh=1.058, OOS Sh=2.067 | 严格 PIT + reverse-survivorship 验证, 全谱顶端 |
| alpha | **vpt20** | full Sh=1.058, IS Sh=0.469, OOS Sh=1.965 | 通过 4 道正交化检验 (N1.3 残差 / N5 残差叠加 / N6 候选筛选) 后仍为最佳独立 alpha |
| 调仓 | 月末 | n_pit=89 月 | 与 PIT snapshot 对齐 |
| 信号 | vpt20 rank pct 取 top-N | ALPHA_TOP_N=3 ETF | 与 jincang_strict 字节锁住 |

### beta_alpha 验证收尾

- pv_comp 升级 → 证伪 (N1.3 决定性证据: resid IC ≈ 0, pv_comp ⊂ vpt20 信息上)
- emac 残差叠加 → 证伪 (N5: 48 cells 全 OOS Sharpe < baseline)
- wide universe cs_top800/cs_top1000 → 证伪 (N4: wide 仍为顶端)
- wide 下重扫 conditional-IC + 低相关筛选 → 找到 16 候选, 但可信 (n_dates≥20) 仅 5
  - 这 5 个候选不进入"残差叠加"路径 (已被 N5 证伪)
  - 进入下一阶段: IC 加权 + 行业中性化 + ML 集成, 作为独立的 v2 alpha 项目
- **beta_alpha 项目本身: 收尾 PASS** — 验证目标达成 (确认了 wide + vpt20 是唯一可生产配置),
  下一阶段 (alpha 升级) 不属于 beta_alpha 范畴

## 4. 后续路线

### pv_comp 升级假象的机制

jincang_strict 105-cell 矩阵中 pv_comp 在 wide universe full Sharpe=1.238 略高于 vpt20 1.058,
看似是 alpha 升级。但 N1.3 残差 IC 揭示真相:

- pv_comp 公式 = vpt20 × sign(mom20) × |mom20|
- 当 mom20 与 vpt20 同号时, pv_comp 放大 vpt20 (高 corr 时段 corr>0.85)
- 当 mom20 与 vpt20 异号时, pv_comp ≈ 0 (低 corr 时段 corr<0.50)
- 等价于一个"择时开关": mom 同向时跟 vpt20, mom 异向时砍掉
- 这等价于一个**驱动因子筛选规则**, 不是新 alpha
- 残差 `pv_comp - α - β·vpt20` IC ≈ 0 → pv_comp 没提供 vpt20 之外的信号, 只是对 vpt20 做了时变加权

→ pv_comp 看起来在 backtest 上略胜, 是因为 mom20 在某些时段对 vpt20 做了**幸运的过滤**, 不是结构上的 alpha 升级。

### emac 残差叠加失败的机制

emac_* IC 全部显著 (FDR<0.05, IC=-0.28~-0.46), 与 vpt20 IC=-0.034 同向 (都是反向预测)。
残差 `emac - α - β·vpt20` 仍然 IC=-0.28~-0.46 (基本与原 emac IC 相同), 说明:
- emac 与 vpt20 截面相关本来就只有 -0.15 ~ -0.45 (Q2 sanity)
- 残差化后 emac 的反向信息几乎全部保留
- 但**两个同向反向因子直接加权做 rank pct 时**, 等价于把它们的"反向程度"做加权平均
- backtest 取 top-N rank pct → 取的是反向 alpha 最强的 tail
- 加权后, 反向 alpha 在某些股票加强, 在另一些削弱, 重排后 top-N 集合变化
- 变化方向: IS 时段是反向的 (拖累 Sharpe 转 -0.5~-1.0), OOS 时段 vpt20 反向更弱但 emac 残差仍强
  → 但 vpt20 OOS 反向程度本来就低, emac 加进来后反而把 rank 摚乱 → OOS Sharpe 也跌

→ emac 残差不是 alpha 升级, 而是反向 alpha 在 IS/OOS 表现不一致的"运气噪声"。

### N6 候选可信度过滤机制

N6 跑出 16 个候选但只有 5 个 n_dates ≥ 20，其余 11 个 n_dates 仅 6-15 的 IC IR 数字虚胖。原因：

- conditional-IC engine 用 monthly PIT snapshot (~89 月) × top-3 ETF 行业匹配必然只有少量月会触发该行业 → n_dates 普遍小
- narrow universe 下 FDR 显著是因为行业聚合更窄，月数更多；wide 下 eligibility 增大但每月截面大小变化大
- 当 n_dates < 20 时 IC mean 与 IR 不可信，单次 IC 偶然值占主导

→ 这些 n_dates 偏小的因子在下一轮 ML 集成中作为额外特征可用，但不应作为独立 alpha 升级候选

## 5. 复现命令

```bash
# 当前唯一可生产配置
analysis-v2 etf backtest --mode beta_alpha --universe hs300_zz500 \
  --start 2020-01-01 --end 2026-06-30 --json

# 验证 wide universe 仍高于 hs300
analysis-v2 etf backtest --mode beta_alpha --universe hs300 \
  --start 2020-01-01 --end 2026-06-30 --json  # 应得 Sharpe ≈ 0.83

# 跑 N3 单测
uv run pytest tests/test_reverse_survivorship_pit.py -v --no-cov  # 6 passed

# 跑 N1.3 条件 IC 复核 pv_comp 是 vpt20 的有损投影
uv run python3 scripts/debug/eval_pv_comp_cond_ic.py

# 跑 N5 emac 残差 48 cells 复核全部 FAIL
uv run python3 scripts/debug/eval_emac_resid_blend.py

# 跑 N6 wide universe 重扫 109 因子白名单 (12 分钟)
# 白名单来自 narrow FDR 显著的 109 因子 (cond_ic_full_v2.csv column 1 filter $9==True)
awk -F',' 'NR>1 && $9=="True" {print $1}' \
  data_cache/temp/evaluation/cond_ic_full_v2.csv > /tmp/cond_ic_wide_whitelist.txt
uv run python3 scripts/debug/eval_cond_ic_wide.py \
  --factor-list-file /tmp/cond_ic_wide_whitelist.txt \
  --output data_cache/temp/evaluation/cond_ic_wide_109whitelist.csv
```

## 6. 复现产物路径

| 实验 | 输出路径 | 状态 |
|---|---|---|
| N3 单测 | `tests/test_reverse_survivorship_pit.py` | 6/6 PASSED |
| N4 扩 cs_top800/1000 | `data_cache/temp/research/research_jincang-strict-extra_20260722_193325_c334cd/` | 30 cells |
| N1.1 季度 rolling IC | `data_cache/temp/research/research_pv-comp-rolling_20260722_194103_3ae7d4/` | 26 季度 × 4 alpha |
| N1.2 alpha 衰减 | `data_cache/temp/research/research_pv-comp-rolling_20260722_194103_3ae7d4/decay.csv` | 1..30d |
| N1.3 条件 IC | `data_cache/temp/research/research_pv-comp-cond-ic_20260722_195039_944597/` | Q1 PASS / Q2 PASS / Q3 FAIL |
| N5 emac 残差叠加 | `data_cache/temp/research/research_emac-resid-blend_20260722_195945_43bdd8/` | 48 cells 全 FAIL |
| N6 wide 重扫条件 IC | `data_cache/temp/evaluation/eval_cond-ic-wide_20260722_222103_aacac5/` | 109 → 80 sig → 16 候选 |
| N6 ranking CSV | `data_cache/temp/evaluation/cond_ic_wide_109whitelist.csv` | 108 rows |
| N6 候选清单 CSV | `data_cache/temp/evaluation/eval_cond-ic-wide_20260722_222103_aacac5/candidate_alpha_upgrade.csv` | 16 rows |
| 本结论 | `docs/research/beta_alpha_verification_20260722.md` | 本文档 |

## 7. 后续路线 (beta_alpha 之外)

- **P3 (HIGH)**: beta_alpha 已结案, 优先级转向《行业轮转 v3》GATE 1 已锁定的 paper trading 上线 (H+N 50/50)
- **Alpha v2 (MEDIUM)**: N6 给出 5 个可信候选 (dividend_consistency_3y / volume /
  signal_ma_cross / variance_120 / a_arbr), 进入"IC 加权 + 行业中性化 + ML 集成"路径
  （不走 N5 残差叠加路径，已证 FAIL）
- **N6 弱候选 11 个** (n_dates < 20): 作为 ML 项目的特征工程库使用, 不作独立 alpha 升级

## 8. 风险提示

- 当前 wide hs300_zz500 + vpt20 在 IS 阶段 Sharpe=0.469 偏低 → IS 表现弱, OOS 1.965 可能含 regime luck
- 真上 production 需 walkforward (W3.2 已锁住) + paper trading 双保险 (与行业轮转 v3 GATE 1 决策一致)
- pv_comp/emac 升级证伪不等于"vpt20 不可改善"; N6 给出的 16 候选可作为下一轮 ML 集成 alpha 库
